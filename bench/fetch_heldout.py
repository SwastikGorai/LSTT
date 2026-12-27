# fetches a deterministic subset of the heldout hf datasets via the datasets-server rows api (no full
# parquet downloads): monsoon en-in and (gated, needs HF_TOKEN) svarah. converts audio to 16k mono s16
# with ffmpeg and writes manifest.jsonl under results/heldout/<name>/.
# what changed: added svarah support (schema aliases + bearer token) and 429 backoff after the first
# runaway rate-limited run; the 200-clip subsets are what m3's heldout wer check ran on.
"""Fetch a deterministic subset of an HF dataset via the datasets-server rows API.

Builds the held-out regression sets (VoiceArena Monsoon en-IN, ai4bharat Svarah) without downloading
whole parquet shards. Writes 16 kHz mono s16 wav files + manifest.jsonl under results/heldout/<name>/.
For gated datasets (Svarah) export HF_TOKEN (read scope) after accepting the dataset gate on the site.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://datasets-server.huggingface.co/rows"


def auth_headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def get_json(url: str, token: str | None, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=auth_headers(token))
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            time.sleep((10.0 if e.code == 429 else 1.5) * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_rows(dataset: str, config: str, split: str, wanted: list[int], token: str | None) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    pages = sorted({i // 100 for i in wanted})
    for page in pages:
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": page * 100, "length": 100}
        )
        data = get_json(f"{API}?{q}", token)
        for item in data["rows"]:
            if item["row_idx"] in wanted:
                rows[item["row_idx"]] = item["row"]
        time.sleep(0.6)
    return rows


def download(url: str, dest: Path, token: str | None, retries: int = 4) -> None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=auth_headers(token))
            with urllib.request.urlopen(req, timeout=120) as resp:
                dest.write_bytes(resp.read())
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def audio_src(value) -> str:
    if isinstance(value, list):
        value = value[0]
    return value["src"]


def pick(row: dict, *names, default=None):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN")
    ap.add_argument("--config", default="default")
    ap.add_argument("--split", default="test")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results" / "heldout" / "monsoon_en_in"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    args = ap.parse_args()
    token = args.token or None

    out = Path(args.out)
    audio_dir = out / "audio"
    raw_dir = out / "raw"
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    probe = get_json(
        f"{API}?"
        + urllib.parse.urlencode(
            {"dataset": args.dataset, "config": args.config, "split": args.split, "offset": 0, "length": 1}
        ),
        token,
    )
    total = probe["num_rows_total"]
    count = min(args.count, total)
    wanted = sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})
    print(f"{args.dataset}: total={total}, selected={len(wanted)}")
    rows = fetch_rows(args.dataset, args.config, args.split, wanted, token)

    slug = args.dataset.split("/")[-1].lower().split("-")[0]
    manifest: list[dict] = []
    for idx in wanted:
        row = rows[idx]
        row_id = str(pick(row, "id", default=f"{slug}_{idx:05d}"))
        manifest.append(
            {
                "index": idx,
                "id": row_id,
                "file": f"audio/{row_id}.wav",
                "text": row["text"],
                "audio_length_s": pick(row, "audio_length_s", "duration"),
                "speaker_id": row.get("speaker_id"),
                "gender": row.get("gender"),
                "native_state": pick(row, "native_state", "native_place_state"),
                "native_district": pick(row, "native_district", "native_place_district"),
                "age_group": pick(row, "age_group", "age-group"),
                "primary_language": row.get("primary_language"),
                "occupation": pick(row, "occupation", "occupation_domain"),
                "highest_qualification": row.get("highest_qualification"),
                "device_model": row.get("device_model"),
                "_src": audio_src(pick(row, "audio", "audio_filepath")),
            }
        )

    def grab(entry: dict) -> tuple[str, float, tuple[int, int, int]]:
        row_id = entry["id"]
        raw = raw_dir / f"{row_id}.wav"
        wav_path = audio_dir / f"{row_id}.wav"
        if not wav_path.exists():
            if not raw.exists():
                download(entry.pop("_src"), raw, token)
            entry.pop("_src", None)
            # datasets-server cached assets arrive as 44.1 kHz wav; model wants 16 kHz mono s16
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                check=True,
            )
            raw.unlink(missing_ok=True)
        with wave.open(str(wav_path)) as w:
            duration = w.getnframes() / w.getframerate()
            fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        return row_id, duration, fmt

    meta: dict[str, tuple[float, tuple[int, int, int]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for row_id, duration, fmt in ex.map(grab, manifest):
            meta[row_id] = (duration, fmt)

    bad = 0
    total_s = 0.0
    for entry in manifest:
        duration, fmt = meta[entry["id"]]
        if fmt != (16000, 1, 2):
            bad += 1
        entry["duration_s"] = round(duration, 3)
        entry["sample_rate"], entry["channels"], entry["sample_width"] = fmt
        total_s += duration

    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    info = {
        "source": args.dataset,
        "config": args.config,
        "split": args.split,
        "selection": "evenly spaced across split rows",
        "count": len(manifest),
        "total_audio_s": round(total_s, 2),
        "non_16k_mono_s16": bad,
        "note": "Attribution: CC-BY-4.0 (VoiceArena MonsoonASR en-IN / AI4Bharat Svarah); keep source citation.",
    }
    (out / "source.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {len(manifest)} clips, {total_s / 60:.1f} min audio, non-16k-mono={bad} -> {out}")


if __name__ == "__main__":
    main()
