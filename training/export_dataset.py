"""Export scratchpad pairs from data/clips into a validated train/eval bundle under data/export."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import wave
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lstt.config import training_dir  # noqa: E402

SCHEMA = 1
SAMPLE_RATE = 16000
MIN_DURATION_S = 0.25
MAX_DURATION_S = 30.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("expected 16 kHz mono PCM16")
        return w.getnframes() / float(w.getframerate())


def load_pairs(clips_dir: Path) -> tuple[list[dict], list[str]]:
    """Read valid schema-1 pairs from clips_dir; returns (records, skipped filenames)."""
    records: list[dict] = []
    skipped: list[str] = []
    if not clips_dir.is_dir():
        return [], [f"missing dir {clips_dir}"]
    for meta_path in sorted(clips_dir.glob("*.json")):
        clip_id = meta_path.stem
        wav = clips_dir / f"{clip_id}.wav"
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema") != SCHEMA:
                raise ValueError("bad schema")
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty text")
            if not wav.is_file():
                raise FileNotFoundError("missing wav")
            duration = _wav_duration_s(wav)
            if not (MIN_DURATION_S <= duration <= MAX_DURATION_S):
                raise ValueError("duration out of range")
        except OSError, ValueError:
            skipped.append(meta_path.name)
            continue
        records.append(
            {
                "id": clip_id,
                "wav": f"audio/{clip_id}.wav",
                "text": text.strip(),
                "model_text": data.get("model_text") if isinstance(data.get("model_text"), str) else "",
                "style": data.get("style") if isinstance(data.get("style"), str) else "",
                "created": data.get("created") if isinstance(data.get("created"), str) else "",
                "model": data.get("model") if isinstance(data.get("model"), str) else "",
                "source": data.get("source") if isinstance(data.get("source"), str) else "",
                "duration_s": round(duration, 3),
                "sha256": sha256_file(wav),
            }
        )
    return records, skipped


def split_ids(ids: list[str], *, seed: int = 0, eval_fraction: float = 0.2) -> tuple[list[str], list[str]]:
    """Deterministic holdout split; 1 clip for N=2-7 (~20%), more as data grows, 0 when N=1."""
    ids = sorted(ids)
    n = len(ids)
    if n == 0:
        return [], []
    if n == 1:
        return ids, []
    eval_n = max(1, min(n - 1, round(n * eval_fraction)))
    ordered = sorted(ids, key=lambda cid: hashlib.sha256(f"{seed}:{cid}".encode()).hexdigest())
    return sorted(ordered[eval_n:]), sorted(ordered[:eval_n])


def _dataset_hash(records: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda item: item["id"]):
        h.update(f"{r['id']}\0{r['sha256']}\0{r['text']}\0{r['style']}\n".encode())
    return h.hexdigest()


def export_dataset(clips_dir: Path, out_dir: Path, *, seed: int = 0, eval_fraction: float = 0.2) -> dict:
    records, skipped = load_pairs(clips_dir)
    if not records:
        raise ValueError(f"no valid pairs found in {clips_dir}")
    dataset_hash = _dataset_hash(records)
    train_ids, eval_ids = split_ids([r["id"] for r in records], seed=seed, eval_fraction=eval_fraction)
    records = sorted(records, key=lambda item: item["id"])

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True)
    for r in records:
        shutil.copyfile(clips_dir / f"{r['id']}.wav", audio_dir / f"{r['id']}.wav")

    manifest_lines = [json.dumps(r, ensure_ascii=False) for r in records]
    (out_dir / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    split = {
        "seed": seed,
        "eval_fraction": eval_fraction,
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "dataset_hash": dataset_hash,
    }
    (out_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    durations = [r["duration_s"] for r in records]
    total_s = sum(durations)
    stats = {
        "schema": SCHEMA,
        "clips": len(records),
        "skipped": len(skipped),
        "skipped_files": skipped,
        "duration_s": round(total_s, 3),
        "minutes": round(total_s / 60.0, 2),
        "words": sum(len(r["text"].split()) for r in records),
        "duration_min_s": min(durations),
        "duration_max_s": max(durations),
        "train_clips": len(train_ids),
        "eval_clips": len(eval_ids),
        "seed": seed,
        "eval_fraction": eval_fraction,
        "dataset_hash": dataset_hash,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    zip_path = out_dir / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("manifest.jsonl", "split.json", "stats.json"):
            zf.write(out_dir / name, name)
        for r in records:
            zf.write(audio_dir / f"{r['id']}.wav", r["wav"])
    return {"stats": stats, "split": split, "manifest": records, "out_dir": out_dir, "zip": zip_path}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default=None, help="pairs dir (default: data/clips or LSTT_TRAINING_DIR/clips)")
    ap.add_argument("--out", default=None, help="output dir (default: data/export or LSTT_TRAINING_DIR/export)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-fraction", type=float, default=0.2)
    args = ap.parse_args(argv)

    base = training_dir()
    clips = Path(args.clips) if args.clips else base / "clips"
    out = Path(args.out) if args.out else base / "export"
    try:
        result = export_dataset(clips, out, seed=args.seed, eval_fraction=args.eval_fraction)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    s = result["stats"]
    print(f"exported {s['clips']} clips ({s['minutes']} min) from {clips} -> {out}")
    print(
        f"train={s['train_clips']} eval={s['eval_clips']} skipped={s['skipped']} dataset_hash={s['dataset_hash'][:16]}"
    )
    for name in s["skipped_files"]:
        print(f"  skipped {name}", file=sys.stderr)
    print(f"zip: {result['zip']} ({result['zip'].stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
