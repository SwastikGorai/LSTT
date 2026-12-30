# heldout regression: runs stock transcribe-cli and my custom engine on every heldout clip, caches the
# texts in results/heldout_eval/*.jsonl (resumable), then scores WER/SER with jiwer after a simple
# lowercase + punctuation normalise. added in m3 to prove the faster int8/attn path didn't hurt accuracy:
# results were 4.25% wrt on monsoon (same edit counts as stock) and 12.33% on svarah (1 clip differs:
# 'limeroad' -> stock 'online.', custom 'on line road.'). 397/400 raw transcripts byte-identical.
# needs jiwer -> run with: uv run --with jiwer python bench/eval_heldout.py
"""Held-out regression: run stock transcribe-cli and custom engine on the 400 held-out clips and score WER.

Caches per-clip outputs in results/heldout_eval/<dataset>_<backend>.jsonl (stock) or
<dataset>_custom_<fingerprint>.jsonl where fingerprint = sha256(engine exe + sorted shader spv), so a
new engine build can never silently reuse old texts. Appends incrementally (existing ids skipped). Usage:

  uv run python bench/eval_heldout.py --limit 5          # smoke
  uv run python bench/eval_heldout.py                    # full 400 clips, both backends
  uv run python bench/eval_heldout.py --score-only       # re-score cached results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parent.parent
HELD = ROOT / "results" / "heldout"
OUT = ROOT / "results" / "heldout_eval"
STOCK = ROOT / "build" / "fork" / "build" / "bin" / "transcribe-cli.exe"
ENGINE = ROOT / "engine" / "build" / "lstt_engine.exe"
SHADERS = ROOT / "engine" / "build" / "shaders"
MODEL = ROOT / "models" / "cohere-nano" / "cohere-transcribe-2.0-nano-Q8_0.gguf"


def custom_run_id() -> str:
    """Fingerprint the engine binary + compiled shaders so new builds never reuse old cached texts."""
    h = hashlib.sha256()
    h.update(ENGINE.read_bytes())
    h.update(b"|shaders|")
    for spv in sorted(SHADERS.glob("*.spv")):
        h.update(spv.name.encode("utf-8"))
        h.update(spv.read_bytes())
    return h.hexdigest()[:16]


def normalize(s: str) -> str:
    s = s.lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def run_stock(wav: Path, style: str, tmpdir: Path) -> str:
    tmp = tmpdir / f"stock_{threading.get_ident()}.txt"
    env = dict(os.environ)
    env["PATH"] = r"C:\msys64\mingw64\bin;" + env.get("PATH", "")
    r = subprocess.run(
        [
            str(STOCK),
            "-m",
            str(MODEL),
            "--backend",
            "vulkan",
            "-l",
            "en",
            "-q",
            "--style",
            style,
            "-o",
            str(tmp),
            str(wav),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"stock rc={r.returncode}: {r.stderr[-200:]}")
    text = tmp.read_text(encoding="utf-8").strip()
    tmp.unlink(missing_ok=True)
    return text


def run_custom(wav: Path, style: str) -> str:
    r = subprocess.run(
        [
            str(ENGINE),
            "--model",
            str(MODEL),
            "--wav",
            str(wav),
            "--shaders",
            str(SHADERS),
            "--runs",
            "1",
            "--decode",
            "--style",
            style,
        ],
        capture_output=True,
        timeout=180,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"engine rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')[-200:]}"
        )
    out = r.stdout.decode("utf-8", "replace")
    lines = [ln for ln in out.splitlines() if ln.startswith("text: ")]
    if not lines:
        raise RuntimeError("engine produced no text line")
    return lines[0][len("text: ") :].strip()


def eval_dataset(name: str, args) -> None:
    ds = HELD / name
    manifest = [
        json.loads(line)
        for line in (ds / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.limit:
        manifest = manifest[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    tmpdir = OUT / "tmp"
    tmpdir.mkdir(exist_ok=True)
    lock = threading.Lock()

    run_id = custom_run_id()
    for backend in ("stock", "custom"):
        if args.backend not in ("both", backend):
            continue
        cache_path = OUT / (
            f"{name}_{backend}.jsonl"
            if backend == "stock"
            else f"{name}_custom_{run_id}.jsonl"
        )
        cached: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["id"]] = rec
        todo = [m for m in manifest if m["id"] not in cached]
        if not todo:
            continue
        print(
            f"[{name}/{backend}] running {len(todo)} clips (cached {len(cached)})",
            flush=True,
        )
        if backend == "custom":
            print(f"  run_id={run_id} cache={cache_path.name}", flush=True)
        done = 0
        t0 = time.time()

        def work(item: dict, backend=backend) -> dict:
            wav = ds / item["file"]
            ts = time.perf_counter()
            try:
                text = (
                    run_stock(wav, args.style, tmpdir)
                    if backend == "stock"
                    else run_custom(wav, args.style)
                )
                return {
                    "id": item["id"],
                    "text": text,
                    "ok": True,
                    "run": "stock" if backend == "stock" else run_id,
                    "sec": round(time.perf_counter() - ts, 3),
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "id": item["id"],
                    "text": "",
                    "ok": False,
                    "err": str(exc),
                    "sec": round(time.perf_counter() - ts, 3),
                }

        with (
            ThreadPoolExecutor(max_workers=args.workers) as ex,
            cache_path.open("a", encoding="utf-8") as f,
        ):
            futs = [ex.submit(work, m) for m in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    cached[rec["id"]] = rec
                    done += 1
                    if done % 25 == 0 or done == len(todo):
                        print(
                            f"  [{name}/{backend}] {done}/{len(todo)} ({time.time() - t0:.0f}s)",
                            flush=True,
                        )


def load_cache(name: str, backend: str, run_id: str) -> dict[str, dict]:
    path = OUT / (
        f"{name}_{backend}.jsonl"
        if backend == "stock"
        else f"{name}_custom_{run_id}.jsonl"
    )
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def score_dataset(name: str) -> None:
    ds = HELD / name
    manifest = [
        json.loads(line)
        for line in (ds / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    run_id = custom_run_id()
    stock = load_cache(name, "stock", run_id)
    custom = load_cache(name, "custom", run_id)
    ids = [
        m["id"]
        for m in manifest
        if m["id"] in stock
        and m["id"] in custom
        and stock[m["id"]]["ok"]
        and custom[m["id"]]["ok"]
    ]
    if not ids:
        print(f"[{name}] no complete cached results")
        return
    ref_by_id = {m["id"]: m["text"].strip() for m in manifest}
    refs = [ref_by_id[i] for i in ids]
    st = [stock[i]["text"].strip() for i in ids]
    cu = [custom[i]["text"].strip() for i in ids]

    refs_n = [normalize(x) for x in refs]
    st_n = [normalize(x) for x in st]
    cu_n = [normalize(x) for x in cu]
    w_st = jiwer.process_words(refs_n, st_n)
    w_cu = jiwer.process_words(refs_n, cu_n)
    w_diff = jiwer.process_words(st_n, cu_n)

    exact_raw = sum(1 for i in range(len(ids)) if st[i] == cu[i])
    exact_norm = sum(1 for i in range(len(ids)) if st_n[i] == cu_n[i])
    diffs = [i for i in range(len(ids)) if st_n[i] != cu_n[i]]

    def counts(tag: str, w) -> str:
        n = w.hits + w.substitutions + w.deletions
        return f"{tag}: WER={w.wer:.4f}  (S={w.substitutions} D={w.deletions} I={w.insertions} N={n})"

    print(f"\n=== {name} ({len(ids)} clips, custom run_id={run_id}) ===")
    print(counts("stock  vs ref", w_st))
    print(counts("custom vs ref", w_cu))
    print(
        f"custom vs stock: WER={w_diff.wer:.4f}  exact_raw={exact_raw}/{len(ids)} exact_norm={exact_norm}/{len(ids)}"
    )
    for i in diffs[:6]:
        print(f"  diff {ids[i]}:")
        print(f"    ref   : {refs[i]}")
        print(f"    stock : {st[i]}")
        print(f"    custom: {cu[i]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["monsoon_en_in", "svarah"])
    ap.add_argument("--backend", choices=["both", "stock", "custom"], default="both")
    ap.add_argument("--style", default="verbatim")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    if not args.score_only:
        for name in args.datasets:
            eval_dataset(name, args)
    for name in args.datasets:
        score_dataset(name)


if __name__ == "__main__":
    main()
