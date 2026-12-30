#!/usr/bin/env python3
"""Accuracy baseline for any model: WER + raw diffs on the fixed fixture manifest.

Examples:
  uv run python bench/eval_model.py --model models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf \
      --backend custom --tag base_q8_custom
  # Colab (BF16 HF reference):
  python bench/eval_model.py --model CohereLabs/cohere-transcribe-2.0-nano --backend hf --dtype bf16 \
      --root <fixture_root> --tag base_hf_bf16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_common as mc  # noqa: E402


def summarize(clips: list[dict]) -> dict:
    datasets: dict[str, dict] = {}
    for rec in clips:
        bucket = datasets.setdefault(
            rec["dataset"], {"clips": 0, "ok": 0, "failed": 0, "S": 0, "D": 0, "I": 0, "N": 0, "errors": 0}
        )
        bucket["clips"] += 1
        if rec["ok"]:
            bucket["ok"] += 1
            for key in ("S", "D", "I", "N", "errors"):
                bucket[key] += rec[key]
        else:
            bucket["failed"] += 1
    for bucket in datasets.values():
        bucket["wer"] = bucket["errors"] / bucket["N"] if bucket["N"] else 0.0
    ok_clips = [r for r in clips if r["ok"]]
    total = {key: sum(r[key] for r in ok_clips) for key in ("S", "D", "I", "N", "errors")}
    total["wer"] = total["errors"] / total["N"] if total["N"] else 0.0
    total["clips"] = len(clips)
    total["ok"] = len(ok_clips)
    total["failed"] = len(clips) - len(ok_clips)
    return {"datasets": datasets, "overall": total}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="GGUF path or HF model id/dir")
    ap.add_argument("--backend", choices=("auto", "hf", "stock", "custom"), default="auto")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="HF only")
    ap.add_argument("--revision", default=mc.HF_REVISION, help="HF revision pin")
    ap.add_argument("--style", default="verbatim")
    ap.add_argument("--manifest", default=str(mc.FIXTURES))
    ap.add_argument("--root", default=str(mc.ROOT), help="fixture root (Colab: extracted fixture dir)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    clips = mc.load_fixture_clips(Path(args.manifest), Path(args.root), include_personal=True)
    if args.limit:
        clips = clips[: args.limit]
    tag = args.tag or Path(args.model).stem or args.model.replace("/", "_")
    out = Path(args.out) if args.out else mc.BASELINE_OUT / f"eval_{tag}.json"

    fp = mc.model_fingerprint(args.model, args.backend, args.dtype, args.revision)
    fixture_hash = hashlib.sha256(
        "|".join(f"{c['dataset']}:{c['id']}:{c['text']}" for c in clips).encode()
    ).hexdigest()[:12]
    cache_path = mc.BASELINE_OUT / "cache" / f"{fp}_{args.style}_{fixture_hash}.jsonl"
    cached: dict[tuple[str, str], dict] = {}
    if not args.no_cache and cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[(rec["dataset"], rec["id"])] = rec

    backend_name = args.backend
    backend = mc.make_backend(args.model, args.backend, args.dtype, args.revision)
    load_ms = backend.load()
    warm_pcm, _ = mc.read_wav(clips[0]["path"])
    backend.warmup(warm_pcm, args.style)
    resolved = getattr(backend, "engine_class", type(backend).__name__)
    print(
        f"[eval] model={args.model} backend={args.backend} resolved={resolved} device={backend.device} "
        f"dtype={getattr(backend, 'dtype', args.dtype)} load={load_ms:.0f}ms clips={len(clips)}",
        flush=True,
    )

    records: list[dict] = []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    wrote_cache = False
    for clip in clips:
        key = (clip["dataset"], clip["id"])
        if key in cached:
            records.append({**cached[key], "ref": clip["text"]})
            continue
        pcm, audio_s = mc.read_wav(clip["path"])
        t = time.perf_counter()
        try:
            text, _ = backend.transcribe(pcm, args.style)
            sec = time.perf_counter() - t
            counts = mc.wer_counts(clip["text"], text)
            rec = {
                "dataset": clip["dataset"],
                "id": clip["id"],
                "ok": True,
                "text": text,
                "sec": round(sec, 3),
                **counts,
            }
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wrote_cache = True
        except Exception as exc:  # noqa: BLE001
            rec = {
                "dataset": clip["dataset"],
                "id": clip["id"],
                "ok": False,
                "err": str(exc),
                "text": "",
                "sec": round(time.perf_counter() - t, 3),
            }
        records.append({**rec, "ref": clip["text"]})
    backend.close()

    summary = summarize(records)
    report = {
        "schema": "lstt-eval-v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tag": tag,
        "model": args.model,
        "model_fingerprint": fp,
        "backend": backend_name,
        "resolved_backend": resolved,
        "device": backend.device,
        "dtype": getattr(backend, "dtype", args.dtype),
        "style": args.style,
        "fixtures_hash": fixture_hash,
        "load_ms": round(load_ms, 1),
        "summary": summary,
        "clips": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, bucket in summary["datasets"].items():
        print(
            f"  {name:<12} clips={bucket['clips']:<3} ok={bucket['ok']:<3} failed={bucket['failed']:<2} "
            f"WER={bucket['wer'] * 100:6.2f}%  S={bucket['S']} D={bucket['D']} I={bucket['I']} N={bucket['N']}"
        )
    ov = summary["overall"]
    print(
        f"  {'overall':<12} clips={ov['clips']:<3} ok={ov['ok']:<3} failed={ov['failed']:<2} "
        f"WER={ov['wer'] * 100:6.2f}%"
    )
    print(f"wrote {out}" + (f" (cache: {cache_path.name})" if wrote_cache else ""))
    return 0 if ov["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
