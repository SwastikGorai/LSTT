#!/usr/bin/env python3
"""Timing baseline for any model: load time, warm p50/p95 latency, RTF/RTFx, peak VRAM.

Examples:
  uv run python bench/bench_model.py --model models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf \
      --backend custom --tag base_q8_custom
  # Colab (BF16 HF reference):
  python bench/bench_model.py --model CohereLabs/cohere-transcribe-2.0-nano --backend hf --dtype bf16 \
      --root <fixture_root> --tag base_hf_bf16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_common as mc  # noqa: E402


def _stage_summary(values: list[float]) -> dict:
    return {"p50": round(mc.median(values), 3), "min": round(min(values), 3), "max": round(max(values), 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="GGUF path or HF model id/dir")
    ap.add_argument("--backend", choices=("auto", "hf", "stock", "custom"), default="auto")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="HF only")
    ap.add_argument("--revision", default=mc.HF_REVISION, help="HF revision pin")
    ap.add_argument("--style", default="verbatim")
    ap.add_argument("--manifest", default=str(mc.FIXTURES))
    ap.add_argument("--root", default=str(mc.ROOT))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args(argv)

    clips = mc.load_fixture_clips(Path(args.manifest), Path(args.root), include_personal=False, timing_only=True)
    tag = args.tag or Path(args.model).stem or args.model.replace("/", "_")
    out = Path(args.out) if args.out else mc.BASELINE_OUT / f"timing_{tag}.json"
    fp = mc.model_fingerprint(args.model, args.backend, args.dtype, args.revision)

    backend = mc.make_backend(args.model, args.backend, args.dtype, args.revision)
    load_ms = backend.load()
    resolved = getattr(backend, "engine_class", type(backend).__name__)
    print(
        f"[timing] model={args.model} backend={args.backend} resolved={resolved} device={backend.device} "
        f"dtype={getattr(backend, 'dtype', args.dtype)} load={load_ms:.0f}ms",
        flush=True,
    )

    first_pcm, _ = mc.read_wav(clips[0]["path"])
    for _ in range(args.warmups):
        backend.transcribe(first_pcm, args.style)
    if hasattr(backend, "_torch") and backend._torch is not None and backend.device == "cuda":
        backend._torch.cuda.reset_peak_memory_stats()

    results = []
    for clip in clips:
        pcm, audio_s = mc.read_wav(clip["path"])
        walls: list[float] = []
        stages: dict[str, list[float]] = {}
        for _ in range(args.runs):
            t0 = time.perf_counter()
            _, stage_ms = backend.transcribe(pcm, args.style)
            walls.append((time.perf_counter() - t0) * 1000.0)
            for name, val in stage_ms.items():
                stages.setdefault(name, []).append(float(val))
        p50 = mc.median(walls)
        clip_rec = {
            "id": clip["id"],
            "dataset": clip["dataset"],
            "audio_s": round(audio_s, 3),
            "wall_ms": {
                "p50": round(p50, 3),
                "p95": round(mc.p95(walls), 3),
                "min": round(min(walls), 3),
                "max": round(max(walls), 3),
                "runs": [round(w, 3) for w in walls],
            },
            "rtf": round(p50 / (audio_s * 1000.0), 4),
            "rtfx": round((audio_s * 1000.0) / p50, 1) if p50 else 0.0,
            "stages_ms": {name: _stage_summary(vals) for name, vals in stages.items()},
        }
        results.append(clip_rec)
        print(
            f"  {clip['id']:<12} {audio_s:5.1f}s p50={p50:8.1f}ms p95={mc.p95(walls):8.1f}ms "
            f"RTFx={clip_rec['rtfx']:7.1f}",
            flush=True,
        )

    peak_vram = backend.peak_vram_mib()
    backend.close()
    report = {
        "schema": "lstt-timing-v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tag": tag,
        "model": args.model,
        "model_fingerprint": fp,
        "backend": args.backend,
        "resolved_backend": resolved,
        "device": backend.device,
        "dtype": getattr(backend, "dtype", args.dtype),
        "style": args.style,
        "load_ms": round(load_ms, 1),
        "warmups": args.warmups,
        "runs": args.runs,
        "peak_vram_mib": round(peak_vram, 1) if peak_vram is not None else None,
        "clips": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
