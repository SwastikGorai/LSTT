# single-worker interleaved A/B benchmark for two engine builds.
# each process loads once, then runs warm encode (`--runs`) + warm decode/crosskv/mel (`--timing-runs`)
# and dumps a stage timing json; blocks alternate A/B order so drift hits both sides equally.
# usage: uv run python bench/bench_clips.py --a old.exe --b new.exe --blocks 2 --timing-runs 15
"""Interleaved single-worker A/B benchmark of two lstt_engine builds using the timing JSON."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "cohere-nano" / "cohere-transcribe-2.0-nano-Q8_0.gguf"
DEFAULT_CLIPS = [
    ROOT / "recordings" / "wav16k" / "Recording_2.wav",
    ROOT / "recordings" / "wav16k" / "Recording_3.wav",
    ROOT / "recordings" / "wav16k" / "Recording_4.wav",
    ROOT / "recordings" / "wav16k" / "Recording.wav",
]
STAGES = [
    "mel",
    "encode_gpu",
    "crosskv_gpu",
    "prefill_host",
    "decode_gen_host",
    "decode_total_host",
    "total_wall",
]


def run_once(exe: Path, shaders: Path, wav: Path, args, json_path: Path) -> dict:
    cmd = [
        str(exe),
        "--model",
        str(args.model),
        "--wav",
        str(wav),
        "--shaders",
        str(shaders),
        "--device",
        args.device,
        "--decode",
        "--style",
        args.style,
        "--runs",
        str(args.encode_runs),
        "--timing-runs",
        str(args.timing_runs),
        "--timing-json",
        str(json_path),
    ]
    r = subprocess.run(
        cmd, capture_output=True, text=True, timeout=args.timeout, check=False
    )
    if r.returncode != 0:
        raise RuntimeError(f"{exe.name} failed rc={r.returncode}: {r.stderr[-300:]}")
    rec = json.loads(json_path.read_text(encoding="utf-8"))
    txt = [ln for ln in r.stdout.splitlines() if ln.startswith("text: ")]
    rec["text"] = txt[0][6:] if txt else ""
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline exe")
    ap.add_argument("--b", required=True, help="candidate exe")
    ap.add_argument("--shaders-a", default=str(ROOT / "engine/build/shaders"))
    ap.add_argument("--shaders-b", default=str(ROOT / "engine/build/shaders"))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--clips", nargs="+", default=[str(c) for c in DEFAULT_CLIPS])
    ap.add_argument("--style", default="verbatim")
    ap.add_argument("--device", default="5500M")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--timing-runs", type=int, default=15)
    ap.add_argument("--encode-runs", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_ab.json"))
    args = ap.parse_args()
    args.model = Path(args.model)

    variants = {
        "a": (Path(args.a), Path(args.shaders_a)),
        "b": (Path(args.b), Path(args.shaders_b)),
    }
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "timing.json"
        for clip in args.clips:
            wav = Path(clip)
            per = {"a": [], "b": []}
            for block in range(args.blocks):
                order = ["a", "b"] if block % 2 == 0 else ["b", "a"]
                for key in order:
                    exe, shaders = variants[key]
                    per[key].append(run_once(exe, shaders, wav, args, tmp))
            summary = {}
            for key in ("a", "b"):
                st = {}
                for stage in STAGES:
                    vals = [
                        r["stages_ms"][stage]["p50"]
                        for r in per[key]
                        if stage in r["stages_ms"]
                    ]
                    st[stage] = statistics.median(vals) if vals else None
                summary[key] = {
                    "fingerprint": per[key][0]["fingerprint"],
                    "tokens": per[key][0]["tokens"],
                    "stages_p50_ms": st,
                    "stages": {
                        s: [r["stages_ms"][s] for r in per[key] if s in r["stages_ms"]]
                        for s in STAGES
                    },
                }
                if any(r["text"] != per[key][0]["text"] for r in per[key]):
                    summary[key]["text_mismatch"] = True
            if per["a"][0]["text"] != per["b"][0]["text"]:
                summary["text_diff_ab"] = True
            results[str(wav)] = summary
            print(f"\n{wav.name}:")
            print(f"  {'stage':<20} {'A ms':>9} {'B ms':>9} {'delta':>9}")
            for stage in STAGES:
                a = summary["a"]["stages_p50_ms"][stage]
                b = summary["b"]["stages_p50_ms"][stage]
                if a is None or b is None:
                    continue
                print(f"  {stage:<20} {a:9.3f} {b:9.3f} {b - a:+9.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"config": vars(args) | {"model": str(args.model)}, "clips": results},
            indent=2,
        ),
        "utf-8",
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
