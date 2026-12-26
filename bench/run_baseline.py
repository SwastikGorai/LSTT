"""Orchestrate the Phase-2 baseline matrix: spawn worker.py fresh per case, sample VRAM concurrently."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable  # uv-managed .venv python (this script is run via `uv run python bench/run_baseline.py`)
WORKER = ROOT / "bench" / "worker.py"
SAMPLER = ROOT / "bench" / "vram_sampler.ps1"

MODELS = {
    "F16": "models/cohere-nano/cohere-transcribe-2.0-nano-F16.gguf",
    "Q8_0": "models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf",
}
CLIPS = ["Recording_2", "Recording_3", "Recording_4", "Recording"]  # short -> long


def run_case(name, gguf_key, clip, backend, device, *, runs, warmup, style, timestamps, threads=0, repeat=0):
    out_dir = ROOT / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{gguf_key}_{clip}_{backend}_{style}_{timestamps}"
    out = out_dir / f"{tag}.json"
    pidfile = out_dir / f"{tag}.pid"
    csvp = out_dir / f"{tag}.csv"
    for p in (out, pidfile, csvp):
        p.unlink(missing_ok=True)
    cmd = [PY, "-X", "utf8", str(WORKER), "--gguf", MODELS[gguf_key], "--backend", backend, "--device", device,
           "--clip", str(ROOT / "recordings" / "wav16k" / f"{clip}.wav"), "--runs", str(runs), "--warmup", str(warmup),
           "--style", style, "--timestamps", timestamps, "--threads", str(threads),
           "--label", tag, "--out", str(out), "--pidfile", str(pidfile)]
    log = open(out_dir / f"{tag}.log", "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    pid = None
    for _ in range(600):  # up to 30 s for pidfile
        if pidfile.exists():
            try:
                pid = int(pidfile.read_text().strip())
                break
            except ValueError:
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    samp = None
    if pid and backend == "vulkan":
        samp = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SAMPLER),
                                 "-WorkerPid", str(pid), "-OutCsv", str(csvp), "-IntervalMs", "10"],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rc = proc.wait()
    if samp is not None:
        try:
            samp.wait(timeout=20)
        except subprocess.TimeoutExpired:
            samp.kill()
    log.close()
    rec = {}
    if out.exists():
        rec = json.loads(out.read_text(encoding="utf-8"))
    vram = None
    if backend == "vulkan" and csvp.exists():
        rows = list(csv.DictReader(csvp.open(encoding="utf-8")))
        wded = [int(r["worker_dedicated_total"]) for r in rows]
        wshr = [int(r["worker_shared_total"]) for r in rows]
        # adapter rows for the LUID the worker actually used
        luids = {r["inst"] for r in rows if r["inst"]}
        for luid in luids:
            aded = [int(r["adapter_dedicated"]) for r in rows if r["inst"] == luid]
            ashr = [int(r["adapter_shared"]) for r in rows if r["inst"] == luid]
            if wded:
                ipeak = max(range(len(rows)), key=lambda i: int(rows[i]["worker_dedicated_total"]))
                vram = {
                    "worker_luid": luid,
                    "samples": len(rows),
                    "worker_dedicated_peak_bytes": max(wded),
                    "worker_dedicated_after_load_estimate_bytes": wded[0],
                    "worker_shared_peak_bytes": max(wshr),
                    "adapter_dedicated_peak_bytes": max(aded),
                    "adapter_shared_peak_bytes": max(ashr),
                    "adapter_dedicated_baseline_first_bytes": aded[0],
                }
    rec["vram"] = vram
    rec["sampler_rows"] = len(rows) if (backend == "vulkan" and csvp.exists()) else 0
    rec["returncode"] = rc
    rec["case"] = {"name": name, "gguf_key": gguf_key, "clip": clip, "backend": backend, "device": device,
                   "runs": runs, "warmup": warmup, "style": style, "timestamps": timestamps, "threads": threads,
                   "repeat": repeat, "wall_s": round(time.time() - t0, 2)}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    fr = rec.get("first_run", {})
    print(f"[{tag}] rc={rc} wall_s={rec['case']['wall_s']} load={rec.get('load_wall_ms', 0):.0f}ms "
          f"first={fr.get('wall_ms', 0):.0f}ms timed_n={len(rec.get('timed', []))} "
          f"vram_peak={(vram or {}).get('worker_dedicated_peak_bytes', 0)/2**20:.1f}MiB "
          f"shared={(vram or {}).get('worker_shared_peak_bytes', 0)/2**20:.1f}MiB", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["vulkan_verbatim", "vulkan_word", "vulkan_clean", "cpu"])
    ap.add_argument("--clips", default=",".join(CLIPS))
    args = ap.parse_args()
    clips = args.clips.split(",")
    suffix = "" if args.clips == ",".join(CLIPS) else "_partial"
    out_path = ROOT / "results" / f"suite_{args.suite}{suffix}.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["case"]["gguf_key"], r["case"]["clip"], r["case"]["backend"], r["case"]["style"],
             r["case"]["timestamps"], r["case"]["repeat"]) for r in results}
    for clip in clips:
        for gguf_key in (["F16", "Q8_0"] if args.suite != "cpu" else ["Q8_0", "F16"]):
            if args.suite == "vulkan_verbatim":
                for rep in (0, 1):
                    key = (gguf_key, clip, "vulkan", "verbatim", "none", rep)
                    if key in done:
                        continue
                    results.append(run_case("vulkan_verbatim", gguf_key, clip, "vulkan", "Vulkan0", runs=7, warmup=1,
                                            style="verbatim", timestamps="none", repeat=rep))
            elif args.suite == "vulkan_word":
                key = (gguf_key, clip, "vulkan", "verbatim", "word", 0)
                if key in done:
                    continue
                results.append(run_case("vulkan_word", gguf_key, clip, "vulkan", "Vulkan0", runs=5, warmup=1,
                                        style="verbatim", timestamps="word"))
            elif args.suite == "vulkan_clean":
                key = (gguf_key, clip, "vulkan", "clean", "none", 0)
                if key in done:
                    continue
                results.append(run_case("vulkan_clean", gguf_key, clip, "vulkan", "Vulkan0", runs=3, warmup=1,
                                        style="clean", timestamps="none"))
            elif args.suite == "cpu":
                key = (gguf_key, clip, "cpu", "verbatim", "none", 0)
                if key in done:
                    continue
                results.append(run_case("cpu", gguf_key, clip, "cpu", "CPU", runs=5, warmup=1,
                                        style="verbatim", timestamps="none", threads=6))
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
