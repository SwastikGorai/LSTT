"""Run one model/clip benchmark in a fresh process and emit JSON.

Usage:
  uv run python bench/worker.py --gguf PATH --backend vulkan --clip WAV
      [--device Vulkan0|auto] [--runs 5] [--warmup 1] [--style verbatim|clean]
      [--timestamps none|word] [--language en|auto] [--threads 0]
      [--out results/foo.json] [--hold 0]
"""

import argparse
import ctypes
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench._native as _native  # noqa: F401  (must run before transcribe_cpp import)
import transcribe_cpp


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, (
            w.getframerate(), w.getnchannels(), w.getsampwidth())
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def rss_bytes():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    class PMC_EX(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32)] + [(f"f{i}", ctypes.c_size_t) for i in range(10)]

    GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    # use PROCESS_MEMORY_COUNTERS_EX (has PrivateUsage)
    class PMCEX(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]
    c = PMCEX()
    c.cb = ctypes.sizeof(c)
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMCEX), ctypes.c_uint32]
    psapi.GetProcessMemoryInfo(GetCurrentProcess(), ctypes.byref(c), c.cb)
    return {"working_set": int(c.WorkingSetSize), "peak_working_set": int(c.PeakWorkingSetSize),
            "private_bytes": int(c.PrivateUsage)}


def snap_devices():
    out = {}
    for d in transcribe_cpp.backends():
        out[d.name] = {"description": d.description, "kind": d.kind, "device_type": d.device_type,
                       "memory_total": d.memory_total, "memory_free": d.memory_free}
    return out


def summarize(res):
    return {
        "text": res.text,
        "raw_text": res.raw_text,
        "language": res.language,
        "timestamp_kind": res.timestamp_kind,
        "n_tokens": len(res.tokens),
        "n_words": len(res.words),
        "n_segments": len(res.segments),
        "timings": {"load_ms": res.timings.load_ms, "mel_ms": res.timings.mel_ms,
                    "encode_ms": res.timings.encode_ms, "decode_ms": res.timings.decode_ms},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--backend", default="vulkan")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--style", default="verbatim")
    ap.add_argument("--timestamps", default="none")
    ap.add_argument("--language", default="en")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pidfile", default="", help="write os.getpid() here before loading the model")
    ap.add_argument("--hold", type=float, default=0.0, help="sleep after first run (seconds) for external sampling")
    args = ap.parse_args()

    if args.pidfile:
        Path(args.pidfile).parent.mkdir(parents=True, exist_ok=True)
        Path(args.pidfile).write_text(str(__import__("os").getpid()), encoding="utf-8")

    lang = None if args.language == "auto" else args.language
    pcm = read_wav(args.clip)
    rec = {
        "label": args.label, "gguf": args.gguf, "gguf_bytes": Path(args.gguf).stat().st_size,
        "backend": args.backend, "clip": args.clip, "audio_s": round(len(pcm) / 16000.0, 4),
        "style": args.style, "timestamps": args.timestamps, "language": args.language,
        "threads": args.threads, "runs": args.runs, "warmup": args.warmup,
        "devices_before": snap_devices(), "pid": __import__("os").getpid(),
        "t_start": time.time(),
    }

    dev = None
    if args.device != "auto":
        for d in transcribe_cpp.backends():
            if d.name == args.device:
                dev = d
    t0 = time.perf_counter()
    model = transcribe_cpp.Model(args.gguf, backend=args.backend, device=dev)
    rec["load_wall_ms"] = (time.perf_counter() - t0) * 1000.0
    rec["model_backend"] = model.backend
    rec["devices_after_load"] = snap_devices()
    rec["rss_after_load"] = rss_bytes()
    try:
        rec["model_device"] = repr(model.device)
    except Exception as exc:  # pragma: no cover
        rec["model_device"] = f"<error: {exc}>"

    sess = model.session(n_threads=args.threads)
    kw = dict(language=lang, transcript_style=args.style, timestamps=args.timestamps)

    def one(tag):
        t = time.perf_counter()
        try:
            res = sess.run(pcm, **kw)
        except transcribe_cpp.TranscribeError as exc:
            d = {"error": type(exc).__name__, "message": str(exc), "tag": tag}
            pr = getattr(exc, "partial_result", None)
            if pr is not None:
                d["partial"] = summarize(pr)
            d["wall_ms"] = (time.perf_counter() - t) * 1000.0
            d["rss"] = rss_bytes()
            d["devices_mid"] = snap_devices()
            return d
        w = (time.perf_counter() - t) * 1000.0
        d = summarize(res)
        d["wall_ms"] = w
        d["rss"] = rss_bytes()
        d["devices_mid"] = snap_devices()
        d["tag"] = tag
        return d

    rec["first_run"] = one("cold_first")
    if args.hold:
        time.sleep(args.hold)
    rec["warmups"] = [one("warmup") for _ in range(args.warmup)]
    rec["timed"] = [one("timed") for _ in range(args.runs)]
    rec["devices_after_runs"] = snap_devices()
    rec["rss_after_runs"] = rss_bytes()
    rec["t_end"] = time.time()
    sess.close()
    model.close()

    js = json.dumps(rec, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(js, encoding="utf-8")
    else:
        print(js)


if __name__ == "__main__":
    main()
