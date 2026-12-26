"""Aggregate Phase-2 raw runs into baseline_raw.json + summary tables + WER / parity analysis."""

import json
import re
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
RES = ROOT / "results"

GROUND_TRUTH = {
    "Recording": open(ROOT / "recordings" / "recordingTests.txt", encoding="utf-8").read().split("\n\n")[0].split(". ", 1)[1].strip(),
    "Recording_2": open(ROOT / "recordings" / "recordingTests.txt", encoding="utf-8").read().split("\n\n")[1].split(". ", 1)[1].strip(),
    "Recording_3": open(ROOT / "recordings" / "recordingTests.txt", encoding="utf-8").read().split("\n\n")[2].split(". ", 1)[1].strip(),
    "Recording_4": open(ROOT / "recordings" / "recordingTests.txt", encoding="utf-8").read().split("\n\n")[3].split(". ", 1)[1].strip(),
}


def normalize_en(text: str) -> str:
    """Documented English dictation normalizer:
    lowercase; ₹45,000 -> '45000 rupees'; '%' -> ' percent'; '&' -> ' and ';
    drop commas inside numbers; hyphens/slashes/sentence punctuation -> spaces;
    collapse whitespace. Digits are NOT expanded to words (P95, 16.2, 38.5, 504 stay digits)."""
    t = text.lower()
    t = re.sub(r"₹\s*([\d,]+(?:\.\d+)?)", lambda m: m.group(1).replace(",", "") + " rupees", t)
    t = t.replace("₹", " rupees ")
    t = t.replace("%", " percent ").replace("&", " and ")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def wer_stats(ref: str, hyp: str):
    rn, hn = normalize_en(ref), normalize_en(hyp)
    out = jiwer.process_words(rn, hn)
    return {
        "wer": out.wer, "substitutions": out.substitutions, "deletions": out.deletions,
        "insertions": out.insertions, "hits": out.hits, "ref_words": len(rn.split()), "hyp_words": len(hn.split()),
        "ref_norm": rn, "hyp_norm": hn,
    }


def token_diffs(ref: str, hyp: str):
    """Word-level opcodes on normalized tokens (for human-readable error analysis)."""
    rn, hn = normalize_en(ref).split(), normalize_en(hyp).split()
    out = jiwer.process_words(" ".join(rn), " ".join(hn))
    ops = []
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            continue
        rt = rn[chunk.ref_start_idx:chunk.ref_end_idx]
        ht = hn[chunk.hyp_start_idx:chunk.hyp_end_idx]
        ops.append({"type": chunk.type, "ref": " ".join(rt), "hyp": " ".join(ht)})
    return ops


def med(xs):
    return float(np.median(xs)) if xs else None


def p95(xs):
    return float(np.percentile(xs, 95)) if xs else None


def load_suite(name):
    p = RES / f"suite_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def main():
    suites = {n: load_suite(n) for n in ["vulkan_verbatim", "vulkan_word", "vulkan_clean", "cpu"]}
    raw = {"suites": suites}
    summary = {"vulkan": {}, "cpu": {}, "accuracy": {}, "timestamps": {}, "clean": {}, "parity": {}}

    # ---- Vulkan verbatim ----
    for g in ["F16", "Q8_0"]:
        for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
            rs = sorted([r for r in suites["vulkan_verbatim"] if r["case"]["gguf_key"] == g and r["case"]["clip"] == clip],
                        key=lambda r: r["case"]["repeat"])
            assert len(rs) == 2, (g, clip, len(rs))
            audio_s = rs[0]["audio_s"]
            timed = [t for r in rs for t in r["timed"]]
            walls = [t["wall_ms"] for t in timed]
            stage = {k: [t["timings"][k] for t in timed] for k in ("mel_ms", "encode_ms", "decode_ms")}
            cold = [r["first_run"] for r in rs]
            vrams = [r["vram"] for r in rs if r.get("vram")]
            after_load = None
            for r in rs:
                d = r["devices_before"]["Vulkan0"]["memory_free"] - r["devices_after_load"]["Vulkan0"]["memory_free"]
                after_load = d if after_load is None else after_load
            texts = {t["text"] for t in timed}
            assert len(texts) == 1, (g, clip, texts)
            summary["vulkan"][f"{g}|{clip}"] = {
                "audio_s": audio_s, "model": g, "clip": clip,
                "load_wall_ms_runs": [r["load_wall_ms"] for r in rs],
                "load_wall_ms_med": med([r["load_wall_ms"] for r in rs]),
                "first_run_wall_ms": [c["wall_ms"] for c in cold],
                "first_run_med": med([c["wall_ms"] for c in cold]),
                "first_run_stage_med": {k: med([c["timings"][k] for c in cold]) for k in ("mel_ms", "encode_ms", "decode_ms")},
                "timed_n": len(timed),
                "warm_wall_ms_med": med(walls), "warm_wall_ms_min": min(walls), "warm_wall_ms_max": max(walls),
                "warm_wall_ms_p95": p95(walls),
                "warm_stage_ms_med": {k: med(v) for k, v in stage.items()},
                "warm_stage_ms_p95": {k: p95(v) for k, v in stage.items()},
                "rtf_med": med(walls) / (audio_s * 1000.0), "rtfx_med": audio_s * 1000.0 / med(walls),
                "vram_weights_mib_delta_memfree": after_load / 2**20,
                "vram_peak_worker_dedicated_mib": max(v["worker_dedicated_peak_bytes"] for v in vrams) / 2**20,
                "vram_peak_worker_shared_mib": max(v["worker_shared_peak_bytes"] for v in vrams) / 2**20,
                "vram_peak_adapter_dedicated_mib": max(v["adapter_dedicated_peak_bytes"] for v in vrams) / 2**20,
                "rss_peak_working_set_mib": max(t["rss"]["peak_working_set"] for t in timed) / 2**20,
                "rss_private_max_mib": max(r["rss_after_runs"]["private_bytes"] for r in rs) / 2**20,
                "text": next(iter(texts)),
            }

    # ---- CPU ----
    for g in ["Q8_0", "F16"]:
        for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
            r = [x for x in suites["cpu"] if x["case"]["gguf_key"] == g and x["case"]["clip"] == clip][0]
            audio_s = r["audio_s"]
            timed = r["timed"]
            walls = [t["wall_ms"] for t in timed]
            summary["cpu"][f"{g}|{clip}"] = {
                "audio_s": audio_s, "model": g, "clip": clip, "load_wall_ms": r["load_wall_ms"],
                "first_run_wall_ms": r["first_run"]["wall_ms"],
                "first_run_stage": r["first_run"]["timings"],
                "timed_n": len(timed), "warm_wall_ms_med": med(walls), "warm_wall_ms_p95": p95(walls),
                "warm_wall_ms_min": min(walls), "warm_wall_ms_max": max(walls),
                "warm_stage_ms_med": {k: med([t["timings"][k] for t in timed]) for k in ("mel_ms", "encode_ms", "decode_ms")},
                "rtf_med": med(walls) / (audio_s * 1000.0), "rtfx_med": audio_s * 1000.0 / med(walls),
                "rss_working_set_after_load_mib": r["rss_after_load"]["working_set"] / 2**20,
                "rss_peak_working_set_mib": max(t["rss"]["peak_working_set"] for t in timed) / 2**20,
                "rss_private_after_load_mib": r["rss_after_load"]["private_bytes"] / 2**20,
                "rss_private_max_mib": max(t["rss"]["private_bytes"] for t in timed) / 2**20,
                "threads": r["threads"], "text": timed[0]["text"],
            }

    # ---- Accuracy (verbatim, F16/Q8_0 Vulkan + CPU) ----
    for key, s in summary["vulkan"].items():
        g, clip = key.split("|")
        ref = GROUND_TRUTH[clip]
        st = wer_stats(ref, s["text"])
        st["errors"] = token_diffs(ref, s["text"])
        summary["accuracy"][f"vulkan_{key}"] = st
    for key, s in summary["cpu"].items():
        g, clip = key.split("|")
        ref = GROUND_TRUTH[clip]
        st = wer_stats(ref, s["text"])
        st["errors"] = token_diffs(ref, s["text"])
        summary["accuracy"][f"cpu_{key}"] = st

    # macro WER across the 4 clips (equal clip weight)
    for tag, prefix in [("vulkan_F16", "vulkan_F16|"), ("vulkan_Q8_0", "vulkan_Q8_0|"), ("cpu_Q8_0", "cpu_Q8_0|"), ("cpu_F16", "cpu_F16|")]:
        vals = [v["wer"] for k, v in summary["accuracy"].items() if k.startswith(prefix)]
        summary["accuracy"][f"macro_{tag}"] = float(np.mean(vals)) if vals else None
        tot = {"S": 0, "D": 0, "I": 0, "N": 0}
        for k, v in summary["accuracy"].items():
            if k.startswith(prefix) and "errors" in v:
                tot["S"] += v["substitutions"]; tot["D"] += v["deletions"]; tot["I"] += v["insertions"]; tot["N"] += v["ref_words"]
        if tot["N"]:
            summary["accuracy"][f"micro_{tag}"] = {"S": tot["S"], "D": tot["D"], "I": tot["I"], "N": tot["N"],
                                                   "wer": (tot["S"] + tot["D"] + tot["I"]) / tot["N"]}

    # ---- Parity ----
    for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
        a = summary["vulkan"][f"F16|{clip}"]["text"]
        b = summary["vulkan"][f"Q8_0|{clip}"]["text"]
        c = summary["cpu"][f"Q8_0|{clip}"]["text"]
        d = summary["cpu"][f"F16|{clip}"]["text"]
        summary["parity"][clip] = {"F16_vs_Q8_0_vulkan_exact": a == b, "F16_vs_cpu_Q8_0_exact": a == c,
                                   "F16_vs_cpu_F16_exact": a == d}

    # ---- Word timestamps overhead (vulkan) ----
    for g in ["F16", "Q8_0"]:
        for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
            w = [r for r in suites["vulkan_word"] if r["case"]["gguf_key"] == g and r["case"]["clip"] == clip][0]
            base = summary["vulkan"][f"{g}|{clip}"]
            wt = [t["wall_ms"] for t in w["timed"]]
            summary["timestamps"][f"{g}|{clip}"] = {
                "word_warm_wall_ms_med": med(wt), "word_warm_wall_ms_p95": p95(wt),
                "none_warm_wall_ms_med": base["warm_wall_ms_med"],
                "delta_ms_med": med(wt) - base["warm_wall_ms_med"],
                "delta_pct": 100.0 * (med(wt) - base["warm_wall_ms_med"]) / base["warm_wall_ms_med"],
                "word_stage_ms_med": {k: med([t["timings"][k] for t in w["timed"]]) for k in ("mel_ms", "encode_ms", "decode_ms")},
                "none_stage_ms_med": base["warm_stage_ms_med"],
                "n_words": w["timed"][0]["n_words"], "text_identical_to_none": all(t["text"] == base["text"] for t in w["timed"]),
                "vram_peak_worker_dedicated_mib": (w.get("vram") or {}).get("worker_dedicated_peak_bytes", 0) / 2**20,
            }

    # ---- Clean style ----
    for g in ["F16", "Q8_0"]:
        for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
            c = [r for r in suites["vulkan_clean"] if r["case"]["gguf_key"] == g and r["case"]["clip"] == clip][0]
            text = c["timed"][0]["text"]
            ref = GROUND_TRUTH[clip]
            summary["clean"][f"{g}|{clip}"] = {
                "text": text, "same_as_verbatim": text == summary["vulkan"][f"{g}|{clip}"]["text"],
                "wer_vs_verbatim_gt": wer_stats(ref, text)["wer"],
                "warm_wall_ms_med": med([t["wall_ms"] for t in c["timed"]]),
                "verbatim_warm_wall_ms_med": summary["vulkan"][f"{g}|{clip}"]["warm_wall_ms_med"],
            }

    # ---- failure fixtures ----
    fail = {}
    for fn in sorted((RES / "fail").glob("*.json")):
        fail[fn.stem] = json.loads(fn.read_text(encoding="utf-8"))
    raw["failure_modes"] = fail

    raw["first_ever_cold_probes"] = {}
    for pn in ["probe_f16_r2.json", "probe_q8_r2.json"]:
        pp = RES / pn
        if pp.exists():
            raw["first_ever_cold_probes"][pn] = json.loads(pp.read_text(encoding="utf-8"))
    (RES / "baseline_raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    (RES / "baseline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- print concise tables ----
    print("== Vulkan verbatim (warm median over timed runs) ==")
    print(f"{'model':5s} {'clip':13s} {'audio_s':>7s} {'load_ms':>8s} {'first_ms':>8s} {'warm_ms':>8s} {'p95':>7s} {'mel':>6s} {'enc':>7s} {'dec':>7s} {'RTFx':>6s} {'VRAMpk':>8s} {'shared':>6s} {'RSSpk':>6s}")
    for k, v in summary["vulkan"].items():
        print(f"{v['model']:5s} {v['clip']:13s} {v['audio_s']:7.2f} {v['load_wall_ms_med']:8.1f} {v['first_run_med']:8.1f} {v['warm_wall_ms_med']:8.1f} {v['warm_wall_ms_p95']:7.1f} "
              f"{v['warm_stage_ms_med']['mel_ms']:6.1f} {v['warm_stage_ms_med']['encode_ms']:7.1f} {v['warm_stage_ms_med']['decode_ms']:7.1f} {v['rtfx_med']:6.1f} "
              f"{v['vram_peak_worker_dedicated_mib']:8.1f} {v['vram_peak_worker_shared_mib']:6.1f} {v['rss_peak_working_set_mib']:6.1f}")
    print("\n== CPU (6 threads) ==")
    print(f"{'model':5s} {'clip':13s} {'audio_s':>7s} {'load_ms':>8s} {'first':>7s} {'warm_ms':>8s} {'p95':>7s} {'mel':>6s} {'enc':>7s} {'dec':>7s} {'RTFx':>6s} {'RSSpk':>7s} {'PrivMx':>7s}")
    for k, v in summary["cpu"].items():
        print(f"{v['model']:5s} {v['clip']:13s} {v['audio_s']:7.2f} {v['load_wall_ms']:8.1f} {v['first_run_wall_ms']:7.1f} {v['warm_wall_ms_med']:8.1f} {v['warm_wall_ms_p95']:7.1f} "
              f"{v['warm_stage_ms_med']['mel_ms']:6.1f} {v['warm_stage_ms_med']['encode_ms']:7.1f} {v['warm_stage_ms_med']['decode_ms']:7.1f} {v['rtfx_med']:6.1f} "
              f"{v['rss_peak_working_set_mib']:7.1f} {v['rss_private_max_mib']:7.1f}")
    print("\n== Accuracy (normalized WER) ==")
    for k, v in summary["accuracy"].items():
        if k.startswith("macro_") or k.startswith("micro_"):
            print(k, v if isinstance(v, float) else {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
        else:
            print(f"{k:24s} wer={v['wer']:.4f} S={v['substitutions']} D={v['deletions']} I={v['insertions']} N={v['ref_words']}")
    print("\n== Parity ==", json.dumps(summary["parity"], indent=1))
    print("\n== Word timestamps overhead ==")
    for k, v in summary["timestamps"].items():
        print(f"{k:22s} none={v['none_warm_wall_ms_med']:7.1f} word={v['word_warm_wall_ms_med']:7.1f} delta={v['delta_ms_med']:+7.1f}ms ({v['delta_pct']:+5.1f}%) "
              f"enc {v['none_stage_ms_med']['encode_ms']:.1f}->{v['word_stage_ms_med']['encode_ms']:.1f} dec {v['none_stage_ms_med']['decode_ms']:.1f}->{v['word_stage_ms_med']['decode_ms']:.1f} "
              f"words={v['n_words']} text_same={v['text_identical_to_none']} vram={v['vram_peak_worker_dedicated_mib']:.1f}")
    print("\n== Clean vs verbatim ==")
    for k, v in summary["clean"].items():
        print(f"{k:22s} same={v['same_as_verbatim']} wer_clean={v['wer_vs_verbatim_gt']:.4f} warm={v['warm_wall_ms_med']:.1f} verb_warm={v['verbatim_warm_wall_ms_med']:.1f}")


if __name__ == "__main__":
    main()
