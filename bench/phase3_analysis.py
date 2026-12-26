"""Phase-3 analytics: decode/encode scaling fits, roofline, and lever estimates from Phase-2 data."""

import json
from pathlib import Path

import numpy as np

RES = Path("results")
summary = json.loads((RES / "baseline_summary.json").read_text(encoding="utf-8"))
model = json.loads((RES / "model_breakdown.json").read_text(encoding="utf-8"))
fits = model["encode_fits"]
clips = ["Recording_2", "Recording_3", "Recording_4", "Recording"]
tokens = [model["clips"][c]["output_tokens"] for c in clips]
audio_s = [model["clips"][c]["audio_s"] for c in clips]

PEAK_FP16_TFLOPS_BOOST = 9.265   # Wikipedia RX 5000 series table (boost 1645 MHz, 22 CU, 1408 shaders, 2x FP32 FMA)
PEAK_FP16_TFLOPS_BASE = 7.744    # base 1375 MHz
BW_GBS = 224.0                   # 128-bit GDDR6 @ 14 Gbps
RIDGE = PEAK_FP16_TFLOPS_BOOST * 1000 / BW_GBS

enc_lin_flops = model["flops"]["encoder_linear_flops_per_frame_all_layers"] + model["flops"]["pre_encode_flops_per_frame_est"]
dec_flops_tok = model["flops"]["decoder_flops_per_token"]
dec_w_f16 = model["weights_bytes"]["decoder_f16"]
dec_w_q8 = model["weights_bytes"]["decoder_q8"]
enc_w_f16 = model["weights_bytes"]["encoder_f16"]
enc_w_q8 = model["weights_bytes"]["encoder_q8"]


def linfit(xs, ys):
    a, b = np.polyfit(xs, ys, 1)
    pred = np.polyval([a, b], xs)
    ss_res = float(np.sum((np.array(ys) - pred) ** 2))
    ss_tot = float(np.sum((np.array(ys) - np.mean(ys)) ** 2))
    return {"slope": float(a), "intercept": float(b), "r2": 1 - ss_res / ss_tot if ss_tot else 1.0,
            "pred": [float(p) for p in pred]}


out = {"roofline_spec": {"fp16_tflops_boost": PEAK_FP16_TFLOPS_BOOST, "fp16_tflops_base": PEAK_FP16_TFLOPS_BASE,
                         "bandwidth_gbs": BW_GBS, "ridge_flops_per_byte": RIDGE,
                         "source": "Wikipedia Radeon RX 5000 series (cites AMD/TechPowerUp): RX 5500M 1408 shaders / 22 CU / 1375-1645 MHz boost / 4 GB GDDR6 128-bit 14 Gbps"},
       "decoder_fit": {}, "encoder_roofline": {}, "shares": {}, "levers": {}}

# ---------- decoder ms/token fits ----------
series = {
    "vulkan_F16": ([summary["vulkan"][f"F16|{c}"]["warm_stage_ms_med"]["decode_ms"] for c in clips], dec_w_f16, dec_flops_tok),
    "vulkan_Q8_0": ([summary["vulkan"][f"Q8_0|{c}"]["warm_stage_ms_med"]["decode_ms"] for c in clips], dec_w_q8, dec_flops_tok),
    "cpu_Q8_0": ([summary["cpu"][f"Q8_0|{c}"]["warm_stage_ms_med"]["decode_ms"] for c in clips], dec_w_q8, dec_flops_tok),
    "cpu_F16": ([summary["cpu"][f"F16|{c}"]["warm_stage_ms_med"]["decode_ms"] for c in clips], dec_w_f16, dec_flops_tok),
}
for name, (ys, wbytes, flops) in series.items():
    fit = linfit(tokens, ys)
    slope = fit["slope"]
    fit["obs_ms"] = ys
    fit["tokens"] = tokens
    fit["weights_bytes_per_token"] = wbytes
    fit["bw_floor_ms_per_token_at_224gbs"] = wbytes / (BW_GBS * 1e6)  # bytes / (GB/s) -> ms
    fit["effective_bandwidth_gbs"] = wbytes / (slope * 1e6)
    fit["effective_tflops_from_slope"] = flops / 1e9 / slope
    fit["pct_of_peak_bandwidth"] = 100.0 * fit["effective_bandwidth_gbs"] / BW_GBS
    fit["tokens_per_s_slope"] = 1000.0 / slope
    out["decoder_fit"][name] = fit

# ---------- encoder roofline ----------
for g in ["F16", "Q8_0"]:
    f = fits[g]
    slope = f["linear_slope_ms_per_frame"]
    out["encoder_roofline"][g] = {
        "fit_linear": f, "flops_per_frame": enc_lin_flops,
        "marginal_effective_tflops": enc_lin_flops / 1e9 / slope,
        "pct_of_boost_peak": 100.0 * (enc_lin_flops / 1e9 / slope) / PEAK_FP16_TFLOPS_BOOST,
        "pct_of_base_peak": 100.0 * (enc_lin_flops / 1e9 / slope) / PEAK_FP16_TFLOPS_BASE,
        "weights_bytes": enc_w_f16 if g == "F16" else enc_w_q8,
        "fixed_intercept_ms": f["linear_intercept_ms"],
        "intercept_share_pct_short_clip": 100.0 * f["linear_intercept_ms"] / summary["vulkan"][f"{g}|Recording_2"]["warm_stage_ms_med"]["encode_ms"],
        "intercept_share_pct_long_clip": 100.0 * f["linear_intercept_ms"] / summary["vulkan"][f"{g}|Recording"]["warm_stage_ms_med"]["encode_ms"],
        "modelled_attn_share_pct_long_clip": model["clips"]["Recording"]["encoder_attn_share_pct"],
    }

# ---------- wall-time shares ----------
for g in ["F16", "Q8_0"]:
    for c in clips:
        v = summary["vulkan"][f"{g}|{c}"]
        st = v["warm_stage_ms_med"]
        w = v["warm_wall_ms_med"]
        s = st["mel_ms"] + st["encode_ms"] + st["decode_ms"]
        out["shares"][f"vulkan_{g}|{c}"] = {
            "wall_ms": w, "mel_pct": 100 * st["mel_ms"] / w, "encode_pct": 100 * st["encode_ms"] / w,
            "decode_pct": 100 * st["decode_ms"] / w, "other_pct": 100 * (w - s) / w, "other_ms": w - s,
            "tokens": model["clips"][c]["output_tokens"],
        }

# ---------- lever estimates (analytic, from measured fits) ----------
q8 = out["decoder_fit"]["vulkan_Q8_0"]
f16 = out["decoder_fit"]["vulkan_F16"]
for g in ["F16", "Q8_0"]:
    dc = out["decoder_fit"][f"vulkan_{g}"]
    floor_ms_tok = dc["bw_floor_ms_per_token_at_224gbs"]
    for eff in (0.5, 0.7):
        target_ms_tok = floor_ms_tok / eff
        rows = {}
        for c, ntok in zip(clips, tokens):
            v = summary["vulkan"][f"{g}|{c}"]
            base_w = v["warm_wall_ms_med"]
            dec = v["warm_stage_ms_med"]["decode_ms"]
            new_dec = ntok * target_ms_tok
            new_w = base_w - dec + new_dec
            rows[c] = {"baseline_wall_ms": base_w, "decode_ms_baseline": dec, "decode_ms_target": new_dec,
                       "new_wall_ms": new_w, "wall_reduction_pct": 100 * (base_w - new_w) / base_w}
        out["levers"][f"L_decoder_persistent_{g}_eff{int(eff*100)}"] = {
            "target_ms_per_token": target_ms_tok, "floor_ms_per_token": floor_ms_tok, "rows": rows}
    # encoder: remove half of fixed intercept and raise marginal tflops to 4.0
    enc = out["encoder_roofline"][g]
    slope = enc["fit_linear"]["linear_slope_ms_per_frame"]
    inter = enc["fit_linear"]["linear_intercept_ms"]
    for label, new_slope, new_inter in [("enc_fixed_halved", slope, inter * 0.5), ("enc_marginal_4tflops", enc_lin_flops / 1e9 / 4.0, inter * 0.5)]:
        rows = {}
        for c in clips:
            T = model["clips"][c]["T_frames"]
            v = summary["vulkan"][f"{g}|{c}"]
            base_w = v["warm_wall_ms_med"]
            old_enc = v["warm_stage_ms_med"]["encode_ms"]
            new_enc = new_inter + new_slope * T
            rows[c] = {"baseline_encode_ms": old_enc, "new_encode_ms": new_enc, "new_wall_ms": base_w - old_enc + new_enc,
                       "wall_reduction_pct": 100 * (base_w - (base_w - old_enc + new_enc)) / base_w}
        out["levers"][f"L_encoder_{label}_{g}"] = {"new_slope_ms_per_frame": new_slope, "new_intercept_ms": new_inter, "rows": rows}

# combined best-case estimate for Q8_0: decoder 70% BW eff + encoder fixed halved + marginal 4 TFLOP/s
comb = {}
for c, ntok in zip(clips, tokens):
    v = summary["vulkan"][f"Q8_0|{c}"]
    base_w = v["warm_wall_ms_med"]
    T = model["clips"][c]["T_frames"]
    enc = out["encoder_roofline"]["Q8_0"]
    new_enc = enc["fit_linear"]["linear_intercept_ms"] * 0.5 + (enc_lin_flops / 1e9 / 4.0) * T
    new_dec = ntok * (q8["bw_floor_ms_per_token_at_224gbs"] / 0.7)
    new_w = v["warm_stage_ms_med"]["mel_ms"] + new_enc + new_dec + max(0.0, base_w - sum(v["warm_stage_ms_med"].values()))
    comb[c] = {"baseline_wall_ms": base_w, "new_wall_ms": new_w, "reduction_pct": 100 * (base_w - new_w) / base_w}
out["levers"]["combined_Q8_0_estimate"] = comb

# two-point latency + bandwidth decomposition of decoder (F16 vs Q8_0 at same token count)
d_f16 = out["decoder_fit"]["vulkan_F16"]
d_q8 = out["decoder_fit"]["vulkan_Q8_0"]
d_bytes = d_f16["weights_bytes_per_token"] - d_q8["weights_bytes_per_token"]
d_ms = d_f16["slope"] - d_q8["slope"]
marginal_bw = d_bytes / (d_ms * 1e6)
fixed_ms = d_q8["slope"] - d_q8["weights_bytes_per_token"] / (marginal_bw * 1e6)
out["decoder_two_point_model"] = {
    "delta_bytes_per_token": d_bytes, "delta_ms_per_token": d_ms,
    "marginal_streaming_bandwidth_gbs": marginal_bw, "pct_of_224gbs": 100.0 * marginal_bw / BW_GBS,
    "fixed_ms_per_token": fixed_ms,
    "interpretation": "decode_ms/token = fixed_ms + weights_bytes/streaming_bw; fixed ~1.5 ms/token is submit/sync/argmax-readback + small-kernel latency",
}

# timestamp heads bytes / share
out["timestamp_heads"] = {
    "ctc_mib": model["buckets"]["timestamp_ctc_head"]["f16_mib"],
    "boundary_mib": model["buckets"]["timestamp_boundary_head"]["f16_mib"],
    "total_mib": model["buckets"]["timestamp_ctc_head"]["f16_mib"] + model["buckets"]["timestamp_boundary_head"]["f16_mib"],
    "params": model["buckets"]["timestamp_ctc_head"]["params"] + model["buckets"]["timestamp_boundary_head"]["params"],
    "measured_word_ts_delta_pct": {k: v["delta_pct"] for k, v in summary["timestamps"].items()},
    "vram_peak_word_minus_none_mib": {k: v["vram_peak_worker_dedicated_mib"] for k, v in summary["timestamps"].items()},
}

(RES / "phase3_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

print("== Decoder fits (ms = intercept + slope * tokens) ==")
for k, v in out["decoder_fit"].items():
    print(f"{k:12s} slope={v['slope']:.3f} ms/tok intercept={v['intercept']:6.2f} ms R2={v['r2']:.4f} | bw_floor={v['bw_floor_ms_per_token_at_224gbs']:.3f} ms/tok eff_bw={v['effective_bandwidth_gbs']:.1f} GB/s ({v['pct_of_peak_bandwidth']:.1f}% of 224) eff={v['effective_tflops_from_slope']*1000:.0f} GF/s tok/s={v['tokens_per_s_slope']:.0f}")
print("\n== Encoder roofline ==")
for g, v in out["encoder_roofline"].items():
    print(g, f"slope={v['fit_linear']['linear_slope_ms_per_frame']:.4f} ms/frame intercept={v['fixed_intercept_ms']:.1f} ms marginal={v['marginal_effective_tflops']:.2f} TFLOP/s ({v['pct_of_boost_peak']:.1f}% boost, {v['pct_of_base_peak']:.1f}% base) intercept share short={v['intercept_share_pct_short_clip']:.1f}% long={v['intercept_share_pct_long_clip']:.1f}%")
print("\n== Shares ==")
for k, v in out["shares"].items():
    print(f"{k:22s} wall={v['wall_ms']:6.1f} mel={v['mel_pct']:4.1f}% enc={v['encode_pct']:5.1f}% dec={v['decode_pct']:5.1f}% other={v['other_pct']:4.1f}% ({v['other_ms']:.1f} ms) tokens={v['tokens']}")
print("\n== Levers ==")
for k, v in out["levers"].items():
    if k.startswith("L_decoder"):
        print(k, "target", round(v["target_ms_per_token"], 2), {c: f"{r['wall_reduction_pct']:.1f}%" for c, r in v["rows"].items()})
    elif k.startswith("L_encoder"):
        print(k, {c: f"{r['wall_reduction_pct']:.1f}%" for c, r in v["rows"].items()})
    else:
        print(k, {c: (round(r["new_wall_ms"], 1), f"{r['reduction_pct']:.1f}%") for c, r in v.items()})
print("\n== Decoder two-point model ==", json.dumps(out["decoder_two_point_model"]))
print("\n== Timestamp heads ==", json.dumps(out["timestamp_heads"], indent=1))
