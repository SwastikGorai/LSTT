"""Exact parameter/byte/FLOP model of cohere-transcribe-2.0-nano from the local GGUF tables."""

import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

RES = Path("results")


def bucket(name: str) -> str:
    if name.startswith("frontend."):
        return "frontend_mel"
    if name.startswith("enc.pre_encode."):
        return "encoder_pre_encode"
    if name.startswith("enc.blocks."):
        return "encoder_blocks"
    if name == "enc.final_norm.weight" or name == "enc_dec_proj.weight":
        return "encoder_final_proj"
    if name == "dec.embed.token.weight":
        return "decoder_token_embed_tied_head"
    if name.startswith("dec.blocks."):
        return "decoder_blocks"
    if name == "dec.final_norm.weight":
        return "decoder_final_norm"
    if name.startswith("ts.ctc."):
        return "timestamp_ctc_head"
    if name.startswith("ts.boundary."):
        return "timestamp_boundary_head"
    return "other"


def load(fn):
    return json.loads((RES / fn).read_text(encoding="utf-8"))


def main():
    f16, q8 = load("gguf_F16.json"), load("gguf_Q8_0.json")
    t16 = {t["name"]: t for t in f16["tensors"]}
    t8 = {t["name"]: t for t in q8["tensors"]}
    assert set(t16) == set(t8)
    agg = OrderedDict()
    for name, a in t16.items():
        b = bucket(name)
        d = agg.setdefault(b, {"tensors": 0, "params": 0, "f16_bytes": 0, "q8_bytes": 0, "f16_dtypes": {}})
        d["tensors"] += 1
        d["params"] += a["n_elements"]
        d["f16_bytes"] += a["n_bytes"]
        d["q8_bytes"] += t8[name]["n_bytes"]
        d["f16_dtypes"][a["dtype"]] = d["f16_dtypes"].get(a["dtype"], 0) + a["n_bytes"]
    total_params = sum(d["params"] for d in agg.values())
    total_f16 = sum(d["f16_bytes"] for d in agg.values())
    total_q8 = sum(d["q8_bytes"] for d in agg.values())

    # exact sub-breakdown of encoder block & decoder block
    def sum_prefix(prefix, table):
        sel = [t for n, t in table.items() if n.startswith(prefix)]
        return {"tensors": len(sel), "params": sum(t["n_elements"] for t in sel), "bytes": sum(t["n_bytes"] for t in sel)}

    per_block = {
        "encoder": {
            "ff1": sum_prefix("enc.blocks.0.ff1.", t16),
            "ff2": sum_prefix("enc.blocks.0.ff2.", t16),
            "attn": sum_prefix("enc.blocks.0.attn.", t16),
            "conv": sum_prefix("enc.blocks.0.conv.", t16),
            "norms_total": sum(t16[n]["n_elements"] for n in t16 if n.startswith("enc.blocks.0.norm")),
            "all": sum_prefix("enc.blocks.0.", t16),
        },
        "decoder": {
            "self_attn": sum_prefix("dec.blocks.0.self_attn.", t16),
            "cross_attn": sum_prefix("dec.blocks.0.cross_attn.", t16),
            "ffn": sum_prefix("dec.blocks.0.ffn.", t16),
            "norms_total": sum(t16[n]["n_elements"] for n in t16 if n.startswith("dec.blocks.0.norm")),
            "all": sum_prefix("dec.blocks.0.", t16),
        },
    }
    pre_encode = [(n, t16[n]["shape"], t16[n]["n_elements"]) for n in t16 if n.startswith("enc.pre_encode.")]
    ts = [(n, t16[n]["shape"], t16[n]["n_elements"]) for n in t16 if n.startswith("ts.")]

    # ---- FLOP formulas ----
    E = {"d": 768, "layers": 24, "heads": 8, "head_dim": 96, "d_ff": 2304, "k_conv": 9, "conv_dw_ch": 768, "pw1_out": 1536}
    D = {"d": 1024, "layers": 4, "heads": 8, "kv_heads": 4, "head_dim": 128, "d_ff": 3072, "vocab": 16384, "max_pos": 4096}

    enc_block_flops_per_frame = {
        "ff1_ff2_swiglu": 2 * (2 * 3 * E["d"] * E["d_ff"]),  # 2 macaron FFNs, gate+up+down, 2 FLOPs/MAC
        "attn_projections": 2 * (4 * E["d"] * E["d"]),
        "conv_pointwise1": 2 * (E["d"] * 1536),
        "conv_pointwise2": 2 * (768 * E["d"]),
        "conv_depthwise_k9": 2 * (9 * 768),
    }
    enc_block_flops_per_frame_total = sum(enc_block_flops_per_frame.values())
    enc_linear_flops_per_frame = E["layers"] * enc_block_flops_per_frame_total
    enc_attn_qk_av_coeff = E["layers"] * 4 * E["d"]  # FLOPs = coeff * T^2
    pre_encode_flops_per_frame = 2 * (4096 * 768)  # final projection per subsampled frame (dominates pre_encode)

    dec_block_flops_per_token = {
        "self_attn_qkv_o": 2 * (D["d"] * D["d"] + 2 * D["d"] * (D["kv_heads"] * D["head_dim"]) + D["d"] * D["d"]),
        "cross_attn_qkv_o": 2 * (4 * D["d"] * D["d"]),
        "ffn_swiglu": 2 * (3 * D["d"] * D["d_ff"]),
    }
    dec_block_flops_per_token_total = sum(dec_block_flops_per_token.values())
    dec_flops_per_token = D["layers"] * dec_block_flops_per_token_total + 2 * D["d"] * D["vocab"]
    dec_head_flops_per_token = 2 * D["d"] * D["vocab"]

    kv_cache_bytes_per_token_f16 = D["layers"] * 2 * (D["kv_heads"] * D["head_dim"]) * 2
    cross_kv_bytes_per_frame_f16 = D["layers"] * 2 * D["d"] * 2  # K,V each d=1024 across 4 layers, f16

    # tokens in each clip's F16 output (to turn decode_ms into ms/token)
    summary = json.loads((RES / "baseline_summary.json").read_text(encoding="utf-8"))
    from tokenizers import Tokenizer
    ct = Tokenizer.from_file("models/cohere-nano/hf/tokenizer.json").compile()

    def tok_count(text):
        return len(ct.encode(text).ids)

    clip_tokens = {}
    for clip in ["Recording_2", "Recording_3", "Recording_4", "Recording"]:
        text = summary["vulkan"][f"F16|{clip}"]["text"]
        n_tok = tok_count(text)
        f16 = summary["vulkan"][f"F16|{clip}"]
        q8 = summary["vulkan"][f"Q8_0|{clip}"]
        audio_s = f16["audio_s"]
        T = int(round(audio_s * 100 / 8))  # subsampled frames at 12.5 fps
        enc_flops = T * (enc_linear_flops_per_frame + pre_encode_flops_per_frame) + enc_attn_qk_av_coeff * T * T
        dec_flops = n_tok * dec_flops_per_token
        clip_tokens[clip] = {
            "audio_s": audio_s, "T_frames": T, "output_tokens": n_tok,
            "output_tokens_per_s": n_tok / audio_s,
            "encoder_flops_gflop": enc_flops / 1e9,
            "encoder_attn_share_pct": 100.0 * (enc_attn_qk_av_coeff * T * T) / enc_flops,
            "decoder_flops_gflop": dec_flops / 1e9,
            "decoder_flops_share_pct": 100.0 * dec_flops / (enc_flops + dec_flops),
            "F16_encode_ms": f16["warm_stage_ms_med"]["encode_ms"], "F16_encode_effective_gflops": enc_flops / 1e6 / f16["warm_stage_ms_med"]["encode_ms"],
            "F16_decode_ms": f16["warm_stage_ms_med"]["decode_ms"], "F16_decode_ms_per_token": f16["warm_stage_ms_med"]["decode_ms"] / n_tok,
            "F16_decode_effective_gflops": dec_flops / 1e6 / f16["warm_stage_ms_med"]["decode_ms"],
            "Q8_encode_ms": q8["warm_stage_ms_med"]["encode_ms"], "Q8_encode_effective_gflops": enc_flops / 1e6 / q8["warm_stage_ms_med"]["encode_ms"],
            "Q8_decode_ms": q8["warm_stage_ms_med"]["decode_ms"], "Q8_decode_ms_per_token": q8["warm_stage_ms_med"]["decode_ms"] / n_tok,
            "Q8_decode_effective_gflops": dec_flops / 1e6 / q8["warm_stage_ms_med"]["decode_ms"],
        }

    # linear / quadratic fit of encode_ms vs T (F16 + Q8_0)
    Ts = np.array([clip_tokens[c]["T_frames"] for c in clip_tokens], dtype=float)
    fits = {}
    for g in ["F16", "Q8_0"]:
        ys = np.array([summary["vulkan"][f"{g}|{c}"]["warm_stage_ms_med"]["encode_ms"] for c in clip_tokens])
        lin = np.polyfit(Ts, ys, 1)
        quad = np.polyfit(Ts, ys, 2)
        fits[g] = {"linear_slope_ms_per_frame": float(lin[0]), "linear_intercept_ms": float(lin[1]),
                   "quad_a_ms_per_frame2": float(quad[0]), "quad_b_ms_per_frame": float(quad[1]), "quad_c_ms": float(quad[2]),
                   "lin_pred_ms": [float(v) for v in np.polyval(lin, Ts)], "obs_ms": [float(v) for v in ys], "T": [int(v) for v in Ts]}
    for g in ["F16", "Q8_0"]:
        slope = fits[g]["linear_slope_ms_per_frame"]
        fits[g]["marginal_encoder_tflops"] = enc_linear_flops_per_frame / 1e9 / slope  # GFLOP per frame / (ms/frame) = TFLOP/s

    # decoder roofline
    dec_weights_bytes_f16 = agg["decoder_blocks"]["f16_bytes"] + agg["decoder_token_embed_tied_head"]["f16_bytes"]
    dec_weights_bytes_q8 = agg["decoder_blocks"]["q8_bytes"] + agg["decoder_token_embed_tied_head"]["q8_bytes"]
    enc_weights_bytes_f16 = total_f16 - agg["frontend_mel"]["f16_bytes"] - agg["timestamp_ctc_head"]["f16_bytes"] - agg["timestamp_boundary_head"]["f16_bytes"] - dec_weights_bytes_f16
    enc_weights_bytes_q8 = total_q8 - agg["frontend_mel"]["q8_bytes"] - agg["timestamp_ctc_head"]["q8_bytes"] - agg["timestamp_boundary_head"]["q8_bytes"] - dec_weights_bytes_q8

    # tied head pruning (other-script rows from tokenizer audit)
    tok_audit = {}
    for line in (RES / "tokenizer_audit.txt").read_text(encoding="utf-8").splitlines():
        m = re.search(r"prunable other-script text rows: (\d+); kept rows: (\d+)", line)
        if m:
            tok_audit = {"prunable_rows": int(m.group(1)), "kept_rows": int(m.group(2))}
    vocab = D["vocab"]
    prune = tok_audit.get("prunable_rows", 0)
    head_prune = {
        "prunable_rows": prune, "kept_rows": vocab - prune,
        "f16_bytes_saved_mib": prune * D["d"] * 2 / 2**20,
        "decoder_weights_read_reduction_pct_f16": 100.0 * (prune * D["d"] * 2) / dec_weights_bytes_f16,
        "decoder_flops_reduction_pct": 100.0 * (prune * D["d"] * 2) / dec_flops_per_token,
    }

    out = {
        "total_params": total_params, "total_f16_bytes": total_f16, "total_q8_bytes": total_q8,
        "total_f16_mib": total_f16 / 2**20, "total_q8_mib": total_q8 / 2**20,
        "buckets": {k: {**v, "params_m": v["params"] / 1e6, "f16_mib": v["f16_bytes"] / 2**20, "q8_mib": v["q8_bytes"] / 2**20,
                        "share_params_pct": 100.0 * v["params"] / total_params} for k, v in agg.items()},
        "per_block": per_block,
        "pre_encode": pre_encode,
        "timestamp_tensors": ts,
        "encoder_model": E, "decoder_model": D,
        "flops": {
            "encoder_block_flops_per_frame_breakdown": enc_block_flops_per_frame,
            "encoder_block_flops_per_frame_total": enc_block_flops_per_frame_total,
            "encoder_linear_flops_per_frame_all_layers": enc_linear_flops_per_frame,
            "pre_encode_flops_per_frame_est": pre_encode_flops_per_frame,
            "encoder_attn_qk_av_flops_coeff_T2": enc_attn_qk_av_coeff,
            "decoder_block_flops_per_token_breakdown": dec_block_flops_per_token,
            "decoder_block_flops_per_token_total": dec_block_flops_per_token_total,
            "decoder_flops_per_token": dec_flops_per_token,
            "decoder_head_flops_per_token": dec_head_flops_per_token,
            "decoder_head_share_pct": 100.0 * dec_head_flops_per_token / dec_flops_per_token,
            "kv_cache_bytes_per_token_f16": kv_cache_bytes_per_token_f16,
            "kv_cache_bytes_128_tokens_f16": kv_cache_bytes_per_token_f16 * 128,
            "cross_kv_bytes_per_encoder_frame_f16": cross_kv_bytes_per_frame_f16,
        },
        "weights_bytes": {"encoder_f16": enc_weights_bytes_f16, "encoder_q8": enc_weights_bytes_q8,
                          "decoder_f16": dec_weights_bytes_f16, "decoder_q8": dec_weights_bytes_q8},
        "clips": clip_tokens,
        "encode_fits": fits,
        "head_prune_estimate": head_prune,
        "assumptions": [
            "T = round(audio_s * 100 / 8) subsampled frames (10 ms hop, 8x subsampling); actual padded T may differ slightly.",
            "FLOPs = 2 per MAC; encoder per-frame linear FLOPs = 24 layers * (2 macaron SwiGLU FFNs + 4 attn projections + conv pw1/pw2 + dw k=9) + pre_encode final 4096->768.",
            "Encoder attention QK^T+AV = 24 * 4 * d * T^2 FLOPs; RoPE, RMSNorm, qk-norm, BN, SiLU, bias adds are neglected (small).",
            "Decoder per token = 4 layers * (self-attn GQA q/k/v/o + cross-attn q/k/v/o + SwiGLU FFN) + tied LM-head 1024x16384 GEMV; attention over context/encoder frames is neglected (<~1% of GEMV FLOPs).",
            "Output token count per clip = HF tokenizer.json tokens of the model's own F16 output text (special/prompt tokens excluded).",
            "Q8_0 bytes include F32 norms/biases/timestamp heads as stored in the local Q8_0 GGUF.",
        ],
    }
    (RES / "model_breakdown.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"TOTAL params={total_params:,}  F16={total_f16/2**20:.2f} MiB  Q8_0={total_q8/2**20:.2f} MiB")
    print(f"{'bucket':34s} {'params':>12s} {'share%':>7s} {'F16 MiB':>8s} {'Q8_0 MiB':>8s}")
    for k, v in out["buckets"].items():
        print(f"{k:34s} {v['params']:12,d} {v['share_params_pct']:6.1f}% {v['f16_mib']:8.2f} {v['q8_mib']:8.2f}")
    print("\nper-block:")
    for k, v in per_block.items():
        print(" ", k, {kk: (vv if kk != "all" else vv) for kk, vv in v.items()})
    print("\nencoder block FLOPs/frame total:", enc_block_flops_per_frame_total, "x24 =", enc_linear_flops_per_frame)
    print("decoder FLOPs/token:", dec_flops_per_token, "head share %:", out["flops"]["decoder_head_share_pct"])
    print("encoder weights F16/Q8 MiB:", enc_weights_bytes_f16 / 2**20, enc_weights_bytes_q8 / 2**20,
          "| decoder F16/Q8 MiB:", dec_weights_bytes_f16 / 2**20, dec_weights_bytes_q8 / 2**20)
    print("\nclip analysis:")
    for c, v in clip_tokens.items():
        print(f"  {c:12s} T={v['T_frames']:3d} toks={v['output_tokens']:3d} enc={v['encoder_flops_gflop']:6.2f}GF ({v['encoder_attn_share_pct']:.2f}% attn) dec={v['decoder_flops_gflop']:6.2f}GF")
        print(f"      F16 enc={v['F16_encode_ms']:.1f}ms ({v['F16_encode_effective_gflops']:.0f} GF/s) dec={v['F16_decode_ms']:.1f}ms ({v['F16_decode_ms_per_token']:.2f} ms/tok, {v['F16_decode_effective_gflops']:.0f} GF/s)")
        print(f"      Q8  enc={v['Q8_encode_ms']:.1f}ms ({v['Q8_encode_effective_gflops']:.0f} GF/s) dec={v['Q8_decode_ms']:.1f}ms ({v['Q8_decode_ms_per_token']:.2f} ms/tok, {v['Q8_decode_effective_gflops']:.0f} GF/s)")
    print("\nencode fits:", json.dumps(fits))
    print("head prune:", head_prune)


if __name__ == "__main__":
    main()
