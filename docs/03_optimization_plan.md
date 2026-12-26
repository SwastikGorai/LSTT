# 03 — Optimization Discovery & Ranked Roadmap

Inputs: `results/baseline_summary.json`, `results/model_breakdown.json`, `results/phase3_analysis.json`,
`docs/01_findings.md`, `docs/02_baseline.md`. All "measured" numbers are from Phase 2 on this laptop
(Radeon RX 5500M, driver 26.3.1, Vulkan 1.4.315, transcribe.cpp 0.6.0). Numbers marked **est.** are
analytic projections from those measurements; anything from external sources (fork blog, upstream docs)
is labelled **external**.

## 3.1 Microbenchmark status (fallback path)

`glslangValidator`, `glslc`, `rga`, `cmake`, `VULKAN_SDK` are all absent (see `docs/01_findings.md §1`).
Per the Phase-3 fallback rule nothing was installed; **shader microbenchmarks are UNVERIFIED** and the
planned harness/shape list is parked in `microbench/README.md`. Everything below is analytic roofline +
measured Phase-2 data. `rtfx`/`gflops` fit checks are in `results/phase3_analysis.json`.

## 3.2 Roofline & bottleneck diagnosis

### Roofline inputs

| Parameter | Value | Source |
|---|---:|---|
| RX 5500M CUs / shaders | 22 CU / 1408 | Wikipedia Radeon RX 5000 series table (cites AMD/TechPowerUp) |
| Clocks | 1375 MHz base / 1645 MHz boost | same |
| FP16 peak (packed FMA) | 7.744 TFLOP/s base / 9.265 TFLOP/s boost | same (2× FP32 3.872/4.632 TFLOP/s) |
| Memory | 4 GB GDDR6, 128-bit, 14 Gbps = **224 GB/s** | same |
| Ridge point | 34.6 (base) – **41.4 FLOP/byte** (boost) | computed |
| Actual clocks under inference | UNVERIFIED (no clock tool; laptop thermals/power limits) | — |

### What the Phase-2 numbers say

Decomposing `Result.timings` + `wall_ms` (medians):

| Config (Q8_0) | Clip | wall ms | mel % | encode % | decode % | other % | tokens | ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vulkan Q8_0 | Recording_2 4.67 s | 98.3 | 3.1 | 56.9 | 36.9 | 3.1 | 16 | — |
| Vulkan Q8_0 | Recording_3 9.15 s | 161.1 | 3.0 | 44.6 | 49.9 | 2.5 | 39 | — |
| Vulkan Q8_0 | Recording_4 19.39 s | 268.7 | 3.3 | 40.0 | 53.9 | 2.8 | 72 | — |
| Vulkan Q8_0 | Recording 34.82 s | 463.2 | 3.5 | 37.3 | **57.0** | 2.2 | 125 | — |
| Vulkan F16 | Recording 34.82 s | 516.4 | 2.8 | 30.5 | **63.9** | 2.8 | 125 | — |

**Decoder (dominant for ≥9 s clips) — latency-bound, not bandwidth-bound.**

| Backend/model | fit `decode_ms = a + b·tokens` | R² | ms/token | weights bytes/token | effective BW | bandwidth floor @224 GB/s | effective GFLOP/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Vulkan F16 | 1.99 + 2.606·tok | 0.9993 | **2.606** | 167.8 MB (160.05 MiB) | 64.4 GB/s (28.7%) | 0.749 ms | 64 |
| Vulkan Q8_0 | −0.46 + 2.093·tok | 0.9983 | **2.093** | 89.2 MB (85.05 MiB) | 42.6 GB/s (19.0%) | **0.398 ms** | 80 |
| CPU Q8_0 (6 thr) | 10.08 + 4.255·tok | 0.9994 | 4.255 | 89.2 MB | 21.0 GB/s | — | 39 |
| CPU F16 | −5.87 + 11.495·tok | 0.9992 | 11.495 | 167.8 MB | 14.6 GB/s | — | 15 |

Two-point decomposition (F16 vs Q8_0, same runtime/graph): **fixed 1.51 ms/token + streaming at
153.2 GB/s marginal (68.4% of 224 GB/s peak)**. Interpretation:

- Weight streaming itself already runs at ~68% of peak (reasonable for ggml-vulkan mat-vec kernels).
- The **1.51 ms/token fixed cost** (single-token static graph, ~30+ small dispatches/layer, per-token
  `argmax` int32 readback = host↔GPU sync; see `docs/01_findings.md §4.2`) is the bottleneck. It is why
  halving decoder weight bytes (F16→Q8_0) only cuts per-token time by 20% (2.61→2.09 ms) instead of ~50%.
- Consequence: Q4 decoder weights (≈45 MB) would only save the streaming term (0.58→0.29 ms/token ≈ 14%
  of decode today), not the fixed cost. **Persistent decode + fusing is the lever with the largest headroom.**
- Output-token counts (tokenizer on the model's own outputs): 16 / 39 / 72 / 125 for 4.67 / 9.15 / 19.39 /
  34.82 s (≈3.4–4.3 tokens/s of audio). Decoder FLOPs 2.68–20.97 GFLOP per clip (167.8 MFLOP/token, LM head
  = 20.0%). KV cache F16: 8 KiB/token ×4 layers GQA (4 kv heads × 128 dim) → 1.0 MiB at 128 tokens;
  cross-attn K/V (precomputed once by stock runtime) = 3.56 MB F16 at T=435. Neither is a memory problem.

**Encoder — fixed overhead on short clips, ~25–28% of FP16 peak in the marginal term.**

| Model | fit `encode_ms = c + b·T` (T = 12.5×audio_s) | R² | marginal TFLOP/s | % of boost peak | fixed c share (4.67 s / 34.8 s) |
|---|---|---:|---:|---:|---|
| F16 | 37.3 + 0.2782·T | 0.9997* | **2.57** | 27.7% (33.2% of base) | **70.4% / 23.7%** |
| Q8_0 | 36.3 + 0.3098·T | 0.9996* | **2.31** | 24.9% (29.8% of base) | **64.8% / 21.0%** |

*linear fit matches the four clip medians within ±1.5 ms (`results/model_breakdown.json → encode_fits`).
T = subsampled encoder frames (58, 114, 242, 435).

- Encoder FLOPs per clip: 41.7 / 82.4 / 177.2 / 324.7 GFLOP (attention only 0.60% / 1.16% / 2.44% / 4.30%;
  708.1 MFLOP per frame for the 24 blocks + 6.29 MFLOP pre-encode projection). Effective clip-average
  throughput 0.79–2.06 TFLOP/s (F16) / 0.75–1.88 (Q8_0).
- Weight streaming is not the encoder bottleneck: 685.6 MiB F16 (Q8_0 365.7 MiB) read once per clip =
  3.1 ms (1.6 ms) at 224 GB/s — <2% of the 157 ms encode on the 34.8 s clip.
- The **~36–37 ms per-call fixed cost** is huge for push-to-talk (65–70% of encode on a 4.7 s clip).
  It is consistent with per-call graph build/alloc (fresh 31.7 MB sched buffer every run in the logs),
  host↔device uploads/syncs, and low parallelism for small T. GPU Engine counters during 30 back-to-back
  34.8 s runs show Compute 60–79% and Copy 5–10% (11 samples, `results/engine_utilization.txt`) → gaps
  between runs/submits, not a saturated GPU.
- Q8_0 encoder is 5–11% slower than F16 encoder (slope 0.310 vs 0.278 ms/frame; 172.8 vs 157.4 ms on 34.8 s), while Q8_0
  decoder is 20% faster (bandwidth) → **full Q8_0 wins total wall time by 5–11%** and uses 396–398 MiB
  less peak VRAM (see §3.3).

**Mel / host / VRAM / WDDM.**

- Mel: 3.0 / 4.9 / 8.8 / 16.2 ms (3% of wall), linear ≈ 0.44 ms per audio second. Not a lever.
- Host “other”: 3–14 ms (2.2–3.7%) → small.
- VRAM: Q8_0 peak 549→758 MiB, F16 946→1154 MiB (weights 502.9 / 897.9 MiB via `memory_free` delta,
  exact match to file tensor bytes + scratch 46–256 MiB). Shared memory is flat at 84.5 MiB (93.4 MiB with
  word timestamps on the longest clip) → **no spillover**. Adapter-total dedicated peaked at 2.49 GiB
  including ~1.3–1.4 GiB desktop. Both models satisfy <2 GB; Q8_0 has ~1.2 GB of headroom.
- Cold-start: first-ever run 3.83 s (F16, encode 2.57 s + decode 1.25 s of pipeline compilation) / 0.78 s
  (Q8_0); after driver cache warm, fresh-process first runs are 150–650 ms vs warm 98–463 ms (~45–100 ms
  pipeline-creation surcharge per process) and loads 0.75–0.83 s (Q8_0) / 1.2–1.35 s (F16). A true cold
  driver-cache test and GPU clock ramp are UNVERIFIED (no clock/thermal tool).

### Asymmetric precision on gfx1012 — does the CUDA playbook transfer?

- Device supports `shaderFloat16`, `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`,
  `VK_KHR_shader_integer_dot_product`, and ggml-vulkan reports `fp16: 1, int dot: 1` (RX 5500M) — both
  FP16-packed FMA and INT8 dot are available; **BF16 is not** (`bf16: 0`, no BF16 extension). `fp4: 0`,
  `matrix cores: none`.
- Measured: Q8_0 encoder is *slightly slower* than F16 (172.8 vs 157.4 ms on 34.8 s; 55.9 vs 52.9 ms on
  4.67 s) while Q8_0 decoder is faster (264 vs 330 ms; 36 vs 45 ms). So the asymmetric win here is
  **Q8_0 (or F16) encoder + Q8_0 decoder**, and it wins overall today (5–11% wall, −398 MiB).
- The CUDA claim "BF16 encoder + Q4 decoder is fastest, uniform Q4 slower than BF16 on the encoder"
  (Abdelkareem card, RTX 5090) does **not** transfer directly: BF16 cannot run natively on this Vulkan
  device, so the candidate asymmetric files (`BF16enc-Q4Kdec`, `OutlierSafe-Q4_K_M`) would fall back to
  CPU / not run — unverified without download, and structurally disadvantaged here.
- Outlier-safe surgery for **4-bit** encoders (keeping the 14 `down_proj` tensors in F16) is irrelevant to
  Q8_0: ggml Q8_0 stores per-block (32-weight) F16 scales, which already absorbs tensor-level dynamic range
  (the fp8 scales peaks are upstream per-tensor FP8 artifacts). Before paying any accuracy cost for a
  smaller encoder, remember external fork results: Nano encoder in 3 bits → +4.6% errors on clean and
  +4.3% on other (rejected); skipping encoder blocks → ≤7% faster for 6–14% more errors (rejected).
- The only precision levers worth testing later (after decoder latency is fixed) are a Q4_0 decoder
  (paysan mixed file, 486 MB, needs >300 MB approval) or 4-bit LM-head/kept-F16 outlier tensors via a
  custom quantizer — both currently without local evidence.

## 3.3 Zero-retraining surgery quantification

| Surgery | Status vs stock runtime | Exact savings (measured/model) | Verdict |
|---|---|---|---|
| Remove both timestamp heads (CTC layer 8 + boundary layer 18) | `--timestamps none` already skips compute, but **51.3 MiB F32** weights stay resident in the GGUF/Q8_0 model (13.45M params: CTC 43.90 + boundary 7.40 MiB; q8_0 bucket identical to F16) | 51.3 MiB VRAM/file; measured word-ts runtime penalty **+6.0–53.1 ms (+5.7–10.3%)** avoided when omitted; 0 ms saved in `none` mode | **Do it in custom engine** (English dictation, no timestamps) |
| Fold BN into depthwise k=9 conv | **Already done at load** by transcribe.cpp (`fuse_batch_norm`) | BN is 4×768 F32/block (12 KB/block, 288 KB total); folding removes only per-channel affine (~0.01% FLOPs) | Already captured; keep in custom engine load path |
| Prune non-English LM-head rows (other-script tokens) | Not in stock; needs custom head | 4,644 of 16,384 rows (28.3%) → **−9.07 MiB F16 / ≈−4.8 MiB Q8_0**; **−5.67% decoder weights read & FLOPs per token**; at bandwidth floor 0.398→0.375 ms/token; negligible under current 1.51 ms fixed overhead | **Defer / optional English-only build**; must keep 256 byte tokens (₹ needs `<0xE2><0x82><0xB9>`), all control tokens incl. ▁ 13764; breaks other 13 languages & auto-LID; validate on corpus |
| Hardcode English prompt `[13764,7,4,5,221|222,62]` | Stock assembles 6 pieces per run; prompt prefill is 6 tokens | No measurable time (sub-ms); fixes decode path & removes prompt parsing | **Trivial, do in custom engine** |
| Repetition / n-gram / energy stop | Stock has none → 512-token cap + `OUTPUT_TRUNCATED`; 5 s digital silence hallucinated a 10× "the" loop (124 ms) | Saves up to 500 tokens (~1.0 s at 2.09 ms/token) on looping clips; prevents hallucination waste | **Do a conservative energy gate + repetition stop**; measure WER delta |
| Precompute decoder cross-attn K/V once post-encoder | **Already done** in stock (`build_cross_kv_graph`) | Cross-KV = 3.56 MB F16 at T=435; transfer over PCIe ~0.67 MB encoder output (0.09 MB at 4.67 s) — negligible | Already captured |
| Alias gate+up packed weights / fold encoder Q bias into RoPE pos | **Already done** in stock (`packed (aliased, no copy)` 48/48 + 4/4; `fuse_encoder_q_bias`) | Load-time only; zero-copy | Already captured |
| 23 MB English CTC draft head (`paysan … nano-draft-en-Q8_0.gguf`) | Fork-only (`TRANSCRIBE_COHERE_V2_DRAFT`), English + verbatim + no word timestamps; stock binding `supports_spec_decode=False` | External claim (RTX 3060): Nano **−31% long / −39% short**, +30–38 MiB GPU, WER 1.599→1.599% test-clean. On our decoder, each verified draft token bypasses the 1.51 ms fixed per-token cost → structurally attractive **if** draft tokens are accepted often | **Conditional**: either build the fork (needs MSVC/CMake approval) or implement draft/verify in custom engine; verify draft acceptance & WER on our clips |
| Fused-kernel dispatch reduction (encoder block) | Stock: unfused ggml ops per block (**est.** ~25–30 dispatches ×24 ≈ 600–720/encode) | Fusing RMSNorm+SwiGLU+residual, QK-norm+RoPE, single-pass DW k=9, LDS FlashAttention → **est.** 3–5 dispatches/block (~75–120 total) | **Go** (custom engine); actual gfx1012 gain UNVERIFIED without microbench |
| Decoder placement: persistent Vulkan loop vs CPU AVX2 decode | CPU Q8_0 decode measured **4.255 ms/token** (6 threads) vs GPU 2.093 ms/token; GPU persistent-loop target 0.57–0.80 ms/token | CPU would be 2–7× slower than GPU; encoder output transfer 0.09–0.67 MB is negligible | **Keep decoder on GPU**; do not offload to CPU |
| Encoder subsampler scratch slicing | Stock allocates 236 MB sched buffer for 34.8 s; external fork claims −90–170 MiB via 4-slice subsampler | Saves ≤170 MiB peak VRAM (758→~590 MiB possible) | Low priority: 2 GB gate already met with >1.2 GB headroom |

## 3.4 Ranked roadmap

Gains are for the dictation profile (en, verbatim/clean, no timestamps) on this laptop; "measured" uses
Phase-2 numbers, "est." uses the analytic model in `results/phase3_analysis.json`.

| # | Optimization | Target bottleneck | Measured / Est. gain | VRAM delta | Accuracy risk | Go / No-Go |
|---:|---|---|---|---|---|---|
| 1 | **Q8_0 model as default; omit timestamp heads** (no engine build needed) | VRAM + decode bytes; head weights | **Measured**: −5–11% wall vs F16 (463 vs 516 ms on 34.8 s; 98 vs 104 ms on 4.67 s), 16/16 exact parity; dropping ts heads removes **51.3 MiB** (0 ms in `none` mode; avoids +6–10% & +1.8 MiB if ts ever requested) | −398 MiB vs F16 (peak 758 vs 1154 MiB); −51.3 MiB more without heads | None observed (4/4 clips, CPU/GPU parity; upstream Q8_0 LS-clean 1.59%) | **GO now** |
| 2 | **Persistent fused decoder loop** (1 submit/token or multi-token, GPU sampling, fused QKV/RoPE+KV/cross-attn/SwiGLU/LM-head+argmax, no per-token logits readback) | Per-token fixed 1.51 ms (submit/sync/small kernels) + 153 GB/s streaming | **Est.** decode 2.09→0.80 ms/tok (50% BW eff) = **−24 to −36% wall**, or →0.57 ms/tok (70% eff) = **−28 to −42% wall** (Q8_0); F16 similar (−20 to −38%) | Same (KV F16 8 KiB/token = 1 MiB @128); fewer host-visible staging buffers | Medium: greedy parity must stay exact; fusion/attention ordering can flip borderline tokens (fork saw 7 texts differ, +1 error on RTX 3060) | **GO — priority 1 for custom engine** |
| 3 | **Encoder fixed-overhead removal + fused encoder kernels** (persistent prebuilt graphs, preallocated/reused scratch, fused RMSNorm+SwiGLU+residual, QK-norm+RoPE, single-pass DW k=9, LDS FlashAttention, integer-dot Q8_0 GEMM) | 36–37 ms fixed per encode call (65–70% of 4.7 s encode, 21–24% of 34.8 s); marginal 2.31–2.57 TFLOP/s (25–28% of boost peak) | **Est.** halving fixed cost: −17% wall (4.67 s), −3% (34.8 s); marginal →4.0 TFLOP/s: −21% (4.67 s), −12% (34.8 s); both ≈ **−28% short / −17% long** (Q8_0). gfx1012 fusion gain UNVERIFIED (microbench blocked) | Scratch remains ~236 MiB (can slice subsampler later) | Medium: fused ops change rounding; must keep exact transcript parity vs F16/Q8_0 on fixtures | **GO** (after #2; microbench first once toolchain approved) |
| 4 | **Energy gate / VAD + conservative repetition stop** | Silence hallucination & loop waste | **Measured**: 5 s digital silence hallucinated 10× "the" loop (124 ms) vs noise empty; gate skips ~120 ms and removes hallucination; n-gram stop caps worst-case 512 tokens (~1.0 s) | 0 | Low if threshold conservative (quiet speech recall risk); repetition stop must not cut legitimate repeats (verbatim) | **GO (cheap guard)** |
| 5 | **English-only LM-head pruning** (keep all control + 256 byte tokens) | Decoder streaming bytes after fixed latency is gone | **Model**: −4.8 MiB Q8_0 / −9.07 MiB F16, **−5.67%** decoder weights read & FLOPs → **est.** ~5% decode time once bandwidth-bound (0.398→0.375 ms/tok floor) | −4.8 MiB (Q8_0) | Low for English-only if validated (₹ via bytes); breaks other 13 languages + auto-LID; must not drop byte/control rows chosen by sampling | **HOLD / conditional** (only if English-only build; corpus validation) |
| 6 | **Asymmetric Q4_0 decoder / Q4_K_M or draft-head** (downloads / fork build approval) | Decoder streaming bytes (Q4) or number of sequential passes (draft) | Q4 dec **est.** −6–8% wall after #2 (streaming 0.58→0.31 ms/tok); draft head **external** −31%/−39% (RTX 3060, Nano) — local UNVERIFIED | Q4 dec ≈ −40 MiB; draft +30–38 MiB (external) | Q4: medium (WER must be re-scored); draft: same WER claimed (1.599→1.599%), English/verbatim/no-ts only | **CONDITIONAL** — needs your approval for 486 MB download / fork build |
| 7 | **LoRA/DoRA Indian-English adaptation** (Phase 4) | Residual accuracy errors (see §3.5) | Not a speed lever; fork merges DoRA at load at zero inference cost (external) | +0 (merged weights) | Improves targeted errors; risk of overfitting/regression on general English | **PHASE 4** after engine parity |
| 8 | **Rejected**: encoder depth pruning / 3-bit encoder / CPU decoder offload | — | External: skip blocks ≤7% faster for 6–14% more errors; 3-bit enc +4.6% errors. **Measured**: CPU Q8_0 decode 4.255 ms/tok vs GPU 2.093 (2× slower) | — | High | **NO-GO** |

### Combined estimate (optimistic, Q8_0, still analytic)

Decoder at 70% of bandwidth peak (0.57 ms/token) + encoder fixed cost halved and marginal 4.0 TFLOP/s:

| Clip | Baseline Q8_0 wall | Est. custom wall | Reduction |
|---|---:|---:|---:|
| Recording_2 4.67 s | 98.3 ms | 43.7 ms | −55.5% |
| Recording_3 9.15 s | 161.1 ms | 69.6 ms | −56.8% |
| Recording_4 19.39 s | 268.7 ms | 118.6 ms | −55.9% |
| Recording 34.82 s | 463.2 ms | 193.2 ms | −58.3% |

These are upper-bound targets from the roofline, **not measured**; milestone gating should use the
conservative end (decoder 0.80 ms/tok, encoder fixed halved only).

## 3.5 Phase-4 candidate list (error-driven, from Phase 2)

16 normalized errors / 145 reference words (micro WER 11.03%, macro 8.78%); identical across F16/Q8_0/CPU:

| Error type | Instances (clip) | Assessment | Needed action |
|---|---|---|---|
| Indian proper nouns / place names | `Bengaluru→Bangalore` (R1), `Polars→Polar` (R3); `Mumbai`, `Priya`, `Rohan` correct | Domain lexicon variant vs true error; "Bengaluru" is a valid alternative name → likely domain prior | Lexicon post-correction or DoRA fine-tune with Indian English data |
| Tech jargon / acronyms | `asyncpg upserts→async PGFS` (R1), `QA→keyway` (R4), `psycopg2→PSYCOPG2` (casing only; normalized OK), `FastAPI→Fast API` (split, 2 errors) | Acronym segmentation & rare tech terms | LoRA/DoRA on dictated tech sentences; model exposes **no vocabulary/prompt biasing** (`supports(vocabulary)=False`, `context_prompt=False`, `instruct=False`) |
| Digits / identifiers | `142→from 42` (R4), `v2.4.1→version 2.4.1` (R4, 2 errors), `v2 dot yaml→v2.yaml` (R1, missing "dot"); `₹45,000`→"45,000 rupees", `38.5%`, `504`, `9:30 am` correct | Mostly formatting; one digit deletion | Numeric formatting policy in engine/app; fine-tune if persists |
| Function words / homophones | `after→of`, `threw→through` (R4) | Acoustic/Indian-English accent confusions | Fine-tune data should include minimal pairs; engine fixes won't help |
| Disfluency handling | `Umm→Um` (R3); clean drops `Um` | Spelling variant + style behavior—works | None (verbatim/clean both functional) |
| Noise / silence | Silence hallucinated loop; low noise empty | Needs gate | #4 energy gate/VAD |

Recommendation: **do not block the engine on fine-tuning.** Build the engine (levers #2–#4) first, since
speed/VRAM are deterministic while the residual 11% WER is dominated by 4–5 linguistic items; meanwhile
collect 30 min–2 h of Indian-English dictation audio + transcripts + a tech-term lexicon, then decide
whether a DoRA/LoRA fine-tune (fork supports `--adapter` zero-cost merge) or a lexicon post-corrector is
worth it. Encoder depth pruning is not an accuracy remedy (external evidence: 6–14% more errors).

## 3.6 Minimal MVP spec for the custom inference engine (proposal — not built)

**Scope**: single-user, single-utterance (3–30 s, 4–35 s supported) Indian-English dictation on RX 5500M
(gfx1012), Windows 11, emits text only (no timestamps). Keep `transcribe.cpp` Q8_0 as the fallback/reference.

- **Language**: **C++20** + CMake + MSVC (VS2019 `cl 14.29` is present; CMake and a SPIR-V compiler such
  as `glslc`/Vulkan SDK must be installed with approval). Rust 1.95 is installed but still needs a SPIR-V
  compiler and Vulkan crates; C++20 keeps zero-overhead reuse of the GGUF reader/ggml tensor layout ideas
  and simpler Direct2D-free Win32 integration.
- **Precision layout**: Q8_0 for all encoder/decoder linear GEMMs and the tied embedding/LM head
  (per-32-weight F16 block scales); keep depthwise k=9 weights, norms, biases F32 (as in GGUF);
  FP16 activation buffers with FP32 accumulation. **No timestamp heads** in file/VRAM (−51.3 MiB).
  Target weights ≈ 451 MiB; loaded once, copies into device-local memory (as stock does).
  Kernel variants measured against each other on gfx1012: `dotPacked4x8EXT` int8 dot for Q8_0 GEMMs vs
  `f16vec2` FMA dequant; RDNA1 has `shaderFloat16`, `16bit/8bit_storage`, `shader_integer_dot_product`,
  wave64 default with `VK_EXT_subgroup_size_control` (wave32 allowed).
- **Required fused kernels** (all validation-gated against stock Q8_0 output):
  1. Encoder pre-encode: 2–3 strided depthwise/pointwise stages + final 4096→768 projection, time-sliced
     to bound scratch.
  2. Encoder block: RMSNorm + QK-norm + RoPE fused; single-pass depthwise k=9 conv (BN folded at load);
     SwiGLU MLP (gate+up+SiLU*up+down+residual) fused; LDS FlashAttention for T ≤ ~438; packed QKV.
  3. Per-utterance: encoder final norm + `enc_dec_proj` (768→1024, F16) + cross-attention K/V precompute
     once (F16, 3.56 MB at T=435).
  4. **Persistent decoder** (the key kernel): one command buffer submission per token (or 2–4 tokens with
     verification), fused self-attn QKV+GQA RoPE+KV write, cross-attn (KV precomputed), SwiGLU FFN,
     LM-head Q8_0 GEMV + GPU argmax, double-buffered device→host token slot; no full-logits readback.
     Greedy only; EOS 3; 512-token cap + conservative n-gram repetition stop.
  5. Prompt: hardcoded `[13764,7,4,5,221,62]` (verbatim) / `[13764,7,4,5,222,62]` (clean); language en only.
  6. Front-end: keep CPU mel (measured 3–16 ms, 3% of wall) for MVP; optional energy gate before encode.
- **Targets / gates** (measured baselines in parentheses):
  - Warm 4.67 s clip **≤60 ms** (baseline Q8_0 98.3 ms; est. 44–72 ms); warm 34.82 s clip **≤250 ms**
    (baseline 463.2 ms; est. 193–300 ms).
  - First-run after driver cache warm **≤1.0 s** including load (baseline 0.78–1.5 s); first-ever cold
    run ≤5 s (baseline 3.8 s F16; Q8_0 0.78 s).
  - **Peak dedicated VRAM ≤1.0 GiB** for any 3–35 s clip (baseline Q8_0 758 MiB peak; hard gate <2.0 GiB),
    worker shared GPU memory ≤100 MiB (baseline 84.5 MiB, no spillover), RSS ≤300 MiB.
  - **Accuracy**: byte-identical transcripts vs stock Q8_0/F16 on all 4 recordings in both verbatim and
    clean modes (16/16 as today), identical on noise fixture, gated/empty on digital silence; no WER
    regression on the local pack (macro 0.0878) and exact greedy parity on a held-out set (Svarah/Monsoon
    subset, approval pending) before declaring parity.
  - No word timestamps in MVP.
- **Milestones**: M0 (toolchain + microbench, approvals) → M1 encoder port + parity → M2 persistent
  decoder + parity/gates → M3 fusion/scratch/energy gate → M4 optional LoRA/DoRA & lexicon.

## 3.7 Approval gates & open questions

1. SPIR-V compiler / Vulkan SDK + CMake install (required for any custom engine or microbenchmarks).
2. >300 MB downloads: `Q4_K_M` (335 MB), `paysan q8enc-q4dec` (486 MB), `model.safetensors` for PyTorch
   reference (912 MB); `OutlierSafe`/`BF16enc` (367/830 MB, likely CPU fallback here).
3. Fork source build (`PaysanCorrezien/cohere-vulkan` v0.6.0) for draft head / DoRA `--adapter` / flash
   attention experiments — needs MSVC + CMake approval; draft head itself is 23 MB (below gate) but
   unusable without the fork.
4. Svarah / Monsoon subset for held-out WER.
5. Is English-only acceptable (enables head pruning, prompt hardcode, dropping ts heads globally)?
