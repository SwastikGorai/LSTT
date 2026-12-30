# engine/ — custom encoder-decoder (M1 + M2 + M3)

> quick note on what changed: m1 was porting the encoder + mel frontend to raw vulkan compute and
> checking it against stock dumps. m2 added the 4-layer decoder + greedy loop + tokenizer (12/12
> transcripts byte-identical to stock). m3 was the rx 5500m tuning pass: decoder step graph recorded
> once + mapped params/argmax buffers + packed qkv/gate-up, split-key cross attn, vec4 attention
> tiles, subgroup reductions in gemv/rmsnorm, Q8xQ8 int8-dot encoder gemm with shared activation
> quantisation. result: 4.67 s clip ~58 ms (target <=60 met, stock 126 ms), 34.8 s clip ~259 ms
> (stock 576 ms). 400 heldout clips: WER same as stock (4.25% monsoon, 12.33% svarah), 397/400 raw
> transcripts identical. round 2 after that: CPU mel frames threaded (49 -> 12 ms on the long clip,
> bit-identical output), fused rmsnorm/swiglu + Q8 quantize shaders (quant passes 194 -> 49), and
> `gemm_q8a` K-tile 64 + bank-conflict-free strided thread tile (encoder GEMMs 78 -> 61 ms).
> encode+decode now: Recording_2 51 ms (stock 126), Recording 142 -> 235 ms (stock 576), i.e. the
> 34.8 s clip is under the 250 ms target even with mel (~248 ms). round 3 (m4/m5): release raw gguf
> buffer (-503 MiB host) and skip unused raw decoder weights (-34 MiB vram), group independent
> dispatches, Q8xQ8 cross-K/V path (6-7 -> ~2.3 ms), batched 6-row prompt prefill (~6 -> ~2 ms) and
> a two-step decode graph (one submit per 2 tokens). encode+decode+crosskv warm now: Recording_2
> 37.0 ms, Recording 228.4 ms (+mel 2.5/12.9 ms). `--timing-json` dumps full stage stats and
> `--pipe-info` prints the driver's VGPR/ISA stats; `--single-step` keeps the old decode loop for
> A/B. the comments at the top of `src/main.cpp` and the other sources explain each round in a bit
> more detail.

Standalone C++20 + raw Vulkan 1.3 port of `cohere-transcribe-2.0-nano` Q8_0: mel -> 3-stage conv
subsampling -> 24 conformer encoder blocks -> enc->dec projection -> 4-layer GQA decoder (self-attn
KV cache, cross-attn over encoder frames, SwiGLU MLP) -> tied Q8_0 LM head -> greedy argmax loop ->
tokenizer decode. f32 activations, Q8_0 linears, CPU mel, GGUF weights loaded directly.
English only, single utterance, no timestamp heads / long-form chunking yet.

## Build

Requires the Vulkan SDK (`glslc`, headers, `vulkan-1.lib`; `VULKAN_SDK` or `--sdk`) and MinGW-w64
g++ (MSYS2, `--cxx` / `CXX`):

```powershell
uv run python engine/build.py
```

Output: `engine/build/shaders/*.spv` and `engine/build/lstt_engine.exe`.

## Run

```powershell
# encoder timing + parity (dumps from transcribe.cpp: TRANSCRIBE_DUMP_DIR / TRANSCRIBE_COHERE_V2_DUMP_LEVEL / TRANSCRIBE_DUMP_ALL_BLOCKS)
engine\build\lstt_engine.exe --model models\cohere-nano\cohere-transcribe-2.0-nano-Q8_0.gguf `
  --wav recordings\wav16k\Recording_2.wav --runs 3 [--ref results\dump_r2] [--profile]

# full transcript (default style verbatim; --style clean)
engine\build\lstt_engine.exe --model models\cohere-nano\cohere-transcribe-2.0-nano-Q8_0.gguf `
  --wav recordings\wav16k\Recording_2.wav --shaders engine\build\shaders --runs 1 --decode --style verbatim
```

- `--decode`: run decoder + greedy loop + tokenizer; prints `decoded: tokens=... ms=...`, `token_ids:`,
  `text: ...`.
- `--style verbatim|clean`: prompt style token (221/222); English token 62 from GGUF prompt metadata.
- `--f32-gemm`: fall back to the f32-activation dequant GEMM for encoder linears (default is the
  Q8xQ8 int8-dot path: `quant_q8` + `gemm_q8a`, `dotPacked4x8EXT`).
- `--ref <dir>`: compare encoder tensors against transcribe.cpp dumps; pass gate `rel_l2 <= --tol`
  (default 0.15, calibrated against stock CPU-vs-Vulkan drift; supports `enc.mel.in`,
  `enc.pre_encode.out`, `enc.block.{0,8,18,23}.*`, `enc.final`, `enc_dec_proj.out`).
- `--profile`: per-dispatch GPU timestamp breakdown; `--tol X`, `--device <substr>`, `--shaders`,
  `--runs N`.
- `--serve`: persistent process for the tray app: prints `{"ready":true,...}` on stdout (logs go to
  stderr), reads `<style>\t<wav path>` lines (s16 or float32 16 kHz mono WAV), replies with
  `{"ok":true,"text":...,"mel_ms":...,"encode_ms":...,"decode_ms":...,"wall_ms":...}`; `cancel` aborts
  the in-flight decode, `quit` exits. Model, weights, pipelines and pooled buffers persist between
  requests.

## Status

- M1 encoder: parity within the stock CPU-vs-Vulkan envelope on 6 clips (`docs/07_encoder_m1.md`).
- M2 decoder: full end-to-end transcripts byte-identical to stock Q8_0 on 12/12 runs (4 recordings x
  {verbatim, clean} + Monsoon/Svarah padded clips x 2; `docs/08_decoder_m2.md`).
- M3 (`docs/09_m3_optimizations.md`): persistent decoder step graph (dynamic token/pos buffer, packed
  QKV and gate||up, host-mapped argmax), split-key cross-attention, int8-dot encoder GEMM, tiled
  vec4 attention, subgroup reductions in gemv/rmsnorm, shared activation quantization, per-head
  workgroup norm/RoPE. Speed (warm, encode+decode): Recording_2 **57.9-59.1 ms** (stock 126.4; target
  <=60 ms met), Recording_3 92-94 ms (stock 216.6), Recording_4 159-160 ms (stock 307.4),
  Recording (34.82 s) **258-261 ms** (stock 576.3; target <=250 ms ~4% over).
  Transcript parity 12/12 byte-identical re-verified after all M3 changes. Encoder dump parity on
  Recording_2 vs `results/dump_r2`: 48/48 tensors within 0.15 (default int8 path and `--f32-gemm`
  fallback both 48/48). Full 400-clip held-out WER regression: WER identical to stock on both
  datasets (4.25% Monsoon, 12.33% Svarah), 397/400 raw transcripts identical
  (`docs/10_wer_regression.md`).
- M3 round 2 (`docs/11_encoder_round2.md`): threaded CPU mel (bit-identical), fused
  `rmsnorm_q8`/`swiglu_q8` quantize shaders, `gemm_q8a` K-tile 64 + bank-conflict-free strided tile.
  Encode+decode (warm): Recording_2 **51.1 ms** (stock 126.4), Recording_3 83.7 (216.6), Recording_4
  142.0 (307.4), Recording **235.4 ms** (576.3); mel 12.4 ms long / 2.0 ms short. Encoder parity
  48/48 tensors at tol 0.15, transcripts 12/12 byte-identical.
- M4/M5 round 3 (`docs/12_m4_m5.md`): release GGUF buffer (-503 MiB host), drop unused raw decoder
  weights (-34 MiB VRAM, arena 450.9 MiB), grouped barriers, Q8xQ8 cross-K/V (2.3 ms at T=436),
  batched 6-row prefill (~2.1 ms) + two-step decode graph. Encode+crossKV+decode (warm):
  Recording_2 **37.0 ms** (stock 126.4), Recording_3 68.5, Recording_4 127.2, Recording **228.4 ms**
  (+mel 12.9 ms -> 241.3 ms); 12/12 transcripts + token IDs identical to `--single-step`, held-out
  WER unchanged.
- Round 4 + tray-app integration: shared-V/shuffle-softmax encoder attention, subgroup decoder
  attention/reduce (single-chunk cross attn skips reduce), fused QK-norm+RoPE+KV-cache write,
  fused residual+RMSNorm (encoder also quantizes to Q8), 32x64 short-clip GEMM tile,
  `-O3 -ffp-contract=off`. Encode+crossKV+decode (warm): Recording_2 **34.2 ms**, Recording_3 67.1,
  Recording_4 124.5, Recording **225.6 ms**; mel 2.6/9.3 ms. `--serve` keeps model+weights+pipelines
  loaded across requests, recycles buffers between utterances, supports cancel and float32 WAV;
  tray app uses it via `src/lstt/engine.py` with lazy stock transcribe.cpp fallback for >35 s clips
  or unsupported models. 12/12 transcripts + single-step token IDs identical, 48/48 encoder parity,
  held-out WER unchanged (re-run on final build after the round-4 changes).
