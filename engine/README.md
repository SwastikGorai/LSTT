# engine/ — custom encoder-decoder (M1 + M2 + M3)

> quick note on what changed: m1 was porting the encoder + mel frontend to raw vulkan compute and
> checking it against stock dumps. m2 added the 4-layer decoder + greedy loop + tokenizer (12/12
> transcripts byte-identical to stock). m3 was the rx 5500m tuning pass: decoder step graph recorded
> once + mapped params/argmax buffers + packed qkv/gate-up, split-key cross attn, vec4 attention
> tiles, subgroup reductions in gemv/rmsnorm, Q8xQ8 int8-dot encoder gemm with shared activation
> quantisation. result: 4.67 s clip ~58 ms (target <=60 met, stock 126 ms), 34.8 s clip ~259 ms
> (stock 576 ms, target <=250 is ~4% off). 400 heldout clips: WER same as stock (4.25% monsoon,
> 12.33% svarah), 397/400 raw transcripts identical. the comments at the top of `src/main.cpp` and
> the other sources explain each round in a bit more detail.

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
  Transcript parity 12/12 byte-identical re-verified after all M3 changes. Encoder dump parity on the
  deep-layer chaos envelope: 41/48 tensors within 0.15 with the new attention order (deep block 18/23
  intermediates up to rel_l2 ~0.28; `--f32-gemm` fallback 48/48). Full 400-clip held-out WER
  regression still pending.
