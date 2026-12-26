# 01 — Findings: Hardware, Model & Runtime Audit

Evidence-only audit for running `CohereLabs/cohere-transcribe-2.0-nano` (Apache-2.0, 456,018,823 params)
locally on a Windows laptop with AMD Radeon RX 5500M (`gfx1012` / Navi 14, 4 GB). Every number below was
produced by a command run in this session or read from a file on disk; external claims are attributed and
never mixed with measurements. Anything not measured is marked `UNVERIFIED` with the reason.

Reproduce helpers: `bench/inspect_gguf.py`, `bench/fetch_hf_meta.py`, `bench/tokenizer_audit.py`,
`bench/runtime_probe.py`, `bench/fp8_outliers.py`, `bench/model_stats.py`, `bench/_native.py`.
Raw artifacts: `results/gguf_F16.json`, `results/gguf_Q8_0.json`, `results/fp8_scales_stats.json`,
`results/tokenizer_audit.txt`, `results/runtime_probe.txt`, `results/model_breakdown.json`.

---

## 1. System audit

Commands: `Get-CimInstance Win32_OperatingSystem|Win32_Processor|Win32_VideoController`, `vulkaninfo`,
`Get-Command …`, `uv --version`, `uv python list`.

| Item | Measured value |
|---|---|
| OS | Microsoft Windows 11 Pro for Workstations, 10.0.22635 (64-bit) |
| CPU | AMD Ryzen 5 5600H with Radeon Graphics — 6 physical cores / 12 logical threads, max 3.30 GHz |
| RAM | 16,088,516 KiB visible (~15.3 GiB); ~2.4 GiB free at audit start (fluctuates) |
| Discrete GPU | **Radeon RX 5500M**, PCI `VEN_1002&DEV_7340`, driver `32.0.21043.5001` (2026-03-03), 4,278,190,080 B reported |
| Integrated GPU | AMD Radeon(TM) Graphics, `DEV_1638`, driver `31.0.21921.1000` (2024-08-19), 536,870,912 B reported |
| Virtual display | Parsec Virtual Display Adapter (no Vulkan device) |
| Python (uv env) | CPython 3.14.1 (`uv` managed), venv `.venv`, numpy 2.5.5, transcribe-cpp 0.6.0, tokenizers 1.0.1, jiwer 4.0.0, gguf 0.19.0 |

### Tool inventory

| Tool | Status |
|---|---|
| `uv` | 0.14.0 (`C:\Users\swast\.local\bin\uv.exe`) |
| `git` | 2.45.1.windows.1 |
| `ffmpeg` / `ffprobe` | 8.1.1-full_build (Gyan) |
| `vulkaninfo` | Vulkan Instance 1.4.309 (`C:\WINDOWS\system32\vulkaninfo.exe`) |
| `cmake` | **NOT FOUND** (neither PATH nor VS BuildTools CommonExtensions) |
| `cl.exe` | found only under VS **2019** BuildTools: `…\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64\cl.exe`; VS 2022 BuildTools dir exists but no `VC\Tools\MSVC` enumerated. Not on PATH. |
| `glslangValidator` / `glslc` | **NOT FOUND**; `VULKAN_SDK` unset; `C:\VulkanSDK` absent |
| `rga` (Radeon GPU Analyzer) | **NOT FOUND** |
| `ninja` | **NOT FOUND** |
| `rustc` / `cargo` | 1.95.0 (installed, unused) |

Consequence: per the Phase-3 fallback rule (do not install a SPIR-V compiler), shader microbenchmarks and
offline `rga` instruction inspection are **UNVERIFIED**; Phase 3 uses Phase-2 measurements + roofline.

---

## 2. Vulkan audit — Radeon RX 5500M

`vulkaninfo > %TEMP%\vulkan_full.txt`, parsed GPU0 section (`results/` not saved; rerun any time).
ggml-vulkan's own enumeration (`bench/runtime_probe.py`):

```
ggml_vulkan: 0 = Radeon RX 5500M (AMD proprietary driver) | uma: 0 | rebar: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 32768 | int dot: 1 | matrix cores: none
ggml_vulkan: 1 = AMD Radeon(TM) Graphics (AMD proprietary driver) | uma: 1 | rebar: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 0 | matrix cores: none
```

| Property | RX 5500M (GPU0) | iGPU (GPU1, for contrast) |
|---|---|---|
| `deviceType` | `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` | `INTEGRATED_GPU` |
| `apiVersion` | 1.4.315 (4211003) — Vulkan 1.4 | 1.3.260 (4206852) |
| `driverVersion` / `driverInfo` | 2.0.353 / **AMD proprietary driver 26.3.1** | 2.0.279 / 24.9.1 |
| `deviceID` | 0x7340 | 0x1638 |
| `subgroupSize` | **64** (wave64 default) | 64 |
| `subgroupSizeControl` (`VK_EXT_subgroup_size_control` rev 2) | **true**; min 32 / max 64; 6 stages; 10 ops; `requiredSubgroupSizeStages` 1 | — |
| `maxComputeSharedMemorySize` | 32,768 B (32 KiB) | 32,768 |
| `maxComputeWorkGroupInvocations` | 1024 | — |
| `maxComputeWorkGroupSize` | [1024, 1024, 1024] | — |
| `maxStorageBufferRange` | 4,294,967,295 (4 GiB−1) | — |
| `maxMemoryAllocationSize` | 0x80000000 (2 GiB) | — |
| `maxPushConstantsSize` | 256 B | — |
| `nonCoherentAtomSize` / `minMemoryMapAlignment` | 128 B / 64 B | — |
| `bufferImageGranularity` | 1 | — |
| `maxBoundDescriptorSets` | 32 | — |
| Extensions exposed | **184** | — |

Extension presence (GPU0):

| Extension | Present |
|---|---|
| `VK_EXT_subgroup_size_control` (rev 2) | YES |
| `VK_KHR_shader_float16_int8` | YES |
| `VK_KHR_16bit_storage` | YES |
| `VK_KHR_8bit_storage` | YES |
| `VK_KHR_shader_integer_dot_product` | YES |
| `VK_KHR_push_descriptor` (rev 2) | YES |
| `VK_KHR_cooperative_matrix` (rev 2) | YES (presence only; no matrix cores per ggml log) |
| `VK_KHR_shader_subgroup_uniform_control_flow`, `VK_KHR_shader_float_controls2`, `VK_KHR_shader_maximal_reconvergence`, `VK_KHR_shader_expect_assume`, `VK_KHR_shader_quad_control` | YES |
| `VK_EXT_shader_atomic_float`, `VK_EXT_shader_atomic_float2`, `VK_EXT_shader_module_identifier`, `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_KHR_maintenance5/6/7`, `VK_KHR_pipeline_binary`, `VK_EXT_pipeline_library` | YES |
| `VK_KHR_shader_bfloat16` / `VK_EXT_shader_bfloat16` | **NO** |
| `VK_KHR_shader_float8` | **NO** |

Enabled core features relevant to kernels (Vulkan 1.2 feature structs in `vulkaninfo`):

- `shaderFloat16 = true`, `shaderInt8 = true`, `shaderInt16 = true`, `shaderInt64 = true`, `shaderFloat64 = true`
- `storageBuffer16BitAccess = true`, `uniformAndStorageBuffer16BitAccess = true`, `storageInputOutput16 = true`,
  `storagePushConstant16 = false`
- `storageBuffer8BitAccess = true`, `uniformAndStorageBuffer8BitAccess = true`, `storagePushConstant8 = false`
- `shaderIntegerDotProduct = true`, `shaderSubgroupExtendedTypes = true`
- `shaderBufferFloat32AtomicMinMax = true`, `shaderBufferFloat32AtomicAdd = false`,
  `shaderBufferFloat16Atomics/AtomicAdd/AtomicMinMax = false`, `shaderBufferInt64Atomics = true`

### Memory heaps & Resizable BAR

| Heap | Size | Budget at audit | Flags | Meaning |
|---|---|---|---|---|
| 0 | 4,009,754,624 B (3.73 GiB) | 3.15 GiB | `DEVICE_LOCAL`, `MULTI_INSTANCE` | dedicated GDDR6 (VRAM) |
| 1 | 8,237,285,376 B (7.67 GiB) | 7.04 GiB | none | host-visible system RAM (shared) |
| 2 | 268,435,456 B (256 MiB) | 216.27 MiB | `DEVICE_LOCAL`, `MULTI_INSTANCE` | 256 MiB device-local host-visible aperture |

Memory types: heap 0 has `DEVICE_LOCAL`-only types (0x1) and `DEVICE_LOCAL|DEVICE_COHERENT|DEVICE_UNCACHED`
(0xc1); **no host-visible device-local type in heap 0**. The only `HOST_VISIBLE|HOST_COHERENT|DEVICE_LOCAL`
(0x7) type is on heap 2 (256 MiB). Together with ggml-vulkan's `rebar: 0` this shows **full Resizable BAR
(VRAM host-visible window) is not exposed**; the BAR window is 256 MiB. This matters for uploads/staging
but not for our VRAM budget (see Phase 2).

---

## 3. Model inspection

### 3.1 Local GGUFs (no download)

`uv run python bench/inspect_gguf.py models/cohere-nano/cohere-transcribe-2.0-nano-F16.gguf results/gguf_F16.json`
(and Q8_0).

| File | Bytes | Tensors | Tensor data | dtypes |
|---|---|---|---|---|
| `cohere-transcribe-2.0-nano-F16.gguf` | 941,902,880 (898.3 MiB) | 915 | 897.1 MiB | 335×F16 (842.5 MiB) + 580×F32 (54.57 MiB) |
| `cohere-transcribe-2.0-nano-Q8_0.gguf` | 527,797,280 (503.3 MiB) | 915 | 502.2 MiB | Q8_0 linears + same F32 norms/biases/timestamp heads |

GGUF metadata (`general.architecture = cohere_v2`, `general.license = apache-2.0`, 14 languages):

- **Frontend**: mel 128 bins, 16 kHz, `n_fft 512`, `win_length 400`, `hop_length 160`, Hann, per-feature
  normalize (eps 1e-5), pre-emphasis 0.97, `f_min 0`, `f_max 8000`, slaney scale/norm, `log_zero_guard`
  5.96e-8, `dither 0.0` (processor_config says reference dither 1e-5).
- **Encoder**: 24 layers, d_model 768, 8 heads, head_dim 96, d_ff 2304, `swiglu_silu`, **two Macaron FFNs per
  block** (ff1 + ff2), MLP bias true, `ffn_residual_scale 0.5`, RMSNorm (eps 2.44e-10), qk-norm true, RoPE
  neox theta 10000, max positions 5000, **conv_kernel 9**, conv bias true, conv BN eps 1e-5, subsampling
  factor 8, channels 256, subsampling kernel 3, stride 2, `max_audio_clip_s 35.0`.
- **Decoder**: 4 layers, d_model 1024, 8 heads, **4 KV heads (GQA 2:1)**, head_dim 128, cross-attn 8 heads,
  d_ff 3072, SwiGLU, no biases, qk-norm, RMSNorm, RoPE theta 10000, **max positions 4096**, **vocab 16384**,
  **`tied_head = True`** (only `dec.embed.token.weight` exists — no separate LM-head tensor),
  `decoder_start_token_id 13764`.
- **Generation defaults**: greedy, `max_length 512`.
- **Chunking**: `chunk.max_audio_clip_s 35.0`, `overlap_s 5.0` (runtime energy chunker cuts at the
  lowest-energy 100 ms window in the last 5 s before 35 s; pieces do not overlap), `energy_window_samples 1600`.
- **Timestamp heads**: CTC on encoder layer **8** (`ts.ctc.weight [768, 14965]`, blank 14964, vocab 14964);
  boundary head on layer **18**: hidden 256, kernel 5, dilations [1,2,4,8], mel_proj kernel 5, group-norm
  (1 group, eps 1e-5, GELU-erf), 4 dilated blocks, classifier 256→2, `ts.subsampling_factor 8`,
  `window_frames 48`, `penalty 0.05`, `min_duration_frames 6`.
- **Prompt**: template `['▁', '<|startofcontext|>', '<|startoftranscript|>', '<|pnc|>',
  '<|{transcript_mode}|>', '<|{language}|>']`; prefix ids `[13764, 7, 4, 5]`; auto language 21; transcript
  styles `['verbatim', 'clean']` ids `[221, 222]`; **default transcript style = verbatim**; language token
  ids: ar 28, de 76, el 77, en 62, es 169, fr 69, it 97, ja 98, ko 110, nl 60, pl 148, pt 149, vi 194, zh 50.
- Frontend tensors: `frontend.mel_filterbank [257,128]` F32, `frontend.window [400]` F32.

### 3.2 Parameter & byte breakdown (computed from GGUF tables)

`uv run python bench/model_stats.py` → `results/model_breakdown.json`.

| Component | Params | Share | F16 MiB | Q8_0 MiB |
|---|---:|---:|---:|---:|
| `frontend_mel` (filterbank+window) | 33,296 | 0.0% | 0.13 | 0.13 |
| `encoder_pre_encode` (5 convs + 4096→768 proj) | 3,285,760 | 0.7% | 6.53 | 3.72 |
| `encoder_blocks` (24 layers) | 354,562,560 | 77.8% | 677.55 | 361.14 |
| `encoder_final_proj` (final_norm + enc_dec_proj 768→1024) | 787,200 | 0.2% | 1.50 | 0.80 |
| `decoder_token_embed_tied_head` [1024, 16384] | 16,777,216 | 3.7% | 32.00 | 17.00 |
| `decoder_blocks` (4 layers) | 67,123,200 | 14.7% | 128.05 | 68.05 |
| `decoder_final_norm` | 1,024 | 0.0% | 0.00 | 0.00 |
| `timestamp_ctc_head` (weight F32 + bias) | 11,508,085 | 2.5% | 43.90 | 43.90 |
| `timestamp_boundary_head` (F32) | 1,940,482 | 0.4% | 7.40 | 7.40 |
| **Total** | **456,018,823** | 100% | **897.07** | **502.15** |

Per-block detail:

- Encoder block (33 tensors, 14,773,440 params = 28.19 MiB F16): ff1 5,313,792 (gate/up/down 768→2304 each +
  F32 biases/norm), ff2 5,313,792, attention 2,360,256 (linear_q/k/v/out 768×768 + out bias + q/k norm 96),
  conv 1,782,528 (pointwise1 768×1536 + bias, depthwise 9×1×768 + bias, BN 4×768 F32, pointwise2 768×768 +
  bias), 3 norms ×768.
- Decoder block (18 tensors, 16,780,800 params = 16.00 MiB F16): self-attn 3,145,984 (q/o 1024×1024, k/v
  1024×512, q/k norm 128), cross-attn 4,194,560 (q/k/v/out 1024×1024, q/k norm), FFN 9,437,184 (gate/up/down
  1024↔3072), 3 norms.
- Pre-encode tensors: `conv.0/2/5` depthwise 3×3×1×256 (×3) + bias; `conv.3/6` 1×1×256×256 (×2) + bias;
  `out.weight [4096,768]` F16 + bias.

### 3.3 `fp8_scales.safetensors` outlier audit

Downloaded `models/cohere-nano/hf/fp8_scales.safetensors` (18,552 bytes, pre-approved). It contains **216
F32 scalar per-tensor scales** — one for each encoder linear group per layer (24 layers × 9 groups: qkv_proj,
o_proj, ff1 gate/up [shared], ff1 down, ff2 gate/up [shared], ff2 down, conv pointwise_conv1).
`bench/fp8_outliers.py` → `results/fp8_scales_stats.json`:

| Stat (all 216) | Value |
|---|---|
| min | 0.607 |
| median | 4.346 |
| mean | 59.65 |
| p90 / p95 / p99 | 73.2 / 163.3 / 1305.4 |
| max | **2954.03** (layer 20 `feed_forward1.down_proj`) |
| max / median | **679.7×** |
| count > 50 / > 100 / > 200 | 36 / 15 / 9 |

Top 12 scales (all are `down_proj` tensors except none — every one of the top 36 is a `down_proj`):

| Rank | Scale | Layer | Component | GGUF tensor |
|---:|---:|---:|---|---|
| 1 | 2954.03 | 20 | feed_forward1.down_proj | `enc.blocks.20.ff1.down_proj.weight` |
| 2 | 2412.49 | 19 | feed_forward1.down_proj | `enc.blocks.19.ff1.down_proj.weight` |
| 3 | 1369.46 | 19 | feed_forward2.down_proj | `enc.blocks.19.ff2.down_proj.weight` |
| 4 | 942.26 | 23 | feed_forward1.down_proj | `enc.blocks.23.ff1.down_proj.weight` |
| 5 | 844.86 | 12 | feed_forward2.down_proj | `enc.blocks.12.ff2.down_proj.weight` |
| 6 | 338.26 | 21 | feed_forward2.down_proj | `enc.blocks.21.ff2.down_proj.weight` |
| 7 | 243.56 | 22 | feed_forward2.down_proj | `enc.blocks.22.ff2.down_proj.weight` |
| 8 | 224.85 | 13 | feed_forward1.down_proj | `enc.blocks.13.ff1.down_proj.weight` |
| 9 | 218.52 | 23 | feed_forward2.down_proj | `enc.blocks.23.ff2.down_proj.weight` |
| 10 | 184.44 | 20 | feed_forward2.down_proj | `enc.blocks.20.ff2.down_proj.weight` |
| 11 | 163.94 | 21 | feed_forward1.down_proj | `enc.blocks.21.ff1.down_proj.weight` |
| 12 | 163.04 | 22 | feed_forward1.down_proj | `enc.blocks.22.ff1.down_proj.weight` |

Component medians: `feed_forward1.down_proj` 70.46 (range 19.9–2954), `feed_forward2.down_proj` 59.83
(18.1–1369), `self_attn.o_proj` 4.76 (2.1–16.1), `conv.pointwise_conv1` 5.64 (3.05–11.1),
`qkv_proj` 1.74 (0.61–5.63), gate/up 1.79–1.84.

- The 14 late-layer spike tensors named by the Abdelkareem model card (`enc.blocks.{12,13,19,20,21,22,23}.ff{1,2}.down_proj.weight`)
  cover scales 71.07 … 2954.03; **47.25 MiB if kept F16/BF16** (14 × 1,769,472 params × 2 B).
- All 36 `down_proj` tensors with scale > 50 = **121.50 MiB** at F16 (63,700,992 params).
- These are per-tensor weight dequant scales (weight range/dynamic range); the affected weights feed the
  FFN residual and are the known quantization-sensitive tensors. Whether keeping just these in F16 improves
  accuracy on our clips is **UNVERIFIED** (would need a community GGUF download, see §4).

### 3.4 Tokenizer, prompt IDs, decoding defaults

`uv run python bench/tokenizer_audit.py` → `results/tokenizer_audit.txt`; HF `tokenizer.json` vocab has
**0 id mismatches** vs GGUF `tokenizer.ggml.tokens` (16,384). GGUF token types: 15,873 normal, 1 unknown,
254 control, 256 byte-fallback.

| Class | Tokens | Share |
|---|---:|---:|
| special/control/byte (`<|…|>`, `<unk>`, `<pad>`, `<0xNN>`) | 511 | 3.1% |
| usable text tokens | 15,873 | 96.9% |
| — ASCII-only | 2,924 | 17.8% |
| — non-ASCII Latin/currency/symbol | 8,305 | 50.7% |
| — other-script (Greek 3,738 chars, Hangul 1,969, CJK 1,371, Hiragana, Arabic 535, Katakana…) | 4,644 | **28.3%** |

Script counts are character counts inside usable tokens (a token can mix scripts); the 4,644 "other-script"
tokens are a first-order upper bound for English-only LM-head pruning (must re-validate against a text corpus
before shipping; keep all 256 byte-fallback tokens and all control tokens).

Prompt IDs (verified by decode):

| Mode | Token IDs | Pieces |
|---|---|---|
| `language="en"`, `verbatim` (default) | `[13764, 7, 4, 5, 221, 62]` | `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|en|>` |
| `language="en"`, `clean` | `[13764, 7, 4, 5, 222, 62]` | … `<|clean|> <|en|>` |
| auto language, `verbatim` | `[13764, 7, 4, 5, 221, 21]` | … `<|verbatim|> <|unklang|>` |

Key IDs: `<unk>` 0, `<|nospeech|>` 1, `<pad>` 2, `<|endoftext|>` 3 (`eos`), `<|startoftranscript|>` 4,
`<|pnc|>` 5, `<|startofcontext|>` 7, `<|unklang|>` 21, `<|en|>` 62, `<|verbatim|>` 221, `<|clean|>` 222;
decoder start 13764 = `'▁'`. (Note `<|endoftext|>` id 3 doubles as EOS although tokenizer_config names
`<|startoftranscript|>` "bos"; `eos_token_id=3, bos_token_id=4, pad_token_id=2` in GGUF/config.)

Tokenization checks (HF `tokenizer.json`, compiled via `tokenizers` 1.0.1; the native GGUF tokenizer has
**no encode path** — `Model.tokenize()` raises `NotImplementedByModel`):

- `"lakh"` → `['▁la','k','h']` (ids 624, 13788, 13773); `"two lakh rows"` → 6 tokens
  `['▁two','▁la','k','h','▁ro','ws']`; `"lakhs"` → 4 tokens. **"lakh" is not a single token; ordinary Latin
  subwords, zero `<unk>`.**
- `"₹45,000"` → `['▁','<0xE2>','<0x82>','<0xB9>','4','5',',000']` (7 tokens) — **no dedicated ₹ token; it uses
  the 3 UTF-8 byte-fallback tokens**, so English-mode pruning must keep `<0xNN>` tokens. Round-trip decodes
  `₹45,000` and `Kubernetes` exactly.
- `Rohan` → `▁Ro`,`han`; `Priya` → `▁Pri`,`ya`; `Mumbai` → `▁M`,`umb`,`ai`; `Bengaluru` → `▁B`,`eng`,`al`,`ur`,`u`;
  `FastAPI` → 4 tokens; `PostgreSQL` → 7; `psycopg2` → 6; `asyncpg` → 5; `Kubernetes` → 5; `Polars` → 2;
  `Nginx` → 3; `JWT` → 3.
- All four ground-truth scripts encode with **0 `<unk>`**; 54/30/51/41/55 tokens for the five sample lines.

### 3.5 Upstream behaviour / pitfalls (from HF model card + transcribe.cpp docs)

- **Auto language detection on short clips**: with `language=None` the model does not report the detected
  language; at ≥4 s auto matches explicit language, below 3 s error rises (**+2.29 pp WER for Nano** on
  Common Voice in the model card); pass `language="en"` explicitly for short dictation.
- **Transcript style**: default `verbatim` keeps fillers/repetitions; `clean` removes them. No free-form
  prompting or vocabulary lists (binding `supports()`: transcript_style=True, long_form=True, everything
  else False). No native streaming, no diarization, no translation, no PNC/ITN toggle (`pnc` is always on).
- **No repetition stop**: upstream greedy decode has none; a looping piece runs to the **512-token cap**
  (incl. 6 prompt tokens) and returns `OUTPUT_TRUNCATED` (subclass `OutputRepetition`) with partial text.
- **Long audio**: ≤30 s one piece, ≤35 s one piece; >35 s is energy-chunked (cut in last 5 s before 35 s at
  lowest-energy 100 ms window, no overlap). Single-pass beyond ~50 s is unreliable per upstream (removed
  switch). Audio shorter than 320 samples (20 ms) is rejected (`INVALID_ARG`).
- **Word timestamps** need F32 CTC + boundary heads on encoder layers 8 / 18 (10 ms resolution), optional
  `--timestamps word` / `timestamps="word"`; skipped entirely with `timestamps="none"`.
- **Code-switching**: Nano WER 14.91% vs 7.05% for 2B on SwitchLingua (model card).
- **F16 vs BF16**: F16 matches BF16 except F16-subnormal weights (~1%); timestamp heads stay F32 in every
  quant preset.

---

## 4. Runtime audit

### 4.1 Local runtime & binding

`transcribe-native-windows-x86_64-cpu-vulkan/contract.json`:
`{"version":"0.6.0","header_hash":"bbf5386cbd965136","backends":["vulkan","cpu"],"lane":"cpu-vulkan"}`.
Loaded via `bench/_native.py` (`os.add_dll_directory` + `TRANSCRIBE_LIBRARY`). The PyPI wheel
`transcribe-cpp 0.6.0` (py3-none-any, 53 KB) auto-installs `transcribe-cpp-native 0.6.0` whose
`_native/` DLLs are **byte-size identical** to the local folder; `_generated.PUBLIC_HEADER_HASH =
"bbf5386cbd965136"` matches the local contract. Verified at runtime (`bench/runtime_probe.py`,
`results/runtime_probe.txt`):

- `transcribe_cpp.__version__ = 0.6.0`, `native_version() = 0.6.0`, `native_commit() = fcdf11c`,
  `library_path() = …\transcribe-native-windows-x86_64-cpu-vulkan\transcribe.dll`, `native_provider() = None`.
- `backend_available("cpu") = True`, `backend_available("vulkan") = True`, `backend_available("cuda") = False`.
- Registered devices: `Vulkan0` RX 5500M (gpu; memory_total 4,278,190,080; memory_free 3,613,130,832),
  `Vulkan1` AMD Radeon(TM) Graphics (igpu; total 8,504,999,936), `CPU` Ryzen 5 5600H (total 16.47 GB).
- Model arch `cohere_v2`, variant `cohere-transcribe-2.0-nano`, timestamps max kind `word`,
  `max_audio_ms = 0` (unbounded/long-form), `supports_spec_decode = False`.

### 4.2 Upstream `handy-computer/transcribe.cpp` (GitHub, MIT, v0.6.0, 2026-12-07, 2,352 stars)

Sources read: repo README, `docs/models/cohere-v2.md`, `src/arch/cohere/{model,encoder,decoder,weights}.cpp`,
`examples/cli/cli.h`. Facts:

- Supported variant `cohere-transcribe-2.0-nano`: 456M params, 14 languages, capabilities "word timestamps";
  upstream's Q8_0 LibriSpeech test-clean WER 1.59%; 24-layer 768-wide encoder, 4-layer decoder.
- Official GGUF repo `handy-computer/cohere-transcribe-2.0-nano-gguf` (Apache-2.0, revision e964315c…):
  `BF16` and `F16` 941,902,880 B; `Q4_K_M` 334,728,224 B; `Q5_K_M` 385,788,960 B; `Q6_K` 420,820,000 B;
  `Q8_0` 527,797,280 B. Quant policy: `_M` presets bump `down_proj` one step (Q5_K / Q6_K); timestamp
  heads/norms/biases stay F32; F32 CPU promotion for F16/BF16 (≈2× memory).
- CLI flags (from `examples/cli/cli.h` / docs): `-m/--model`, `-l/--language`, `--style verbatim|clean`,
  `--timestamps none|auto|segment|word|token`, `--backend`, `--device N` (`--list-devices`),
  `--threads N`, `--no-mmap`, `-o/--output`, `--raw-tokens`, `--batch*, --task, --prompt, --prefix,
  --vocabulary, --adapter` (fork only). Python equivalent: `session.run(pcm, language=..., timestamps=...,
  transcript_style=...)`; `Result.timings` returns `load_ms, mel_ms, encode_ms, decode_ms`.
- Stock runtime already implements (source evidence): BN folded into depthwise convs at load
  (`fuse_batch_norm`), encoder Q-bias folded into RoPE position projections (`fuse_encoder_q_bias`),
  cross-attention K/V computed **once per utterance** (`build_cross_kv_graph`), packed gate+up weights
  aliased at load (log: "packed (aliased, no copy): encoder qkv 24/24, gate+up 48/48; decoder qkv 4/4,
  gate+up 4/4"), static-topology single-token decoder step graph on GPU with **GPU argmax + int32 readback
  per token** (`ggml_backend_tensor_get(db.argmax_out, …)` in `arch_model.cpp`), depthwise conv direct
  kernels on Vulkan, `--timestamps none` skips both timestamp heads.
- Fork `PaysanCorrezien/cohere-vulkan` (base v0.6.0, MIT): claims measured on RTX 3060 / Intel Arc 140V
  (external, **not verified on our GPU**): unrolled greedy decode 2 steps/graph, F16 decoder caches,
  decoder flash attention (−12–16% time, "7 texts differ, +1 error"), features computed during graph prep,
  timestamp heads loaded only on demand (−65 MiB Nano), subsampler time-slicing (−170 MiB long RTX 3060),
  optional English CTC draft head (23 MB file, −31% long / −39% short Nano), `--adapter` DoRA merging.
  Rejected there: Nano 3-bit encoder (+4.6% errors), skipping encoder blocks (≤7% faster, 6–14% more
  errors), merging frames, >2 decoder steps/submit (slower on short clips), draft from n-grams.

### 4.3 Community GGUFs inventory (HF API tree + READMEs; none downloaded)

| Repo / file | Size | License | Layout / claim | Status here |
|---|---:|---|---|---|
| `handy-computer/…-Q4_K_M.gguf` | 334,728,224 | Apache-2.0 | official Q4_K_M | **needs >300 MB approval** (not downloaded) |
| `handy-computer/…-BF16.gguf` | 941,902,880 | Apache-2.0 | BF16 | not downloaded; **BF16 has no native Vulkan path on this driver** (`bf16: 0`, no `VK_KHR_shader_bfloat16`) → would fall back to CPU (F32 promote) if at all |
| `Abdelkareem/…-BF16enc-Q4Kdec.gguf` | 830,278,688 | Apache-2.0 | BF16 encoder + Q4_K_M decoder; 100% greedy parity claimed on CUDA/CPU | not downloaded; BF16 encoder not native on our Vulkan → expected CPU fallback, **UNVERIFIED** |
| `Abdelkareem/…-OutlierSafe-Q4_K_M.gguf` | 367,242,272 | Apache-2.0 | 14 spike `down_proj` tensors (layers 12,13,19–23) in BF16 + rest Q4_K_M | same BF16 caveat; **UNVERIFIED** (needs >300 MB approval) |
| `paysan/cohere-transcribe-nano-q8enc-q4dec` `…q8enc-q4dec.gguf` | 485,854,240 | Apache-2.0 | standard `cohere_v2` GGUF (F16 conversion, Q8_0 encoder / `Q4_0` decoder via `TRANSCRIBE_QUANT_DEC_TYPE=q4_0`); fork claims −24% end-to-end on Intel Arc 140V with cohere-vulkan, WER unchanged within 0.2 pp; works in stock transcribe.cpp (speedups need fork) | **needs >300 MB approval** |
| `paysan/cohere-transcribe-2.0-vulkan-gguf` `…nano-draft-en-Q8_0.gguf` | 22,997,856 | Apache-2.0 | English-only CTC draft head for Nano, trained on LibriSpeech train-clean-100; requires fork (`TRANSCRIBE_COHERE_V2_DRAFT`), needs Vulkan + `-l en` + verbatim + no word timestamps; claims 1.599%→1.599% test-clean WER | <300 MB but unusable on stock binding (`supports_spec_decode=False`); fork build needs MSVC/CMake approval |
| `mradermacher/*`, `ggufvault/*` | — | — | broken third-party llama.cpp conversions per brief | not inspected (`UNVERIFIED`) |

---

## 5. Open items / UNVERIFIED

- Shader microbenchmarks / `rga` instruction checks (no SPIR-V compiler, no Vulkan SDK, no rga; not installed by rule).
- BF16 native execution on RX 5500M (no extension, ggml reports `bf16: 0`; no BF16 file downloaded).
- Q4_K_M, Q8enc-Q4dec, OutlierSafe, draft-head behaviour/accuracy on this laptop (download/build approval gates).
- Svarah / Monsoon external accuracy subsets (approval gate + possible gating).
- Upstream PyTorch reference parity (needs 912 MB `model.safetensors` download >300 MB; `torch 2.16.0` has a cp314 win_amd64 wheel 126 MB and `transformers` 5.27.1 exists, so Python 3.14 is not the blocker — the weight download approval is).
- GPU clock ramp / cold-driver-cache after clearing AMD shader cache (no tool; first-ever runs captured before cache warm-up).
