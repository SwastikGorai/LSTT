# microbench/ — gfx1012 Vulkan compute microbenchmarks (RUN, 2026-12-27)

Raw Vulkan 1.3 compute harness for the cohere-transcribe-2.0-nano encoder/decoder kernel shapes on
the RX 5500M. Every kernel is checked against a CPU reference on sampled outputs; timing uses GPU
timestamps (median/p95 over warm trials). **Results and interpretation: `docs/06_microbench.md`**
(raw JSON: `results/microbench_gfx1012.json`, gitignored).

## Run

Requires the Vulkan SDK (`glslc`, headers, `vulkan-1.lib`; set `VULKAN_SDK` or pass `--sdk`) and
MinGW-w64 g++ (MSYS2, override with `--cxx`). MSVC needs the Windows SDK headers, which this
machine lacks.

```powershell
uv run python microbench/run_microbench.py
```

builds `shaders/*.comp` -> `build/shaders/*.spv`, compiles `main.cpp` -> `build/microbench.exe`,
runs all benchmarks and writes `results/microbench_gfx1012.json`.

## Layout

- `shaders/gemm_f16.comp`, `gemm_q8_dequant.comp`, `gemm_q8_int8.comp` — tiled 64x64 GEMM (16x16 threads, 4x4/thread)
- `shaders/gemv_f16.comp`, `gemv_q8_dequant.comp`, `gemv_q8_dot.comp`, `gemv_q4_dequant.comp` — 1 row/workgroup, 128 threads
- `shaders/micro_fma_f16.comp`, `micro_fma_f32.comp`, `micro_lds.comp`, `micro_subgroup.comp`, `micro_empty.comp` — ceilings / latency probes
- `main.cpp` — Vulkan harness, host quantizers, CPU references, JSON output

## Measured highlights (full tables in `docs/06_microbench.md`)

- FP32 FMA peak 4.36 TFLOP/s (94% of boost roofline); GLSL `f16vec2` FMA 3.40 TFLOP/s (no win).
- LDS read+write 3.55 TB/s; empty dispatch 0.4 us GPU / 94 us host submit+fence roundtrip.
- Encoder Q8_0xQ8_0 `dotPacked4x8EXT` GEMM: 3.74-3.98 TFLOP/s at T=242/435 (vs stock marginal 2.31-2.57).
- Decoder Q8_0 GEMV: LM head 0.160-0.162 ms (110 GB/s q8 vs 171 GB/s f16, q8 wins wall time);
  Q4 dequant no win; 1024x1024 shapes 0.0195-0.0243 ms (occupancy-bound).
- Sum of standalone decoder GEMVs ~1.0-1.1 ms/token vs stock 2.09 ms/token.
