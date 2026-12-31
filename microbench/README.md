# microbench/

Raw Vulkan 1.3 compute harness for the encoder/decoder kernel shapes of Cohere Transcribe 2.0 Nano
on the RX 5500M (gfx1012). Each kernel is checked against CPU references on sampled outputs and
timed with GPU timestamps (median/p95 over warm trials).

## Run

Requires the Vulkan SDK (`glslc`, headers, `vulkan-1.lib`; `VULKAN_SDK` or `--sdk`) and MinGW-w64
g++ (MSYS2; `--cxx`):

```powershell
uv run python microbench/run_microbench.py
```

Builds `shaders/*.comp` to `build/shaders/*.spv`, compiles `main.cpp` to `build/microbench.exe`,
runs all benchmarks, and writes `results/microbench_gfx1012.json`.

## Layout

- `shaders/gemm_*.comp`: tiled 64x64 GEMM variants (f16, Q8 dequant, Q8 int8 dot)
- `shaders/gemv_*.comp`: one row/workgroup GEMV variants (f16, Q8, Q4 dequant)
- `shaders/micro_*.comp`: FMA, LDS, subgroup, and empty-dispatch probes
- `main.cpp`: Vulkan harness, host quantizers, CPU references, JSON output
