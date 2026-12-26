# microbench/ — planned gfx1012 microbenchmarks (NOT RUN: blocked on SPIR-V compiler)

Phase 3 rule: no SPIR-V compiler (`glslc` / `glslangValidator`) and no Vulkan SDK are installed on this
machine, and they must not be installed without approval. `rga` is also absent. Therefore the shader
microbenchmarks were **not run** and all shader-level numbers in `docs/03_optimization_plan.md` are
UNVERIFIED estimates from the analytical roofline + Phase-2 measurements.

Once install approval is granted (Vulkan SDK ≥ 1.4.309 or shaderc/glslc + CMake), this folder should hold:

1. `shaders/` GLSL compute kernels compiled offline to SPIR-V for `gfx1012` (`glslc -march=gfx1012`):
   - `gemm_f16vec2.comp` — FP16 packed FMA (`f16vec2`), FP32 accumulate, 16×16/32×32 tiles in LDS (32 KiB cap).
   - `gemv_f16vec2.comp` — M=1 GEMV, vectorized 8-half loads per lane, warp-32 reduce via subgroup ops.
   - `gemm_q8_dot.comp` — Q8_0 blocks (32 weights + f16 scale), `dotPacked4x8EXT` (`VK_KHR_shader_integer_dot_product`).
   - `gemv_q8_dot.comp` — Q8_0 M=1 GEMV with dequant-in-register / int8 dot.
   - `gemv_q4_dequant.comp` — 4-bit dequant-in-register GEMV (Q4_0/Q4_K emulation).
2. Harness: raw Vulkan 1.3 compute pipeline, storage buffers, `vkCmdWriteTimestamp2` (GPU timestamps),
   cold (first dispatch after idle) vs warm (steady-state) runs, 20+ repetitions, median + P95, report:
   effective GFLOP/s, effective GB/s (weight bytes / time), kernel ms, and compile-time VGPR/SGPR/scratch
   report (`--target-env vulkan1.3 -fshader-stage=compute` + `rga`/`spirv-dis`).

Shapes to measure (exact model shapes from `results/model_breakdown.json`):

| Family | Shape (M×K×N) | Weights F16 / Q8_0 | Notes |
|---|---|---|---|
| Encoder GEMM, T = 58 (4.67 s) | [58, 768] × [768, 2304] and [58, 2304] × [2304, 768] | 3.375 MiB / 1.70 MiB per matrix | gate/up/down, ×2 FFNs ×24 layers |
| Encoder GEMM, T = 114 / 242 / 435 | same shapes, M = T | — | 9.15 s / 19.39 s / 34.82 s clips |
| Encoder attn / conv pw | [T,768]×[768,768] (×4), [T,768]×[768,1536], [T,768]×[768,768] | 1.125 MiB / 0.57 MiB | 4.3% of encoder FLOPs is QK/AV at T=435 |
| Decoder GEMV M=1 | [1,1024]×[1024,3072] (gate+up), [1,3072]×[3072,1024] (down) | 6 MiB / 3 MiB each (F16/Q8) | 4 layers; 2.09–2.61 ms/token measured in stock runtime |
| Decoder self/cross attn GEMV | [1,1024]×[1024,1024] (q/o/cross qkv), [1,1024]×[1024,512] (k,v) | 2 MiB / 1 MiB | GQA 4 KV heads |
| LM-head GEMV | [1,1024]×[1024,16384] full vs [1024,11740] pruned-English | 32 MiB F16 / 17 MiB Q8_0 (full) | 20% of decoder FLOPs; −5.67% token traffic if pruned |
| Micro: LDS bandwidth / subgroup reduce / dispatch latency | — | — | quantify the 1.51 ms/token fixed overhead measured in Phase 2 |

Comparison targets: vendor roofline for RX 5500M — 9.265 TFLOP/s FP16 boost (7.744 base), 224 GB/s GDDR6,
ridge ~41.4 FLOP/byte. Measured stock-runtime efficiency to beat: encoder marginal 2.31–2.57 TFLOP/s
(25–28% of boost peak); decoder streaming marginal 153.2 GB/s (68.4% of peak) + 1.51 ms/token fixed cost.
