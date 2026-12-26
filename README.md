# LSTT — local Indian-English dictation on Cohere Transcribe 2.0 Nano

Working repo for running `CohereLabs/cohere-transcribe-2.0-nano` (456M params, Apache-2.0) as fast and
lean as possible on a Windows laptop (AMD Radeon RX 5500M, 4 GB, `gfx1012`) for push-to-talk
Indian-English dictation.

## Status

Phases 1–3 complete (findings, reproducible baseline, optimization discovery). **No custom engine
written yet** — awaiting approval of the ranked plan and MVP spec.

- [docs/01_findings.md](docs/01_findings.md) — hardware/Vulkan audit, GGUF + HF model inspection, runtime and community-GGUF audit
- [docs/02_baseline.md](docs/02_baseline.md) — measured F16/Q8_0 Vulkan + CPU baselines, VRAM, accuracy, failure modes
- [docs/03_optimization_plan.md](docs/03_optimization_plan.md) — roofline diagnosis, ranked roadmap, Phase-4 errors, MVP spec
- [microbench/README.md](microbench/README.md) — planned gfx1012 shader microbenchmarks (blocked on SPIR-V compiler approval)

## Layout

```
src/lstt/               Python package skeleton (uv project)
bench/                  measurement scripts (uv run python bench/<script>.py)
  _native.py            loads local transcribe.dll via TRANSCRIBE_LIBRARY + add_dll_directory
  worker.py             one fresh-process inference run → JSON (timings, texts, memory)
  run_baseline.py       orchestrates baseline suites + Windows GPU VRAM sampler
  vram_sampler.ps1      GPU Adapter/Process Memory perf-counter sampler
  analyze_baseline.py   WER / parity / tables → results/baseline_raw.json
  model_stats.py        exact param/byte/FLOP model from GGUF headers
  phase3_analysis.py    decode/encode scaling fits, roofline, lever estimates
  tokenizer_audit.py    vocab coverage, prompt IDs, ₹ / "lakh" tokenization
  inspect_gguf.py       GGUF tensor/field dump
  fetch_hf_meta.py      downloads only the small HF config/tokenizer/fp8-scale files
  make_fixtures.py      silence / noise / short / >35 s test wavs
docs/                   findings, baseline, optimization plan
microbench/             planned shader microbenchmarks (not run)
results/                raw JSON/CSV/logs (gitignored: may contain transcripts)
models/                 GGUFs + downloaded HF metadata (gitignored)
recordings/             private audio, 16 kHz WAVs, test scripts (gitignored)
transcribe-native-windows-x86_64-cpu-vulkan/   prebuilt runtime DLLs (gitignored)
```

## Run

```powershell
uv sync
uv run python bench/runtime_probe.py models/cohere-nano/cohere-transcribe-2.0-nano-F16.gguf
uv run python bench/analyze_baseline.py
```

Model files, private recordings, raw results, and the prebuilt native runtime are gitignored — never
commit `.m4a`, `.gguf`, `.dll`, or transcripts.
