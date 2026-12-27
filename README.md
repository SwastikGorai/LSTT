# LSTT — local Indian-English dictation on Cohere Transcribe 2.0 Nano

Working repo for running `CohereLabs/cohere-transcribe-2.0-nano` (456M params, Apache-2.0) as fast and
lean as possible on a Windows laptop (AMD Radeon RX 5500M, 4 GB, `gfx1012`) for push-to-talk
Indian-English dictation.

## Status

- Phases 1–3 complete (findings, reproducible baseline, optimization discovery). **No custom fused
  engine written yet** — awaiting approval of the ranked plan in `docs/03_optimization_plan.md`.
- **Desktop tray app MVP built** (`uv run lstt`): global shortcut/macro or mouse trigger → WASAPI mic
  → local Q8_0 on Vulkan (en, no timestamps) → paste/type at the current cursor, with hold/toggle
  modes, settings dialog, energy gate, repetition guard and clipboard restore. Optional experimental
  **live preview overlay** during recording (`stream_preview`; snapshot re-transcription every ~0.9 s,
  final paste still from the full clip). See [docs/04_desktop_app.md](docs/04_desktop_app.md).

- [docs/01_findings.md](docs/01_findings.md) — hardware/Vulkan audit, GGUF + HF model inspection, runtime and community-GGUF audit
- [docs/02_baseline.md](docs/02_baseline.md) — measured F16/Q8_0 Vulkan + CPU baselines, VRAM, accuracy, failure modes
- [docs/03_optimization_plan.md](docs/03_optimization_plan.md) — roofline diagnosis, ranked roadmap, Phase-4 errors, MVP spec
- [docs/04_desktop_app.md](docs/04_desktop_app.md) — Handy-style tray app: usage, settings, verification, limits
- [microbench/README.md](microbench/README.md) — planned gfx1012 shader microbenchmarks (blocked on SPIR-V compiler approval)

## Layout

```
src/lstt/               desktop tray app + runtime wrapper (uv project)
  app.py                tray + Tk settings + state machine + engine worker + preview overlay
  hotkeys.py            global keyboard/mouse trigger hooks, hold/toggle logic, shortcut capture
  audio.py              always-open WASAPI 16 kHz capture
  engine.py             local transcribe.dll Q8_0 Vulkan wrapper (en, no timestamps)
  inject.py             clipboard paste / Unicode typing / focus guard
  textutil.py           energy gate + repetition-loop guard
  config.py             %APPDATA%\lstt\config.json
tests/                  unittest suite (GUI integration opt-in with LSTT_GUI_TESTS=1)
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
docs/                   findings, baseline, optimization plan, desktop app
microbench/             planned shader microbenchmarks (not run)
results/                raw JSON/CSV/logs (gitignored: may contain transcripts)
models/                 GGUFs + downloaded HF metadata (gitignored)
recordings/             private audio, 16 kHz WAVs, test scripts (gitignored)
transcribe-native-windows-x86_64-cpu-vulkan/   prebuilt runtime DLLs (gitignored)
```

## Run

```powershell
uv sync
uv run lstt                        # tray app; default hotkey Ctrl+Alt+Space (hold), Q8_0, verbatim, paste
uv run python -m unittest discover -s tests
$env:LSTT_GUI_TESTS='1'; uv run python -m unittest tests.test_gui_integration -v   # focuses a Tk window, touches clipboard
uv run python bench/runtime_probe.py models/cohere-nano/cohere-transcribe-2.0-nano-F16.gguf
uv run python bench/analyze_baseline.py
```

Tray menu: Settings… (shortcut capture incl. mouse side buttons, hold/toggle, verbatim/clean,
paste/type, microphone, energy gate, experimental live preview), Cancel recording, Quit. Config and
log live under `%APPDATA%\lstt\`. See [docs/04_desktop_app.md](docs/04_desktop_app.md) for behavior,
limits and the verification log.

Model files, private recordings, raw results, and the prebuilt native runtime are gitignored — never
commit `.m4a`, `.gguf`, `.dll`, or transcripts.
