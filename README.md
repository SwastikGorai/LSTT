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
- **Self-contained Windows build (model not bundled)**: `packaging\build_windows.ps1` produces
  `dist\LSTT\LSTT.exe` (portable folder with bundled Python runtime + native Vulkan DLLs) and a 29 MB
  per-user installer `dist\LSTTSetup-0.1.0.exe` — no `uv`/Python install needed on the target machine.
  On first run the app downloads the official Q8_0 GGUF (~503 MB) into `%LOCALAPPDATA%\lstt\models` or
  lets the user pick any `.gguf` (e.g. a fine-tuned model); Settings → Model swaps/reloads models.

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
  modeldl.py            resumable, SHA-256-verified official GGUF download
  config.py             %APPDATA%\lstt\config.json + per-user models folder resolution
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
packaging/              self-contained Windows build (PyInstaller spec, Inno Setup script, build script)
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

# Self-contained Windows build (model not bundled): no Python/uv needed on the target machine
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#   → dist\LSTT\LSTT.exe          portable folder (~131 MB: runtime + native Vulkan DLLs, no model)
#   → dist\LSTTSetup-0.1.0.exe    per-user installer (~29 MB; Inno Setup 6 ISCC.exe on PATH/default path)
```

The frozen build targets Windows 10/11 x64 with a Vulkan-capable GPU driver (the GPU driver provides
`vulkan-1.dll`; it is not bundled). On first run with no model, LSTT offers to download the official
Q8_0 GGUF (527,797,280 bytes, SHA-256 verified, resumable) into
`%LOCALAPPDATA%\lstt\models\cohere-transcribe-2.0-nano-Q8_0.gguf` or to pick any existing `.gguf`
(fine-tuned/custom); the model is external to the install, so it survives upgrades and can be swapped
in Settings → Model. Config and log stay in `%APPDATA%\lstt`. The installer is unsigned (SmartScreen
warns) and has no auto-update. Details in [docs/04_desktop_app.md](docs/04_desktop_app.md).

Tray menu: Settings… (shortcut capture incl. mouse side buttons, hold/toggle, verbatim/clean,
paste/type, microphone, model picker/reload, energy gate, experimental live preview), Cancel
recording, Quit. Config and log live under `%APPDATA%\lstt\`; models under `%LOCALAPPDATA%\lstt\models\`
(override with `LSTT_MODELS_DIR`). See [docs/04_desktop_app.md](docs/04_desktop_app.md) for behavior,
limits and the verification log.

Model files, private recordings, raw results, and the prebuilt native runtime are gitignored — never
commit `.m4a`, `.gguf`, `.dll`, or transcripts.
