<p align="center">
  <img alt="LSTT banner: Speech-to-Text local inference engine, C++ / Vulkan / Blood" src="assets/banner.png">
</p>

<p align="center">
  <img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="Windows x64" src="https://img.shields.io/badge/platform-Windows%20x64-lightgrey.svg">
  <img alt="Written in Blood" src="https://img.shields.io/badge/written%20in-Blood-black.svg">
</p>

<h1 align="center">LSTT</h1>

<p align="center">
  <b>Hold a shortcut. Speak. Release. The text is already pasted.</b><br>
  Local push-to-talk dictation for Windows, powered by
  <a href="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano">Cohere Transcribe 2.0 Nano</a>
  (Q8_0 GGUF on Vulkan). Audio and text stay on the machine.
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#what-its-for">What it's for</a> ·
  <a href="#controls">Controls</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#build">Build</a> ·
  <a href="#custom-engine">Custom engine</a> ·
  <a href="#performance-on-rx-5500m-gfx1012">Performance</a> ·
  <a href="#benchmarks-and-personalization">Benchmarks &amp; personalization</a> ·
  <a href="#development">Development</a>
</p>

## Quickstart

From a source checkout, build the engine once and launch the app:

```powershell
uv run python engine\build.py
blood test
blood run lstt.main
```

Build a standalone folder with the engine and transcribe.cpp runtime bundled:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_blood_windows.ps1
dist\LSTT\LSTT.exe
```

On first launch, choose a compatible `.gguf` in Settings or download the official Q8_0 model
(~503 MB). The default shortcut is `Ctrl+Alt+Space` in hold-to-talk mode: press, speak, release.

## What it's for

- **Fast local dictation.** A persistent C++/Vulkan engine keeps the model warm; the Blood app
  captures the microphone, gates silence, transcribes and inserts the result in one loop.
- **Works for long clips too.** Clips over ~35 s and models the custom engine cannot run fall back to
  stock transcribe.cpp through `transcribe.dll`.
- **Insert it your way.** Paste with clipboard restore, paste without touching the clipboard, or type
  the transcript as Unicode. A focus-change guard copies instead of pasting into the wrong window.
- **Hold or toggle.** Use keyboard combos, a mouse button, or a single modifier as the trigger. `Esc`
  cancels a recording in progress.
- **Personalization scratchpad.** Record `(audio, text)` paragraphs one at a time, play clips back,
  and export them for LoRA fine-tuning on Colab.
- **Model management.** Point Settings at any compatible GGUF, or start/resume the SHA-256-verified
  official download.

## Controls

| Goal | How |
| --- | --- |
| Hold-to-talk | Press and hold the shortcut while speaking, then release |
| Toggle recording | Switch Trigger mode to Toggle in Settings, then press the shortcut to start/stop |
| Cancel recording | Press `Esc` while recording (or click Cancel recording) |
| Change trigger | Settings -> Capture shortcut; keyboard, mouse `x1`/`x2`/`middle`, or single modifier |
| Change output | Settings -> Transcript style (verbatim/clean), Insert at cursor (paste/type), clipboard restore |
| Live preview | Settings -> Live preview while recording |
| Filter silence | Settings -> Energy gate (skip silence) with the dBFS threshold slider |
| Scratchpad | Personalize -> enter a paragraph -> Read it -> Record -> Stop -> Play / Save & next |
| Choose or download a model | Settings -> Model path or Download official model |

## How it works

The desktop app is written in Blood (`app/`) using `pkg/ui` and direct Win32 FFI — no C shim. It
spawns the custom Vulkan engine as a worker subprocess, streams 16 kHz mono PCM captured through
`waveIn`, and sends WAV jobs over a shared queue. For clips over the engine's limit or when the engine
fails, the worker lazily loads the bundled transcribe.cpp runtime and keeps it warm for later jobs.

| Path | What it is |
| --- | --- |
| `app/` | Blood desktop app: UI, Win32 bindings, hooks, waveIn capture, worker, transcribe fallback |
| `app/tests/` | Blood unit tests (`*_tests.blood`) |
| `engine/` | Standalone C++20/Vulkan 1.3 Q8_0 encoder-decoder + serve mode |
| `microbench/` | Standalone Vulkan kernel benchmarks |
| `src/lstt/` | Python modules shared with offline tooling and reference implementation |
| `bench/` | WER, latency, RTFx and VRAM benchmark scripts |
| `training/` | Colab upload-bundle builder and fine-tuning scripts |
| `tests/` | Python tooling tests |
| `packaging/` | Portable folder and Inno Setup installer scripts |
| `package.blood` | Blood manifest (`src: "app"`, entry `lstt.main`) |

## Requirements

- Windows 10/11 x64 with a Vulkan-capable GPU driver (custom engine tuned for Radeon RX 5500M / gfx1012)
- Blood 0.0.28+ toolchain on `PATH`
- [uv](https://docs.astral.sh/uv/) and Python 3.14 for the engine build script and offline tooling
- Vulkan SDK and MinGW-w64 g++ to rebuild the engine; Inno Setup 6 for the installer

## Build

```powershell
uv run python engine\build.py
powershell -ExecutionPolicy Bypass -File packaging\build_blood_windows.ps1
```

Outputs a runnable portable folder at `dist\LSTT\LSTT.exe` with the custom engine and the
transcribe.cpp runtime bundled, plus an installer at `dist\LSTTSetup-<version>.exe` when Inno Setup 6
is installed and the app icon has been generated (`uv run python packaging\make_icon.py`).

Configuration lives in `%APPDATA%\lstt\config.json`. Model weights are not bundled: choose a
compatible `.gguf` in Settings or download the official model, which is stored under
`%LOCALAPPDATA%\lstt\models`. Scratchpad pairs go to `data\clips` in source checkouts or
`%LOCALAPPDATA%\lstt\training\clips` for installed builds. Override paths with `LSTT_CONFIG_DIR`,
`LSTT_MODELS_DIR`, or `LSTT_TRAINING_DIR`.

## Custom engine

`engine/` is a standalone C++20/Vulkan 1.3 Q8_0 encoder-decoder for the nano model: CPU mel frontend,
24-layer conformer encoder, 4-layer GQA decoder, greedy decoding, and tokenizer. It supports single
English utterances up to ~41 s; the app falls back to stock transcribe.cpp otherwise.

```powershell
uv run python engine\build.py
engine\build\lstt_engine.exe --model <gguf> --wav <16k mono wav> --decode --style verbatim
engine\build\lstt_engine.exe --model <gguf> --shaders <dir> --serve
```

See [`engine/README.md`](engine/README.md) for options and the serve protocol, and
[`microbench/README.md`](microbench/README.md) for the kernel benchmarks.

## Performance on RX 5500M (gfx1012)

The custom engine is tuned specifically for the **Radeon RX 5500M (`gfx1012`, Navi 14, RDNA 1)**:
wave64 subgroup reductions, workgroups sized for its 22 CUs, 32 KiB LDS tiles, and the
`dotPacked4x8EXT` integer-dot path are chosen for that GPU. Other Vulkan GPUs can run the engine,
but are not tuned or benchmarked here.

Warm p50 latency on the RX 5500M, Q8_0 GGUF, English, verbatim, no timestamps:

| Audio length | Stock transcribe.cpp | Custom engine | Speedup | Custom throughput |
| ---: | ---: | ---: | ---: | ---: |
| 4.7 s | 98.3 ms | 36.8 ms | 2.67× | ~127× realtime |
| 9.2 s | 161.1 ms | 70.5 ms | 2.29× | ~130× realtime |
| 19.4 s | 268.7 ms | 131.7 ms | 2.04× | ~147× realtime |
| 34.8 s | 463.2 ms | 234.9 ms | 1.97× | ~148× realtime |

Both columns include the mel frontend and exclude one-time model load and pipeline warmup. On the
reference clips, transcripts are byte-identical to stock; on a 400-clip held-out evaluation of two
public Indian-English datasets, WER is unchanged (4.25% and 12.33%) with 397/400 byte-identical
transcripts.

## Benchmarks and personalization

`bench/eval_model.py` scores WER on local fixture audio described by `bench/fixtures/manifest.json`
(audio, recordings, and held-out data are gitignored; fetch held-out data with
`bench/fetch_heldout.py`). `bench/bench_model.py` records latency, RTFx, and peak VRAM;
`bench/compare_models.py` compares two reports. Use `--backend custom` locally or
`--backend hf --dtype bf16` on a GPU.

Fine-tuning runs on Colab:

1. Record clips in the app's Personalize scratchpad, then export:
   `uv run python training\export_dataset.py`
2. Build the upload bundle under `data\colab\`: `uv run python training\make_colab_bundle.py`
3. Upload the bundle and `training\colab.ipynb` to Colab (T4 GPU) and run the cells, or upload the
   bundle manually and run `uv run python training\colab_auto.py --tag pilot`.

Training outputs and reports stay under `data\` and `results\` (gitignored).

## Development

```powershell
blood check
blood test
blood build lstt.main -o dist\LSTT\LSTT.exe
```

Python tooling and reference checks:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run python -m unittest discover -s tests
```
