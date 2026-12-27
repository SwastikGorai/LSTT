# LSTT

Local push-to-talk dictation for Windows, powered by
[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Q8_0 GGUF on Vulkan). Press a shortcut, speak, release — the transcript is pasted at the cursor.
Audio and text never leave the machine.

## Features

- Global keyboard or mouse trigger, hold-to-talk or toggle; Esc cancels while recording
- Local Q8_0 inference through [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
  on Vulkan; English, verbatim or clean transcript
- Paste with clipboard restore, or Unicode typing; rich clipboards are preserved by typing
- Energy gate for silence, repetition-loop guard, optional experimental live preview
- Tray app with a settings dialog; the model is external: first run downloads the official Q8_0
  GGUF (~503 MB, SHA-256 verified, resumable) or lets you pick any compatible `.gguf`
- Self-contained Windows build and per-user installer; the model is not bundled

## Requirements

- Windows 10/11 x64 with a Vulkan-capable GPU driver
- [uv](https://docs.astral.sh/uv/) and Python 3.14 to run from source
- For the standalone build: the `transcribe-cpp` v0.6.0 `cpu-vulkan` runtime (the wheel's DLLs are
  staged automatically), plus Inno Setup 6 if you want the installer

## Run

```powershell
uv sync
uv run lstt
```

The default shortcut is `Ctrl+Alt+Space` (hold). Settings are in the tray menu. Config and log live
in `%APPDATA%\lstt`, models in `%LOCALAPPDATA%\lstt\models` (override with `LSTT_CONFIG_DIR` /
`LSTT_MODELS_DIR`).

## Build

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

Outputs `dist\LSTT\LSTT.exe` (portable folder) and `dist\LSTTSetup-0.1.0.exe` (installer).

## Development

```powershell
uv run ruff check .
uv run ruff format --check .
uv run python -m unittest discover -s tests
$env:LSTT_GUI_TESTS='1'; uv run python -m unittest tests.test_gui_integration -v
```

GUI integration tests focus a Tk window and touch the clipboard, so they are skipped unless
`LSTT_GUI_TESTS=1`.

## Notes

- The installer is unsigned, has no auto-update, and installs per user
  (`%LOCALAPPDATA%\Programs\LSTT`); the GPU driver must provide Vulkan.
- The model weights are Apache-2.0; the `transcribe.cpp` runtime is MIT.
- Model files, recordings, native runtime binaries, and build outputs are gitignored.

## License

MIT
