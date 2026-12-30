# LSTT

Local push-to-talk dictation for Windows, powered by
[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Q8_0 GGUF on Vulkan). Press a shortcut, speak, release — the transcript is pasted at the cursor.
Audio and text never leave the machine.

## Features

- Global keyboard or mouse trigger, hold-to-talk or toggle; Esc cancels while recording
- Local Q8_0 inference on Vulkan through a bundled custom engine (persistent session) with a
  [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) fallback for >35 s clips or
  unsupported models; English, verbatim or clean transcript
- Paste with clipboard restore, or Unicode typing; rich clipboards are preserved by typing
- Energy gate for silence, repetition-loop guard, optional experimental live preview
- Personalization (opt-in, local): **Personalize (scratchpad)…** in the tray menu asks for one
  paragraph at a time, records you reading each paragraph as-is (no app-side splitting), and saves
  local `(audio, text)` training pairs; after 16 saved clips it offers **Save & continue** or
  **Record more paragraphs** — no find-and-replace tricks
- Tray app with a settings dialog; the model is external: first run downloads the official Q8_0
  GGUF (~503 MB, SHA-256 verified, resumable) or lets you pick any compatible `.gguf`
- Self-contained Windows build and per-user installer; the model is not bundled

## Requirements

- Windows 10/11 x64 with a Vulkan-capable GPU driver
- [uv](https://docs.astral.sh/uv/) and Python 3.14 to run from source
- For the standalone build: the `transcribe-cpp` v0.6.0 `cpu-vulkan` runtime (the wheel's DLLs are
  staged automatically), the custom engine build (`uv run python engine\build.py`; needs the Vulkan
  SDK + MinGW-w64 g++), plus Inno Setup 6 if you want the installer

## Run

End users run the app directly as an `.exe` (no Python or uv needed):

- Installer: run `dist\LSTTSetup-0.1.0.exe`, then launch **LSTT** from the Start menu/desktop
  shortcut.
- Portable: double-click `dist\LSTT\LSTT.exe` (keep the folder together).
- On first launch, point it at a compatible `.gguf` or let it download the official Q8_0 model
  (~503 MB) into `%LOCALAPPDATA%\lstt\models`.

From source:

```powershell
uv sync
uv run lstt
```

The default shortcut is `Ctrl+Alt+Space` (hold). Settings are in the tray menu. Config and log live
in `%APPDATA%\lstt`; models live in `models\` from a source checkout (or
`%LOCALAPPDATA%\lstt\models` in the installed app); saved scratchpad pairs go to `data\clips` from a
source checkout (or `%LOCALAPPDATA%\lstt\training\clips` in the installed app). Override with
`LSTT_CONFIG_DIR` / `LSTT_MODELS_DIR` / `LSTT_TRAINING_DIR`. Each pair is `<id>.wav` (16 kHz mono
PCM16) + `<id>.json` (`text` = typed/pasted target, `source: "scratchpad"`), stays local, and is deleted
by removing its two files.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

Outputs `dist\LSTT\LSTT.exe` (portable folder) and `dist\LSTTSetup-0.1.0.exe` (installer).

## Custom engine

`engine/` has my own raw Vulkan 1.3 encoder-decoder for the nano Q8_0 model (no transcribe.cpp/ggml at
inference time): mel frontend, 24-layer conformer encoder, 4-layer GQA decoder, greedy loop, tokenizer.
The tray app runs it as a persistent `--serve` process (model loaded once; request ≈ 45 ms for a 4.7 s
clip, 0.3 s for 35 s) and uses stock transcribe.cpp for >35 s clips or unsupported models. What
changed over the rounds:

- m1: encoder port + mel frontend, checked against stock runtime tensor dumps
- m2: decoder + greedy loop + tokenizer -> 12/12 transcripts byte-identical to stock
- m3: rx 5500m tuning -> 4.67 s clip ~58 ms (stock 126 ms), 34.8 s clip ~259 ms (stock 576 ms);
  400 heldout clips (Monsoon en-IN + Svarah): WER same as stock (4.25% / 12.33%), 397/400 raw
  transcripts identical
- m3 round 2: cpu mel frames threaded (49 -> 12 ms on the 34.8 s clip, bit-identical output),
  fused rmsnorm/swiglu + Q8 quantize shaders (quant passes 194 -> 49), gemm K-tile 64 + strided
  thread tile with no shared bank conflicts (encoder GEMMs 78 -> 61 ms)
- round 3: released GGUF buffer (-503 MiB host), dropped unused decoder weights (-34 MiB VRAM),
  grouped barriers, Q8 cross-K/V, batched 6-row prefill, two-step decode graph, timing JSON and
  driver pipeline stats (`--serve`/`--pipe-info`), 400-clip WER unchanged
- round 4: shared-V + shuffle-softmax encoder attention (19.2 -> 16.2 ms on 34.8 s), subgroup
  decoder attention/reduce, fused norm+RoPE+KV write, fused residual+RMSNorm(+Q8), short-clip
  32x64 GEMM tile, `-O3 -ffp-contract=off`; encode+cross-K/V+decode warm: 4.67 s clip **34.2 ms**
  (stock 126), 34.8 s clip **225.6 ms** (stock 576; 234.9 ms with mel). Holdout WER unchanged.

```powershell
uv run python engine\build.py    # needs Vulkan SDK + MinGW g++
engine\build\lstt_engine.exe --model <gguf> --wav <16k mono wav> --decode --style verbatim
engine\build\lstt_engine.exe --model <gguf> --shaders <dir> --serve   # persistent JSON protocol
```

`microbench/` has the gfx1012 microbenchmarks that drove the M3 choices (int8 dot vs f16/f32, GEMV
bandwidth, LDS, dispatch latency). `bench/fetch_heldout.py` and `bench/eval_heldout.py` build and score
the held-out WER subsets (the eval script needs jiwer: `uv run --with jiwer python bench\eval_heldout.py`).
More details are in `engine/README.md` and the comment blocks at the top of `engine/src/main.cpp`.

## Model baselines (before/after fine-tuning)

Three stable scripts compare any model on a fixed fixture set (`bench/fixtures/manifest.json`:
4 local recordings + 20 Monsoon + 20 Svarah + personal held-out clips from `data\export`):

```powershell
uv run python bench\eval_model.py --model <gguf> --backend custom --tag base_q8_custom   # WER + diffs
uv run python bench\bench_model.py --model <gguf> --backend custom --tag base_q8_custom # load + warm p50/p95 + RTFx
uv run python bench\compare_models.py --base results\model_baseline\eval_base.json `
  --candidate results\model_baseline\eval_personal.json --base-timing ... --candidate-timing ... `
  --label-base base --label-candidate personal
```

In Colab use `--backend hf --dtype bf16` (HF Transformers reference; reports dtype/GPU/VRAM).
`training\export_dataset.py` validates `data\clips` and writes the train/eval bundle + `dataset.zip`
under `data\export` (`--seed`/`--eval-fraction` control the deterministic holdout split). Reports
land in `results\model_baseline` (gitignored).

### Fine-tune pilot (Colab)

1. Record 5–10 clips with the tray scratchpad (`data\clips`), then run
   `uv run python training\export_dataset.py`.
2. Build the private upload bundle: `uv run python training\make_colab_bundle.py` →
   `data\colab\lstt-colab-bundle.zip` (code + dataset + fixture audio + converter).
3. Upload the bundle and `training\colab.ipynb` to Colab (T4 GPU), run the cells: base BF16
   accuracy/timing → LoRA → merge + BF16 GGUF → merged eval/compare → download results zip.
   `training\train_lora.py` and `training\merge_export.py` also run standalone in the same layout.
4. Extract the downloaded zip into `data\runs\pilot\` locally for `personal-BF16.gguf` + reports.

Or automate the Colab steps from code via the local `colab-mcp` server (upload
`data\colab\lstt-colab-bundle.zip` to `/content/` once and keep the opened tab on T4):

```powershell
uv run python training\colab_auto.py --tag pilot
```

It opens the Colab browser connection, checks the bundle/GPU, runs baseline → LoRA →
merge/convert → eval/compare → results zip, logs cell outputs under
`data\runs\<tag>\colab_auto\`, and triggers the results download (`--dry-run` prints the cell
plan without connecting; `--no-download` skips `files.download`).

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
