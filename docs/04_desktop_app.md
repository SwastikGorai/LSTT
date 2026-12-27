# 04 — LSTT desktop tray app (Handy-style dictation at the cursor)

Built on top of the stock runtime + Phase-2 baseline (no custom inference engine yet): a Windows tray
app that listens for a configurable global shortcut (or external macro/mouse button), records the
microphone, transcribes locally with Q8_0 on the RX 5500M, and inserts the text at the currently
focused cursor.

## What is in the app

| File | Role |
|---|---|
| `src/lstt/app.py` | Tray icon + Tk settings dialog + state machine + engine worker thread |
| `src/lstt/hotkeys.py` | Global keyboard/mouse hooks (pynput/WH_KEYBOARD_LL/WH_MOUSE_LL), hold/toggle trigger logic, shortcut capture, event suppression |
| `src/lstt/audio.py` | WASAPI 16 kHz mono capture kept open between dictations; 16 kHz auto-convert, device picker, live reopen |
| `src/lstt/engine.py` | Local `transcribe.dll` Q8_0 Vulkan wrapper: `language="en"`, `timestamps="none"`, warm-up call |
| `src/lstt/inject.py` | Clipboard save/restore + `SendInput` Ctrl+V paste; Unicode `SendInput` typing fallback |
| `src/lstt/textutil.py` | 20 ms-frame energy gate; conservative repetition-loop guard |
| `src/lstt/config.py` | `%APPDATA%\lstt\config.json` load/save + validation; model resolution (repo model in dev, `%LOCALAPPDATA%\lstt\models` when frozen, absolute `model_path` = custom/fine-tuned GGUF) |
| `src/lstt/modeldl.py` | Official Q8_0 GGUF downloader: pinned HF revision, Range resume via `.part`, size + SHA-256 verification |
| `src/lstt/__main__.py` | Entry point for `python -m lstt` and the PyInstaller executable |
| `packaging/` | Self-contained Windows build: `build_windows.ps1`, `lstt.spec` (PyInstaller), `lstt.iss` (Inno Setup), `make_icon.py` |
| `tests/test_core.py` | Pure-logic tests (gate, guard, hotkey parse, trigger state machines, capture, config, frozen root, model path/download/reload) |
| `tests/test_gui_integration.py` | Opt-in Tk + clipboard + SendInput + job-path checks |

Dev dependencies (in `uv.lock`): runtime `sounddevice`, `pynput`, `pystray`, `pillow` (`tkinter` comes
with Python); build-only `pyinstaller`. No SPIR-V compiler / CMake / Vulkan SDK / large download was
needed.

## Flow

1. **Trigger** — global keyboard/mouse hook. On a matching trigger it suppresses the trigger key
   (only that key) and starts capture; `Esc` while recording cancels.
2. **Capture** — one always-open WASAPI stream; callback buffers 16 kHz mono float32 only while
   recording. Release (hold mode) or next press (toggle mode) stops and hands the clip over.
3. **Gate** — clips shorter than 0.25 s are ignored; loudest 20 ms frame below `gate_dbfs`
   (default −60 dBFS) is skipped with a tray notification. Otherwise the job goes to the worker.
4. **Transcribe** — one long-lived worker thread owns the Q8_0 Vulkan session; explicit `en`,
   `timestamps="none"`, selected verbatim/clean style. The model is loaded once and warmed with a
   1.2 s synthetic clip before the shortcut goes live.
5. **Guard** — `strip_repetition_loop` collapses a back-to-back repeated 1–3 word phrase ≥ 8 times
   (measured digital-silence hallucination: `"And then we have the, the, …"` → `"And then we have the,"`).
6. **Insert at cursor** — only if the foreground window is the same one that was focused when PTT
   started. Paste mode: snapshot clipboard → set transcript → `SendInput` Ctrl+V → wait 250 ms →
   restore clipboard. Type mode: Unicode `SendInput` (handles `₹`, emoji surrogates, newlines).
   If focus changed, nothing is pasted; the transcript is copied to the clipboard and a notification
   is shown. Rich clipboards (HTML/images) are never overwritten in paste mode: the app types
   instead and reports `typed-clipboard-preserved`.
7. **Idle** — state returns to Ready after insertion/restore. Triggers pressed while transcribing
   are swallowed and ignored (no queue); press again once the tray shows Ready.

## Experimental live preview (streaming-like)

The Cohere model has no native streaming (`capabilities.supports_streaming == False`; `Session.stream()`
raises `NotImplementedByModel`), so this is **not** token streaming. Enable **Settings → Experimental →
Live preview while recording** (`stream_preview: true`, default off). While recording:

- At ~1.1 s after recording starts (and then every ~0.9 s) the worker takes a snapshot of all audio
  captured so far and re-transcribes the whole prefix (same Q8_0 session, `language="en"`,
  `timestamps="none"`, selected style, energy gate applied to the snapshot, repetition guard applied).
- Provisional text is shown in a small **non-activating topmost overlay** at the bottom-center of the
  primary screen (label "LIVE PREVIEW · EXPERIMENTAL"; last 600 characters; "Listening…" until text).
  The overlay is created with `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`; it never takes foreground focus.
  Nothing is inserted at the cursor from previews.
- On release/toggle-stop, the overlay hides and any in-flight preview is cancelled via the runtime's
  thread-safe `session.cancel()` (`Aborted`). The authoritative final transcription of the complete
  clip runs and is pasted/typed at the cursor exactly as in batch mode, with the same parity checks.
- Previews are provisional and may revise their tail — there is no stable-prefix auto-commit mode
  (Option B was not built).

Measured preview cost (local RX 5500M, Q8_0, Vulkan0, `Recording.wav` prefixes, two warm runs each;
stored in gitignored `results/stream_preview_probe.json`):

| Snapshot | Median wall | Encode (2 runs) | Decode (2 runs) | Output chars |
|---:|---:|---:|---:|---:|
| 1.1 s | 49.8 ms | 38.1 / 39.3 ms | 9.8 / 7.3 ms | 0 |
| 2.0 s | 55.9 ms | 42.4 / 41.5 ms | 12.6 / 10.7 ms | 10 |
| 5.0 s | 99.1 ms | 59.4 / 55.3 ms | 39.4 / 38.3 ms | 65 |
| 10.0 s | 150.2 ms | 76.9 / 74.0 ms | 67.6 / 66.4 ms | 111 |
| 20.0 s | 281.5 ms | 116.4 / 114.9 ms | 151.4 / 150.3 ms | 212 |
| 30.0 s | 411.1 ms | 175.4 / 172.7 ms | 233.0 / 217.7 ms | 328 |
| 34.82 s | 452.1 ms | 174.7 / 172.4 ms | 254.0 / 257.6 ms | 378 |

So previews add ~50 ms of GPU work per call on a short clip up to ~450 ms near 35 s; they run inline
in the single worker between final jobs. Release during a preview cancels it; worst case (cancel
arriving just before the native call clears its flag) the final waits for that one preview to finish
— up to ~0.45 s on a 35 s dictation.

## Run

Prerequisites (already true in this repo's private folders, all gitignored):
- `models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf`
- `transcribe-native-windows-x86_64-cpu-vulkan/transcribe.dll` (+ backends)

```powershell
uv sync
uv run lstt
```

- Tray icon colors: grey = warming, blue = ready, red = recording, amber = transcribing.
- Left/right-click tray menu: **Settings…**, **Cancel recording**, **Quit**.
- Settings dialog: shortcut capture, hold/toggle, verbatim/clean, paste/type, restore-clipboard,
  microphone picker, model picker (**Choose GGUF…** / **Use default**; saving a changed model reloads it
  in the worker), energy gate + threshold, experimental live-preview checkbox. Saving applies
  immediately (hotkey listener restarts, microphone stream reopens if changed, engine reloads if the
  model changed).
- Logs: `%APPDATA%\lstt\lstt.log` (rotated at 1 MB, one backup). Native runtime messages are routed
  to the same log; transcripts are **not** written to the log (only lengths/timings).
- Config: `%APPDATA%\lstt\config.json` (created on first Settings save / model choice).
  `LSTT_CONFIG_DIR` overrides the config folder for testing.

## Model handling (external model, fine-tuned models welcome)

The GGUF weights are **not bundled** in the app or installer: they are large, replaceable, and may be
fine-tuned/tuned per user. Resolution (`lstt.config`):

1. `model_path` empty (`""`, the default): when running from this repo and
   `models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf` exists, use it (dev flow unchanged);
   otherwise use `%LOCALAPPDATA%\lstt\models\cohere-transcribe-2.0-nano-Q8_0.gguf`
   (`LSTT_MODELS_DIR` overrides the folder).
2. `model_path` absolute: use that `.gguf` (any compatible `cohere_v2` GGUF, e.g. a fine-tuned model).
3. `model_path` relative: resolved against the app root (`LSTT.exe` folder when frozen). Old configs
   whose `model_path` equals the legacy default `models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf`
   are normalized to `""` on load so they follow the default instead of looking inside the install dir.

**First run without a model** (before the tray/worker start) shows a Tk prompt:

- **Yes** — download the official Q8_0 GGUF from Hugging Face
  (`handy-computer/cohere-transcribe-2.0-nano-gguf`, pinned revision
  `e964315c3683c5c767418452ccce0819f455ac11`, 527,797,280 bytes, expected SHA-256
  `2afb16bc…6fcbcd89`) into `%LOCALAPPDATA%\lstt\models\` with a progress/cancel window. The download
  (`src/lstt/modeldl.py`, stdlib `urllib`) streams to `*.part`, resumes via HTTP `Range` on retry, checks
  exact size and SHA-256, then renames; a bad hash deletes the partial file.
- **No** — pick any existing `.gguf` via the file dialog; the absolute path is saved as `model_path`.
- **Cancel** — quit LSTT.

**Swapping models later**: tray → Settings… → **Model** shows the current path with **Choose GGUF…**
and **Use default**. Saving with a different model sets the tray to Warming and queues a reload in the
worker: the old engine is closed, the new model is loaded + warmed, then state returns to Idle and the
trigger restarts. If loading fails, the app reverts `config.json` to the previous model, reloads it,
shows the error dialog and notifies. Fine-tuning itself (DoRA/Phase 4) is not implemented here — this is
the hook for dropping in your fine-tuned GGUF.

## Self-contained build (standalone exe + installer, model separate)

Target users need no Python and no `uv`: download `LSTTSetup-0.1.0.exe`, install per-user, run LSTT
from the Start Menu (or extract `dist\LSTT\` anywhere and run `LSTT.exe`). Only the first-run model
download needs network access; with your own `.gguf` it is fully offline.

Build on this machine (requires `uv`, the native runtime folder, and optionally Inno Setup 6
`ISCC.exe` — installed per-user under `%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe`):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
```

What the script does:

1. `packaging/make_icon.py` draws `build/lstt.ico` from the tray icon for the exe/installer.
2. `uv run pyinstaller packaging/lstt.spec` builds a windowed (no console) **onedir** bundle
   `dist\LSTT\LSTT.exe` + `_internal\` (~71 MB: Python 3.14 runtime, Tcl/Tk, numpy, Pillow, pynput,
   pystray, sounddevice + PortAudio, transcribe_cpp; the duplicate `transcribe_cpp_native` wheel DLLs
   are excluded because the app always loads the bundled `transcribe.dll` via `TRANSCRIBE_LIBRARY`).
3. Copies `transcribe-native-windows-x86_64-cpu-vulkan\` (~51 MB including licenses) next to
   `LSTT.exe`. When frozen, `config.ROOT` is the folder containing `LSTT.exe`, so the native runtime
   resolves inside the bundle. **No model is copied** — `dist\LSTT\` has no `models\` folder.
4. Compiles `packaging/lstt.iss` (Inno Setup 6, LZMA2/max) to `dist\LSTTSetup-0.1.0.exe`:
   per-user install to `{localappdata}\Programs\LSTT` (no admin prompt), Start Menu shortcut, optional
   desktop shortcut and optional **Start LSTT when I sign in** (Startup-folder shortcut), uninstaller,
   and an `AppMutex` check for `Local\LSTT_Dictation_Tray` so Setup notices a running instance.

Sizes measured locally: `dist\LSTT\` = **131.2 MB**, installer = **29.3 MB**, installed app = **135.6 MB**
(1077 files; PyInstaller bundle + uninstaller, no model). The model adds ~503 MB once, stored outside
the install dir in `%LOCALAPPDATA%\lstt\models\` (or wherever a chosen `.gguf` lives), so it survives
uninstall/upgrades and is shared by `uv run lstt` when the repo model is absent. Runtime config/log stay
in `%APPDATA%\lstt\`; uninstalling leaves config, log and models in place. Requirements on the target
machine: Windows 10/11 x64 and a GPU driver with Vulkan support (`vulkan-1.dll` comes from the GPU
driver, not from the installer).

Known distribution limits: the exe/installer are unsigned, so SmartScreen will warn until code signing
is added; no auto-update; no CPU fallback if no Vulkan device is available (startup shows an error
dialog and logs the reason); a single-file `--onefile` exe was rejected (it would unpack the runtime on
every launch); the model download has no mirror/proxy setting (uses system proxy via `urllib`);
`AppMutex`/upgrade flows and non-default install dirs are UNVERIFIED beyond the silent install/uninstall
test below; the first-run Tk dialogs were verified by window presence + unit tests, not clicked through
in the frozen GUI.

### Defaults

| Key | Default | Notes |
|---|---|---|
| `hotkey` | `ctrl+alt+space` | Canonical string. Combos, single keys (`f9`, `f13`, `pause`, media keys…), single left/right modifiers (`ctrl_r`), mouse buttons (`mouse.x1`, `mouse.x2`, `mouse.middle`) |
| `mode` | `hold` | `hold` = push-to-talk; `toggle` = press to start / press to stop; both support macro devices that emit the chosen key/combo |
| `style` | `verbatim` | `clean` drops fillers/repetitions |
| `insert_mode` | `paste` | `paste` (Ctrl+V) or `type` (Unicode keystrokes) |
| `restore_clipboard` | `true` | Plain-text clipboard is restored after paste; rich clipboards trigger typing instead |
| `mic` | `""` | Empty = current Windows default microphone via WASAPI; otherwise `"Windows WASAPI \\| Name"` / `"MME \\| Name"` |
| `energy_gate` | `true` | |
| `gate_dbfs` | `-60.0` | Loudest 20 ms frame RMS threshold |
| `model_path` | `""` | Empty = repo model in dev, else `%LOCALAPPDATA%\lstt\models\cohere-transcribe-2.0-nano-Q8_0.gguf`; absolute = custom/fine-tuned `.gguf`; relative = against app root. Legacy default path in old configs is normalized to `""` |
| `stream_preview` | `false` | Experimental live preview overlay while recording (see section above); final paste unchanged |

External macros (Logitech/Stream Deck/AHK/Windows mouse software) work by emitting the configured
trigger: use **toggle** mode if the macro only sends a tap; some tools can send key-down/up for hold
mode too. Events injected by LSTT's own typing/paste carry `dwExtraInfo = 0x4C535454` and are ignored
by the trigger hooks, so a hotkey that collides with typed characters or Ctrl+V cannot self-trigger.

## Verification done locally (2026-12-27)

- `uv run python -m unittest discover -s tests` → **45 tests, OK (7 GUI skipped)** (includes preview
  scheduling/throttling/cancellation, frozen-root, model path default/legacy normalization, downloader
  Range-resume / bad-hash / Range-ignored against a local HTTP server, and model-reload success /
  failure-revert / `apply_settings` reload-queue tests).
- `$env:LSTT_GUI_TESTS='1'; uv run python -m unittest tests.test_gui_integration -v` → **7/7 OK**
  (paste round-trip with Unicode + newline + clipboard restore; type mode clipboard untouched; rich
  clipboard typed and preserved; `_process_job` paste path; focus-changed protection; preview
  overlay does not steal foreground from the focused test window; preview scheduling/throttling).
- Engine parity through the app path (`Transcriber` + repetition guard) vs Phase-2 Q8_0 baseline:
  **8/8** cells (4 recordings × verbatim/clean) byte-identical after the preview changes. Sample warm
  calls: 4.67 s clip 96.5 ms (enc 56.1 / dec 34.8), 34.82 s clip 452.5 ms (enc 172.4 / dec 255.7).
- Cancellation check on the real runtime: cancelling an in-flight 9.15 s transcribe raised `Aborted`
  at ~83 ms after start (cancel requested at 25 ms); the next full call was byte-identical (122 chars,
  152.6 ms total).
- Experimental preview harness (real Q8_0 engine + real mic via in-process driver, insertion stubbed
  so nothing could be pasted into the user's foreground window): overlay shown while recording and
  hidden after; previews at 1.12 s / 2.03 s / 2.95 s audio took 52 / 57 / 69 ms; release at 3.26 s
  transcribed in 66 ms and returned to idle in 0.11 s (ambient audio, no speech → empty text).
- Real hook tests with a focused Tk window and synthetic non-magic `SendInput` events (external
  macro style): keyboard `f24` hold started/stopped and was suppressed from a second observer hook;
  mouse `x1` hold started/stopped and was suppressed; injected events carrying LSTT's magic were
  ignored by the trigger and passed through.
- Settings dialog capture test: opened, captured `f24`, saved all fields through a stub app.
- Full app smoke (Q8_0, Vulkan0, default WASAPI mic, temp config `f24` hold): process started,
  tray thread + Tk loop ran, log timestamps start → `listening for f24` = **1.27 s** on a warm driver
  cache, 0.9 s synthetic hold captured 0.92 s of room audio that passed the gate and returned empty
  in 54 ms (`release-to-done 56 ms`) — no speech was present, so this was a plumbing/gate test, not
  a speech dictation measurement. Graceful quit test: mainloop exited in 1.85 s, worker joined,
  engine closed, audio stream closed.
- Frozen build (model **not** bundled): `dist\LSTT\` = **131.2 MB** (1077 files with uninstaller in
  install test), installer `dist\LSTTSetup-0.1.0.exe` = **29.3 MB**.
  - First-run prompt: frozen `LSTT.exe` with fresh temp `LSTT_CONFIG_DIR` + empty temp `LSTT_MODELS_DIR`
    stayed alive and showed a visible `#32770` dialog titled `LSTT - speech model needed` (enumerated
    windows of the process; not clicked through).
  - Default external model: temp `LSTT_MODELS_DIR` junction → repo `models\cohere-nano`, fresh config;
    log showed model loaded from `...\lstt_models_junction\cohere-transcribe-2.0-nano-Q8_0.gguf` on
    Vulkan0 (502.2 MiB weights copied), warmup **85.8 ms** (encode 65.0, decode 17.4), WASAPI mic
    opened, `engine ready on Vulkan0`, `listening for ctrl+alt+space (hold)`.
  - Custom absolute `model_path` in `config.json` (repo GGUF): log showed it loaded from
    `D:\...\models\cohere-nano\cohere-transcribe-2.0-nano-Q8_0.gguf` on Vulkan0, warmup 85 ms,
    listening — model is fully external/replaceable in the frozen app.
  - Installer: silent per-user install (`/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR=<temp>`)
    exit 0 → 1077 files, 135.6 MB, **no `models\` folder**, native DLL present, Start Menu shortcut and
    uninstaller created. Fresh config + empty models dir → same first-run dialog title. With the models
    junction → installed exe loaded the external model on Vulkan0, `engine ready` (warmup 3143 ms, cold
    first run), `listening`. Silent uninstall exit 0 → exe/uninstaller/Start Menu shortcut removed;
    config/log kept. (Tray clicks, Settings dialog model picker and first-run download/choose buttons
    were not driven in the frozen GUI — same code as the dev app; UNVERIFIED.)
  - Model source: HF API tree lists `cohere-transcribe-2.0-nano-Q8_0.gguf` = 527,797,280 B, LFS SHA-256
    `2afb16bc…6fcbcd89`, identical to `Get-FileHash` of the local GGUF; HEAD of the pinned
    `resolve/e964315c…/…gguf` URL → 200, `content-length: 527797280`, `accept-ranges: bytes`. A full
    503 MB download through the app was not repeated locally (same bytes/hash as the local file); the
    downloader was tested against a local HTTP server (resume, ignored Range, bad hash).

## Known limits / UNVERIFIED

- **No real spoken dictation through the app microphone was measured** (needs the user to speak).
  Transcription latency with speech should match Phase-2 warm numbers plus capture/insertion
  overhead, but end-to-end release→text on real speech, the trailing ~20 ms of audio possibly still
  in the WASAPI buffer at key-up, and Bluetooth-headset profile-switch latency are **UNVERIFIED**.
- **Elevated/admin windows and UAC prompts** reject `SendInput` from a non-elevated app (UIPI); the
  app then copies the transcript to the clipboard and notifies. Do not run the app elevated without
  a reason.
- **Exclusive fullscreen games, some protected/secure fields and non-standard terminals** may reject
  or mishandle paste; use type mode or the clipboard fallback.
- Clipboard restore only restores plain text; if the clipboard held HTML/images/files, paste mode
  falls back to typing so the original clipboard is preserved (slower, but no data loss). Clipboard
  managers may still observe the transient transcript. With `restore_clipboard=false` the transcript
  stays in the clipboard.
- **Focus check is strict**: if the target window loses foreground while transcribing (even briefly),
  the transcript is copied to the clipboard instead of pasted.
- Pressing the hotkey while the tray shows Warming/Transcribing is swallowed and ignored.
- Live preview is experimental: prose is provisional and can change between snapshots; the overlay
  shows only the last 600 characters, sits on the primary monitor (fixed bottom-center), and topmost
  windows may be hidden behind exclusive-fullscreen apps. The first preview waits ~1.1 s after
  recording starts, so very short push-to-talk clips show no preview text.
- The GGUF model is **not bundled**: first run needs either the ~503 MB official download or an
  existing compatible `.gguf`. Fine-tuning itself (DoRA / Phase 4) is not built — the app only lets you
  point at any fine-tuned/compatible GGUF (Settings → Model / first-run picker). Swapping models reloads
  the engine in the worker (verified with fake engines in unit tests); loading a second real GGUF on the
  GPU and the frozen GUI picker/download buttons are **UNVERIFIED**.
- Installer/executable are unsigned (SmartScreen warns) and have no auto-update; setup is per-user only
  (`{localappdata}\Programs\LSTT`). Start-at-sign-in is an optional Startup-folder shortcut, not a
  service. The custom fused encoder/persistent decoder engine is still awaiting approval (see
  `docs/03_optimization_plan.md`).
- English only (`language="en"`), no word timestamps, stock Q8_0 GGUF unchanged (timestamp heads
  still resident, 51.3 MiB — dropped only in the future custom engine).
