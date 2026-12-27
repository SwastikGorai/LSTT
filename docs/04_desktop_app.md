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
| `src/lstt/config.py` | `%APPDATA%\lstt\config.json` load/save + validation |
| `tests/test_core.py` | Pure-logic tests (gate, guard, hotkey parse, trigger state machines, capture, config) |
| `tests/test_gui_integration.py` | Opt-in Tk + clipboard + SendInput + job-path checks |

New dependencies (already in `uv.lock`): `sounddevice`, `pynput`, `pystray`, `pillow`; `tkinter` comes
with Python. No SPIR-V compiler / CMake / Vulkan SDK / large download was needed.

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
  microphone picker, energy gate + threshold, experimental live-preview checkbox. Saving applies
  immediately (hotkey listener restarts, microphone stream reopens if changed).
- Logs: `%APPDATA%\lstt\lstt.log` (rotated at 1 MB, one backup). Native runtime messages are routed
  to the same log; transcripts are **not** written to the log (only lengths/timings).
- Config: `%APPDATA%\lstt\config.json` (created on first Settings save). `LSTT_CONFIG_DIR` overrides
  the folder for testing.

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
| `model_path` | `models/cohere-nano/cohere-transcribe-2.0-nano-Q8_0.gguf` | Relative to repo root, or absolute |
| `stream_preview` | `false` | Experimental live preview overlay while recording (see section above); final paste unchanged |

External macros (Logitech/Stream Deck/AHK/Windows mouse software) work by emitting the configured
trigger: use **toggle** mode if the macro only sends a tap; some tools can send key-down/up for hold
mode too. Events injected by LSTT's own typing/paste carry `dwExtraInfo = 0x4C535454` and are ignored
by the trigger hooks, so a hotkey that collides with typed characters or Ctrl+V cannot self-trigger.

## Verification done locally (2026-12-27)

- `uv run python -m unittest discover -s tests` → **37 tests, OK (7 GUI skipped)** (includes new
  preview scheduling/throttling/cancellation test).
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
- No launch-on-login, installer, code signing, or auto-update yet. The custom fused encoder/persistent
  decoder engine is still awaiting approval (see `docs/03_optimization_plan.md`).
- English only (`language="en"`), no word timestamps, stock Q8_0 GGUF unchanged (timestamp heads
  still resident, 51.3 MiB — dropped only in the future custom engine).
