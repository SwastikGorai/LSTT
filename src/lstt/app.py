"""LSTT tray app: global hotkey -> microphone -> local Q8_0 -> text at cursor."""

from __future__ import annotations

import ctypes
import logging
import queue
import sys
import threading
import time
import tkinter as tk
from dataclasses import asdict, dataclass, replace
from logging.handlers import RotatingFileHandler
from tkinter import messagebox, ttk

from . import engine as engine_mod
from .audio import AudioCapture, AudioError, list_input_devices
from .config import (
    Config,
    config_dir,
    load_config,
    resolve_model_path,
    save_config,
)
from .hotkeys import CaptureController, Hotkey, TriggerListener
from .inject import (
    copy_to_clipboard,
    get_foreground_window,
    insert_text,
)
from .textutil import gate_decision, strip_repetition_loop

log = logging.getLogger("lstt.app")

WARMING, IDLE, RECORDING, TRANSCRIBING = "warming", "idle", "recording", "transcribing"
_STATES = (WARMING, IDLE, RECORDING, TRANSCRIBING)
_STATE_TITLES = {
    WARMING: "LSTT — Warming up…",
    IDLE: "LSTT — Ready",
    RECORDING: "LSTT — Recording… (Esc cancels)",
    TRANSCRIBING: "LSTT — Transcribing…",
}


# --------------------------------------------------------------------------- tray icon

def _make_icon(state: str):
    from PIL import Image, ImageDraw

    colors = {WARMING: "#6b7280", IDLE: "#2563eb", RECORDING: "#dc2626", TRANSCRIBING: "#d97706"}
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, 60, 60), fill=colors.get(state, colors[IDLE]))
    if state == RECORDING:
        d.rounded_rectangle((21, 21, 43, 43), radius=5, fill="white")
    else:
        d.rounded_rectangle((25, 13, 39, 37), radius=7, fill="white")
        d.arc((17, 23, 47, 47), start=0, end=180, fill="white", width=4)
        d.line((32, 47, 32, 53), fill="white", width=4)
        d.line((23, 53, 41, 53), fill="white", width=4)
    return img


class Tray:
    def __init__(self, app: "LsttApp"):
        import pystray

        self.app = app
        self._icons = {state: _make_icon(state) for state in _STATES}
        self.icon = pystray.Icon(
            "lstt",
            self._icons[WARMING],
            self._title(),
            menu=pystray.Menu(
                pystray.MenuItem(
                    "Settings…",
                    lambda icon, item: app.ui_queue.put(("action", "settings")),
                    default=True,
                    enabled=lambda item: app.can_open_settings(),
                ),
                pystray.MenuItem(
                    "Cancel recording",
                    lambda icon, item: app.ui_queue.put(("action", "cancel")),
                    enabled=lambda item: app.state == RECORDING,
                ),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(
                    "Quit",
                    lambda icon, item: app.ui_queue.put(("action", "quit")),
                ),
            ),
        )

    def _title(self) -> str:
        state = self.app.state
        if state == IDLE:
            cfg = self.app.config
            return f"LSTT — Ready · {cfg.mode} · {cfg.hotkey}"[:127]
        return _STATE_TITLES.get(state, "LSTT")[:127]

    def start(self) -> None:
        self.icon.run_detached()

    def stop(self) -> None:
        try:
            self.icon.stop()
        except Exception:
            log.exception("stopping tray icon failed")

    def refresh(self) -> None:
        try:
            self.icon.icon = self._icons.get(self.app.state, self._icons[IDLE])
            self.icon.title = self._title()
            self.icon.update_menu()
        except Exception:
            log.exception("updating tray icon failed")

    def notify(self, message: str) -> None:
        try:
            if self.icon.visible:
                self.icon.notify(message, "LSTT")
        except Exception:
            log.exception("tray notification failed")


# --------------------------------------------------------------------------- settings dialog

class SettingsDialog:
    def __init__(self, app: "LsttApp", cfg: Config, devices: list[str]):
        self.app = app
        self.cfg = cfg
        self._capturing = False
        self._capture: CaptureController | None = None
        self._closed = False

        self.win = tk.Toplevel(app.root)
        self.win.title("LSTT Settings")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)

        self.hotkey_var = tk.StringVar(value=cfg.hotkey)
        self.mode_var = tk.StringVar(value=cfg.mode)
        self.style_var = tk.StringVar(value=cfg.style)
        self.insert_var = tk.StringVar(value=cfg.insert_mode)
        self.restore_var = tk.BooleanVar(value=cfg.restore_clipboard)
        self.mic_var = tk.StringVar(value=cfg.mic or "System default")
        self.gate_var = tk.BooleanVar(value=cfg.energy_gate)
        self.gate_db_var = tk.StringVar(value=f"{cfg.gate_dbfs:g}")
        self.hint_var = tk.StringVar(value=self._HINT)

        devices = ["System default", *devices]
        values = list(dict.fromkeys(devices))
        if cfg.mic and cfg.mic not in values:
            values.append(cfg.mic)
        self._build(values)
        self.win.update_idletasks()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        x = max(0, (self.win.winfo_screenwidth() - w) // 2)
        y = max(0, (self.win.winfo_screenheight() - h) // 2)
        self.win.geometry(f"+{x}+{y}")
        self.win.lift()
        self.win.focus_force()

    _HINT = (
        "Click Record, then press a shortcut: a combo (Ctrl+Alt+Space), a single key "
        "(F9, F13, Pause…), a left/right modifier alone, or a mouse side/middle button. "
        "Esc cancels capture."
    )

    def _build(self, mic_values: list[str]) -> None:
        outer = ttk.Frame(self.win, padding=12)
        outer.grid(row=0, column=0, sticky="nsew")

        shortcut = ttk.LabelFrame(outer, text="Shortcut", padding=10)
        shortcut.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        row = ttk.Frame(shortcut)
        row.grid(row=0, column=0, sticky="ew")
        ttk.Label(row, text="Trigger:").pack(side="left")
        self.hotkey_label = ttk.Label(row, textvariable=self.hotkey_var, font=("Segoe UI", 10, "bold"))
        self.hotkey_label.pack(side="left", padx=(8, 12))
        self.capture_btn = ttk.Button(row, text="Record shortcut…", command=self._toggle_capture)
        self.capture_btn.pack(side="left")
        hint = ttk.Label(shortcut, textvariable=self.hint_var, wraplength=400, foreground="#555555")
        hint.grid(row=1, column=0, sticky="w", pady=(6, 8))
        modes = ttk.Frame(shortcut)
        modes.grid(row=2, column=0, sticky="w")
        ttk.Radiobutton(modes, text="Hold to talk (release to transcribe)", variable=self.mode_var,
                        value="hold").pack(side="left", padx=(0, 12))
        ttk.Radiobutton(modes, text="Press to toggle", variable=self.mode_var,
                        value="toggle").pack(side="left")

        output = ttk.LabelFrame(outer, text="Output", padding=10)
        output.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(output, text="Transcript style:").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(output, text="Verbatim (keep fillers)", variable=self.style_var,
                        value="verbatim").grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(output, text="Clean", variable=self.style_var,
                        value="clean").grid(row=0, column=2, sticky="w")
        ttk.Label(output, text="Insert at cursor:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Radiobutton(output, text="Paste (Ctrl+V)", variable=self.insert_var,
                        value="paste").grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Radiobutton(output, text="Type (Unicode keystrokes)", variable=self.insert_var,
                        value="type").grid(row=1, column=2, sticky="w", pady=(4, 0))
        restore = ttk.Checkbutton(
            output,
            text="Restore clipboard after paste (rich clipboards are typed instead, never overwritten)",
            variable=self.restore_var,
        )
        restore.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        audio = ttk.LabelFrame(outer, text="Microphone", padding=10)
        audio.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(audio, text="Input:").grid(row=0, column=0, sticky="w")
        mic_box = ttk.Combobox(audio, textvariable=self.mic_var, values=mic_values,
                               state="readonly", width=56)
        mic_box.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        gate_row = ttk.Frame(audio)
        gate_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Checkbutton(gate_row, text="Skip silence (energy gate)", variable=self.gate_var).pack(side="left")
        ttk.Label(gate_row, text="Threshold (dBFS):").pack(side="left", padx=(16, 4))
        self.gate_spin = ttk.Spinbox(gate_row, from_=-120, to=-20, increment=1,
                                     textvariable=self.gate_db_var, width=6)
        self.gate_spin.pack(side="left")
        ttk.Label(audio, text="A clip whose loudest 20 ms frame is below the threshold is not transcribed.",
                  foreground="#555555").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        buttons = ttk.Frame(outer)
        buttons.grid(row=3, column=0, sticky="e", pady=(4, 0))
        ttk.Button(buttons, text="Cancel", command=self.cancel).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="Save", command=self.save).pack(side="left")

    def _toggle_capture(self) -> None:
        if self._closed:
            return
        if self._capturing:
            self._stop_capture()
            self._set_capture_ui(False)
            self.hint_var.set("Capture cancelled. Click Record shortcut… to try again.")
            return
        self.win.focus_set()
        controller = CaptureController(lambda spec: self.app.ui_queue.put(("capture_done", spec)))
        try:
            controller.start()
        except Exception as exc:
            controller.stop()
            messagebox.showerror("Shortcut capture failed", f"Could not install the capture hook:\n{exc}",
                                 parent=self.win)
            return
        self._capture = controller
        self._capturing = True
        self._set_capture_ui(True)
        self.hint_var.set("Listening… press your shortcut now (Esc cancels).")

    def _stop_capture(self) -> None:
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        self._capturing = False

    def _set_capture_ui(self, capturing: bool) -> None:
        self.capture_btn.configure(text="Cancel capture" if capturing else "Record shortcut…")

    def on_capture(self, spec: str | None) -> None:
        if self._closed or not self._capturing:
            return
        self._stop_capture()
        self._set_capture_ui(False)
        if spec is None:
            self.hint_var.set("Capture cancelled. Click Record shortcut… to try again.")
            return
        try:
            canonical = Hotkey.parse(spec).spec
        except ValueError as exc:
            self.hint_var.set(f"Not usable as a trigger: {exc}")
            return
        self.hotkey_var.set(canonical)
        self.hint_var.set(f"Shortcut captured: {canonical}")

    def save(self) -> None:
        if self._closed:
            return
        self._stop_capture()
        self._set_capture_ui(False)
        try:
            hotkey = Hotkey.parse(self.hotkey_var.get().strip().lower()).spec
        except ValueError as exc:
            messagebox.showwarning("Invalid shortcut", f"{exc}\n\nClick Record shortcut… and try again.",
                                   parent=self.win)
            return
        try:
            gate_db = float(self.gate_db_var.get())
            if not (-120.0 <= gate_db <= 0.0):
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid threshold", "Energy-gate threshold must be between -120 and 0 dBFS.",
                                   parent=self.win)
            return
        mic = self.mic_var.get().strip()
        if mic == "System default":
            mic = ""
        new_cfg = replace(
            self.cfg,
            hotkey=hotkey,
            mode=self.mode_var.get(),
            style=self.style_var.get(),
            insert_mode=self.insert_var.get(),
            restore_clipboard=bool(self.restore_var.get()),
            mic=mic,
            energy_gate=bool(self.gate_var.get()),
            gate_dbfs=gate_db,
        )
        ok, err = self.app.apply_settings(new_cfg)
        if not ok:
            messagebox.showwarning("Settings not saved", err, parent=self.win)
            return
        self._finish()

    def cancel(self) -> None:
        if self._closed:
            return
        self._finish()

    def _finish(self) -> None:
        if self._closed:
            return
        self._stop_capture()
        self._closed = True
        try:
            self.win.destroy()
        except tk.TclError:
            pass
        self.app.dialog_finished(self)

    def dispose(self) -> None:
        """Called on app shutdown (no callback into app)."""
        if self._closed:
            return
        self._stop_capture()
        self._closed = True
        try:
            self.win.destroy()
        except tk.TclError:
            pass


# --------------------------------------------------------------------------- app controller

@dataclass(frozen=True)
class _Job:
    pcm: object
    style: str
    insert_mode: str
    restore_clipboard: bool
    target_hwnd: int
    audio_s: float


class LsttApp:
    def __init__(self, cfg: Config):
        self.config = cfg
        self._lock = threading.RLock()
        self.state = WARMING
        self.status_msg = ""
        self._closing = False
        self._shutdown_done = False
        self.settings_open = False
        self.dialog: SettingsDialog | None = None
        self._prev_fg = 0
        self.engine: engine_mod.Transcriber | None = None
        self.audio: AudioCapture | None = None
        self._trigger: TriggerListener | None = None
        self._record_target = 0
        self._tray: Tray | None = None
        self.root: tk.Tk | None = None
        self.jobs: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.last_text = ""
        self.last_outcome = ""
        self._worker: threading.Thread | None = None

    # ---- lifecycle

    def run(self) -> None:
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.report_callback_exception = self._tk_exception
        self._tray = Tray(self)
        self._tray.start()
        try:
            self.audio = AudioCapture(self.config.mic)
        except Exception as exc:
            log.warning("microphone unavailable at startup: %s", exc)
            self.audio = None
            self._notify("Microphone unavailable — open Settings to choose one.")
        self._worker = threading.Thread(target=self._worker_main, name="lstt-worker", daemon=True)
        self._worker.start()
        self.root.after(50, self._poll_ui)
        self.root.mainloop()

    def _tk_exception(self, exc, val, tb) -> None:
        log.error("Tk callback failed", exc_info=(exc, val, tb))

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        with self._lock:
            self._closing = True
        log.info("shutting down")
        self._stop_trigger()
        if self.dialog is not None:
            try:
                self.dialog.dispose()
            except Exception:
                log.exception("disposing settings dialog failed")
            self.dialog = None
        if self.audio is not None:
            try:
                self.audio.close()
            except Exception:
                log.exception("closing audio failed")
        eng = self.engine
        if eng is not None:
            eng.cancel()
        self.jobs.put(None)
        if self._tray is not None:
            self._tray.stop()
        if self.root is not None:
            try:
                self.root.quit()
                self.root.destroy()
            except Exception:
                pass

    # ---- state / tray helpers

    @property
    def tray(self) -> Tray | None:
        return self._tray

    @tray.setter
    def tray(self, value: Tray | None) -> None:
        self._tray = value

    def _refresh_tray(self) -> None:
        if self._tray is not None:
            self._tray.refresh()

    def _notify(self, message: str) -> None:
        if self._tray is not None:
            self._tray.notify(message)

    def can_open_settings(self) -> bool:
        with self._lock:
            return self.state == IDLE and not self.settings_open and not self._closing

    def _set_state(self, state: str, msg: str = "") -> None:
        with self._lock:
            self.state = state
            self.status_msg = msg
        self._refresh_tray()

    # ---- global trigger

    def _start_trigger(self) -> None:
        with self._lock:
            if self._closing or self.settings_open or self.state != IDLE or self._trigger is not None:
                return
            cfg = self.config
        try:
            trigger = TriggerListener(cfg.hotkey, cfg.mode,
                                      on_start=self._trigger_start,
                                      on_stop=self._trigger_stop,
                                      on_cancel=self._trigger_cancel)
            trigger.start()
        except Exception as exc:
            log.exception("could not start trigger listener")
            self.ui_queue.put(("notify", f"Global shortcut {cfg.hotkey!r} could not be registered: {exc}"))
            return
        with self._lock:
            if self._closing or self.settings_open or self.state != IDLE:
                trigger.stop()
                return
            self._trigger = trigger
        log.info("listening for %s (%s)", cfg.hotkey, cfg.mode)

    def _stop_trigger(self) -> None:
        with self._lock:
            trigger, self._trigger = self._trigger, None
        if trigger is not None:
            trigger.stop()

    def _trigger_start(self) -> bool:
        notify_msg = ""
        started = False
        with self._lock:
            if (self._closing or self.settings_open or self.state != IDLE or self.engine is None):
                return False
            if self.audio is None:
                notify_msg = "Microphone unavailable — open Settings to choose one."
            else:
                target = get_foreground_window()
                try:
                    self.audio.start()
                except Exception as exc:
                    log.exception("audio.start failed")
                    notify_msg = f"Microphone capture failed: {exc}"
                else:
                    self._record_target = target
                    self.state = RECORDING
                    self.status_msg = ""
                    started = True
        if started:
            self._refresh_tray()
        elif notify_msg:
            self.ui_queue.put(("notify", notify_msg))
        return started

    def _trigger_stop(self) -> None:
        with self._lock:
            if self.state != RECORDING or self.audio is None:
                return
            pcm = self.audio.stop()
            cfg = self.config
            target = self._record_target
        audio_s = len(pcm) / 16000.0
        ok, reason = gate_decision(pcm, enabled=cfg.energy_gate, threshold_dbfs=cfg.gate_dbfs)
        if not ok:
            log.info("recording skipped (%.2fs): %s", audio_s, reason)
            self._set_state(IDLE)
            if reason == "silent":
                self.ui_queue.put(("notify", "No speech detected — nothing transcribed (energy gate)."))
            elif reason == "empty":
                self.ui_queue.put(("notify", "No audio captured — check the microphone."))
            return
        job = _Job(pcm=pcm, style=cfg.style, insert_mode=cfg.insert_mode,
                   restore_clipboard=cfg.restore_clipboard, target_hwnd=target, audio_s=audio_s)
        with self._lock:
            if self._closing:
                return
            self.state = TRANSCRIBING
        self._refresh_tray()
        self.jobs.put(job)

    def _trigger_cancel(self) -> None:
        with self._lock:
            if self.state != RECORDING or self.audio is None:
                return
            self.audio.cancel()
            self.state = IDLE
        self._refresh_tray()

    def _cancel_recording_external(self) -> None:
        with self._lock:
            if self.state != RECORDING:
                return
            if self.audio is not None:
                self.audio.cancel()
            trigger = self._trigger
            self.state = IDLE
        if trigger is not None:
            trigger.reset()
        self._refresh_tray()

    # ---- engine worker

    def _worker_main(self) -> None:
        model_path = resolve_model_path(self.config)
        try:
            eng = engine_mod.Transcriber(model_path)
            warm_ms = eng.warmup()
            log.info("engine ready on %s (warmup %.0f ms)", eng.device, warm_ms)
        except Exception as exc:
            log.exception("engine startup failed")
            self.ui_queue.put(("fatal", f"Could not load the model or Vulkan runtime:\n{exc}"))
            return
        with self._lock:
            if self._closing:
                eng.close()
                return
            self.engine = eng
            self.state = IDLE
            self.status_msg = ""
        self._refresh_tray()
        self._start_trigger()
        try:
            while True:
                job = self.jobs.get()
                if job is None:
                    break
                self._process_job(eng, job)
        finally:
            eng.close()

    def _process_job(self, eng: engine_mod.Transcriber, job: _Job) -> None:
        t0 = time.perf_counter()
        try:
            raw_text, timings = eng.transcribe(job.pcm, job.style)
        except Exception as exc:
            log.exception("transcription failed")
            with self._lock:
                if not self._closing:
                    self.state = IDLE
            self._refresh_tray()
            self.ui_queue.put(("notify", f"Transcription failed: {exc}"))
            return
        t_transcribe = (time.perf_counter() - t0) * 1000.0
        text = strip_repetition_loop(raw_text)
        if text != raw_text:
            log.info("repetition guard collapsed %d -> %d chars", len(raw_text), len(text))
        log.info("transcribed %.2fs audio in %.0f ms (mel %.0f, encode %.0f, decode %.0f), %d chars",
                 job.audio_s, t_transcribe, timings.mel_ms, timings.encode_ms, timings.decode_ms, len(text))

        outcome = "empty"
        if text:
            target_now = get_foreground_window()
            if job.target_hwnd == 0 or target_now != job.target_hwnd:
                outcome = "focus-changed-copied"
                try:
                    copy_to_clipboard(text)
                except Exception:
                    log.exception("copy_to_clipboard on focus change failed")
                self.ui_queue.put(("notify", "Focus changed while transcribing — transcript copied to clipboard, not pasted."))
            else:
                try:
                    outcome = insert_text(text, mode=job.insert_mode, restore=job.restore_clipboard)
                except Exception as exc:
                    log.exception("insert_text failed")
                    outcome = "insert-failed"
                    try:
                        copy_to_clipboard(text)
                    except Exception:
                        log.exception("copy_to_clipboard fallback failed")
                    self.ui_queue.put(("notify", f"Could not insert text ({exc}). Transcript copied to clipboard instead."))
        total_ms = (time.perf_counter() - t0) * 1000.0
        log.info("insert outcome=%s, release-to-done %.0f ms", outcome, total_ms)
        with self._lock:
            self.last_text = text
            self.last_outcome = outcome
            if not self._closing:
                self.state = IDLE
        self._refresh_tray()

    # ---- settings

    def _open_settings(self) -> None:
        with self._lock:
            if self.state != IDLE or self.settings_open or self._closing or self.dialog is not None:
                return
            self.settings_open = True
            cfg = self.config
        self._prev_fg = get_foreground_window()
        self._stop_trigger()
        try:
            devices = list_input_devices()
        except Exception:
            log.exception("listing microphones failed")
            devices = []
        try:
            self.dialog = SettingsDialog(self, cfg, devices)
        except Exception:
            log.exception("opening settings failed")
            self.dialog = None
            with self._lock:
                self.settings_open = False
            self._start_trigger()
            return
        self._refresh_tray()

    def apply_settings(self, new_cfg: Config) -> tuple[bool, str]:
        old = self.config
        audio_created = False
        audio_reopened = False
        if self.audio is None:
            try:
                audio = AudioCapture(new_cfg.mic)
            except Exception as exc:
                return False, f"Could not open microphone:\n{exc}"
            self.audio = audio
            audio_created = True
        elif new_cfg.mic != old.mic:
            try:
                self.audio.reopen(new_cfg.mic)
            except Exception as exc:
                return False, f"Could not open microphone:\n{exc}"
            audio_reopened = True
        try:
            save_config(new_cfg)
        except Exception as exc:
            log.exception("saving config failed")
            if audio_created:
                self.audio.close()
                self.audio = None
            elif audio_reopened:
                try:
                    self.audio.reopen(old.mic)
                except Exception:
                    log.exception("reverting microphone after config save failure failed")
            return False, f"Could not save config:\n{exc}"
        self.config = new_cfg
        log.info("settings saved: %s", asdict(new_cfg))
        return True, ""

    def dialog_finished(self, dialog: SettingsDialog) -> None:
        if self.dialog is not dialog:
            return
        self.dialog = None
        with self._lock:
            self.settings_open = False
            can_start = self.state == IDLE and not self._closing
        prev = self._prev_fg
        self._prev_fg = 0
        if can_start:
            self._start_trigger()
        self._refresh_tray()
        if prev:
            self.root.after(80, lambda: _restore_foreground(prev))

    # ---- UI event pump (main thread)

    def _poll_ui(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                try:
                    self._handle_ui(kind, payload)
                except Exception:
                    log.exception("UI action %s failed", kind)
        except queue.Empty:
            pass
        if not self._shutdown_done:
            try:
                self.root.after(50, self._poll_ui)
            except tk.TclError:
                pass

    def _handle_ui(self, kind: str, payload) -> None:
        if kind == "notify":
            self._notify(str(payload))
        elif kind == "action":
            if payload == "settings":
                self._open_settings()
            elif payload == "cancel":
                self._cancel_recording_external()
            elif payload == "quit":
                self.shutdown()
        elif kind == "capture_done":
            if self.dialog is not None:
                self.dialog.on_capture(payload)
        elif kind == "fatal":
            log.error("fatal startup error: %s", payload)
            try:
                messagebox.showerror("LSTT could not start", str(payload))
            except Exception:
                log.exception("showing fatal error dialog failed")
            self.shutdown()


# --------------------------------------------------------------------------- entry point

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.SetForegroundWindow.argtypes = (ctypes.c_void_p,)
_user32.SetForegroundWindow.restype = ctypes.c_bool
_user32.MessageBoxW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint)
_user32.MessageBoxW.restype = ctypes.c_int
_kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
_kernel32.CreateMutexW.restype = ctypes.c_void_p
_kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
_kernel32.CloseHandle.restype = ctypes.c_bool


_user32.GetClassNameW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int)
_user32.GetClassNameW.restype = ctypes.c_int
_user32.IsWindow.argtypes = (ctypes.c_void_p,)
_user32.IsWindow.restype = ctypes.c_bool


def _restore_foreground(hwnd: int) -> None:
    try:
        if not _user32.IsWindow(ctypes.c_void_p(hwnd)):
            return
        buf = ctypes.create_unicode_buffer(64)
        _user32.GetClassNameW(ctypes.c_void_p(hwnd), buf, len(buf))
        if buf.value in ("Shell_TrayWnd", "WorkerW", "Progman", "TrayNotifyWnd"):
            return
        _user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
    except Exception:
        log.debug("could not restore foreground window", exc_info=True)


def _message_box(text: str, title: str = "LSTT") -> None:
    try:
        _user32.MessageBoxW(None, text, title, 0x40)
    except Exception:
        pass


def _acquire_single_instance() -> int | None:
    ctypes.set_last_error(0)
    handle = _kernel32.CreateMutexW(None, False, "Local\\LSTT_Dictation_Tray")
    err = ctypes.get_last_error()
    if not handle:
        return -1
    if err == 183:  # ERROR_ALREADY_EXISTS
        _kernel32.CloseHandle(handle)
        return None
    return int(handle)


def _configure_logging() -> None:
    root = logging.getLogger()
    if any(getattr(h, "_lstt", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        log_path = config_dir() / "lstt.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=1, encoding="utf-8")
        fh.setFormatter(fmt)
        fh._lstt = True  # type: ignore[attr-defined]
        root.addHandler(fh)
    except Exception:
        pass
    if sys.stderr is not None:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        sh._lstt = True  # type: ignore[attr-defined]
        root.addHandler(sh)


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    instance = _acquire_single_instance()
    if instance is None:
        _message_box("LSTT is already running — use its tray icon.")
        return 0
    try:
        engine_mod.setup_native_logging()
        cfg = load_config()
        log.info("starting LSTT (config=%s)", asdict(cfg))
        app = LsttApp(cfg)
        app.run()
        return 0
    except Exception as exc:
        log.exception("fatal error")
        _message_box(f"LSTT failed to start:\n{exc}")
        return 1
    finally:
        if instance and instance > 0:
            _kernel32.CloseHandle(ctypes.c_void_p(instance))


if __name__ == "__main__":
    raise SystemExit(main())
