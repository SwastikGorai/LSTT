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
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import engine as engine_mod
from . import modeldl, training_store
from .audio import AudioCapture, list_input_devices
from .config import (
    DEFAULT_MODEL_NAME,
    Config,
    config_dir,
    default_model_path,
    load_config,
    models_dir,
    resolve_model_path,
    save_config,
)
from .hotkeys import CaptureController, Hotkey, TriggerListener
from .inject import (
    copy_to_clipboard,
    get_foreground_window,
    insert_text,
)
from .textutil import gate_decision, split_paragraphs, strip_repetition_loop

log = logging.getLogger("lstt.app")

WARMING, IDLE, RECORDING, TRANSCRIBING = "warming", "idle", "recording", "transcribing"
_STATES = (WARMING, IDLE, RECORDING, TRANSCRIBING)
_STATE_TITLES = {
    WARMING: "LSTT — Warming up…",
    IDLE: "LSTT — Ready",
    RECORDING: "LSTT — Recording… (Esc cancels)",
    TRANSCRIBING: "LSTT — Transcribing…",
}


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
    def __init__(self, app: LsttApp):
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
                pystray.MenuItem(
                    "Personalize (scratchpad)…",
                    lambda icon, item: app.ui_queue.put(("action", "scratchpad")),
                    enabled=lambda item: app.can_open_settings(),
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


STREAM_PREVIEW_FIRST_S = 1.1
STREAM_PREVIEW_INTERVAL_S = 0.9
STREAM_PREVIEW_MIN_AUDIO_S = 1.0
_STOP = object()


class PreviewOverlay:
    """Non-activating, topmost overlay showing provisional streaming text."""

    WIDTH = 640

    def __init__(self, root: tk.Misc):
        self.win = tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        try:
            self.win.attributes("-alpha", 0.95)
        except tk.TclError:
            pass
        self.win.configure(bg="#111827")
        self.outer = tk.Frame(self.win, bg="#111827", padx=14, pady=10)
        self.outer.pack(fill="both", expand=True)
        tk.Label(
            self.outer,
            text="LIVE PREVIEW · EXPERIMENTAL",
            font=("Segoe UI", 8, "bold"),
            fg="#9ca3af",
            bg="#111827",
            anchor="w",
        ).pack(fill="x")
        self.text_var = tk.StringVar(master=self.win, value="Listening…")
        self.label = tk.Label(
            self.outer,
            textvariable=self.text_var,
            font=("Segoe UI", 11),
            fg="#f9fafb",
            bg="#111827",
            justify="left",
            anchor="w",
            wraplength=self.WIDTH - 34,
        )
        self.label.pack(fill="both", expand=True, pady=(4, 0))
        self._visible = False
        self._text = ""
        self.win.update_idletasks()
        self._make_no_activate()
        self._place()

    def _make_no_activate(self) -> None:
        try:
            hwnd = int(_user32.GetAncestor(ctypes.c_void_p(self.win.winfo_id()), 2) or 0)
            if not hwnd:
                return
            ex = int(_user32.GetWindowLongPtrW(ctypes.c_void_p(hwnd), GWL_EXSTYLE))
            _user32.SetWindowLongPtrW(ctypes.c_void_p(hwnd), GWL_EXSTYLE, ex | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        except Exception:
            log.exception("could not set overlay no-activate style")

    def _place(self) -> None:
        try:
            h = max(82, int(self.outer.winfo_reqheight()))
            sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
            x = max(0, (sw - self.WIDTH) // 2)
            y = max(0, sh - h - 72)
            self.win.geometry(f"{self.WIDTH}x{h}+{x}+{y}")
        except tk.TclError:
            pass

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        text = (text or "").strip()
        if text == self._text:
            return
        self._text = text
        shown = text if text else "Listening…"
        if len(shown) > 600:
            shown = "…" + shown[-599:]
        self.text_var.set(shown)
        if self._visible:
            try:
                self.win.update_idletasks()
                self._place()
            except tk.TclError:
                pass

    def show(self) -> None:
        if self._visible:
            return
        self._visible = True
        self.win.deiconify()

    def hide(self) -> None:
        if not self._visible:
            return
        self._visible = False
        try:
            self.win.withdraw()
        except tk.TclError:
            pass

    def dispose(self) -> None:
        self._visible = False
        try:
            self.win.destroy()
        except tk.TclError:
            pass


class SettingsDialog:
    def __init__(self, app: LsttApp, cfg: Config, devices: list[str]):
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
        self.preview_var = tk.BooleanVar(value=cfg.stream_preview)
        self.model_var = tk.StringVar(value=str(resolve_model_path(cfg)))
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
        ttk.Radiobutton(modes, text="Hold to talk (release to transcribe)", variable=self.mode_var, value="hold").pack(
            side="left", padx=(0, 12)
        )
        ttk.Radiobutton(modes, text="Press to toggle", variable=self.mode_var, value="toggle").pack(side="left")

        output = ttk.LabelFrame(outer, text="Output", padding=10)
        output.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(output, text="Transcript style:").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(output, text="Verbatim (keep fillers)", variable=self.style_var, value="verbatim").grid(
            row=0, column=1, sticky="w"
        )
        ttk.Radiobutton(output, text="Clean", variable=self.style_var, value="clean").grid(row=0, column=2, sticky="w")
        ttk.Label(output, text="Insert at cursor:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Radiobutton(output, text="Paste (Ctrl+V)", variable=self.insert_var, value="paste").grid(
            row=1, column=1, sticky="w", pady=(4, 0)
        )
        ttk.Radiobutton(output, text="Type (Unicode keystrokes)", variable=self.insert_var, value="type").grid(
            row=1, column=2, sticky="w", pady=(4, 0)
        )
        restore = ttk.Checkbutton(
            output,
            text="Restore clipboard after paste (rich clipboards are typed instead, never overwritten)",
            variable=self.restore_var,
        )
        restore.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        audio = ttk.LabelFrame(outer, text="Microphone", padding=10)
        audio.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(audio, text="Input:").grid(row=0, column=0, sticky="w")
        mic_box = ttk.Combobox(audio, textvariable=self.mic_var, values=mic_values, state="readonly", width=56)
        mic_box.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        gate_row = ttk.Frame(audio)
        gate_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Checkbutton(gate_row, text="Skip silence (energy gate)", variable=self.gate_var).pack(side="left")
        ttk.Label(gate_row, text="Threshold (dBFS):").pack(side="left", padx=(16, 4))
        self.gate_spin = ttk.Spinbox(gate_row, from_=-120, to=-20, increment=1, textvariable=self.gate_db_var, width=6)
        self.gate_spin.pack(side="left")
        ttk.Label(
            audio,
            text="A clip whose loudest 20 ms frame is below the threshold is not transcribed.",
            foreground="#555555",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        model = ttk.LabelFrame(outer, text="Model", padding=10)
        model.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(model, textvariable=self.model_var, wraplength=420, foreground="#333333").grid(
            row=0, column=0, sticky="w"
        )
        model_btns = ttk.Frame(model)
        model_btns.grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Button(model_btns, text="Choose GGUF…", command=self._choose_model).pack(side="left")
        ttk.Button(model_btns, text="Use default", command=self._use_default_model).pack(side="left", padx=(8, 0))
        ttk.Label(
            model,
            text="Any compatible .gguf works (e.g. a fine-tuned model). Saving with a new model reloads it.",
            wraplength=420,
            foreground="#555555",
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))

        exp = ttk.LabelFrame(outer, text="Experimental", padding=10)
        exp.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        ttk.Checkbutton(exp, text="Live preview while recording", variable=self.preview_var).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            exp,
            text="Re-transcribes the whole clip every ~0.9 s and shows provisional text in a no-focus "
            "overlay. The final transcript is still produced from the full clip and pasted on release.",
            wraplength=400,
            foreground="#555555",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        buttons = ttk.Frame(outer)
        buttons.grid(row=5, column=0, sticky="e", pady=(4, 0))
        ttk.Button(buttons, text="Cancel", command=self.cancel).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="Save", command=self.save).pack(side="left")

    def _choose_model(self) -> None:
        if self._closed:
            return
        current = Path(self.model_var.get())
        start = current.parent if current.parent.is_dir() else models_dir()
        chosen = filedialog.askopenfilename(
            parent=self.win,
            title="Choose a transcription model (.gguf)",
            initialdir=str(start),
            filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")],
        )
        if chosen:
            self.model_var.set(chosen)

    def _use_default_model(self) -> None:
        if not self._closed:
            self.model_var.set(str(default_model_path()))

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
            messagebox.showerror(
                "Shortcut capture failed", f"Could not install the capture hook:\n{exc}", parent=self.win
            )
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
            messagebox.showwarning(
                "Invalid shortcut", f"{exc}\n\nClick Record shortcut… and try again.", parent=self.win
            )
            return
        try:
            gate_db = float(self.gate_db_var.get())
            if not (-120.0 <= gate_db <= 0.0):
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "Invalid threshold", "Energy-gate threshold must be between -120 and 0 dBFS.", parent=self.win
            )
            return
        mic = self.mic_var.get().strip()
        if mic == "System default":
            mic = ""
        model_sel = self.model_var.get().strip()
        model_path = ""
        if model_sel:
            sel = Path(model_sel)
            model_path = "" if sel.resolve() == default_model_path().resolve() else str(sel)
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
            stream_preview=bool(self.preview_var.get()),
            model_path=model_path,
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


MAX_RECORD_SECONDS = 30.0
MIN_RECORD_SECONDS = 0.25
MILESTONE_CLIPS = 16


def should_offer_milestone(saved: int, already_prompted: bool, milestone: int = MILESTONE_CLIPS) -> bool:
    """After a batch of saved clips, offer the finish/keep-recording choice once."""
    return saved >= milestone and not already_prompted


def is_trainable_clip_seconds(
    duration_s: float, *, min_s: float = MIN_RECORD_SECONDS, max_s: float = MAX_RECORD_SECONDS
) -> bool:
    """Only clips in this duration range may become training pairs."""
    return min_s <= duration_s <= max_s


class ScratchpadDialog:
    """One paragraph at a time: user types/pastes a paragraph, reads it aloud, saves, repeat."""

    def __init__(self, app: LsttApp):
        self.app = app
        self._closed = False
        self._paragraph: str | None = None
        self._number = 0
        self._clip = None
        self._wav: bytes | None = None
        self._recording = False
        self._rec_started = 0.0
        self._tick_id: str | None = None
        self._saved = 0
        self._saved_s = 0.0
        self._milestone_prompted = False
        self.win = tk.Toplevel(app.root)
        self.win.title("LSTT — Personalize (scratchpad)")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.outer = ttk.Frame(self.win, padding=14)
        self.outer.grid(row=0, column=0, sticky="nsew")
        self._build_step1()
        self._build_step2()
        self._build_milestone()
        self._build_step3()
        self._show_input()
        self.win.update_idletasks()
        w = self.win.winfo_reqwidth()
        x = max(0, (self.win.winfo_screenwidth() - w) // 2)
        y = max(0, (self.win.winfo_screenheight() - self.win.winfo_reqheight()) // 3)
        self.win.geometry(f"+{x}+{y}")
        self.win.lift()
        self.win.focus_force()

    def _build_step1(self) -> None:
        self.step1 = ttk.Frame(self.outer)
        self.step1.grid(row=0, column=0, sticky="nsew")
        self.input_head_var = tk.StringVar()
        ttk.Label(self.step1, textvariable=self.input_head_var, font=("Segoe UI", 11, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            self.step1,
            text="Type or paste ONE paragraph here, in your own words, names and technical terms. "
            "It is recorded as-is — we never split it. If recording reaches the 30 s limit it stops and asks "
            "you to shorten the paragraph. After each saved clip the next paragraph is asked automatically; "
            "after 16 clips you can finish or record more paragraphs.",
            wraplength=560,
            justify="left",
            foreground="#555555",
        ).grid(row=1, column=0, sticky="w", pady=(6, 8))
        self.paste_text = tk.Text(self.step1, width=72, height=6, wrap="word", font=("Segoe UI", 10))
        self.paste_text.grid(row=2, column=0, sticky="nsew")
        self.paste_text.focus_set()
        btns = ttk.Frame(self.step1)
        btns.grid(row=3, column=0, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Cancel", command=self.close).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Next: read & record →", command=self._start_reading).pack(side="left")

    def _build_step2(self) -> None:
        self.step2 = ttk.Frame(self.outer)
        self.step2.grid(row=0, column=0, sticky="nsew")
        self.step2.grid_remove()
        self.progress_var = tk.StringVar()
        ttk.Label(self.step2, textvariable=self.progress_var, font=("Segoe UI", 11, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            self.step2,
            text="Read this paragraph aloud, then click Record and stop when you're done.",
            foreground="#555555",
        ).grid(row=1, column=0, sticky="w", pady=(4, 6))
        self.segment_text = tk.Text(
            self.step2, width=68, height=6, wrap="word", font=("Segoe UI", 13), state="disabled"
        )
        self.segment_text.grid(row=2, column=0, sticky="nsew")
        self.record_status = tk.StringVar(value="")
        ttk.Label(self.step2, textvariable=self.record_status, foreground="#333333").grid(
            row=3, column=0, sticky="w", pady=(8, 6)
        )
        btns = ttk.Frame(self.step2)
        btns.grid(row=4, column=0, sticky="ew")
        self.record_btn = ttk.Button(btns, text="● Record", command=self._toggle_record)
        self.record_btn.pack(side="left")
        self.play_btn = ttk.Button(btns, text="▶ Play", command=self._play, state="disabled")
        self.play_btn.pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Finish", command=self._finish).pack(side="right")
        ttk.Button(btns, text="Skip", command=self._skip).pack(side="right", padx=(0, 16))
        self.save_btn = ttk.Button(btns, text="Save & next →", command=self._save_and_next, state="disabled")
        self.save_btn.pack(side="right", padx=(0, 8))

    def _build_milestone(self) -> None:
        self.step_milestone = ttk.Frame(self.outer)
        self.step_milestone.grid(row=0, column=0, sticky="nsew")
        self.step_milestone.grid_remove()
        self.milestone_var = tk.StringVar()
        ttk.Label(
            self.step_milestone,
            textvariable=self.milestone_var,
            font=("Segoe UI", 11, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            self.step_milestone,
            text="Clips are saved as you go. Save & continue to finish this batch, or use more voice & "
            "paragraphs to keep recording.",
            wraplength=560,
            justify="left",
            foreground="#555555",
        ).grid(row=1, column=0, sticky="w", pady=(6, 10))
        btns = ttk.Frame(self.step_milestone)
        btns.grid(row=2, column=0, sticky="e")
        ttk.Button(btns, text="Record more paragraphs", command=self._show_input).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Save & continue", command=self._show_summary).pack(side="left")

    def _build_step3(self) -> None:
        self.step3 = ttk.Frame(self.outer)
        self.step3.grid(row=0, column=0, sticky="nsew")
        self.step3.grid_remove()
        ttk.Label(self.step3, text="Calibration clips saved", font=("Segoe UI", 11, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.summary_var = tk.StringVar()
        ttk.Label(self.step3, textvariable=self.summary_var, wraplength=540, justify="left").grid(
            row=1, column=0, sticky="w", pady=(8, 10)
        )
        btns = ttk.Frame(self.step3)
        btns.grid(row=2, column=0, sticky="e")
        ttk.Button(btns, text="Record more paragraphs", command=self._show_input).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Done", command=self.close).pack(side="left")

    def _show_input(self) -> None:
        self._stop_sound()
        self._clip = None
        self._recording = False
        self._paragraph = None
        self._number += 1
        self.input_head_var.set(f"Paragraph {self._number} — type or paste one paragraph")
        self.paste_text.delete("1.0", "end")
        self.step2.grid_remove()
        self.step_milestone.grid_remove()
        self.step3.grid_remove()
        self.step1.grid()
        self.paste_text.focus_set()

    def _start_reading(self) -> None:
        if self._closed:
            return
        paragraphs = split_paragraphs(self.paste_text.get("1.0", "end-1c"))
        if not paragraphs:
            messagebox.showwarning("Nothing to read", "Type or paste a paragraph first.", parent=self.win)
            return
        if len(paragraphs) > 1:
            messagebox.showwarning(
                "One paragraph at a time",
                "You entered more than one paragraph. Paste or type ONE paragraph here — the next paragraph "
                "is asked after you record and save this one.",
                parent=self.win,
            )
            return
        self._paragraph = paragraphs[0]
        self.step1.grid_remove()
        self.step3.grid_remove()
        self.step_milestone.grid_remove()
        self.step2.grid()
        self._show_paragraph()

    def _show_paragraph(self) -> None:
        self._stop_sound()
        self._clip = None
        self._recording = False
        self.progress_var.set(f"Paragraph {self._number} — read aloud")
        self.segment_text.configure(state="normal")
        self.segment_text.delete("1.0", "end")
        self.segment_text.insert("1.0", self._paragraph or "")
        self.segment_text.configure(state="disabled")
        self._set_recorded_ui(False)
        self.record_status.set("Click Record, read the paragraph above, then stop.")

    def _show_milestone(self) -> None:
        self._stop_sound()
        self._clip = None
        self._recording = False
        self.step1.grid_remove()
        self.step2.grid_remove()
        self.step3.grid_remove()
        self.step_milestone.grid()
        plural = "" if self._saved == 1 else "s"
        self.milestone_var.set(f"Saved {self._saved} clip{plural} ({self._saved_s:.1f} s total)")

    def _show_summary(self) -> None:
        self._stop_sound()
        self._clip = None
        self._recording = False
        self.step2.grid_remove()
        self.step1.grid_remove()
        self.step_milestone.grid_remove()
        self.step3.grid()
        plural = "" if self._saved == 1 else "s"
        self.summary_var.set(
            f"Saved {self._saved} clip{plural} ({self._saved_s:.1f} s total) to:\n{training_store.clips_dir()}"
        )

    def _set_recorded_ui(self, recorded: bool) -> None:
        state = "normal" if recorded else "disabled"
        self.play_btn.configure(state=state)
        self.save_btn.configure(state=state)
        if not self._recording:
            self.record_btn.configure(text="● Re-record" if recorded else "● Record")

    def _toggle_record(self) -> None:
        if self._closed:
            return
        if self._recording:
            self._stop_recording()
        else:
            self._begin_recording()

    def _begin_recording(self) -> None:
        audio = self.app.audio
        if audio is None:
            try:
                audio = AudioCapture(self.app.config.mic)
                self.app.audio = audio
            except Exception as exc:
                log.warning("microphone unavailable for scratchpad: %s", exc)
                messagebox.showerror("Microphone unavailable", f"Could not open microphone:\n{exc}", parent=self.win)
                return
        self._stop_sound()
        try:
            audio.start()
        except Exception as exc:
            messagebox.showerror("Could not start recording", str(exc), parent=self.win)
            return
        self._clip = None
        self._recording = True
        self._rec_started = time.monotonic()
        self._set_recorded_ui(False)
        self.record_btn.configure(text="■ Stop & use")
        self.record_status.set(f"Recording… 0.0 s (max {MAX_RECORD_SECONDS:.0f} s)")
        self._tick()

    def _reoffer_smaller_paragraph(self) -> None:
        """Over-limit take was discarded: send the user back to the text with the paragraph to shrink."""
        original = self._paragraph or ""
        self._stop_sound()
        self._clip = None
        self._recording = False
        self._paragraph = None
        self.step2.grid_remove()
        self.step3.grid_remove()
        self.step_milestone.grid_remove()
        self.step1.grid()
        self.input_head_var.set(f"Paragraph {self._number} — choose a smaller paragraph")
        self.paste_text.delete("1.0", "end")
        self.paste_text.insert("1.0", original)
        messagebox.showwarning(
            "Paragraph too long",
            f"That take hit the {MAX_RECORD_SECONDS:.0f} s limit and was not saved. Choose a smaller paragraph — "
            "split it into shorter paragraphs and record one at a time.",
            parent=self.win,
        )
        self.paste_text.focus_set()

    def _tick(self) -> None:
        if self._closed or not self._recording:
            return
        elapsed = time.monotonic() - self._rec_started
        if elapsed >= MAX_RECORD_SECONDS:
            self._abort_recording()
            self._clip = None
            self._set_recorded_ui(False)
            self._reoffer_smaller_paragraph()
            return
        self.record_status.set(f"Recording… {elapsed:.1f} s (max {MAX_RECORD_SECONDS:.0f} s)")
        self._tick_id = self.win.after(100, self._tick)

    def _stop_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._tick_id is not None:
            try:
                self.win.after_cancel(self._tick_id)
            except tk.TclError:
                pass
            self._tick_id = None
        audio = self.app.audio
        pcm = audio.stop() if audio is not None else None
        duration = 0.0 if pcm is None else len(pcm) / 16000.0
        if pcm is None or duration < MIN_RECORD_SECONDS:
            self._clip = None
            self._set_recorded_ui(False)
            self.record_status.set("Too short — click Record and try again.")
            return
        if not is_trainable_clip_seconds(duration):
            self._clip = None
            self._set_recorded_ui(False)
            self._reoffer_smaller_paragraph()
            return
        self._clip = pcm
        self._set_recorded_ui(True)
        if duration >= MAX_RECORD_SECONDS - 0.1:
            self.record_status.set(
                f"Recorded {duration:.1f} s — close to the {MAX_RECORD_SECONDS:.0f} s limit; "
                "re-record if you didn't finish the paragraph."
            )
        else:
            self.record_status.set(f"Recorded {duration:.1f} s — play it back or save.")

    def _abort_recording(self) -> None:
        if self._recording:
            self._recording = False
            if self._tick_id is not None:
                try:
                    self.win.after_cancel(self._tick_id)
                except tk.TclError:
                    pass
                self._tick_id = None
        audio = self.app.audio
        if audio is not None:
            try:
                audio.cancel()
            except Exception:
                log.exception("canceling scratchpad recording failed")

    def _play(self) -> None:
        if self._clip is None:
            return
        try:
            import winsound

            wav = training_store.pcm16_wav_bytes(self._clip, training_store.SAMPLE_RATE)
            self._wav = wav
            winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception as exc:
            log.warning("playing clip failed: %s", exc)

    def _save_and_next(self) -> None:
        if self._clip is None or self._paragraph is None:
            return
        text = self._paragraph
        duration = len(self._clip) / 16000.0
        if not is_trainable_clip_seconds(duration):
            self._clip = None
            self._set_recorded_ui(False)
            messagebox.showwarning(
                "Clip not saved",
                f"This recording is {duration:.1f} s, outside the {MIN_RECORD_SECONDS:.2f}-"
                f"{MAX_RECORD_SECONDS:.0f} s training range. Split the paragraph into shorter ones and record again.",
                parent=self.win,
            )
            return
        try:
            pair = training_store.save_pair(
                self._clip,
                text,
                "",
                style=self.app.config.style,
                model=resolve_model_path(self.app.config).name,
                source="scratchpad",
            )
        except Exception as exc:
            log.exception("saving scratchpad pair failed")
            messagebox.showerror("Could not save", str(exc), parent=self.win)
            return
        log.info(
            "saved training pair %s (%.1fs, %d chars, source=scratchpad)",
            pair.id,
            duration,
            len(text),
        )
        self._saved += 1
        self._saved_s += duration
        if should_offer_milestone(self._saved, self._milestone_prompted):
            self._milestone_prompted = True
            self._show_milestone()
        else:
            self._show_input()

    def _skip(self) -> None:
        if self._recording:
            self._abort_recording()
            self._recording = False
        self._clip = None
        self._show_input()

    def _finish(self) -> None:
        if self._closed:
            return
        if self._recording:
            self._abort_recording()
            self._recording = False
            self._clip = None
        if self._saved > 0:
            self._show_summary()
        else:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._abort_recording()
        self._stop_sound()
        self._closed = True
        try:
            self.win.destroy()
        except tk.TclError:
            pass
        self.app.scratchpad_finished(self)

    def dispose(self) -> None:
        if self._closed:
            return
        self._abort_recording()
        self._stop_sound()
        self._closed = True
        try:
            self.win.destroy()
        except tk.TclError:
            pass

    def _stop_sound(self) -> None:
        try:
            import winsound

            winsound.PlaySound(None, 0)
        except Exception:
            pass


@dataclass(frozen=True)
class _Job:
    pcm: object
    style: str
    insert_mode: str
    restore_clipboard: bool
    target_hwnd: int
    audio_s: float


@dataclass(frozen=True)
class _Reload:
    new_path: Path
    old_path: Path
    old_cfg: Config


class _DownloadDialog:
    """First-run model download progress window; the transfer runs on a daemon thread."""

    def __init__(self, root: tk.Misc, dest: Path):
        self._closed = False
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._progress = (0, modeldl.MODEL_SIZE)
        self._result: Path | None = None
        self._error: str | None = None
        self.cancelled = False

        self.win = tk.Toplevel(root)
        self.win.title("LSTT — Download model")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        frm = ttk.Frame(self.win, padding=14)
        frm.grid(row=0, column=0, sticky="nsew")
        ttk.Label(frm, text=f"Downloading {modeldl.MODEL_FILE} ({modeldl.MODEL_SIZE / 1e6:.0f} MB)").grid(
            row=0, column=0, sticky="w"
        )
        self.bar = ttk.Progressbar(frm, length=400, maximum=modeldl.MODEL_SIZE, mode="determinate")
        self.bar.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        self.status = tk.StringVar(value="Connecting…")
        ttk.Label(frm, textvariable=self.status).grid(row=2, column=0, sticky="w")
        ttk.Button(frm, text="Cancel", command=self.cancel).grid(row=3, column=0, sticky="e", pady=(10, 0))
        self.win.update_idletasks()
        x = max(0, (self.win.winfo_screenwidth() - self.win.winfo_reqwidth()) // 2)
        y = max(0, (self.win.winfo_screenheight() - self.win.winfo_reqheight()) // 2)
        self.win.geometry(f"+{x}+{y}")
        self.win.lift()
        self.win.focus_force()

        threading.Thread(target=self._run, args=(dest,), daemon=True).start()
        self.win.after(100, self._poll)
        self.win.wait_window()

    def _run(self, dest: Path) -> None:
        try:
            self._result = modeldl.download_model(dest, progress=self._on_progress, cancel=self._cancel)
        except modeldl.DownloadCancelled:
            self.cancelled = True
        except Exception as exc:
            log.exception("model download failed")
            self._error = str(exc)
        finally:
            self._done.set()

    def _on_progress(self, done: int, total: int) -> None:
        self._progress = (done, total)

    def cancel(self) -> None:
        self._cancel.set()
        try:
            self.status.set("Cancelling…")
        except tk.TclError:
            pass

    def _poll(self) -> None:
        if self._closed:
            return
        try:
            if self._done.is_set():
                self._closed = True
                self.win.destroy()
                return
            done, total = self._progress
            self.bar["value"] = done
            self.status.set(f"{done / 1e6:.0f} / {total / 1e6:.0f} MB ({done * 100 / total:.0f}%)")
            self.win.after(100, self._poll)
        except tk.TclError:
            self._closed = True


class LsttApp:
    def __init__(self, cfg: Config):
        self.config = cfg
        self._lock = threading.RLock()
        self.state = WARMING
        self._closing = False
        self._shutdown_done = False
        self.settings_open = False
        self.dialog: SettingsDialog | None = None
        self.scratch_dialog: ScratchpadDialog | None = None
        self._prev_fg = 0
        self.engine: engine_mod.Transcriber | None = None
        self.audio: AudioCapture | None = None
        self._trigger: TriggerListener | None = None
        self._record_target = 0
        self._tray: Tray | None = None
        self.root: tk.Tk | None = None
        self.jobs: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.last_outcome = ""
        self._worker: threading.Thread | None = None
        self.overlay: PreviewOverlay | None = None
        self._capture_active = False
        self._recording_gen = 0
        self._next_preview_at = 0.0
        self._preview_running = False

    def run(self) -> None:
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.report_callback_exception = self._tk_exception
        if not self._ensure_model():
            log.info("no model available; quitting")
            self.shutdown()
            return
        try:
            self.overlay = PreviewOverlay(self.root)
        except Exception:
            log.exception("creating preview overlay failed")
            self.overlay = None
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

    def _ensure_model(self) -> bool:
        """First run without a model: offer the official download or pick any .gguf."""
        path = resolve_model_path(self.config)
        if path.is_file():
            return True
        target = models_dir() / DEFAULT_MODEL_NAME
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.exception("creating models folder failed")
        while True:
            ans = messagebox.askyesnocancel(
                "LSTT — speech model needed",
                f"The speech model was not found:\n{path}\n\n"
                f"Yes: download the official Q8_0 model ({modeldl.MODEL_SIZE / 1e6:.0f} MB) to\n{target}\n\n"
                "No: choose an existing .gguf file (e.g. a fine-tuned model)\n"
                "Cancel: quit LSTT",
                parent=self.root,
            )
            if ans is None:
                return False
            if ans:
                dlg = _DownloadDialog(self.root, target)
                if dlg._result is not None:
                    log.info("downloaded model to %s", dlg._result)
                    if self.config.model_path:
                        self.config.model_path = ""
                        try:
                            save_config(self.config)
                        except Exception:
                            log.exception("saving config after model download failed")
                    return True
                if dlg._error is not None:
                    messagebox.showerror("Download failed", dlg._error, parent=self.root)
                continue
            selected = filedialog.askopenfilename(
                parent=self.root,
                title="Choose a transcription model (.gguf)",
                initialdir=str(target.parent),
                filetypes=[("GGUF model", "*.gguf"), ("All files", "*.*")],
            )
            if not selected:
                continue
            self.config.model_path = selected
            try:
                save_config(self.config)
            except Exception as exc:
                log.exception("saving config failed")
                messagebox.showerror("Could not save config", str(exc), parent=self.root)
                continue
            log.info("using model %s", selected)
            return True

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        with self._lock:
            self._closing = True
            self._capture_active = False
            self._recording_gen += 1
            self._next_preview_at = 0.0
        log.info("shutting down")
        self._stop_trigger()
        if self.dialog is not None:
            try:
                self.dialog.dispose()
            except Exception:
                log.exception("disposing settings dialog failed")
            self.dialog = None
        if self.scratch_dialog is not None:
            try:
                self.scratch_dialog.dispose()
            except Exception:
                log.exception("disposing scratchpad dialog failed")
            self.scratch_dialog = None
        if self.overlay is not None:
            try:
                self.overlay.dispose()
            except Exception:
                log.exception("disposing preview overlay failed")
        if self.audio is not None:
            try:
                self.audio.close()
            except Exception:
                log.exception("closing audio failed")
        eng = self.engine
        if eng is not None:
            eng.cancel()
        self.jobs.put(_STOP)
        if self._tray is not None:
            self._tray.stop()
        if self.root is not None:
            try:
                self.root.quit()
                self.root.destroy()
            except Exception:
                pass

    def _refresh_tray(self) -> None:
        if self._tray is not None:
            self._tray.refresh()

    def _notify(self, message: str) -> None:
        if self._tray is not None:
            self._tray.notify(message)

    def can_open_settings(self) -> bool:
        with self._lock:
            return self.state == IDLE and not self.settings_open and not self._closing

    def _set_state(self, state: str) -> None:
        with self._lock:
            self.state = state
        self._refresh_tray()

    def _start_trigger(self) -> None:
        with self._lock:
            if self._closing or self.settings_open or self.state != IDLE or self._trigger is not None:
                return
            cfg = self.config
        try:
            trigger = TriggerListener(
                cfg.hotkey,
                cfg.mode,
                on_start=self._trigger_start,
                on_stop=self._trigger_stop,
                on_cancel=self._trigger_cancel,
            )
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
            if self._closing or self.settings_open or self.state != IDLE or self.engine is None:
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
                    self._capture_active = True
                    self._recording_gen += 1
                    now = time.monotonic()
                    self._next_preview_at = now + STREAM_PREVIEW_FIRST_S
                    preview_enabled = self.config.stream_preview
                    self.state = RECORDING
                    started = True
        if started:
            log.info("recording started")
            self._refresh_tray()
            if preview_enabled:
                self.ui_queue.put(("preview_show", None))
        elif notify_msg:
            self.ui_queue.put(("notify", notify_msg))
        return started

    def _invalidate_capture_locked(self) -> bool:
        """Invalidate in-flight previews; returns True if a preview compute is running."""
        self._capture_active = False
        self._recording_gen += 1
        self._next_preview_at = 0.0
        return self._preview_running

    def _cancel_preview_compute(self) -> None:
        """Abort the current preview without blocking the keyboard hook thread."""
        eng = self.engine
        if eng is None:
            return

        def cancel():
            try:
                eng.cancel()
            except Exception:
                log.exception("canceling preview compute failed")

        threading.Thread(target=cancel, name="lstt-preview-cancel", daemon=True).start()

    def _trigger_stop(self) -> None:
        with self._lock:
            if self.state != RECORDING or self.audio is None:
                return
            cancel_preview = self._invalidate_capture_locked()
            pcm = self.audio.stop()
            cfg = self.config
            target = self._record_target
        self.ui_queue.put(("preview_hide", None))
        if cancel_preview:
            self._cancel_preview_compute()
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
        job = _Job(
            pcm=pcm,
            style=cfg.style,
            insert_mode=cfg.insert_mode,
            restore_clipboard=cfg.restore_clipboard,
            target_hwnd=target,
            audio_s=audio_s,
        )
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
            cancel_preview = self._invalidate_capture_locked()
            self.audio.cancel()
            self.state = IDLE
        self.ui_queue.put(("preview_hide", None))
        if cancel_preview:
            self._cancel_preview_compute()
        self._refresh_tray()

    def _cancel_recording_external(self) -> None:
        with self._lock:
            if self.state != RECORDING:
                return
            cancel_preview = self._invalidate_capture_locked()
            if self.audio is not None:
                self.audio.cancel()
            trigger = self._trigger
            self.state = IDLE
        self.ui_queue.put(("preview_hide", None))
        if cancel_preview:
            self._cancel_preview_compute()
        if trigger is not None:
            trigger.reset()
        self._refresh_tray()

    def _worker_main(self) -> None:
        model_path = resolve_model_path(self.config)
        try:
            eng = engine_mod.open_transcriber(model_path)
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
        self._refresh_tray()
        self._start_trigger()
        try:
            while True:
                with self._lock:
                    preview_on = (
                        not self._closing
                        and self._capture_active
                        and self.state == RECORDING
                        and self.config.stream_preview
                    )
                try:
                    item = self.jobs.get(timeout=0.05 if preview_on else 0.25)
                except queue.Empty:
                    self._maybe_preview(eng)
                    continue
                if item is _STOP:
                    break
                if isinstance(item, _Reload):
                    eng = self._reload_engine(eng, item)
                    if eng is None:
                        break
                    continue
                self._process_job(eng, item)
        finally:
            if eng is not None:
                eng.close()

    def _reload_engine(self, eng, job: _Reload):
        """Swap the loaded model; on failure revert to the previous model and config."""
        eng.close()
        with self._lock:
            self.engine = None
            if self._closing:
                return None
        try:
            new_eng = engine_mod.open_transcriber(job.new_path)
            warm_ms = new_eng.warmup()
            log.info("model reloaded from %s (warmup %.0f ms)", job.new_path, warm_ms)
        except Exception as exc:
            log.exception("loading model %s failed", job.new_path)
            self.ui_queue.put(("model_reload_failed", (str(exc), job.old_cfg)))
            try:
                new_eng = engine_mod.open_transcriber(job.old_path)
                new_eng.warmup()
                self.ui_queue.put(("notify", "Could not load model — reverted to the previous one."))
            except Exception:
                log.exception("restoring model %s failed", job.old_path)
                self.ui_queue.put(("fatal", f"Could not load the model:\n{exc}"))
                return None
        with self._lock:
            if self._closing:
                new_eng.close()
                return None
            self.engine = new_eng
            self.state = IDLE
        self._refresh_tray()
        self._start_trigger()
        return new_eng

    def _maybe_preview(self, eng: engine_mod.Transcriber) -> None:
        """Experimental streaming preview: re-transcribe all audio captured so far."""
        with self._lock:
            if self._closing or self.state != RECORDING or not self._capture_active or self.audio is None:
                return
            cfg = self.config
            if not cfg.stream_preview:
                return
            now = time.monotonic()
            if now < self._next_preview_at:
                return
            gen = self._recording_gen
            audio = self.audio
            self._next_preview_at = now + STREAM_PREVIEW_INTERVAL_S
            self._preview_running = True
        try:
            snap = audio.snapshot()
            audio_s = len(snap) / 16000.0
            if audio_s < STREAM_PREVIEW_MIN_AUDIO_S:
                with self._lock:
                    if self._capture_active and self._recording_gen == gen:
                        self._next_preview_at = time.monotonic() + 0.15
                return
            ok, reason = gate_decision(
                snap, enabled=cfg.energy_gate, threshold_dbfs=cfg.gate_dbfs, min_seconds=STREAM_PREVIEW_MIN_AUDIO_S
            )
            if not ok:
                log.debug("preview skipped (%.2fs): %s", audio_s, reason)
                return
            t0 = time.perf_counter()
            raw_text, timings = eng.transcribe(snap, cfg.style)
            ms = (time.perf_counter() - t0) * 1000.0
            text = strip_repetition_loop(raw_text)
            with self._lock:
                still = (
                    not self._closing
                    and self._capture_active
                    and self._recording_gen == gen
                    and self.state == RECORDING
                )
            if still:
                log.info(
                    "preview %.2fs audio in %.0f ms (mel %.0f, encode %.0f, decode %.0f), %d chars",
                    audio_s,
                    ms,
                    timings.mel_ms,
                    timings.encode_ms,
                    timings.decode_ms,
                    len(text),
                )
                self.ui_queue.put(("preview", text))
            else:
                log.debug("preview %.2fs discarded (stale)", audio_s)
        except Exception as exc:
            if isinstance(exc, getattr(eng, "Aborted", ())):
                log.debug("preview aborted by final transcription")
            elif not self._closing:
                log.warning("preview failed: %s", exc)
        finally:
            with self._lock:
                self._preview_running = False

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
        log.info(
            "transcribed %.2fs audio in %.0f ms (mel %.0f, encode %.0f, decode %.0f), %d chars",
            job.audio_s,
            t_transcribe,
            timings.mel_ms,
            timings.encode_ms,
            timings.decode_ms,
            len(text),
        )

        outcome = "empty"
        if text:
            target_now = get_foreground_window()
            if job.target_hwnd == 0 or target_now != job.target_hwnd:
                outcome = "focus-changed-copied"
                try:
                    copy_to_clipboard(text)
                except Exception:
                    log.exception("copy_to_clipboard on focus change failed")
                self.ui_queue.put(
                    ("notify", "Focus changed while transcribing — transcript copied to clipboard, not pasted.")
                )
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
                    self.ui_queue.put(
                        ("notify", f"Could not insert text ({exc}). Transcript copied to clipboard instead.")
                    )
        total_ms = (time.perf_counter() - t0) * 1000.0
        log.info("insert outcome=%s, release-to-done %.0f ms", outcome, total_ms)
        with self._lock:
            self.last_outcome = outcome
            if not self._closing:
                self.state = IDLE
        self._refresh_tray()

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
        if resolve_model_path(new_cfg).resolve() != resolve_model_path(old).resolve():
            self._set_state(WARMING)
            self.jobs.put(_Reload(resolve_model_path(new_cfg), resolve_model_path(old), old))
        return True, ""

    def _open_scratchpad(self) -> None:
        with self._lock:
            if self.state != IDLE or self.settings_open or self._closing or self.scratch_dialog is not None:
                return
            self.settings_open = True
        self._prev_fg = get_foreground_window()
        self._stop_trigger()
        try:
            self.scratch_dialog = ScratchpadDialog(self)
        except Exception:
            log.exception("opening scratchpad dialog failed")
            self.scratch_dialog = None
            with self._lock:
                self.settings_open = False
            self._start_trigger()
            return
        self._refresh_tray()

    def _dialog_closed(self) -> None:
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

    def dialog_finished(self, dialog: SettingsDialog) -> None:
        if self.dialog is not dialog:
            return
        self.dialog = None
        self._dialog_closed()

    def scratchpad_finished(self, dialog: ScratchpadDialog) -> None:
        if self.scratch_dialog is not dialog:
            return
        self.scratch_dialog = None
        self._dialog_closed()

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
            elif payload == "scratchpad":
                self._open_scratchpad()
            elif payload == "quit":
                self.shutdown()
        elif kind == "capture_done":
            if self.dialog is not None:
                self.dialog.on_capture(payload)
        elif kind == "preview_show":
            if self.overlay is not None and self.state == RECORDING:
                self.overlay.set_text("")
                self.overlay.show()
        elif kind == "preview":
            if self.overlay is not None and self.overlay.visible and self.state == RECORDING:
                self.overlay.set_text(str(payload))
        elif kind == "preview_hide":
            if self.overlay is not None:
                self.overlay.hide()
        elif kind == "model_reload_failed":
            err, old_cfg = payload
            self.config = old_cfg
            try:
                save_config(old_cfg)
            except Exception:
                log.exception("reverting config after failed model load failed")
            try:
                messagebox.showerror("Could not load model", err)
            except Exception:
                log.exception("showing model error dialog failed")
        elif kind == "fatal":
            log.error("fatal startup error: %s", payload)
            try:
                messagebox.showerror("LSTT could not start", str(payload))
            except Exception:
                log.exception("showing fatal error dialog failed")
            self.shutdown()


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
_user32.GetAncestor.argtypes = (ctypes.c_void_p, ctypes.c_uint)
_user32.GetAncestor.restype = ctypes.c_void_p
_user32.GetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int)
_user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
_user32.SetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t)
_user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080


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


def main() -> int:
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
