"""Real Tk + Win32 clipboard/SendInput checks.

Skipped by default because they briefly focus a Tk window and touch the clipboard.
Run with:  $env:LSTT_GUI_TESTS='1'; uv run python -m unittest tests.test_gui_integration -v
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
import tkinter as tk
import unittest
from types import SimpleNamespace

import numpy as np

from lstt import inject
from lstt.app import IDLE, RECORDING, TRANSCRIBING, LsttApp, PreviewOverlay, _Job
from lstt.config import Config

ENABLED = os.environ.get("LSTT_GUI_TESTS") == "1" and sys.platform == "win32"

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32.GetWindowThreadProcessId.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
user32.AttachThreadInput.argtypes = (ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int)
user32.AttachThreadInput.restype = ctypes.c_bool
user32.GetAncestor.argtypes = (ctypes.c_void_p, ctypes.c_uint)
user32.GetAncestor.restype = ctypes.c_void_p
user32.SetForegroundWindow.argtypes = (ctypes.c_void_p,)
user32.SetForegroundWindow.restype = ctypes.c_bool
user32.BringWindowToTop.argtypes = (ctypes.c_void_p,)
user32.ShowWindow.argtypes = (ctypes.c_void_p, ctypes.c_int)
user32.SetFocus.argtypes = (ctypes.c_void_p,)


def root_hwnd(root: tk.Misc) -> int:
    return int(user32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2) or 0)


def focus_window(win: tk.Misc) -> int:
    win.update()
    hwnd = root_hwnd(win)
    tid_cur = kernel32.GetCurrentThreadId()
    for _ in range(5):
        fg = inject.get_foreground_window()
        if fg == hwnd:
            break
        tid_fg = user32.GetWindowThreadProcessId(ctypes.c_void_p(fg), None)
        user32.AttachThreadInput(tid_cur, tid_fg, True)
        user32.ShowWindow(ctypes.c_void_p(hwnd), 9)
        user32.BringWindowToTop(ctypes.c_void_p(hwnd))
        user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
        user32.SetFocus(ctypes.c_void_p(hwnd))
        user32.AttachThreadInput(tid_cur, tid_fg, False)
        win.update()
        time.sleep(0.1)
    return hwnd


@unittest.skipUnless(ENABLED, "GUI integration tests need LSTT_GUI_TESTS=1 on Windows")
class GuiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.orig_clip = inject.clipboard_snapshot()
        self.root = tk.Tk()
        self.root.title("LSTT GUI integration test")
        self.root.geometry("720x240+180+140")
        self.text = tk.Text(self.root, wrap="word")
        self.text.pack(fill="both", expand=True, padx=8, pady=8)
        self.root.update()
        self.hwnd = focus_window(self.root)
        self.text.focus_force()
        self.root.update()
        if inject.get_foreground_window() != self.hwnd:
            self.skipTest("could not bring the test window to the foreground")

    def tearDown(self):
        try:
            inject.restore_clipboard(self.orig_clip)
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def pump(self, thread: threading.Thread, timeout: float = 8.0) -> None:
        deadline = time.time() + timeout
        while thread.is_alive() and time.time() < deadline:
            self.root.update()
            time.sleep(0.01)
        thread.join(timeout=0.1)
        self.root.update()
        self.assertFalse(thread.is_alive(), "worker thread did not finish in time")

    def run_in_thread(self, fn) -> None:
        errors = []

        def work():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=work)
        t.start()
        self.pump(t)
        if errors:
            raise errors[0]

    SAMPLE = "Hello ₹45,000 — world! café naïve\nSecond line 😀 done."

    def test_paste_inserts_unicode_multiline_and_restores_clipboard(self):
        inject.copy_to_clipboard("ORIGINAL_CLIPBOARD_123")
        outcome = {}
        self.run_in_thread(
            lambda: outcome.setdefault("tag", inject.insert_text(self.SAMPLE, mode="paste", restore=True))
        )
        self.assertEqual(outcome["tag"], "pasted")
        self.assertEqual(self.text.get("1.0", "end-1c"), self.SAMPLE)
        self.assertEqual(inject.clipboard_snapshot().text, "ORIGINAL_CLIPBOARD_123")

    def test_type_inserts_unicode_and_leaves_clipboard_alone(self):
        inject.copy_to_clipboard("ORIGINAL_CLIPBOARD_123")
        outcome = {}
        self.run_in_thread(
            lambda: outcome.setdefault("tag", inject.insert_text(self.SAMPLE, mode="type", restore=True))
        )
        self.assertEqual(outcome["tag"], "typed")
        self.assertEqual(self.text.get("1.0", "end-1c"), self.SAMPLE)
        self.assertEqual(inject.clipboard_snapshot().text, "ORIGINAL_CLIPBOARD_123")

    def test_rich_clipboard_is_preserved_by_typing_instead(self):
        fmt = user32.RegisterClipboardFormatW("HTML Format")
        self.assertTrue(fmt)
        user32.SetClipboardData.argtypes = (ctypes.c_uint, ctypes.c_void_p)
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.EmptyClipboard.argtypes = ()
        inject._open_clipboard()
        try:
            user32.EmptyClipboard()
            rich = inject._alloc_hglobal("<html>rich</html>")
            text_h = inject._alloc_hglobal("RICH_CLIP")
            self.assertTrue(user32.SetClipboardData(fmt, rich))
            self.assertTrue(user32.SetClipboardData(inject.CF_UNICODETEXT, text_h))
        finally:
            user32.CloseClipboard()
        outcome = {}
        self.run_in_thread(
            lambda: outcome.setdefault("tag", inject.insert_text("typed over rich", mode="paste", restore=True))
        )
        self.assertEqual(outcome["tag"], "typed-clipboard-preserved")
        self.assertEqual(self.text.get("1.0", "end-1c"), "typed over rich")
        snap = inject.clipboard_snapshot()
        self.assertEqual((snap.text, snap.has_other), ("RICH_CLIP", True))

    def test_process_job_inserts_transcript_and_returns_to_idle(self):
        class FakeEngine:
            def transcribe(self, pcm, style):
                assert style == "verbatim"
                return "Run the Docker build with Vulkan enabled.", SimpleNamespace(
                    mel_ms=1.0, encode_ms=2.0, decode_ms=3.0
                )

        app = LsttApp(Config())
        app.state = TRANSCRIBING
        inject.copy_to_clipboard("ORIGINAL_CLIPBOARD_123")
        job = _Job(
            pcm=np.zeros(320, dtype=np.float32),
            style="verbatim",
            insert_mode="paste",
            restore_clipboard=True,
            target_hwnd=self.hwnd,
            audio_s=1.0,
        )
        self.run_in_thread(lambda: app._process_job(FakeEngine(), job))
        self.assertEqual(self.text.get("1.0", "end-1c"), "Run the Docker build with Vulkan enabled.")
        self.assertEqual(inject.clipboard_snapshot().text, "ORIGINAL_CLIPBOARD_123")
        self.assertEqual(app.state, IDLE)
        self.assertEqual(app.last_outcome, "pasted")

    def test_process_job_refuses_to_paste_when_focus_changed(self):
        class FakeEngine:
            def transcribe(self, pcm, style):
                return "Do not paste this into the wrong window.", SimpleNamespace(
                    mel_ms=1.0, encode_ms=2.0, decode_ms=3.0
                )

        app = LsttApp(Config())
        app.state = TRANSCRIBING
        inject.copy_to_clipboard("ORIGINAL_CLIPBOARD_123")
        job = _Job(
            pcm=np.zeros(320, dtype=np.float32),
            style="verbatim",
            insert_mode="paste",
            restore_clipboard=True,
            target_hwnd=self.hwnd ^ 1,
            audio_s=1.0,
        )
        self.run_in_thread(lambda: app._process_job(FakeEngine(), job))
        self.assertEqual(self.text.get("1.0", "end-1c"), "")
        self.assertEqual(app.last_outcome, "focus-changed-copied")
        self.assertEqual(inject.clipboard_snapshot().text, "Do not paste this into the wrong window.")
        self.assertEqual(app.state, IDLE)

    def test_preview_overlay_does_not_steal_foreground(self):
        overlay = PreviewOverlay(self.root)
        try:
            self.root.update()
            self.assertEqual(inject.get_foreground_window(), self.hwnd)
            overlay.show()
            overlay.set_text("Hello provisional preview " + "word " * 80)
            self.root.update()
            time.sleep(0.1)
            self.root.update()
            self.assertTrue(overlay.visible)
            self.assertIn("Hello provisional preview", overlay.text)
            self.assertEqual(
                inject.get_foreground_window(),
                self.hwnd,
                "showing the preview overlay must not take focus from the target app",
            )
            overlay.hide()
            self.root.update()
            self.assertFalse(overlay.visible)
            self.assertEqual(inject.get_foreground_window(), self.hwnd)
        finally:
            overlay.dispose()

    def test_maybe_preview_emits_provisional_text_and_is_throttled(self):
        app = LsttApp(Config(stream_preview=True))
        app.state = RECORDING
        app._capture_active = True
        app._recording_gen = 1
        app._next_preview_at = 0.0

        class FakeAudio:
            def snapshot(self):
                rng = np.random.default_rng(0)
                return (rng.standard_normal(int(16000 * 1.2)) * 0.05).astype(np.float32)

        class FakeEngine:
            calls = 0

            def transcribe(self, pcm, style):
                self.calls += 1
                assert style == "verbatim"
                return "provisional text", SimpleNamespace(mel_ms=1.0, encode_ms=2.0, decode_ms=3.0)

        app.audio = FakeAudio()
        engine = FakeEngine()
        app._maybe_preview(engine)
        self.assertEqual(engine.calls, 1)
        self.assertEqual(app.ui_queue.get_nowait(), ("preview", "provisional text"))
        app._maybe_preview(engine)  # throttled until the next interval
        self.assertEqual(engine.calls, 1)
        app.state = IDLE
        app._capture_active = False
        app._next_preview_at = 0.0
        app._maybe_preview(engine)
        self.assertEqual(engine.calls, 1)


if __name__ == "__main__":
    unittest.main()
