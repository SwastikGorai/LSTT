import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lstt.config import Config, config_from_dict, load_config, resolve_model_path, save_config
from lstt.hotkeys import (
    VK_ESCAPE,
    Hotkey,
    KeyboardTrigger,
    KeyCapture,
    MouseCapture,
    MouseTrigger,
)
from lstt.textutil import frame_rms_dbfs, gate_decision, split_paragraphs, strip_repetition_loop


class TextUtilTests(unittest.TestCase):
    def test_gate_skips_digital_silence_and_short_clips(self):
        sr = 16000
        silence = np.zeros(sr * 2, dtype=np.float32)
        self.assertLess(frame_rms_dbfs(silence), -150.0)
        ok, reason = gate_decision(silence)
        self.assertFalse(ok)
        self.assertEqual(reason, "silent")

        short = np.full(int(sr * 0.1), 0.2, dtype=np.float32)
        ok, reason = gate_decision(short)
        self.assertFalse(ok)
        self.assertEqual(reason, "too_short")

        empty = np.zeros(0, dtype=np.float32)
        self.assertEqual(gate_decision(empty), (False, "empty"))

    def test_gate_passes_speech_like_level_and_disabled_gate(self):
        sr = 16000
        rng = np.random.default_rng(0)
        speech = (rng.standard_normal(sr) * 0.1).astype(np.float32)  # about -20 dBFS rms
        self.assertTrue(frame_rms_dbfs(speech) > -25.0)
        self.assertEqual(gate_decision(speech), (True, "ok"))
        quiet = (rng.standard_normal(sr) * 0.0001).astype(np.float32)
        ok, reason = gate_decision(quiet)
        self.assertFalse(ok)
        self.assertEqual(reason, "silent")
        self.assertEqual(gate_decision(quiet, enabled=False), (True, "ok"))

    def test_gate_uses_loudest_20ms_frame(self):
        sr = 16000
        pcm = np.zeros(sr, dtype=np.float32)
        pcm[8000 : 8000 + 320] = 0.2  # one loud 20 ms frame inside 1 s of silence
        self.assertTrue(gate_decision(pcm, threshold_dbfs=-60.0)[0])

    def test_repetition_loop_collapses_measured_hallucination(self):
        loop = "And then we have " + ", ".join(["the"] * 10) + "."
        out = strip_repetition_loop(loop)
        self.assertEqual(out, "And then we have the,")
        self.assertEqual(strip_repetition_loop("no " * 10 + "problem"), "no problem")

    def test_repetition_guard_leaves_normal_text_untouched(self):
        samples = [
            "Run the Docker build with Vulkan enabled.",
            "We should double check the 45,000 rupees threshold and merge the pull request.",
            "No, no, no — that is not what I meant.",
            "very very very important",
            "",
        ]
        for text in samples:
            self.assertEqual(strip_repetition_loop(text), text)


class HotkeyParseTests(unittest.TestCase):
    def test_parse_and_canonicalize(self):
        self.assertEqual(Hotkey.parse("Ctrl+Alt+Space").spec, "ctrl+alt+space")
        self.assertEqual(Hotkey.parse("alt+ctrl+space").spec, "ctrl+alt+space")
        self.assertEqual(Hotkey.parse("control+shift+f9").spec, "ctrl+shift+f9")
        self.assertEqual(Hotkey.parse("f9").spec, "f9")
        self.assertEqual(Hotkey.parse("ctrl_r").spec, "ctrl_r")
        self.assertEqual(Hotkey.parse("mouse.x1").spec, "mouse.x1")
        hk = Hotkey.parse("ctrl+alt+space")
        self.assertEqual((hk.kind, hk.mods, hk.vk), ("keyboard", frozenset({"ctrl", "alt"}), 0x20))
        self.assertEqual(Hotkey.parse("f13").vk, 0x7C)

    def test_parse_rejects_bad_specs(self):
        for bad in ("", "ctrl", "ctrl+a+b", "nope", "mouse.left", "ctrl++a", "ctrl_r+space"):
            with self.assertRaises(ValueError, msg=bad):
                Hotkey.parse(bad)


class KeyboardTriggerTests(unittest.TestCase):
    CTRL_L, CTRL_R, ALT_L, SHIFT_L, SPACE, F9 = 0xA2, 0xA3, 0xA4, 0xA0, 0x20, 0x78

    def make(self, spec="ctrl+alt+space", mode="hold"):
        calls = []
        state = {"recording": False}

        def on_start():
            calls.append("start")
            if state["recording"]:
                return False
            state["recording"] = True
            return True

        def on_stop():
            calls.append("stop")
            state["recording"] = False

        def on_cancel():
            calls.append("cancel")
            state["recording"] = False

        trig = KeyboardTrigger(Hotkey.parse(spec), mode, on_start, on_stop, on_cancel)
        return trig, calls

    def test_hold_combo_starts_stops_and_swallows_only_main_key(self):
        trig, calls = self.make()
        self.assertFalse(trig.handle(self.CTRL_L, True))
        self.assertFalse(trig.handle(self.ALT_L, True))
        self.assertTrue(trig.handle(self.SPACE, True))
        self.assertTrue(trig.handle(self.SPACE, True))  # auto-repeat swallowed
        self.assertTrue(trig.handle(self.SPACE, False))
        self.assertFalse(trig.handle(self.ALT_L, False))
        self.assertFalse(trig.handle(self.CTRL_L, False))
        self.assertEqual(calls, ["start", "stop"])

    def test_hold_extra_modifier_does_not_trigger(self):
        trig, calls = self.make()
        for vk in (self.CTRL_L, self.ALT_L, self.SHIFT_L, self.SPACE):
            self.assertFalse(trig.handle(vk, True))
        self.assertFalse(trig.handle(self.SPACE, False))
        self.assertEqual(calls, [])

    def test_hold_plain_key_without_modifiers_is_not_swallowed(self):
        trig, calls = self.make()
        self.assertFalse(trig.handle(self.SPACE, True))
        self.assertFalse(trig.handle(self.SPACE, False))
        self.assertEqual(calls, [])

    def test_hold_releasing_modifier_stops_and_late_main_keyup_is_swallowed(self):
        trig, calls = self.make()
        trig.handle(self.CTRL_L, True)
        trig.handle(self.ALT_L, True)
        self.assertTrue(trig.handle(self.SPACE, True))
        self.assertFalse(trig.handle(self.ALT_L, False))
        self.assertEqual(calls, ["start", "stop"])
        self.assertTrue(trig.handle(self.SPACE, False))
        self.assertFalse(trig.handle(self.SPACE, False))
        self.assertEqual(calls, ["start", "stop"])

    def test_escape_cancels_while_active(self):
        trig, calls = self.make()
        trig.handle(self.CTRL_L, True)
        trig.handle(self.ALT_L, True)
        trig.handle(self.SPACE, True)
        self.assertTrue(trig.handle(VK_ESCAPE, True))
        self.assertTrue(trig.handle(VK_ESCAPE, False))
        self.assertTrue(trig.handle(self.SPACE, False))  # late key-up swallowed once
        self.assertEqual(calls, ["start", "cancel"])

    def test_escape_passes_through_when_idle(self):
        trig, calls = self.make()
        self.assertFalse(trig.handle(VK_ESCAPE, True))
        self.assertFalse(trig.handle(VK_ESCAPE, False))
        self.assertEqual(calls, [])

    def test_toggle_starts_and_stops_on_successive_presses(self):
        trig, calls = self.make("ctrl+alt+space", mode="toggle")
        trig.handle(self.CTRL_L, True)
        trig.handle(self.ALT_L, True)
        self.assertTrue(trig.handle(self.SPACE, True))
        self.assertTrue(trig.handle(self.SPACE, False))
        self.assertEqual(calls, ["start"])
        self.assertTrue(trig.handle(self.SPACE, True))
        self.assertTrue(trig.handle(self.SPACE, False))
        self.assertEqual(calls, ["start", "stop"])

    def test_single_modifier_trigger(self):
        trig, calls = self.make("ctrl_r", mode="hold")
        self.assertFalse(trig.handle(self.CTRL_L, True))
        self.assertFalse(trig.handle(self.CTRL_L, False))
        self.assertTrue(trig.handle(self.CTRL_R, True))
        self.assertTrue(trig.handle(self.CTRL_R, False))
        self.assertEqual(calls, ["start", "stop"])

    def test_single_key_requires_no_extra_modifiers(self):
        trig, calls = self.make("f9", mode="toggle")
        self.assertFalse(trig.handle(self.SHIFT_L, True))
        self.assertFalse(trig.handle(self.F9, True))
        self.assertFalse(trig.handle(self.F9, False))
        self.assertFalse(trig.handle(self.SHIFT_L, False))
        self.assertEqual(calls, [])
        self.assertTrue(trig.handle(self.F9, True))
        self.assertTrue(trig.handle(self.F9, False))
        self.assertEqual(calls, ["start"])

    def test_rejected_start_still_swallows_hotkey(self):
        hk = Hotkey.parse("f9")
        trig = KeyboardTrigger(hk, "hold", lambda: False, lambda: self.fail("stop"), lambda: None)
        self.assertTrue(trig.handle(self.F9, True))
        self.assertTrue(trig.handle(self.F9, False))
        self.assertFalse(trig.handle(self.F9, False))

    def test_reset_clears_active_and_held_state(self):
        trig, calls = self.make("f9", mode="toggle")
        trig.handle(self.F9, True)
        trig.handle(self.F9, False)
        trig.reset()
        trig.handle(self.F9, True)
        trig.handle(self.F9, False)
        self.assertEqual(calls, ["start", "start"])


class MouseTriggerTests(unittest.TestCase):
    def test_mouse_hold_and_toggle(self):
        calls, active = [], {"v": False}

        def on_start():
            calls.append("start")
            active["v"] = True
            return True

        def on_stop():
            calls.append("stop")
            active["v"] = False

        hk = Hotkey.parse("mouse.x1")
        hold = MouseTrigger(hk, "hold", on_start, on_stop, lambda: calls.append("cancel"))
        self.assertFalse(hold.handle("x2", True))
        self.assertTrue(hold.handle("x1", True))
        self.assertTrue(hold.handle("x1", False))
        self.assertEqual(calls, ["start", "stop"])

        calls.clear()
        toggle = MouseTrigger(hk, "toggle", on_start, on_stop, lambda: calls.append("cancel"))
        toggle.handle("x1", True)
        toggle.handle("x1", False)
        toggle.handle("x1", True)
        toggle.handle("x1", False)
        self.assertEqual(calls, ["start", "stop"])


class CaptureTests(unittest.TestCase):
    CTRL_L, CTRL_R, ALT_L, SHIFT_L, SPACE, F9 = 0xA2, 0xA3, 0xA4, 0xA0, 0x20, 0x78

    def test_combo_capture(self):
        cap = KeyCapture()
        for vk in (self.CTRL_L, self.ALT_L):
            self.assertEqual(cap.feed(vk, True), (False, None))
        self.assertEqual(cap.feed(self.SPACE, True), (True, "ctrl+alt+space"))

    def test_single_modifier_capture_on_release(self):
        cap = KeyCapture()
        self.assertEqual(cap.feed(self.CTRL_R, True), (False, None))
        self.assertEqual(cap.feed(self.CTRL_R, False), (True, "ctrl_r"))

    def test_escape_cancels_capture(self):
        cap = KeyCapture()
        cap.feed(self.CTRL_L, True)
        self.assertEqual(cap.feed(VK_ESCAPE, True), (True, None))

    def test_unknown_key_ignored_then_f9(self):
        cap = KeyCapture()
        self.assertEqual(cap.feed(0xE2, True), (False, None))  # OEM unknown keysym
        self.assertEqual(cap.feed(self.F9, True), (True, "f9"))

    def test_mouse_capture(self):
        cap = MouseCapture()
        self.assertEqual(cap.feed("x2", True), (True, "mouse.x2"))


class ConfigTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            cfg = Config(
                hotkey="f9",
                mode="toggle",
                style="clean",
                insert_mode="type",
                restore_clipboard=False,
                mic="Windows WASAPI | Mic",
                energy_gate=False,
                gate_dbfs=-55.0,
                stream_preview=True,
            )
            save_config(cfg, p)
            self.assertEqual(load_config(p), cfg)
            self.assertNotIn("\r", p.read_text(encoding="utf-8"))

    def test_missing_or_corrupt_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            self.assertEqual(load_config(p), Config())
            p.write_text("{nope", encoding="utf-8")
            self.assertEqual(load_config(p), Config())

    def test_invalid_fields_fall_back_individually(self):
        cfg = config_from_dict(
            {
                "hotkey": "ctrl+a+b",
                "mode": "sideways",
                "style": "clean",
                "insert_mode": "telepathy",
                "restore_clipboard": "yes",
                "energy_gate": False,
                "gate_dbfs": 12,
                "mic": 5,
                "stream_preview": "yes",
            }
        )
        self.assertEqual(cfg.hotkey, "ctrl+alt+space")
        self.assertEqual(cfg.mode, "hold")
        self.assertEqual(cfg.style, "clean")
        self.assertEqual(cfg.insert_mode, "paste")
        self.assertTrue(cfg.restore_clipboard)
        self.assertFalse(cfg.energy_gate)
        self.assertEqual(cfg.gate_dbfs, -60.0)
        self.assertEqual(cfg.mic, "")
        self.assertFalse(cfg.stream_preview)

    def test_hotkey_is_canonicalized_on_load(self):
        cfg = config_from_dict({"hotkey": "Shift+Ctrl+F9"})
        self.assertEqual(cfg.hotkey, "ctrl+shift+f9")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            p.write_text(json.dumps({"hotkey": "Ctrl+R"}), encoding="utf-8")
            self.assertEqual(load_config(p).hotkey, "ctrl+r")
            p.write_text(json.dumps({"hotkey": "CTRL_R"}), encoding="utf-8")
            self.assertEqual(load_config(p).hotkey, "ctrl_r")

    def test_frozen_root_is_next_to_exe(self):
        import sys

        import lstt.config as config_mod

        self.assertEqual(config_mod._app_root(), Path(__file__).resolve().parents[1])
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.object(sys, "executable", str(Path(td) / "LSTT.exe")),
        ):
            self.assertEqual(config_mod._app_root(), Path(td).resolve())

    def test_model_path_defaults_and_legacy(self):
        import os
        import sys

        import lstt.config as config_mod

        self.assertEqual(resolve_model_path(Config()), config_mod.default_model_path())
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "my-finetune.gguf"
            self.assertEqual(resolve_model_path(Config(model_path=str(custom))), custom)
            self.assertEqual(resolve_model_path(Config(model_path="models/x.gguf")), config_mod.ROOT / "models/x.gguf")
            with mock.patch.dict(os.environ, {"LSTT_MODELS_DIR": td}):
                self.assertEqual(config_mod.models_dir(), Path(td))
        self.assertEqual(config_from_dict({"model_path": config_mod.LEGACY_MODEL_REL}).model_path, "")
        self.assertEqual(
            config_from_dict({"model_path": "models\\cohere-nano\\cohere-transcribe-2.0-nano-Q8_0.gguf"}).model_path,
            "",
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.dict(os.environ, {"LSTT_MODELS_DIR": td}),
        ):
            self.assertEqual(config_mod.default_model_path(), Path(td) / config_mod.DEFAULT_MODEL_NAME)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LSTT_TRAINING_DIR", None)
            self.assertEqual(config_mod.training_dir(), config_mod.ROOT / "data")
            with mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
                self.assertEqual(config_mod.training_dir(), Path(td))
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.dict(os.environ, {"LOCALAPPDATA": td}),
            ):
                self.assertEqual(config_mod.training_dir(), Path(td) / "lstt" / "training")


class WinStructTests(unittest.TestCase):
    def test_input_struct_size(self):
        from lstt import inject

        self.assertEqual(inject.ctypes.sizeof(inject.INPUT), 40)
        self.assertEqual(inject.ctypes.sizeof(inject.KEYBDINPUT), 24)


class ModelDownloadTests(unittest.TestCase):
    class _Response:
        def __init__(self, body: bytes, status: int):
            self._body = body
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, size: int = -1) -> bytes:
            if size < 0:
                size = len(self._body)
            chunk, self._body = self._body[:size], self._body[size:]
            return chunk

    def _urlopen(self, body: bytes, status: int, requests: list):
        def urlopen(req, timeout=60):
            requests.append(req.get_header("Range"))
            return self._Response(body, status)

        return urlopen

    def test_download_verifies_and_resumes_part(self):
        import hashlib

        import lstt.modeldl as modeldl

        payload = b"x" * 5000 + b"y" * 3000
        digest = hashlib.sha256(payload).hexdigest()
        requests = []
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(modeldl.urllib.request, "urlopen", self._urlopen(payload[5000:], 206, requests)),
        ):
            dest = Path(td) / "m.gguf"
            dest.with_name("m.gguf.part").write_bytes(payload[:5000])
            seen = []
            out = modeldl.download_model(
                dest,
                url="http://example.invalid/m.gguf",
                size=len(payload),
                sha256=digest,
                progress=lambda d, t: seen.append((d, t)),
            )
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(dest.with_name("m.gguf.part").exists())
            self.assertEqual(requests, ["bytes=5000-"])
            self.assertEqual(seen[0], (5000, len(payload)))

    def test_range_ignored_restarts_from_zero(self):
        import hashlib

        import lstt.modeldl as modeldl

        payload = b"abc" * 1000
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(modeldl.urllib.request, "urlopen", self._urlopen(payload, 200, [])),
        ):
            dest = Path(td) / "m.gguf"
            dest.with_name("m.gguf.part").write_bytes(b"stale")
            modeldl.download_model(
                dest, url="http://example.invalid/m.gguf", size=len(payload), sha256=hashlib.sha256(payload).hexdigest()
            )
            self.assertEqual(dest.read_bytes(), payload)

    def test_bad_sha_deletes_part(self):
        import hashlib

        import lstt.modeldl as modeldl

        payload = b"z" * 100
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(modeldl.urllib.request, "urlopen", self._urlopen(payload, 200, [])),
        ):
            dest = Path(td) / "m.gguf"
            with self.assertRaises(OSError):
                modeldl.download_model(
                    dest,
                    url="http://example.invalid/m.gguf",
                    size=len(payload),
                    sha256=hashlib.sha256(b"other").hexdigest(),
                )
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name("m.gguf.part").exists())


class ModelReloadTests(unittest.TestCase):
    def _app(self):
        import lstt.app as app_mod

        app = app_mod.LsttApp(Config(model_path="old.gguf"))
        app._start_trigger = lambda: None
        return app_mod, app

    def test_reload_switches_model_and_sets_idle(self):
        app_mod, app = self._app()

        class FakeEng:
            def __init__(self, path):
                self.path = path
                self.closed = False

            def warmup(self):
                return 1.0

            def close(self):
                self.closed = True

        old = FakeEng("old")
        with mock.patch.object(app_mod.engine_mod, "Transcriber", FakeEng):
            new = app._reload_engine(old, app_mod._Reload(Path("new.gguf"), Path("old.gguf"), Config()))
        self.assertTrue(old.closed)
        self.assertIs(app.engine, new)
        self.assertEqual(app.engine.path, Path("new.gguf"))
        self.assertEqual(app.state, app_mod.IDLE)
        self.assertTrue(app.ui_queue.empty())

    def test_reload_failure_reverts_to_old_model(self):
        app_mod, app = self._app()
        old_cfg = Config(model_path="old.gguf")
        calls = []

        class FakeEng:
            def __init__(self, path):
                calls.append(str(path))
                if "bad" in str(path):
                    raise RuntimeError("bad model")

            def warmup(self):
                return 1.0

            def close(self):
                pass

        old = FakeEng("old.gguf")
        calls.clear()
        with mock.patch.object(app_mod.engine_mod, "Transcriber", FakeEng), self.assertLogs("lstt.app", level="ERROR"):
            eng = app._reload_engine(old, app_mod._Reload(Path("bad.gguf"), Path("old.gguf"), old_cfg))
        self.assertEqual(calls, ["bad.gguf", "old.gguf"])
        self.assertIsNotNone(eng)
        self.assertEqual(app.state, app_mod.IDLE)
        kind, payload = app.ui_queue.get_nowait()
        self.assertEqual(kind, "model_reload_failed")
        self.assertEqual(payload[1], old_cfg)

    def test_apply_settings_model_change_queues_reload(self):
        import os
        from dataclasses import replace

        app_mod, app = self._app()
        app.audio = object()  # microphone unchanged, so apply_settings must not touch it
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"LSTT_CONFIG_DIR": td}):
            old_path = Path(td) / "old.gguf"
            new_path = Path(td) / "new.gguf"
            app.config = replace(app.config, model_path=str(old_path))
            ok, err = app.apply_settings(replace(app.config, model_path=str(new_path)))
            self.assertTrue(ok, err)
            self.assertEqual(app.state, app_mod.WARMING)
            job = app.jobs.get_nowait()
            self.assertIsInstance(job, app_mod._Reload)
            self.assertEqual(job.new_path, new_path)
            self.assertEqual(job.old_path, old_path)
            self.assertEqual(job.old_cfg.model_path, str(old_path))


class PreviewCancelTests(unittest.TestCase):
    """Stopping while a preview is in flight cancels it and still queues the final job."""

    def test_stop_during_preview_cancels_preview_and_processes_final(self):
        import lstt.app as app_mod

        class _Aborted(Exception):
            pass

        class FakeAudio:
            def start(self):
                pass

            def snapshot(self):
                rng = np.random.default_rng(0)
                return (rng.standard_normal(int(16000 * 1.2)) * 0.05).astype(np.float32)

            def stop(self):
                rng = np.random.default_rng(1)
                return (rng.standard_normal(int(16000 * 1.2)) * 0.05).astype(np.float32)

        class FakeEngine:
            Aborted = _Aborted

            def __init__(self):
                self.cancel_evt = threading.Event()
                self.preview_started = threading.Event()
                self.calls = []

            def transcribe(self, pcm, style="verbatim"):
                self.cancel_evt.clear()
                self.calls.append(len(pcm))
                if len(self.calls) == 1:
                    self.preview_started.set()
                    deadline = time.time() + 3.0
                    while time.time() < deadline:
                        if self.cancel_evt.is_set():
                            raise _Aborted("cancelled")
                        time.sleep(0.01)
                    raise AssertionError("preview was not cancelled")
                return "Run the Docker build with Vulkan enabled.", SimpleNamespace(
                    mel_ms=1.0, encode_ms=2.0, decode_ms=3.0
                )

            def cancel(self):
                self.cancel_evt.set()

        app = app_mod.LsttApp(Config(stream_preview=True))
        app.audio = FakeAudio()
        app.engine = FakeEngine()
        app.state = app_mod.IDLE
        errors = []

        def run_preview():
            try:
                app._maybe_preview(app.engine)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with mock.patch.object(app_mod, "get_foreground_window", return_value=777):
            self.assertTrue(app._trigger_start())
            app._next_preview_at = 0.0
            t = threading.Thread(target=run_preview)
            t.start()
            self.assertTrue(app.engine.preview_started.wait(1.0))
            app._trigger_stop()  # during the in-flight preview
            t.join(2.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(app.state, app_mod.TRANSCRIBING)
            self.assertFalse(app._preview_running)
            self.assertEqual(len(app.engine.calls), 1)
            job = app.jobs.get_nowait()
            self.assertIsInstance(job, app_mod._Job)
            with mock.patch.object(app_mod, "insert_text", return_value="pasted") as ins:
                app._process_job(app.engine, job)
            ins.assert_called_once()
            self.assertEqual(ins.call_args.args[0], "Run the Docker build with Vulkan enabled.")
            self.assertEqual(app.state, app_mod.IDLE)
            self.assertEqual(app.last_outcome, "pasted")
            self.assertEqual(len(app.engine.calls), 2)


class CustomEngineTests(unittest.TestCase):
    def test_pcm_wav_bytes_header_and_payload(self):
        import lstt.engine as engine_mod

        pcm = np.array([0.0, 0.5, -0.25], dtype=np.float32)
        wav = engine_mod.pcm_to_wav_bytes(pcm)
        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(wav[8:16], b"WAVEfmt ")
        self.assertEqual(int.from_bytes(wav[20:22], "little"), 3)  # IEEE float
        self.assertEqual(int.from_bytes(wav[22:24], "little"), 1)
        self.assertEqual(int.from_bytes(wav[24:28], "little"), 16000)
        self.assertEqual(int.from_bytes(wav[34:36], "little"), 32)
        self.assertEqual(wav[36:40], b"data")
        self.assertEqual(np.frombuffer(wav[44:], dtype="<f4").tolist(), pcm.tolist())

    def test_custom_transcriber_starts_and_parses_response(self):
        import lstt.engine as engine_mod

        class FakeStdout:
            def __init__(self, lines):
                self.lines = list(lines)

            def readline(self):
                return self.lines.pop(0)

            def close(self):
                pass

        class FakeStdin:
            def __init__(self):
                self.writes = []

            def write(self, s):
                self.writes.append(s)

            def flush(self):
                pass

            def close(self):
                pass

        class FakeProc:
            def __init__(self, lines):
                self.stdout = FakeStdout(lines)
                self.stdin = FakeStdin()
                self.killed = False

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.killed = True

        response = json.dumps(
            {"ok": True, "text": "hello", "tokens": 1, "mel_ms": 1.5, "encode_ms": 2.5, "decode_ms": 3.5, "wall_ms": 9}
        )
        proc = FakeProc([json.dumps({"ready": True, "device": "Fake GPU"}), response])
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.gguf"
            model.write_bytes(b"x")
            with (
                mock.patch.object(
                    engine_mod, "custom_engine_paths", return_value=(Path("engine.exe"), Path("shaders"))
                ),
                mock.patch.object(engine_mod.subprocess, "Popen", return_value=proc),
            ):
                eng = engine_mod.CustomTranscriber(model)
                text, timings = eng.transcribe(np.zeros(1600, dtype=np.float32), "clean")
                eng.close()
        self.assertEqual(text, "hello")
        self.assertEqual((timings.mel_ms, timings.encode_ms, timings.decode_ms), (1.5, 2.5, 3.5))
        self.assertEqual(proc.stdin.writes[0].split("\t")[0], "clean")
        self.assertEqual(proc.stdin.writes[-1], "quit\n")

    def test_hybrid_routes_long_clips_to_stock_and_falls_back(self):
        import lstt.engine as engine_mod

        calls = []

        class FakeCustom:
            def __init__(self, path):
                self.device = "custom"
                calls.append(("custom-init", path))

            def transcribe(self, pcm, style="verbatim"):
                calls.append(("custom", len(pcm)))
                return "custom text", SimpleNamespace(mel_ms=1.0, encode_ms=2.0, decode_ms=3.0)

            def cancel(self):
                pass

            def close(self):
                calls.append(("custom-close",))

        class FakeStock:
            def __init__(self, path):
                self.device = "stock"
                self.Aborted = RuntimeError

            def transcribe(self, pcm, style="verbatim"):
                calls.append(("stock", len(pcm)))
                return "stock text", SimpleNamespace(mel_ms=1.0, encode_ms=2.0, decode_ms=3.0)

            def cancel(self):
                pass

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.gguf"
            model.write_bytes(b"x")
            with (
                mock.patch.object(
                    engine_mod, "custom_engine_paths", return_value=(Path("engine.exe"), Path("shaders"))
                ),
                mock.patch.object(engine_mod, "CustomTranscriber", FakeCustom),
                mock.patch.object(engine_mod, "Transcriber", FakeStock),
            ):
                eng = engine_mod.HybridTranscriber(model)
                short_text, _ = eng.transcribe(np.zeros(1600, dtype=np.float32))
                long_text, _ = eng.transcribe(np.zeros(int(36 * 16000), dtype=np.float32))
                eng.close()
        self.assertEqual(short_text, "custom text")
        self.assertEqual(long_text, "stock text")
        self.assertIn(("stock", 36 * 16000), calls)
        self.assertIn(("custom-close",), calls)


class TrainingStoreTests(unittest.TestCase):
    def test_save_list_delete_roundtrip(self):
        import os

        import lstt.training_store as store

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
            pcm = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
            pair = store.save_pair(
                pcm,
                "  deploy asyncpg  ",
                "",
                style="clean",
                model="m.gguf",
                created="2026-12-30T00:00:00+00:00",
                source="scratchpad",
            )
            self.assertEqual(pair.text, "deploy asyncpg")
            self.assertEqual(pair.model_text, "")
            self.assertEqual(
                (pair.style, pair.model, pair.created, pair.source),
                ("clean", "m.gguf", "2026-12-30T00:00:00+00:00", "scratchpad"),
            )
            self.assertEqual(pair.wav.parent, Path(td) / "clips")
            meta = json.loads(pair.meta.read_text(encoding="utf-8"))
            self.assertEqual(meta["schema"], 1)
            self.assertEqual(meta["text"], "deploy asyncpg")
            self.assertEqual(meta["model_text"], "")
            self.assertEqual(meta["style"], "clean")
            self.assertEqual(meta["model"], "m.gguf")
            self.assertEqual(meta["source"], "scratchpad")
            import wave

            with wave.open(str(pair.wav), "rb") as w:
                self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            expected = np.rint(pcm * 32767.0).astype("<i2")
            self.assertEqual(raw.tolist(), expected.tolist())
            self.assertEqual(store.list_pairs(), [pair])
            self.assertTrue(store.delete_pair(pair.id))
            self.assertEqual(store.list_pairs(), [])
            self.assertFalse(store.delete_pair(pair.id))
            self.assertFalse(store.delete_pair("../escape"))

    def test_corrupt_json_and_missing_wav_are_skipped(self):
        import os

        import lstt.training_store as store

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
            pair = store.save_pair(np.zeros(160, dtype=np.float32), "hello", "hello")
            clips = Path(td) / "clips"
            (clips / "broken.json").write_text("{not json", encoding="utf-8")
            (clips / "wrong-schema.json").write_text(json.dumps({"schema": 99, "text": "x"}), encoding="utf-8")
            (clips / "missing-wav.json").write_text(
                json.dumps({"schema": 1, "text": "x", "model_text": "x"}), encoding="utf-8"
            )
            with self.assertLogs("lstt.training", level="WARNING"):
                self.assertEqual(store.list_pairs(), [pair])

    def test_failed_save_leaves_no_partial_files(self):
        import os

        import lstt.training_store as store

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
            pair = store.save_pair(np.zeros(160, dtype=np.float32), "first", "first")
            clips = Path(td) / "clips"
            before = sorted(p.name for p in clips.iterdir())
            real_replace = os.replace
            calls = []

            def flaky(src, dst):
                calls.append(dst)
                if len(calls) == 2:
                    raise OSError("disk full")
                return real_replace(src, dst)

            with mock.patch.object(store.os, "replace", side_effect=flaky), self.assertRaises(OSError):
                store.save_pair(np.zeros(160, dtype=np.float32), "second", "second")
            self.assertEqual(sorted(p.name for p in clips.iterdir()), before)
            self.assertEqual(store.list_pairs(), [pair])

    def test_empty_corrected_text_is_rejected(self):
        import os

        import lstt.training_store as store

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"LSTT_TRAINING_DIR": td}):
            with self.assertRaises(ValueError):
                store.save_pair(np.zeros(160, dtype=np.float32), "   ", "hello")
            self.assertEqual(store.list_pairs(), [])


class ScratchpadMilestoneTests(unittest.TestCase):
    def test_milestone_offered_once_after_sixteen_saved(self):
        from lstt.app import MILESTONE_CLIPS, should_offer_milestone

        self.assertEqual(MILESTONE_CLIPS, 16)
        self.assertFalse(should_offer_milestone(15, False))
        self.assertTrue(should_offer_milestone(16, False))
        self.assertFalse(should_offer_milestone(16, True))
        self.assertFalse(should_offer_milestone(17, True))

    def test_only_clips_up_to_thirty_seconds_are_trainable(self):
        from lstt.app import is_trainable_clip_seconds

        self.assertTrue(is_trainable_clip_seconds(0.25))
        self.assertTrue(is_trainable_clip_seconds(29.9))
        self.assertTrue(is_trainable_clip_seconds(30.0))
        self.assertFalse(is_trainable_clip_seconds(30.01))
        self.assertFalse(is_trainable_clip_seconds(0.24))


class ParagraphSplitTests(unittest.TestCase):
    def test_empty_and_single_paragraph(self):
        self.assertEqual(split_paragraphs(""), [])
        self.assertEqual(split_paragraphs("  \n\n  "), [])
        long_para = "First sentence. Second sentence. " * 20
        self.assertEqual(split_paragraphs(long_para), [long_para.strip()])

    def test_one_paragraph_per_non_empty_line(self):
        self.assertEqual(split_paragraphs("A.\nB."), ["A.", "B."])
        self.assertEqual(split_paragraphs("A.\n\nB.\n  \nC."), ["A.", "B.", "C."])
        self.assertEqual(
            split_paragraphs("  hello   world  \n\tsecond   paragraph "), ["hello world", "second paragraph"]
        )

    def test_never_splits_within_a_line(self):
        para = "Short lead. " + " ".join(f"word{i}" for i in range(80)) + "."
        self.assertEqual(split_paragraphs(para), [para])


if __name__ == "__main__":
    unittest.main()
