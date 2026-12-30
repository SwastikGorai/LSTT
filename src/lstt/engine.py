"""Local transcribe.cpp runtime wrapper: Q8_0, Vulkan, English, no timestamps."""

from __future__ import annotations

import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import ROOT

log = logging.getLogger("lstt.engine")

NATIVE_DIR = ROOT / "transcribe-native-windows-x86_64-cpu-vulkan"
_tcp = None
_dll_dir = None
_callback_installed = False


def _load_backend():
    global _tcp, _dll_dir
    if _tcp is not None:
        return _tcp
    if (NATIVE_DIR / "transcribe.dll").exists():
        os.environ["TRANSCRIBE_LIBRARY"] = str(NATIVE_DIR / "transcribe.dll")
        _dll_dir = os.add_dll_directory(str(NATIVE_DIR))
    import transcribe_cpp

    _tcp = transcribe_cpp
    return _tcp


def setup_native_logging() -> None:
    """Route the native runtime's logs to Python logging once, early at startup."""
    global _callback_installed
    if _callback_installed:
        return
    try:
        tcp = _load_backend()
    except Exception:
        log.exception("could not load transcribe_cpp backend")
        return

    levels = {1: logging.INFO, 2: logging.WARNING, 3: logging.ERROR, 4: logging.DEBUG}

    def handler(level: int, message: str) -> None:
        logging.getLogger("lstt.native").log(levels.get(level, logging.INFO), message.rstrip())

    tcp.set_log_callback(handler)
    _callback_installed = True


def _pick_device(tcp, name: str = "Vulkan0"):
    backends = list(tcp.backends())
    for d in backends:
        if d.name == name:
            return d
    for d in backends:
        if getattr(d, "kind", "") == "vulkan" and getattr(d, "device_type", "") == "gpu":
            return d
    for d in backends:
        if getattr(d, "kind", "") == "vulkan":
            return d
    return None


class Transcriber:
    def __init__(self, model_path: Path, device_name: str = "Vulkan0"):
        self._tcp = _load_backend()
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Model file not found: {model_path} (pick a GGUF in Settings or set model_path in config.json)"
            )
        dev = _pick_device(self._tcp, device_name)
        if dev is None:
            raise RuntimeError("No Vulkan device available in transcribe_cpp.backends()")
        log.info("loading model %s on %s", model_path, dev.name)
        self.model = self._tcp.Model(str(model_path), backend="vulkan", device=dev)
        self.session = self.model.session()
        self.device = dev.name
        self.Aborted = self._tcp.Aborted

    def warmup(self) -> float:
        """One short synthetic call so pipelines are created before the first dictation."""
        rng = np.random.default_rng(0)
        pcm = (rng.standard_normal(int(16000 * 1.2)) * 0.003).astype(np.float32)
        t = time.perf_counter()
        res = self.session.run(pcm, language="en", timestamps="none", transcript_style="verbatim")
        ms = (time.perf_counter() - t) * 1000.0
        log.info(
            "warmup %.1f ms (encode %.1f, decode %.1f), text=%r",
            ms,
            res.timings.encode_ms,
            res.timings.decode_ms,
            res.text,
        )
        return ms

    def transcribe(self, pcm: np.ndarray, style: str = "verbatim"):
        """Return (text, timings). Caller handles repetition guard."""
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        res = self.session.run(pcm, language="en", timestamps="none", transcript_style=style)
        return res.text, res.timings

    def cancel(self) -> None:
        try:
            self.session.cancel()
        except Exception:
            log.exception("session.cancel failed")

    def close(self) -> None:
        for obj in (getattr(self, "session", None), getattr(self, "model", None)):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    log.exception("closing %r failed", obj)


CUSTOM_MAX_SECONDS = 35.0


class EngineAborted(Exception):
    """A custom-engine request was cancelled."""


class CustomEngineError(RuntimeError):
    pass


def custom_engine_paths() -> tuple[Path, Path] | None:
    """Locate the standalone Vulkan engine binary + SPIR-V shaders (repo build or frozen layout)."""
    candidates = [(ROOT / "engine" / "lstt_engine.exe", ROOT / "engine" / "shaders")]
    if not getattr(sys, "frozen", False):
        candidates.insert(0, (ROOT / "engine" / "build" / "lstt_engine.exe", ROOT / "engine" / "build" / "shaders"))
    for exe, shaders in candidates:
        if exe.is_file() and shaders.is_dir():
            return exe, shaders
    return None


def pcm_to_wav_bytes(pcm: np.ndarray) -> bytes:
    """In-memory 16 kHz mono f32 WAV so the engine sees the exact float PCM from the mic."""
    data = np.ascontiguousarray(pcm, dtype="<f4").tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        3,
        1,
        16000,
        16000 * 4,
        4,
        32,
        b"data",
        len(data),
    )
    return header + data


class CustomTranscriber:
    """One persistent `lstt_engine.exe --serve` process: model loaded once, JSON per request."""

    Aborted = EngineAborted

    def __init__(self, model_path: Path):
        paths = custom_engine_paths()
        if paths is None:
            raise CustomEngineError("custom engine binary/shaders not found")
        self._exe, self._shaders = paths
        self._model = Path(model_path)
        if not self._model.is_file():
            raise FileNotFoundError(f"Model file not found: {self._model}")
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._busy = False
        self.device = "custom Vulkan"
        self._start()

    def _start(self) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [str(self._exe), "--model", str(self._model), "--shaders", str(self._shaders), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        line = proc.stdout.readline() if proc.stdout else ""
        ready = None
        try:
            ready = json.loads(line) if line else None
        except ValueError:
            pass
        if proc.poll() is not None or not isinstance(ready, dict) or not ready.get("ready"):
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise CustomEngineError("custom engine failed to start (check model/Vulkan)")
        self._proc = proc
        self.device = f"custom Vulkan ({ready.get('device', 'GPU')})"

    def warmup(self) -> float:
        # 5 s of silence loads the pipelines and fills the buffer pool for typical short clips.
        pcm = np.zeros(int(16000 * 5.0), dtype=np.float32)
        t = time.perf_counter()
        self.transcribe(pcm, "verbatim")
        return (time.perf_counter() - t) * 1000.0

    def transcribe(self, pcm: np.ndarray, style: str = "verbatim"):
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        tmp = tempfile.NamedTemporaryFile(prefix="lstt-", suffix=".wav", delete=False)
        path = tmp.name
        try:
            tmp.write(pcm_to_wav_bytes(pcm))
            tmp.close()
            with self._lock:
                proc = self._proc
                if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                    raise CustomEngineError("custom engine is not running")
                self._busy = True
                try:
                    proc.stdin.write(f"{style}\t{path}\n")
                    proc.stdin.flush()
                except OSError as exc:
                    self._busy = False
                    raise CustomEngineError("custom engine pipe closed") from exc
            line = proc.stdout.readline()
            with self._lock:
                self._busy = False
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        try:
            msg = json.loads(line) if line else None
        except ValueError:
            msg = None
        if not isinstance(msg, dict):
            raise CustomEngineError("custom engine returned no response")
        if not msg.get("ok"):
            if msg.get("aborted"):
                raise EngineAborted("cancelled")
            raise CustomEngineError(str(msg.get("error", "custom engine request failed")))
        timings = SimpleNamespace(
            mel_ms=float(msg.get("mel_ms", 0.0)),
            encode_ms=float(msg.get("encode_ms", 0.0)),
            decode_ms=float(msg.get("decode_ms", 0.0)),
            wall_ms=float(msg.get("wall_ms", 0.0)),
        )
        return str(msg.get("text", "")), timings

    def cancel(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is None or not self._busy or proc.poll() is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write("cancel\n")
                proc.stdin.flush()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            self._busy = False
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stdin is not None:
            proc.stdin.close()


class HybridTranscriber:
    """Prefers the persistent custom Vulkan engine; lazy stock transcribe.cpp fallback."""

    def __init__(self, model_path: Path):
        self._model_path = Path(model_path)
        self._custom: CustomTranscriber | None = None
        self._stock = None
        self._lock = threading.Lock()
        if self._model_path.is_file() and custom_engine_paths() is not None:
            try:
                self._custom = CustomTranscriber(self._model_path)
                log.info("using %s", self._custom.device)
            except Exception:
                log.exception("custom engine unavailable; falling back to stock runtime")
                self._custom = None
        if self._custom is None:
            self._stock = Transcriber(self._model_path)
            self.device = self._stock.device
        else:
            self.device = self._custom.device

    @property
    def Aborted(self):
        if self._stock is not None:
            return (EngineAborted, self._stock.Aborted)
        return EngineAborted

    def _ensure_stock(self):
        with self._lock:
            if self._stock is None:
                log.info("loading stock transcribe.cpp runtime for %s", self._model_path)
                self._stock = Transcriber(self._model_path)
            return self._stock

    def _drop_custom(self) -> None:
        custom, self._custom = self._custom, None
        if custom is not None:
            try:
                custom.close()
            except Exception:
                log.exception("closing custom engine failed")

    def warmup(self) -> float:
        if self._custom is not None:
            try:
                return self._custom.warmup()
            except Exception:
                log.exception("custom engine warmup failed; falling back to stock runtime")
                self._drop_custom()
        return self._ensure_stock().warmup()

    def transcribe(self, pcm: np.ndarray, style: str = "verbatim"):
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        if self._custom is not None:
            audio_s = len(pcm) / 16000.0
            if audio_s <= CUSTOM_MAX_SECONDS:
                try:
                    return self._custom.transcribe(pcm, style)
                except EngineAborted:
                    raise
                except Exception:
                    log.exception("custom engine failed; falling back to stock runtime")
                    self._drop_custom()
            else:
                log.info(
                    "clip %.1fs exceeds custom engine limit (%.0fs); using stock runtime", audio_s, CUSTOM_MAX_SECONDS
                )
        return self._ensure_stock().transcribe(pcm, style)

    def cancel(self) -> None:
        if self._custom is not None:
            try:
                self._custom.cancel()
            except Exception:
                log.exception("custom cancel failed")
        if self._stock is not None:
            self._stock.cancel()

    def close(self) -> None:
        self._drop_custom()
        stock, self._stock = self._stock, None
        if stock is not None:
            try:
                stock.close()
            except Exception:
                log.exception("closing stock runtime failed")


def open_transcriber(model_path: Path):
    """Custom persistent engine when available, else the stock transcribe.cpp wrapper."""
    model_path = Path(model_path)
    if model_path.is_file() and custom_engine_paths() is not None:
        return HybridTranscriber(model_path)
    return Transcriber(model_path)
