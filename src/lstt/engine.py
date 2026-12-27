"""Local transcribe.cpp runtime wrapper: Q8_0, Vulkan, English, no timestamps."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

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
