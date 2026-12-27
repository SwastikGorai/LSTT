"""WASAPI microphone capture kept open between dictations."""

from __future__ import annotations

import logging
import threading

import numpy as np
import sounddevice as sd

log = logging.getLogger("lstt.audio")

API_ORDER = ("Windows WASAPI", "MME")


class AudioError(RuntimeError):
    pass


def _hostapis() -> list[dict]:
    return list(sd.query_hostapis())


def _devices() -> list[dict]:
    return list(sd.query_devices())


def _label(api_name: str, dev_name: str) -> str:
    return f"{api_name} | {dev_name}"


def list_input_devices() -> list[str]:
    """Labels for the settings picker (WASAPI + MME inputs, deduped)."""
    apis = _hostapis()
    out: list[str] = []
    seen: set[str] = set()
    for api_name in API_ORDER:
        for d in _devices():
            if int(d["max_input_channels"]) <= 0:
                continue
            api = apis[int(d["hostapi"])]["name"]
            if api != api_name:
                continue
            label = _label(api, str(d["name"]))
            if label not in seen:
                seen.add(label)
                out.append(label)
    return out


def resolve_input(label: str) -> tuple[int, str]:
    """Return (device_index, canonical_label). Empty label = system default (WASAPI)."""
    apis = _hostapis()
    devs = _devices()
    if not label:
        for api in apis:
            if api["name"] == "Windows WASAPI":
                idx = int(api.get("default_input_device", -1))
                if 0 <= idx < len(devs) and int(devs[idx]["max_input_channels"]) > 0:
                    return idx, _label(api["name"], str(devs[idx]["name"]))
        idx = int(sd.default.device[0])
        if 0 <= idx < len(devs) and int(devs[idx]["max_input_channels"]) > 0:
            api = apis[int(devs[idx]["hostapi"])]["name"]
            return idx, _label(api, str(devs[idx]["name"]))
        raise AudioError("No microphone input device is available")
    if " | " not in label:
        raise AudioError(f"Unknown microphone selector: {label}")
    api_name, dev_name = label.split(" | ", 1)
    for i, d in enumerate(devs):
        if int(d["max_input_channels"]) <= 0:
            continue
        api = apis[int(d["hostapi"])]["name"]
        if api == api_name and str(d["name"]) == dev_name:
            return i, label
    raise AudioError(f"Microphone not found: {dev_name} ({api_name})")


class AudioCapture:
    """Keeps one 16 kHz mono float32 input stream open; buffers only while recording."""

    def __init__(self, label: str = ""):
        self._lock = threading.Lock()
        self._stream = None
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self.label = ""
        self.reopen(label)

    def _make_stream(self, label: str):
        idx, canonical = resolve_input(label)
        api_name = _hostapis()[int(_devices()[idx]["hostapi"])]["name"]
        kwargs: dict = dict(samplerate=16000, channels=1, dtype="float32", device=idx, callback=self._callback)
        if api_name == "Windows WASAPI":
            kwargs["extra_settings"] = sd.WasapiSettings(auto_convert=True)
        stream = None
        try:
            stream = sd.InputStream(**kwargs)
            stream.start()
        except Exception as exc:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    log.debug("closing failed input stream failed", exc_info=True)
            raise AudioError(f"Could not open microphone {canonical}: {exc}") from exc
        return stream, canonical

    def reopen(self, label: str) -> None:
        """Open the new mic first; only close the old stream once the new one runs."""
        stream, canonical = self._make_stream(label)
        with self._lock:
            old = self._stream
            self._stream = stream
            self.label = canonical
            self._chunks = []
            self._recording = False
        if old is not None:
            try:
                old.stop()
                old.close()
            except Exception:
                log.exception("closing old input stream failed")
        log.info("microphone: %s", canonical)

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            log.debug("input status: %s", status)
        with self._lock:
            if self._recording:
                self._chunks.append(indata[:, 0].copy())

    def start(self) -> None:
        if self._stream is None:
            raise AudioError("Microphone stream is not open")
        with self._lock:
            self._chunks = []
            self._recording = True

    def snapshot(self) -> np.ndarray:
        """Copy of everything buffered in the current recording so far (does not clear)."""
        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            chunks = self._chunks
            self._chunks = []
        if not chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def cancel(self) -> None:
        with self._lock:
            self._recording = False
            self._chunks = []

    def close(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
            self._recording = False
            self._chunks = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                log.exception("closing input stream failed")
