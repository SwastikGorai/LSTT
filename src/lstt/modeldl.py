"""Download the default Q8_0 GGUF into the per-user models folder (resumable, verified)."""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path

MODEL_REPO = "handy-computer/cohere-transcribe-2.0-nano-gguf"
MODEL_REVISION = "e964315c3683c5c767418452ccce0819f455ac11"
MODEL_FILE = "cohere-transcribe-2.0-nano-Q8_0.gguf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILE}"
MODEL_SIZE = 527_797_280
MODEL_SHA256 = "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89"


class DownloadCancelled(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(
    dest: Path,
    *,
    url: str = MODEL_URL,
    size: int = MODEL_SIZE,
    sha256: str = MODEL_SHA256,
    progress=None,
    cancel: threading.Event | None = None,
) -> Path:
    """Stream to ``dest.part`` (resuming with an HTTP Range request), verify, then rename."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset == size:
        if sha256_file(part).lower() == sha256.lower():
            os.replace(part, dest)
            return dest
        offset = 0
    if offset > size:
        offset = 0
    if offset == 0 and part.exists():
        part.unlink()

    req = urllib.request.Request(url, headers={"User-Agent": "lstt"})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if offset and getattr(resp, "status", 200) != 206:
            offset = 0  # server ignored Range: start over
        if progress:
            progress(offset, size)
        done = offset
        with open(part, "wb" if offset == 0 else "ab") as f:
            while True:
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled()
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(min(done, size), size)

    if done != size:
        raise OSError(f"Download incomplete: got {done} of {size} bytes")
    digest = sha256_file(part).lower()
    if digest != sha256.lower():
        part.unlink(missing_ok=True)
        raise OSError(f"SHA-256 mismatch for downloaded model: {digest}")
    os.replace(part, dest)
    return dest
