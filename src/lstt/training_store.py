"""Local dictation pairs for personalization: 16 kHz mono PCM16 WAV + JSON schema v1."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import training_dir

log = logging.getLogger("lstt.training")

SAMPLE_RATE = 16000
SCHEMA = 1
_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class ClipPair:
    id: str
    wav: Path
    meta: Path
    text: str
    model_text: str
    style: str
    created: str
    model: str
    source: str = ""


def clips_dir() -> Path:
    return training_dir() / "clips"


def pcm16_wav_bytes(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    x = np.asarray(pcm, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("expected mono PCM")
    x = np.clip(np.nan_to_num(x), -1.0, 1.0)
    samples = np.rint(x * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def save_pair(
    pcm: np.ndarray,
    text: str,
    model_text: str,
    *,
    style: str = "verbatim",
    model: str = "",
    created: str | None = None,
    source: str = "",
) -> ClipPair:
    text = (text or "").strip()
    if not text:
        raise ValueError("corrected text must not be empty")
    clip_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    created = created or datetime.now(UTC).isoformat(timespec="seconds")
    meta = {
        "schema": SCHEMA,
        "text": text,
        "model_text": (model_text or "").strip(),
        "style": style,
        "created": created,
        "model": model,
        "source": source,
    }
    clips = clips_dir()
    clips.mkdir(parents=True, exist_ok=True)
    wav_path = clips / f"{clip_id}.wav"
    json_path = clips / f"{clip_id}.json"
    tmp_wav = clips / f".{clip_id}.wav.tmp"
    tmp_json = clips / f".{clip_id}.json.tmp"
    try:
        tmp_wav.write_bytes(pcm16_wav_bytes(pcm))
        tmp_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_wav, wav_path)
        try:
            os.replace(tmp_json, json_path)
        except Exception:
            wav_path.unlink(missing_ok=True)
            raise
    except Exception:
        tmp_wav.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)
        raise
    return ClipPair(clip_id, wav_path, json_path, text, meta["model_text"], style, created, model, source)


def list_pairs() -> list[ClipPair]:
    clips = clips_dir()
    if not clips.is_dir():
        return []
    pairs: list[ClipPair] = []
    for meta_path in sorted(clips.glob("*.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            log.warning("skipping unreadable training pair %s", meta_path.name)
            continue
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            continue
        text = data.get("text")
        model_text = data.get("model_text", "")
        if not isinstance(text, str) or not text.strip() or not isinstance(model_text, str):
            continue
        wav = meta_path.with_suffix(".wav")
        if not wav.is_file():
            continue
        style = data.get("style") if isinstance(data.get("style"), str) else ""
        created = data.get("created") if isinstance(data.get("created"), str) else ""
        model = data.get("model") if isinstance(data.get("model"), str) else ""
        source = data.get("source") if isinstance(data.get("source"), str) else ""
        pairs.append(ClipPair(meta_path.stem, wav, meta_path, text, model_text, style, created, model, source))
    pairs.sort(key=lambda p: (p.created, p.id), reverse=True)
    return pairs


def delete_pair(pair_id: str) -> bool:
    if not _ID_RE.fullmatch(pair_id or ""):
        return False
    clips = clips_dir()
    removed = False
    for suffix in (".wav", ".json"):
        try:
            (clips / f"{pair_id}{suffix}").unlink()
            removed = True
        except FileNotFoundError:
            pass
    return removed
