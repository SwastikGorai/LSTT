"""Pure text/audio helpers shared by the app (no Windows or Tk imports)."""

from __future__ import annotations

import math
import re

import numpy as np

_WORD_RE = re.compile(r"\S+")


def frame_rms_dbfs(pcm: np.ndarray, sample_rate: int = 16000, frame_ms: float = 20.0) -> float:
    """Loudest 20 ms frame's RMS level in dBFS (digital silence -> about -200)."""
    x = np.asarray(pcm, dtype=np.float32)
    if x.size == 0:
        return -math.inf
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    n = x.size // frame_len
    if n:
        frames = x[: n * frame_len].reshape(n, frame_len).astype(np.float64)
        rms = float(np.sqrt(np.mean(frames * frames, axis=1)).max())
    else:
        rms = math.sqrt(float(np.mean(x.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(rms, 1e-10))


def gate_decision(
    pcm: np.ndarray,
    *,
    enabled: bool = True,
    threshold_dbfs: float = -60.0,
    min_seconds: float = 0.25,
    sample_rate: int = 16000,
) -> tuple[bool, str]:
    """Return (should_transcribe, reason). Reason is ok/empty/too_short/silent."""
    n = 0 if pcm is None else len(pcm)
    if n == 0:
        return False, "empty"
    if n / sample_rate < min_seconds:
        return False, "too_short"
    if enabled and frame_rms_dbfs(pcm, sample_rate) < threshold_dbfs:
        return False, "silent"
    return True, "ok"


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def split_for_reading(text: str, max_chars: int = 200) -> list[str]:
    """Split pasted text into short read-aloud segments (sentences merged up to max_chars)."""
    max_chars = max(20, int(max_chars))
    segments: list[str] = []
    for block in re.split(r"\n\s*\n", text or ""):
        block = " ".join(block.split())
        if not block:
            continue
        pieces: list[str] = []
        for sentence in _SENTENCE_SPLIT_RE.split(block):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                pieces.append(sentence)
                continue
            cur = ""
            for word in sentence.split():
                while len(word) > max_chars:
                    if cur:
                        pieces.append(cur)
                        cur = ""
                    pieces.append(word[:max_chars])
                    word = word[max_chars:]
                if not word:
                    continue
                if not cur:
                    cur = word
                elif len(cur) + 1 + len(word) <= max_chars:
                    cur += " " + word
                else:
                    pieces.append(cur)
                    cur = word
            if cur:
                pieces.append(cur)
        cur = ""
        for piece in pieces:
            if not cur:
                cur = piece
            elif len(cur) + 1 + len(piece) <= max_chars:
                cur += " " + piece
            else:
                segments.append(cur)
                cur = piece
        if cur:
            segments.append(cur)
    return segments


def _norm_word(token: str) -> str:
    return re.sub(r"[^\w']+", "", token.lower()).strip("'")


def strip_repetition_loop(text: str, *, min_repeats: int = 8, max_phrase: int = 3) -> str:
    """Collapse a pathological back-to-back phrase loop (>= min_repeats).

    Conservative post-filter safety net: leaves every normal transcript unchanged,
    keeps the first occurrence, drops the rest of the run and keeps any suffix.
    """
    if not text or min_repeats < 2:
        return text
    matches = list(_WORD_RE.finditer(text))
    words = [_norm_word(m.group()) for m in matches]
    total = len(words)
    for start in range(total):
        for plen in range(1, max_phrase + 1):
            if start + plen * min_repeats > total:
                break
            phrase = words[start : start + plen]
            if any(not w for w in phrase):
                continue
            count = 1
            while True:
                j = start + count * plen
                if j + plen <= total and words[j : j + plen] == phrase:
                    count += 1
                else:
                    break
            if count < min_repeats:
                continue
            keep_end = matches[start + plen - 1].end()
            suffix_idx = start + count * plen
            if suffix_idx < total:
                suffix_start = matches[suffix_idx].start()
                return text[:keep_end] + " " + text[suffix_start:]
            tail = text[matches[total - 1].end() :]
            return text[:keep_end] + (tail if tail.strip() else "")
    return text
