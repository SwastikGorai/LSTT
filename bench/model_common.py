"""Shared helpers for the stable model baseline scripts (fixtures, WER, backends)."""

from __future__ import annotations

import hashlib
import json
import re
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "bench" / "fixtures" / "manifest.json"
HF_REVISION = "f99c59783033a47d6258fc658ed64b6e5be9c2de"
BASELINE_OUT = ROOT / "results" / "model_baseline"

_RECORDING_ITEM_RE = re.compile(r"^(\d+)\.\s*(.*)$")


def normalize(s: str) -> str:
    """Same normalization as bench/eval_heldout.py."""
    s = s.lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def wer_counts(ref: str, hyp: str) -> dict:
    """Word edit counts (S/D/I/N) via Levenshtein DP on normalized text."""
    a = normalize(ref).split()
    b = normalize(hyp).split()
    n, m = len(a), len(b)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, i, 0, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost, s, d, ins = dp[i - 1][j - 1]
            if a[i - 1] != b[j - 1]:
                sub_cost, s = sub_cost + 1, s + 1
            del_cost, ds, dd, di = dp[i - 1][j]
            del_cost, dd = del_cost + 1, dd + 1
            ins_cost, is_, id_, ii = dp[i][j - 1]
            ins_cost, ii = ins_cost + 1, ii + 1
            best = min((sub_cost, 0, s, d, ins), (del_cost, 1, ds, dd, di), (ins_cost, 2, is_, id_, ii))
            dp[i][j] = (best[0], best[2], best[3], best[4])
    errors, s, d, ins = dp[n][m]
    return {"S": s, "D": d, "I": ins, "N": n, "errors": errors, "wer": errors / n if n else 0.0}


def _recording_text(path: Path, item: str) -> str:
    items: dict[str, list[str]] = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = _RECORDING_ITEM_RE.match(raw.strip())
        if m:
            current = m.group(1)
            items[current] = [m.group(2)] if m.group(2) else []
        elif current is not None and raw.strip():
            items[current].append(raw.strip())
    if item not in items:
        raise ValueError(f"item #{item} not found in {path}")
    return " ".join(items[item]).strip()


def load_fixture_clips(
    manifest_path: Path = FIXTURES,
    root: Path = ROOT,
    *,
    include_personal: bool = True,
    timing_only: bool = False,
) -> list[dict]:
    """Resolve fixture clips to {id, dataset, kind, path, text}; missing files raise clearly."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    root = Path(root)
    missing: list[str] = []
    clips: list[dict] = []
    by_recording: dict[str, dict] = {}
    for entry in manifest["recordings"]:
        wav = root / entry["wav"]
        if not wav.is_file():
            missing.append(str(wav))
            continue
        text = ""
        if entry.get("text_ref"):
            ref, item = entry["text_ref"].split("#", 1)
            text = _recording_text(root / ref, item)
        clip = {
            "id": entry["id"],
            "dataset": "recordings",
            "kind": "recording",
            "path": wav,
            "text": text,
        }
        clips.append(clip)
        by_recording[entry["id"]] = clip

    heldout = manifest.get("heldout_subset", {})
    for dataset, ids in heldout.items():
        ds_dir = root / "results" / "heldout" / dataset
        manifest_file = ds_dir / "manifest.jsonl"
        if not manifest_file.is_file():
            missing.append(str(manifest_file))
            continue
        rows = {
            json.loads(line)["id"]: json.loads(line)
            for line in manifest_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for cid in ids:
            if cid not in rows:
                missing.append(f"{dataset}/{cid} (not in manifest)")
                continue
            row = rows[cid]
            wav = ds_dir / row["file"]
            if not wav.is_file():
                missing.append(str(wav))
                continue
            clips.append(
                {
                    "id": cid,
                    "dataset": dataset,
                    "kind": "accuracy",
                    "path": wav,
                    "text": row["text"].strip(),
                }
            )

    if include_personal and not timing_only:
        export = root / "data" / "export"
        split_path = export / "split.json"
        manifest_file = export / "manifest.jsonl"
        if split_path.is_file() and manifest_file.is_file():
            split = json.loads(split_path.read_text(encoding="utf-8"))
            eval_ids = set(split.get("eval_ids", []))
            for line in manifest_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] not in eval_ids:
                    continue
                wav = export / row["wav"]
                if not wav.is_file():
                    missing.append(str(wav))
                    continue
                clips.append(
                    {
                        "id": row["id"],
                        "dataset": "personal",
                        "kind": "accuracy",
                        "path": wav,
                        "text": row["text"].strip(),
                    }
                )

    if timing_only:
        timing_ids = set(manifest.get("timing_ids", []))
        clips = [c for c in clips if c["id"] in timing_ids and c["kind"] == "recording"]

    if missing:
        raise FileNotFoundError("fixture files missing (use --root for Colab fixture set):\n  " + "\n  ".join(missing))
    if timing_only:
        order = {cid: i for i, cid in enumerate(manifest.get("timing_ids", []))}
        clips.sort(key=lambda c: order.get(c["id"], 999))
        for clip in clips:
            clip["kind"] = "timing"
    if not clips:
        raise ValueError(f"no fixture clips resolved from {manifest_path}")
    return clips


def read_wav(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16 WAV")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        return np.ascontiguousarray(pcm), len(pcm) / 16000.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model: str, backend: str, dtype: str, revision: str = "") -> str:
    p = Path(model)
    h = hashlib.sha256()
    if p.is_file():
        h.update(sha256_file(p).encode())
    elif p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.stat().st_size < 2_000_000_000 and f.name != ".gitignore":
                rel = f.relative_to(p).as_posix()
                h.update(rel.encode())
                h.update(sha256_file(f).encode())
    else:
        h.update(f"{model}|{revision}".encode())
    h.update(f"|{backend}|{dtype}".encode())
    return h.hexdigest()[:16]


class LocalBackend:
    """GGUF backend using lstt.engine (custom/hybrid/stock persistent runtime)."""

    def __init__(self, model: str, backend: str = "auto"):
        import sys

        if str(ROOT / "src") not in sys.path:
            sys.path.insert(0, str(ROOT / "src"))
        from lstt import engine as engine_mod

        self._engine_mod = engine_mod
        self._model_path = Path(model)
        self.device = ""
        self.dtype = "gguf"
        self.engine_class = ""
        self._eng = None
        self._kind = backend

    def load(self) -> float:
        t = time.perf_counter()
        if self._kind == "custom":
            self._eng = self._engine_mod.CustomTranscriber(self._model_path)
        elif self._kind == "stock":
            self._eng = self._engine_mod.Transcriber(self._model_path)
        else:
            self._eng = self._engine_mod.open_transcriber(self._model_path)
        self.device = str(getattr(self._eng, "device", ""))
        self.engine_class = type(self._eng).__name__
        return (time.perf_counter() - t) * 1000.0

    def warmup(self, pcm: np.ndarray, style: str) -> None:
        self._eng.transcribe(pcm, style)

    def transcribe(self, pcm: np.ndarray, style: str) -> tuple[str, dict]:
        text, timings = self._eng.transcribe(pcm, style)
        stages = {}
        for name in ("mel_ms", "encode_ms", "decode_ms"):
            if hasattr(timings, name):
                stages[name] = float(getattr(timings, name))
        return str(text), stages

    def close(self) -> None:
        if self._eng is not None:
            self._eng.close()
            self._eng = None

    def peak_vram_mib(self) -> float | None:
        return None


class HFBackend:
    """BF16/FP16 Transformers backend for base/fine-tuned HF checkpoints (Colab GPU or CPU)."""

    def __init__(self, model: str, dtype: str = "bf16", revision: str = HF_REVISION):
        self._model_arg = model
        self._dtype_name = dtype
        self._revision = None if Path(model).exists() else (revision or None)
        self.device = "cpu"
        self.dtype = dtype
        self._torch = None
        self._processor = None
        self._model = None

    def load(self) -> float:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._torch = torch
        dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        if self._dtype_name not in dtypes:
            raise ValueError(f"unknown HF dtype: {self._dtype_name}")
        torch_dtype = dtypes[self._dtype_name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        t = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(self._model_arg, revision=self._revision)
        kwargs = {"revision": self._revision}
        try:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(self._model_arg, dtype=torch_dtype, **kwargs)
        except TypeError:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(self._model_arg, torch_dtype=torch_dtype, **kwargs)
        self._model.to(self.device)
        self._model.eval()
        return (time.perf_counter() - t) * 1000.0

    def warmup(self, pcm: np.ndarray, style: str) -> None:
        self.transcribe(pcm, style)

    def transcribe(self, pcm: np.ndarray, style: str) -> tuple[str, dict]:
        inputs = self._processor.apply_transcription_request(pcm, language="en", transcript_mode=style)
        inputs = inputs.to(self.device, dtype=self._model.dtype)
        with self._torch.inference_mode():
            out = self._model.generate(**inputs)
        chunk_index = inputs["audio_chunk_index"] if "audio_chunk_index" in inputs else None
        decoded = self._processor.decode(sequence_ids(out), skip_special_tokens=True, audio_chunk_index=chunk_index)
        if isinstance(decoded, (list, tuple)):
            decoded = decoded[0]
        return str(decoded).strip(), {}

    def close(self) -> None:
        self._model = None
        self._processor = None
        if self._torch is not None and self.device == "cuda":
            self._torch.cuda.empty_cache()

    def peak_vram_mib(self) -> float | None:
        if self._torch is None or self.device != "cuda":
            return None
        return self._torch.cuda.max_memory_allocated() / (1024 * 1024)


def sequence_ids(out):
    """transformers generate() may return a Tensor or a GenerateOutput (with .sequences)."""
    return out.sequences if hasattr(out, "sequences") else out


def make_backend(model: str, backend: str, dtype: str, revision: str):
    if backend == "auto":
        p = Path(model)
        backend = "hf" if (p.is_dir() or model.endswith(".safetensors") or not p.is_file()) else "auto_gguf"
    if backend == "hf":
        return HFBackend(model, dtype=dtype, revision=revision)
    if backend == "auto_gguf":
        return LocalBackend(model, backend="auto")
    return LocalBackend(model, backend=backend)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


def median(values: list[float]) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0
