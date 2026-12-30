"""User config stored at %APPDATA%\\lstt\\config.json (override dir with LSTT_CONFIG_DIR)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


ROOT = _app_root()
DEFAULT_MODEL_NAME = "cohere-transcribe-2.0-nano-Q8_0.gguf"
# Default model_path of older config files; treated as "" (follow the default) on load.
LEGACY_MODEL_REL = "models/cohere-nano/" + DEFAULT_MODEL_NAME
MODES = ("hold", "toggle")
STYLES = ("verbatim", "clean")
INSERT_MODES = ("paste", "type")


@dataclass
class Config:
    hotkey: str = "ctrl+alt+space"
    mode: str = "hold"
    style: str = "verbatim"
    insert_mode: str = "paste"
    restore_clipboard: bool = True
    mic: str = ""
    energy_gate: bool = True
    gate_dbfs: float = -60.0
    model_path: str = ""  # "" = default_model_path(); absolute path = custom/fine-tuned GGUF
    stream_preview: bool = False


def config_dir() -> Path:
    override = os.environ.get("LSTT_CONFIG_DIR")
    if override:
        return Path(override)
    base = os.environ.get("APPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "lstt"


def config_path() -> Path:
    return config_dir() / "config.json"


def models_dir() -> Path:
    """Writable per-user folder for GGUF models (survives upgrades/uninstall)."""
    override = os.environ.get("LSTT_MODELS_DIR")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "lstt" / "models"


def training_dir() -> Path:
    """Training data root: repo data/ from checkout, per-user when frozen; LSTT_TRAINING_DIR overrides."""
    override = os.environ.get("LSTT_TRAINING_DIR")
    if override:
        return Path(override)
    if not getattr(sys, "frozen", False):
        return ROOT / "data"
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "lstt" / "training"


def lexicon_path() -> Path:
    return config_dir() / "lexicon.json"


def default_model_path() -> Path:
    """Repo model when running from the checkout, else the per-user models folder."""
    if not getattr(sys, "frozen", False):
        repo = ROOT / "models" / "cohere-nano" / DEFAULT_MODEL_NAME
        if repo.is_file():
            return repo
    return models_dir() / DEFAULT_MODEL_NAME


def resolve_model_path(cfg: Config) -> Path:
    if not cfg.model_path:
        return default_model_path()
    p = Path(cfg.model_path)
    return p if p.is_absolute() else ROOT / p


def config_from_dict(data: dict) -> Config:
    d = Config()
    if not isinstance(data, dict):
        return d
    hotkey = data.get("hotkey")
    if isinstance(hotkey, str):
        from .hotkeys import Hotkey

        try:
            d.hotkey = Hotkey.parse(hotkey).spec
        except ValueError, TypeError:
            pass
    mode = data.get("mode")
    if isinstance(mode, str) and mode.lower() in MODES:
        d.mode = mode.lower()
    style = data.get("style")
    if isinstance(style, str) and style.lower() in STYLES:
        d.style = style.lower()
    ins = data.get("insert_mode")
    if isinstance(ins, str) and ins.lower() in INSERT_MODES:
        d.insert_mode = ins.lower()
    for key in ("restore_clipboard", "energy_gate", "stream_preview"):
        val = data.get(key)
        if isinstance(val, bool):
            setattr(d, key, val)
    mic = data.get("mic")
    if isinstance(mic, str):
        d.mic = mic
    gate = data.get("gate_dbfs")
    if isinstance(gate, (int, float)) and not isinstance(gate, bool):
        f = float(gate)
        if -120.0 <= f <= 0.0:
            d.gate_dbfs = f
    model = data.get("model_path")
    if isinstance(model, str) and model.strip():
        val = model.strip()
        if val.replace("\\", "/") != LEGACY_MODEL_REL:
            d.model_path = val
    return d


def load_config(path: Path | None = None) -> Config:
    p = path or config_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Config()
    except OSError, ValueError:
        return Config()
    return config_from_dict(data)


def save_config(cfg: Config, path: Path | None = None) -> None:
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
