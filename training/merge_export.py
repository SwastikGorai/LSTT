"""Merge a trained LoRA/DoRA adapter into the HF base and convert it to a BF16 GGUF (Colab)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REVISION = "f99c59783033a47d6258fc658ed64b6e5be9c2de"
EXTRA_HF_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--adapter", required=True, help="adapter directory from train_lora.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--converter", required=True, help="path to convert-cohere_v2.py")
    ap.add_argument("--repo-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--name", default="personal")
    ap.add_argument("--skip-convert", action="store_true")
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = out_dir / f"{args.name}-hf"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    hf_dir.mkdir(parents=True)

    print(f"[merge] loading base {args.base_model}@{args.revision[:8]}", flush=True)
    processor = AutoProcessor.from_pretrained(args.base_model, revision=args.revision)
    load_kwargs = {"revision": args.revision}
    try:
        base = AutoModelForSpeechSeq2Seq.from_pretrained(args.base_model, dtype=torch.float32, **load_kwargs)
    except TypeError:
        base = AutoModelForSpeechSeq2Seq.from_pretrained(args.base_model, torch_dtype=torch.float32, **load_kwargs)
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    model.to(torch.bfloat16)
    model.save_pretrained(hf_dir, safe_serialization=True)
    processor.save_pretrained(hf_dir)
    try:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                args.base_model, revision=args.revision, allow_patterns=[*EXTRA_HF_FILES, "*.json", "*.jinja"]
            )
        )
        for name in EXTRA_HF_FILES:
            if not (hf_dir / name).exists() and (snap / name).is_file():
                shutil.copy2(snap / name, hf_dir / name)
    except Exception as exc:  # noqa: BLE001
        print(f"[merge] warning: could not copy extra HF files from snapshot: {exc}", flush=True)

    provenance_path = out_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
    provenance["merge"] = {
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hf_dir": str(hf_dir),
        "adapter": str(args.adapter),
    }
    if args.skip_convert:
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        print(f"[merge] saved merged HF -> {hf_dir} (converter skipped)")
        return 0

    bf16_path = out_dir / f"{args.name}-BF16.gguf"
    converter = Path(args.converter)
    if not converter.is_file():
        raise SystemExit(f"converter not found: {converter}")
    cmd = [sys.executable, str(converter), str(hf_dir), str(bf16_path), "--repo-id", args.repo_id]
    print("[merge] +", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if not bf16_path.is_file():
        raise SystemExit(f"converter did not create {bf16_path}")
    provenance["bf16_gguf"] = {
        "path": str(bf16_path),
        "size_bytes": bf16_path.stat().st_size,
        "sha256": sha256_file(bf16_path),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"[merge] wrote {bf16_path} ({bf16_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
