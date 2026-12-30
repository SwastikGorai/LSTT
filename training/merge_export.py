"""Merge a trained LoRA/DoRA adapter into the HF base and convert it to a BF16 GGUF (Colab)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REVISION = "f99c59783033a47d6258fc658ed64b6e5be9c2de"
# Converter-only skip list: frontend buffers are recomputed by the converter, not read from safetensors.
SKIP_EXACT = {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}
EXTRA_HF_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def hf_to_original_key(key: str) -> str | None:
    """Map a merged Transformers state-dict key back to the NeMo-style name the GGUF converter expects."""
    if key == "proj_out.weight":
        return None  # tied alias of model.decoder.embed_tokens.weight
    if key.startswith("model."):
        key = key[len("model.") :]
    if key.startswith("encoder."):
        key = re.sub(r"^encoder\.subsampler\.layers\.", "encoder.pre_encode.conv.", key)
        key = re.sub(r"^encoder\.subsampler\.linear\.", "encoder.pre_encode.out.", key)
        key = re.sub(r"^encoder\.out_norm\.", "encoder.final_norm.", key)
        for hf_name, orig_name in (
            ("q_proj", "linear_q"),
            ("k_proj", "linear_k"),
            ("v_proj", "linear_v"),
            ("o_proj", "linear_out"),
        ):
            key = re.sub(rf"^encoder\.(.+)\.self_attn\.{hf_name}(?=\.)", rf"encoder.\1.self_attn.{orig_name}", key)
        key = key.replace(".conv.norm.", ".conv.batch_norm.")
        return key
    if key.startswith("decoder."):
        key = re.sub(r"^decoder\.embed_tokens\.", "transf_decoder._decoder.embedding.token_embedding.", key)
        key = re.sub(r"^decoder\.norm\.", "transf_decoder._decoder.final_norm.", key)
        key = re.sub(
            r"^decoder\.layers\.(\d+)\.input_layernorm\.", r"transf_decoder._decoder.layers.\1.self_norm.", key
        )
        key = re.sub(r"^decoder\.layers\.(\d+)\.self_attn\.", r"transf_decoder._decoder.layers.\1.self_attention.", key)
        key = re.sub(
            r"^decoder\.layers\.(\d+)\.post_attention_layernorm\.",
            r"transf_decoder._decoder.layers.\1.cross_norm.",
            key,
        )
        key = re.sub(
            r"^decoder\.layers\.(\d+)\.encoder_attn\.", r"transf_decoder._decoder.layers.\1.cross_attention.", key
        )
        key = re.sub(r"^decoder\.layers\.(\d+)\.final_layernorm\.", r"transf_decoder._decoder.layers.\1.ffn_norm.", key)
        key = re.sub(r"^decoder\.layers\.(\d+)\.mlp\.", r"transf_decoder._decoder.layers.\1.ffn.", key)
        key = re.sub(r"^decoder\.layers\.", "transf_decoder._decoder.layers.", key)
        return key
    if key.startswith("multi_modal_projector.linear."):
        return re.sub(r"^multi_modal_projector\.linear\.", "transf_decoder._decoder.encoder_bridge.", key)
    if key.startswith("alignment_head."):
        key = re.sub(r"^alignment_head\.word_timestamp_head\.(\d+)\.", r"aux_ctc.heads.\1.net.1.", key)
        key = re.sub(r"^alignment_head\.projector\.encoder_projection\.", "aux_ctc.boundary_head.enc_proj.", key)
        key = re.sub(r"^alignment_head\.projector\.subframe_embeddings", "aux_ctc.boundary_head.sub", key)
        key = re.sub(r"^alignment_head\.projector\.mel_projection\.", "aux_ctc.boundary_head.mel_proj.", key)
        key = re.sub(
            r"^alignment_head\.word_boundary_head\.blocks\.(\d+)\.norm\.", r"aux_ctc.boundary_head.blocks.\1.norm.", key
        )
        key = re.sub(
            r"^alignment_head\.word_boundary_head\.blocks\.(\d+)\.conv\.", r"aux_ctc.boundary_head.blocks.\1.conv.", key
        )
        key = re.sub(
            r"^alignment_head\.word_boundary_head\.blocks\.(\d+)\.pointwise_conv\.",
            r"aux_ctc.boundary_head.blocks.\1.pw.",
            key,
        )
        key = re.sub(r"^alignment_head\.word_boundary_head\.classifier\.", "aux_ctc.boundary_head.out.", key)
        return key
    return key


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

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    snap = Path(
        snapshot_download(
            args.base_model,
            revision=args.revision,
            allow_patterns=[*EXTRA_HF_FILES, "*.json", "*.jinja", "alignment_tokenizer/*", "model.safetensors"],
        )
    )
    original_safetensors = snap / "model.safetensors"
    with safe_open(str(original_safetensors), framework="pt") as f:
        expected_keys = set(f.keys())
    mapped: dict = {}
    skipped: list[str] = []
    for key, tensor in model.state_dict().items():
        orig = hf_to_original_key(key)
        if orig is None or orig.endswith("num_batches_tracked") or orig in SKIP_EXACT:
            skipped.append(key)
            continue
        if orig not in expected_keys:
            raise SystemExit(f"mapped tensor {key!r} -> {orig!r} not found in original checkpoint")
        mapped[orig] = tensor.detach().to("cpu").contiguous()
    required = {k for k in expected_keys if not k.endswith("num_batches_tracked") and k not in SKIP_EXACT}
    missing = sorted(required - set(mapped))
    if missing:
        raise SystemExit(f"merged checkpoint is missing {len(missing)} original tensors, e.g. {missing[:5]}")
    out_state = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in mapped.items()}
    save_file(out_state, str(hf_dir / "model.safetensors"), metadata={"format": "pt"})
    processor.save_pretrained(hf_dir)
    for name in EXTRA_HF_FILES:
        src = snap / name
        if src.is_file():
            shutil.copy2(src, hf_dir / name)
    if (snap / "alignment_tokenizer").is_dir():
        dest_align = hf_dir / "alignment_tokenizer"
        if dest_align.exists():
            shutil.rmtree(dest_align)
        shutil.copytree(snap / "alignment_tokenizer", dest_align)
    print(f"[merge] saved merged HF checkpoint ({len(out_state)} tensors, skipped {skipped}) -> {hf_dir}", flush=True)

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
