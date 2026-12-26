"""Fetch only the small, pre-approved HF metadata files for the Cohere nano model."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "CohereLabs/cohere-transcribe-2.0-nano"
ALLOW = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "fp8_scales.safetensors",
    "README.md",
    "alignment_tokenizer/*",
]

if __name__ == "__main__":
    dest = Path("models/cohere-nano/hf")
    dest.mkdir(parents=True, exist_ok=True)
    got = snapshot_download(REPO, local_dir=dest, allow_patterns=ALLOW)
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size:>10} {p.relative_to(dest)}")
    print("saved to", got)
