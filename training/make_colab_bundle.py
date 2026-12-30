"""Build data/colab/lstt-colab-bundle.zip: code + exported dataset + fixture audio for Colab."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_bundle(root: Path = ROOT, out: Path | None = None) -> Path:
    root = Path(root)
    export = root / "data" / "export"
    manifest_path = export / "manifest.jsonl"
    split_path = export / "split.json"
    if not manifest_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("run training/export_dataset.py first (missing data/export)")
    fixture_manifest = json.loads((root / "bench" / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    converter = root / "build" / "fork" / "scripts" / "convert-cohere_v2.py"
    if not converter.is_file():
        raise FileNotFoundError(f"missing converter script {converter}")
    out = Path(out) if out else root / "data" / "colab" / "lstt-colab-bundle.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in (
            "__init__.py",
            "export_dataset.py",
            "train_lora.py",
            "merge_export.py",
            "requirements-training.txt",
            "colab.ipynb",
        ):
            p = root / "training" / name
            if p.is_file():
                zf.write(p, f"training/{name}")
        for name in (
            "model_common.py",
            "eval_model.py",
            "bench_model.py",
            "compare_models.py",
            "fixtures/manifest.json",
        ):
            zf.write(root / "bench" / name, f"bench/{name}")

        added_refs: set[str] = set()
        for entry in fixture_manifest["recordings"]:
            zf.write(root / entry["wav"], entry["wav"])
            if entry.get("text_ref"):
                ref = entry["text_ref"].split("#", 1)[0]
                if ref not in added_refs:
                    zf.write(root / ref, ref)
                    added_refs.add(ref)
        for dataset, ids in fixture_manifest["heldout_subset"].items():
            ds_dir = root / "results" / "heldout" / dataset
            zf.write(ds_dir / "manifest.jsonl", f"results/heldout/{dataset}/manifest.jsonl")
            rows = {
                json.loads(line)["id"]: json.loads(line)
                for line in (ds_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            for cid in ids:
                rec = rows[cid]
                zf.write(ds_dir / rec["file"], f"results/heldout/{dataset}/{rec['file']}")

        for name in ("manifest.jsonl", "split.json", "stats.json"):
            zf.write(export / name, f"data/export/{name}")
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            zf.write(export / rec["wav"], f"data/export/{rec['wav']}")

        from training.convert_compat import patch_converter_source

        zf.writestr("third_party/convert-cohere_v2.py", patch_converter_source(converter.read_text(encoding="utf-8")))
        for lib_name in ("__init__.py", "hf_source.py", "gguf_common.py"):
            zf.write(root / "build" / "fork" / "scripts" / "lib" / lib_name, f"third_party/lib/{lib_name}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    try:
        out = build_bundle(out=Path(args.out) if args.out else None)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
