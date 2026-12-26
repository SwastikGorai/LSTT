"""Dump GGUF header fields + tensor table (name, shape, dtype, bytes) to JSON."""

import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader


def scalar(field):
    """Best-effort decode of a GGUFReader field into plain Python."""
    try:
        vals = field.contents()
        if isinstance(vals, (list, tuple)):
            return [v if isinstance(v, (int, float, str, bool)) else str(v) for v in vals]
        if isinstance(vals, (np.ndarray,)):
            return vals.tolist()
        if isinstance(vals, (bytes, bytearray)):
            return vals.decode("utf-8", "replace")
        return vals
    except Exception as exc:  # pragma: no cover
        return f"<decode failed: {exc}>"


def main(path: str, out: str | None = None):
    r = GGUFReader(path)
    fields = {}
    for k, f in r.fields.items():
        if k.startswith("GGUF."):
            continue
        fields[k] = scalar(f)
    tensors = []
    total = 0
    for t in r.tensors:
        nbytes = int(t.n_bytes) if hasattr(t, "n_bytes") else int(np.prod(t.shape)) * int(t.tensor_type.size)
        total += nbytes
        tensors.append(
            {
                "name": t.name,
                "shape": [int(x) for x in t.shape],
                "dtype": t.tensor_type.name,
                "n_elements": int(np.prod(t.shape)),
                "n_bytes": nbytes,
            }
        )
    doc = {
        "path": str(path),
        "file_bytes": Path(path).stat().st_size,
        "tensor_data_bytes": total,
        "tensors": tensors,
        "fields": fields,
    }
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{path}: {len(tensors)} tensors, {total/2**20:.1f} MiB tensor data, {doc['file_bytes']/2**20:.1f} MiB file")
    for k, v in fields.items():
        s = str(v)
        print(f"  {k} = {s[:200]}")
    return doc


if __name__ == "__main__":
    p = sys.argv[1]
    o = sys.argv[2] if len(sys.argv) > 2 else None
    main(p, o)
