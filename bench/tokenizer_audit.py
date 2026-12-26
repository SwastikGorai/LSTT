"""Tokenizer coverage + prompt-id audit of the Cohere nano vocab (GGUF tokens + HF tokenizer.json)."""

import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench._native as _native  # noqa: F401  (sets TRANSCRIBE_LIBRARY + add_dll_directory first)
import transcribe_cpp

TOK_JSON = "models/cohere-nano/hf/tokenizer.json"
GGUF_F16 = "models/cohere-nano/cohere-transcribe-2.0-nano-F16.gguf"


def main():
    hf = json.load(open(TOK_JSON, encoding="utf-8"))
    hf_vocab = hf["model"]["vocab"]
    gg = json.load(open("results/gguf_F16.json", encoding="utf-8"))
    gg_tokens = gg["fields"]["tokenizer.ggml.tokens"]
    gg_types = gg["fields"]["tokenizer.ggml.token_type"]
    n = len(gg_tokens)
    id2tok = {i: t for i, t in enumerate(gg_tokens)}
    print(f"HF vocab={len(hf_vocab)}; GGUF tokens={n}")
    mm = [i for i, t in enumerate(gg_tokens) if hf_vocab.get(t) != i]
    print("id->token mismatches HF vs GGUF:", len(mm))

    # classify tokens
    cls = {"special": 0, "ascii_only": 0, "nonascii_latin_or_symbol": 0, "other_script": 0}
    usable = []
    for i, t in enumerate(gg_tokens):
        typ = gg_types[i]
        if typ in (3, 4) or t.startswith("<|") or t.startswith("<0x") or t in ("<unk>", "<pad>"):
            cls["special"] += 1
            continue
        usable.append(i)
        if all(ord(c) < 128 for c in t):
            cls["ascii_only"] += 1
        elif any(ord(c) > 127 and c != "\u2581" and "LATIN" not in unicodedata.name(c, "") for c in t):
            cls["other_script"] += 1
        else:
            cls["nonascii_latin_or_symbol"] += 1
    print("classified:", cls)
    print(f"usable text tokens: {len(usable)} ({len(usable)/n:.1%}); special/control/byte tokens: {n-len(usable)}")
    print("gguf token_type counts:", {k: gg_types.count(k) for k in sorted(set(gg_types))})

    keys = ["<unk>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|nopnc|>", "<|startofcontext|>",
            "<|itn|>", "<|noitn|>", "<|timestamp|>", "<|notimestamp|>", "<|unklang|>", "<|en|>", "<|verbatim|>", "<|clean|>",
            "<|nospeech|>", "<|diarize|>", "<|nodiarize|>"]
    for k in keys:
        print(f"  {k:24s} -> {hf_vocab.get(k)}")
    print("id 13764 =", repr(id2tok.get(13764)))
    print("prompt prefix ids [13764, 7, 4, 5] =", [id2tok.get(i) for i in [13764, 7, 4, 5]])
    print("en=62? clean=222? verbatim=221? auto=21? ->", [id2tok.get(i) for i in [62, 222, 221, 21]])
    for label, ids in {
        "en+verbatim": [13764, 7, 4, 5, 221, 62],
        "en+clean": [13764, 7, 4, 5, 222, 62],
        "auto+verbatim": [13764, 7, 4, 5, 221, 21],
    }.items():
        print(label, ids, "->", repr("".join(id2tok[i].replace("\u2581", " ") for i in ids)))

    # native GGUF tokenizer via the runtime we will actually use
    from tokenizers import Tokenizer

    ct = Tokenizer.from_file(TOK_JSON).compile()
    samples = [
        "Yesterday afternoon, our team in Bengaluru migrated the FastAPI service to PostgreSQL 16.2, switching from psycopg2 to batched asyncpg upserts.",
        "P95 latency dropped by 38.5 percent, and the Kubernetes pod stayed under 1.4 GB of memory.",
        "Quick catch: we should double-check the \u20b945,000 threshold in config v2 dot yaml and merge pull request 142 before tomorrow's 9:30 AM sync with Rohan.",
        "Umm, basically check if the Polars CSV script handles two lakh rows cleanly on the Mumbai server, and ping Priya once it's done.",
        "JWT authentication timeout after the Nginx reload, because a couple of QA runs threw 504 errors around midnight; cut the v2.4.1 release and archive the old SQLite backups to S3.",
        "\u20b9 \u20b9 lakh lakhs Roorkee Bengaluru Mumbai Priya Rohan Swastik chai namaste",
    ]
    print("\n-- HF tokenizer.json (compiled) encode --")
    for s in samples:
        ids = ct.encode(s).ids
        print(f"chars={len(s):3d} tokens={len(ids):3d} unk={ids.count(0)} first20={[id2tok[i] for i in ids[:20]]}")
    for w in ["lakh", "two lakh", "lakhs", "\u20b945,000", "\u20b9", "Rohan", "Priya", "Mumbai", "Bengaluru",
              "FastAPI", "PostgreSQL", "psycopg2", "asyncpg", "Kubernetes", "Polars", "Nginx", "JWT", "Rohan2"]:
        ids = ct.encode(w).ids
        print(f"  {w!r:16s} -> {ids} {[id2tok[i] for i in ids]}")
    for w in ["lakh", "\u20b945,000", "Kubernetes"]:
        print("  decode roundtrip", repr(w), "->", repr(ct.decode(ct.encode(w).ids)))
    print("\nbyte-fallback tokens:", len([t for t in gg_tokens if t.startswith("<0x")]))

    # LM-head row pruning estimate: which rows are English/Indian-dictation-relevant?
    always_keep = set(range(0, 23)) | {221, 222} | {i for i, t in enumerate(gg_tokens) if t.startswith("<0x")}
    prunable = [i for i in usable if i not in always_keep and
                any(ord(c) > 127 and c != "\u2581" and "LATIN" not in unicodedata.name(c, "") for c in gg_tokens[i])]
    kept = [i for i in range(n) if i not in set(prunable)]
    print(f"prunable other-script text rows: {len(prunable)}; kept rows: {len(kept)} "
          f"({len(prunable)/n:.1%} removed); F16 tied-head bytes saved: {len(prunable)*1024*2/2**20:.2f} MiB")

    scripts = {}
    for i in usable:
        for c in gg_tokens[i]:
            if ord(c) > 127 and c != "\u2581":
                try:
                    nm = unicodedata.name(c).split()[0]
                except ValueError:
                    nm = "UNNAMED"
                scripts[nm] = scripts.get(nm, 0) + 1
    print("non-ASCII char script counts in usable tokens:", dict(sorted(scripts.items(), key=lambda kv: -kv[1])))

    json.dump({"n": n, "tokens": gg_tokens, "types": gg_types}, open("results/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
