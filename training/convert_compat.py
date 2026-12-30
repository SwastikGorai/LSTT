"""Patch convert-cohere_v2.py for the released Transformers CohereAsrV2Processor API.

The fork converter was written against an older processor module with module-level CTC constants
and helpers. Released Transformers exposes alignment_tokenizer/word_start_token instead; these
text replacements adapt the converter when it is bundled for Colab. The GGUF output is unchanged.
"""

from __future__ import annotations

_OLD_FN_START = "def ctc_vocabulary(tok, P) -> dict[str, int]:"
_OLD_FN_END = "\n\ndef check_alignment_tokenizer"

_NEW_FN = """def ctc_vocabulary(tok, proc) -> dict[str, int]:
    align = proc.alignment_tokenizer
    blank = proc.word_start_token
    return {piece: int(i) for piece, i in align.get_vocab().items() if piece != blank}"""

_OLD_BLOCK = """    ctc_pieces = [None] * len(ctc_vocab)
    for piece, i in ctc_vocab.items():
        ctc_pieces[i] = piece
    blank_id = len(ctc_pieces)
    if blank_id + 1 != hp["ts_classes"]:
        raise ValueError(f"CTC vocab {blank_id} + blank != word_timestamp_vocab_size {hp['ts_classes']}")
    # Per tokenizer id, the label _map_to_ctc_labels gives that piece when it
    # appears in the tokenization of a normalized word.
    token_to_label = []
    for i, piece in enumerate(tokens):
        p = P.CTC_UNKNOWN_PIECE if piece == tok.unk_token else P._normalize_ctc_piece(piece)
        if p in ctc_vocab:
            token_to_label.append(ctc_vocab[p])
        elif p:
            token_to_label.append(CTC_LABEL_MISSING)
        else:
            token_to_label.append(CTC_LABEL_NONE)"""

_NEW_BLOCK = """    import unicodedata
    align = proc.alignment_tokenizer
    blank_id = int(align.convert_tokens_to_ids(proc.word_start_token))
    if blank_id + 1 != hp["ts_classes"]:
        raise ValueError(f"CTC vocab {blank_id} + blank != word_timestamp_vocab_size {hp['ts_classes']}")
    ctc_pieces = [""] * blank_id
    for piece, i in ctc_vocab.items():
        if 0 <= i < blank_id:
            ctc_pieces[i] = piece
    normalizer = align.backend_tokenizer.normalizer
    def _piece_label(piece: str) -> int:
        if piece == tok.unk_token:
            return ctc_vocab.get(tok.unk_token, 0)
        norm = normalizer.normalize_str(unicodedata.normalize("NFKC", piece).casefold()).strip()
        if not norm:
            return CTC_LABEL_NONE
        return ctc_vocab.get(norm, CTC_LABEL_MISSING)
    token_to_label = [_piece_label(piece) for piece in tokens]"""


def patch_converter_source(source: str) -> str:
    """Return converter source adapted to released Transformers; idempotent for already-patched code."""
    if "def ctc_vocabulary(tok, proc)" in source:
        return source
    s = source.replace("P.SPM_WORD_START", "P_SPM_WORD_START")
    s = s.replace("if tuple(styles) != P.TRANSCRIPT_MODES:", 'if tuple(styles) != ("verbatim", "clean"):')
    start = s.index(_OLD_FN_START)
    end = s.index(_OLD_FN_END, start)
    s = s[:start] + _NEW_FN + s[end:]
    s = s.replace("ctc_vocab = ctc_vocabulary(tok, P)", "ctc_vocab = ctc_vocabulary(tok, proc)")
    if _OLD_BLOCK not in s:
        raise ValueError("converter token_to_label block not found")
    s = s.replace(_OLD_BLOCK, _NEW_BLOCK)
    old_blank = "    blank = len(ctc_vocab)\n"
    if old_blank not in s:
        raise ValueError("converter check_alignment_tokenizer blank line not found")
    s = s.replace(old_blank, "    blank = max(ctc_vocab.values()) + 1\n")
    return s
