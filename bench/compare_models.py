#!/usr/bin/env python3
"""Compare two saved baseline reports (base vs candidate) and apply proposed before/after gates."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_common as mc  # noqa: E402

_WORD_RE = re.compile(r"\S+")


def _norm_word(token: str) -> str:
    return re.sub(r"[^\w']+", "", token.lower()).strip("'")


def strip_repetition_loop(text: str, *, min_repeats: int = 8, max_phrase: int = 3) -> str:
    """Same conservative repetition guard as lstt.textutil (kept local so the script is standalone)."""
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


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _clip_key(rec: dict) -> tuple[str, str]:
    return (rec["dataset"], rec["id"])


def _dataset_rows(base: dict, cand: dict) -> list[dict]:
    bds = base["summary"]["datasets"]
    cds = cand["summary"]["datasets"]
    rows = []
    for name in sorted(set(bds) | set(cds)):
        b = bds.get(name, {})
        c = cds.get(name, {})
        bw = b.get("wer", 0.0)
        cw = c.get("wer", 0.0)
        rows.append(
            {
                "dataset": name,
                "base_clips": b.get("clips", 0),
                "cand_clips": c.get("clips", 0),
                "base_wer": bw,
                "cand_wer": cw,
                "delta_pp": (cw - bw) * 100.0,
                "base_errors": b.get("errors", 0),
                "cand_errors": c.get("errors", 0),
                "base_words": b.get("N", 0),
                "cand_words": c.get("N", 0),
            }
        )
    return rows


def _changed_clips(base: dict, cand: dict) -> list[dict]:
    bmap = {_clip_key(r): r for r in base.get("clips", []) if r.get("ok")}
    cmap = {_clip_key(r): r for r in cand.get("clips", []) if r.get("ok")}
    changed = []
    for key in sorted(set(bmap) & set(cmap)):
        b, c = bmap[key], cmap[key]
        if mc.normalize(b.get("text", "")) != mc.normalize(c.get("text", "")):
            changed.append(
                {
                    "dataset": key[0],
                    "id": key[1],
                    "ref": c.get("ref", b.get("ref", "")),
                    "base": b.get("text", ""),
                    "cand": c.get("text", ""),
                }
            )
    return changed


def _text_flags(report: dict) -> dict:
    empty = loops = 0
    for rec in report.get("clips", []):
        if not rec.get("ok"):
            continue
        txt = rec.get("text", "")
        if not txt.strip():
            empty += 1
        if txt and strip_repetition_loop(txt) != txt:
            loops += 1
    return {"empty": empty, "loops": loops}


def _timing_rows(base_t: dict | None, cand_t: dict | None) -> tuple[list[dict], bool, list[str]]:
    if not base_t or not cand_t:
        return [], False, ["timing report missing"]
    warnings = []
    comparable = True
    for key in ("backend", "dtype", "device"):
        if base_t.get(key) != cand_t.get(key):
            comparable = False
            warnings.append(f"timing mismatch {key}: base={base_t.get(key)!r} cand={cand_t.get(key)!r}")
    if base_t.get("model") == cand_t.get("model") and base_t.get("model_fingerprint") == cand_t.get(
        "model_fingerprint"
    ):
        warnings.append("base and candidate timing used the same model fingerprint")

    def by_id(rep: dict) -> dict[str, dict]:
        return {c["id"]: c for c in rep.get("clips", [])}

    bmap, cmap = by_id(base_t), by_id(cand_t)
    rows = []
    for cid in sorted(set(bmap) & set(cmap)):
        b, c = bmap[cid], cmap[cid]
        bp = b["wall_ms"]["p50"]
        cp = c["wall_ms"]["p50"]
        rows.append(
            {
                "id": cid,
                "audio_s": b.get("audio_s"),
                "base_p50_ms": bp,
                "cand_p50_ms": cp,
                "delta_ms": cp - bp,
                "delta_pct": ((cp - bp) / bp * 100.0) if bp else 0.0,
                "base_p95_ms": b["wall_ms"].get("p95"),
                "cand_p95_ms": c["wall_ms"].get("p95"),
                "base_rtfx": b.get("rtfx"),
                "cand_rtfx": c.get("rtfx"),
            }
        )
    peak_b = base_t.get("peak_vram_mib")
    peak_c = cand_t.get("peak_vram_mib")
    if peak_b is not None or peak_c is not None:
        warnings.append(f"peak VRAM MiB: base={peak_b} cand={peak_c}")
    return rows, comparable, warnings


def compare(
    base: dict,
    cand: dict,
    base_t: dict | None = None,
    cand_t: dict | None = None,
    *,
    label_base: str = "base",
    label_cand: str = "candidate",
) -> dict:
    rows = _dataset_rows(base, cand)
    changed = _changed_clips(base, cand)
    timing_rows, comparable, timing_warnings = _timing_rows(base_t, cand_t)
    cand_failures = [
        {"dataset": r["dataset"], "id": r["id"], "err": r.get("err", "")}
        for r in cand.get("clips", [])
        if not r.get("ok")
    ]
    base_failures = [
        {"dataset": r["dataset"], "id": r["id"], "err": r.get("err", "")}
        for r in base.get("clips", [])
        if not r.get("ok")
    ]
    pipeline_ok = not cand_failures and bool(cand.get("clips"))

    non_personal = [r for r in rows if r["dataset"] != "personal" and r["cand_clips"] > 0]
    regression_ok = all(r["delta_pp"] <= 1.0 + 1e-9 for r in non_personal)
    worst = max(non_personal, key=lambda r: r["delta_pp"]) if non_personal else None

    personal_rows = [r for r in rows if r["dataset"] == "personal" and r["base_clips"] > 0 and r["cand_clips"] > 0]
    personal_status = "no_personal_holdout"
    personal_delta_errors = None
    if personal_rows:
        pr = personal_rows[0]
        personal_delta_errors = pr["cand_errors"] - pr["base_errors"]
        if pr["cand_errors"] < pr["base_errors"]:
            personal_status = "improved"
        elif pr["cand_errors"] > pr["base_errors"]:
            personal_status = "regressed"
        else:
            personal_status = "no_change"

    base_flags, cand_flags = _text_flags(base), _text_flags(cand)
    new_empty = max(0, cand_flags["empty"] - base_flags["empty"])
    new_loops = max(0, cand_flags["loops"] - base_flags["loops"])

    reasons = []
    if not pipeline_ok:
        reasons.append(f"{len(cand_failures)} candidate clip failure(s)")
    if not regression_ok and worst is not None:
        reasons.append(f"regression fixture {worst['dataset']} WER +{worst['delta_pp']:.2f} pp (> +1.0 pp)")
    if new_empty:
        reasons.append(f"{new_empty} new empty transcript(s)")
    if new_loops:
        reasons.append(f"{new_loops} new repetition-loop transcript(s)")
    if personal_status == "regressed" and personal_delta_errors is not None:
        reasons.append(f"personal held-out errors +{personal_delta_errors}")
    if personal_status == "no_personal_holdout":
        reasons.append("no personal held-out clips (pilot/pipeline validation only)")
    elif personal_status == "no_change":
        reasons.append("personal held-out WER unchanged (no learned change)")
    adopt_ready = pipeline_ok and regression_ok and new_empty == 0 and new_loops == 0 and personal_status == "improved"
    verdict = (
        "ADOPT"
        if adopt_ready
        else ("REJECT" if (not pipeline_ok or not regression_ok or personal_status == "regressed") else "PILOT_ONLY")
    )
    if adopt_ready:
        reasons.insert(0, "all gates passed (pilot data size still needs manual judgment)")

    return {
        "schema": "lstt-compare-v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "label_base": label_base,
        "label_candidate": label_cand,
        "base": {
            k: base.get(k)
            for k in ("model", "model_fingerprint", "backend", "resolved_backend", "device", "dtype", "style")
        },
        "candidate": {
            k: cand.get(k)
            for k in ("model", "model_fingerprint", "backend", "resolved_backend", "device", "dtype", "style")
        },
        "datasets": rows,
        "changed_clips": changed,
        "base_failures": base_failures,
        "candidate_failures": cand_failures,
        "timing": {"comparable": comparable, "warnings": timing_warnings, "clips": timing_rows},
        "gates": {
            "pipeline_ok": pipeline_ok,
            "regression_ok": regression_ok,
            "worst_regression_dataset": worst["dataset"] if worst else None,
            "worst_regression_delta_pp": worst["delta_pp"] if worst else None,
            "personal_status": personal_status,
            "personal_error_delta": personal_delta_errors,
            "base_text_flags": base_flags,
            "cand_text_flags": cand_flags,
            "new_empty": new_empty,
            "new_repetition_loops": new_loops,
            "adopt_ready": adopt_ready,
            "verdict": verdict,
            "reasons": reasons,
        },
    }


def render_markdown(result: dict) -> str:
    lb, lc = result["label_base"], result["label_candidate"]
    lines = [f"# Model comparison: {lb} vs {lc}", ""]
    b, c = result["base"], result["candidate"]
    lines.append(f"- base: `{b['model']}` ({b['backend']}, {b['device']}, {b['dtype']})")
    lines.append(f"- candidate: `{c['model']}` ({c['backend']}, {c['device']}, {c['dtype']})")
    lines += [
        "",
        "## Accuracy (WER)",
        "",
        "| dataset | base clips | base WER | cand WER | delta (pp) | base errors | cand errors | words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["datasets"]:
        lines.append(
            f"| {r['dataset']} | {r['base_clips']} | {r['base_wer'] * 100:.2f}% | {r['cand_wer'] * 100:.2f}% | "
            f"{r['delta_pp']:+.2f} | {r['base_errors']} | {r['cand_errors']} | {r['base_words']}/{r['cand_words']} |"
        )
    timing = result["timing"]
    if timing["clips"]:
        lines += [
            "",
            f"## Timing (comparable={timing['comparable']})",
            "",
            "| clip | audio s | base p50 ms | cand p50 ms | delta ms | delta % | base RTFx | cand RTFx |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in timing["clips"]:
            lines.append(
                f"| {r['id']} | {r['audio_s']} | {r['base_p50_ms']:.1f} | {r['cand_p50_ms']:.1f} | "
                f"{r['delta_ms']:+.1f} | {r['delta_pct']:+.1f}% | {r['base_rtfx']} | {r['cand_rtfx']} |"
            )
    if timing["warnings"]:
        lines += ["", "Timing notes:"] + [f"- {w}" for w in timing["warnings"]]
    lines += ["", f"## Changed clips ({len(result['changed_clips'])})", ""]
    if not result["changed_clips"]:
        lines.append("- none")
    for c in result["changed_clips"]:
        lines += [
            f"- **{c['dataset']}/{c['id']}**",
            f"  - ref: {c['ref']}",
            f"  - {lb}: {c['base']}",
            f"  - {lc}: {c['cand']}",
        ]
    lines += ["", "## Gates", ""]
    for k, v in result["gates"].items():
        if k == "reasons":
            continue
        lines.append(f"- {k}: `{v}`")
    if result["gates"]["reasons"]:
        lines += ["", "Reasons:"] + [f"- {r}" for r in result["gates"]["reasons"]]
    lines += ["", f"**Verdict: {result['gates']['verdict']}**", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base accuracy report JSON")
    ap.add_argument("--candidate", required=True, help="candidate accuracy report JSON")
    ap.add_argument("--base-timing", default=None)
    ap.add_argument("--candidate-timing", default=None)
    ap.add_argument("--label-base", default="base")
    ap.add_argument("--label-candidate", default="candidate")
    ap.add_argument("--out", default=None, help="markdown output path")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    result = compare(
        _load(args.base),
        _load(args.candidate),
        _load(args.base_timing) if args.base_timing else None,
        _load(args.candidate_timing) if args.candidate_timing else None,
        label_base=args.label_base,
        label_cand=args.label_candidate,
    )
    md = render_markdown(result)
    out = Path(args.out) if args.out else mc.BASELINE_OUT / f"compare_{args.label_base}_vs_{args.label_candidate}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    json_out = Path(args.json_out) if args.json_out else out.with_suffix(".json")
    json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(md)
    print(f"wrote {out} and {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
