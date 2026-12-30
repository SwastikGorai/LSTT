"""Train a LoRA/DoRA adapter on scratchpad pairs with the Cohere ASR v2 HF model (Colab GPU)."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REVISION = "f99c59783033a47d6258fc658ed64b6e5be9c2de"


def is_better_val(val_loss: float | None, best_val: float | None) -> bool:
    """True when val_loss is a new finite best; no eval clips/NaN never replace current best."""
    if val_loss is None or not math.isfinite(val_loss):
        return False
    return best_val is None or val_loss < best_val


def _norm_words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", (text or "").lower().replace("_", " ")).split()


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Return (word edit errors, reference words) via Levenshtein DP (same normalization as eval)."""
    a, b = _norm_words(ref), _norm_words(hyp)
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = prev if a[i - 1] == b[j - 1] else prev + 1
            dp[j] = min(cost, dp[j - 1] + 1, dp[j] + 1)
            prev = cur
    return dp[m], n


def is_better_checkpoint(
    errors: int | None,
    words: int,
    val_loss: float | None,
    best: dict | None,
    *,
    select_by: str = "wer",
) -> bool:
    """Pick lowest held-out WER; ties (or --select-by loss) fall back to lower finite val_loss."""
    if select_by == "loss" or errors is None or words <= 0:
        return is_better_val(val_loss, best.get("val_loss") if best else None)
    if best is None:
        return True
    best_errors, best_words = best.get("errors"), best.get("words")
    if best_errors is None or not best_words:
        return True
    left, right = errors * best_words, best_errors * words
    if left != right:
        return left < right
    return is_better_val(val_loss, best.get("val_loss"))


def _read_wav(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16 WAV")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        return np.ascontiguousarray(pcm)


def load_split(data_dir: Path) -> tuple[list[dict], list[dict], dict]:
    """Read manifest.jsonl + split.json; attach absolute wav path to each record."""
    manifest_path = data_dir / "manifest.jsonl"
    split_path = data_dir / "split.json"
    if not manifest_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path.name}/split.json in {data_dir}")
    rows = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[rec["id"]] = {**rec, "path": str((data_dir / rec["wav"]).resolve())}
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = split.get("train_ids", [])
    eval_ids = split.get("eval_ids", [])
    missing = [cid for cid in [*train_ids, *eval_ids] if cid not in rows]
    if missing:
        raise ValueError(f"split references missing clip ids: {missing}")
    for rec in rows.values():
        if not Path(rec["path"]).is_file():
            raise FileNotFoundError(rec["path"])
    return [rows[cid] for cid in train_ids], [rows[cid] for cid in eval_ids], split


def build_conversation(rec: dict) -> list[dict]:
    """Processor chat-template conversation: user (audio + language/mode) then assistant (target text)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "path": rec["path"]},
                {"type": "text", "language": "en", "transcript_mode": rec.get("style") or "verbatim"},
            ],
        },
        {"role": "assistant", "content": rec["text"]},
    ]


def target_linear_names(model, target_modules: str = "all") -> list[str]:
    """Full names of Linear modules to adapt (skip output/embedding heads)."""
    import torch

    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(skip in name.lower() for skip in ("lm_head", "proj_out", "embed")):
            continue
        if target_modules == "decoder" and "decoder" not in name.lower():
            continue
        names.append(name)
    return names


def _generate_example(processor, rec: dict):
    conversation = build_conversation(rec)
    return processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
        processor_kwargs={"output_labels": True},
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--revision", default=HF_REVISION)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "export"))
    ap.add_argument("--output-dir", default=str(ROOT / "data" / "runs" / "pilot"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    ap.add_argument("--target-modules", choices=("all", "decoder"), default="all")
    ap.add_argument("--use-dora", action="store_true")
    ap.add_argument("--select-by", choices=("wer", "loss"), default="wer")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_clips, eval_clips, split = load_split(data_dir)
    if not train_clips:
        raise SystemExit("no train clips in split")

    print(f"[train] loading {args.model}@{args.revision[:8]} device={device} dtype={args.dtype}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_kwargs = {"revision": args.revision}
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32, **load_kwargs)
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, torch_dtype=torch.float32, **load_kwargs)
    model.to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    linear_names = target_linear_names(model, args.target_modules)
    if not linear_names:
        raise SystemExit(f"no Linear target modules found (target_modules={args.target_modules})")
    # Generic PeftModel (no task_type): PeftModelForSeq2SeqLM injects input_ids into
    # CohereAsrV2's forward kwargs and collides with the decoder's own input_ids argument.
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        target_modules=linear_names,
        use_dora=args.use_dora,
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"[train] LoRA targets={len(linear_names)} trainable={trainable} ({trainable / total * 100:.2f}%)", flush=True
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    use_amp = device == "cuda"
    amp_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def forward_loss(rec: dict):
        inputs = _generate_example(processor, rec).to(device)
        out = model(**inputs)
        if out.loss is None:
            raise RuntimeError("model returned no loss; check processor output_labels/labels")
        return out.loss, inputs

    def eval_mean_loss() -> float | None:
        if not eval_clips:
            return None
        model.eval()
        losses = []
        with torch.inference_mode():
            for rec in eval_clips:
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, _ = forward_loss(rec)
                losses.append(float(loss.detach().float().cpu()))
        model.train()
        return sum(losses) / len(losses)

    def eval_wer() -> tuple[int, int] | None:
        """Held-out personal WER via generation (selection metric; merged BF16 no-op early epochs lose on WER)."""
        if not eval_clips:
            return None
        try:
            model.eval()
            total_err = total_words = 0
            with torch.inference_mode():
                for rec in eval_clips:
                    pcm = _read_wav(Path(rec["path"]))
                    inputs = processor.apply_transcription_request(
                        pcm, language="en", transcript_mode=rec.get("style") or "verbatim"
                    )
                    inputs = inputs.to(device, dtype=model.dtype)
                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        out = model.generate(**inputs)
                    sequences = out.sequences if hasattr(out, "sequences") else out
                    chunk = inputs["audio_chunk_index"] if "audio_chunk_index" in inputs else None
                    decoded = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=chunk)
                    if isinstance(decoded, (list, tuple)):
                        decoded = decoded[0]
                    err, n_words = word_errors(rec["text"], str(decoded).strip())
                    total_err += err
                    total_words += n_words
            model.train()
            return total_err, total_words
        except Exception as exc:  # noqa: BLE001
            print(f"[train] warning: held-out WER eval failed ({exc}); falling back to val_loss", flush=True)
            model.train()
            return None

    provenance = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model": args.model,
        "base_revision": args.revision,
        "dataset_hash": split.get("dataset_hash"),
        "train_ids": [c["id"] for c in train_clips],
        "eval_ids": [c["id"] for c in eval_clips],
        "adapter": {
            "method": "DoRA" if args.use_dora else "LoRA",
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "target_modules": args.target_modules,
            "target_linear_count": len(linear_names),
            "trainable_params": trainable,
            "total_params": total,
            "dtype": args.dtype,
            "epochs": args.epochs,
            "lr": args.lr,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": __import__("peft").__version__,
            "device": device,
        },
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(exist_ok=True)

    model.train()
    global_step = 0
    best: dict | None = None
    best_adapter = out_dir / "best_adapter"
    for epoch in range(1, args.epochs + 1):
        order = list(train_clips)
        random.Random(args.seed + epoch).shuffle(order)
        epoch_losses = []
        pending = 0
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        for rec in order:
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss, _ = forward_loss(rec)
            (scaler.scale(loss / args.grad_accum) if use_scaler else (loss / args.grad_accum)).backward()
            epoch_losses.append(float(loss.detach().float().cpu()))
            pending += 1
            if pending >= args.grad_accum:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                global_step += 1
        if pending:
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        train_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        val_loss = eval_mean_loss()
        val_wer = eval_wer() if args.select_by == "wer" else None
        errors, words = val_wer if val_wer is not None else (None, 0)
        improved = is_better_checkpoint(errors, words, val_loss, best, select_by=args.select_by)
        if improved:
            best = {"epoch": epoch, "errors": errors, "words": words, "val_loss": val_loss}
            if best_adapter.exists():
                shutil.rmtree(best_adapter)
            model.save_pretrained(best_adapter)
        sec = time.perf_counter() - t0
        rec_line = {
            "epoch": epoch,
            "step": global_step,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5) if val_loss is not None else None,
            "val_wer_pct": round(errors / words * 100.0, 2) if errors is not None and words else None,
            "val_errors": errors,
            "val_words": words,
            "best": improved,
            "sec": round(sec, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec_line) + "\n")
        ckpt = ckpt_root / f"epoch-{epoch}"
        model.save_pretrained(ckpt)
        print(f"[train] epoch {epoch}/{args.epochs} {rec_line}", flush=True)

    model.save_pretrained(out_dir / "adapter")
    if best is None:
        # No eval clips: select the final adapter as best.
        if best_adapter.exists():
            shutil.rmtree(best_adapter)
        shutil.copytree(out_dir / "adapter", best_adapter)
        best = {"epoch": args.epochs, "errors": None, "words": 0, "val_loss": None}
        provenance["select_strategy"] = "final epoch (no held-out eval clips)"
    elif args.select_by == "wer" and best.get("errors") is not None:
        provenance["select_strategy"] = "lowest held-out WER (ties: lower val_loss)"
    else:
        provenance["select_strategy"] = "lowest val_loss on held-out eval clips"
    provenance["best_epoch"] = best["epoch"]
    provenance["best_val_loss"] = round(best["val_loss"], 5) if best.get("val_loss") is not None else None
    provenance["best_val_errors"] = best.get("errors")
    provenance["best_val_words"] = best.get("words")
    provenance["final_step"] = global_step
    provenance["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(
        f"[train] saved adapter -> {out_dir / 'adapter'} | best_adapter -> epoch {best['epoch']} "
        f"(val_wer={best.get('errors')}/{best.get('words')}, val_loss={best.get('val_loss')})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
