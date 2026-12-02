#!/usr/bin/env python3
"""
Unified training & evaluation script for Project 01: Indian GST Invoice Extractor.

Supports:
  - Zero-shot baseline evaluation (--mode eval-only)
  - Fast BF16 LoRA / 4-bit QLoRA fine-tuning + evaluation (--mode train)
  - Evaluating a saved LoRA adapter on val_100 / val_200 / full val_1000 (--mode eval-only --adapter-path ...)

Guardrails:
  - Pre-renders all prompt/target strings in pure Python (no Apache Arrow schema padding bugs).
  - Masks all non-assistant tokens with -100 so loss is computed only on target JSON + EOS.
  - Evaluates via frozen 01-indian-gst-invoice-extractor/eval.py and emits HILLCLIMB_METRIC JSON.
  - Flushes progress logs frequently so remote runs stay visibly active.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def normalize_for_eval(doc: Any) -> Any:
    """
    Symmetric, deterministic adapter mapping statute-indian-gst-sft (extraction.v2)
    keys to the key aliases expected by frozen eval.py. Applied identically to
    predictions and ground truth; invalid JSON strings pass through unchanged.
    """
    if not isinstance(doc, dict):
        return doc
    out = dict(doc)
    if "buyer" not in out and isinstance(out.get("recipient"), dict):
        out["buyer"] = out["recipient"]
    if "line_items" not in out and "items" not in out and isinstance(out.get("lines"), list):
        out["line_items"] = out["lines"]
    if isinstance(out.get("totals"), dict):
        t = dict(out["totals"])
        if t.get("taxable_value") is None and t.get("taxable_total") is not None:
            t["taxable_value"] = t["taxable_total"]
        if t.get("cgst") is None and t.get("cgst_total") is not None:
            t["cgst"] = t["cgst_total"]
        if t.get("sgst") is None and t.get("sgst_total") is not None:
            t["sgst"] = t["sgst_total"]
        if t.get("igst") is None and t.get("igst_total") is not None:
            t["igst"] = t["igst_total"]
        out["totals"] = t
    return out


def safe_parse_json(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_prompt(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Render system+user prompt with generation prompt, disabling thinking if supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def get_eos_str(tokenizer: Any) -> str:
    return tokenizer.eos_token or "<|im_end|>"


def extract_messages(row: Dict[str, Any]) -> Tuple[List[Dict[str, str]], str]:
    """
    Normalize both dataset schemas into (prompt_messages, assistant_text):
      - validation.jsonl uses {"id", "messages": [system, user, assistant]}
      - train.jsonl uses {"id", "prompt", "completion"} where prompt = rules + "\n\nINVOICE TEXT:\n..."
    """
    if "messages" in row:
        msgs = row["messages"]
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        assistant_text = next(m["content"] for m in reversed(msgs) if m["role"] == "assistant")
        return prompt_msgs, assistant_text

    prompt = row["prompt"]
    completion = row["completion"]
    marker = "INVOICE TEXT:"
    idx = prompt.find(marker)
    if idx != -1:
        sys_text = prompt[:idx].strip()
        user_text = prompt[idx:].strip()
        prompt_msgs = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_text},
        ]
    else:
        prompt_msgs = [{"role": "user", "content": prompt.strip()}]
    return prompt_msgs, completion


class PreTokenizedSFTDataset(Dataset):
    """Pure-Python pre-rendered SFT dataset with exact -100 non-assistant masking."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, max_seq_len: int) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        eos_str = get_eos_str(tokenizer)
        truncated = 0
        for r in rows:
            prompt_msgs, assistant_text = extract_messages(r)

            prompt_str = render_prompt(tokenizer, prompt_msgs)
            answer_str = assistant_text + eos_str

            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer_str, add_special_tokens=False)["input_ids"]

            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids

            if len(input_ids) > max_seq_len:
                input_ids = input_ids[:max_seq_len]
                labels = labels[:max_seq_len]
                truncated += 1

            # Ensure at least some supervised tokens exist
            if any(x != -100 for x in labels):
                self.samples.append((input_ids, labels))

        avg_len = sum(len(x[0]) for x in self.samples) / max(1, len(self.samples))
        max_len = max((len(x[0]) for x in self.samples), default=0)
        print(
            f"[dataset] Prepared {len(self.samples)} samples | avg_len={avg_len:.0f} | "
            f"max_len={max_len} | truncated={truncated}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        # Pad to multiple of 8 for tensor core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attention_mask, labels = [], [], []
        for ids, lbls in batch:
            pad_n = max_len - len(ids)
            input_ids.append(ids + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbls + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def load_model_and_tokenizer(
    model_name: str,
    qlora: bool = False,
    adapter_path: Optional[Path] = None,
):
    print(f"[model] Loading tokenizer & model: {model_name} (qlora={qlora})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if adapter_path is not None:
        from peft import PeftModel

        print(f"[model] Loading LoRA adapter from {adapter_path}", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_path))

    return model, tokenizer


def run_training(
    model: Any,
    tokenizer: Any,
    train_rows: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> float:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.config.use_cache = False

    target_modules: Any
    if args.target_modules == "all-linear":
        target_modules = "all-linear"
    else:
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if args.train_n > 0 and args.train_n < len(train_rows):
        rng = random.Random(args.seed)
        train_rows = list(train_rows)
        rng.shuffle(train_rows)
        train_rows = train_rows[: args.train_n]

    ds = PreTokenizedSFTDataset(train_rows, tokenizer, max_seq_len=args.max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else int(math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"[train] Starting LoRA SFT: samples={len(ds)}, bs={args.batch_size}, "
        f"grad_accum={args.grad_accum} (eff_bs={args.batch_size * args.grad_accum}), "
        f"total_steps={total_steps}, warmup={warmup_steps}, lr={args.lr}, r={args.lora_r}",
        flush=True,
    )

    model.train()
    device = next(model.parameters()).device
    t0 = time.monotonic()
    opt_step = 0
    running_loss = 0.0
    micro_in_log = 0
    optimizer.zero_grad(set_to_none=True)

    epoch = 0
    while opt_step < total_steps:
        epoch += 1
        for micro_idx, batch in enumerate(loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum
            micro_in_log += 1

            if micro_idx % args.grad_accum == 0 or micro_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_steps:
                    elapsed = time.monotonic() - t0
                    sec_per_step = elapsed / opt_step
                    eta = sec_per_step * (total_steps - opt_step)
                    avg_loss = running_loss / max(1, micro_in_log)
                    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[train] step {opt_step}/{total_steps} (ep {epoch}) | "
                        f"loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
                        f"vram={vram_gb:.2f}GB | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    micro_in_log = 0

                if opt_step >= total_steps:
                    break

    train_time_s = time.monotonic() - t0
    ckpt_dir = args.cache_dir / "checkpoints" / args.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    print(f"[train] Finished in {train_time_s:.1f}s. Saved adapter -> {ckpt_dir}", flush=True)
    return model, train_time_s


@torch.inference_mode()
def run_batched_inference(
    model: Any,
    tokenizer: Any,
    val_rows: List[Dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
) -> Tuple[List[str], float]:
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    prompts: List[Tuple[int, str]] = []
    for i, r in enumerate(val_rows):
        prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
        prompts.append((i, render_prompt(tokenizer, prompt_msgs)))

    # Sort by char length to minimize padding waste during batched generation
    prompts_sorted = sorted(prompts, key=lambda x: len(x[1]))

    preds_by_idx: List[Optional[str]] = [None] * len(val_rows)
    device = next(model.parameters()).device
    t0 = time.monotonic()
    n_total = len(prompts_sorted)
    done = 0

    for start in range(0, n_total, batch_size):
        chunk = prompts_sorted[start : start + batch_size]
        idxs = [c[0] for c in chunk]
        texts = [c[1] for c in chunk]

        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = gen[:, prompt_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for idx, text in zip(idxs, decoded):
            preds_by_idx[idx] = text.strip()

        done += len(chunk)
        elapsed = time.monotonic() - t0
        rate = done / max(elapsed, 1e-6)
        eta = (n_total - done) / max(rate, 1e-6)
        vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"[eval] generated {done}/{n_total} ({100*done/n_total:.0f}%) | "
            f"{rate:.2f} rows/s | vram={vram_gb:.2f}GB | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
            flush=True,
        )

    eval_time_s = time.monotonic() - t0
    return [p or "" for p in preds_by_idx], eval_time_s


def score_with_frozen_eval(
    preds_raw: List[str],
    val_rows: List[Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "preds_raw.jsonl"
    pred_eval_path = out_dir / "preds_eval.jsonl"
    gt_eval_path = out_dir / "gt_eval.jsonl"
    metrics_path = out_dir / "metrics.json"

    raw_records = []
    pred_eval_records = []
    gt_eval_records = []

    for r, raw_pred in zip(val_rows, preds_raw):
        gt_str = next(m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant")
        gt_doc = json.loads(gt_str)
        raw_records.append({"id": r.get("id"), "raw_prediction": raw_pred})

        parsed_pred = safe_parse_json(raw_pred)
        if parsed_pred is not None:
            pred_eval_records.append({"prediction": normalize_for_eval(parsed_pred)})
        else:
            pred_eval_records.append({"prediction": raw_pred})

        gt_eval_records.append({"label": normalize_for_eval(gt_doc)})

    write_jsonl(raw_path, raw_records)
    write_jsonl(pred_eval_path, pred_eval_records)
    write_jsonl(gt_eval_path, gt_eval_records)

    eval_script = Path("01-indian-gst-invoice-extractor/eval.py")
    res = subprocess.run(
        [
            sys.executable,
            str(eval_script),
            "--predictions",
            str(pred_eval_path),
            "--ground-truth",
            str(gt_eval_path),
            "--out",
            str(metrics_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    print("[eval.py stdout]\n" + res.stdout, flush=True)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eval-only", "train"], required=True)
    parser.add_argument("--model", type=str, default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/gst-cache"))
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--val-n", type=int, default=100)
    parser.add_argument("--train-n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # LoRA / training hyperparameters
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,w1,w2,w3,in_proj,out_proj",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2560)
    parser.add_argument("--log-every", type=int, default=10)

    # Inference hyperparameters
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[gpu] {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)

    data_dir = args.cache_dir / "data"
    val_file = data_dir / (f"val_{args.val_n}.jsonl" if args.val_n in (100, 200) else "validation.jsonl")
    if not val_file.exists():
        raise FileNotFoundError(f"Validation file not found: {val_file}. Run prepare_data.py first.")
    val_rows = load_jsonl(val_file)
    if args.val_n > 0 and args.val_n < len(val_rows):
        val_rows = val_rows[: args.val_n]

    model, tokenizer = load_model_and_tokenizer(
        args.model,
        qlora=args.qlora,
        adapter_path=args.adapter_path,
    )

    train_time_s = 0.0
    if args.mode == "train":
        train_rows = load_jsonl(data_dir / "train.jsonl")
        model, train_time_s = run_training(model, tokenizer, train_rows, args)
        gc.collect()
        torch.cuda.empty_cache()

    preds_raw, eval_time_s = run_batched_inference(
        model,
        tokenizer,
        val_rows,
        batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
    )

    run_out_dir = args.cache_dir / "outputs" / args.run_id
    metrics = score_with_frozen_eval(preds_raw, val_rows, run_out_dir)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    payload = {
        **metrics,
        "peak_vram_gb": peak_vram_gb,
        "train_time_s": round(train_time_s, 1),
        "eval_time_s": round(eval_time_s, 1),
        "model": args.model,
        "run_id": args.run_id,
    }
    (run_out_dir / "full_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"HILLCLIMB_METRIC: {json.dumps(payload)}", flush=True)


if __name__ == "__main__":
    main()
