#!/usr/bin/env python3
"""
Merge LiquidAI/LFM3-1.7B + LoRA adapter, export GGUF (F16 -> Q8_0 & Q4_K_M)
via llama.cpp, and benchmark both quantized variants against frozen eval.py
(plus measure exact file size, CPU-only RSS RAM, and tokens/sec).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def normalize_for_eval(doc: Any) -> Any:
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


def merge_adapter(base_model: str, adapter_dir: Path, merged_dir: Path) -> None:
    if (merged_dir / "config.json").exists():
        print(f"[merge] Already merged at {merged_dir}", flush=True)
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[merge] Loading {base_model} + {adapter_dir}...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    print(f"[merge] Saved merged BF16 model -> {merged_dir}", flush=True)


def wait_for_server(url: str, timeout_s: int = 120) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"llama-server did not become healthy at {url} within {timeout_s}s")


def query_completion(url: str, prompt: str, max_tokens: int) -> Tuple[str, float, int]:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "stop": ["<|im_end|>"],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    content = data.get("content", "").strip()
    n_tok = int(data.get("tokens_predicted", 0))
    return content, dt, n_tok


def eval_gguf(
    gguf_path: Path,
    llama_server_bin: Path,
    tokenizer_dir: Path,
    val_rows: List[Dict[str, Any]],
    out_dir: Path,
    parallel: int = 8,
    max_tokens: int = 1536,
    port: int = 8089,
    cpu_bench_n: int = 5,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    prompts = []
    for r in val_rows:
        prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
        p = tok.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(p)

    # 1. GPU-accelerated full eval via llama-server
    url = f"http://127.0.0.1:{port}"
    srv_cmd = [
        str(llama_server_bin),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(3072 * parallel),
        "-np", str(parallel),
        "-ngl", "99",
    ]
    print(f"[gguf-eval] Starting llama-server for {gguf_path.name} (np={parallel})...", flush=True)
    srv = subprocess.Popen(srv_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server(url, timeout_s=120)
        preds = [""] * len(prompts)
        t0 = time.monotonic()
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as ex:
            futs = {ex.submit(query_completion, url, p, max_tokens): i for i, p in enumerate(prompts)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                content, _, _ = fut.result()
                preds[idx] = content
                done += 1
                if done % 50 == 0 or done == len(prompts):
                    el = time.monotonic() - t0
                    print(
                        f"[gguf-eval:{gguf_path.name}] {done}/{len(prompts)} "
                        f"({done/max(el,1e-6):.2f} rows/s, elapsed={el:.1f}s)",
                        flush=True,
                    )
        eval_time_s = time.monotonic() - t0
    finally:
        srv.terminate()
        srv.wait(timeout=15)

    # 2. CPU-only RSS & speed measurement (-ngl 0, single slot, 5 invoices)
    cpu_port = port + 1
    cpu_url = f"http://127.0.0.1:{cpu_port}"
    cpu_cmd = [
        str(llama_server_bin),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(cpu_port),
        "-c", "3072",
        "-np", "1",
        "-ngl", "0",
    ]
    cpu_srv = subprocess.Popen(cpu_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cpu_tok_s = 0.0
    cpu_rss_gb = 0.0
    try:
        wait_for_server(cpu_url, timeout_s=120)
        tot_tok = 0
        tot_s = 0.0
        for p in prompts[:cpu_bench_n]:
            _, dt, n_tok = query_completion(cpu_url, p, max_tokens)
            tot_tok += n_tok
            tot_s += dt
            # Read VmHWM (peak RSS) from /proc/<pid>/status
            try:
                st = Path(f"/proc/{cpu_srv.pid}/status").read_text()
                m = re.search(r"VmHWM:\s+(\d+)\s+kB", st)
                if m:
                    cpu_rss_gb = max(cpu_rss_gb, int(m.group(1)) / (1024 * 1024))
            except Exception:
                pass
        cpu_tok_s = tot_tok / max(tot_s, 1e-6)
        print(
            f"[cpu-bench:{gguf_path.name}] cpu_tok_s={cpu_tok_s:.1f} tok/s | "
            f"peak_cpu_rss={cpu_rss_gb:.2f} GB",
            flush=True,
        )
    finally:
        cpu_srv.terminate()
        cpu_srv.wait(timeout=15)

    # 3. Score with frozen eval.py
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_eval_path = out_dir / "preds_eval.jsonl"
    gt_eval_path = out_dir / "gt_eval.jsonl"
    metrics_path = out_dir / "metrics.json"

    pred_records, gt_records = [], []
    for r, raw_pred in zip(val_rows, preds):
        gt_str = next(m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant")
        gt_doc = json.loads(gt_str)
        parsed = safe_parse_json(raw_pred)
        pred_records.append({"prediction": normalize_for_eval(parsed) if parsed is not None else raw_pred})
        gt_records.append({"label": normalize_for_eval(gt_doc)})

    write_jsonl(pred_eval_path, pred_records)
    write_jsonl(gt_eval_path, gt_records)

    res = subprocess.run(
        [
            sys.executable,
            "01-indian-gst-invoice-extractor/eval.py",
            "--predictions", str(pred_eval_path),
            "--ground-truth", str(gt_eval_path),
            "--out", str(metrics_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    print(f"[eval.py:{gguf_path.name}]\n{res.stdout}", flush=True)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(
        {
            "file_size_gb": round(gguf_path.stat().st_size / (1024**3), 2),
            "cpu_peak_rss_gb": round(cpu_rss_gb, 2),
            "cpu_tok_per_s": round(cpu_tok_s, 1),
            "eval_time_s": round(eval_time_s, 1),
            "gguf_file": gguf_path.name,
        }
    )
    (out_dir / "full_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"HILLCLIMB_METRIC: {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/gst-cache"))
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/gst-cache/llama.cpp"))
    parser.add_argument("--quant", choices=["Q8_0", "Q4_K_M"], required=True)
    parser.add_argument("--val-n", type=int, default=1000)
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()

    merged_dir = args.cache_dir / "merged-bf16"
    gguf_dir = args.cache_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    merge_adapter(args.base_model, args.adapter_dir, merged_dir)

    f16_gguf = gguf_dir / "lfm3-1.7b-indian-gst-invoice-BF16.gguf"
    if not f16_gguf.exists():
        print("[gguf] Converting merged HF model -> BF16 GGUF...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile", str(f16_gguf),
                "--outtype", "bf16",
            ],
            check=True,
        )

    quant_gguf = gguf_dir / f"lfm3-1.7b-indian-gst-invoice-{args.quant}.gguf"
    quant_bin = args.llama_cpp_dir / "build/bin/llama-quantize"
    if not quant_gguf.exists():
        print(f"[gguf] Quantizing BF16 -> {args.quant}...", flush=True)
        subprocess.run(
            [str(quant_bin), str(f16_gguf), str(quant_gguf), args.quant],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    val_file = args.cache_dir / "data" / (f"val_{args.val_n}.jsonl" if args.val_n in (100, 200) else "validation.jsonl")
    val_rows = load_jsonl(val_file)[: args.val_n]

    eval_gguf(
        gguf_path=quant_gguf,
        llama_server_bin=args.llama_cpp_dir / "build/bin/llama-server",
        tokenizer_dir=merged_dir,
        val_rows=val_rows,
        out_dir=args.cache_dir / "outputs" / f"gguf-{args.quant.lower()}-val{args.val_n}",
        parallel=args.parallel,
    )


if __name__ == "__main__":
    main()
