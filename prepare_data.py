#!/usr/bin/env python3
"""
Download priyansh2308/statute-indian-gst-sft into /content/gst-cache/data,
inspect 5 rows, build deterministic stratified validation splits (seed=42),
and sanity-check the symmetric extraction.v2 -> eval.py schema adapter
against frozen 01-indian-gst-invoice-extractor/eval.py.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import hf_hub_download


def normalize_for_eval(doc: Any) -> Any:
    """
    Symmetric, deterministic adapter mapping statute-indian-gst-sft (extraction.v2)
    keys to the key aliases expected by frozen eval.py:
      - recipient -> buyer (so buyer GSTIN is scored)
      - lines -> line_items (so HSN/qty/rate/taxable_value F1 is scored)
      - totals.{taxable_total,cgst_total,sgst_total,igst_total} ->
        totals.{taxable_value,cgst,sgst,igst} (so GST math reconciliation is scored)
    Applied identically to both model predictions and ground-truth labels.
    Non-dict inputs (e.g. invalid JSON strings) are returned unchanged so eval.py
    scores them as JSON failures.
    """
    if not isinstance(doc, dict):
        return doc
    out = dict(doc)

    # 1. Buyer / recipient alias
    if "buyer" not in out and isinstance(out.get("recipient"), dict):
        out["buyer"] = out["recipient"]

    # 2. Line items alias
    if "line_items" not in out and "items" not in out and isinstance(out.get("lines"), list):
        out["line_items"] = out["lines"]

    # 3. Totals aliases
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


def get_assistant_json(row: Dict[str, Any]) -> Dict[str, Any]:
    for m in reversed(row["messages"]):
        if m["role"] == "assistant":
            return json.loads(m["content"])
    raise ValueError(f"No assistant message in row {row.get('id')}")


def stratified_sample(rows: List[Dict[str, Any]], n: int, seed: int = 42) -> List[Dict[str, Any]]:
    if n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        gt = get_assistant_json(r)
        doc_type = str(gt.get("doc_type") or "UNKNOWN")
        sup_state = str((gt.get("supplier") or {}).get("state_code") or "XX")
        buckets[f"{doc_type}|{sup_state}"].append(r)

    # Sort bucket keys for full determinism
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    # Proportional allocation with remainder distributed round-robin
    total = len(rows)
    selected: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    for k in keys:
        b = buckets[k]
        take = max(1, int(round(len(b) * n / total))) if len(b) >= total / n else 0
        take = min(take, len(b))
        selected.extend(b[:take])
        leftovers.extend(b[take:])

    rng.shuffle(leftovers)
    if len(selected) < n:
        selected.extend(leftovers[: n - len(selected)])
    elif len(selected) > n:
        rng.shuffle(selected)
        selected = selected[:n]

    # Sort back by id for reproducible ordering
    selected.sort(key=lambda r: r.get("id", ""))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/gst-cache"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = args.cache_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    repo_id = "priyansh2308/statute-indian-gst-sft"
    for fname in ("train.jsonl", "validation.jsonl"):
        dest = data_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[prepare_data] Cached: {dest} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        else:
            print(f"[prepare_data] Downloading {fname} from {repo_id}...", flush=True)
            downloaded = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=fname,
                local_dir=str(data_dir),
            )
            print(f"[prepare_data] Downloaded -> {downloaded}", flush=True)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "validation.jsonl")
    print(f"[prepare_data] Loaded train={len(train_rows)}, validation={len(val_rows)}", flush=True)

    # Inspect 5 rows
    print("\n=== SCHEMA INSPECTION (5 validation rows) ===", flush=True)
    for i, r in enumerate(val_rows[:5]):
        gt = get_assistant_json(r)
        sup_g = (gt.get("supplier") or {}).get("gstin")
        rec_g = (gt.get("recipient") or {}).get("gstin")
        n_lines = len(gt.get("lines") or [])
        tot = gt.get("totals") or {}
        print(
            f"  Row {i} | id={r['id']} | doc_type={gt.get('doc_type')} | "
            f"sup_gstin={sup_g} | rec_gstin={rec_g} | lines={n_lines} | "
            f"taxable={tot.get('taxable_total')} grand={tot.get('grand_total')}",
            flush=True,
        )

    doc_types = Counter(get_assistant_json(r).get("doc_type") for r in val_rows)
    print(f"[prepare_data] Validation doc_type distribution: {dict(doc_types)}", flush=True)

    # Create stratified subsets (100 and 200)
    for n in (100, 200):
        sub = stratified_sample(val_rows, n=n, seed=args.seed)
        sub_path = data_dir / f"val_{n}.jsonl"
        write_jsonl(sub_path, sub)
        sub_types = Counter(get_assistant_json(r).get("doc_type") for r in sub)
        print(f"[prepare_data] Saved {sub_path} ({len(sub)} rows, doc_types={dict(sub_types)})", flush=True)

    # Sanity-check frozen eval.py on GT vs GT (100 rows) using symmetric adapter
    sub100 = load_jsonl(data_dir / "val_100.jsonl")
    gt_adapted = [{"label": normalize_for_eval(get_assistant_json(r))} for r in sub100]
    pred_adapted = [{"prediction": normalize_for_eval(get_assistant_json(r))} for r in sub100]
    gt_tmp = data_dir / "sanity_gt_100.jsonl"
    pred_tmp = data_dir / "sanity_pred_100.jsonl"
    write_jsonl(gt_tmp, gt_adapted)
    write_jsonl(pred_tmp, pred_adapted)

    eval_script = Path("01-indian-gst-invoice-extractor/eval.py")
    if eval_script.exists():
        print("\n[prepare_data] Sanity-checking frozen eval.py (GT vs GT on val_100)...", flush=True)
        res = subprocess.run(
            [sys.executable, str(eval_script), "--predictions", str(pred_tmp), "--ground-truth", str(gt_tmp)],
            check=True,
            text=True,
            capture_output=True,
        )
        print(res.stdout, flush=True)


if __name__ == "__main__":
    main()
