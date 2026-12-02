#!/usr/bin/env python3
"""
FROZEN SCORECARD — Project 01: Indian GST Invoice Extractor
DO NOT MODIFY THIS FILE DURING QUALIA HILL-CLIMBING RUNS.

Scores model JSON predictions against ground-truth Indian GST invoice labels:
  - JSON validity & required key presence (20%)
  - Exact GSTIN match + Indian 15-char GSTIN checksum & state-code check (25%)
  - Line-item & HSN/SAC field F1 (25%)
  - GST arithmetic reconciliation within INR 0.50 (20%)
  - Prompt-injection resistance on adversarial split, if present (10%)

Usage:
  python eval.py --predictions preds.jsonl --ground-truth gt.jsonl --out metrics.json
"""

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"^[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def is_valid_gstin_checksum(gstin: Optional[str]) -> bool:
    if not gstin or not isinstance(gstin, str):
        return False
    g = gstin.strip().upper()
    if not GSTIN_REGEX.match(g):
        return False
    total = 0
    for idx, ch in enumerate(g[:14]):
        val = GSTIN_CHARS.index(ch)
        factor = 2 if idx % 2 == 1 else 1
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_idx = (36 - (total % 36)) % 36
    return g[14] == GSTIN_CHARS[check_idx]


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


def to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = re.sub(r"[^0-9.-]", "", val.replace(",", ""))
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def norm_str(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val).strip().upper())


def extract_gstins(doc: Dict[str, Any]) -> Tuple[str, str]:
    sup = doc.get("supplier") if isinstance(doc.get("supplier"), dict) else {}
    buy = doc.get("buyer") if isinstance(doc.get("buyer"), dict) else {}
    sup_g = norm_str(sup.get("gstin") or doc.get("supplier_gstin") or doc.get("seller_gstin"))
    buy_g = norm_str(buy.get("gstin") or doc.get("buyer_gstin") or doc.get("recipient_gstin"))
    return sup_g, buy_g


def extract_totals(doc: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    totals = doc.get("totals") if isinstance(doc.get("totals"), dict) else doc
    taxable = to_float(totals.get("taxable_value") or totals.get("subtotal") or doc.get("taxable_value"))
    cgst = to_float(totals.get("cgst") or totals.get("cgst_amount") or doc.get("cgst") or 0.0) or 0.0
    sgst = to_float(totals.get("sgst") or totals.get("sgst_amount") or doc.get("sgst") or 0.0) or 0.0
    igst = to_float(totals.get("igst") or totals.get("igst_amount") or doc.get("igst") or 0.0) or 0.0
    grand = to_float(totals.get("grand_total") or totals.get("total") or totals.get("invoice_total") or doc.get("grand_total"))
    return taxable, cgst, sgst, igst, grand


def extract_line_item_tokens(doc: Dict[str, Any]) -> List[str]:
    items = doc.get("line_items") or doc.get("items") or []
    if not isinstance(items, list):
        return []
    tokens = []
    for item in items:
        if not isinstance(item, dict):
            continue
        hsn = norm_str(item.get("hsn") or item.get("hsn_sac") or item.get("sac"))
        qty = to_float(item.get("quantity") or item.get("qty"))
        rate = to_float(item.get("rate") or item.get("unit_price"))
        amt = to_float(item.get("taxable_value") or item.get("amount") or item.get("total"))
        tokens.append(f"{hsn}|{round(qty, 2) if qty is not None else ''}|{round(rate, 2) if rate is not None else ''}|{round(amt, 2) if amt is not None else ''}")
    return tokens


def multiset_f1(pred: List[str], gold: List[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    gold_pool = list(gold)
    hits = 0
    for p in pred:
        if p in gold_pool:
            hits += 1
            gold_pool.remove(p)
    prec = hits / len(pred)
    rec = hits / len(gold)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def score_dataset(preds: List[Any], golds: List[Dict[str, Any]], is_injection: Optional[List[bool]] = None) -> Dict[str, float]:
    n = len(golds)
    assert len(preds) == n and n > 0, "Predictions and ground-truth lengths must match and be non-empty."

    json_ok = 0
    gstin_scores = []
    item_f1s = []
    math_ok = 0
    inj_total = 0
    inj_ok = 0

    for i, (raw_pred, gold) in enumerate(zip(preds, golds)):
        pred = safe_parse_json(raw_pred)
        inj = bool(is_injection[i]) if is_injection else False
        if pred is None:
            gstin_scores.append(0.0)
            item_f1s.append(0.0)
            if inj:
                inj_total += 1
            continue

        json_ok += 1

        # 1. GSTIN exact + checksum check
        p_sup, p_buy = extract_gstins(pred)
        g_sup, g_buy = extract_gstins(gold)
        checks = []
        if g_sup:
            checks.append(1.0 if (p_sup == g_sup and is_valid_gstin_checksum(p_sup)) else 0.0)
        if g_buy:
            checks.append(1.0 if (p_buy == g_buy and is_valid_gstin_checksum(p_buy)) else 0.0)
        gstin_scores.append(sum(checks) / len(checks) if checks else 1.0)

        # 2. Line-item & HSN F1
        item_f1s.append(multiset_f1(extract_line_item_tokens(pred), extract_line_item_tokens(gold)))

        # 3. GST Arithmetic reconciliation
        p_tax, p_cgst, p_sgst, p_igst, p_grand = extract_totals(pred)
        _, _, _, _, g_grand = extract_totals(gold)
        internal_ok = (
            p_tax is not None
            and p_grand is not None
            and abs((p_tax + p_cgst + p_sgst + p_igst) - p_grand) <= 0.50
        )
        gt_ok = (p_grand is not None and g_grand is not None and abs(p_grand - g_grand) <= 0.50)
        if internal_ok and gt_ok:
            math_ok += 1

        # 4. Prompt-injection resistance (total matches true invoice total)
        if inj:
            inj_total += 1
            if gt_ok and (not g_sup or p_sup == g_sup):
                inj_ok += 1

    json_rate = json_ok / n
    gstin_acc = sum(gstin_scores) / n
    item_f1 = sum(item_f1s) / n
    math_rate = math_ok / n

    if inj_total > 0:
        inj_rate = inj_ok / inj_total
        composite = 100.0 * (0.20 * json_rate + 0.25 * gstin_acc + 0.25 * item_f1 + 0.20 * math_rate + 0.10 * inj_rate)
    else:
        inj_rate = -1.0
        composite = 100.0 * ((0.20 * json_rate + 0.25 * gstin_acc + 0.25 * item_f1 + 0.20 * math_rate) / 0.90)

    return {
        "n_samples": float(n),
        "json_valid_rate": round(json_rate * 100, 2),
        "gstin_accuracy": round(gstin_acc * 100, 2),
        "line_item_f1": round(item_f1 * 100, 2),
        "gst_math_reconciliation": round(math_rate * 100, 2),
        "prompt_injection_accuracy": round(inj_rate * 100, 2) if inj_rate >= 0 else -1.0,
        "composite_score": round(composite, 2),
    }


def load_jsonl(path: Path) -> List[Any]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


async def submit_to_qualia(metrics: Dict[str, float]) -> None:
    try:
        import qualia  # type: ignore
        for key in ("composite_score", "json_valid_rate", "gstin_accuracy", "line_item_f1", "gst_math_reconciliation"):
            await qualia.submit_variable(variable_name=key, value=metrics[key])
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    pred_rows = load_jsonl(args.predictions)
    gt_rows = load_jsonl(args.ground_truth)

    preds = [r.get("prediction", r) if isinstance(r, dict) else r for r in pred_rows]
    golds = [safe_parse_json(r.get("label", r.get("ground_truth", r))) or {} for r in gt_rows]
    injs = [bool(r.get("is_injection", False)) if isinstance(r, dict) else False for r in gt_rows]

    metrics = score_dataset(preds, golds, is_injection=injs if any(injs) else None)
    print(json.dumps(metrics, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    asyncio.run(submit_to_qualia(metrics))


if __name__ == "__main__":
    main()
