# Project 01 — Indian GST Invoice Extractor (`colab-hillclimb` Campaign)

End-to-end **Colab-first autoresearch** (`colab-autoresearch` + `hillclimb`) on a single Google Colab **NVIDIA L4 (24 GB)** GPU using frozen evaluator `01-indian-gst-invoice-extractor/eval.py` (`sha256: 1ab77fc56fbd...`, verified before every run).

---

## Final Headline Comparison (Full 1,000-Row Held-Out Validation Set)

A single 1-epoch BF16 LoRA fine-tune (`r=32`, `alpha=64`, `lr=3e-4`, 247 steps across all 3,939 training invoices) of **`LiquidAI/LFM3-1.7B`**, benchmarked in **BF16**, **GGUF `Q8_0`**, and **GGUF `Q4_K_M`** across all **1,000 held-out validation invoices** (`969 TAX_INVOICE`, `16 CREDIT_NOTE`, `15 BILL_OF_SUPPLY`):

| Variant | File Size | CPU Peak RSS (`-ngl 0`) | CPU Speed (`-ngl 0`) | Composite (1,000 rows) | % of Oracle | JSON Valid | GSTIN Acc | Line-Item F1 | GST Math (±₹0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `LFM3-1.7B` (`val_100`) | 3.30 GB | ~4.5 GB | — | 19.97 | 20.5% | 28.0% | 26.00% | 15.50% | 10.0% |
| **BF16 Merged (`exp003-1ep`)** | 3.30 GB | ~4.5 GB | — | **97.13** | **99.74%** | **100.0%** | **96.50%** | **99.39%** | **92.2%** |
| **GGUF `Q8_0` (8-bit)** | **1.72 GB** | **2.17 GB** | **17.6 tok/s** | **96.87** | **99.48%** | **99.9%** | **96.30%** | **98.93%** | **92.0%** |
| **GGUF `Q4_K_M` (4-bit)** ★ | **1.02 GB** | **1.49 GB** | **24.4 tok/s** | **96.65** | **99.25%** | **99.7%** | **96.20%** | **98.55%** | **91.8%** |
| *Ground-Truth Oracle (GT vs GT)* | — | — | — | *97.38* | *100.00%* | *100.0%* | *96.55%* | *100.00%* | *92.5%* |

> **Deployment takeaway for 8 GB RAM VPS / office PCs:** **`Q4_K_M` (1.02 GB, 1.49 GB peak CPU RSS, 24.4 tok/s)** delivers **96.65 / 97.38 oracle (99.25%)** — losing only **0.48 points** vs BF16 while staying comfortably under a 2 GB RAM cap! **`Q8_0` (1.72 GB, 2.17 GB RSS)** recovers another +0.22 points (`96.87`) if slightly more RAM is available.

---

## Full Hillclimb Trajectory

| Run ID | Gate | Split | Composite | Delta vs Base | JSON Valid | GSTIN Acc | Line-Item F1 | GST Math | Hypothesis / Config |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ship-exp003-val1000` ★ | `ship` | 1,000 | **97.13** | +77.16 | 100.0% | 96.50% | 99.39% | 92.2% | Full 1-epoch BF16 LoRA (`r=32, lr=3e-4`, 247 steps) |
| `gguf-q8_0-val1000` | `ship` | 1,000 | **96.87** | +76.90 | 99.9% | 96.30% | 98.93% | 92.0% | Merged `exp003-1ep` quantized to GGUF `Q8_0` (1.72 GB, 2.17 GB CPU RSS) |
| `gguf-q4_k_m-val1000` | `ship` | 1,000 | **96.65** | +76.68 | 99.7% | 96.20% | 98.55% | 91.8% | Merged `exp003-1ep` quantized to GGUF `Q4_K_M` (1.02 GB, 1.49 GB CPU RSS) |
| `exp003-1ep` | `trial` | 100 | **96.89** | +76.92 | 100.0% | 96.00% | 100.00% | 91.0% | 1-epoch BF16 LoRA evaluated on `val_100` |
| `ship-exp002-val200` | `ship` | 200 | **94.14** | +74.17 | 99.0% | 95.00% | 95.10% | 87.0% | 45-step `r=32` LoRA evaluated on `val_200` |
| `exp002` | `trial` | 100 | **93.36** | +73.39 | 99.0% | 95.00% | 94.69% | 84.0% | 45-step `r=32, lr=3e-4` + `max_new_tokens=1536` |
| `exp001-bf16` | `trial` | 100 | **70.33** | +50.36 | 76.0% | 73.00% | 69.00% | 63.0% | 45-step `r=16, lr=2e-4` (`max_new_tokens=750` caused 24/24 truncations) |
| `baseline` | `trial` | 100 | **19.97** | +0.00 | 28.0% | 26.00% | 15.50% | 10.0% | Zero-shot `LiquidAI/LFM3-1.7B` (`enable_thinking=False`) |

---

## License

Released under **CC BY-NC 4.0** (Non-Commercial). Commercial use requires written approval from [@thelaggingway](https://huggingface.co/thelaggingway).
