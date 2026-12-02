---
base_model: LiquidAI/LFM3-1.7B
library_name: peft
license: cc-by-nc-4.0
datasets:
  - priyansh2308/statute-indian-gst-sft
language:
  - en
  - hi
tags:
  - lora
  - gguf
  - indian-gst
  - invoice-extraction
  - structured-output
  - json
  - finance
  - accounting
  - lfm3
  - llama.cpp
pipeline_tag: text-generation
---

# LFM3-1.7B Indian GST Invoice Extractor (LoRA + GGUF Q8_0 / Q4_K_M)

A fast, offline-ready fine-tune of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) that extracts noisy Indian GST invoices (English + Hindi/Hinglish OCR text) into strict, schema-valid, arithmetic-verified **`extraction.v2` JSON**.

Trained in 1 epoch on [`priyansh2308/statute-indian-gst-sft`](https://huggingface.co/datasets/priyansh2308/statute-indian-gst-sft) (3,939 training invoices) on a single NVIDIA L4 GPU, achieving **97.13 / 100 (BF16)**, **96.87 (`Q8_0`)**, and **96.65 (`Q4_K_M`)** across all **1,000 held-out validation invoices** — within **0.25–0.73 points** of the dataset's `97.38` ground-truth oracle ceiling, while **`Q4_K_M` runs offline on CPU in just 1.49 GB RAM at 24.4 tok/s**.

- **Recipes, frozen evaluator & hillclimb logs:** https://github.com/thelaggingway/lfm3-1.7b-indian-gst-invoice

---

## Full 1,000-Row Held-Out Validation Benchmark

Scored by the frozen, unmodified `eval.py` scorecard across all **1,000 held-out validation invoices** (`969 TAX_INVOICE`, `16 CREDIT_NOTE`, `15 BILL_OF_SUPPLY`):

| Variant | File Size | CPU Peak RSS (`-ngl 0`) | CPU Speed (`-ngl 0`) | Composite (1,000 rows) | % of Oracle | JSON Valid | GSTIN Acc | Line-Item F1 | GST Math (±₹0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `LiquidAI/LFM3-1.7B` (`val_100`) | 3.30 GB | ~4.5 GB | — | 19.97 | 20.5% | 28.0% | 26.00% | 15.50% | 10.0% |
| **BF16 Merged (`exp003-1ep`)** | 3.30 GB | ~4.5 GB | — | **97.13** | **99.74%** | **100.0%** | **96.50%** | **99.39%** | **92.2%** |
| **GGUF `Q8_0` (8-bit)** | **1.72 GB** | **2.17 GB** | **17.6 tok/s** | **96.87** | **99.48%** | **99.9%** | **96.30%** | **98.93%** | **92.0%** |
| **GGUF `Q4_K_M` (4-bit)** ★ | **1.02 GB** | **1.49 GB** | **24.4 tok/s** | **96.65** | **99.25%** | **99.7%** | **96.20%** | **98.55%** | **91.8%** |
| *Ground-Truth Oracle (GT vs GT)* | — | — | — | *97.38* | *100.00%* | *100.0%* | *96.55%* | *100.00%* | *92.5%* |

> **Recommended for 8 GB RAM VPS / office PCs:** Use **`Q4_K_M`** (`1.02 GB` disk, `1.49 GB` peak CPU RAM, `24.4 tok/s`, **96.65** score). Use **`Q8_0`** (`1.72 GB` disk, `2.17 GB` peak CPU RAM, **96.87** score) if ~2.2 GB RAM headroom is available.

---

## Quickstart: Offline CPU Inference (`llama.cpp`)

```bash
llama-server \
  -m lfm3-1.7b-indian-gst-invoice-Q4_K_M.gguf \
  -c 3072 --port 8080 -ngl 0
```

> **Important:** `LiquidAI/LFM3-1.7B` defaults to `enable_thinking=True` in its chat template. Always pass `enable_thinking=False` (or disable thinking in your prompt template) for direct JSON output.

---

## Training Configuration

- **Base model:** `LiquidAI/LFM3-1.7B` (BF16)
- **Method:** PEFT LoRA (`r=32`, `lora_alpha=64`, `lora_dropout=0.05`)
- **Target modules:** `q_proj, k_proj, v_proj, o_proj, gate_proj, w1, w2, w3, in_proj, out_proj` (32.9M trainable params, 1.87% of total)
- **Schedule:** 1 epoch (`247` optimizer steps, effective batch size 16 = `bs=2 × grad_accum=8`, cosine LR `3e-4`, 5% warmup, weight decay `0.01`, `-100` non-assistant loss masking)
- **Hardware:** 1× NVIDIA L4 24 GB (~56 min training, peak 11.30 GB VRAM)

---

## License & Commercial Use

Released under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** (**Non-Commercial**):

- **Allowed without permission:** Non-commercial research, benchmarking, personal projects, and educational use with attribution.
- **Commercial use requires written approval:** Any commercial deployment (SaaS, paid APIs, commercial accounting/ERP integrations, or internal commercial production use) requires prior written approval and a commercial license from [@thelaggingway](https://huggingface.co/thelaggingway). Open a Discussion on this repository to request commercial licensing.

Upstream base model (`LiquidAI/LFM3-1.7B`) remains subject to the LFM Open License v1.0; training dataset (`priyansh2308/statute-indian-gst-sft`) is Apache 2.0.
