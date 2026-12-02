# Hillclimb Leaderboard (`composite_score`, maximize)

- **Frozen evaluator:** `01-indian-gst-invoice-extractor/eval.py` (`1ab77fc56fbd...`)
- **Default host:** `colab-l4`
- **Total runs:** 10 (7 ok, 3 failed)

| Rank | ID | Gate | composite_score | Delta vs Base | Duration | Host | Git | Hypothesis |
|---:|---|---|---:|---:|---:|---|---|---|
| 1 | `ship-exp003-val1000` ★ | ship | 97.13 | +77.16 | 2062.5s | `colab-l4` | `2607fd0` | Full 1,000-row held-out validation ship-gate eval of exp003-1ep (1-epoch BF16 LoRA r=32 on LiquidAI/LFM3-1.7B) |
| 2 | `exp003-1ep` | trial | 96.89 | +76.92 | 3723.0s | `colab-l4` | `2607fd0` | Full 1-epoch (246 steps, all 3,939 rows) BF16 LoRA r=32 alpha=64 lr=3e-4 on LiquidAI/LFM3-1.7B, eval on val_100 |
| 3 | `gguf-q4_k_m-val1000` | ship | 96.65 | +76.68 | 1803.6s | `colab-l4` | `2607fd0` | GGUF Q4_K_M (4-bit) merged LFM3-1.7B exp003-1ep full 1,000-row validation + CPU RSS/speed |
| 4 | `ship-exp002-val200` | ship | 94.14 | +74.17 | 533.7s | `colab-l4` | `2607fd0` | Ship-gate evaluation of winning exp002 adapter on 200 stratified validation rows (seed 42, max_new_tokens=1536) |
| 5 | `exp002` | trial | 93.36 | +73.39 | 930.3s | `colab-l4` | `2607fd0` | BF16 LoRA r=32 alpha=64 lr=3e-4 (45 steps, eff_bs=16) + max_new_tokens=1536 to eliminate 24% truncation failures on LiquidAI/LFM3-1.7B |
| 6 | `exp001-bf16` | trial | 70.33 | +50.36 | 930.8s | `colab-l4` | `2607fd0` | BF16 LoRA r=16 lr=2e-4 (45 steps, bs=2 grad_accum=8, -100 assistant masking) on LiquidAI/LFM3-1.7B |
| 7 | `baseline` | trial | 19.97 | +0 | 357.6s | `colab-l4` | `2607fd0` | Zero-shot baseline of LiquidAI/LFM3-1.7B on 100 stratified validation rows (seed 42) |

## Failed / Non-Scored Runs
- `exp001` (trial, `exit_1`): BF16 LoRA r=16 lr=2e-4 (100 steps, eff_bs=16, -100 assistant masking) on LiquidAI/LFM3-1.7B — see `.hillclimb/logs/exp001.log`
- `exp001-lora` (trial, `exit_1`): BF16 LoRA r=16 lr=2e-4 (100 steps, eff_bs=16, -100 assistant masking) on LiquidAI/LFM3-1.7B — see `.hillclimb/logs/exp001-lora.log`
- `exp001-v2` (trial, `exit_1`): BF16 LoRA r=16 lr=2e-4 (150 steps, eff_bs=16, -100 assistant masking) on LiquidAI/LFM3-1.7B — see `.hillclimb/logs/exp001-v2.log`
