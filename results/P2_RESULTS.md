# P2 — INT8 quantization benchmark (GPT-2 student, CPU inference)
Kaggle `adibakhan23/p1-adcft-ablation` · student trained with the ADCFT gate (percentile 50)
Eval: 80 held-out (event, relation) pairs · 4 CPU threads · median of 6 runs × 32 generated tokens

## Results

| variant | size | vs FP32 | tok/s | vs FP32 | held-out NLL | ROUGE-L |
|---|---|---|---|---|---|---|
| **FP32** | 497.8 MB | 1.00× | 33.1 | 1.00× | 3.347 | 0.1026 |
| **INT8, all Linear** (incl. `lm_head`) | 281.7 MB | 1.77× | 54.5 | **1.65×** | 8.193 (+144.9%) | 0.0774 (75.4%) |
| **INT8, `lm_head` excluded** | **243.1 MB** | **2.05×** | 39.8 | 1.20× | **3.436 (+2.7%)** | 0.0901 (**87.8%**) |

Model: 124.4 M parameters, 48 quantized Linear layers (12 blocks × 4).

## The finding

Quantizing GPT-2's output projection **both shrinks the model less and destroys its quality**:

- **Quality:** NLL 3.35 → 8.19 (worse than the *untrained* student at 5.01). Excluding `lm_head`
  keeps NLL within **2.7%** of FP32.
- **Size:** the all-Linear variant is *larger* (281.7 MB) than the lm_head-excluded one (243.1 MB).
  `lm_head` shares its weight tensor with the token embedding (`wte`). Quantizing it **breaks the tie**,
  so the 50257 × 768 matrix is stored twice — once as INT8, once as the FP32 embedding.
- **Speed:** the naive variant is faster (1.65× vs 1.20×) because the 768 × 50257 output matmul is the
  single largest op. That is the trade-off: quantizing it buys 45% more throughput and costs the model.

## Two engineering notes worth stating

1. **HuggingFace GPT-2 uses `Conv1D`, not `nn.Linear`.** `torch.ao.quantization.quantize_dynamic` matches on
   `nn.Linear` and would have silently skipped every attention and MLP layer, reporting a ~0% size reduction
   with no error. All 48 layers had to be converted to equivalent `nn.Linear` (weight transposed) first.
2. **Weight tying is invisible to the quantizer.** Nothing warns you that quantizing a tied module duplicates
   the tensor it was sharing. The size *increase* is the tell.

## Defensible claims

- ✅ "INT8 dynamic quantization: **2.05× smaller, 1.20× faster on CPU, 87.8% of ROUGE-L and NLL within 2.7%**."
- ✅ "Identified that quantizing the weight-tied output projection both breaks the embedding tie (inflating the
  model by 39 MB) and degrades held-out NLL by 145%; excluding it recovers quality at a larger size reduction."
- ❌ Do NOT quote the 1.65× speedup — it comes from the variant that destroys the model.
