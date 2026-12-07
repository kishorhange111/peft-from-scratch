# peft-from-scratch

Parameter-efficient fine-tuning from scratch: LoRA, rsLoRA, LoRA+, DoRA, PiSSA and VeRA with exact merges, compared with full fine-tuning on GSM8K.

## Results

Qwen2.5-0.5B (the base model) is fine-tuned on GSM8K with every method under the same
budget: 600 steps of 16 examples, a cosine schedule, and the same data order. The
adapters wrap all seven projections in each block and are merged into the weights after
training. Greedy accuracy is then measured with vLLM on all 1,319 test problems. The
run used one L4 on Colab. Each arm's config, result and training log is in
[`results/qwen0.5b/`](results/qwen0.5b).

| arm | trainable params | lr | GSM8K accuracy | train time | peak memory | final loss |
|---|---|---|---|---|---|---|
| `base` — Qwen2.5-0.5B, no training | — | — | **23.1%** | — | — | — |
| `full` — full fine-tuning | 494.0M (100.00%) | 1e-05 | **37.0%** | 9.1 min | 15.9 GB | 0.330 |
| `lora_r16` — LoRA r=16 | 8.8M (1.75%) | 0.0002 | **36.5%** | 7.6 min | 7.5 GB | 0.411 |
| `lora_r256` — LoRA r=256 | 140.8M (22.18%) | 0.0002 | **36.4%** | 8.0 min | 10.1 GB | 0.416 |
| `rslora_r256` — rsLoRA r=256 | 140.8M (22.18%) | 0.0002 | **34.2%** | 8.0 min | 10.1 GB | 0.343 |
| `loraplus_r16` — LoRA+ r=16 (λ=16) | 8.8M (1.75%) | 0.0002 | **31.7%** | 7.5 min | 7.5 GB | 0.398 |
| `dora_r16` — DoRA r=16 | 9.1M (1.81%) | 0.0002 | **35.9%** | 10.5 min | 8.6 GB | 0.408 |
| `pissa_r16` — PiSSA r=16 | 8.8M (1.75%) | 2e-05 | **37.2%** | 7.6 min | 7.6 GB | 0.465 |
| `vera_r256` — VeRA r=256 | 347k (0.070%) | 0.004 | **36.8%** | 8.1 min | 8.4 GB | 0.525 |

**What this shows**

- **Every method lands within about a point of full fine-tuning (37.0%).** With 1,319
  problems the standard error is about 1.3 points, so LoRA (36.5%), DoRA (35.9%),
  PiSSA (37.2%) and VeRA (36.8%) are statistically indistinguishable from it.
  Fine-tuning mostly teaches the answer format: answers shrink from 342 tokens to about
  100, and accuracy rises from 23.1% to about 37% for every method.
- **VeRA matches LoRA with 25× fewer trainable parameters** (347k against 8.8M), because
  it trains only per-layer scaling vectors over frozen random projections. It needs a
  20× higher learning rate (4e-3).
- **Rank does not help here.** LoRA at r = 256 (141M parameters) scores the same as
  r = 16, and needs 2.6 GB more memory.
- **Lower training loss does not mean better accuracy.** rsLoRA r = 256 and LoRA+ reach
  lower training loss than plain LoRA (0.343 and 0.398 against 0.411) but score worse
  (34.2% and 31.7%). Both effectively raise the step size: rsLoRA scales the update by
  α/√r instead of α/r, and LoRA+ trains B 16× faster. The model then fits the training
  solutions more tightly without generalizing better. Both would need their own
  learning-rate sweep, which this single-seed run does not do.
- **Memory is where PEFT pays off.** Full fine-tuning peaks at 15.9 GB, against 7.5 GB
  for LoRA r = 16. DoRA's weight-norm decomposition adds about 1.1 GB and about 40%
  more training time.
