# Run 22: learning curve, accuracy vs verified training examples (8B)

_Hypothesis, setup and gates are committed before the run starts._

**Hypothesis.** Post-training on verified data improves a local model steadily as it sees more of that data: held-out
accuracy rises with the number of verified examples trained on, without losing out-of-distribution accuracy.

**Setup.**
- Run 02's recipe unchanged: Qwen3-8B, LoRA r16 on both Max-Qs, lr 1e-4, batch 4 x accum 4 x 2 GPUs (32 rows per
  step), one epoch over `v3b/train.jsonl` (64,000 rows: construction labels, self-trace reasoning targets,
  document-group splits). The only change: a checkpoint every 125 steps (4,000 rows), all kept.
- Each checkpoint served as a LoRA on the bf16 base with vLLM; the stock model is step 0.
- Scored on the frozen v3b holdout (3,130 items; no source document shared with training) and the OOD set
  (3,550 items, 9 sets), exact production request, reasoning on, temperature 0. One run per checkpoint; two runs for
  step 0 and the final step.
- Uncertainty: paired bootstrap 95% CI (2,000 resamples) for final minus stock.

**Gates (all must pass).**

| Gate | Metric | Bar |
|---|---|---|
| C1 | Held-out accuracy, final minus stock (mean of 2 runs) | >= +10 points, CI above 0 |
| C2 | Curve rises with training | Spearman rank correlation of accuracy with step, over all 17 points, >= 0.8 |
| C3 | OOD accuracy, final minus stock | >= -2 points (guard: no general loss) |

**If it passes,** the write-up shows accuracy against verified examples seen. **If it fails,** report which gate and
why; run 02's single before/after result stands as it is.

---

**Result. Stopped, not scored.** Stopped at about step 1,360 of 2,000 on 2026-12-02 by decision (Ray): the 8B
fails the capability gates, so the write-up's post-training result is the 27B's; the GPUs went to run 23 (GRPO on the
codebase environment). Checkpoints 125 to 1,250 were saved and never scored; no result is claimed.
