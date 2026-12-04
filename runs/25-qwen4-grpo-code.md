# Run 25: GRPO on Qwen4-35B-A3B on codebase tasks

_Hypothesis, setup and gates are committed before step 1 starts (2026-12-04)._

**Hypothesis.** Runs 23 and 24 (Qwen3.8-27B) did not beat stock on held-out commits. Run 24's diagnostics showed why
training could not have: the LoRA covered only q/k/v/o in 16 of 64 layers and moved the weights by about 0.04%, and
91% of answers were cut off at the 2,048-token reasoning cap. With a wider adapter, a larger learning rate, a longer
reasoning budget and more steps, GRPO on difficulty-filtered tasks raises Qwen4-35B-A3B's held-out pass rate.

**Model.** Qwen/Qwen4-35B-A3B, BF16 (released 2026-12-03). Its n-gram (PLE) embedding table stays in host RAM in both
the sampler and the trainer; everything else is on the GPU.

**Step 1 (measurement).** Stock Qwen4 answers every training task from more-itertools, Python-Markdown, cachetools
and tomli 8 times at T=1.0. Tasks with 1 to 7 passes qualify. Reported whatever it shows; fewer than 40 qualifying
tasks stops the run.

**Step 2 (training).** LoRA r16 (alpha 32) on q/k/v/o, linear-attention in_proj_qkv/in_proj_z/out_proj and the
shared expert's gate/up/down in all 40 layers; lr 5e-5; KL 0.02 (k3); 8 tasks x 4 answers per step at T=1.0;
reasoning budget 4,096 tokens, then a forced answer (2,048 tokens). 200 steps, 30-hour cap. Trainer on one RTX Pro
6000, BF16 vLLM sampler on the other with the adapter hot-loaded every step.

**Evaluation (same conditions).** Stock, step 100 and step 200 served as LoRAs on one BF16 base per GPU. Held-out:
all 99 commits from the four libraries (more-itertools restricted to the original 37), 2 greedy + 4 sampled
answers at T=1.0 each, same budget as training. Paired bootstrap over items, 10,000 resamples.

| Gate | Measure | Bar |
|---|---|---|
| Q1 | Held-out pass rate on the 99 commits, step 200 minus stock | > 0, CI above 0 |
| Q2 | Pass rate on the qualifying training tasks (8 answers at T=1.0), step 200 minus stock | > 0, CI above 0 (did training learn what it trained on) |
| Q3 | HumanEval pass@1 (164, greedy), step 200 minus stock | >= -3 points |

Step 100 is reported as a learning-curve point, not judged. Reported alongside: weight change per module
(||dW||/||W||), share of steps with at least 4 of 8 mixed groups, forced-answer rate.

**Pre-declared extension.** If Q2 passes and Q1 fails at step 200, training continues from step 200 to step 400 with
the same settings and Q1-Q3 are judged again at step 400, reported next to the step 200 result. No other changes are
made without a new card.
