# Run 24b: what run 24's training changed (diagnostics, no gates)

_Written 2026-12-04, after run 24 was scored and before these measurements run. Diagnostics only: nothing here
passes or fails, and none of it changes run 24's verdict._

**Question.** Run 24's step 100 adapter scored within noise of stock on the 99 held-out commits. Did training change
the model at all, and does it differ from stock anywhere else?

**Already measured (from run 24's own outputs and the adapter file).**
- Held-out answers, stock vs step 100: commits that got better or worse, answer length, forced-answer rate, edit
  format, answers that broke other tests, partial credit on the fixed tests, failure types.
- Size of the weight change: ||scale x B A|| / ||W|| for every adapted module, step 20 and step 100, with run 23's
  step 100 for comparison.

**To measure (same server, same conditions: stock and step 100 as LoRAs on one base model).**
1. In-distribution: the 79 qualifying training tasks, 8 answers each at T=1.0, the same generation as run 24 step 1.
   Reported: pass rate per model and per task, paired bootstrap CI over tasks.
2. General coding: HumanEval, all 164 problems, greedy, pass@1; generated code runs in a container with no network.
3. Math: GSM8K, a fixed sample of 300 test problems (seed 24), greedy, exact final number.
4. Judging: RewardBench, a fixed sample of 400 pairs (seed 24, one order), greedy, A/B accuracy.
All four use run 24's budget-forced generation (2,048 reasoning tokens, then a forced answer). Each reports stock,
step 100, the difference with a paired bootstrap 95% CI, and how many items moved each way.

## Results (2026-12-04)

| Measure | Stock | Step 100 | Difference [95% CI] | Moved (better / worse) |
|---|---|---|---|---|
| Training tasks (79 tasks x 8 answers) | 42.1% (266/632) | 44.1% (279/632) | +2.1 [-2.5, +6.6] | 35 / 25 tasks |
| HumanEval (164, pass@1) | 97.0% | 97.0% | +0.0 [-1.8, +1.8] | 1 / 1 |
| GSM8K (300) | 97.0% | 97.7% | +0.7 [-1.0, +2.3] | 4 / 2 |
| RewardBench (400 pairs) | 95.8% | 96.2% | +0.5 [-0.8, +1.8] | 4 / 2 |

Training tasks per library (stock -> step 100): more-itertools 41.7% -> 44.3%, Python-Markdown 37.5% -> 32.7%,
cachetools 39.3% -> 48.2%, tomli 93.8% -> 100%. Almost every training-task answer was forced at the 2,048-token cap
(1,247 of 1,264). Forced rates on the general sets were unchanged (HumanEval 18% -> 16%, GSM8K 5% -> 4%,
RewardBench 5% -> 3%).

**Reading.** Step 100 is not measurably different from stock anywhere, including on the tasks it trained on. With
the weights moved ~0.04% (adapter on q/k/v/o in 16 of 64 layers), the update was too small to fit even the training
set, so held-out transfer was never in question. Nothing regressed either. The next run (25) changes the recipe:
a wider adapter, a longer reasoning budget so fewer answers are forced, and a newer model.
