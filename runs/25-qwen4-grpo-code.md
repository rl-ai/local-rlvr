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

**Interruptions (before any eval).** The run stopped twice and resumed from its last adapter: at step 48 (host RAM ran
out when a model-written test suite grew without limit; each suite now runs with a memory cap and a process-group kill)
and at step 154 (GPU memory ran out in the log-probability pass on a long answer; the trainer now computes the same
values in checkpointed 1024-token chunks, checked equal). Optimizer state is not saved, so Adam's moments restart at
each resume. Settings are otherwise unchanged.

---

**Result (step 200).** All three gates pass. This is the first run in the series to beat the base model on held-out
commits.

| Gate | Stock | Step 100 | Step 200 | Step 200 minus stock (95% CI) | Bar | |
|---|---|---|---|---|---|---|
| Q1 held-out (99 commits, 6 answers each) | 38.2% | 40.4% | 42.1% | +3.9 (+0.5 to +7.4) | > 0, CI above 0 | pass |
| Q2 training tasks (81, 8 answers each) | 43.8% | 50.6% | 53.5% | +9.7 (+5.2 to +14.0) | > 0, CI above 0 | pass |
| Q3 HumanEval pass@1 (164) | 96.3% | 94.5% | 96.3% | +0.0 (-3.0 to +3.7) | >= -3 | pass |

- Held-out by library (step 200 vs stock): more-itertools 56.3% vs 50.9% (37 commits), cachetools 33.8% vs 30.1% (36),
  Python-Markdown 32.5% vs 30.2% (21), tomli 36.7% vs 36.7% (5). GSM8K and RewardBench move less than a point.
- Step 100's held-out gain (+2.2, -1.7 to +6.2) does not clear 0; the gain grows with training.
- Scoring notes: the eval also ran 3 more-itertools commits that run 23 excluded (possibly seen in training); Q1 uses the
  predeclared 99 (all 102: +4.6, +1.3 to +8.2). The HumanEval scorer dropped a prompt's helper functions when an answer
  rewrote only the target function, failing correct answers; it now always keeps the prompt (before the fix: step 200
  -0.6, step 100 -2.4). Scripts: `train/score25.py`, `train/score_general.py`.

**By difficulty.** Each held-out commit is rated by a different model, run 24's stock Qwen3.8-27B (6 answers per
commit), so the rating does not depend on the model being compared. Gains per band (step 200 minus stock, 95% CI):

| Band (27B solves) | Commits | Stock | Step 200 minus stock |
|---|---|---|---|
| Easy (5-6 of 6) | 35 | 81.9% | +1.0 (-5.2 to +7.1) |
| Medium (3-4 of 6) | 10 | 46.7% | +10.0 (+0.0 to +21.7) |
| Hard (1-2 of 6) | 20 | 17.5% | +5.8 (-3.3 to +15.8) |
| Unsolved (0 of 6) | 34 | 2.9% | +3.9 (+0.5 to +7.8) |

The gain is not confined to easy commits: it is largest in the medium band and significant on commits the 27B never
solves. Bands are reported, not gated; with 10-35 commits each, their intervals are wide.

**Power check (rule fixed before any extra answer).** The Q1 margin is small, so held-out sampling continues until the
answer is clear. Measure: pass rate over answers sampled at T=1.0, model minus stock, paired over the 99 commits. Up to
4 looks; each adds 4 answers per commit for stock and every still-open model. A comparison stops when its 98.75% CI
(0.05 over 4 looks) is wholly above or below the bar (`train/seq25.py`). Look 1, the existing 4 sampled answers: step
200 +1.8 (98.75% CI -2.8 to +6.6), open. The Q1 gain is larger on greedy answers than on sampled ones, so whether
sampling also improves is not yet settled. This card is updated with each look.

**Cost.** ~14 hours of wall-clock training per 200 steps on two GPUs (one trains, one samples; ~4.3 minutes per step), plus ~6 hours of
eval on both GPUs.

## Assessment and next run

Each run ends with an assessment that picks the next run's focus: one weakness to improve, guard evals that must not
drop, and whether to resume an existing training or start a new one.

- **Established:** GRPO on code-commit tasks improves a 35B MoE on the tasks it trains on (+9.7) and on held-out commits
  of the same libraries (+3.9), with no loss on HumanEval, GSM8K or RewardBench.
- **Open:** the held-out gain on sampled answers (power check above), and whether more steps keep helping.
- **Weakness for next run:** the held-out gain sits mostly in more-itertools (+5.4 points); the other three libraries
  move 0 to +3.7. Next run's target is held-out gains spread across libraries.
- **Measurement from here on:** every benchmark reports pass/fail against its bar plus difficulty bands rated in
  advance by other models. Saturated benchmarks (HumanEval at 96%) get a floor, not a training share.
- **Next run's mix:** training shares are fixed per area so one result cannot swing the whole run: 50% this run's task
  pool, 30% new libraries, 20% general coding, with a fifth of all tasks hard (the start checkpoint solves at most 1 of
  8). Shares move by at most 10 points between runs.
- **Planned changes:**
  1. Resume: continue this adapter to step 400 with the same settings (running), then the same eval at steps 300 and
     400 and the power check.
  2. Wider task pool: commit tasks from five more permissively licensed libraries (pyflakes, pyasn1, idna, mistune,
     simplejson; MIT and BSD) are mined: 203 tasks, all sound, 96 for training and 107 held out (2026 commits). The
     miner now leaves a library's tests out of a task's code when they sit inside the package (`dm/env.py`).
  3. Stronger guards: HumanEval is at its ceiling (96%) and scored from one greedy answer, so it cannot show small
     regressions. Add stricter-test versions of HumanEval and MBPP, and report several samples per problem.
