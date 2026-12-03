# Run 23: GRPO on a codebase environment, held-out pass rate vs RL steps (27B)

_Hypothesis, setup and gates are committed before training resumes._

**Hypothesis.** RLVR with the codebase's own tests as the reward improves a local model on held-out commits, and the
improvement grows with RL steps. The 20-step pilot (held-out 62.2% -> 55.4% sampled, CIs touching 0) was too short
to judge: only 1 to 4 of 8 tasks per step had mixed rewards, so each step learned from few examples.

**Setup.**
- Environment: `dm env` tasks from more-itertools; reward 1 only if every FAIL_TO_PASS test passes and no
  PASS_TO_PASS test breaks. 145 training commits (before 2026), 37 held-out commits (2026).
- Policy: stock Qwen3.8-27B + LoRA r16 (q/k/v/o), QLoRA trainer on GPU0, vLLM sampler on GPU1 with the adapter
  hot-loaded each step. Rollouts use the eval's exact generation (2,048-token reasoning budget, then the answer is
  forced). 8 tasks x 4 samples per step, temperature 1.0, lr 1e-5, KL beta 0.02.
- Continues the pilot from its step-20 adapter to step 100 (optimizer state restarts; new batch order).
- Evaluation, same conditions for every model (Ray, 2026-12-02): stock and the checkpoints at steps 20, 40, 60, 80
  and 100 are LoRAs on one bf16 base, served together and run concurrently. Greedy: 2 passes on one server;
  sampled: 4 answers per task at T=0.6 on a second server with the identical configuration.
- Per model and task: mean reward over its 6 answers. Paired bootstrap 95% CI over the 37 tasks.

**Gates (judged on the step-100 checkpoint, fixed before the run).**

| Gate | Metric | Bar |
|---|---|---|
| R1 | Held-out pass rate, step 100 minus stock (6 answers per task) | > 0, CI above 0 |
| R2 | Trend over checkpoints (stock = step 0, then 20 to 100) | Spearman rank correlation >= 0.6 |
| R3 | Training reward, mean of steps 81-100 minus mean of steps 1-20 | > 0 (reported) |

**If it passes,** GRPO on the codebase environment is the RLVR result. **If it fails,** report it with the curve;
no checkpoint other than step 100 is presented as the result.

**Added before results (2026-12-03, 06:30 UTC): out-of-distribution check, reported, not gated.** Stock and the
step-100 adapter are also scored on 99 held-out 2026 commits across four libraries: the 37 from more-itertools plus
62 from three libraries the model never trained on (Python-Markdown 21, cachetools 36, tomli 5), all built with
`dm env from-git` and all sound (real change 1, empty edit 0). Same conditions: one server, both models at once,
2 greedy + 4 sampled answers per commit, run through `dm env run`. Reported per library with paired bootstrap 95% CIs.
R1 to R3 are unchanged and still judged only on the 37 more-itertools commits.

---

**Result. Fails all three gates (2026-12-03).** Same conditions: stock and every checkpoint on one server, 6 answers
per held-out commit (2 greedy, 4 sampled at T=0.6), 37 held-out more-itertools commits.

| Model | Held-out pass rate |
|---|---|
| Stock | 59.0% |
| Step 20 | 58.1% |
| Step 40 | 60.8% |
| Step 60 | 58.6% |
| Step 80 | 59.5% |
| Step 100 | 58.6% |

| Gate | Result | Pass |
|---|---|---|
| R1 | step 100 minus stock: -0.5 points (95% CI -6.3 to +5.4); 9 commits better, 9 worse | no |
| R2 | rank correlation of pass rate with step: 0.03 | no |
| R3 | training reward, last 20 steps minus first 20: -0.038 (0.252 to 0.214) | no |

GRPO left the held-out pass rate where it started. Measured under the same conditions, the 20-step pilot's apparent
drop (62.2% to 55.4%, measured on its own server) also disappears: step 20 here is 58.1% against stock's 59.0%.
Likely limits: few informative groups per step (1 to 4 of 8 tasks had mixed rewards), 145 training commits, and a
strong starting model. **Out-of-distribution check (pre-registered, not gated).** Stock vs the step-100 adapter on 99 held-out 2026 commits,
same server, 6 answers per commit, through `dm env run`. more-itertools is scored on the original 37 held-out commits
(re-mining with today's `dm env` put 3 extra commits in its test split; they are excluded because they may have been
in the training set).

| Library | Commits | Stock | Step 100 | Difference (95% CI) |
|---|---|---|---|---|
| more-itertools (trained on) | 37 | 59.5% | 59.5% | +0.0 (-3.6 to +3.6) |
| Python-Markdown | 21 | 35.7% | 34.9% | -0.8 (-7.1 to +5.6) |
| cachetools | 36 | 35.6% | 34.3% | -1.4 (-6.0 to +2.8) |
| tomli | 5 | 40.0% | 40.0% | +0.0 |
| Other three libraries together | 62 | 36.0% | 34.9% | -1.1 (-4.3 to +2.2) |
| All 99 | 99 | 44.8% | 44.1% | -0.7 (-3.0 to +1.7) |

No change on the trained library and no transfer, in either direction, to libraries the model never trained on.
