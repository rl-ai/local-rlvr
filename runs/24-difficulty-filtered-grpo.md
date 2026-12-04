# Run 24: GRPO on difficulty-filtered tasks from four libraries (27B)

_Hypothesis, setup and gates are committed before training starts._

**Hypothesis.** Run 23 was flat because few tasks gave a learning signal (1 to 4 of 8 per step had mixed pass/fail
answers). Training only on tasks the stock model sometimes solves, drawn from four libraries, gives GRPO enough
signal to improve held-out pass rate.

**Step 1 (measurement, no training).** Stock Qwen3.8-27B answers every training task from more-itertools (142, re-mined with the current `dm env`),
Python-Markdown (25), cachetools (17) and tomli (5) 8 times at T=1.0, using the evaluation's exact generation.
A task is kept if its pass rate is between 1/8 and 7/8. Step 1 is reported whatever it shows; if fewer than 40 tasks
qualify, run 24 stops there and says so.

**Step 2 (training, only if step 1 qualifies at least 40 tasks).** Run 23's settings (LoRA r16, 8 tasks x 4 samples,
lr 1e-5, KL 0.02), fresh adapter, 100 steps, batches drawn only from qualifying tasks.

**Gates, judged on step 100, same conditions as run 23 (one server, 6 answers per commit).**

| Gate | Measure | Bar |
|---|---|---|
| S1 | Held-out pass rate on all 99 held-out commits (four libraries), step 100 minus stock | > 0, CI above 0 |
| S2 | Share of GRPO steps with at least 4 of 8 mixed groups | >= 50% (checks the hypothesis's mechanism) |
| S3 | Held-out pass rate on the 37 more-itertools commits, step 100 minus stock | >= -2 points (no regression) |

## Result (2026-12-04)

**Step 1.** 79 training tasks qualified (pass rate 1/8 to 7/8): more-itertools 57 of 142, Python-Markdown 13 of 25,
cachetools 7 of 17, tomli 2 of 5. Training went ahead.

**Step 2.** 100 GRPO steps finished (2026-12-03 15:04 to about 02:30 UTC). Stock and step 100 were then served as
LoRAs on one base model and scored on all 99 held-out commits, 2 greedy + 4 sampled answers each. more-itertools is
restricted to the original 37 commits from run 23. Paired bootstrap over commits, 10,000 resamples.

| Library | Commits | Stock | Step 100 | Difference (points) | 95% CI |
|---|---|---|---|---|---|
| more-itertools | 37 | 60.4% | 59.0% | -1.4 | -5.9 to +3.6 |
| Python-Markdown | 21 | 38.1% | 40.5% | +2.4 | -4.0 to +8.7 |
| cachetools | 36 | 33.8% | 31.0% | -2.8 | -6.5 to +0.9 |
| tomli | 5 | 40.0% | 40.0% | 0.0 | 0.0 to 0.0 |
| All 99 | 99 | | | -1.0 | -3.7 to +1.5 |

| Gate | Result | Bar | Verdict |
|---|---|---|---|
| S1 | -1.0 points (CI -3.7 to +1.5) | > 0, CI above 0 | Fail |
| S2 | 81 of 100 steps had at least 4 of 8 mixed groups (81%) | >= 50% | Pass |
| S3 | -1.4 points on the 37 more-itertools commits | >= -2 | Pass |

**Reading.** The difficulty filter fixed the mechanism the hypothesis named: run 23 had 1 to 4 mixed groups per step,
run 24 had at least 4 in 81% of steps. More learning signal did not turn into a held-out gain: step 100 is within
noise of stock on every library and overall. Run 24 fails its primary gate. Possible next steps (not pre-registered
here): more qualifying tasks (79 is small for 100 steps of 8 tasks), longer training, or reward shaping beyond
pass/fail. Each needs its own card before it runs.
