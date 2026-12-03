# Local RLVR from verified data

Can data that has already been verified, such as a codebase's test suite or a knowledge base's approved answers,
serve directly as the reward for reinforcement learning with verifiable rewards (RLVR), with the whole loop running
on one local machine and an open-weight model? This repository holds the method, the run cards and the pass criteria.
The first experiment builds an RLVR environment from a Python library's commit history, where each task is a commit
and the reward is whether that commit's own tests pass, and trains a LoRA adapter on a stock Qwen3.8-27B with GRPO.

## Status

**Part 1: setup and pass criteria fixed; results pending.** The gates below were committed before the main run.
Part 2 will report all three, pass or fail, and this README will be updated with the results at the v0.2 release.

Write-up (Part 1): https://rlailabs.substack.com/p/turning-a-codebase-into-a-verifiable

## How the reward works

Each task records two sets of tests. FAIL_TO_PASS: tests that fail on the commit's parent and pass after the commit.
PASS_TO_PASS: tests that must keep passing. The reward is 1 only if every FAIL_TO_PASS test passes and nothing else
breaks, and 0 otherwise. The codebase's own tests are the only reward; no grader is written per task. On
more-itertools this gives 182 tasks (145 for training, 37 held out from 2026), the same on every run; on every task the
real change scores 1 and an empty edit scores 0.

## Method

- **Bars before results.** Each experiment has a run card in `runs/` with its hypothesis, setup and pass or fail
  gates, committed before the first scored call. Gates are judged on the checkpoint named in advance.
- **Held-out data.** Code tasks are split by date: 2026 commits are held out.
- **Same conditions.** Stock and trained versions are adapters on one base model, served by one server, run at the
  same time.
- **Several answers per task, paired comparisons.** Differences are paired task by task with bootstrap 95%
  confidence intervals.
- **Reasoning on** for every evaluation, checked by the presence of reasoning, not answer length.
- **Failures kept.** Failed and stopped runs keep their run cards.

## The experiment and its gates

GRPO, rewarded only by each commit's own tests, on a LoRA adapter over stock Qwen3.8-27B; 8 tasks x 4 sampled answers
per step; evaluated on the 37 held-out commits with 6 answers per commit. Gates are judged on step 100
(`runs/23-grpo-code-curve.md`).

| Gate | Measure | Bar | Result |
|---|---|---|---|
| R1 | Held-out pass rate, step 100 minus stock | above 0, with the 95% CI above 0 | pending |
| R2 | Rank correlation between training step and held-out pass rate, stock counted as step 0 | at least 0.6 | pending |
| R3 | Training reward, last 20 steps minus first 20 | above 0 | pending |

Starting point: a 20-step pilot (not a gate) scored 55.4% on the held-out commits against stock's 62.2%, with the CI
of the difference reaching zero.

## Results

_Pending. Replaced at v0.2 with the full curve and all three gates, pass or fail._

## Limits

The reward is only as good as the source's tests: in a codebase with partial coverage, only commits whose changes come
with tests become tasks, and a passing test checks only what it covers. One codebase and 37 held-out commits is a small
test.

## Layout

- `runs/`: one run card per experiment, gates written before the run; stopped and failed runs included.
- `gates/gates-dm.toml`: the capability-gate thresholds.

The code is private for now. Questions: ray@rlai.io
