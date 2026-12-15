# Local RLVR from verified data

Can data that has already been verified, such as a codebase's test suite or a knowledge base's approved answers,
serve directly as the reward for reinforcement learning with verifiable rewards (RLVR), with the whole loop running
on local hardware and open-weight models? This repository holds the environment code, the training scripts, the
run cards and the pass criteria.
The first experiment builds an RLVR environment from a Python library's commit history, where each task is a commit
and the reward is whether that commit's own tests pass, and trains a LoRA adapter on a stock Qwen3.8-27B with GRPO.

## Status

**Runs 23 and 24 did not beat the base model; run 25 did (held-out +3.9 points, 95% CI +0.5 to +7.4); runs 26-28 are under way.** Every run's
gates were committed before its results.

| Run | What | Result |
|---|---|---|
| 23 | GRPO, Qwen3.8-27B, more-itertools, 100 steps | Fails all three gates: held-out -0.5 points (95% CI -6.3 to +5.4) |
| 24 | GRPO with a difficulty filter (tasks the base model solves 1-7 of 8), four libraries | Signal restored (81 of 100 steps), held-out flat: -1.0 points on 99 commits (95% CI -3.7 to +1.5) |
| 24b | What run 24's update changed | Too small to fit even the training tasks (+2.1 points, CI -2.5 to +6.6) |
| 25 | GRPO on Qwen4-35B-A3B, wider adapter, longer reasoning budget | Passes all three gates: held-out +3.9 points (95% CI +0.5 to +7.4), training tasks +9.7, HumanEval +0.0; power check and steps 201-400 under way |
| 26 | Distillation: Kimi K3.1 and DeepSeek V4.1 teaching Qwen4, alone and pooled; multi-GPU training | Multi-GPU trainer passes its 4 gates (1.84x on 2 GPUs). First cell (DeepSeek, answers only) fails: held-out +0.3. Re-running with teacher reasoning kept |
| 27 | GRPO from run 25 on a fixed training mix: 50% current tasks, 30% five new libraries, 20% general coding | Planned: fail-fast stages, powered for +3 points |
| 28 | Multi-step maintenance tasks for agents | Planned: building the environment |

Write-ups:
- Part 1, turning a codebase into a verifiable environment: https://rlailabs.substack.com/p/turning-a-codebase-into-a-verifiable
- Update 2, run 25 beats the base model on held-out code: https://rlailabs.substack.com/p/update-local-rl-beats-the-base-model
- Quant ladder results, Qwen4-35B-A3B on vLLM vs llama.cpp: [Substack](https://rlailabs.substack.com/p/quant-ladder-results-qwen4-35b-a3b) (run card: [runs/quant-ladder-01.md](runs/quant-ladder-01.md))

By Ray Canivel (ray@rlai.io). All posts: https://rlailabs.substack.com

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

Run 23 (37 held-out more-itertools commits, 6 answers each, same server for every model):

| Gate | Result | Pass |
|---|---|---|
| R1 | step 100 minus stock: -0.5 points (95% CI -6.3 to +5.4); 9 commits better, 9 worse | no |
| R2 | rank correlation of pass rate with step: 0.03 | no |
| R3 | training reward, last 20 steps minus first 20: -0.038 | no |

Later runs, their gates and results are in `runs/`.

## Limits

The reward is only as good as the source's tests: in a codebase with partial coverage, only commits whose changes come
with tests become tasks, and a passing test checks only what it covers. One codebase and 37 held-out commits is a small
test.

## Code

- `dm/`: the environment. `python -m dm env from-git` mines tasks from a repository's commits, `check` confirms the
  real change scores 1 and an empty edit 0 on every task, `run` asks any OpenAI-compatible endpoint to solve the tasks
  and scores the answers, `score` scores answers you already have. Each test suite runs in its own process group with
  a memory cap (Linux), because model-written code can allocate without bound. Standard library only.
- `train/`: the GRPO trainers for runs 23-25 (`grpo_code.py`, `grpo24.py`, `grpo25.py`), their launchers, the
  difficulty filter and diagnostics, and run 26's multi-GPU LoRA SFT trainer (`sft26.py`) and data builder
  (`build26.py`). They assume vLLM servers with runtime LoRA loading and read an API key from `RLVR_KEY_FILE`.
- Tests: `python -m unittest dm.tests.test_env dm.tests.test_client` (run by CI on every pull request).

## Layout

- `runs/`: one run card per experiment, gates written before the run; stopped and failed runs included.
- `gates/gates-dm.toml`: the capability-gate thresholds.
- `dm/`, `train/`: see Code.

Questions: ray@rlai.io
