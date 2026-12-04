# Post-training local models on verified data: partner brief

Status: proof of concept, v0.1 (December 2026). Independent. Run 23 is training now; results go in Part 2.

## What this is

Datasets that were already checked by people or by code (labelled decision sets, fact-checking sets, a codebase's tests) can serve as the verifiable reward in RLVR. This project turns such a source into an RLVR environment and post-trains a model on it, on one local machine. A command-line tool, `dm`, builds the environment and the policies the model uses to look things up: an n-gram index and exact-lookup tables.

## Why it matters

RLVR needs a reward a program can check, and writing a new grader for each task is the usual cost. If a source's own check (its tests, its approved answers) can serve as that reward, the same loop should carry over to any verified source without a new grader. This project tests whether that loop improves a model, and reports the negative results as plainly as the positive ones.

## What has been shown

All evals run with reasoning on (low effort). Paired bootstrap 95% CIs (2,000 resamples).

**Capability gates.** Qwen3.8-27B, Gemma-4 31B and Qwen3.8 Flash-Next pass all four gates. GLM-5.3 Flash passes two. Nemotron-3 Nano and Qwen3-8B pass none.

**Label source decided whether SFT helped (Qwen 8B, held-out items).** SFT on verified labels: 61.3% → 80.9%. SFT on labels several models agreed on (not verified): 78.2% → 67.6%. The verified run also changed other parts of the recipe, so the label source is the main difference, not the only one.

**Earlier 27B post-training attempts did not improve on stock.**
- Judge SFT on verified labels: 95.2% → 92.1% held-out (CI −4.0 to −2.3).
- Code SFT on the model's own passing answers: no clear change.
- 20-step GRPO pilot, rewarded by commit tests: 62.2% → 55.4% sampled (CI −14.2 to 0.0).

**Long agent sessions (40 steps, reasoning on, 27B).** The n-gram lookup policy scored 65.0% using 66k tokens per session; full records kept in context scored 55.0% using 945k tokens. Paired by step, the difference is not significant (p = 0.22).

**A codebase becomes an RLVR environment in one command.** `dm env from-git` on more-itertools produced 182 tasks, deterministic across runs. On all 182 the real change scores 1 and an empty edit scores 0.

## What is being tested now

Run 23: GRPO with LoRA on Qwen3.8-27B, rewarded only by more-itertools commit tests, training now. Gates are judged on step 100 and were fixed before the run.

| Gate | Measure | Bar |
|---|---|---|
| R1 | Held-out pass rate, step 100 minus stock | above 0, with the 95% CI above 0 |
| R2 | Rank correlation between training step and held-out pass rate, stock counted as step 0 | at least 0.6 |
| R3 | Training reward, last 20 steps minus first 20 | above 0 |

Part 2 reports all three, with the full curve, whichever way they come out. No checkpoint other than step 100 will be presented as the result.

## What is not shown yet

- A gain from post-training the 27B. All three earlier 27B runs were negative (above).
- Whether passing the capability gates predicts that RLVR post-training will help. This has not been tested. The gates are this project's own, not an external standard.
- Generalization beyond one codebase and 37 held-out commits.

## Requirements

- Evaluation: a single 32 GB GPU (Qwen 27B, NVFP4) and Python 3.
- Post-training: these runs used 2× 96 GB GPUs; the 27B needed QLoRA to fit.
- Data: only public or generated data was used.

## Links

- Part 1 (setup and pass criteria): https://rlailabs.substack.com/p/turning-a-codebase-into-a-verifiable
- Public repo (method, run cards, gates, environment and training code): https://github.com/rl-ai/local-rlvr (tag v0.1)

Each experiment has a run card in `runs/` with its pass/fail gates, written before the first scored call. Failed runs are kept.

## The ask

A pilot on one verified source you already have (labelled decisions, a test suite, an approved-answers knowledge base), scored with the same gates and held-out method.

## Contact

Ray Canivel, independent · ray@rlai.io