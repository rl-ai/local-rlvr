# Run 26a: multi-GPU SFT warm-start of Qwen4-35B-A3B on Kimi-verified solutions

_Hypothesis, gates and the appendix are committed before the run starts._

**Hypothesis.** LoRA SFT of Qwen4-35B-A3B on Kimi K3.1's test-verified solutions can be trained data-parallel across both GPUs of one node with near-linear throughput, and the resulting warm-start raises the model's solve rate on the training pool without lowering held-out results.

**Scope.** This card is cell Q-K of run 26 (runs/26-teacher-student-matrix.md) plus the multi-GPU gates G1–G4; G5–G6 here are that card's G1–G2 for Q-K.

**Why.** Runs 23–25 are single-GPU training (the second GPU only samples). Two gaps from the brief: no multi-GPU training, and no RL gain yet. Scope changed before the run (2026-12-04): multi-GPU on the training node, with Kimi on the teacher node as the teacher; the two-node version is deferred. Distill-then-RL addresses the second: GRPO only learns from tasks the model sometimes solves, and run 25's filter kept 81 of 189 tasks at ~24% stock pass rate. A warm-start from verified teacher solutions should widen that window for run 26 (GRPO from this checkpoint).

**Setup.**
- Model: Qwen4-35B-A3B (run 25 base), BF16, LoRA same shape as run 25 (19.2M trainable params); the 20.48B-param PLE n-gram table stays in CPU RAM on each rank (run 25's dispatch patch and hooks).
- Data: Kimi teacher run of 2026-12-04 (93 training tasks the stock 27B never solved, 4 answers each at T=1.0). Keep only answers the commit's own tests pass (reward 1); dedupe; at most 2 per task. Training split only; the 99 held-out commits are never in the data.
- Ranks: rank 0 = GPU0, rank 1 = GPU1 (96 GB each), one node, PCIe between them (no NVLink). Teacher: the Kimi K3.1 servers on the teacher node stay up; no teacher-node GPU trains.
- PLE table: one copy shared by both ranks, memory-mapped from the checkpoint (page cache), not two private 41 GB copies; host RAM is limited and two RAM-mode servers have hung the node before.
- Method: DDP over the LoRA parameters only (base weights frozen and replicated). Gradient all-reduce per step is ~38 MB in BF16 over PCIe. torchrun, NCCL; checkpoints every 25 steps.
- Baselines: the same job on one GPU (GPU0), same per-rank micro-batch, same seed, for the scaling and loss-equivalence gates.
- Window: after both teacher runs finish (training data) and run 25 is done. GLM stopped for the window, as for every run on the training node.
- Eval: the run 25 eval harness, same conditions (one server, same sampling, 2 greedy + 4 sampled per task, paired bootstrap CI over tasks), stock vs 26a checkpoint.

**Predeclared gates.**

| Gate | Criterion |
|---|---|
| G1 scaling | 2-node throughput (trained tokens/s) ≥ 1.6× the 1-GPU baseline at the same per-rank micro-batch |
| G2 communication | gradient all-reduce ≤ 15% of mean step time (from per-step timers on rank 0) |
| G3 equivalence | over the first 50 steps, the 2-node loss curve stays within the 1-GPU run's step-to-step noise band at matched global batch and seed |
| G4 recovery | kill rank 1 mid-run; restarting from the last checkpoint resumes with a continuous loss curve and loses at most one checkpoint interval |
| G5 relevance (primary) | training-pool pass rate (run 25 filter tasks) rises ≥ 5 points vs stock, 95% CI excluding 0 |
| G6 no harm | held-out (99 commits) change ≥ −2 points at the lower end of the 95% CI |

G1–G4 decide whether the multi-GPU setup works; G5–G6 decide whether the checkpoint becomes run 26's GRPO base.

---

**Result.** _pending_

**Cost.** _pending_

**What failed and why.** _pending_

**Decisions revisited.** _pending_

## Appendix: design decisions

| Decision | Chosen | Alternative | Why | Would change it |
|---|---|---|---|---|
| Parallelism | DDP over LoRA params | FSDP of the full model | Base weights are frozen and fit on one card; only ~38 MB of gradients sync per step | A model that does not fit one card (then FSDP) |
| Ranks | both GPUs of the training node | one GPU on each node (two-node) | multi-GPU on one node first; the teacher node keeps both its GPUs serving | A later two-node run |
| PLE table | one mmap-shared copy | a private copy per rank | Two private copies (~82 GB) risk exhausting host RAM, as the hang seen with two RAM-mode servers | If mmap reads slow the step >20%, put the table on GPU1's spare memory |
| Sampling | none (SFT) | colocated GRPO with vLLM sleep mode | SFT needs no live sampler, so both GPUs train | Run 26 (GRPO from this checkpoint) |
| Data | test-passing Kimi answers only | all teacher answers | Verified by the repo's own tests, same reward as RL; avoids training on wrong code | Too few passing answers (<60): add answers on tasks Qwen4 solves 1–3 of 8 |
| Student | Qwen4-35B-A3B | Qwen 27B | Same base as run 25, so run 26 GRPO compares directly | Run 25 result showing Qwen4 cannot use the longer reasoning budget |
