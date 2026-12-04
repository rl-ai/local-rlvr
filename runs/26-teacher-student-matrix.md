# Run 26: teacher × student matrix (Kimi, DeepSeek → Qwen4, Nemotron)

_Hypothesis, gates and the appendix are committed before the run starts._

**Hypothesis.** Distilling test-verified solutions from two frontier open-weight teachers raises a student's pass rate on hard training tasks without harming held-out commits, pooled teachers beat either teacher alone at the same data size, and the ranking of teacher conditions holds across two student families.

**Why.** The plan (2026-12-04) calls for four trainings: DeepSeek and Kimi teaching Qwen4 together and separately, and the same for a cross-family student. That is six SFT cells. It tests the teacher-to-students architecture (teachers served on one node, students trained on another, only verified data crosses) and gives run 27 (GRPO) a warm-started base.

**Cells.**

| Cell | Student | Teacher data |
|---|---|---|
| Q-K | Qwen4-35B-A3B | Kimi K3.1 only |
| Q-D | Qwen4-35B-A3B | DeepSeek V4.1 Flash only |
| Q-KD | Qwen4-35B-A3B | Kimi + DeepSeek pooled ("partner") |
| N-K | Nemotron 3 Nano 30B-A3B | Kimi only |
| N-D | Nemotron 3 Nano 30B-A3B | DeepSeek only |
| N-KD | Nemotron 3 Nano 30B-A3B | pooled |

**Setup.**
- Teachers: Kimi K3.1 Pro (Q2, two servers on the teacher node) and DeepSeek V4.1 Flash (Q2, teacher node, sharing a GPU with one Kimi server through a swap proxy). Same 93 training tasks (the ones stock 27B never solved in run 24), 4 answers each, T=1.0, reasoning budget 6000, answer 3000. Every answer is tagged with its teacher.
- Data: keep answers the commit's own tests pass (reward 1); dedupe; at most 2 per task per teacher. Training split only; the 99 held-out commits never enter the data.
- Partner (KD) data size: the primary KD cell is subsampled to the size of the larger single-teacher set, with per-task balance between teachers where both solved it, so "pooled beats single" is not just "more data". The full pooled set is reported as a secondary cell (KD-full).
- Students: Qwen4-35B-A3B (run 25 base) and NVIDIA Nemotron 3 Nano 30B-A3B (BF16; a hybrid Mamba-Transformer MoE with ~3B active, so like-for-like in active size with a different family and architecture). Both clear the 27B minimum. Gemma 4 31B was the alternative; only NVFP4 and an abliterated copy are on disk, so it would need a download.
- Training: LoRA SFT, the same recipe for every cell (rank, LR, epochs fixed before the first cell); DDP across both GPUs of the training node (run 26a's multi-GPU gates G1–G4 are measured on cell Q-K). Qwen4's PLE table is one mmap-shared copy in host RAM.
- Baselines: stock Qwen4 (from run 25's eval) and stock Nemotron, scored before any Nemotron cell trains.
- Eval: same conditions for every model (one server per GPU, 2 greedy + 4 sampled answers per held-out task; 8 samples per training-pool task), paired bootstrap 95% CI over tasks, against that student's own stock model.

**Predeclared gates.**

| Gate | Criterion |
|---|---|
| G1 learns (per cell) | training-pool pass rate ≥ stock + 5 points, 95% CI excluding 0 |
| G2 no harm (per cell) | held-out change ≥ −2 points at the lower end of the 95% CI |
| G3 partner (primary) | KD (size-matched) beats the better single-teacher cell on the training pool for both students, paired CI excluding 0 |
| G4 transfer | the order of K, D, KD on the training pool is the same for Qwen4 and Nemotron |
| G5 teacher coverage | reported, not gated: tasks solved by Kimi only, DeepSeek only, both, neither |

The best cell passing G1 and G2 becomes run 27's GRPO base.

---

**Result.** _pending_

**Cost.** _pending_

**What failed and why.** _pending_

**Decisions revisited.** _pending_

## Appendix: design decisions

| Decision | Chosen | Alternative | Why | Would change it |
|---|---|---|---|---|
| "Partner teaching" | pooled verified solutions, size-matched | one teacher drafts, the other repairs failing drafts with test feedback | Pooling is the clean first comparison; repair adds a third variable | KD beats singles: try draft-and-repair as run 26c to raise coverage further |
| Second student | Nemotron 3 Nano 30B-A3B | Gemma 4 31B | On disk in BF16, same active size as Qwen4, different architecture; no download | Gemma preferred (needs a clean BF16 download) |
| DeepSeek reasoning | on, same budget as Kimi | thinking off (its writing setting) | Coding answers need reasoning; parity with Kimi | — |
| Data cap | 2 answers per task per teacher | all passing answers | Stops a few easy tasks dominating | Fewer than 60 examples in a single-teacher set |
| Order | Q-K first (multi-GPU gates), then Q-D, Q-KD, Nemotron baseline, N cells | Nemotron first | Q-K also validates the multi-GPU trainer | — |
