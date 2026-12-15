# Quant Ladder Results: Qwen4-35B-A3B solves 3-5x more tasks per GPU-hour on vllm vs llama.cpp

_Quant ladder, intermediate results (2026-12-15). Harness h3; 26 held-out tasks x 2 attempts; all 85 for the NVFP4 comparison._

*We ran Qwen4-35B-A3B and Qwen3.8-Flash-Next down a quant ladder, from 8-bit to about 1-bit, and found that the serving engine moved quality far more than the quant did.*

## TL;DR

We measured how much quantization affects real agentic coding work. We tested Qwen4-35B-A3B and Qwen3.8-Flash-Next on 26 coding tasks, across quant levels and two serving engines. "Stock" here means the official BF16 model on vLLM.

1. **vLLM solved 3-5x more tasks per GPU-hour.** On the same GPU, stock Qwen4 solved 28 tasks per GPU-hour, against 5-9 for llama.cpp across the four quants we ran on that GPU. Our NVFP4 solved 34, 22% more than stock, because it matched stock's solve rate and ran faster.
2. **llama.cpp solved half as many tasks as vLLM.** On the same tasks, stock solved 46% of attempts and llama.cpp 23%. Even the best llama.cpp quant (4-bit, 30.8%) did not reach stock. Our 4-bit NVFP4 matched stock at 59%, an edge within noise.
3. **Quantization had little to no effect on task success.** On llama.cpp, both models scored about the same across all seven quants, from Q8 down to Q1.
4. **Per-token checks missed the gap.** Next-token KL against a reference was about the same on both engines. We saw the gap only because we scored whole tasks.

**Our recommendation:** run these models on vLLM if you can, and run Qwen4 as an NVFP4 build. Ours matched stock on solve rate, loads in 64% less VRAM (26 GB vs 73 GB of weights on the GPU), has a 41% smaller total footprint (67 GB vs 114 GB), and solved 22% more tasks per GPU-hour.

![Solve rate by quant level for Qwen4 and Flash-Next on llama.cpp and vLLM](quant-ladder-01/ladder-dotplot.png)  
*All three vLLM points sit above every llama.cpp rung, and the llama.cpp lines stay flat across bit widths. Bars are 95% CIs.*

---

## Details

### 1. vLLM solved 3-5x more tasks per GPU-hour.

We measured how many tasks each setup solved per GPU-hour. Every setup used about the same tokens per attempt (240-330k in, 20-32k out), so this measures quality and serving speed together. On one RTX PRO 6000, stock Qwen4 on vLLM solved 28 tasks per GPU-hour, and our NVFP4 solved 34. On llama.cpp, the same model solved 5-9 per GPU-hour across the four quants run on that GPU (BF16, Q8, Q6, Q5).

![Solved tasks per GPU-hour by quant level for Qwen4 and Flash-Next on llama.cpp and vLLM](quant-ladder-01/solved-per-gpu-hour-ladder.png)  
*Solved tasks per GPU-hour at every rung. Filled points ran on the same RTX PRO 6000 and compare directly. Hollow points ran on other GPUs. Higher is better.*

The full numbers, Qwen4 on the same GPU, with the change against stock in brackets:

| Qwen4 build | Engine | Solved | Solved / GPU-hour | Wh / attempt | Wh / solved task | In tokens / solved task | Out tokens / solved task |
|---|---|---|---|---|---|---|---|
| **Stock BF16** | vLLM | 24/52 | **28** | 6.25 | 13.5 | 649,596 | 55,135 |
| Our NVFP4 | vLLM | 30/51 | **34 (+22%)** | 6.34 (+1%) | 10.8 (-20%) | 899,939 (+39%) | 58,313 (+6%) |
| Q8_0 | llama.cpp | 11/52 | **9 (-67%)** | 8.12 (+30%) | 38.4 (+184%) | 1,434,444 (+121%) | 105,634 (+92%) |
| UD-Q5_K_XL | llama.cpp | 8/52 | **8 (-72%)** | 6.86 (+10%) | 44.6 (+230%) | 1,930,619 (+197%) | 127,476 (+131%) |
| BF16 GGUF | llama.cpp | 12/52 | **7 (-76%)** | 12.44 (+99%) | 53.9 (+299%) | 1,325,986 (+104%) | 100,754 (+83%) |
| UD-Q6_K_XL | llama.cpp | 6/52 | **5 (-82%)** | 8.20 (+31%) | 71.1 (+427%) | 2,704,784 (+316%) | 219,981 (+299%) |

Per attempt, the energy gap is much smaller: 6.3 Wh on vLLM against 6.9-12.4 Wh on llama.cpp. Most of the difference comes from llama.cpp solving half as many tasks. Solve counts here are small (6-32), so read the llama.cpp figures as a range. GPU-hours only compare on the same GPU. Multiply by your rental rate to get dollars per solved task.

### 2. Our NVFP4 matched stock.

We quantized Qwen4's experts to NVFP4 ourselves and ran it against stock on all 85 held-out tasks. It solved 17.3% of attempts to stock's 11.8%, a paired difference of +4.9 points (95% CI -1.2 to +11.7). That difference is within noise: 4-bit matched stock.

**It also delivers a substantial reduction in model size.** Only the experts are 4-bit, so the checkpoint is 41% smaller (67 GB vs 114 GB). With Qwen4's 41 GB n-gram embedding table offloaded to CPU memory, the weights on the GPU need 64% less VRAM (26 GB vs 73 GB). That leaves room for a longer context or more parallel requests, or lets Qwen4 run on GPUs with less memory. It matches stock quality at lower memory cost, and it is our preferred build.

![Our NVFP4 minus stock BF16 on vLLM, all 85 tasks](quant-ladder-01/nvfp4-vs-bf16.png)  
*Our NVFP4 minus stock, paired by task: +4.9 points, CI -1.2 to +11.7.*

### 3. Qwen4 solved half as many tasks on llama.cpp as on vLLM.

We ran the same BF16 weights on llama.cpp as a ladder baseline. It solved 12 of 52 attempts (23.1%), against 24 of 52 (46.2%) on vLLM. Even the best llama.cpp quant (4-bit, 30.8%) did not reach stock.

Flash-Next showed the gap is not specific to Qwen4. It scored 31-40% on every llama.cpp rung against 61.5% for NVIDIA's 4-bit build on vLLM. Paired by task, that is +23.1 points over the 4-bit GGUF and +30.8 over the 8-bit, and both CIs sit above zero.

On llama.cpp, Qwen4 rarely finished. It submitted a fix in only 9 of 52 attempts (37 on vLLM) and ran the tests 15 times (58 on vLLM). Otherwise it kept exploring the repo until it hit the 40-turn limit.

### 4. Quantization had little to no effect.

Within llama.cpp, bit width made little difference. Qwen4 ranged from 11.5% to 30.8% and Flash-Next from 30.8% to 40.4%, with no trend as the bits went down. Flash-Next at about 1-bit (32.7%) did as well as it did at 8-bit (30.8%). With 26 tasks, each rung's CI is about ±13 points, so this rules out big drops but could still hide small ones.

### 5. Per-token checks missed the gap.

The standard way to check an inference engine is to compare its next-token probabilities with a reference implementation. We did that on 48 real agent prompts. KL divergence (how far the probabilities drift, where 0 means identical) came out at 0.17 for vLLM and 0.15 to 0.21 for llama.cpp.

The llama.cpp numbers initially looked like a broken port, and we began a bug report. The same check on vLLM gave nearly the same drift. By this measure the two engines are equally faithful, yet one solves twice as many tasks. Scoring complete tasks was required to see the gap.

![Mean next-token KL vs reference and tasks solved, Qwen4 BF16](quant-ladder-01/kl-vs-success.png)  
*Left: next-token drift from the reference, about equal. Right: tasks solved, 2x apart.*

Others have reported similar effects. Hugging Face found the same model getting different MMLU scores under different evaluation code ([What's going on with the Open LLM Leaderboard?](https://huggingface.co/blog/open-llm-leaderboard-mmlu)). Thinking Machines showed that an inference server can give different outputs for the same input from one run to the next ([Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)). The serving stack is part of what is evaluated.

### Full results

Every setup we ran, on the same 26 tasks x 2 attempts. Solved tasks per GPU-hour and energy depend on the GPU, so compare them only between rows on the same GPU.

| Model | Build | Engine | GPU | Solved (of 52) | 95% CI | Size on disk (GB) | Solved / GPU-hour | Generation speed per stream (tok/s) | GPU energy per solved task (Wh) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | BF16 | vLLM | Pro 6000 WS | 24 (46%) | 29-64% | 113.6 | 28 | 57.7 | 13.5 |
| Qwen4-35B-A3B | NVFP4 experts (ours) | vLLM | Pro 6000 WS | 30 (59%) | 42-75% | 67.3 | 34 | 94.8 | 10.8 |
| Qwen4-35B-A3B | BF16 GGUF | llama.cpp | Pro 6000 WS | 12 (23%) | 10-38% | 112.8 | 7 | 25.9 | 53.9 |
| Qwen4-35B-A3B | Q8_0 | llama.cpp | Pro 6000 WS | 11 (21%) | 10-35% | 60.0 | 9 | 40.0 | 38.4 |
| Qwen4-35B-A3B | UD-Q6_K_XL | llama.cpp | Pro 6000 WS | 6 (12%) | 2-23% | 52.2 | 5 | 40.5 | 71.1 |
| Qwen4-35B-A3B | UD-Q5_K_XL | llama.cpp | Pro 6000 WS | 8 (15%) | 6-27% | 43.2 | 8 | 37.2 | 44.6 |
| Qwen4-35B-A3B | UD-Q4_K_XL | llama.cpp | Pro 5000 | 16 (31%) | 17-46% | 36.2 | 13 | 35.8 | 19.0 |
| Qwen4-35B-A3B | UD-Q3_K_XL | llama.cpp | Pro 5000 | 10 (19%) | 8-33% | 30.9 | 7 | 31.7 | 33.2 |
| Qwen4-35B-A3B | UD-Q2_K_XL | llama.cpp | Pro 5000 | 8 (15%) | 8-25% | 27.7 | 6 | 33.4 | 45.6 |
| Qwen4-35B-A3B | UD-IQ1_M | llama.cpp | Pro 5000 | 10 (19%) | 8-33% | 22.3 | 6 | 32.1 | 39.8 |
| Qwen3.8-Flash-Next | FP4-Local (NVIDIA) | vLLM | Pro 6000 WS | 32 (62%) | 46-77% | 102.3 | 32 | 49.0 | 12.1 |
| Qwen3.8-Flash-Next | Q8_0 | llama.cpp | 2x Pro 6000 Max-Q | 16 (31%) | 15-46% | 188.2 | 3 | 17.9 | 70.2 |
| Qwen3.8-Flash-Next | UD-Q6_K_XL | llama.cpp | 2x Pro 6000 Max-Q | 20 (38%) | 23-54% | 169.2 | 4 | 18.9 | 52.5 |
| Qwen3.8-Flash-Next | UD-Q5_K_XL | llama.cpp | 2x Pro 6000 Max-Q | 21 (40%) | 25-56% | — | 4 | 18.4 | 50.8 |
| Qwen3.8-Flash-Next | UD-Q4_K_XL | llama.cpp | 2x Pro 6000 Max-Q | 20 (38%) | 21-56% | 111.3 | 4 | 19.6 | 49.9 |
| Qwen3.8-Flash-Next | UD-Q3_K_XL | llama.cpp | Pro 5000 | 20 (38%) | 23-54% | 89.5 | 6 | 16.4 | 43.9 |
| Qwen3.8-Flash-Next | UD-Q2_K_XL | llama.cpp | Pro 5000 | 21 (40%) | 25-56% | 79.6 | 6 | 15.7 | 37.9 |
| Qwen3.8-Flash-Next | UD-IQ1_M | llama.cpp | Pro 5000 | 17 (33%) | 17-48% | 68.0 | 6 | 17.4 | 43.9 |

Generation speed is output tokens per second within a single request, averaged over model turns longer than 50 tokens. On the same GPU, our NVFP4 build generates about 1.65x faster than stock BF16 (95 vs 58 tok/s). `rung_stats.py` computes the solve rate, its 95% bootstrap CI over tasks, and GPU energy per solved task from a run's episode files.

### What did not explain the gap

We changed one thing at a time on llama.cpp and compared against the same task attempts on vLLM:

- **Tool-call parsing.** Only 0.3% of llama.cpp turns went unparsed.
- **Sampling settings.** Matching vLLM's sampler changed nothing: 6 of 14 both ways (vLLM 11 of 14).
- **Chat template and thinking handoff.** With Qwen's official template and the same end-of-thinking handoff vLLM gets, Qwen4 finished far more often (13 of 17 vs 5), but it solved no more (5 of 17 vs 6, vLLM 13 of 17).
- **KV-cache precision.** f16 vs q8_0: 6 of 20 vs 7 of 20 (vLLM 13 of 20).
- **GGUF conversion.** We converted the official weights ourselves, and the result drifts just like Unsloth's.

The root cause is not yet identified. After these five checks came up empty, we stopped. For our purposes the fix is to serve on vLLM.

### How we ran it

**Tasks.** Every task is a real pull request or commit merged into an open-source Python library (MIT or BSD). The model starts from the code just before the change and gets the PR's own title and description as its goal. It works in the repo with tools (list, read, search, run the visible tests, edit) for up to 40 turns. The change's own tests stay hidden and decide the score: 1 only if the new tests pass and nothing that passed before breaks. The ladder uses 26 held-out tasks (19 PRs and 7 single commits from 10 libraries, all merged between January and November 2026) that at least one setup solved, with 2 attempts each. The NVFP4 comparison uses all 85 held-out tasks from 19 libraries. CIs are bootstrapped over tasks. The ladder uses Unsloth's dynamic GGUF quants on llama.cpp.

**Keeping it fair.** Both engines get the same chat API, the same messages, and the same token budgets, turn limit and context compaction. Our harness parses tool calls from the raw text itself, so neither engine's tool parser helps or hurts. The prompts tokenize to identical ids on both. The two differences left over, the chat template and the thinking cutoff, are the ones we lined up in the tests above.

**The harness mattered more than the bits.** Our previous harness version missed some of the tool-call formats the model uses. Switching to the current one moved stock Qwen4 from 17.6% to 11.8% on all 85 tasks, which is a bigger swing than any quant rung. Everything in this post uses the current harness.

### FAQ

**Only 26 tasks?** It is enough to see a 2x engine gap, and the Flash-Next paired CIs are above zero. It is not enough to see small quant losses (about ±13 points per rung). The NVFP4 result uses all 85 tasks.

**Is the NVFP4 better than stock?** On solve rate, no: +4.9 points with a CI from -1.2 to +11.7 is within noise, so it matched stock. On cost, yes: on the same single GPU it solved 22% more tasks per GPU-hour.

**Is this a llama.cpp bug?** It may be. We could not isolate it (see above). Until it is found and fixed, this is the result of running Qwen4 on llama.cpp.

**Do other quants behave the same?** Not known yet. We tested only Unsloth's dynamic GGUFs on llama.cpp and 4-bit builds on vLLM.

**What if I have to use llama.cpp?** Pass Qwen's official template with `--chat-template-file` and set `--reasoning-budget-message`. Qwen4 will finish its work, but expect the score to stay below vLLM.

*Intermediate results. Write-up: [Substack](https://rlailabs.substack.com/p/quant-ladder-results-qwen4-35b-a3b). Data and chart script: [`quant-ladder-01/`](quant-ladder-01/) (`ladder.json`, `solved-per-gpu-hour.jsonl`, `make_charts.py`).*