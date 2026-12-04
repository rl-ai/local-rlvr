#!/usr/bin/env python3
"""Run 25: GRPO on Qwen4-35B-A3B (BF16) on difficulty-filtered codebase tasks from four libraries.

Differences from run 24 (grpo24.py), each from run 24's diagnostics:
- LoRA on every attention, linear-attention and shared-expert projection in all 40 layers (run 24 adapted only
  q/k/v/o in 16 of 64 layers and moved the weights by about 0.04%).
- Generation goes through /v1/completions on token ids, so the training target is exactly the sampled text after the
  chat template's generation prompt (which already opens "<think>"). Reasoning budget, then a forced answer.
- The n-gram (PLE) table stays in host RAM in the trainer as in the sampler.
Each step: B tasks x G answers at T=1.0; reward = the commit's own tests (dm env verify); group-normalized advantage;
groups with identical rewards skipped; one update: -mean(A * mean token logp) + beta * KL(policy || base) (k3);
save the adapter and hot-load it into vLLM as "policy".
"""
import argparse, json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.expanduser("~/workspaces/build/dmenv"))
from dm import env as dmenv  # noqa: E402

STOP = "\n\nI must stop reasoning here and write the edits now.\n</think>\n\n"
END = "<|im_end|>"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
           "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"]


def post(url, body, key, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    try:
        return json.loads(raw or b"{}")
    except ValueError:
        return {"text": raw.decode("utf-8", "replace")[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--qualifying", required=True)
    ap.add_argument("--repos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter-prefix", default="/adapters")
    ap.add_argument("--vllm", default="http://127.0.0.1:18191")
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--hours", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--init-adapter", default=""); ap.add_argument("--start-step", type=int, default=1)
    ap.add_argument("--budget", type=int, default=4096); ap.add_argument("--answer-max", type=int, default=2048)
    ap.add_argument("--max-ram-gib", type=int, default=60)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    key = open(os.environ.get("RLVR_KEY_FILE", os.path.expanduser("~/.config/rlvr/key"))).read().strip()
    qual = json.load(open(args.qualifying)); want = {(q["repo"], q["sha"]) for q in qual}
    tasks = []
    for name in sorted({q["repo"] for q in qual}):
        repo = os.path.join(args.repos, name)
        for l in open(os.path.join(args.repos, name + "-tasks.jsonl")):
            t = json.loads(l)
            if (name, t["sha"]) in want and t.get("split") == "train":
                tasks.append((repo, name, t))
    print(json.dumps({"tasks": len(tasks)}), flush=True)
    rng = random.Random(20261204 + args.start_step - 1)
    tok = AutoTokenizer.from_pretrained(args.base + "/tokenizer-compat")
    # Everything on GPU0 except the n-gram (PLE) table, which stays in host RAM.
    dm = {"": "cuda:0", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu"}
    # transformers 5 places each weight on its device_map device while loading; accelerate's dispatch afterwards would
    # treat the "cpu" table as offloaded and move it to the GPU to run it (38 GiB OOM, 2026-12-04). Skip the dispatch
    # and run the table lookup on the CPU ourselves: ids to CPU before it, rows to GPU after it.
    import transformers.modeling_utils as _mu
    _mu.accelerate_dispatch = lambda *a, **k: None
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map=dm,
                                                        attn_implementation="sdpa")
    ng = model.get_submodule("model.language_model.layers.1.ple.ple_embedding.ngram_embedding")

    def _mv(x, dev):
        if torch.is_tensor(x):
            return x.to(dev, non_blocking=True)
        if isinstance(x, (tuple, list)):
            return type(x)(_mv(y, dev) for y in x)
        if isinstance(x, dict):
            return {k: _mv(v, dev) for k, v in x.items()}
        return x
    ng.register_forward_pre_hook(lambda m, a, kw: (_mv(a, "cpu"), _mv(kw, "cpu")), with_kwargs=True)
    ng.register_forward_hook(lambda m, a, out: _mv(out, "cuda:0"))
    devs = {}
    for n, p in model.named_parameters():
        d = devs.setdefault(str(p.device), [0, 0])
        d[0] += 1
        d[1] += p.numel()
    print(json.dumps({"param_devices": {k: {"tensors": v[0], "gparams": round(v[1] / 1e9, 2)} for k, v in devs.items()}}),
          flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                                                                r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                                                                r"mlp\.shared_expert\.(gate|up|down)_proj)"))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(json.dumps({"trainable_params": n_tr, "gpu_gb": round(torch.cuda.memory_allocated(0) / 1e9, 1)}), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    os.makedirs(args.out, exist_ok=True)
    vb = args.vllm

    def publish(step):
        d = os.path.join(args.out, f"step-{step}")
        model.save_pretrained(d)
        try:
            post(vb + "/v1/unload_lora_adapter", {"lora_name": "policy"}, key, timeout=60)
        except Exception:
            pass
        r = post(vb + "/v1/load_lora_adapter", {"lora_name": "policy", "lora_path": f"{args.adapter_prefix}/step-{step}"}, key, timeout=300)
        print(json.dumps({"published": step, "vllm": str(r)[:80]}), flush=True)

    def gen_prompt_ids(msgs):
        return post(vb + "/tokenize", {"model": "policy", "messages": msgs, "add_generation_prompt": True}, key)["tokens"]

    def complete(ids, max_tokens):
        d = post(vb + "/v1/completions", {"model": "policy", "prompt": ids, "max_tokens": max_tokens, "temperature": 1.0,
                                          "skip_special_tokens": False}, key)
        c = d["choices"][0]
        return c.get("text") or "", c.get("finish_reason")

    def rollout(job):
        (repo, name, t), k = job
        msgs = dmenv.messages(repo, t, name)
        try:
            p_ids = gen_prompt_ids(msgs)
            raw, fin = complete(p_ids, args.budget)
            forced = False
            if fin == "length":
                if "</think>" in raw:          # answer had started: let it finish
                    more, _ = complete(p_ids + post(vb + "/tokenize", {"model": "policy", "prompt": raw, "add_special_tokens": False}, key)["tokens"], args.answer_max)
                    raw = raw + more
                else:                          # still reasoning: close it and force the answer
                    forced = True
                    raw = raw + STOP
                    more, _ = complete(p_ids + post(vb + "/tokenize", {"model": "policy", "prompt": raw, "add_special_tokens": False}, key)["tokens"], args.answer_max)
                    raw = raw + more
            raw = raw.split(END)[0]
            answer = raw.split("</think>", 1)[1] if "</think>" in raw else raw
        except Exception as e:  # noqa: BLE001
            return name + ":" + t["sha"], None, 0.0, None, repr(e)[:80], False
        edits = dmenv.parse_edits(answer, dmenv._default_path(t))
        v = dmenv.verify(repo, t, edits=edits)
        return name + ":" + t["sha"], p_ids, float(v["reward"]), raw + END, None, forced

    def logp(ids, n_c):
        out = model(input_ids=ids, logits_to_keep=n_c + 1)
        logits = out.logits[:, :-1].float()
        return torch.log_softmax(logits, -1).gather(-1, ids[:, -n_c:].unsqueeze(-1)).squeeze(-1)

    publish(args.start_step - 1)
    log, t_start = [], time.time()
    for step in range(args.start_step, args.start_step + args.steps):
        if time.time() - t_start > args.hours * 3600:
            print(json.dumps({"stopped": "time cap", "step": step}), flush=True)
            break
        t0 = time.time()
        batch = rng.sample(tasks, args.batch)
        with ThreadPoolExecutor(args.batch * args.group) as ex:
            res = list(ex.map(rollout, [(t, k) for t in batch for k in range(args.group)]))
        groups = {}
        for sha, p_ids, rw, target, err, forced in res:
            groups.setdefault(sha, (p_ids, []))[1].append((rw, target))
        seqs, rewards = [], [r[2] for r in res]
        errors, forced_n = sum(1 for r in res if r[4]), sum(1 for r in res if r[5])
        for sha, (p_ids, outs) in groups.items():
            rs = [o[0] for o in outs]
            mean = sum(rs) / len(rs); std = (sum((x - mean) ** 2 for x in rs) / len(rs)) ** 0.5
            if std < 1e-6 or p_ids is None:
                continue
            for rw, target in outs:
                if target is None:
                    continue
                c_ids = tok(target, add_special_tokens=False)["input_ids"][: args.budget + args.answer_max + 64]
                seqs.append((p_ids, c_ids, (rw - mean) / (std + 1e-4)))
        loss_sum = 0.0
        if seqs:
            model.train(); opt.zero_grad()
            for p, c, a in seqs:
                ids = torch.tensor([p + c], device="cuda:0")
                lp = logp(ids, len(c))
                with torch.no_grad(), model.disable_adapter():
                    rlp = logp(ids, len(c))
                kl = (torch.exp(rlp - lp) - (rlp - lp) - 1).mean()
                loss = (-(a * lp.mean()) + args.beta * kl) / len(seqs)
                loss.backward(); loss_sum += float(loss)
                del ids, lp, rlp
                torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            publish(step)
        mixed = sum(1 for _, (p, o) in groups.items() if len({x[0] for x in o}) > 1)
        log.append({"step": step, "reward_mean": round(sum(rewards) / max(1, len(rewards)), 4), "groups_trained": mixed,
                    "trained_seqs": len(seqs), "errors": errors, "forced": forced_n, "loss": round(loss_sum, 4),
                    "seconds": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        json.dump(log, open(os.path.join(args.out, f"grpo_log_from{args.start_step}.json"), "w"))


if __name__ == "__main__":
    main()
