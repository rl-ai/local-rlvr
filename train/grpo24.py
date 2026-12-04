#!/usr/bin/env python3
"""Run 24: GRPO on difficulty-filtered tasks from four libraries (dm env tasks; reward = each commit's own tests).
Adapted from run 23's grpo_code.py: prompts, edit parsing and reward come from dm.env; generation is codeenv.generate.

Policy = stock Qwen3.8-27B (QLoRA, 4-bit base on GPU0) + a fresh LoRA on q/k/v/o. vLLM on GPU1 serves the bf16 base
with the current adapter hot-loaded as "policy". Each step:
  1. take B training tasks; sample G answers per task with the eval's exact generation (reasoning budget, then the
     answer is forced), temperature 1.0;
  2. reward = 1 if every FAIL_TO_PASS test passes and no PASS_TO_PASS test breaks, else 0 (codeenv.verify);
  3. group-normalized advantage; groups with identical rewards are skipped;
  4. one on-policy update: -mean(A * mean token logp) + beta * KL(policy || base), k3 estimator;
  5. save the adapter and hot-load it for the next step.
Prints counts and rewards only.
"""
import argparse, json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codeenv  # noqa: E402  (generate only)
sys.path.insert(0, os.path.expanduser("~/workspaces/build/dmenv"))
from dm import env as dmenv  # noqa: E402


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
    ap.add_argument("--qualifying", required=True)   # run24/qualifying.json
    ap.add_argument("--repos", required=True)        # folder holding <repo>/ and <repo>-tasks.jsonl
    ap.add_argument("--out", required=True)          # adapter root on disk
    ap.add_argument("--adapter-prefix", default="/adapters")  # the same root as mounted in the vLLM container
    ap.add_argument("--vllm", default="http://127.0.0.1:18191")
    ap.add_argument("--steps", type=int, default=20); ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--init-adapter", default="")   # resume: start from this adapter's weights (optimizer state is fresh)
    ap.add_argument("--start-step", type=int, default=1)
    ap.add_argument("--budget", type=int, default=2048); ap.add_argument("--answer-max", type=int, default=4096)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    import transformers as tf
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

    key = open(os.environ.get("RLVR_KEY_FILE", os.path.expanduser("~/.config/rlvr/key"))).read().strip()
    os.environ["API_KEY"] = key
    qual = json.load(open(args.qualifying))
    want = {(q["repo"], q["sha"]) for q in qual}
    tasks = []
    for name in sorted({q["repo"] for q in qual}):
        repo = os.path.join(args.repos, name)
        for l in open(os.path.join(args.repos, name + "-tasks.jsonl")):
            t = json.loads(l)
            if (name, t["sha"]) in want and t.get("split") == "train":
                tasks.append((repo, name, t))
    print(json.dumps({"tasks": len(tasks)}), flush=True)
    rng = random.Random(20261202 + args.start_step - 1)  # a resumed run draws new batches
    tok = AutoTokenizer.from_pretrained(args.base)
    arch = (AutoConfig.from_pretrained(args.base).architectures or ["AutoModelForCausalLM"])[0]
    model = getattr(tf, arch).from_pretrained(
        args.base, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                          bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        device_map="cuda:0", attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    os.makedirs(args.out, exist_ok=True)
    end_tok = "<|im_end|>\n"

    def publish(step):
        d = os.path.join(args.out, f"step-{step}")
        model.save_pretrained(d)
        try:
            post(args.vllm + "/v1/unload_lora_adapter", {"lora_name": "policy"}, key, timeout=60)
        except Exception:
            pass
        r = post(args.vllm + "/v1/load_lora_adapter", {"lora_name": "policy", "lora_path": f"{args.adapter_prefix}/step-{step}"}, key, timeout=300)
        print(json.dumps({"published": step, "vllm": str(r)[:80]}), flush=True)

    def rollout(job):
        (repo, name, t), k = job
        msgs = dmenv.messages(repo, t, name)
        try:
            g = codeenv.generate(args.vllm, "policy", msgs, args.budget, args.answer_max, key, temperature=1.0)
        except Exception as e:  # noqa: BLE001
            return name + ":" + t["sha"], msgs, 0.0, None, repr(e)[:80]
        edits = dmenv.parse_edits(g["text"], dmenv._default_path(t))
        v = dmenv.verify(repo, t, edits=edits)
        sep = codeenv.STOP_LINE if g["forced"] else "\n</think>\n\n"
        target = "<think>\n" + g["reasoning"].strip() + sep + g["text"].strip() + end_tok
        return name + ":" + t["sha"], msgs, float(v["reward"]), target, None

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
        for sha, msgs, rw, target, err in res:
            groups.setdefault(sha, (msgs, []))[1].append((rw, target))
        seqs, rewards, errors = [], [r[2] for r in res], sum(1 for r in res if r[4])
        for sha, (msgs, outs) in groups.items():
            rs = [o[0] for o in outs]
            mean = sum(rs) / len(rs); std = (sum((x - mean) ** 2 for x in rs) / len(rs)) ** 0.5
            if std < 1e-6:
                continue
            p_ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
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
                seq_lp = lp.mean()
                kl = (torch.exp(rlp - lp) - (rlp - lp) - 1).mean()
                loss = (-(a * seq_lp) + args.beta * kl) / len(seqs)
                loss.backward(); loss_sum += float(loss)
                del ids, lp, rlp
                torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            publish(step)
        log.append({"step": step, "reward_mean": sum(rewards) / max(1, len(rewards)), "groups_trained": len({s for s in groups} ) - sum(
            1 for _, (m, o) in groups.items() if len({x[0] for x in o}) == 1), "trained_seqs": len(seqs), "errors": errors,
            "loss": round(loss_sum, 4), "seconds": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        json.dump(log, open(os.path.join(args.out, f"grpo_log_from{args.start_step}.json"), "w"))


if __name__ == "__main__":
    main()
