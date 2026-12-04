#!/usr/bin/env python3
"""Run 26: LoRA SFT of a student on teacher-verified solutions, data-parallel across GPUs (torchrun).

  torchrun --nproc_per_node 2 sft26.py --kind qwen4 --base B --data D.jsonl --out O     # multi-GPU
  python sft26.py --kind qwen4 --base B --data D.jsonl --out O                           # 1-GPU baseline
(same --global-batch either way: one rank runs all 8 sequences, two ranks run 4 each, so the updates match)

Data rows: {"messages": [...], "answer": "<edits>", "task": "repo:sha", "teacher": "kimi"|"deepseek"}. The student
sees its own chat template's generation prompt; when that opens a reasoning block, the block is closed empty and the
loss covers only the answer and the end token (the teachers' reasoning is not recorded, so none is distilled).

Data parallel by hand instead of DistributedDataParallel: the base model is frozen, so only the LoRA gradients
(~19M params) are flattened into one buffer and all-reduced once per optimizer step. That makes the sync time a
separate, measured number (gate G2) and keeps DDP's hooks off a 35B-parameter module tree.

Qwen4's n-gram (PLE) table (20.5B params, 41 GB BF16, 128 shards) stays in host RAM as one memory-mapped copy of
the checkpoint shared by every rank through the page cache; ranks load one after another so only one private copy
exists at any time.

Per-step log (rank 0): loss, trained tokens (all ranks), step seconds, sync seconds, tokens/s. Checkpoints hold the
adapter, the optimizer state and the step, so a killed run resumes where it stopped (gate G4).
"""
import argparse, json, math, os, random, struct, sys, time

QWEN4_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|"
                 r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.(gate|up|down)_proj)")
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def safetensors_mmap(path, name):
    """A read-only tensor backed by the checkpoint file (no private copy)."""
    import numpy as np, torch
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))[name]
    a, b = meta["data_offsets"]
    np_dt, t_dt = {"BF16": (np.int16, torch.bfloat16), "F16": (np.float16, torch.float16),
                   "F32": (np.float32, torch.float32)}[meta["dtype"]]
    arr = np.memmap(path, dtype=np_dt, mode="r", offset=8 + n + a, shape=tuple(meta["shape"]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # non-writable numpy buffer: fine, the table is frozen
        t = torch.from_numpy(arr)
    return t.view(t_dt) if t_dt == torch.bfloat16 else t


def share_ple(model, base):
    """Swap every PLE shard's private CPU copy for a memory-mapped view of the checkpoint."""
    import gc, torch
    ix = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    ng = model.get_submodule(PLE)
    swapped = 0
    for pname in list(ng._parameters):
        full = f"{PLE}.{pname}"
        if full not in ix:
            continue
        t = safetensors_mmap(os.path.join(base, ix[full]), full)
        assert tuple(t.shape) == tuple(ng._parameters[pname].shape), full
        ng._parameters[pname] = torch.nn.Parameter(t, requires_grad=False)
        swapped += t.numel()
    gc.collect()
    return swapped


def load_student(args, device):
    import torch
    from transformers import AutoTokenizer
    if args.kind == "qwen4":
        import transformers.modeling_utils as _mu
        from transformers import AutoModelForImageTextToText
        _mu.accelerate_dispatch = lambda *a, **k: None   # run 25: the dispatch would move the CPU table to the GPU
        model = AutoModelForImageTextToText.from_pretrained(
            args.base, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": device, PLE: "cpu"})
        ng = model.get_submodule(PLE)

        def _mv(x, dev):
            if torch.is_tensor(x):
                return x.to(dev, non_blocking=True)
            if isinstance(x, (tuple, list)):
                return type(x)(_mv(y, dev) for y in x)
            if isinstance(x, dict):
                return {k: _mv(v, dev) for k, v in x.items()}
            return x
        ng.register_forward_pre_hook(lambda m, a, kw: (_mv(a, "cpu"), _mv(kw, "cpu")), with_kwargs=True)
        ng.register_forward_hook(lambda m, a, out: _mv(out, device))
        shared = share_ple(model, args.base) if args.share_ple else 0
        tok = AutoTokenizer.from_pretrained(os.path.join(args.base, "tokenizer-compat"))
        targets = args.targets or QWEN4_TARGETS
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": device},
                                                     trust_remote_code=True)
        shared = 0
        tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
        targets = args.targets
        if not targets:
            sys.exit("--targets is required for --kind causal (a regex over module names)")
    return model, tok, targets, shared


def encode(tok, row, max_len):
    """(input ids, number of trailing target tokens). Target = answer + end token after an empty reasoning block."""
    prompt = tok.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=False)
    if prompt.rstrip().endswith("<think>"):
        prompt = prompt.rstrip() + "\n\n</think>\n\n"
    end = "<|im_end|>" if "<|im_end|>" in prompt else (tok.eos_token or "")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(row["answer"].strip() + end, add_special_tokens=False)["input_ids"]
    if len(p) + len(c) > max_len:
        return None
    return p + c, len(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["qwen4", "causal"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="", help="LoRA target regex (default: run 25's for qwen4)")
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--global-batch", type=int, default=8, help="sequences per optimizer step, all ranks together")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (scaling/equivalence tests)")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --out")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--no-share-ple", dest="share_ple", action="store_false")
    args = ap.parse_args()

    import torch
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local}"
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device(device))
    if args.global_batch % world:
        sys.exit("--global-batch must be a multiple of the number of ranks")
    per_rank = args.global_batch // world

    def log(obj):
        if rank == 0:
            print(json.dumps(obj), flush=True)

    # ---- load one rank at a time: only one private copy of the PLE table exists at once
    t_load = time.time()
    for r in range(world):
        if r == rank:
            model, tok, targets, shared = load_student(args, device)
        if world > 1:
            dist.barrier()
    log({"loaded_s": round(time.time() - t_load), "ple_shared_gparams": round(shared / 1e9, 2), "world": world})

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             task_type="CAUSAL_LM", target_modules=targets))
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    rows = [json.loads(l) for l in open(args.data)]
    data = []
    for r_ in rows:
        e = encode(tok, r_, args.max_len)
        if e:
            data.append(e)
    dropped = len(rows) - len(data)
    steps_per_epoch = max(1, len(data) // args.global_batch)
    total = max(1, math.ceil(args.epochs * steps_per_epoch))
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log({"trainable_params": n_tr, "examples": len(data), "dropped_too_long": dropped, "steps": total,
         "global_batch": args.global_batch, "per_rank": per_rank,
         "gpu_gb": round(torch.cuda.memory_allocated(local) / 1e9, 1)})

    # ---- deterministic order: every rank computes the same permutation, then takes its slice of each batch
    def order(epoch):
        idx = list(range(len(data)))
        random.Random(args.seed + epoch).shuffle(idx)
        return idx

    start = 1
    os.makedirs(args.out, exist_ok=True)
    if args.resume:
        cks = sorted((int(d.split("-")[1]), d) for d in os.listdir(args.out) if d.startswith("ckpt-"))
        if cks:
            s, d = cks[-1]
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(os.path.join(args.out, d, "adapter_model.safetensors"),
                                                       device=device))
            st = torch.load(os.path.join(args.out, d, "trainer.pt"), map_location=device, weights_only=False)
            opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            start = s + 1
            log({"resumed_from": s})

    def save(step, final=False):
        if rank == 0:
            d = os.path.join(args.out, "final" if final else f"ckpt-{step}")
            model.save_pretrained(d)
            if not final:
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step},
                           os.path.join(d, "trainer.pt"))
        if world > 1:
            dist.barrier()

    flat = torch.zeros(n_tr, dtype=torch.float32, device=device)
    model.train()
    hist = []
    for step in range(start, total + 1):
        t0 = time.time()
        epoch, k = divmod(step - 1, steps_per_epoch)
        batch = order(epoch)[k * args.global_batch:(k + 1) * args.global_batch]
        mine = batch[rank * per_rank:(rank + 1) * per_rank]
        opt.zero_grad(set_to_none=False)
        loss_sum, toks = 0.0, 0
        for i in mine:
            ids, n_c = data[i]
            x = torch.tensor([ids], device=device)
            out = model(input_ids=x, logits_to_keep=n_c + 1)
            logits = out.logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, x[:, -n_c:].unsqueeze(-1)).squeeze(-1)
            loss = -lp.mean() / args.global_batch          # mean over sequences of the global batch
            loss.backward()
            loss_sum += float(loss); toks += n_c
            del x, out, logits, lp
        torch.cuda.synchronize(local)
        t_sync = time.time()
        if world > 1:
            off = 0
            for p in params:
                n = p.numel(); flat[off:off + n].copy_(p.grad.reshape(-1)); off += n
            dist.all_reduce(flat)
            off = 0
            for p in params:
                n = p.numel(); p.grad.copy_(flat[off:off + n].view_as(p.grad)); off += n
            stats = torch.tensor([loss_sum, float(toks)], device=device)
            dist.all_reduce(stats)
            loss_sum, toks = float(stats[0]), int(stats[1])
            torch.cuda.synchronize(local)
        sync_s = time.time() - t_sync
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        dt = time.time() - t0
        rec = {"step": step, "loss": round(loss_sum, 5), "tokens": toks, "seconds": round(dt, 2),
               "sync_s": round(sync_s, 3), "tok_s": round(toks / dt, 1), "lr": sched.get_last_lr()[0]}
        hist.append(rec); log(rec)
        if step % args.save_every == 0:
            save(step)
    save(total, final=True)
    if rank == 0:
        json.dump(hist, open(os.path.join(args.out, f"sft_log_from{start}.json"), "w"))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
