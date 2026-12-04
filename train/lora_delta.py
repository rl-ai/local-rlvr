"""Size of the weight change a LoRA adapter makes: ||scale * B @ A||_F per module, relative to the base weight's norm.
Usage: lora_delta.py ADAPTER_DIR [ADAPTER_DIR ...]  (base read from adapter_config base path or BASE env)"""
import json, os, sys, re, collections, torch
from safetensors import safe_open
BASE = os.environ.get("BASE", os.path.expanduser("~/workspaces/build/sft/models/qwen3.8-27b-hf"))
idx = json.load(open(f"{BASE}/model.safetensors.index.json"))["weight_map"]
base_norm_cache = {}
def base_norm(name):
    if name not in base_norm_cache:
        with safe_open(f"{BASE}/{idx[name]}", "pt") as f:
            base_norm_cache[name] = f.get_tensor(name).float().norm().item()
    return base_norm_cache[name]
for ad in sys.argv[1:]:
    cfg = json.load(open(f"{ad}/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
    t = {}
    with safe_open(f"{ad}/adapter_model.safetensors", "pt") as f:
        for k in f.keys(): t[k] = f.get_tensor(k).float()
    by_type = collections.defaultdict(list); by_layer = collections.defaultdict(list); rows = []
    for k in t:
        if ".lora_A." not in k: continue
        A, Bm = t[k], t[k.replace("lora_A", "lora_B")]
        d = scale * torch.sqrt(torch.trace((Bm.T @ Bm) @ (A @ A.T))).item()
        mod = k.split(".lora_A.")[0].replace("base_model.model.", "")
        bname = mod + ".weight"
        if bname not in idx:
            alt = [n for n in idx if n.endswith(mod.split("model.", 1)[-1] + ".weight")]
            bname = alt[0] if alt else None
        rel = d / base_norm(bname) if bname else float("nan")
        typ = mod.split(".")[-1]; layer = int(re.search(r"layers\.(\d+)\.", mod).group(1)) if "layers." in mod else -1
        by_type[typ].append(rel); by_layer[layer].append(rel); rows.append((rel, mod))
    print(f"== {ad}  (r={cfg['r']}, alpha={cfg['lora_alpha']}, modules={len(rows)})")
    allr = [r for r, _ in rows]
    print(f"  relative change ||dW||/||W||: mean {100*sum(allr)/len(allr):.3f}%  max {100*max(allr):.3f}%")
    for typ, v in sorted(by_type.items(), key=lambda x: -sum(x[1]) / len(x[1])):
        print(f"  {typ:12s} mean {100*sum(v)/len(v):.3f}%  (n={len(v)})")
    L = sorted(by_layer)
    thirds = [L[:len(L)//3], L[len(L)//3:2*len(L)//3], L[2*len(L)//3:]]
    for name, ls in zip(["early", "middle", "late"], thirds):
        v = [x for l in ls for x in by_layer[l]]
        print(f"  {name} layers {ls[0]}-{ls[-1]}: mean {100*sum(v)/len(v):.3f}%")
    print("  largest:", ", ".join(f"{m.split('layers.')[-1]} {100*r:.3f}%" for r, m in sorted(rows, reverse=True)[:5]))
