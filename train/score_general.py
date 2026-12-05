"""Score diag_general25.py outputs (HumanEval, GSM8K, RewardBench) for stock and a trained model, paired bootstrap.
HumanEval code runs in a network-less container.
Usage: score_general.py DIR_STOCK DIR_MODEL"""
import json, os, re, subprocess, sys, tempfile, random, collections
ds, dg = sys.argv[1:3]
gold = json.load(open(f"{ds}/gold.json"))

def load(d, name): return {r["id"]: r for r in map(json.loads, open(f"{d}/{name}.jsonl"))}

def num(s):
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", s or "")
    if not m: m = re.findall(r"(-?[\d,]*\.?\d+)", s or "")
    if not m: return None
    try: return float(m[-1].replace(",", ""))
    except ValueError: return None

def gsm(d):
    out = load(d, "gsm8k"); res = {}
    for g in gold["gsm8k"]:
        v = num(out[g["id"]]["text"]); res[g["id"]] = int(v is not None and abs(v - float(g["answer"].replace(",", ""))) < 1e-6)
    return res

def rb(d):
    out = load(d, "rewardbench"); res = {}
    for g in gold["rewardbench"]:
        t = (out[g["id"]]["text"] or "").strip()
        m = re.findall(r"\b([AB])\b", t)
        res[g["id"]] = int(bool(m) and m[-1] == g["label"])
    return res

def he(d):
    out = load(d, "humaneval"); tmp = tempfile.mkdtemp(prefix="he-")
    for g in gold["humaneval"]:
        t = out[g["id"]]["text"] or ""
        blocks = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
        code = blocks[-1] if blocks else t
        # always keep the prompt (its helper functions, e.g. encode_shift); the answer then redefines the function
        code = g["prompt"] + "\n    pass\n\n" + code
        name = g["id"].replace("/", "_")
        open(f"{tmp}/{name}.py", "w").write(code + "\n\n" + g["test"] + f"\n\ncheck({g['entry_point']})\n")
    runner = ("import subprocess,glob,json,os\nr={}\nfor f in sorted(glob.glob('/w/*.py')):\n"
              "  try:\n    p=subprocess.run(['python3',f],capture_output=True,timeout=15);r[os.path.basename(f)]=int(p.returncode==0)\n"
              "  except Exception: r[os.path.basename(f)]=0\nprint(json.dumps(r))\n")
    open(f"{tmp}/_run.txt", "w").write(runner)
    p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "4g", "-v", f"{tmp}:/w:ro",
                        "--entrypoint", "python3", "vllm/vllm-openai:qwen4-x86_64-cu132", "-c", runner],
                       capture_output=True, text=True, timeout=3600)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    return {g["id"]: r.get(g["id"].replace("/", "_") + ".py", 0) for g in gold["humaneval"]}

def boot(a, b, keys, n=10000):
    rng = random.Random(24); d = [b[k] - a[k] for k in keys]; m = len(d)
    s = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * s[int(.025 * n)], 100 * s[int(.975 * n)]

for name, f in [("HumanEval (164, pass@1)", he), ("GSM8K (300)", gsm), ("RewardBench (400 pairs)", rb)]:
    a, b = f(ds), f(dg); keys = sorted(a)
    lo, hi = boot(a, b, keys)
    up = sum(b[k] > a[k] for k in keys); dn = sum(b[k] < a[k] for k in keys)
    print(f"{name:26s} stock {100*sum(a.values())/len(a):5.1f}%  model {100*sum(b.values())/len(b):5.1f}%  "
          f"diff {100*(sum(b.values())-sum(a.values()))/len(a):+5.1f} [{lo:+.1f}, {hi:+.1f}]  flips +{up}/-{dn}")
for d, lab in [(ds, "stock"), (dg, "model")]:
    for name in ["humaneval", "gsm8k", "rewardbench"]:
        o = list(load(d, name).values())
        print(f"  {lab:5s} {name:11s} forced {100*sum(r['forced'] for r in o)/len(o):3.0f}%  mean tokens {sum(r['completion_tokens'] for r in o)/len(o):5.0f}  errors {sum(1 for r in o if r['error'])}")
