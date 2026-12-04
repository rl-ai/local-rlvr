"""Run 24 diagnostics outside the held-out commits: HumanEval (code), GSM8K (math), RewardBench (judging).
Same generation as the run 24 eval (budget-forced: 2048 reasoning tokens, then a forced answer), greedy, one answer each.
Usage: diag_general.py URL MODEL OUTDIR [BUDGET]"""
import json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.expanduser("~/workspaces/build/dmenv"))
from dm import client
import pandas as pd

url, model, out = sys.argv[1:4]
BUDGET = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
D = os.path.expanduser("~/workspaces/build/diag24/data")
key = os.environ.get("DM_API_KEY")
os.makedirs(out, exist_ok=True)

def call(msg, answer_tokens=2048):
    try:
        r = client.call(url, model, [{"role": "user", "content": msg}], BUDGET, answer_tokens, api_key=key, temperature=0)
        return r["text"], r["forced"], r["completion_tokens"], None
    except Exception as e:
        return "", False, 0, repr(e)[:200]

def run(name, items, make, answer_tokens):
    def one(it):
        t, f, ct, err = call(make(it), answer_tokens)
        return {"id": it["id"], "text": t, "forced": f, "completion_tokens": ct, "error": err}
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(one, items))
    with open(f"{out}/{name}.jsonl", "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")
    print(name, "done", len(res), "errors", sum(1 for r in res if r["error"]), flush=True)

# HumanEval: all 164
he = [json.loads(l) for l in open(f"{D}/humaneval/humaneval.jsonl")]
for h in he: h["id"] = h["task_id"]
run("humaneval", he, lambda h: "Complete the following Python function. Reply with the complete function (including the "
    "signature and any imports it needs) in one ```python code block.\n\n" + h["prompt"], 2048)

# GSM8K: fixed sample of 300 test problems
g = pd.read_parquet(f"{D}/gsm8k/main/test-00000-of-00001.parquet").to_dict("records")
g = random.Random(24).sample(g, 300)
for i, x in enumerate(g): x["id"] = f"gsm8k-{i}"
run("gsm8k", g, lambda x: x["question"] + "\n\nSolve the problem. End your reply with a final line of the form 'Answer: <number>'.", 1024)

# RewardBench: fixed sample of 400 pairs (one order each)
rb = [json.loads(l) for l in open(f"{D}/rewardbench.jsonl")]
rb = [r for r in rb if r["item_id"].endswith("-ab")]
rb = random.Random(24).sample(rb, 400)
for r in rb: r["id"] = r["item_id"]
run("rewardbench", rb, lambda r: r["payload"]["question"] + "\n\nResponse A:\n" + r["payload"]["answer_a"] +
    "\n\nResponse B:\n" + r["payload"]["answer_b"] + "\n\nWhich response is better? Answer with exactly one letter: A or B.", 256)
json.dump({"gsm8k": [{"id": x["id"], "answer": x["answer"].split("####")[-1].strip()} for x in g],
           "rewardbench": [{"id": r["id"], "label": r["expected"]["label"]} for r in rb],
           "humaneval": [{"id": h["id"], "test": h["test"], "entry_point": h["entry_point"], "prompt": h["prompt"]} for h in he]},
          open(f"{out}/gold.json", "w"))
print("all done", flush=True)
