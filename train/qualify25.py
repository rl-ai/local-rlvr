"""Run 25 step 1: keep training tasks that stock Qwen4 solves 1-7 times out of 8. Usage: qualify25.py OUTDIR"""
import json, os, sys, collections
out = sys.argv[1]
R = os.path.expanduser("~/workspaces/build/repos")
q, per = [], {}
for repo, t in [("more-itertools", "mi"), ("markdown", "md"), ("cachetools", "ct"), ("tomli", "tl")]:
    acc = collections.defaultdict(list)
    for l in open(f"{out}/{t}-stock-train8.jsonl"):
        r = json.loads(l); acc[r["sha"]].append(r["reward"])
    c = collections.Counter()
    for sha, v in acc.items():
        p = sum(v)
        c["never" if p == 0 else "always" if p == len(v) else "mixed"] += 1
        if 0 < p < len(v):
            q.append({"repo": repo, "sha": sha, "pass": p, "n": len(v)})
    per[repo] = dict(c, total=len(acc))
json.dump(q, open(f"{out}/qualifying25.json", "w"))
print(json.dumps({"qualifying": len(q), "per_repo": per}))
