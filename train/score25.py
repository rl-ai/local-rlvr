"""Run 25 Q1/Q2: per-task pass rate, model minus stock, paired bootstrap over tasks (10,000).
Usage: score25.py EVAL_DIR RUN23_HELDOUT_ANSWERS (the run 23 file whose commits define the 37 more-itertools held-out set)"""
import json, glob, random, sys, collections
d = sys.argv[1]
orig37 = {json.loads(l)["sha"] for l in open(sys.argv[2])}  # run 23's held-out more-itertools commits
def items(cond, kinds):
    res = collections.defaultdict(list)
    for repo in ("ct", "md", "mi", "tl"):
        for k in kinds:
            p = f"{d}/{repo}-{cond}-{k}.jsonl"
            for l in open(p):
                r = json.loads(l)
                if repo == "mi" and k != "train8" and r["sha"] not in orig37: continue
                res[(repo, r["sha"])].append(r.get("reward") or 0)
    return {k: sum(v)/len(v) for k, v in res.items()}, res
def boot(a, b, n=10000):
    keys = sorted(set(a) & set(b)); diffs = [a[k]-b[k] for k in keys]; rng = random.Random(0)
    m = sum(diffs)/len(diffs); bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)/len(diffs) for _ in range(n))
    return len(keys), sum(b[k] for k in keys)/len(keys), sum(a[k] for k in keys)/len(keys), m, bs[int(.025*n)], bs[int(.975*n)-1]
for name, kinds in (("Q1 held-out", ("greedy-p1", "greedy-p2", "t10")), ("Q2 training pool", ("train8",))):
    s, raw = items("stock", kinds)
    for g in ("g100", "g200"):
        a, rawg = items(g, kinds)
        n, ps, pg, m, lo, hi = boot(a, s)
        per = {r: f'{sum(a[k] for k in a if k[0]==r)/max(1,sum(1 for k in a if k[0]==r)):.3f}/{sum(s[k] for k in s if k[0]==r)/max(1,sum(1 for k in s if k[0]==r)):.3f}' for r in ("ct","md","mi","tl")}
        print(f"{name} {g}: items {n} answers/item {len(next(iter(rawg.values())))} stock {ps:.1%} {g} {pg:.1%} diff {m*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]  per repo {g}/stock {per}")
