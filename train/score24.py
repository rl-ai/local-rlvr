"""Run 24 gates. Per task: mean reward over 2 greedy + 4 sampled answers. Paired bootstrap over tasks.
more-itertools restricted to the original 37 held-out commits from run 23."""
import json, os, random, collections
B = os.path.expanduser("~/workspaces/build")
R24 = f"{B}/repos/run24"
orig37 = {json.loads(l)["sha"] for l in open(f"{B}/codedemo/run23/g100-t06.jsonl")}
def load(prefix, model):
    acc = collections.defaultdict(list)
    for f in [f"{prefix}-{model}-greedy-p1", f"{prefix}-{model}-greedy-p2", f"{prefix}-{model}-t06"]:
        for l in open(f"{R24}/{f}.jsonl"):
            r = json.loads(l); acc[r["sha"]].append(r["reward"])
    return {k: sum(v) / len(v) for k, v in acc.items()}
def boot(diffs, n=10000):
    rng = random.Random(24); m = len(diffs)
    s = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]
res = {}; alld = []
for p, name in [("mi", "more-itertools"), ("md", "markdown"), ("ct", "cachetools"), ("tl", "tomli")]:
    st, g = load(p, "stock"), load(p, "g24")
    keys = sorted(set(st) & set(g))
    if p == "mi":
        keys = [k for k in keys if k in orig37]
    d = [g[k] - st[k] for k in keys]
    alld += d
    lo, hi = boot(d)
    res[name] = (len(keys), 100 * sum(st[k] for k in keys) / len(keys), 100 * sum(g[k] for k in keys) / len(keys),
                 100 * sum(d) / len(d), 100 * lo, 100 * hi)
lo, hi = boot(alld)
st_all = None
print("lib            n  stock   g100   diff   95% CI")
for k, v in res.items():
    print(f"{k:13s} {v[0]:3d}  {v[1]:5.1f}  {v[2]:5.1f}  {v[3]:+5.1f}  [{v[4]:+.1f}, {v[5]:+.1f}]")
print(f"ALL 99        {len(alld):3d}                {100*sum(alld)/len(alld):+5.1f}  [{100*lo:+.1f}, {100*hi:+.1f}]")
steps = [json.loads(l) for l in open(f"{B}/codedemo/run24-train.log") if l.startswith('{"step')]
mixed = sum(s["groups_trained"] >= 4 for s in steps)
print(f"S2: steps={len(steps)} with >=4 of 8 mixed groups: {mixed} ({100*mixed/len(steps):.0f}%)")
print("orig37 found:", len(orig37))
