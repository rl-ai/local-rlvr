"""Sequential power check on held-out commits (Ray 2026-12-05: "run experiments to stat sig unless we're failing early").

Measure: per-commit pass rate over every answer sampled at T=1.0 (the original 4 per commit plus 4 per extra batch),
model minus stock, paired bootstrap over the 99 predeclared commits (more-itertools restricted to run 23's 37).
Stopping rule, fixed before the first extra batch: at look k of at most 4, a comparison is decided when its
98.75% CI (0.05 / 4 looks) lies wholly above or wholly below its bar; decided comparisons get no more answers.

  seq25.py LOOK ORIG37 BAR_SPEC...     BAR_SPEC = name:bar:file_glob[,file_glob]  (stock is name "stock")
Prints one line per comparison and writes the still-open model names to stdout's last line ("open: a b").
"""
import collections, glob, json, random, sys

look, o37 = int(sys.argv[1]), sys.argv[2]
orig37 = {json.loads(l)["sha"] for l in open(o37)}
specs = [s.split(":", 2) for s in sys.argv[3:]]


def rates(globs):
    acc = collections.defaultdict(list)
    for g in globs.split(","):
        for f in glob.glob(g):
            repo = f.rsplit("/", 1)[1].split("-", 1)[0]
            for l in open(f):
                r = json.loads(l)
                if repo == "mi" and r["sha"] not in orig37:
                    continue
                acc[(repo, r["sha"])].append(r.get("reward") or 0)
    return {k: sum(v) / len(v) for k, v in acc.items()}, sum(len(v) for v in acc.values())


def ci(a, b, level, n=10000):
    keys = sorted(set(a) & set(b)); d = [a[k] - b[k] for k in keys]; rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    t = (1 - level) / 2
    return len(keys), sum(d) / len(d), bs[int(t * n)], bs[int((1 - t) * n) - 1]


stock, n_s = rates([s for s in specs if s[0] == "stock"][0][2])
still = []
for name, bar, globs in specs:
    if name == "stock":
        continue
    m, n_m = rates(globs)
    bar = float(bar) / 100
    k, d, lo, hi = ci(m, stock, 0.9875)
    _, _, lo95, hi95 = ci(m, stock, 0.95)
    state = "above bar" if lo > bar else "below bar" if hi < bar else "open"
    print(f"look {look} {name} vs stock: commits {k}, answers {n_m}/{n_s}, diff {d*100:+.1f}  98.75% CI [{lo*100:+.1f}, {hi*100:+.1f}]"
          f"  95% CI [{lo95*100:+.1f}, {hi95*100:+.1f}]  bar {bar*100:+.0f}: {state}", flush=True)
    if state == "open":
        still.append(name)
print("open: " + " ".join(still))
