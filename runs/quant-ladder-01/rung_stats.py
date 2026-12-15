"""Per-run summary for the quant-ladder board: solve rate with a 95% bootstrap CI over tasks, tasks solved at least once,
output tokens per solve, wall-clock hours and GPU energy per solve (from power.csv, GPUs listed in gpus.txt).
Usage: rung_stats.py DIR [DIR ...]  -> one JSON object per line.
DIR holds the episode files (*.jsonl) of one run, and optionally power.csv (nvidia-smi log) and gpus.txt."""
import glob, json, os, random, sys
from datetime import datetime

def stats(d):
    eps = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        eps += [json.loads(l) for l in open(f) if l.strip()]
    if not eps:
        return {"dir": os.path.basename(d), "episodes": 0}
    by = {}
    for e in eps:
        by.setdefault(e["sha"], []).append(e["reward"])
    rates = [sum(v) / len(v) for v in by.values()]
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(rates) for _ in rates) / len(rates) for _ in range(4000))
    solved = sum(e["reward"] for e in eps)
    out = sum(e.get("completion_tokens", 0) for e in eps)
    t0, t1 = min(e["t_start"] for e in eps), max(e["t_end"] for e in eps)
    wh = None
    gp, pw = os.path.join(d, "gpus.txt"), os.path.join(d, "power.csv")
    if os.path.exists(pw):
        gpus = set(open(gp).read().split()) if os.path.exists(gp) else None
        last, j = {}, 0.0
        for line in open(pw):
            p = [x.strip() for x in line.split(",")]
            try:
                ts = datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(); w = float(p[3].split()[0])
            except (ValueError, IndexError):
                continue
            if gpus and p[2] not in gpus and p[1] not in gpus:
                continue
            if p[2] in last and t0 <= ts <= t1 + 60:
                j += w * min(ts - last[p[2]], 120)
            last[p[2]] = ts
        wh = j / 3600 if j else None
    return {"dir": os.path.basename(d), "tasks": len(by), "episodes": len(eps), "solved": solved,
            "solved_pct": round(100 * solved / len(eps), 1), "ci_lo": round(100 * boots[100], 1),
            "ci_hi": round(100 * boots[3899], 1), "tasks_solved_once": sum(1 for v in by.values() if any(v)),
            "out_tokens_per_solve": round(out / solved) if solved else None,
            "wh_per_solve": round(wh / solved, 1) if wh and solved else None, "wall_hours": round((t1 - t0) / 3600, 2),
            "date": datetime.utcfromtimestamp(t1).strftime("%Y-%m-%d")}

if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(stats(d)))
