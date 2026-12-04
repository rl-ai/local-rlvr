#!/usr/bin/env python3
"""Run 26 data: teacher answers -> SFT sets, as pre-registered (runs/26-teacher-student-matrix.md).

  python3 build26.py --teacher kimi=OUT_DIR --teacher deepseek=OUT_DS_DIR --repos REPOS --out DATA_DIR

Each teacher dir holds dm env run outputs named mi-a, mi-b (more-itertools), md (markdown), ct (cachetools),
tl (tomli). Keeps answers the commit's own tests pass (reward 1), dedupes identical answers per task, keeps at most
--cap per task per teacher (seeded), and writes:
  <teacher>.jsonl        one per teacher (cells Q-K, Q-D, N-K, N-D)
  pooled.jsonl           size-matched to the larger single-teacher set, balanced per task (cells Q-KD, N-KD)
  pooled-full.jsonl      every kept answer from every teacher (secondary cell KD-full)
  coverage.json          tasks solved by each teacher only, by both, by neither (gate G5)
Training split only; a held-out task in the inputs is an error.
"""
import argparse, glob, json, os, random, sys

sys.path.insert(0, os.path.expanduser("~/workspaces/build/dmenv"))
from dm import env as dmenv  # noqa: E402

FILES = {"mi-a": "more-itertools", "mi-b": "more-itertools", "md": "markdown", "ct": "cachetools", "tl": "tomli"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="append", required=True, help="name=dir")
    ap.add_argument("--repos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261204)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks = {}
    for repo in set(FILES.values()):
        for l in open(os.path.join(a.repos, f"{repo}-tasks.jsonl")):
            t = json.loads(l)
            tasks[(repo, t["sha"])] = t

    kept, attempted = {}, {}
    for spec in a.teacher:
        name, d = spec.split("=", 1)
        by_task = {}
        for short, repo in FILES.items():
            p = os.path.join(d, short + ".jsonl")
            if not os.path.exists(p):
                print(f"warning: {p} missing", file=sys.stderr)
                continue
            for l in open(p):
                r = json.loads(l)
                t = tasks[(repo, r["sha"])]
                if t.get("split") != "train":
                    sys.exit(f"held-out task {repo}:{r['sha']} in teacher output {p}")
                key = f"{repo}:{r['sha']}"
                attempted.setdefault(name, set()).add(key)
                if r.get("reward") == 1 and (r.get("text") or "").strip():
                    by_task.setdefault(key, {})[r["text"].strip()] = (repo, t)
        rows = []
        for key in sorted(by_task):
            answers = sorted(by_task[key])
            rng.shuffle(answers)
            for ans in answers[: a.cap]:
                repo, t = by_task[key][ans]
                rows.append({"messages": dmenv.messages(os.path.join(a.repos, repo), t, repo), "answer": ans,
                             "task": key, "teacher": name})
        kept[name] = rows

    os.makedirs(a.out, exist_ok=True)

    def write(fn, rows):
        with open(os.path.join(a.out, fn), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    for name, rows in kept.items():
        write(f"{name}.jsonl", rows)
    names = sorted(kept)
    full = [r for n in names for r in kept[n]]
    write("pooled-full.jsonl", full)
    # size-matched pool: round-robin over tasks, alternating teachers within a task, until N = larger single set
    n_match = max(len(v) for v in kept.values())
    per_task = {}
    for n in names:
        for r in kept[n]:
            per_task.setdefault(r["task"], {}).setdefault(n, []).append(r)
    queues = {}
    for task, by_t in per_task.items():
        q, i = [], 0
        while any(by_t.values()):
            n = names[i % len(names)]; i += 1
            if by_t.get(n):
                q.append(by_t[n].pop(0))
        queues[task] = q
    order = sorted(queues); rng.shuffle(order)
    pooled = []
    while len(pooled) < n_match and any(queues.values()):
        for task in order:
            if queues[task] and len(pooled) < n_match:
                pooled.append(queues[task].pop(0))
    write("pooled.jsonl", pooled)

    solved = {n: {r["task"] for r in kept[n]} for n in names}
    allt = set().union(*attempted.values())
    cov = {"tasks_attempted": len(allt), "examples": {n: len(kept[n]) for n in names},
           "pooled": len(pooled), "pooled_full": len(full),
           "solved": {n: len(solved[n]) for n in names}}
    if len(names) == 2:
        x, y = names
        cov.update({f"{x}_only": len(solved[x] - solved[y]), f"{y}_only": len(solved[y] - solved[x]),
                    "both": len(solved[x] & solved[y]), "neither": len(allt - solved[x] - solved[y])})
    json.dump(cov, open(os.path.join(a.out, "coverage.json"), "w"), indent=1)
    print(json.dumps(cov))


if __name__ == "__main__":
    main()
