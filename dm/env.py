"""`dm env`: turn a git repository's history into an RLVR environment whose reward is each commit's own tests.

For each non-merge commit C that changes library code and tests:
  pre  = parent's library code + C's tests
  post = C's library code + C's tests
The unittest suite runs in both states. Tests failing in pre and passing in post are FAIL_TO_PASS (the task's
reward); tests passing in both are PASS_TO_PASS (nothing else may break). Commits with at least one FAIL_TO_PASS
become tasks. Reward for an answer = 1 only if every FAIL_TO_PASS passes and no PASS_TO_PASS breaks.

  dm env from-git --repo R --lib PKG --tests DIR --out tasks.jsonl [--since D] [--holdout-from D]
  dm env check    --repo R --tasks tasks.jsonl          the real change must score 1 and no edit 0, on every task
  dm env run      --repo R --tasks tasks.jsonl --url U --model M --out results.jsonl [--split test]
  dm env score    --repo R --tasks tasks.jsonl --answers answers.jsonl --out results.jsonl

Answers are SEARCH/REPLACE edits with the file path on the line before each block. v0.1 runs Python
`unittest` suites only. Logs print ids, counts and rates, never task text.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

LINE = re.compile(r"^(\S+) \(([\w\.]+)\)(?:\n.*?)? \.\.\. (ok|FAIL|ERROR|skipped.*|expected failure|unexpected success)$",
                  re.M)
EDIT = re.compile(r"(?:^|\n)(?:[ \t`]*(\S+\.pyi?)[ \t`]*\n)?<<<<<<< SEARCH([^\n]*)\n(.*?)\n?=======\n(.*?)\n?>>>>>>> REPLACE",
                  re.S)
PATH = re.compile(r"^\S+\.pyi?$")
MAX_F2P_SHARE = 0.5  # a task whose FAIL_TO_PASS is over half the passing suite is not a targeted change


def _sh(args, cwd, **kw):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, **kw)


TEST_MEM_BYTES = int(os.environ.get("DM_TEST_MEM_GIB", "8")) << 30  # address-space cap per test suite; 4 GiB broke 8 gold more-itertools tasks (thread arenas reserve virtual memory)


def _limit_memory():
    # Linux enforces RLIMIT_AS; macOS rejects lowering it, so there the suite runs uncapped (the process-group kill
    # on timeout still applies).
    import resource
    try:
        resource.setrlimit(resource.RLIMIT_AS, (TEST_MEM_BYTES, TEST_MEM_BYTES))
    except (ValueError, OSError):
        pass


def _kill_group(p):
    import signal
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.communicate()


# ---------------------------------------------------------------- repository states

def _extract(repo, rev, path, dest):
    """Copy `path` at `rev` into dest; False if it does not exist there."""
    with subprocess.Popen(["git", "archive", rev, path], cwd=repo, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as p:
        t = subprocess.run(["tar", "-x", "-C", dest], stdin=p.stdout, capture_output=True)
        p.stdout.close()
        return p.wait() == 0 and t.returncode == 0


SAFE_ENV = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR")


def run_tests(d, timeout=300, lib=None):
    """Run `python -m unittest -v` in d; {test id: status} or None on timeout.

    For a src-style layout (`lib` such as "src/mypkg"), the folder holding the package goes on the import path."""
    # The suite runs model-written code: give it an allowlisted environment, never the caller's (which can hold an
    # API key as DM_API_KEY during teacher runs and evals). HOME is the throwaway task folder.
    env = {k: os.environ[k] for k in SAFE_ENV if k in os.environ}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "HOME": d})
    parent = os.path.dirname(lib.rstrip("/")) if lib else ""
    if parent:
        env["PYTHONPATH"] = os.path.join(d, parent)
    # A model's edit can make a test allocate without bound. Cap each suite's address space and run it in its own
    # process group, so a timeout or a crashed caller cannot leave it running (run 25 lost its trainer to a 101 GB
    # orphaned suite, 2026-12-04). Hitting the cap fails the test, which is the right reward.
    p = subprocess.Popen([sys.executable, "-m", "unittest", "-v"], cwd=d, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                         preexec_fn=_limit_memory)
    try:
        _, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        return None
    finally:
        if p.poll() is None:
            _kill_group(p)
    res = {}
    for name, where, status in LINE.findall(err):
        res[where if where.endswith("." + name) else f"{where}.{name}"] = status.split()[0]
    return res


def _state(repo, lib, tests, lib_rev, test_rev, timeout):
    d = tempfile.mkdtemp(prefix="dmenv_")
    try:
        _extract(repo, lib_rev, lib, d)
        if not _extract(repo, test_rev, tests, d):
            return None
        return run_tests(d, timeout, lib)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _mine_one(job):
    repo, lib, tests, c, timeout = job
    sha = c["sha"]
    if _sh(["git", "rev-parse", "--verify", "-q", sha + "^"], repo).returncode != 0:
        return None  # root commit: no parent state
    pre = _state(repo, lib, tests, sha + "^", sha, timeout)
    post = _state(repo, lib, tests, sha, sha, timeout)
    if pre is None or post is None:
        return None
    f2p = sorted(t for t, s in post.items() if s == "ok" and pre.get(t) != "ok")
    p2p = sorted(t for t, s in post.items() if s == "ok" and pre.get(t) == "ok")
    if not f2p:
        return None
    ok_post = sum(1 for v in post.values() if v == "ok")
    if len(f2p) > MAX_F2P_SHARE * ok_post:
        return None  # most of the suite flips: the parent state broke wholesale (crash or hang), not a targeted change
    code = ["--", lib, f":(exclude){tests.rstrip('/')}"]   # the library's code only, even when its tests sit inside it
    diff = _sh(["git", "diff", sha + "^", sha] + code, repo).stdout
    files = _sh(["git", "diff", "--name-only", sha + "^", sha] + code, repo).stdout.split()
    body = _sh(["git", "log", "-1", "--format=%b", sha], repo).stdout
    body = "\n".join(l for l in body.splitlines()
                     if not l.lower().startswith(("co-authored-by", "signed-off-by")))
    return {"sha": sha, "date": c["date"], "subject": c["subject"], "body": body.strip(), "lib": lib,
            "tests": tests, "files": files, "gold_diff": diff, "FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p}


def candidates(repo, lib, tests, since=None):
    """Non-merge commits that touch both library .py files and tests, oldest first."""
    args = ["git", "log", "--no-merges", "--reverse", "--format=@@%h|%ad|%s", "--date=short", "--name-only"]
    if since:
        args.append(f"--since={since}")
    commits, cur = [], None
    for l in _sh(args, repo).stdout.splitlines():
        if l.startswith("@@"):
            sha, date, subj = l[2:].split("|", 2)
            cur = {"sha": sha, "date": date, "subject": subj, "files": []}
            commits.append(cur)
        elif l.strip() and cur:
            cur["files"].append(l.strip())
    return [c for c in commits
            if any(f.startswith(tests.rstrip("/") + "/") for f in c["files"])
            and any(f.startswith(lib.rstrip("/") + "/") and f.endswith(".py")
                    and not f.startswith(tests.rstrip("/") + "/") for f in c["files"])]   # tests may sit inside lib


def mine(repo, lib, tests, since=None, holdout_from=None, workers=4, timeout=300):
    cand = candidates(repo, lib, tests, since)
    jobs = [(repo, lib, tests, c, timeout) for c in cand]
    with ProcessPoolExecutor(max(1, workers)) as ex:
        tasks = [t for t in ex.map(_mine_one, jobs) if t]
    for t in tasks:
        t["split"] = "test" if holdout_from and t["date"] >= holdout_from else "train"
    return cand, tasks


# ---------------------------------------------------------------- prompts, answers, reward

def _hunks(diff, path):
    out, cur = [], None
    for l in diff.splitlines():
        if l.startswith("--- "):
            cur = l[6:] if l.startswith("--- a/") else None
        m = re.match(r"@@ -(\d+)(?:,(\d+))? ", l)
        if m and cur == path:
            s, n = int(m.group(1)), int(m.group(2) or 1)
            out.append((s, s + max(n, 1) - 1))
    return out


def context_for(repo, task):
    """Parent-commit source of the top-level definitions the real change touches."""
    parts = []
    for path in task["files"]:
        if not path.endswith(".py"):
            continue
        r = _sh(["git", "show", f"{task['sha']}^:{path}"], repo)
        if r.returncode != 0:
            continue
        src, lines = r.stdout, r.stdout.splitlines()
        try:
            nodes = [(n.lineno - len(getattr(n, "decorator_list", [])), n.end_lineno) for n in ast.parse(src).body]
        except SyntaxError:
            continue
        want = set()
        for s, e in _hunks(task["gold_diff"], path):
            hit = [i for i, (a, b) in enumerate(nodes) if a <= e and b >= s]
            want.update(hit or [i for i, (a, b) in enumerate(nodes) if b < s][-1:])
        for i in sorted(want):
            a, b = nodes[i]
            parts.append(f"# {path}, lines {a}-{b}\n" + "\n".join(lines[a - 1:b]))
    return "\n\n".join(parts)


def messages(repo, task, name=None, note=None):
    py = [f for f in task["files"] if f.endswith(".py")] or [task["lib"] + "/__init__.py"]
    system = (f"You are a software engineer working in the {name or os.path.basename(os.path.abspath(repo))} "
              "repository (Python). Make the change the task asks for, following the repository's existing style. "
              "After your reasoning, reply with one or more edits in exactly this format and nothing else:\n\n"
              f"{py[0]}\n<<<<<<< SEARCH\n<exact existing lines>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n\n"
              "Put the file path alone on the line before each block. The SEARCH text must match the current file "
              "exactly (including indentation) and appear once; keep it short (a few lines). To add new code, "
              "SEARCH for a nearby existing line and repeat it in the replacement with your code added.")
    if note:
        system += " " + note
    text = task["subject"] + ("\n\n" + task["body"] if task.get("body") else "")
    names = "\n".join("- " + t.split(".", 2)[-1] for t in task["FAIL_TO_PASS"][:20])
    user = (f"Task (from the commit history):\n{text}\n\n"
            f"Tests that must pass afterwards (their code is not shown):\n{names}\n\n"
            f"Relevant current code:\n```python\n{context_for(repo, task)}\n```")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_edits(text, default_path=None):
    """SEARCH/REPLACE blocks; the path may sit on the line before the block or after SEARCH."""
    text = (text or "").split("</think>")[-1]
    out = []
    for before, after, search, rep in EDIT.findall(text):
        after = after.strip()
        path = before or (after if PATH.match(after) else None)
        if after and not PATH.match(after):
            search = after + "\n" + search
        path = path or default_path
        if path:
            out.append({"path": path, "search": search, "replace": rep})
    return out


def _apply(d, lib, edits):
    root = os.path.realpath(os.path.join(d, lib))
    for e in edits:
        fp = os.path.realpath(os.path.join(d, e["path"]))
        if os.path.commonpath([root, fp]) != root or not os.path.isfile(fp):
            return False
        src = open(fp, encoding="utf-8").read()
        if src.count(e["search"]) != 1:
            return False
        with open(fp, "w", encoding="utf-8") as f:
            f.write(src.replace(e["search"], e["replace"]))
    return bool(edits)


def verify(repo, task, edits=None, gold=False, timeout=300):
    """Reward for edits (or for the real change with gold=True): 1 iff all FAIL_TO_PASS pass and no PASS_TO_PASS breaks."""
    lib, tests = task["lib"], task["tests"]
    n = len(task["FAIL_TO_PASS"])
    d = tempfile.mkdtemp(prefix="dmenv_")
    try:
        _extract(repo, task["sha"] + ("" if gold else "^"), lib, d)
        ok = True if gold else _apply(d, lib, edits or [])
        shutil.rmtree(os.path.join(d, tests), ignore_errors=True)
        _extract(repo, task["sha"], tests, d)
        if not ok:
            return {"reward": 0, "applied": False, "f2p": [0, n], "p2p_broken": None}
        res = run_tests(d, timeout, lib) or {}
        f2p = sum(res.get(t) == "ok" for t in task["FAIL_TO_PASS"])
        broken = sum(res.get(t) != "ok" for t in task["PASS_TO_PASS"])
        return {"reward": int(f2p == n and broken == 0), "applied": True, "f2p": [f2p, n], "p2p_broken": broken}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _default_path(task):
    py = [f for f in task["files"] if f.endswith(".py")]
    return py[0] if len(py) == 1 else None


# ---------------------------------------------------------------- CLI

def _load(path, split=None, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if split is None or r.get("split") == split]
    return rows[:limit] if limit else rows


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def cmd_from_git(a):
    cand, tasks = mine(a.repo, a.lib, a.tests, a.since, a.holdout_from, a.workers, a.timeout)
    _write(a.out, tasks)
    n_test = sum(t["split"] == "test" for t in tasks)
    print(f"{len(cand)} candidate commits, {len(tasks)} tasks ({len(tasks) - n_test} train, {n_test} test)")
    return 0


def cmd_check(a):
    tasks = _load(a.tasks, a.split, a.limit)
    bad = 0
    for t in tasks:
        g, z = verify(a.repo, t, gold=True, timeout=a.timeout), verify(a.repo, t, edits=[], timeout=a.timeout)
        ok = g["reward"] == 1 and z["reward"] == 0
        bad += not ok
        if not ok:
            print(f"{t['sha']}: real change {g['reward']}, no edit {z['reward']}")
    print(f"check: {len(tasks) - bad}/{len(tasks)} tasks sound")
    return 0 if bad == 0 else 1


def _score_rows(a, tasks, answers):
    by = {t["sha"]: t for t in tasks}

    def one(ans):
        t = by.get(ans["sha"])
        if t is None:
            return {**ans, "reward": 0, "error": "unknown task"}
        edits = parse_edits(ans.get("text", ""), _default_path(t))
        return {**ans, **verify(a.repo, t, edits=edits, timeout=a.timeout), "n_edits": len(edits),
                "split": t.get("split")}

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        return list(ex.map(one, answers))


def _summary(rows):
    n = sum(r.get("reward", 0) for r in rows)
    return f"reward {n}/{len(rows)} = {n / max(1, len(rows)):.1%}"


def cmd_score(a):
    tasks = _load(a.tasks)
    rows = _score_rows(a, tasks, _load(a.answers))
    _write(a.out, rows)
    print(_summary(rows))
    return 0


def cmd_run(a):
    from dm import client
    tasks = _load(a.tasks, a.split, a.limit)
    key = os.environ.get(a.api_key_env)

    def ask(job):
        t, k = job
        try:
            r = client.call(a.url, a.model, messages(a.repo, t, a.name, getattr(a, "system_note", None)), a.budget, a.answer_tokens, key,
                            temperature=a.temperature, timeout=getattr(a, "request_timeout", 1800))
            return {"sha": t["sha"], "sample": k, "text": r["text"], "forced": r["forced"],
                    "completion_tokens": r["completion_tokens"], "error": None}
        except Exception as e:  # noqa: BLE001 - recorded per answer, scored 0
            return {"sha": t["sha"], "sample": k, "text": "", "forced": False, "completion_tokens": 0,
                    "error": type(e).__name__}

    # Each answer is appended to <out>.partial as it arrives, and a rerun skips answers already there, so a long run
    # (a slow teacher can take days) that is stopped or crashes keeps its work. Answers that errored are retried.
    import threading
    partial, lock, done = a.out + ".partial", threading.Lock(), {}
    if os.path.exists(partial):
        for line in open(partial):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("error"):
                done[(r["sha"], r["sample"])] = r

    def ask_and_keep(job):
        t, k = job
        if (t["sha"], k) in done:
            return done[(t["sha"], k)]
        r = ask(job)
        with lock, open(partial, "a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        answers = list(ex.map(ask_and_keep, [(t, k) for t in tasks for k in range(a.samples)]))
    rows = _score_rows(a, tasks, answers)
    _write(a.out, rows)
    print(f"{a.model}: {_summary(rows)}; forced {sum(r.get('forced', False) for r in rows)}, "
          f"errors {sum(bool(r.get('error')) for r in rows)}")
    return 0


def register(subparsers):
    p = subparsers.add_parser("env", help="Build an RLVR environment from a git repo's history (reward = its tests).")
    sub = p.add_subparsers(dest="env_command", metavar="COMMAND")

    def common(q):
        q.add_argument("--repo", required=True, help="path to a local git clone")
        q.add_argument("--timeout", type=int, default=300, help="seconds per test-suite run")
        q.add_argument("--workers", type=int, default=4)

    g = sub.add_parser("from-git", help="Mine tasks from commits that change library code and its tests.")
    common(g)
    g.add_argument("--lib", required=True, help="library directory, e.g. mypkg")
    g.add_argument("--tests", default="tests", help="tests directory (unittest-discoverable)")
    g.add_argument("--since", help="only commits on or after this date (YYYY-MM-DD)")
    g.add_argument("--holdout-from", help="commits on or after this date go to the test split")
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_from_git)

    c = sub.add_parser("check", help="Soundness: the real change scores 1 and no edit scores 0 on every task.")
    common(c)
    c.add_argument("--tasks", required=True); c.add_argument("--split"); c.add_argument("--limit", type=int)
    c.set_defaults(func=cmd_check)

    s = sub.add_parser("score", help="Score answers ({\"sha\", \"text\"} per line) against the tasks.")
    common(s)
    s.add_argument("--tasks", required=True); s.add_argument("--answers", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("run", help="Ask a model (OpenAI-compatible endpoint) to solve each task, then score it.")
    common(r)
    r.add_argument("--tasks", required=True); r.add_argument("--split"); r.add_argument("--limit", type=int)
    r.add_argument("--url", required=True); r.add_argument("--model", required=True)
    r.add_argument("--out", required=True); r.add_argument("--name", help="repository name used in the prompt")
    r.add_argument("--samples", type=int, default=1); r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--budget", type=int, default=2048, help="reasoning token budget before the answer is forced")
    r.add_argument("--answer-tokens", type=int, default=4096)
    r.add_argument("--system-note", help="sentence appended to the system prompt (e.g. telling an agent-trained teacher it has no tools)")
    r.add_argument("--request-timeout", type=int, default=1800,
                   help="seconds to wait for one model request (raise it for slow CPU-offloaded teachers)")
    r.add_argument("--api-key-env", default="DM_API_KEY")
    r.set_defaults(func=cmd_run)

    def _help(_a):
        p.print_help()
        return 2
    p.set_defaults(func=_help)
