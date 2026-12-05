import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dm import env

MOD_V1 = "def add(a, b):\n    return a + b\n"
MOD_V2 = MOD_V1 + "\n\ndef mul(a, b):\n    return a * b\n"
TEST_V1 = ("import unittest\nfrom pkg.mod import add\n\n\nclass T(unittest.TestCase):\n"
           "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
TEST_V2 = TEST_V1.replace("from pkg.mod import add", "from pkg import mod") \
                 .replace("add(2, 3)", "mod.add(2, 3)") + \
          "\n    def test_mul(self):\n        from pkg import mod\n        self.assertEqual(mod.mul(2, 3), 6)\n"
GOOD = "pkg/mod.py\n<<<<<<< SEARCH\n    return a + b\n=======\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n>>>>>>> REPLACE\n"
BAD = "pkg/mod.py\n<<<<<<< SEARCH\n    return a + b\n=======\n    return a - b\n>>>>>>> REPLACE\n"


def _git(repo, *args, date=None):
    e = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
         "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    if date:
        e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = date + "T12:00:00"
    subprocess.run(["git", *args], cwd=repo, env=e, check=True, capture_output=True)


def _write(repo, path, text):
    os.makedirs(os.path.dirname(os.path.join(repo, path)), exist_ok=True)
    with open(os.path.join(repo, path), "w") as f:
        f.write(text)


@unittest.skipUnless(shutil.which("git") and shutil.which("tar"), "needs git and tar")
class EnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = tempfile.mkdtemp()
        _git(cls.repo, "init", "-q")
        for p, t in [("pkg/__init__.py", ""), ("pkg/mod.py", MOD_V1), ("tests/__init__.py", ""),
                     ("tests/test_mod.py", TEST_V1)]:
            _write(cls.repo, p, t)
        _git(cls.repo, "add", "-A"); _git(cls.repo, "commit", "-qm", "add", date="2025-01-01")
        _write(cls.repo, "pkg/mod.py", MOD_V2); _write(cls.repo, "tests/test_mod.py", TEST_V2)
        _git(cls.repo, "add", "-A"); _git(cls.repo, "commit", "-qm", "Add mul", date="2026-02-01")
        _write(cls.repo, "README", "docs only\n")
        _git(cls.repo, "add", "-A"); _git(cls.repo, "commit", "-qm", "docs", date="2026-03-01")
        cls.tmp = tempfile.mkdtemp()
        cls.tasks = os.path.join(cls.tmp, "tasks.jsonl")
        rc = env.cmd_from_git(Namespace(repo=cls.repo, lib="pkg", tests="tests", since=None,
                                        holdout_from="2026-01-01", workers=1, timeout=60, out=cls.tasks))
        assert rc == 0
        cls.rows = [json.loads(l) for l in open(cls.tasks)]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.repo, ignore_errors=True)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_mines_one_task_with_f2p_and_p2p(self):
        self.assertEqual(len(self.rows), 1)
        t = self.rows[0]
        self.assertEqual(t["subject"], "Add mul")
        self.assertEqual(t["split"], "test")
        self.assertEqual([x.split(".")[-1] for x in t["FAIL_TO_PASS"]], ["test_mul"])
        self.assertEqual([x.split(".")[-1] for x in t["PASS_TO_PASS"]], ["test_add"])

    def test_check_is_sound(self):
        a = Namespace(repo=self.repo, tasks=self.tasks, split=None, limit=None, timeout=60, workers=1)
        self.assertEqual(env.cmd_check(a), 0)

    def test_verify_good_bad_and_escape(self):
        t = self.rows[0]
        self.assertEqual(env.verify(self.repo, t, env.parse_edits(GOOD))["reward"], 1)
        bad = env.verify(self.repo, t, env.parse_edits(BAD))
        self.assertEqual(bad["reward"], 0)
        self.assertEqual(bad["p2p_broken"], 1)
        esc = [{"path": "../outside.py", "search": "x", "replace": "y"}]
        self.assertFalse(env.verify(self.repo, t, esc)["applied"])

    def test_parse_path_after_search_and_default(self):
        alt = GOOD.replace("pkg/mod.py\n<<<<<<< SEARCH\n", "<<<<<<< SEARCH pkg/mod.py\n")
        self.assertEqual(env.parse_edits(alt)[0]["path"], "pkg/mod.py")
        bare = GOOD.replace("pkg/mod.py\n", "", 1)
        self.assertEqual(env.parse_edits(bare, "pkg/mod.py")[0]["path"], "pkg/mod.py")
        self.assertEqual(env.parse_edits("<think>" + GOOD + "</think>no edits"), [])

    def test_messages_show_code_not_tests(self):
        m = env.messages(self.repo, self.rows[0], name="demo")
        self.assertIn("demo repository", m[0]["content"])
        self.assertIn("def add", m[1]["content"])
        self.assertIn("test_mul", m[1]["content"])
        self.assertNotIn("assertEqual", m[1]["content"])

    def test_score_answers(self):
        ans = os.path.join(self.tmp, "answers.jsonl")
        sha = self.rows[0]["sha"]
        with open(ans, "w") as f:
            f.write(json.dumps({"sha": sha, "text": GOOD}) + "\n" + json.dumps({"sha": sha, "text": BAD}) + "\n")
        out = os.path.join(self.tmp, "scored.jsonl")
        env.cmd_score(Namespace(repo=self.repo, tasks=self.tasks, answers=ans, out=out, timeout=60, workers=2))
        self.assertEqual([json.loads(l)["reward"] for l in open(out)], [1, 0])

    def test_run_against_fake_endpoint(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.dumps({"choices": [{"message": {"content": GOOD}, "finish_reason": "stop"}],
                                   "usage": {"completion_tokens": 9, "prompt_tokens": 9}}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            out = os.path.join(self.tmp, "run.jsonl")
            a = Namespace(repo=self.repo, tasks=self.tasks, split="test", limit=None, url=f"http://127.0.0.1:{srv.server_port}",
                          model="m", out=out, name=None, samples=2, temperature=0.0, budget=64, answer_tokens=64,
                          api_key_env="DM_TEST_NO_KEY", timeout=60, workers=2)
            self.assertEqual(env.cmd_run(a), 0)
            rows = [json.loads(l) for l in open(out)]
            self.assertEqual([r["reward"] for r in rows], [1, 1])
            # each answer was saved as it arrived; a rerun reuses them and asks the model nothing
            self.assertEqual(len(open(out + ".partial").read().splitlines()), 2)
            srv.shutdown()
            a.url = "http://127.0.0.1:9"  # nothing listens: any call would error and score 0
            self.assertEqual(env.cmd_run(a), 0)
            self.assertEqual([json.loads(l)["reward"] for l in open(out)], [1, 1])
        finally:
            srv.shutdown()


class SandboxEnvTest(unittest.TestCase):
    def test_suite_does_not_see_secrets(self):
        d = tempfile.mkdtemp()
        try:
            with open(os.path.join(d, "test_leak.py"), "w") as f:
                f.write("import os, unittest\n\n\nclass T(unittest.TestCase):\n"
                        "    def test_no_key(self):\n        self.assertNotIn('DM_API_KEY', os.environ)\n"
                        "    def test_home_is_task(self):\n        self.assertEqual(os.path.realpath(os.environ['HOME']), os.path.realpath(os.getcwd()))\n")
            os.environ["DM_API_KEY"] = "secret-for-test"
            res = env.run_tests(d, timeout=60)
        finally:
            os.environ.pop("DM_API_KEY", None)
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(sorted(res.values()), ["ok", "ok"])


@unittest.skipUnless(shutil.which("git") and shutil.which("tar"), "needs git and tar")
class SrcLayoutTest(unittest.TestCase):
    def test_src_layout_package_imports(self):
        repo = tempfile.mkdtemp(); out = tempfile.mkdtemp()
        try:
            _git(repo, "init", "-q")
            for p, t in [("src/pkg/__init__.py", ""), ("src/pkg/mod.py", MOD_V1), ("tests/__init__.py", ""),
                         ("tests/test_mod.py", TEST_V1)]:
                _write(repo, p, t)
            _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "add", date="2025-01-01")
            _write(repo, "src/pkg/mod.py", MOD_V2); _write(repo, "tests/test_mod.py", TEST_V2)
            _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "Add mul", date="2026-02-01")
            _, tasks = env.mine(repo, "src/pkg", "tests", workers=1, timeout=60)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(env.verify(repo, tasks[0], gold=True)["reward"], 1)
            self.assertEqual(env.verify(repo, tasks[0], edits=[])["reward"], 0)
        finally:
            shutil.rmtree(repo, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)


class NestedTestsLayoutTest(unittest.TestCase):
    def test_tests_inside_the_package_are_not_code(self):
        """pyflakes/test, simplejson/tests: the task's code files and diff leave the tests out, and a tests-only
        commit is not a candidate."""
        repo = tempfile.mkdtemp()
        try:
            _git(repo, "init", "-q")
            for p, t in [("pkg/__init__.py", ""), ("pkg/mod.py", MOD_V1), ("pkg/test/__init__.py", ""),
                         ("pkg/test/test_mod.py", TEST_V1)]:
                _write(repo, p, t)
            _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "add", date="2025-01-01")
            _write(repo, "pkg/mod.py", MOD_V2); _write(repo, "pkg/test/test_mod.py", TEST_V2)
            _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "Add mul", date="2026-02-01")
            _write(repo, "pkg/test/test_mod.py", TEST_V2 + "\n# comment\n")
            _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "tests only", date="2026-03-01")
            cand, tasks = env.mine(repo, "pkg", "pkg/test", workers=1, timeout=60)
            self.assertNotIn("tests only", [c["subject"] for c in cand])
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["files"], ["pkg/mod.py"])
            self.assertNotIn("pkg/test/", tasks[0]["gold_diff"])
            self.assertEqual(env.verify(repo, tasks[0], gold=True)["reward"], 1)
            self.assertEqual(env.verify(repo, tasks[0], edits=[])["reward"], 0)
        finally:
            shutil.rmtree(repo, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
