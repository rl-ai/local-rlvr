import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dm import client


class _Fake:
    """Minimal OpenAI-compatible /v1/chat/completions fake driven per test."""

    def __init__(self, handler):
        self.handler = handler
        self.requests = []
        self.fail_first = 0  # number of initial 500 responses
        self.second_is_length = False
        self.port = None

    def make(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n))
                fake.requests.append({"headers": dict(self.headers), "body": body})
                if fake.fail_first > 0:
                    fake.fail_first -= 1
                    self.send_response(500)
                    self.end_headers()
                    return
                msgs = body["messages"]
                if len(fake.requests) == 1 or not fake.second_is_length:
                    resp = {"choices": [{"message": {"role": "assistant", "content": "Triggers: none"},
                                         "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 7, "prompt_tokens": 11}}
                else:
                    resp = {"choices": [{"message": {"role": "assistant", "content": " Triggers: fees_paid"},
                                         "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 5, "prompt_tokens": 0}}
                data = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.server = srv
        return srv


def _start():
    f = _Fake(None)
    f.make()
    return f


def _url(f):
    return f"http://127.0.0.1:{f.server.server_address[1]}"


MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "question"}]


class TestCall(unittest.TestCase):
    def setUp(self):
        self.f = _start()
        self.url = _url(self.f)

    def tearDown(self):
        self.f.server.shutdown()

    def test_normal_call(self):
        r = client.call(self.url, "m1", MSGS, budget=512, answer_tokens=64)
        self.assertFalse(r["forced"])
        self.assertEqual(r["text"], "Triggers: none")
        self.assertEqual(r["completion_tokens"], 7)
        self.assertEqual(r["prompt_tokens"], 11)
        self.assertEqual(self.f.requests[0]["body"]["max_tokens"], 512)

    def test_budget_forced_second_request(self):
        scripted = _ScriptedServer([("length", "Partial rea"), ("stop", "\nTriggers: fees_paid")])
        try:
            r = client.call(scripted.url, "m1", MSGS, budget=16, answer_tokens=32)
            self.assertTrue(r["forced"])
            self.assertEqual(r["text"], "Partial rea\nTriggers: fees_paid")
            self.assertEqual(r["completion_tokens"], 10)
            self.assertEqual(scripted.requests[1]["body"]["continue_final_message"], True)
            self.assertEqual(scripted.requests[1]["body"]["add_generation_prompt"], False)
            self.assertEqual(scripted.requests[1]["body"]["max_tokens"], 32)
            forced_msg = scripted.requests[1]["body"]["messages"][-1]
            self.assertEqual(forced_msg["role"], "assistant")
            self.assertTrue(forced_msg["content"].startswith("<think>\n"))  # reopens the reasoning block
            self.assertIn(client.STOP, forced_msg["content"])
            self.assertIn("Partial rea", scripted.requests[1]["body"]["messages"][-1]["content"])
            self.assertNotIn("Authorization", scripted.requests[0]["headers"])
        finally:
            scripted.server.shutdown()

    def test_retry_on_500(self):
        self.f.fail_first = 1
        r = client.call(self.url, "m1", MSGS, budget=64, answer_tokens=16)
        self.assertEqual(r["text"], "Triggers: none")
        self.assertEqual(len(self.f.requests), 2)

    def test_retry_exhausted(self):
        self.f.fail_first = 3
        with self.assertRaises(Exception):
            client.call(self.url, "m1", MSGS, budget=64, answer_tokens=16)

    def test_bearer_header_when_key_given(self):
        r = client.call(self.url, "m1", MSGS, budget=64, answer_tokens=16, api_key="sekrit-key-123")
        self.assertEqual(r["text"], "Triggers: none")
        self.assertEqual(self.f.requests[0]["headers"].get("Authorization"), "Bearer sekrit-key-123")


class _ScriptedServer:
    """Returns scripted (finish_reason, content) responses in order."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append({"headers": dict(self.headers),
                                       "body": json.loads(self.rfile.read(n))})
                fr, content = outer.script.pop(0)
                resp = {"choices": [{"message": {"role": "assistant", "content": content},
                                     "finish_reason": fr}],
                        "usage": {"completion_tokens": 5, "prompt_tokens": 25}}
                data = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"


class TestParseTriggers(unittest.TestCase):
    def test_plain_line(self):
        self.assertEqual(client.parse_triggers("intro\nTriggers: foreign, cap:A\nrest",
                                               ["foreign", "cap"], ["A"]), ["cap:A", "foreign"])

    def test_bold_line(self):
        self.assertEqual(client.parse_triggers("**Triggers:** foreign",
                                               ["foreign"], []), ["foreign"])

    def test_none(self):
        self.assertEqual(client.parse_triggers("Triggers: none", ["foreign"], []), [])
        self.assertEqual(client.parse_triggers("**Triggers:** None", ["foreign"], []), [])

    def test_unknown_kind_dropped(self):
        self.assertEqual(client.parse_triggers("Triggers: foreign, cap:A",
                                               ["foreign"], []), ["foreign"])

    def test_unknown_id_dropped(self):
        self.assertEqual(client.parse_triggers("Triggers: cap:A cap:B",
                                               ["cap"], ["B"]), ["cap:B"])

    def test_any_id_when_ids_empty(self):
        self.assertEqual(client.parse_triggers("Triggers: cap:X-9",
                                               ["cap"], []), ["cap:X-9"])

    def test_bad_id_token_dropped(self):
        self.assertEqual(client.parse_triggers("Triggers: cap:$X", ["cap"], []), [])

    def test_missing_line(self):
        self.assertIsNone(client.parse_triggers("no triggers here", ["foreign"], []))

    def test_first_line_wins(self):
        self.assertEqual(client.parse_triggers("Triggers: foreign\nTriggers: cap:A",
                                               ["foreign", "cap"], []), ["foreign"])


class TestAnyKind(unittest.TestCase):
    def test_no_allowed_kinds_accepts_any_identifier(self):
        self.assertEqual(client.parse_triggers("Triggers: foreign, cap:CARD-A", [], set()), ["cap:CARD-A", "foreign"])
        self.assertEqual(client.parse_triggers("Triggers: foreign", ["cap"], set()), [])


if __name__ == "__main__":
    unittest.main()


class TestLadderFormat(unittest.TestCase):
    def test_space_separated_ids(self):
        got = client.parse_triggers("Triggers: foreign, not_activated LATTICE-CASHPLUS, offer OFFER-37, portal CASHCRANE",
                                    ["foreign", "not_activated", "offer", "portal"], set())
        self.assertEqual(got, ["foreign", "not_activated:LATTICE-CASHPLUS", "offer:OFFER-37", "portal:CASHCRANE"])

    def test_space_id_must_be_known(self):
        got = client.parse_triggers("Triggers: offer OFFER-99", ["offer"], {"OFFER-37"})
        self.assertEqual(got, [])


if __name__ == "__main__":
    unittest.main()


class TestRun21Fixes(unittest.TestCase):
    def test_bold_and_final_answer_lines(self):
        kinds = ["portal", "signup_bonus", "foreign"]
        self.assertEqual(client.parse_triggers("x\n**Triggers: portal REBATE-RALLY**", kinds, set()), ["portal:REBATE-RALLY"])
        self.assertEqual(client.parse_triggers("Final answer: Triggers: signup_bonus MERIDIAN-ATLAS", kinds, set()),
                         ["signup_bonus:MERIDIAN-ATLAS"])
        self.assertEqual(client.parse_triggers("**Final answer:** **Triggers:** foreign", kinds, set()), ["foreign"])
        self.assertIsNone(client.parse_triggers("The triggers are unclear.", kinds, set()))

    def test_started_answer_is_continued_without_stop_line(self):
        bodies = []
        replies = [{"choices": [{"finish_reason": "length", "message": {"content": "\n\nTriggers: portal CASH",
                                                                          "reasoning_content": "the purchase is online"}}],
                    "usage": {"completion_tokens": 9, "prompt_tokens": 5}},
                   {"choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "CRANE"}}],
                    "usage": {"completion_tokens": 2}}]
        orig = client._post_retry
        client._post_retry = lambda url, body, key, timeout: (bodies.append(body), replies.pop(0))[1]
        try:
            r = client.call("http://x", "m1", MSGS, budget=16, answer_tokens=32)
        finally:
            client._post_retry = orig
        content = bodies[1]["messages"][-1]["content"]
        self.assertNotIn(client.STOP, content)  # no stop line before a started answer
        self.assertEqual(content, "<think>\nthe purchase is online\n</think>\n\nTriggers: portal CASH")
        self.assertEqual(r["text"], "Triggers: portal CASHCRANE")  # vLLM returns the continuation as reasoning
        self.assertTrue(r["forced"])
        self.assertEqual(r["completion_tokens"], 11)


if __name__ == "__main__":
    unittest.main()
