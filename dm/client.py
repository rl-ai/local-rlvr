"""Budget-forced chat-completions client for `dm eval`. See dm/CONTRACT.md.

`call()` mirrors the logic of the pipeline reference cards: one request with
`max_tokens = budget`; if the model hits the budget (`finish_reason == "length"`),
the answer is forced by re-sending the conversation with a partial assistant
message (`"<think>\n" + reasoning + STOP + text`) and `continue_final_message`.
"""
import json
import os
import time
import urllib.error
import urllib.request

STOP = "\n\nI must stop reasoning here and give the final answer in the required format.\n</think>\n\n"

_MAX_ATTEMPTS = 3
_BACKOFF = 2.0


def _post(url, body, api_key, timeout):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _post_path(url, path, body, api_key, timeout):
    """POST to another path of the same server (token mode), with the same retries as chat completions."""
    last = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            data = json.dumps(body).encode()
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = "Bearer " + api_key
            req = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if not 500 <= e.code < 600:
                raise
            last = e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
        time.sleep(_BACKOFF * (attempt + 1))
    raise last


def _post_retry(url, body, api_key, timeout):
    """POST with up to 3 attempts on connection errors and HTTP 5xx; short backoff."""
    last = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return _post(url, body, api_key, timeout)
        except urllib.error.HTTPError as e:
            if 500 <= e.code < 600:
                last = e
            else:
                raise
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
        time.sleep(_BACKOFF * (attempt + 1))
    raise last


def call(url, model, messages, budget, answer_tokens, api_key=None,
         temperature=0, timeout=1800):
    """One budget-forced call. Returns
    {"text", "forced", "completion_tokens", "prompt_tokens"}."""
    d = _post_retry(url, {"model": model, "messages": messages, "temperature": temperature,
                          "max_tokens": budget}, api_key, timeout)
    ch = d["choices"][0]
    m = ch["message"]
    text = m.get("content") or ""
    u = d.get("usage", {})
    ct, pt = u.get("completion_tokens", 0), u.get("prompt_tokens", 0)
    forced = False
    if ch.get("finish_reason") == "length" and os.environ.get("DM_FORCE_MODE") == "tokens":
        # Token mode (Qwen4 and other templates that open "<think>" in the generation prompt and keep reasoning in
        # a separate field): rebuild the exact prompt with the server's /tokenize, append the reasoning (and the stop
        # line when the answer had not started), and continue with /v1/completions on token ids.
        forced = True
        reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
        started = bool(reasoning and text.strip())
        tail = reasoning + ("\n</think>\n\n" + text.lstrip() if started else STOP + text)
        if started:
            text = text.lstrip()
        ids = _post_path(url, "/tokenize", {"model": model, "messages": list(messages), "add_generation_prompt": True},
                         api_key, timeout)["tokens"]
        ids += _post_path(url, "/tokenize", {"model": model, "prompt": tail, "add_special_tokens": False},
                          api_key, timeout)["tokens"]
        d2 = _post_path(url, "/v1/completions", {"model": model, "prompt": ids, "temperature": temperature,
                                                 "max_tokens": answer_tokens}, api_key, timeout)
        text = text + (d2["choices"][0].get("text") or "")
        ct += d2.get("usage", {}).get("completion_tokens", 0)
    elif ch.get("finish_reason") == "length":
        forced = True
        reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
        if reasoning and text.strip():
            # The server split reasoning from content, so the reasoning had already ended and the answer was cut off:
            # continue that answer. Inserting the stop
            # line before a started answer makes some chat templates (Qwen3) rewrite the final message, and vLLM then
            # rejects the request with HTTP 400 (found in run 21: about 3% of answers).
            prefix = "<think>\n" + reasoning + "\n</think>\n\n" + text.lstrip()
            text = text.lstrip()
        else:
            prefix = "<think>\n" + reasoning + STOP + text
        d2 = _post_retry(url, {"model": model, "messages": list(messages) + [{"role": "assistant", "content": prefix}],
                               "continue_final_message": True, "add_generation_prompt": False,
                               "temperature": temperature, "max_tokens": answer_tokens}, api_key, timeout)
        m2 = d2["choices"][0]["message"]
        text = text + ((m2.get("content") or "") or (m2.get("reasoning_content") or m2.get("reasoning") or ""))
        ct += d2.get("usage", {}).get("completion_tokens", 0)
    return {"text": text, "forced": forced, "completion_tokens": ct, "prompt_tokens": pt}


def parse_triggers(text, allowed_kinds, ids):
    """Parse the first "Triggers:" line (bold markers allowed).

    Returns the sorted list of `kind` or `kind:ID` tokens whose kind is allowed (no allowed kinds given: any
    kind made of letters, digits and underscores)
    and whose ID, when present, is in `ids` (an empty `ids` accepts any ID of
    letters, digits and dashes). "none" gives []. No such line gives None.
    """
    import re
    # The first line that is a Triggers line, with or without bold markers ("**Triggers: x**", "**Triggers:** x") and
    # an optional "Final answer:" in front (run 21: answers the old check missed).
    pat = re.compile(r"^(?:\**\s*final answer\s*\**\s*:\s*\**\s*)?\**\s*triggers\s*\**\s*:\s*\**\s*(.*)$", re.I)
    body = None
    for raw in text.split("\n"):
        mt = pat.match(raw.strip())
        if mt:
            body = mt.group(1)
            break
    if body is None:
        return None
    body = body.strip().strip("*").strip()
    if not body or body.lower().startswith("none"):
        return []
    out = set()
    allowed = set(allowed_kinds or [])
    ok_kind = (lambda k: k in allowed) if allowed else (lambda k: re.fullmatch(r"[A-Za-z0-9_]+", k) is not None)
    ok_id = lambda a: re.fullmatch(r"[A-Za-z0-9-]+", a) is not None and (not ids or a in ids)
    # Tokens are separated by commas, semicolons or spaces. An ID follows its kind after ":" ("cap:CARD-A") or as
    # the next token ("cap CARD-A", the card ladder's prompt format); a next token that is itself a kind is not an ID.
    toks = [t.strip("*").strip().rstrip(".") for t in re.split(r"[,;\s]+", body)]
    toks = [t for t in toks if t and t.lower() != "none"]
    i = 0
    while i < len(toks):
        t = toks[i]
        if ":" in t:
            kind, arg = t.split(":", 1)
            if ok_kind(kind) and ok_id(arg):
                out.add(kind + ":" + arg)
            i += 1
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if ok_kind(t) and nxt is not None and ":" not in nxt and not ok_kind(nxt) and re.fullmatch(r"[A-Za-z0-9-]+", nxt) \
                and (re.search(r"[A-Z0-9-]", nxt) or (ids and nxt in ids)):
            if ok_id(nxt):
                out.add(t + ":" + nxt)
            i += 2
            continue
        if ok_kind(t):
            out.add(t)
        i += 1
    return sorted(out)
