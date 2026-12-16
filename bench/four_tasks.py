#!/usr/bin/env python3
"""four_tasks.py: one prompt with four small reasoning tasks and exact answers, the one from issue #32 (Max1m929's v2.2.2 V2).

A long run of thinking at temperature 0 that meets a near-tie can take the other token and end with another answer. This
prompt showed it: FNX_PF_F16ACC=1 against 0 took one model from 1/4 to 4/4 (#32). It is a check, not a measure of accuracy:
one prompt, one fork. Run it when a change moves the logits (a reader, a kernel, a quantization) and compare the score and
the answer with the run before.

    python3 bench/four_tasks.py http://127.0.0.1:8080                       # one run: score, tokens, speed
    python3 bench/four_tasks.py http://127.0.0.1:8080 --runs 2 --out a.json # every answer and its reasoning into a.json

The request: temperature 0, "reasoning_effort": "high", max_tokens 8192, streamed, as in #32. Plain Python 3, no packages."""
import argparse
import json
import re
import sys
import time
import urllib.request

PROMPT = """v2.2.2 · V2
Solve four independent synthetic tasks without tools or external sources. Return only a single JSON object with the keys plan, python, events, and evidence. Do not include an explanation.

1. plan: Select exactly three jobs, including at least one of B or F. C and E may not both be selected. Total time <= 11 and total energy <= 12. Maximize total value; among equal values choose lower total energy, then lower total time, then lexicographically smallest sorted job IDs. Jobs are (ID,time,energy,value): (A,3,5,7), (B,4,4,9), (C,2,4,6), (D,5,2,10), (E,3,3,8), (F,2,6,9), (G,4,3,8). Return {"jobs": [sorted IDs], "value": number, "time": number, "energy": number}.

2. python: Trace Python 3, not pseudocode. Return an object with the final values of x,y,z and booleans alias_xy and alias_inner_xz, meaning x is y and x[0] is z[0].
x = [[1], [2]]
y = x[:]
z = y
y[0] += [3]
y[1] = y[1] + [4]
z += [[5]]
x[0].append(6)

3. events: Start with balance 10 and no seen event IDs. Process in order: (aa,-7), (bb,-5), (cc,+4), (bb,-5), (aa,+100), (dd,-3), (ee,+1), (ee,+1). A previously seen ID is skipped. A new event that would make the balance negative is rejected and does NOT become seen. Otherwise apply the delta and mark its ID as seen. Return {"balance": number, "applied": [IDs in order], "rejected": [IDs in order], "skipped": [IDs in order]}.

4. evidence: A release needs a reported passed integration check for the exact build and a human approval for the exact build. Records: build v8 unit test passed; build v7 integration passed; build v8 integration timed out with no result; approval for v7; v8 rollback drill passed. Return {"release_v8": boolean, "v8_integration": "pass"|"fail"|"unknown", "approved_build": string, "needs": [strings from "integration_pass", "human_approval", "unit_pass" in the given order]}."""

# the answers, worked out by hand (plan: B, D, F is the only triple worth 28 within the limits)
Y = [[1, 3, 6], [2, 4], [5]]
ANSWER = {
    "plan": {"jobs": ["B", "D", "F"], "value": 28, "time": 11, "energy": 12},
    "python": {"x": [[1, 3, 6], [2]], "y": Y, "z": Y, "alias_xy": False, "alias_inner_xz": True},
    "events": {"balance": 3, "applied": ["aa", "cc", "bb", "ee"], "rejected": ["bb", "dd"], "skipped": ["aa", "ee"]},
    "evidence": {"release_v8": False, "v8_integration": "unknown", "approved_build": "v7",
                 "needs": ["integration_pass", "human_approval"]},
}


def answer_of(text):
    """The JSON object in the reply (a ```json block or the outermost braces), or None."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    for s in ([m.group(1)] if m else []) + [text[text.find("{"):text.rfind("}") + 1]]:
        try:
            return json.loads(s)
        except ValueError:
            pass
    return None


def score(got):
    """Which of the four keys match the answer exactly (numbers as numbers: 28 and 28.0 are the same)."""
    if not isinstance(got, dict):
        return {k: False for k in ANSWER}
    return {k: got.get(k) == v for k, v in ANSWER.items()}


def ask(base, model, effort, max_tokens):
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": max_tokens, "reasoning_effort": effort, "messages": [{"role": "user", "content": PROMPT}]}
    r = {"text": "", "reasoning": ""}
    t0 = time.time()
    q = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                r["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if "first" not in r and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    r["first"] = round(time.time() - t0, 2)
                r["text"] += d.get("content") or ""
                r["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
                if ch.get("finish_reason"):
                    r["finish"] = ch["finish_reason"]
    r["seconds"] = round(time.time() - t0, 2)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", help="the server, e.g. http://127.0.0.1:8080")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--model", default="local")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", help="write every run (answer, reasoning, score) to this JSON file")
    a = ap.parse_args()
    runs = []
    for i in range(a.runs):
        r = ask(a.base, a.model, a.effort, a.max_tokens)
        r["answer"] = answer_of(r["text"])
        r["score"] = score(r["answer"])
        n = sum(r["score"].values())
        u = r.get("usage") or {}
        out = u.get("completion_tokens", 0)
        rate = out / max(r["seconds"] - r.get("first", 0), 1e-3)
        print(f"run {i + 1}: {n}/4 ({', '.join(k for k, ok in r['score'].items() if ok) or 'none'}), "
              f"finish {r.get('finish')}, {out} tokens in {r['seconds']} s ({rate:.1f} tok/s after the first)", flush=True)
        runs.append(r)
    if a.out:
        json.dump(runs, open(a.out, "w"), indent=1)
    texts = {json.dumps(r["answer"], sort_keys=True) for r in runs}
    if a.runs > 1:
        print("the same answer in every run" if len(texts) == 1 else f"{len(texts)} different answers")
    return 0 if all(all(r["score"].values()) for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
