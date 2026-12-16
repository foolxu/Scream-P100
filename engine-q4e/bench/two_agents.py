#!/usr/bin/env python3
"""two_agents.py BASE OUT [--turns N] [--mode alt|par] (11 Dec 2026): two agents' growing conversations against a Strata server
running q4e, the way Hermes runs a main agent and a delegated one: a system prompt each, one user message, then tool calls, each
answered with the next lines of a source file, the assistant's turns sent back as they came (reasoning included), so each prompt
goes on from the last one's whole conversation (the engine keeps it, or parks it while the other agent's turn runs).

--mode alt: the agents' turns one at a time, A, B, A, B, ... (the same requests in the same order every run: greedy replies of
two runs that keep every conversation are the same text); par: both at once, each as fast as it goes.
OUT: JSON with every call's prompt tokens, the reused ones (usage.prompt_tokens_details.cached_tokens), seconds, and the
replies. Plain Python 3, no packages."""
import argparse
import json
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--turns", type=int, default=8)
ap.add_argument("--mode", default="alt", choices=["alt", "par"])
ap.add_argument("--model", default="q4e")
ap.add_argument("--max-tokens", type=int, default=1500)
ap.add_argument("--file-a", default="/srv/build/q4e-park/src/q4e.cu")
ap.add_argument("--file-b", default="/srv/build/q4e-park/src/q4e_win.cuh")
ap.add_argument("--lines-a", type=int, default=500)
ap.add_argument("--lines-b", type=int, default=380)
args = ap.parse_args()

TOOLS = [{"type": "function", "function": {
    "name": "next_chunk",
    "description": "Returns the next lines of the file under review, or END when the whole file has been returned.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}]


class Agent:
    def __init__(self, name, path, step, role):
        self.name, self.step, self.at = name, step, 0
        self.lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
        self.msgs = [
            {"role": "system", "content": f"You are agent {name}, {role}. You work only through the tools you are given."},
            {"role": "user", "content": "Review the file under review. Read it with next_chunk, one chunk at a time, until next_chunk "
                                        "returns END. After each chunk write one short sentence naming the riskiest spot in it, then "
                                        "call next_chunk again in the same reply. Never stop before END."}]
        self.calls = []

    def chunk(self):
        if self.at >= len(self.lines):
            return "END"
        a, self.at = self.at, min(len(self.lines), self.at + self.step)
        return f"lines {a + 1}-{self.at}:\n" + "\n".join(self.lines[a:self.at])

    def turn(self):
        body = {"model": args.model, "messages": self.msgs, "tools": TOOLS, "stream": False, "temperature": 0,
                "max_tokens": args.max_tokens, "reasoning_effort": "low"}
        t0 = time.time()
        r = {"agent": self.name, "n": len(self.calls) + 1, "sent": round(t0 - T0, 2)}
        try:
            q = urllib.request.Request(args.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=3600) as resp:
                d = json.load(resp)
        except Exception as ex:  # noqa: BLE001
            r["error"] = f"{type(ex).__name__}: {ex}"
            r["seconds"] = round(time.time() - t0, 2)
            self.calls.append(r)
            print(json.dumps(r), flush=True)
            return False
        r["seconds"] = round(time.time() - t0, 2)
        u = d.get("usage") or {}
        r["prompt"] = u.get("prompt_tokens")
        r["reused"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        r["out"] = u.get("completion_tokens")
        ch = d["choices"][0]
        m = ch["message"]
        r["finish"] = ch.get("finish_reason")
        a = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            a["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            a["tool_calls"] = m["tool_calls"]
        self.msgs.append(a)
        r["text"] = a["content"]
        r["reasoning"] = a.get("reasoning_content", "")
        r["tools"] = len(m.get("tool_calls") or [])
        for c in m.get("tool_calls") or []:
            self.msgs.append({"role": "tool", "tool_call_id": c.get("id"), "content": self.chunk()})
        if not m.get("tool_calls"):
            self.msgs.append({"role": "user", "content": "Go on: call next_chunk."})
        self.calls.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("text", "reasoning")}), flush=True)
        return True


T0 = time.time()
A = Agent("A", args.file_a, args.lines_a, "a careful reviewer of CUDA engine code")
B = Agent("B", args.file_b, args.lines_b, "a reviewer who looks for memory errors in C++")
if args.mode == "alt":
    for _ in range(args.turns):
        for ag in (A, B):
            ag.turn()
else:
    def run(ag, delay):
        time.sleep(delay)
        for _ in range(args.turns):
            if not ag.turn():
                break
    th = [threading.Thread(target=run, args=(A, 0)), threading.Thread(target=run, args=(B, 3))]
    for t in th:
        t.start()
    for t in th:
        t.join()
calls = A.calls + B.calls
# a call that did not go on from its agent's last whole conversation (prompt + reply): the engine had lost it
lost = []
for ag in (A, B):
    for prev, c in zip(ag.calls, ag.calls[1:]):
        if "error" not in prev and "error" not in c and (c.get("reused") or 0) < (prev.get("prompt") or 0) + (prev.get("out") or 0) - 16:
            lost.append(c)
tot = {"wall": round(time.time() - T0, 1),
       "read": sum((c.get("prompt") or 0) - (c.get("reused") or 0) for c in calls),
       "lost": len(lost), "lost_tokens": sum((c.get("prompt") or 0) - (c.get("reused") or 0) for c in lost),
       "read_s": round(sum(c.get("seconds") or 0 for c in calls), 1),
       "errors": sum(1 for c in calls if "error" in c)}
print(json.dumps(tot), flush=True)
json.dump({"total": tot, "calls": calls}, open(args.out, "w"), indent=1)
