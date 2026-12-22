#!/usr/bin/env python3
"""test_chat.py URL: a plain question, a stream, the next turn (prefix reuse), a tool call, against mg_server."""
import json
import sys
import time
import urllib.request

U = sys.argv[1].rstrip("/")


def post(body, stream=False):
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        if not stream:
            return json.loads(r.read()), time.time() - t
        parts = {"r": [], "c": [], "tools": 0}
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                parts["r"].append(dl.get("reasoning_content") or "")
                parts["c"].append(dl.get("content") or "")
                parts["tools"] += len(dl.get("tool_calls") or [])
        return parts, time.time() - t


msgs = [{"role": "user", "content": "What is the name of the river that flows through Ljubljana? Answer in one sentence."}]
r, dt = post({"messages": msgs, "reasoning_effort": "low", "max_tokens": 400})
m = r["choices"][0]["message"]
print(f"1) {dt:.1f} s, finish {r['choices'][0]['finish_reason']}, timings {r.get('timings', {}).get('predicted_per_second', 0):.1f} tok/s")
print("   reasoning:", (m.get("reasoning_content") or "")[:200].replace("\n", " "))
print("   content:", m.get("content"))
msgs += [{"role": "assistant", "content": m.get("content") or ""}, {"role": "user", "content": "And which bridge over it is the best known?"}]
p, dt = post({"messages": msgs, "reasoning_effort": "low", "max_tokens": 400, "stream": True}, stream=True)
print(f"2) stream {dt:.1f} s: reasoning {len(''.join(p['r']))} chars, content: {''.join(p['c'])[:300]}")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}}}]
r, dt = post({"messages": [{"role": "user", "content": "What is the weather in Ljubljana for the next 3 days? Use the tool."}],
              "tools": tools, "reasoning_effort": "low", "max_tokens": 400})
c = r["choices"][0]
print(f"3) tool: {dt:.1f} s, finish {c['finish_reason']}, calls {json.dumps(c['message'].get('tool_calls'), ensure_ascii=False)[:300]}")
if c["message"].get("tool_calls"):
    tc = c["message"]["tool_calls"][0]
    msgs2 = [{"role": "user", "content": "What is the weather in Ljubljana for the next 3 days? Use the tool."},
             {"role": "assistant", "content": None, "tool_calls": [tc]},
             {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"days": [{"t": 3, "sky": "fog"}, {"t": 5, "sky": "sun"}, {"t": 4, "sky": "rain"}]})}]
    r, dt = post({"messages": msgs2, "tools": tools, "reasoning_effort": "low", "max_tokens": 400})
    print(f"4) after the tool: {dt:.1f} s: {r['choices'][0]['message'].get('content')}")
