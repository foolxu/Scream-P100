#!/usr/bin/env python3
# test_http.py (22 Dec 2026): the OpenAI-style server on the real model, end to end: replies that can be checked, thinking, streaming, a second
# turn, tool calls, a fact in a long text, a client that leaves; what each request read and wrote a second.
#   python3 test_http.py http://127.0.0.1:18080 [LONG_TEXT_FILE]
import json, re, socket, sys, time, urllib.request
base = sys.argv[1].rstrip("/")
long_f = sys.argv[2] if len(sys.argv) > 2 else None
bad = 0
def post(path, body, timeout=900):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
def check(name, ok, note=""):
    global bad
    bad += not ok
    print(("ok   " if ok else "BAD  ") + name, note, flush=True)
def chat(name, msgs, n, show=160, **kw):
    d = post("/v1/chat/completions", dict({"messages": msgs, "max_tokens": n, "temperature": 0}, **kw))
    m, t = d["choices"][0]["message"], d["timings"]
    print(f"     [{name}] read {t['prompt_n']} (+{t['cache_n']} kept) at {t['prompt_per_second']:.0f} tok/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.1f} tok/s, "
          f"drafts {t['draft_n_accepted']}/{t['draft_n']}, {d['choices'][0]['finish_reason']}: {(m.get('content') or '')[:show]!r}", flush=True)
    return m, t, d["choices"][0]["finish_reason"]
U = lambda s: {"role": "user", "content": s}
off = {"reasoning_effort": "none"}
check("health", json.load(urllib.request.urlopen(base + "/health"))["status"] == "ok")
m, t, f = chat("sum", [U("What is 17 * 23? Answer with the number only.")], 16, **off)
check("a short answer", m["content"].strip().rstrip(".") == "391" and f == "stop", m["content"])
m, t, f = chat("french", [U("En trois phrases, explique pourquoi la tour Eiffel est importante pour Paris.")], 220, 500, **off)
check("French", "Eiffel" in m["content"] and f == "stop")
h = [U("Write a Python function `merge(a, b)` that merges two sorted lists without using sort. Only the code block, no explanation.")]
m, t, f = chat("code", h, 400, 60, **off)
src = re.search(r"```(?:python)?\n(.*?)```", m["content"], re.S)
ns = {}
try: exec(src.group(1), ns); r = ns["merge"]([1, 4, 9], [2, 4, 7, 11]) == [1, 2, 4, 4, 7, 9, 11] and ns["merge"]([], [3]) == [3]
except Exception as ex: r = False; print(ex)
check("its code runs", r)
h += [{"role": "assistant", "content": m["content"]}, U("Now the same function as a generator that also accepts any number of sorted lists. Only the code block.")]
m, t, f = chat("second turn", h, 500, 60, **off)
check("the second turn keeps the first", t["cache_n"] > 20 and f == "stop", f"kept {t['cache_n']}")
m, t, f = chat("thinking", [U("A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip? End with only the number.")], 700, 200, reasoning_effort="high")
check("thinking, then the answer", bool(m.get("reasoning_content")) and "155" in (m["content"] or ""), f"{len(m.get('reasoning_content') or '')} characters of thinking")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a town", "parameters": {"type": "object", "properties": {"town": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["town"]}}}]
h = [U("What is the weather in Oslo right now? Use the tool.")]
m, t, f = chat("tool call", h, 200, tools=tools, **off)
tc = m.get("tool_calls") or []
args = json.loads(tc[0]["function"]["arguments"]) if tc else {}
check("a tool call", f == "tool_calls" and tc[0]["function"]["name"] == "get_weather" and "Oslo" in args.get("town", ""), str(args))
if tc:
    h += [m, {"role": "tool", "tool_call_id": tc[0]["id"], "content": '{"temp_c": -3, "sky": "snow"}'}]
    m, t, f = chat("after the tool", h, 120, tools=tools, **off)
    check("the tool's result in the answer", "3" in m["content"] and "snow" in m["content"].lower(), m["content"][:120])
# streaming: the pieces are the reply, the time to the first one
r = urllib.request.Request(base + "/v1/chat/completions", json.dumps({"messages": [U("Count from 1 to 30, separated by commas.")], "max_tokens": 120, "temperature": 0, "stream": True, **off}).encode(), {"Content-Type": "application/json"})
t0, first, txt, last = time.time(), 0, "", {}
for line in urllib.request.urlopen(r, timeout=600):
    if not line.startswith(b"data: ") or b"[DONE]" in line: continue
    d = json.loads(line[6:])
    c = d["choices"][0]["delta"].get("content") if d.get("choices") else None
    if c: first = first or time.time() - t0; txt += c
    last = d
check("streaming", all(str(i) in txt for i in range(1, 31)), f"first piece after {first:.2f} s, {last.get('timings', {}).get('predicted_per_second', 0):.1f} tok/s")
# a client that leaves in the middle
u = re.match(r"http://([^:/]+):(\d+)", base)
s = socket.create_connection((u.group(1), int(u.group(2))))
b = json.dumps({"messages": [U("Write a very long story about the sea.")], "max_tokens": 2000, "stream": True, **off}).encode()
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
s.recv(4096); time.sleep(3); s.close(); t0 = time.time()
m, t, f = chat("after a client left", [U("What is 9 + 8? The number only.")], 16, **off)
check("the engine goes on after a client left", m["content"].strip().rstrip(".") == "17" and time.time() - t0 < 30, f"{time.time() - t0:.1f} s")
if long_f:
    x = open(long_f, encoding="utf-8", errors="replace").read()[:60000]
    k = len(x) * 2 // 5
    x = x[:k] + "\n\nNote for the reader: the storage room's door code is 7-4-1-9-Kappa.\n\n" + x[k:]
    m, t, f = chat("long text", [U("Text:\n\n" + x + "\n\nWhat is the storage room's door code? Answer with the code only.")], 40, **off)
    check("a fact in a long text", "7-4-1-9" in m["content"], f"{t['prompt_n']} tokens")
    m, t, f = chat("long text, summary", [U("Text:\n\n" + x + "\n\nSummarize the text in about 150 words.")], 260, 300, **off)
    check("its summary", len(m["content"]) > 300 and t["cache_n"] > 5000, f"kept {t['cache_n']}")
sys.exit(1 if bad else 0)
