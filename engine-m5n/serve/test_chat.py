# test_chat.py (19 Dec 2026): m5n_server.py end to end on a port: a question (no stream), the same conversation's next
# turn (streamed: the prompt's start comes from the engine's snapshot), a tool call and its result.
#   python3 test_chat.py PORT
import json, sys, time, urllib.error, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"


def post(path, body, stream=False):
    req = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r0 = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode("utf-8", "replace")}, time.time() - t0
    with r0 as r:
        if not stream:
            return json.loads(r.read()), time.time() - t0
        parts, first = {"reasoning_content": "", "content": "", "tool_calls": []}, None
        last = None
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if "error" in d:
                return d, time.time() - t0
            ch = d["choices"][0]
            for k in ("reasoning_content", "content"):
                if ch["delta"].get(k):
                    first = first or time.time() - t0
                    parts[k] += ch["delta"][k]
            parts["tool_calls"] += ch["delta"].get("tool_calls") or []
            last = d
        return {"parts": parts, "finish": last["choices"][0]["finish_reason"], "timings": last.get("timings"), "first": first}, time.time() - t0


def show(tag, res, dt):
    print(f"=== {tag}: {dt:.1f} s")
    if "choices" in res:
        m = res["choices"][0]["message"]
        print("reasoning:", (m.get("reasoning_content") or "")[:400].replace("\n", " "))
        print("content:", (m.get("content") or "")[:800])
        print("tool_calls:", m.get("tool_calls"))
        print("finish:", res["choices"][0]["finish_reason"], "timings:", json.dumps(res.get("timings")))
    else:
        print(json.dumps(res, ensure_ascii=False)[:1500])


sysmsg = {"role": "system", "content": "You are a helpful assistant. Answer briefly."}
msgs = [sysmsg, {"role": "user", "content": "What is the longest river in Austria, and which large towns does it flow through?"}]
res, dt = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 700, "reasoning_effort": "low", "temperature": 0})
show("1 question (low effort, greedy)", res, dt)
m = res["choices"][0]["message"]
print("assistant message going back:", json.dumps(m, ensure_ascii=False)[:600])
msgs += [{"role": "assistant", "content": m["content"], "reasoning_content": m.get("reasoning_content")},
         {"role": "user", "content": "How long is that river?"}]
res, dt = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 500, "reasoning_effort": "low", "temperature": 0, "stream": True}, True)
show("2 next turn (streamed)", res, dt)
tools = [{"type": "function", "function": {"name": "weather", "description": "The current weather in a town", "parameters": {"type": "object",
          "properties": {"town": {"type": "string", "description": "the town's name"}}, "required": ["town"]}}}]
m2 = [sysmsg, {"role": "user", "content": "What is the weather in Graz right now?"}]
res, dt = post("/v1/chat/completions", {"messages": m2, "tools": tools, "max_tokens": 600, "reasoning_effort": "low", "temperature": 0})
show("3 tool call", res, dt)
tc = (res["choices"][0]["message"].get("tool_calls") or [None])[0]
if tc:
    m2 += [{"role": "assistant", "content": res["choices"][0]["message"].get("content") or "", "tool_calls": [tc]},
           {"role": "tool", "tool_call_id": tc["id"], "content": "{\"town\": \"Graz\", \"temperature\": 4, \"sky\": \"cloudy, light rain\"}"}]
    res, dt = post("/v1/chat/completions", {"messages": m2, "tools": tools, "max_tokens": 600, "reasoning_effort": "low", "temperature": 0})
    show("4 after the tool's result", res, dt)
print(json.dumps(json.loads(urllib.request.urlopen(U + "/slots").read()), ensure_ascii=False))
