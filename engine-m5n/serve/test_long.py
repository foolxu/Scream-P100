# test_long.py (19 Dec 2026): m5n_server.py with a long prompt (the repo's README as a document to summarize, ~4k tokens) and the
# next turn: the first read in chunks, the second only the new tokens.
#   python3 test_long.py PORT FILE
import json, sys, time, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"
doc = open(sys.argv[2], encoding="utf-8").read()[:14000]


def post(body):
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read()), time.time() - t0


msgs = [{"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Read the document and say in three bullet points what this project does.\n\n" + doc}]
res, dt = post({"messages": msgs, "max_tokens": 900, "reasoning_effort": "low", "temperature": 0})
m = res["choices"][0]["message"]
print(f"=== 1: {dt:.1f} s, timings {json.dumps(res['timings'])}")
print(m["content"][:1200])
msgs += [{"role": "assistant", "content": m["content"], "reasoning_content": m.get("reasoning_content")},
         {"role": "user", "content": "Which graphics cards does it use?"}]
res, dt = post({"messages": msgs, "max_tokens": 500, "reasoning_effort": "low", "temperature": 0})
print(f"=== 2: {dt:.1f} s, timings {json.dumps(res['timings'])}")
print(res["choices"][0]["message"]["content"][:800])
