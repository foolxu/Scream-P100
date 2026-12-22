import json, sys, time, urllib.request
U = sys.argv[1]
doc = open(sys.argv[2]).read()
def post(msgs):
    b = {"messages": msgs, "reasoning_effort": "low", "max_tokens": 300}
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900).read())
    return r, time.time() - t
m = [{"role": "user", "content": "Here is a document:\n\n" + doc + "\n\nSummarize it in three bullet points."}]
r, dt = post(m)
tm = r["timings"]
print(f"1) {dt:.1f} s: read {tm['prompt_n']} at {tm['prompt_per_second']:.0f} tok/s, wrote {tm['predicted_n']} at {tm['predicted_per_second']:.1f} tok/s")
print("   ", (r["choices"][0]["message"]["content"] or "")[:400].replace("\n", " | "))
m += [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}, {"role": "user", "content": "Which build backends does it mention?"}]
r, dt = post(m)
tm = r["timings"]
print(f"2) {dt:.1f} s: reused {tm['cache_n']}, read {tm['prompt_n']} at {tm['prompt_per_second']:.0f} tok/s, wrote {tm['predicted_n']} at {tm['predicted_per_second']:.1f} tok/s")
print("   ", (r["choices"][0]["message"]["content"] or "")[:300].replace("\n", " | "))
