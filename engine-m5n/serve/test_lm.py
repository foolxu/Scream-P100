# test_lm.py (20 Dec 2026): two requests with one long document (temperature 0): the second keeps the first ~70 % of the
# document and asks something else, so the server goes back to a snapshot inside it. Prints answers and timings as JSON.
#   python3 test_lm.py PORT DOC OUT.json
import json, sys, time, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"
doc = open(sys.argv[2], encoding="utf-8").read()[:52000]
def post(msgs):
    body = {"model": "x", "messages": msgs, "temperature": 0, "max_tokens": 48, "stream": False}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=900)
    j = json.loads(r.read())
    return {"s": round(time.time() - t0, 2), "text": (j["choices"][0]["message"].get("reasoning_content") or "") + "|" + (j["choices"][0]["message"].get("content") or ""), "usage": j.get("usage"),
            "timings": j.get("timings")}
out = {}
out["r1"] = post([{"role": "user", "content": doc + "\n\nIn one sentence: what is this document about?"}])
out["r2"] = post([{"role": "user", "content": doc[:36000] + "\n\nName three technical terms used above."}])
out["r3"] = post([{"role": "user", "content": doc + "\n\nIn one sentence: what is this document about?"}])
json.dump(out, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
for k, v in out.items(): print(k, v["s"], "s", v["usage"], repr((v["text"] or "")[:120]))
