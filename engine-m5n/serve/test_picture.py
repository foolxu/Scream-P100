# test_picture.py (20 Dec 2026): m5n_server.py with a picture (a data: URL), then the conversation's next turn with the same
# picture in its history (the encoder's cache and the engine's prefix reuse).
#   python3 test_picture.py PORT PICTURE
import base64, json, sys, time, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"
pic = "data:image/jpeg;base64," + base64.b64encode(open(sys.argv[2], "rb").read()).decode()


def post(body):
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.loads(r.read())
    return res, time.time() - t0


msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": pic}},
                                     {"type": "text", "text": "Describe this picture in three sentences. If it has text, quote the biggest line."}]}]
res, dt = post({"messages": msgs, "max_tokens": 600, "temperature": 0, "reasoning_effort": "low"})
m = res["choices"][0]["message"]
print(f"=== 1: {dt:.1f} s, timings {json.dumps(res.get('timings'))}")
print("content:", (m.get("content") or "")[:900])
msgs += [{"role": "assistant", "content": m.get("content") or ""}, {"role": "user", "content": "What is in the picture? Answer in one sentence."}]
res, dt = post({"messages": msgs, "max_tokens": 600, "temperature": 0, "reasoning_effort": "low"})  # 300 ate by reasoning_content on mg (23 Dec); 600 is safe
print(f"=== 2: {dt:.1f} s, timings {json.dumps(res.get('timings'))}")
print("content:", (res["choices"][0]["message"].get("content") or "")[:600])
