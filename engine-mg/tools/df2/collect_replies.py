# collect_replies.py PORT OUT.json (21 Dec 2026): replies of Muse Glimmer for judging its DFlash 2 drafter offline. The engine behind the server logs every
# conversation's token ids (MG_LOG_TOKS). Each prompt twice: as the server samples by default (temperature 1.0, top_p 0.95, top_k 64) and
# greedy. The order (category, mode) goes to meta.json, the records are in the same order.
import json, sys, time, urllib.request
port, out = sys.argv[1], sys.argv[2]
P = [
 ("code", "high", "Write a Python class LRUCache with get and put in O(1), then three unit tests for it."),
 ("code", "low", "Write a C++ function that parses a CSV line with quoted fields and returns a vector of strings. Include a short main that shows it."),
 ("code", "high", "This function is slow for large n, make it fast and explain why:\n\ndef f(n):\n    r = []\n    for i in range(n):\n        if i not in r and all(i % k for k in range(2, i)):\n            r.append(i)\n    return r"),
 ("code", "low", "Write a React component that shows a list of todos with add, toggle and delete, using hooks and TypeScript."),
 ("code", "high", "Write a SQL query that returns, for each customer, the last order and the running total of the order amounts. Tables: customers(id, name), orders(id, customer_id, amount, created_at)."),
 ("code", "low", "Write a bash script that finds the ten largest files under a directory, prints their sizes in human units and asks before it deletes each of them."),
 ("en", "low", "Explain how a refrigerator works to a curious twelve year old."),
 ("en", "high", "Compare the advantages and drawbacks of electric and diesel buses for a mid-sized city."),
 ("en", "low", "Write a short story (about 250 words) about a lighthouse keeper who finds a message in a bottle."),
 ("en", "high", "What caused the fall of the Western Roman Empire? Give the main schools of thought."),
 ("en", "low", "Write a polite email to a supplier asking why a delivery of sensors is two weeks late and proposing a new date."),
 ("reasoning", "high", "A train leaves Ljubljana at 8:10 at 80 km/h, another leaves Maribor (128 km away) towards it at 8:25 at 100 km/h. When and where do they meet?"),
 ("reasoning", "high", "How many ways are there to place 3 non-attacking rooks on a 5 x 5 board? Show the reasoning."),
 ("reasoning", "high", "Three boxes are labelled apples, oranges and mixed, and all labels are wrong. You may draw one fruit from one box. How do you fix the labels?"),
 ("reasoning", "xhigh", "Find all integer solutions of x^2 - 5 y^2 = 4 with 0 < x < 200."),
]
def ask(q, effort, mx, **kw):
    b = {"messages": [{"role": "user", "content": q}], "reasoning_effort": effort, "max_tokens": mx, **kw}
    return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                                             {"Content-Type": "application/json"}), timeout=900).read())
meta = []
t0 = time.time()
for i, (c, e, q) in enumerate(P):
    for mode, kw in (("sampled", {"seed": 100 + i}), ("greedy", {"temperature": 0})):
        r = ask(q, e, 420, **kw)
        meta.append({"cat": c, "effort": e, "mode": mode, "n": r["usage"]["completion_tokens"], "finish": r["choices"][0]["finish_reason"],
                     "tps": round(r["timings"]["predicted_per_second"], 1)})
        print(len(meta), c, mode, meta[-1]["n"], meta[-1]["finish"], f"{time.time() - t0:.0f} s", flush=True)
ask("Hi", "low", 1)   # the last record is logged when the next conversation starts
json.dump(meta, open(out, "w"), indent=0)
