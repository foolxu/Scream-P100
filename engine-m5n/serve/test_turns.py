#!/usr/bin/env python3
"""test_turns.py PORT TEXT.txt OUT.json one|turns [REF.json]: several conversations against a running m5n_server.py, greedy.

TEXT (plain text, 400 KB or more) gives the documents of three conversations: A (~27k tokens), B (~10k) and C (~27k), three turns each; Av leaves
A after its first turn, T is a short question. `one` asks them one after the other, so nothing has to come back; `turns` mixes them, so A, B and C
wait in RAM and come back (M5N_PARK_MIB). With REF every reply is compared: SAME, or DIFFERENT, and the reused tokens where they differ. A
conversation that found no room and was read again may differ from one that went on from its last turn, as it does without parking: a long prompt
is read in FP16 chunks, a turn's few new tokens are not."""
import json, sys, time, urllib.request

U = f"http://127.0.0.1:{sys.argv[1]}"
TEXT, OUT, MODE = sys.argv[2:5]
s = open(TEXT, encoding="utf-8").read()
if len(s) < 380000:
    sys.exit("TEXT is too short")
DOC = {"A": s[1000:100000], "B": s[200000:240000], "C": s[300000:380000]}
Q = ["Summarise the document above in about 100 words.", "Name three facts from it, one line each.", "Write one sentence about its last part."]
H, out = {}, {}


def ask(name, msgs):
    t0 = time.time()
    b = {"messages": msgs, "temperature": 0, "max_tokens": 160, "reasoning_effort": "low"}
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(r, timeout=900).read())
    m, t = j["choices"][0]["message"], j["timings"]
    out[name] = [m.get("reasoning_content") or "", m.get("content") or "", t.get("cache_n", 0)]
    print(f"  {name:3s} {t.get('cache_n', 0):6d} reused, {t['prompt_n']:6d} read in {t['prompt_ms'] / 1e3:6.2f} s, {t['predicted_n']} at "
          f"{t['predicted_per_second']:.0f} tok/s; first token after {time.time() - t0 - t['predicted_ms'] / 1e3:.2f} s", flush=True)
    return m.get("content") or ""


for x in {"one": "A1 A2 A3 Av B1 B2 B3 C1 C2 C3 T", "turns": "A1 T A2 B1 C1 A3 C2 B2 T C3 B3 Av"}[MODE].split():
    if x == "T":
        ask(x, [{"role": "user", "content": "Write a title of at most five words for a talk about old lighthouses."}])
    elif x == "Av":
        ask(x, H["A"][:2] + [{"role": "user", "content": "Which year is named first in it? One line."}])
    else:
        c, i = x[0], int(x[1])
        H.setdefault(c, []).append({"role": "user", "content": DOC[c] + "\n\n" + Q[0] if i == 1 else Q[i - 1]})
        H[c].append({"role": "assistant", "content": ask(x, H[c])})
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
if len(sys.argv) > 5:
    r, bad = json.load(open(sys.argv[5])), 0
    for k in sorted(out):
        same = out[k][:2] == r[k][:2]
        bad += not same
        print(f"  {k:3s} {'SAME' if same else 'DIFFERENT'}" + ("" if out[k][2] == r[k][2] else f" ({out[k][2]} tokens reused, {r[k][2]} in the reference)"))
    sys.exit(bool(bad))
