#!/usr/bin/env python3
# test_engine.py (22 Dec 2026): ds4 --serve over its line protocol, token ids only (no tokenizer): a reply twice, the next turn, a change
# far back, one just before the end, a conversation that others interrupt, prompt-lookup drafts against none, a sampled reply twice with one seed, STOP,
# an over-long prompt.
#   python3 test_engine.py ENGINE MODEL.gguf TOKENS.bin [CTX] [N prompt tokens]     (DS4_* as the engine takes them)
import os, struct, subprocess, sys, time
eng, model, tokf = sys.argv[1:4]
ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
raw = open(tokf, "rb").read()
ids = list(struct.unpack(f"<{len(raw) // 4}i", raw))
ids = ids[:int(sys.argv[5])] if len(sys.argv) > 5 else ids
p = subprocess.Popen([eng, "--serve", "--native", model, "--max-context", str(ctx), "--lookup", "3"] + (["--spec", os.environ.get("DS4_SPEC", "1")] if os.environ.get("DS4_MTP") else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
parks = False
while True:
    l = p.stdout.readline()
    if not l: sys.exit("the engine ended")
    if l.startswith("INFO"): parks = " conversation_cache_mib=0 " not in l + " "
    if l.startswith("READY"): break
bad = 0
def gen(q, n, kv="", stop_at=0):
    p.stdin.write(f"GEN {n} {kv} {','.join(map(str, q))}\n".replace("  ", " ")); p.stdin.flush()
    out, kept, t0 = [], 0, time.time()
    while True:
        l = p.stdout.readline().split()
        if not l: sys.exit("the engine ended")
        if l[0] == "T":
            out.append(int(l[1]))
            if stop_at and len(out) == stop_at: p.stdin.write("STOP\n"); p.stdin.flush()
        elif l[0] == "RESUME": kept = int(l[1])
        elif l[0] == "DONE": return out, kept, l
        elif l[0] == "ERR": return out, -1, l
def check(name, ok, note=""):
    global bad
    bad += not ok
    print(("ok   " if ok else "BAD  ") + name, note, flush=True)
same = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
a, k, d = gen(ids, 24); check("a reply", len(a) == 24 and k == 0, " ".join(d))
b, k, d = gen(ids, 24); check("the same again: goes on from the prompt's copy", b == a and k >= len(ids) - 1, f"kept {k}, same {same(a, b)}/24")
q = ids + a + ids[5:25]
c, k, d = gen(q, 16); check("the next turn reads only what is new", k >= len(ids) + 20, f"kept {k} of {len(q)}")
q2 = ids[:-2] + [7, 8, 9]
e, k, d = gen(q2, 8); check("a change 2 tokens before the prompt's end", k == len(ids) - 2, f"kept {k}")
f, k, d = gen(ids[:40] + ids[60:], 8); check("a change far back", k <= 40, f"kept {k}")
b, k, d = gen(ids, 24); check("the first prompt after all that", b == a, f"kept {k}, same {same(a, b)}/24")
if parks and len(ids) >= 2 * int(os.environ.get("DS4_PARK_MIN", 512)):   # two texts in turns, each against the same turn from the same copy without the other one
    other = ids[len(ids) // 2:] + ids[:len(ids) // 2]
    q = ids + b + ids[5:25]; gen(ids, 1); c1, k1, d = gen(q, 24); gen(ids, 1)
    o, k, d = gen(other, 24); check("another text", k == 0, f"kept {k}"); o, k, d = gen(other, 24); gen(ids[7:40], 2)
    c2, k2, d = gen(q, 24); check("back to the first: nothing of it is read again", c2 == c1 and k2 == k1 >= len(ids) - 1, f"kept {k2} of {len(q)}, same {same(c1, c2)}/24")
    e, k, d = gen(other, 24); check("and to the other one", e == o and k >= len(ids) - 1, f"kept {k}, same {same(o, e)}/24")
    gen(ids[7:40], 2); e, k, d = gen(ids[:-2] + [7, 8, 9], 8); check("a change 2 tokens before a parked prompt's end", k == len(ids) - 2, f"kept {k}")
rep = (ids[:30] * 6)[:170]
g, k, d = gen(rep, 40); check("a repeating prompt", len(g) == 40, f"drafts {d[6]} of {d[7]} stood")
if os.environ.get("DS4_LOOKUP_POLICY") == "2":   # the last reply's tokens as drafts, every 5th position's wrong
    x, k, d = gen(ids, 64); x, k, d = gen(ids, 64); y, k, e = gen(ids, 64)
    check("windows with right and wrong drafts", x == y and int(d[6]) > 20 and int(d[7]) > int(d[6]), f"same {same(x, y)}/64, drafts {d[6]} of {d[7]} stood")
    check("and the reply without drafts", x[:24] == a, f"same {same(x, a)}/24")
kv = "temperature=0.8 top_p=0.95 seed=5"
gen(ids, 4); s1, k1, d = gen(ids, 24, kv); s2, k2, d = gen(ids, 24, kv)   # both go on from the same copy
check("sampled, one seed twice", s1 == s2 and k1 == k2, f"kept {k1} and {k2}, same {same(s1, s2)}/24, differs from greedy at {same(s1, a)}")
h, k, d = gen(ids, 400, stop_at=5); check("STOP", len(h) < 60 and d[5] == "cancel", " ".join(d))
h, k, d = gen(ids, 24); check("after the STOP", h == a, f"same {same(a, h)}/24")
h, k, d = gen(ids * (ctx // len(ids) + 1), 4); check("a prompt longer than the context is refused", d[0] == "ERR", " ".join(d)[:90])
h, k, d = gen(ids, 24); check("and the engine goes on", h == a, f"same {same(a, h)}/24")
p.stdin.write("QUIT\n"); p.stdin.flush()
check("QUIT", p.wait(60) == 0)
sys.exit(1 if bad else 0)
