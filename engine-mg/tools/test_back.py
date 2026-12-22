#!/usr/bin/env python3
"""test_back.py ENGINE MODEL TOKENS [DRAFTER] (22 Dec 2026): going back in a conversation must not change a reply. The window layers keep only the
last rows in a ring, so an edited or cancelled prompt has to find out what the ring still holds (mg.cu: MgServe::rewind, mg_park.cuh).
TOKENS: int32 ids of a text of 17,000 tokens or more. Every checked request is written twice: after requests that went back, were
stopped halfway or parked another conversation, and in a second process that reads it whole from position 0. Cuts at multiples
of the chunk (1024), so both read the same chunks and the replies must be the same tokens."""
import array
import os
import random
import subprocess
import sys
import time

exe, model, tokf = sys.argv[1:4]
drafter = sys.argv[4:5]
T = array.array("i", open(tokf, "rb").read()).tolist()
assert len(T) >= 17000
C, N = 1024, 48


def start(**env):
    cmd = [exe, "--serve", "--native", model, "--max-context", "32768"] + (["--mtp", drafter[0], "--spec", "7"] if drafter else [])
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                         env={**os.environ, "MG_CHUNK": str(C), **env})
    while not p.stdout.readline().startswith("READY"):
        assert p.poll() is None, "the engine did not start"
    return p


def gen(p, ids, n=N, stop=0):   # stop: STOP after this many chunks of the prompt
    p.stdin.write(f"GEN {n} temperature=0 " + ",".join(map(str, ids)) + "\n")
    out, reused, chunks = [], 0, 0
    while True:
        w = p.stdout.readline().split()
        assert w, "the engine has ended"
        if w[0] == "RESUME":
            reused = int(w[1])
        elif w[0] == "PP":
            chunks += 1
            if chunks == stop:
                p.stdin.write("STOP\n")
        elif w[0] == "T":
            out.append(int(w[1]))
        elif w[0] in ("DONE", "ERR"):
            assert w[0] == "DONE", " ".join(w)
            return out, reused



def quit(p):   # (the engine ends when its input does)
    p.stdin.write("QUIT\n")
    p.stdin.close()
    p.wait()


# (name, ids, tokens to write, stop after, checked)
R = [("a prompt", T[:10200], 1, 0, False),
     ("1,010 back, 20 new", T[:9190] + T[15000:15020], 1, 0, False),
     ("1,018 back again", T[:8192] + T[16000:16060], N, 0, True),
     ("another chat", T[12000:14048], 1, 0, False),
     ("it goes on", T[12000:17000], 1, 0, False),
     ("edited, stopped after a chunk", T[12000:15072] + T[100:4100], 1, 1, False),
     ("a third chat", T[11000:11050], 8, 0, False),
     ("the second one, edited elsewhere", T[12000:16096] + T[500:560], N, 0, True),
     ("the first one again", T[:8192] + T[16000:16060] + T[5000:5040], 8, 0, False)]
rnd, base = random.Random(5), 0
for i in range(5):   # chats that go back by any number of tokens, some stopped; then a checked one
    for _ in range(3):
        a = rnd.randrange(2000, 9000)
        R.append((f"random {i}", T[:a] + T[13000 + 50 * i:][:rnd.randrange(20, 1500)], rnd.randrange(1, 60), rnd.choice([0, 0, 1]), False))
    R.append((f"after random {i}", T[:C * rnd.randrange(2, 9)] + T[14000 + 100 * i:][:60], N, 0, True))
t0 = time.time()
p, got = start(), {}
for i, (name, ids, n, stop, chk) in enumerate(R):
    out, reused = gen(p, ids, n, stop)
    if chk:
        got[i] = (out, reused)
quit(p)
t1 = time.time()
p, bad = start(MG_SNAPS="0", MG_PARK_MIB="0"), 0
for i, (out, reused) in got.items():
    gen(p, [R[i][1][0] + 1] * 20, 1)   # nothing shared: the next one is read from 0
    ref, r0 = gen(p, R[i][1])
    same = next((k for k, (x, y) in enumerate(zip(out, ref)) if x != y), min(len(out), len(ref)))
    ok = out == ref and r0 == 0
    bad += not ok
    print(f"{R[i][0]:34s} {len(R[i][1]):6d} tokens, {reused:5d} reused: " + ("the same reply" if ok else f"DIFFERENT from token {same}"), flush=True)
quit(p)
print(f"{len(got) - bad} of {len(got)} replies the same ({t1 - t0:.0f} s + {time.time() - t1:.0f} s)")
sys.exit(bad > 0)
