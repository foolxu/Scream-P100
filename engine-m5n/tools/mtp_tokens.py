#!/usr/bin/env python3
"""mtp_tokens.py: the common tokens the MTP head drafts from (M5N_MTP_TOKENS), a bit a token of the 262,144.

    python3 tools/mtp_tokens.py --model NANO.gguf --tok serve/m5n_tok --out serve/mtp_tokens.bin [--n 65536] GROUP=GLOB [GROUP=GLOB ..]

Counts the tokens of your texts (every group weighs the same, however long it is), keeps the N most frequent and fills up with the lowest
ids (the merges the tokenizer learned first). A token that is not in the file is never drafted, only written: replies stay the same.
"""
import argparse, glob, math, os, subprocess

V = 262144
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=65536)
ap.add_argument("--max", type=int, default=12_000_000, help="characters read a group")
ap.add_argument("groups", nargs="+")
a = ap.parse_args()
p = subprocess.Popen([a.tok, "--model", a.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
p.stdout.readline()


def tok(t):
    b = t.encode("utf-8", "replace")
    p.stdin.write(b"%d 0\n" % len(b) + b)
    p.stdin.flush()
    return [int(x) for x in p.stdout.readline().split()[1:]]


w = [0.0] * V
for g in a.groups:
    name, pat = g.split("=", 1)
    c, n, ch = {}, 0, 0
    for f in sorted(x for q in pat.split(",") for x in glob.glob(q, recursive=True)):
        try:
            t = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        for i in range(0, len(t), 100_000):
            if ch >= a.max:
                break
            ids = tok(t[i:i + 100_000])
            ch += 100_000
            n += len(ids)
            for x in ids:
                c[x] = c.get(x, 0) + 1
    for x, k in c.items():
        w[x] += k / max(1, n)
    print(f"{name}: {n} tokens, {len(c)} different")
seen = sum(1 for x in w if x)
best = sorted(range(V), key=lambda i: (-w[i], i))[:a.n]
bits = bytearray(V // 8)
for i in best:
    bits[i // 8] |= 1 << (i % 8)
open(a.out, "wb").write(bits)
print(f"{len(best)} tokens in {a.out} ({min(seen, a.n)} of them counted, the rest by id)")
