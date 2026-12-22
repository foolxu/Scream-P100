#!/usr/bin/env python3
"""plan_sim.py LOG [LOG ...] (22 Dec 2026): how fast a rule for the drafts writes, without the cards.

LOG comes from `MG_JUDGE_ROWS=8,4 MG_JUDGE_LOG=LOG mg --judge 1 --seqs REPLIES.bin --drafter ...`: at every place of every reply (MG_LOG_TOKS) the
drafter's guesses in blocks of 8 and of 4, their confidence, and which of them the reply really has. A reply does not depend on its drafts, so
any rule can be walked through it. The times are the engine's at 125 W."""
import struct
import sys
from collections import defaultdict

TW = [0, 19.1, 21.1, 23.5, 27.1, 30.7, 33.5, 36.0, 38.5]   # a window of n tokens (ms)
BLOCK = {8: 6.5, 5: 5.3, 4: 4.65, 3: 4.3}                  # the drafter's block, the last window's features included
# how often a guess of confidence q stood when all before it did: the first table (674 places, 21 Dec), and 7,719 places (22 Dec)
OLD = ([0, .25, .35, .45, .55, .65, .75, .85, .935, .985, 1], [0, .21, .24, .42, .48, .57, .65, .70, .83, .98, .99])
NEW = ([0, .17, .256, .352, .451, .549, .649, .752, .842, .912, .956, .982, .995, 1], [0, .055, .10, .21, .315, .393, .463, .549, .656, .736, .798, .866, .936, .995])


def chance(t, q):
    x, y = t
    i = 1
    while i < len(x) - 1 and q > x[i]:
        i += 1
    return y[i - 1] + (y[i] - y[i - 1]) * min(1.0, (q - x[i - 1]) / (x[i] - x[i - 1]))


def load(path):
    """{record: {rows: [(confidences, accepted)] by place}}"""
    out, b = defaultdict(lambda: defaultdict(list)), open(path, "rb").read()
    for o in range(0, len(b) - 43, 44):
        rec, _, k, good = struct.unpack_from("4i", b, o)
        rows, k, a = k >> 8, k & 255, 0
        while a < k and good >> a & 1:
            a += 1
        out[rec][rows].append((struct.unpack_from("7f", b, o + 16)[:k], a))
    return out


def walk(rec, run, table, rows, pause, own=False):
    """one reply: (ms, tokens, tokens written while drafts paused); run: the engine's running means; rows 0: 4 or 8 as the text goes;
    own: the table's chances of failing scaled by the reply's own rate"""
    n = len(next(iter(rec.values())))
    ms = i = paused = off = tried = 0
    hold, p_ms, p_tok, r = 48, 4 * TW[1], 5.0, rows or 4
    f_exp = f_got = 0.0
    while i < n:
        if off > 0:
            t, got, off, paused = TW[1], 0, off - 1, paused + 1
        else:
            q, a = rec[r][i]
            tok = run[0] / run[1]
            cum = expect = 1.0
            best, nd = tok - TW[1], 0
            g = max(.625, min(1.6, (f_got + 6) / (f_exp + 6))) if own else 1.0
            for j, c in enumerate(q):   # the number of drafts that is worth most
                cum *= 1 - min(1, (1 - chance(table, c)) * g)
                expect += cum
                if expect * tok - TW[j + 2] > best:
                    best, nd = expect * tok - TW[j + 2], j + 1
            got, t = min(a, nd), BLOCK[r] + TW[nd + 1]
            f_exp, f_got = f_exp * .99, f_got * .99
            for j in range(min(nd, got + 1)):
                f_exp, f_got = f_exp + 1 - chance(table, q[j]), f_got + (j >= got)
            if not rows:
                r = 8 if (r == 4 and nd == 3 and (got == 3 or own and cum > .5)) or (r == 8 and nd >= 4) else 4
            if pause:
                p_ms += t - p_ms / 32
                p_tok += got + 1 - p_tok / 32
                tried += 1
                if p_ms > 1.04 * p_tok * TW[1]:
                    off, hold, tried, p_ms, p_tok = hold, min(2 * hold, 256), 0, 4 * TW[1], 5.0
                elif tried >= 64:
                    hold = 48
        ms += t
        i += got + 1
        run[0] += .02 * (t - run[0])
        run[1] += .02 * (got + 1 - run[1])
    return ms, n, paused


def main():
    recs = [r for p in sys.argv[1:] for _, r in sorted(load(p).items())]
    for name, table, rows, pause, own in (("blocks of 8, the first table", OLD, 8, False, False), ("blocks of 8", NEW, 8, False, False), ("+ pauses", NEW, 8, True, False),
                                          ("+ blocks of 4 or 8", NEW, 0, True, False), ("+ the reply's own rate (the engine)", NEW, 0, True, True)):
        run, each, tot = [33.0, 3.0], [], [0, 0, 0]
        for r in recs:
            w = walk(r, run, table, rows, pause, own)
            tot = [x + y for x, y in zip(tot, w)]
            each.append(1e3 * w[1] / w[0])
        print(f"{name:36s} {1e3 * tot[1] / tot[0]:6.2f} tok/s, slowest {min(each):5.1f}, paused {100 * tot[2] / tot[1]:4.1f} % | " + " ".join(f"{x:.0f}" for x in each))


main()
