#!/usr/bin/env python3
# policy.py TRACE...: which rule for the drafter writes fastest, without the cards. TRACE: what the server writes with HY41_DRAFT_TRACE=FILE (windows of one
# token, the drafter asked at every position), a line a position: length of the conversation, its last token, ms for the block, then token:sureness
import sys
C = [0, 22.0, 30.5, 39.5, 46.5, 67.0, 76.0, 86.0, 95.0]   # ms, windows of 1 .. 8 tokens (two P100 at 125 W, experts of the text mostly in VRAM; 5 and more: the older launches)
PB, TW = 10, 8
def block(n): return 2.2 + 0.42 * n   # ms for a block of n drafts
def load(f):
    out, cur, at = [], [], None
    for l in open(f):
        w = l.split()
        if len(w) < 3: continue
        s, last = int(w[0]), int(w[1])
        d = [(int(a), float(b)) for a, b in (x.split(":") for x in w[3:])]
        if at is None or s != at + 1:
            if len(cur) > 40: out.append(cur)
            cur = []
        cur.append((last, d)); at = s
    if len(cur) > 40: out.append(cur)
    return out
class Cal:   # how often a draft stands that the drafter was so sure of
    def __init__(s): s.a = [8.0] * PB; s.h = [8 * (i + 0.5) / PB for i in range(PB)]
    def p(s, x): b = min(PB - 1, int(x * PB)); return s.h[b] / s.a[b]
    def learn(s, sure, stood):
        for i, x in enumerate(sure):
            if i > stood: break
            b = min(PB - 1, int(x * PB)); s.a[b] = s.a[b] * 0.98 + 1; s.h[b] = s.h[b] * 0.98 + (i < stood)
def stands(t, i, d, k):
    a = 0
    while a < k and i + 1 + a < len(t) and d[a][0] == t[i + 1 + a][0]: a += 1
    return a
def run(t, cal, rule):
    i = ms = blocks = tried = stood = 0; W = [0] * 9
    while i < len(t) - 1:
        d = t[i][1]; keep = a = 0
        n = min(rule.asks(i), len(d), len(t) - 1 - i)
        if n > 0:
            e = ch = 1; r = 1 / C[1]
            for k in range(1, n + 1):
                ch *= cal.p(d[k - 1][1]); e += ch
                if e / C[k + 1] > r: r, keep = e / C[k + 1], k
            a = stands(t, i, d, keep); ms += block(n); blocks += 1
            rule.saw(i, n, keep, r * C[keep + 1], a, [x[1] for x in d[:n]])
            cal.learn([x[1] for x in d[:keep]], a); tried += keep; stood += a
        else: rule.saw(i, 0, 0, 1, 0, [])
        ms += C[keep + 1]; W[keep + 1] += 1; i += a + 1
    return ms, blocks, tried, stood, W
class Length:   # engine's block_len / block_took
    def __init__(s): s.want = 7
    def took(s, k, n): s.want = max(3, min(7, n + 2 if k >= n - 1 else max(k + 2, s.want - 1)))
class Never:
    def asks(s, i): return 0
    def saw(s, *a): pass
class Always(Length):
    def asks(s, i): return s.want
    def saw(s, i, n, keep, e, a, su): s.took(keep, n)
class Old(Length):   # 24 Dec
    def __init__(s): super().__init__(); s.gain = 1; s.rest = 0; s.nap = 32
    def asks(s, i): return s.want if i >= s.rest else 0
    def saw(s, i, n, keep, e, a, su):
        if not n: return
        s.took(keep, n)
        s.gain += 0.1 * (e / (C[keep + 1] + block(n)) * C[1] - s.gain)
        if s.gain < 0.98: s.rest = i + s.nap; s.nap = min(2 * s.nap, 512); s.gain = 1.02
        elif s.gain > 1.1: s.nap = 32
class Sums(Length):   # tokens and ms lately (sums, not a mean of ratios); short rests
    def __init__(s, w=0.08, low=0.98, nap=16, most=64, prior=8):
        super().__init__(); s.w, s.low, s.nap0, s.most, s.prior = w, low, nap, most, prior; s.nap = nap; s.rest = 0; s.fresh()
    def fresh(s): s.E, s.T, s.n = 1.0, C[1] / 1.04, 0
    def asks(s, i): return s.want if i >= s.rest else 0
    def saw(s, i, n, keep, e, a, su):
        if not n: return
        s.took(keep, n); s.n += 1
        w = max(s.w, 1 / (s.prior + s.n))
        s.E += w * (e - s.E); s.T += w * (C[keep + 1] + block(n) - s.T)
        g = s.E / s.T * C[1]
        if g < s.low: s.rest = i + s.nap; s.nap = min(2 * s.nap, s.most); s.fresh()
        elif g > 1.05: s.nap = s.nap0
def oracle(t):   # knows what stands: the least time
    n = len(t) - 1; best = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        b = C[1] + best[i + 1]; d = t[i][1]
        a = stands(t, i, d, min(7, len(d), n - i - 1))
        for k in range(1, a + 1): b = min(b, C[k + 1] + block(max(3, k)) + best[i + k + 1])
        best[i] = b
    return best[0]
if __name__ == "__main__":
    rules = {"never": Never, "always": Always, "old": Old, "sums": Sums, "sums .05": lambda: Sums(0.05), "sums 8..32": lambda: Sums(nap=8, most=32), "sums low .95": lambda: Sums(low=0.95), "sums 1.0": lambda: Sums(low=1.0)}
    for f in sys.argv[1:]:
        T = load(f); cal = {k: Cal() for k in rules}; tot = {k: 0 for k in rules}; ora = 0; L = 0
        R = {k: v() for k, v in rules.items()}
        print(f"{f}: {len(T)} replies"); print(f"{'tokens':>8}" + "".join(f"{k:>14}" for k in rules) + f"{'oracle':>10}")
        for t in T:
            row = []
            for k in rules:
                if hasattr(R[k], "rest"): R[k].rest = 0
                ms, *_ = run(t, cal[k], R[k]); tot[k] += ms; row.append((len(t) - 1) / ms * 1e3)
            o = oracle(t); ora += o; L += len(t) - 1
            print(f"{len(t) - 1:8d}" + "".join(f"{x:14.1f}" for x in row) + f"{(len(t) - 1) / o * 1e3:10.1f}")
        print(f"{'all':>8}" + "".join(f"{L / tot[k] * 1e3:14.1f}" for k in rules) + f"{L / ora * 1e3:10.1f}")
