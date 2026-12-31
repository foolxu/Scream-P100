#!/usr/bin/env python3
"""stamps.py NAME [T] [skip]: what a layer's launches do when (hy41 built with -DHY41_STAMPS, `stamps NAME` in the tests' shell after some windows). Means over the
layers, in us from the picks of the layer; the host's times are laid onto the card's clock by the pairs that must follow each other."""
import struct, sys
from collections import defaultdict
name = sys.argv[1]
NAMES = {1: 'att1', 2: 'att2', 3: 'att3', 4: 'idx_put', 5: 'idx_score', 6: 'idx_topk', 7: 'between0', 8: 'PICKS', 9: 'exp gu', 10: 'exp down', 11: 'late', 12: 'late: told', 13: 'late: arrived',
         14: 'late gu', 15: 'late down', 16: 'between1', 17: 'SUM seen', 18: 'gate', 20: 'copy arrived', 100: 'h guess', 101: 'h copies sent', 102: 'h picks', 103: 'h told', 104: 'h back', 105: 'h cpu start'}
for c in (0, 1):
    raw = open(f'{name}.{c}', 'rb').read()
    ev = [struct.unpack_from('<Qii', raw, i) for i in range(0, len(raw), 16)]
    card = sorted(e for e in ev if e[1] < 100)
    host = sorted(e for e in ev if e[1] >= 100)
    # layers on the card: from a between0 to the next one
    lay, cur = [], None
    for t, i, x in card:
        if i == 7:
            cur = {'t': []}
            lay.append(cur)
        if cur is not None: cur['t'].append((t, i, x))
    # the host's layers: a 102 each
    hl, pre = [], []
    for t, i, x in host:
        if i == 102: hl.append({'t': pre + [(t, i, x)]}); pre = []
        elif i in (100, 101): pre.append((t, i, x))
        elif hl: hl[-1]['t'].append((t, i, x))
    n = min(len(lay), len(hl))
    lay, hl = lay[-n:], hl[-n:]
    lo, hi = -1 << 62, 1 << 62
    for L, H in zip(lay, hl):
        g = {i: t for t, i, x in L['t']}
        h = {i: t for t, i, x in H['t']}
        if 8 in g and 102 in h: lo = max(lo, g[8] - h[102])
        if 12 in g and 103 in h: hi = min(hi, g[12] - h[103])
    off = (lo + hi) // 2
    print(f'card {c}: {len(card)} times, {n} layers; the clocks lie within {(hi - lo) / 1000:.1f} us')
    acc, cnt = defaultdict(float), defaultdict(int)
    per = []
    for k in range(n - 1):
        L, H, N = lay[k], hl[k], lay[k + 1]
        g = {}
        for t, i, x in L['t']:
            if i == 20: g[i] = max(g.get(i, 0), t)
            elif i not in g or i in (8, 17): g[i] = t
        if 8 not in g: continue
        p = g[8]
        d = N['t'][0][0] - L['t'][0][0]
        if d > 5_000_000: continue   # (a window's end)
        per.append(d / 1000)
        for i, t in g.items(): acc[i] += (t - p) / 1000; cnt[i] += 1
        for t, i, x in H['t']: acc[i] += (t + off - p) / 1000; cnt[i] += 1
        acc['next'] += (N['t'][0][0] - p) / 1000; cnt['next'] += 1
    per.sort()
    print(f'  a layer: mean {sum(per) / len(per):.0f} us, median {per[len(per) // 2]:.0f}')
    rows = sorted((acc[i] / cnt[i], i) for i in cnt)
    print('  ' + ', '.join(f'{NAMES.get(i, i)} {v:.0f}' + (f' ({cnt[i] / len(per):.2f})' if abs(cnt[i] / len(per) - 1) > 0.02 else '') for v, i in rows))
