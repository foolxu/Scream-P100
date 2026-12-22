# trace_timeline.py TRACE.csv SKIP (20 Dec 2026): an nvprof --print-gpu-trace --csv run of m5n: per card and token, kernel busy
# time, idle time, copies, and each kernel's sum and time alone (no other kernel on the card), after SKIP tokens
import csv, sys, re, collections
rows = []
with open(sys.argv[1]) as f:
    lines = [l for l in f if not l.startswith('==')]
r = csv.reader(lines)
hdr = next(r); next(r)
iS, iD, iDev, iSt, iN = hdr.index('Start'), hdr.index('Duration'), hdr.index('Device'), hdr.index('Stream'), hdr.index('Name')
for x in r:
    try: s = float(x[iS]); d = float(x[iD])
    except: continue
    dev = 0 if '(0)' in x[iDev] else 1
    nm = x[iN]
    nm = re.sub(r'\(.*', '', nm).replace('void ', '').replace('m5n::', '')
    rows.append((dev, s, d, x[iSt], nm))
heads = {0: [], 1: []}
for dev, s, d, st, nm in rows:
    if nm.startswith('k_argmax_f'): heads[dev].append(s + d)
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 16
for dev in (0, 1):
    h = heads[dev]
    t0, t1 = h[skip], h[-1]
    ntok = len(h) - 1 - skip
    ev = [(s, s + d, st, nm) for dv, s, d, st, nm in rows if dv == dev and s >= t0 and s + d <= t1]
    k = [e for e in ev if not e[3].startswith('[CUDA')]
    m = [e for e in ev if e[3].startswith('[CUDA')]
    # union busy of kernels
    k.sort()
    busy = 0; cur_s = cur_e = None
    for s, e, st, nm in k:
        if cur_e is None or s > cur_e:
            if cur_e is not None: busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else: cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = t1 - t0
    # exclusive time: sweep
    pts = []
    for s, e, st, nm in k: pts += [(s, 1, nm), (e, -1, nm)]
    pts.sort()
    active = collections.Counter(); excl = collections.Counter(); last = None
    for t, typ, nm in pts:
        if last is not None and sum(active.values()) == 1:
            only = [n for n, c in active.items() if c > 0][0]
            excl[only] += t - last
        last = t
        active[nm] += typ
        if active[nm] == 0: del active[nm]
    tot = collections.Counter(); cnt = collections.Counter(); streams = collections.defaultdict(set)
    for s, e, st, nm in k: tot[nm] += e - s; cnt[nm] += 1; streams[nm].add(st)
    print(f'card {dev}: {ntok} tokens, {span / ntok:.0f} us a token, kernels busy {busy / ntok:.0f} us ({100 * busy / span:.0f} %), idle {(span - busy) / ntok:.0f} us; '
          f'copies {len(m) / ntok:.1f} a token, {sum(e - s for s, e, _, _ in m) / ntok:.0f} us')
    print('   kernel                         sum/tok  alone/tok  calls/tok  streams')
    for nm, v in tot.most_common(18):
        print(f'   {nm[:30]:30s} {v / ntok:7.0f} {excl[nm] / ntok:9.0f} {cnt[nm] / ntok:9.1f}   {",".join(sorted(streams[nm]))}')
