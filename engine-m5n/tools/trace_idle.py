# trace_idle.py TRACE.csv SKIP (20 Dec 2026): the idle gaps on each card between kernels, summed by the pair of kernels around them
import csv, sys, re, collections
lines = [l for l in open(sys.argv[1]) if not l.startswith('==')]
r = csv.reader(lines); hdr = next(r); next(r)
iS, iD, iDev, iSt, iN = hdr.index('Start'), hdr.index('Duration'), hdr.index('Device'), hdr.index('Stream'), hdr.index('Name')
rows = []
for x in r:
    try: s = float(x[iS]); d = float(x[iD])
    except: continue
    nm = re.sub(r'\(.*', '', x[iN]).replace('void ', '').replace('m5n::', '')
    rows.append((0 if '(0)' in x[iDev] else 1, s, d, x[iSt], nm))
skip = int(sys.argv[2])
for dev in (0, 1):
    h = [s + d for dv, s, d, st, nm in rows if dv == dev and nm.startswith('k_argmax_f')]
    t0, t1 = h[skip], h[-1]; ntok = len(h) - 1 - skip
    k = sorted((s, s + d, st, nm) for dv, s, d, st, nm in rows if dv == dev and t0 <= s and s + d <= t1 and not nm.startswith('[CUDA'))
    gaps = collections.Counter(); gn = collections.Counter(); prev = collections.Counter()
    cur_e = k[0][1]; last_nm = k[0][3]
    for s, e, st, nm in k[1:]:
        if s > cur_e + 1.0:
            g = s - cur_e
            key = f'{last_nm[:22]} -> {nm[:24]}'
            gaps[key] += g; gn[key] += 1
        if e > cur_e: cur_e = e; last_nm = nm
    tot = sum(gaps.values())
    print(f'card {dev}: idle gaps {tot / ntok:.0f} us a token')
    for key, v in gaps.most_common(10):
        print(f'   {key:50s} {v / ntok:6.0f} us/tok  {gn[key] / ntok:5.1f} x/tok  avg {v / gn[key]:6.1f} us')
