# trace_gaps.py TRACE.csv : nvprof --print-gpu-trace --csv; device 0, the second half of the trace by time (the warm run): per stream
# busy time, and on the compute stream (the one with sgemm) the idle gaps grouped by the kernel that follows each gap
import csv, sys, collections
rows = []
with open(sys.argv[1]) as f:
    lines = [l for l in f if not l.startswith("==")]
rd = csv.reader(lines)
hdr = next(rd); units = next(rd)
ix = {h: i for i, h in enumerate(hdr)}
scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
su, du = scale[units[ix["Start"]]], scale[units[ix["Duration"]]]
for r in rd:
    if len(r) < len(hdr) or not r[ix["Device"]].endswith("(0)"): continue
    try: s = float(r[ix["Start"]]) * su; d = float(r[ix["Duration"]]) * du
    except ValueError: continue
    rows.append((s, d, r[ix["Stream"]], r[ix["Name"]]))
rows.sort()
t_mid = (rows[0][0] + rows[-1][0]) / 2
split = float(sys.argv[2]) if len(sys.argv) > 2 else None
if split is None:   # the biggest gap between two sgemm launches: between the runs
    sg = [r for r in rows if "sgemm" in r[3]]
    best = max(range(1, len(sg)), key=lambda i: sg[i][0] - (sg[i-1][0] + sg[i-1][1]))
    split = sg[best][0]
t_end = max(r[0] + r[1] for r in rows if "sgemm" in r[3])
w = [r for r in rows if split <= r[0] <= t_end]
t0, t1 = w[0][0], max(r[0] + r[1] for r in w)
print(f"window {t1 - t0:.3f} s from {t0:.3f}")
busy = collections.Counter(); names = collections.defaultdict(collections.Counter)
for s, d, st, n in w: busy[st] += d; names[st][n.split("(")[0][:40]] += d
for st, b in busy.most_common(6):
    print(f"stream {st}: busy {b:.3f} s; top: " + ", ".join(f"{k} {v:.2f}" for k, v in names[st].most_common(4)))
cst = max(busy, key=lambda st: names[st].get("sgemm_128x128x8_NT_vec", 0))
k = [r for r in w if r[2] == cst]
gaps = collections.Counter(); cnt = collections.Counter()
for a, b in zip(k, k[1:]):
    g = b[0] - (a[0] + a[1])
    if g > 0: gaps[b[3].split("(")[0][:40]] += g; cnt[b[3].split("(")[0][:40]] += 1
print(f"compute stream {cst}: idle {sum(gaps.values()):.3f} s; before:")
for n, g in gaps.most_common(10): print(f"  {g:.3f} s ({cnt[n]}x) {n}")
