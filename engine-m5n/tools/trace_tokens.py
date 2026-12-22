# trace_tokens.py TRACE.csv [N]: nvprof --print-gpu-trace --csv of a run that writes tokens; device 0, the last N tokens (k_argmax marks
# each token's end): per stream busy time and the main stream's (k_join's) idle gaps by the kernel that follows them, per token
import csv, sys, collections
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 16
with open(sys.argv[1]) as f:
    lines = [l for l in f if not l.startswith("==")]
rd = csv.reader(lines); hdr = next(rd); units = next(rd)
ix = {h: i for i, h in enumerate(hdr)}
sc = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
su, du = sc[units[ix["Start"]]], sc[units[ix["Duration"]]]
rows = []
for r in rd:
    if len(r) < len(hdr) or not r[ix["Device"]].endswith("(0)"): continue
    try: s = float(r[ix["Start"]]) * su; d = float(r[ix["Duration"]]) * du
    except ValueError: continue
    rows.append((s, d, r[ix["Stream"]], r[ix["Name"]].split("(")[0].replace("void ", "")[:44]))
rows.sort()
ends = [r[0] + r[1] for r in rows if "k_argmax_f" in r[3] or r[3].endswith("k_argmax")]
t0, t1 = ends[-NT - 1], ends[-1]
w = [r for r in rows if t0 < r[0] < t1]
print(f"{NT} tokens: {1e3 * (t1 - t0) / NT:.2f} ms a token on card 0")
busy = collections.Counter(); per = collections.defaultdict(collections.Counter)
for s, d, st, n in w: busy[st] += d; per[st][n] += d
main = max(busy, key=lambda st: per[st].get("m5n::k_join", 0))
for st, b in busy.most_common():
    print(f"stream {st}{' (main)' if st == main else ''}: {1e3 * b / NT:.2f} ms a token: " + ", ".join(f"{k} {1e3 * v / NT:.2f}" for k, v in per[st].most_common(6)))
k = [r for r in w if r[2] == main]
gaps = collections.Counter(); cnt = collections.Counter()
for a, b in zip(k, k[1:]):
    g = b[0] - (a[0] + a[1])
    if g > 0: gaps[b[3]] += g; cnt[b[3]] += 1
print(f"main stream idle {1e3 * sum(gaps.values()) / NT:.2f} ms a token; before:")
for n, g in gaps.most_common(10): print(f"  {1e3 * g / NT:.3f} ms ({cnt[n] / NT:.1f}x) {n}")
