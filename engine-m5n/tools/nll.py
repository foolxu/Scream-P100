# nll.py (22 Dec 2026): how well two ways to read a prompt predict real texts, position by position. The engine writes, with M5N_NLL=1,
# 3 floats a position: -log p (nats) of the text's own next token, the top token, the next token. M5N_SWEEP runs N settings a text, the
# first of them the base; the texts are token files (int32) of the same length:
#   M5N_CHUNK=2048 M5N_NLL=1 M5N_SWEEP="tok=en1.bin,ph=0,lm=1;ph=1,lm=1;tok=code1.bin,ph=0,lm=1;ph=1,lm=1" \
#       ./m5n --model MODEL.gguf --tokens en1.bin --gen 1 --dump OUT --ctx 10240
#   python3 tools/nll.py OUT 2 en1 code1
# Prints a text's NLL in the base run and each other run's paired difference with a standard error over blocks of 64 positions, then the
# mean over the texts whose names differ only in their number (en1, en2, ...).
import sys, struct, math, os
def rd(f):
    b = open(f, "rb").read(); n = len(b) // 12
    return [struct.unpack_from("<3f", b, 12 * i) for i in range(n)]
D, N, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; tot = {}
for gi, name in enumerate(names):
    f = lambda k: D + ("/nll.bin" if gi * N + k == 0 else f"/nll.r{gi * N + k}.bin")
    r0 = rd(f(0)); print(f"{name:7s} base nll {sum(r[0] for r in r0)/len(r0):.4f}  text's token on top {sum(r[1]==r[2] for r in r0)/len(r0)*100:.2f} %  ({len(r0)} positions)")
    for k in range(1, N):
        if not os.path.exists(f(k)): continue
        r = rd(f(k)); assert len(r) == len(r0)
        df = [a[0] - b[0] for a, b in zip(r, r0)]
        bl = [sum(df[i:i+64]) / len(df[i:i+64]) for i in range(0, len(df), 64)]
        m = sum(df) / len(df); sd = math.sqrt(sum((x - m) ** 2 for x in bl) / (len(bl) - 1) / len(bl))
        ad = sum(abs(x) for x in df) / len(df); same = sum(a[1] == b[1] for a, b in zip(r, r0)) / len(r); hit = sum(a[1]==a[2] for a in r)/len(r) - sum(r[1]==r[2] for r in r0)/len(r0)
        print(f"        run{k} dnll {m:+.5f} +- {sd:.5f}  |d| {ad:.4f}  same top {same*100:.2f} %  on top {hit*100:+.2f} %")
        tot.setdefault((name.rstrip("0123456789"), k), []).append((m, sd, ad, same, hit))
print("--- by language")
for (g, k), v in sorted(tot.items()):
    n = len(v); print(f"{g:6s} run{k}: dnll {sum(x[0] for x in v)/n:+.5f} +- {math.sqrt(sum(x[1]**2 for x in v))/n:.5f}  |d| {sum(x[2] for x in v)/n:.4f}  same top {sum(x[3] for x in v)/n*100:.2f} %  on top {sum(x[4] for x in v)/n*100:+.2f} %")
