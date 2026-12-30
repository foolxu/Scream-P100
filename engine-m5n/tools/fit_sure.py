# fit_sure.py TRACE [c1 c2 c3 fold step]: the constants of DraftPolicy::sure from M5N_MTP_TRACE (runs that always offer 2 drafts, M5N_DRAFT_ALL=1): z = a + b logit(p) + c logit(how
# often the first draft stood lately) + d logit(q), for the first and the second draft; then what a policy with them would write a second, each reply alone (fit on the others).
# p: the head's probability of its draft (greedy, SURE), or its lead over the second token (a reply at a temperature, Q4E_COUPLE: SURE_N); q, only there (30 Dec): the drafted
# token's own probability, without the noise. WORTH: how many tokens a ms is worth, in tokens a ms of windows of one (30 Dec: 1.4; 1.0 before)
import sys, numpy as np
C = [float(x) for x in sys.argv[2:]] or [8.4, 9.9, 11.9, 0.7, 0.6]; c1, c2, c3, fold, step = C; WORTH = 1.4
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
R = {}
for l in open(sys.argv[1]):
    x = l.split()
    if len(x) >= 4: R.setdefault(int(x[0]), []).append((int(x[1]), float(x[2]), float(x[3])) + tuple(np.exp(max(-6., float(v))) for v in (x[4:6] if len(x) >= 6 else (0, 0))))
D = {}
for r, v in sorted(R.items()):
    s = .6; rows = []
    for a, p, q, u, w in v: rows.append((a >= 1, a >= 2, lg(p), lg(q), lg(s), lg(u), lg(w))); s += .05 * ((a > 0) - s)
    D[r] = np.array(rows, float)
own = any(np.ptp(d[:, 5]) > 0 for d in D.values())   # (a greedy trace says 1 there)
X = lambda d, j: np.c_[(np.ones(len(d)), d[:, 2 + j], d[:, 4]) + ((d[:, 5 + j],) if own else ())]
def fit(x, y):
    w = np.zeros(x.shape[1])
    for _ in range(50):
        z = 1 / (1 + np.exp(-x @ w)); w += np.linalg.solve((x * (z * (1 - z) + 1e-9)[:, None]).T @ x + 1e-2 * np.eye(len(w)), x.T @ (y - z) - 1e-2 * w)
    return w
def both(rs):
    A = np.concatenate([D[r] for r in rs]); B = A[A[:, 0] > 0]; return fit(X(A, 0), A[:, 0]), fit(X(B, 1), B[:, 1])
w = both(D); print("SURE%s = {{%s}, {%s}};" % ("_N" if own else "", *(", ".join("%.3f" % x for x in list(k) + [0.] * (4 - len(k))) for k in w)))
T = np.zeros(8); r1 = WORTH / c1
for r in D:
    u = both([k for k in D if k != r]) if len(D) > 1 else w; d = D[r]; n = len(d); q1, q2 = (1 / (1 + np.exp(-X(d, j) @ u[j])) for j in (0, 1)); tok = ms = n1 = n2 = 0
    hi = d.copy(); hi[:, 3] = hi[:, 6] = lg(.95); ql = 1 / (1 + np.exp(-X(hi, 1) @ u[1]))   # (is the head's next step worth its time: if it were as sure as this)
    for k in range(n):
        v1 = q1[k] - r1 * (c2 - c1); ms += fold
        if v1 <= 0: tok += 1; ms += c1; continue
        if q1[k] * ql[k] - r1 * (c3 - c2 + step) > 0:
            ms += step
            if q1[k] * q2[k] - r1 * (c3 - c2) > 0: tok += 1 + d[k, 0] + d[k, 1]; ms += c3; n2 += 1; continue
        tok += 1 + d[k, 0]; ms += c2; n1 += 1
    a1 = d[:, 0].mean(); a2 = d[:, 1].mean(); T += (n, n * a1, n * a2, tok, ms, n1, n2, 0)
    print(f"reply {r}: {n} rounds, stood {a1:.0%} / {a2:.0%} | none {1e3/c1:.0f}, always 1 {1e3*(1+a1)/(c2+fold):.0f}, always 2 {1e3*(1+a1+a2)/(c3+fold+step):.0f}, by certainty {1e3*tok/ms:.0f} tok/s ({n1/n:.0%} one, {n2/n:.0%} two)")
n = T[0]; a1, a2 = T[1:3] / n
print(f"all: {n:.0f} rounds, stood {a1:.1%} / {a2:.1%} | none {1e3/c1:.0f}, always 1 {1e3*(1+a1)/(c2+fold):.1f}, always 2 {1e3*(1+a1+a2)/(c3+fold+step):.1f}, by certainty {1e3*T[3]/T[4]:.1f} tok/s ({T[5]/n:.0%} one, {T[6]/n:.0%} two)")
