# fit_sure.py TRACE [c1 c2 c3 fold step]: the constants of DraftPolicy::sure from M5N_MTP_TRACE (runs that always offer 2 drafts): z = a + b logit(p) + c logit(how
# often the first draft stood lately), for the first and the second draft; then what a policy with them would write a second, each run alone (fit on the other runs)
import sys, numpy as np
C = [float(x) for x in sys.argv[2:]] or [9.5, 13.1, 16.9, 1.5, 1.4]; c1, c2, c3, fold, step = C
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
R = {}
for l in open(sys.argv[1]):
    x = l.split()
    if len(x) >= 4: R.setdefault(int(x[0]), []).append((int(x[1]), float(x[2]), float(x[3])))
D = {}
for r, v in sorted(R.items()):
    s = .6; rows = []
    for a, p, q in v: rows.append((a >= 1, a >= 2, lg(p), lg(q), lg(s))); s += .05 * ((a > 0) - s)
    D[r] = np.array(rows, float)
def fit(X, y):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(50):
        z = 1 / (1 + np.exp(-X @ w)); w += np.linalg.solve((X * (z * (1 - z) + 1e-9)[:, None]).T @ X + 1e-2 * np.eye(len(w)), X.T @ (y - z) - 1e-2 * w)
    return w
def both(rs):
    A = np.concatenate([D[r] for r in rs]); B = A[A[:, 0] > 0]; return fit(A[:, [2, 4]], A[:, 0]), fit(B[:, [3, 4]], B[:, 1])
s = lambda w, x, y: 1 / (1 + np.exp(-(w[0] + w[1] * x + w[2] * y)))
w = both(D); print("SURE = {{%.3f, %.3f, %.3f}, {%.3f, %.3f, %.3f}};" % (*w[0], *w[1]))
for r in D:
    u = both([k for k in D if k != r]) if len(D) > 1 else w; d = D[r]; r1 = 1 / c1; tok = ms = 0; n1 = n2 = 0; n = len(d); q1 = s(u[0], d[:, 2], d[:, 4])
    for k in range(n):
        v1 = q1[k] - r1 * (c2 - c1); ms += fold
        if v1 <= 0: tok += 1; ms += c1; continue
        if q1[k] * s(u[1], lg(.95), d[k, 4]) - r1 * (c3 - c2 + step) > 0:
            ms += step
            if q1[k] * s(u[1], d[k, 3], d[k, 4]) - r1 * (c3 - c2) > 0: tok += 1 + d[k, 0] + d[k, 1]; ms += c3; n2 += 1; continue
        tok += 1 + d[k, 0]; ms += c2; n1 += 1
    a1 = d[:, 0].mean(); a2 = d[:, 1].mean()
    print(f"run {r}: {n} rounds, stood {a1:.0%} / {a2:.0%} | none {1e3/c1:.0f}, always 1 {1e3*(1+a1)/(c2+fold):.0f}, always 2 {1e3*(1+a1+a2)/(c3+fold+step):.0f}, by certainty {1e3*tok/ms:.0f} tok/s ({n1/n:.0%} one, {n2/n:.0%} two)")
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, 1.01)):
        m = (q1 >= lo) & (q1 < hi)
        if m.sum() > 9: print(f"      said {q1[m].mean():.2f}, stood {d[m, 0].mean():.2f} ({m.sum()})", end="")
    print()
