#!/usr/bin/env python3
"""d2_check.py DUMP DRAFTER.gguf GGUF_PY: d2_bench's fc sums, its rows' best 16 and the selector's scores against numpy."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[3])
from gguf import GGUFReader
from gguf.quants import dequantize
D, N = sys.argv[1], 2048
T = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
W = lambda n: dequantize(T[n].data, T[n].tensor_type).astype(np.float64).reshape([int(x) for x in reversed(T[n].shape)])
meta = dict(l.split() for l in open(f"{D}/meta.txt")); n, nv = int(meta["win_T"]), int(meta["nv"])
tap = np.fromfile(f"{D}/tapk.bin", np.float32).reshape(5, n, N).astype(np.float64)
cx = np.fromfile(f"{D}/cx.bin", np.float32).reshape(-1, N)[:n]
ref = np.concatenate(list(tap), -1) @ W("fc.weight").T
print("fc sums: max |diff| / max", np.abs(cx - ref).max() / np.abs(ref).max())
hid = np.fromfile(f"{D}/hid.bin", np.float32).reshape(7, N).astype(np.float64)
gate = np.fromfile(f"{D}/gate.bin", np.float32).reshape(7, 256)
gr = hid @ W("selector_hidden.weight").T
print("gate: max |diff| / max", np.abs(gate - gr).max() / np.abs(gr).max())
lg = np.fromfile(f"{D}/logits.bin", np.float32).reshape(2, 7, nv)
A, B = W("selector_predecessor.weight"), W("selector_successor.weight")
bad = 0
for l in open(f"{D}/rows.txt"):
    f = l.split(); e, prev = int(f[0]), int(f[1]); got = {int(x.split(":")[0]): float(x.split(":")[1]) for x in f[2:]}
    v = np.concatenate([lg[0, e], lg[1, e]]); top = np.argsort(-v, kind="stable")[:16]
    ref = {int(i * 7919 % 248320): float(v[i] + (A[prev] * gr[e]) @ B[int(i * 7919 % 248320)]) for i in top}
    if set(ref) != set(got): bad += 1; print("row", e, "candidates differ", len(set(ref) & set(got)))
    else: bad += max(abs(ref[t] - got[t]) for t in ref) > 1e-3 * max(abs(x) for x in ref.values())
print("rows that differ:", bad, "of 7")
