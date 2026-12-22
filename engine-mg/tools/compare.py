#!/usr/bin/env python3
"""Compare an engine's dumps with llama.cpp's (engine-m5n/ref/ref_dump.cpp).

  compare.py REF_DIR DUMP_DIR [N_BLOCKS]

logits.bin (n x VOCAB f32 each): per position KL(ref || m5n), the same top-1, top-5 overlap.
l_out-<b>.bin (ggml layout: [token][embd][3 streams]): per block the cosine and the largest relative difference of the last token.
"""
import os
import sys

import numpy as np

V = int(__import__("os").environ.get("VOCAB", "202048"))   # Muse Glimmer 1.5: 202048 (VOCAB=... for another model)
ref, our = sys.argv[1], sys.argv[2]
nb = int(sys.argv[3]) if len(sys.argv) > 3 else 40


def load(p, shape_last):
    a = np.fromfile(p, dtype=np.float32)
    return a.reshape(-1, shape_last)


lr = load(os.path.join(ref, "logits.bin"), V)
lo = load(os.path.join(our, "logits.bin"), V)
n = min(len(lr), len(lo))
lr, lo = lr[-n:], lo[-n:]   # aligned at the end (--last)
kls, same, top5 = [], 0, []
for i in range(n):
    a = lr[i].astype(np.float64)
    b = lo[i].astype(np.float64)
    pa = np.exp(a - a.max()); pa /= pa.sum()
    lb = b - b.max(); pb = np.exp(lb); pb /= pb.sum()
    kl = float(np.sum(pa * (np.log(pa + 1e-300) - np.log(pb + 1e-300))))
    kls.append(kl)
    same += int(a.argmax() == b.argmax())
    t5a = set(np.argsort(-a)[:5]); t5b = set(np.argsort(-b)[:5])
    top5.append(len(t5a & t5b))
kls = np.array(kls)
print(f"positions {n}: KL mean {kls.mean():.5f} median {np.median(kls):.5f} max {kls.max():.5f} (at {int(kls.argmax())}); "
      f"top-1 same {same}/{n}; top-5 overlap mean {np.mean(top5):.2f}")
for b in range(nb):
    pr = os.path.join(ref, f"l_out-{b}.bin")
    po = os.path.join(our, f"l_out-{b}.bin")
    if not (os.path.exists(pr) and os.path.exists(po)):
        continue
    r = np.fromfile(pr, dtype=np.float32).reshape(-1, 3 * 3072)
    o = np.fromfile(po, dtype=np.float32).reshape(-1, 3 * 3072)
    m = min(len(r), len(o))
    cos = [float(np.dot(r[i], o[i]) / (np.linalg.norm(r[i]) * np.linalg.norm(o[i]) + 1e-30)) for i in range(m)]
    rel = float(np.max(np.abs(r[m - 1] - o[m - 1])) / (np.max(np.abs(r[m - 1])) + 1e-30))
    print(f"block {b:2d}: cosine min {min(cos):.6f} last {cos[-1]:.6f}; last token max|diff|/max|ref| {rel:.2e}")
