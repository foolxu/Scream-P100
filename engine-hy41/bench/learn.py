#!/usr/bin/env python3
"""learn.py SUMS MODEL OUT [ridge] [version]: the matrices the engine guesses a layer's picks with (HY41_GUESS_W=OUT), from the sums that hy41 wrote
(HY41_LEARN=1 HY41_CHUNK .., then `learn SUMS` in the tests' shell). For each layer the ridge regression of the router's logits on the streams before the layer's own
attention (version 1) or before the experts of the layer before (0), drawn towards the router itself: W = (A + r I)^-1 (B + r R)."""
import json, os, struct, sys, time
import numpy as np
sums, model, out = sys.argv[1:4]
ridge, ver = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03, int(sys.argv[5]) if len(sys.argv) > 5 else 1
N, NE, Q = 3072, 512, 128
ti, tj = np.tril_indices(N // Q)
index = json.load(open(os.path.join(model, 'model.safetensors.index.json')))['weight_map']
def tensor(name):
    p = os.path.join(model, index[name])
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        t = json.loads(f.read(n))[name]
        a, b = t['data_offsets']
        f.seek(8 + n + a)
        raw = f.read(b - a)
    if t['dtype'] == 'F32': return np.frombuffer(raw, np.float32).reshape(t['shape'])
    assert t['dtype'] == 'BF16'
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])
f = open(sums, 'rb')
tokens, layers = struct.unpack('<qq', f.read(16))
size = (300 + 96) * Q * Q * 4
g = open(out + '.new', 'wb')
t0 = time.time()
for il in range(1, layers + 1):
    f.seek(16 + ((il - 1) * 2 + ver) * size)
    raw = np.frombuffer(f.read(size), np.float32).reshape(-1, Q, Q)
    A = np.zeros((N, N))
    for k, (i, j) in enumerate(zip(ti, tj)):
        A[i * Q:(i + 1) * Q, j * Q:(j + 1) * Q] = raw[k]
        A[j * Q:(j + 1) * Q, i * Q:(i + 1) * Q] = raw[k].T
    B = raw[300:].reshape(N // Q, 4, Q, Q).transpose(0, 2, 1, 3).reshape(N, NE).astype(np.float64)
    R = tensor(f'model.layers.{il}.mlp.gate.weight').astype(np.float64)
    r = ridge * np.trace(A) / N
    A[np.diag_indices(N)] += r
    W = np.linalg.solve(A, B + r * R.T).T.astype(np.float32)
    assert np.isfinite(W).all()
    u = W.view(np.uint32)
    u = u + 0x7fff + (u >> 16 & 1)      # to the nearest BF16
    g.write((u >> 16).astype(np.uint16).tobytes())
g.close()
os.replace(out + '.new', out)
print(f'{tokens} tokens, {layers} layers, ridge {ridge}, version {ver}: {time.time() - t0:.0f} s, {out}')
