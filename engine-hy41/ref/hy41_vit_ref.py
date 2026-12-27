#!/usr/bin/env python3
"""hy41_vit_ref.py (24 Dec 2026): Hy4.1 flash's picture encoder in plain NumPy, FP32, from the official safetensors: what the engine's one is measured against.
  hy41_vit_ref.py WEIGHTS_DIR PIXELS.svp OUT.sve [ROWS.sve]
PIXELS.svp: what the server gives the engine: int32 'SVP1', gx, gy patches, 16; then gy * 16 rows of gx * 16 pixels, 3 normalized floats each. OUT.sve: int32 'SVE1',
rows, nx, ny, 3072, then the rows. ROWS.sve (the engine's own): how far they are from these."""
import json, struct, sys, time
import numpy as np
from math import erf
M, PIXELS, OUT = sys.argv[1:4]
D, H, PS = 1152, 16, 16
IDX, HEAD = json.load(open(M + '/model.safetensors.index.json'))['weight_map'], {}
def W(k):
    f = IDX['vit.' + k]
    if f not in HEAD:
        with open(M + '/' + f, 'rb') as q: n = struct.unpack('<Q', q.read(8))[0]; HEAD[f] = (np.memmap(M + '/' + f, np.uint8, 'r'), 8 + n, json.loads(q.read(n)))
    m, b, j = HEAD[f]; t = j['vit.' + k]; a, z = t['data_offsets']; assert t['dtype'] == 'BF16'
    return (np.asarray(m[b + a:b + z]).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])
ERF = np.vectorize(erf, otypes=[np.float64])
def gelu(x):   # exact; erf from a fine table with a cubic between its points
    t = np.linspace(-6, 6, 120001); e = ERF(t); y = np.clip(x.astype(np.float64) / np.sqrt(2), -5.999, 5.999); i = np.floor((y + 6) * 1e4).astype(np.int64); u = (y - t[i]) * 1e4
    d = 2 / np.sqrt(np.pi) * np.exp(-t * t) * 1e-4
    v = (1 + 2 * u) * (1 - u) ** 2 * e[i] + u * (1 - u) ** 2 * d[i] + u * u * (3 - 2 * u) * e[i + 1] + u * u * (u - 1) * d[i + 1]
    return (0.5 * x * (1 + v)).astype(np.float32)
def norm(x, w, b): x = x - x.mean(-1, keepdims=True); return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w + b
with open(PIXELS, 'rb') as f: magic, gx, gy, ps = struct.unpack('<4i', f.read(16)); assert magic == 0x31505653 and ps == PS; pix = np.fromfile(f, np.float32).reshape(gy * PS, gx * PS, 3)
t0 = time.time(); P = gx * gy
x = pix.reshape(gy, PS, gx, PS, 3).transpose(0, 2, 4, 1, 3).reshape(P, -1) @ W('embeddings.patch_embedding.weight').reshape(D, -1).T + W('embeddings.patch_embedding.bias')
def taps(g): s = np.maximum((np.arange(g) + 0.5) / ((g + 0.1) / 128) - 0.5, 0); a = np.minimum(s.astype(int), 127); return a, np.minimum(a + 1, 127), (s - a).astype(np.float32)
y0, y1, fy = taps(gy); x0, x1, fx = taps(gx); e = W('embeddings.position_embedding.weight')[1:].reshape(128, 128, D); fy = fy[:, None, None]; fx = fx[None, :, None]
x = x + ((1 - fy) * ((1 - fx) * e[y0][:, x0] + fx * e[y0][:, x1]) + fy * ((1 - fx) * e[y1][:, x0] + fx * e[y1][:, x1])).reshape(P, D)
for il in range(27):
    p = f'layers.{il}.'; lin = lambda z, n: z @ W(p + n + '.weight').T + W(p + n + '.bias')
    h = norm(x, W(p + 'input_layernorm.weight'), W(p + 'input_layernorm.bias')); q, k, v = (lin(h, f'self_attn.{n}_proj').reshape(P, H, -1).transpose(1, 0, 2) for n in 'qkv'); a = np.empty_like(q)
    for i in range(H): s = q[i] @ k[i].T / np.sqrt(np.float32(D // H)); s = np.exp(s - s.max(-1, keepdims=True)); a[i] = s / s.sum(-1, keepdims=True) @ v[i]
    x = x + lin(a.transpose(1, 0, 2).reshape(P, D), 'self_attn.o_proj')
    x = x + lin(gelu(lin(norm(x, W(p + 'post_attention_layernorm.weight'), W(p + 'post_attention_layernorm.bias')), 'mlp.dense_h_to_4h')), 'mlp.dense_4h_to_h')
x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * W('perceive.norm.weight')
c = x.reshape(gy // 2, 2, gx // 2, 2, D).transpose(0, 2, 4, 1, 3).reshape(P // 4, 4 * D)
c = gelu(c @ W('perceive.proj.0.weight').reshape(4608, -1).T + W('perceive.proj.0.bias')) @ W('perceive.proj.2.weight').reshape(3072, 4608).T + W('perceive.proj.2.bias')
r = np.concatenate([c.reshape(gy // 2, gx // 2, 3072), np.broadcast_to(W('perceive.image_newline'), (gy // 2, 1, 3072))], 1).reshape(-1, 3072).astype(np.float32)
with open(OUT, 'wb') as f: f.write(struct.pack('<5i', 0x31455653, len(r), gx // 2 + 1, gy // 2, 3072)); r.tofile(f)
print(f'{gx} x {gy} patches, {len(r)} rows, {time.time() - t0:.1f} s, |row| {np.sqrt((r * r).mean()):.4f}')
if len(sys.argv) > 4:
    o = np.fromfile(sys.argv[4], np.float32)[5:].reshape(r.shape); d = np.sqrt(((o - r) ** 2).sum(-1) / (r * r).sum(-1)); print(f'the engine: a row {np.median(d):.2e} off in the median, {d.max():.2e} at most; all {np.sqrt(((o - r) ** 2).sum() / (r * r).sum()):.2e}')
