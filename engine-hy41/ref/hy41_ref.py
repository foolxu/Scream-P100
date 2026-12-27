#!/usr/bin/env python3
"""hy41_ref.py (24 Dec 2026): a plain NumPy Hy4.1 flash in FP32 from the official INT4 safetensors, slow and simple: what the engine is measured against.
  hy41_ref.py WEIGHTS_DIR ENGRAM.gguf TOKENS.bin LAYERS OUT_DIR [T [PICTURES.sve]]
TOKENS.bin: int32, their count and then the tokens. Writes tokens.bin, attn_out-N.bin (FP32 [T][3072]), l_out-N.bin (FP32 [T][4][3072]) and logits.bin
([T][vocabulary]) into OUT_DIR; `hy41 --model WEIGHTS_DIR --engram ENGRAM.gguf --tokens OUT_DIR/tokens.bin --ref OUT_DIR` compares with them. 200 tokens take
some minutes and little RAM (the weights are mapped). The layers' math agreed with llama.cpp's to 1e-7 on the older Hy4 flash, which has the same ones.
PICTURES.sve: the pictures' rows, as hy41_vit_ref.py or the engine's VIS command writes them; their places are the runs of token 120120 in TOKENS.bin.
Needs numpy and gguf (threadpoolctl if there). THREADS: how many experts at once (14)"""
import json, os, re, struct, sys, time
import numpy as np, contextlib
from concurrent.futures import ThreadPoolExecutor
try: import threadpoolctl as tpc
except ImportError: tpc = None
M, EG, TOK, NLAY, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
N, HC, EPS, EE = 3072, 4, 1e-5, 1.1920929e-07
SPARSE = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
PLE = [1, 11, 21, 31]
class St:
    def __init__(s, d):
        s.d, s.map, s.h = d, json.load(open(d + '/model.safetensors.index.json'))['weight_map'], {}
    def raw(s, k):
        f = s.map[k]
        if f not in s.h:
            p = s.d + '/' + f
            with open(p, 'rb') as q: n = struct.unpack('<Q', q.read(8))[0]; j = json.loads(q.read(n))
            s.h[f] = (np.memmap(p, np.uint8, 'r'), 8 + n, j)
        m, b, j = s.h[f]; t = j[k]; a, z = t['data_offsets']
        return m[b + a:b + z], t['dtype'], t['shape']
    def __call__(s, k, r0=0, r1=None):
        d, ty, sh = s.raw(k); w = {'BF16': 2, 'F32': 4, 'F8_E4M3': 1, 'I32': 4}[ty]
        rb = w * int(np.prod(sh[1:], dtype=np.int64)); r1 = sh[0] if r1 is None else r1
        d = np.asarray(d[r0 * rb:r1 * rb]); sh = [r1 - r0] + list(sh[1:])
        if ty == 'F32': return d.view(np.float32).reshape(sh)
        if ty == 'I32': return d.view(np.uint32).reshape(sh)
        if ty == 'BF16': return (d.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh)
        e = (d >> 3) & 15; m = (d & 7).astype(np.float32); v = np.where(e > 0, (1 + m / 8) * np.exp2(e.astype(np.float32) - 7), m / 8 * 2.0 ** -6)
        v = np.where(d & 128, -v, v).astype(np.float32).reshape(sh)
        sc = s(k + '_scale'); return v * np.repeat(np.repeat(sc, 128, 0), 128, 1)
W = St(M); SUM = float(os.environ.get('SUM', '0')); RNG = np.random.default_rng(1)
def i4(k, e):
    q = W(k + '_packed', e, e + 1)[0]; sc = W(k + '_scale', e, e + 1)[0]
    b = q.view(np.uint8); n = np.empty((b.shape[0], b.shape[1] * 2), np.float32); n[:, 0::2] = (b & 15); n[:, 1::2] = b >> 4
    return (n - 8) * np.repeat(sc, 128, 1)
def rms(x, w=None, eps=EPS):
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps).astype(np.float32)
    return y * w if w is not None else y
sig = lambda x: 1 / (1 + np.exp(-x)); silu = lambda x: x * sig(x)
def rope(x, pos, base):
    i = np.arange(32); th = pos[np.where(i < 30, i % 3, 0)].T.astype(np.float64) * base ** (-2.0 * i / 64)   # pos [3][T]: the pairs take T, H and W in turns
    c, s = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32); sh = (x.shape[0],) + (1,) * (x.ndim - 2) + (32,); c, s = c.reshape(sh), s.reshape(sh)
    o = np.empty_like(x); a, b = x[..., 0::2], x[..., 1::2]; o[..., 0::2] = a * c - b * s; o[..., 1::2] = a * s + b * c; return o
HASH = open(os.path.dirname(os.path.abspath(__file__)) + '/../src/hy41_engram.h').read()
kv = lambda n: [int(x) for x in re.findall(r'(\d+)ull', HASH[HASH.index(n + '['):].split(';')[0])]
class Eng:
    def __init__(s):
        import gguf
        s.t = next(t for t in gguf.GGUFReader(EG).tensors if t.name == 'per_layer_token_embd.weight'); d = s.t.data.reshape(-1, s.t.data.shape[-1])   # the file says 2 or 4 dimensions
        s.dq = lambda r: gguf.quants.dequantize(d[r:r + 1], s.t.tensor_type).reshape(-1)
        s.mu, s.of, s.vo = kv('EG_MUL'), kv('EG_OFF'), kv('EG_VOC')
        s.map = W('model.layers.1.engram_layer.lookup_table').astype(np.int64)
    def rows(s, e, tk):
        c = lambda t: int(s.map[t]) if t < len(s.map) else t
        pad = c(120002); r = np.zeros((len(tk), 16, 96), np.float32); K = (1 << 64) - 1
        for i in range(len(tk)):
            t = [c(tk[i - j]) if i >= j else pad for j in range(3)]; roll = t[0] * int(s.mu[3 * e]) & K
            for o in (1, 2):
                roll ^= t[o] * int(s.mu[3 * e + o]) & K
                for h in range(8):
                    q = 16 * e + 8 * (o - 1) + h; r[i, 8 * (o - 1) + h] = s.dq(roll % int(s.vo[q]) + int(s.of[q]))
        return r
E = Eng()
def hc_pre(R, p):
    T = R.shape[0]; mix = rms(R.reshape(T, -1)) @ W(p + 'hc_fn').T; sc, b = W(p + 'hc_scale'), W(p + 'hc_base')
    return np.einsum('tc,tcn->tn', sig(mix[:, :4] * sc[0] + b[:4]) + 1e-6, R), sig(mix[:, 4:] * sc[1] + b[4:]) * 2 + 1e-6
def engram(R, il, tk):
    p = f'model.layers.{il}.engram_layer.'; T = R.shape[0]
    r = rms(E.rows(PLE.index(il), tk), eps=EE) * np.stack([W(p + f'lookup_per_head_norms.{i}.weight') for i in range(16)]); r = r.reshape(T, -1)
    key = np.stack([r @ W(p + f'key_projs.{c}.weight').T + W(p + f'key_projs.{c}.bias') for c in range(4)], 1); val = r @ W(p + 'value_proj.weight').T + W(p + 'value_proj.bias')
    g = np.stack([W(p + f'norm_key.{c}.weight') * W(p + f'norm_query.{c}.weight') for c in range(4)])
    dot = np.sum(rms(R, eps=EE) * rms(key, eps=EE) * g, -1) / np.sqrt(N); gate = sig(np.sign(np.where(dot == 0, 1, dot)) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))
    return R + (rms(val, eps=EE) * W(p + 'unified_pre_gamma'))[:, None] * (gate[:, :, None] + np.stack([W(p + f'unified_per_hc_scales.{c}') for c in range(4)]))
def attn(x, il, pos):
    p = f'model.layers.{il}.self_attn.'; T, sp = len(x), il in SPARSE; H = 32 if sp else 64; base = 1e7 if sp else 1e4
    q = (rms(x @ W(p + 'q_a_proj.weight').T, W(p + 'q_a_layernorm.weight')) @ W(p + 'q_b_proj.weight').T).reshape(T, H, 256)
    k = x @ W(p + 'kv_a_proj_with_mqa.weight').T; c = rms(k[:, :512], W(p + 'kv_a_layernorm.weight')); kp = rope(k[:, 512:], pos, base); qp = rope(q[..., 192:], pos, base)
    b = W(p + 'kv_b_proj.weight').reshape(H, 448, 512); kk = np.einsum('hdj,sj->hsd', b[:, :192], c); v = np.einsum('hdj,sj->hsd', b[:, 192:], c)
    s = (np.einsum('thd,hsd->hts', q[..., :192], kk) + np.einsum('thd,sd->hts', qp, kp)) / 16
    m = np.triu(np.ones((T, T), bool), 1)
    if not sp: m |= np.tril(np.ones((T, T), bool), -512)
    s = np.where(m, -np.inf, s); sk = W(p + 'learnable_sink_param')[:, None]; mx = np.maximum(s.max(-1), sk); e = np.exp(s - mx[..., None]); den = e.sum(-1) + np.exp(sk - mx)
    a = np.einsum('hts,hsd->thd', e / den[..., None], v).reshape(T, -1) * sig(x @ W(p + 'linear_gate.weight').T)
    return rms(a @ W(p + 'o_proj.weight').T, W(p + 'post_proj_norm.weight'))
def ffn(x, il):
    p = f'model.layers.{il}.mlp.'
    if il == 0: return rms((silu(x @ W(p + 'gate_proj.weight').T) * (x @ W(p + 'up_proj.weight').T)) @ W(p + 'down_proj.weight').T, W(p + 'post_fc2_norm.weight'))
    pr = sig(x @ W(p + 'gate.weight').T); sel = np.argsort(-(pr + W(p + 'gate.e_score_correction_bias')), -1, kind='stable')[:, :16]
    w = np.take_along_axis(pr, sel, -1); w = w / np.maximum(w.sum(-1, keepdims=True), 6.103515625e-5) * 3.998; lat = x @ W(p + 'routed_expert_down_proj.weight').T; moe = np.zeros_like(lat)
    def one(e):
        r, k = np.nonzero(sel == e); g = i4(p + 'experts.gate_up_proj', e); z = lat[r] @ g.T
        return r, w[r, k][:, None] * ((silu(np.minimum(z[:, :1536], 10)) * np.clip(z[:, 1536:], -10, 10)) @ i4(p + 'experts.down_proj', e).T)
    with tpc.threadpool_limits(1) if tpc else contextlib.nullcontext(), ThreadPoolExecutor(int(os.environ.get('THREADS', '14'))) as P:
        for r, y in P.map(one, np.unique(sel)): moe[r] += y
    sh = (silu(x @ W(p + 'shared_experts.gate_proj.weight').T) * (x @ W(p + 'shared_experts.up_proj.weight').T)) @ W(p + 'shared_experts.down_proj.weight').T
    return rms(moe @ W(p + 'routed_expert_up_proj.weight').T + sh, W(p + 'combine_output_norm.weight'))
tk = np.fromfile(TOK, np.int32); tk = tk[1:1 + tk[0]]; tk = tk[:int(sys.argv[6])] if len(sys.argv) > 6 and int(sys.argv[6]) else tk; T = len(tk); os.makedirs(OUT, exist_ok=True)
pos, pic, rows, at = np.zeros((3, T), np.int64), tk == 120120, [], 0
if len(sys.argv) > 7:
    with open(sys.argv[7], 'rb') as f:
        while h := f.read(20): n, nx, ny, w = struct.unpack('<5i', h)[1:]; rows.append((nx, ny, np.frombuffer(f.read(4 * n * w), np.float32).reshape(n, w)))
s = q = 0
while s < T:   # a picture of ny rows of nx places: T stays, H and W count its rows and columns; what follows goes on behind the longer side
    if not pic[s]: pos[:, s] = q; s += 1; q += 1; continue
    nx, ny, r = rows[at]; at += 1; n = nx * ny; pos[:, s:s + n] = q + np.stack([np.zeros(n, np.int64), np.arange(n) // nx, np.arange(n) % nx]); s += n; q += max(nx, ny)
np.concatenate([[T], tk]).astype(np.int32).tofile(OUT + '/tokens.bin'); tk = tk.tolist()
em = np.stack([W('model.embed_tokens.weight', t, t + 1)[0] for t in tk]).astype(np.float32); em[pic] = np.concatenate([r[2] for r in rows]) if rows else 0; R = np.repeat(em[:, None], 4, 1).astype(np.float32)
for il in range(NLAY):
    t0 = time.time(); p = f'model.layers.{il}.'
    if il in PLE: R = np.where(pic[:, None, None], R, engram(R, il, tk))
    x, po = hc_pre(R, p + 'hc_attn_layer.hc_pre.'); a = attn(rms(x, W(p + 'input_layernorm.weight')), il, pos); a.astype(np.float32).tofile(f'{OUT}/attn_out-{il}.bin'); R = R + po[..., None] * a[:, None]
    x, po = hc_pre(R, p + 'hc_mlp_layer.hc_pre.'); f = ffn(rms(x, W(p + 'post_attention_layernorm.weight')), il); R = (R + po[..., None] * f[:, None]).astype(np.float32)
    if SUM: R = (R * (1 + SUM * RNG.standard_normal(R.shape, np.float32))).astype(np.float32)   # SUM=1e-3: how much the model minds rounding
    R.tofile(f'{OUT}/l_out-{il}.bin'); print(f'layer {il}: {time.time() - t0:.1f} s, |R| {np.sqrt(np.mean(R ** 2)):.4f}', flush=True)
mix = rms(R.reshape(T, -1)) @ W('model.hc_head.hc_head_fn').T; x = np.einsum('tc,tcn->tn', sig(mix * W('model.hc_head.hc_head_scale')[0] + W('model.hc_head.hc_head_base')) + 1e-6, R)
lg = rms(x, W('model.norm.weight')) @ W('lm_head.weight').T; lg.astype(np.float32).tofile(OUT + '/logits.bin'); print('the best after the last token:', np.argsort(-lg[-1])[:5].tolist()); print('the next token was the best:', float(np.mean(np.argmax(lg[:-1], -1) == np.array(tk[1:]))))
