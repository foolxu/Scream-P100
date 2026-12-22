#!/usr/bin/env python3
"""df2_mg_torch.py DIR [THREADS] [STRIDE] [R] [MAXSEQ] (21 Dec 2026): Muse Glimmer 1.5's DFlash 2 drafter (Meta's GGUF, Q4_K) in PyTorch on the CPU,
judged on the engine's own replies (collect_replies.py): how many drafts stand. After our Inkling 2 reference (dflash2_torch.py) and llama.cpp's
src/models/dflash.cpp + dflash2.cpp. Context rows: x = rms(fc . [the inputs of layers 2, 14, 26, 38, 50]) * enc.output_norm; a layer keeps
K = rope(rms(k_proj x) k_norm), V = v_proj x. Block: [anchor, mask x R - 1] through 5 layers with the 2-tap grouped convolutions, no causal
mask, window 2048; head = the target's output rows, top-16 a position, the selector's pair scores, a greedy walk."""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, quants

D = sys.argv[1]
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 16
R = int(sys.argv[4]) if len(sys.argv) > 4 else 8
MAXSEQ = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
VARIANTS = "variants" in sys.argv
torch.set_num_threads(THREADS)
B = os.environ.get("MG_MODELS", ".").rstrip("/") + "/"   # the folder with the model and the drafter
N, NH, NKV, HD, NL = 6656, 32, 8, 128, 5
EPS, THETA, WIN, TOPK, GROUP, MASK, VOC = 1e-5, 5e5, 2048, 16, 16, 201818, 202048
NG, GQA = N // GROUP, NH // NKV


def rms(x, w=None):
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return x if w is None else x * w


def rope(x, pos):
    j = torch.arange(HD // 2, dtype=torch.float32)
    th = pos.float()[..., None] * torch.pow(torch.tensor(THETA), -2.0 * j / HD)
    c, s = torch.cos(th)[..., None, :], torch.sin(th)[..., None, :]
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


def conv(y, d, base):
    w = base[None, None] + d.repeat_interleave(GROUP, -1)
    out = w[:, :, 0] * y
    out[:, 1:] = out[:, 1:] + w[:, 1:, 1] * y[:, :-1]
    return out


t00 = time.time()
rd = {t.name: t for t in GGUFReader(B + "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").tensors}
rt = {t.name: t for t in GGUFReader(B + "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").tensors}


def get(T, name):
    t = T[name]
    shape = [int(x) for x in t.shape][::-1]
    d = np.asarray(t.data)
    if t.tensor_type.name == "F32":
        return torch.from_numpy(np.array(d, dtype=np.float32).reshape(shape))
    rows = d.reshape(shape[0], -1)
    out = np.empty(shape, np.float32)
    for a in range(0, shape[0], 4096):
        out[a:a + 4096] = quants.dequantize(rows[a:a + 4096], t.tensor_type).reshape(-1, *shape[1:])
    return torch.from_numpy(out)


g = lambda n: get(rd, n)
fc, enc_norm, out_norm, sel_h = g("fc.weight"), g("enc.output_norm.weight"), g("output_norm.weight"), g("selector_hidden.weight")
A, Bc = g("selector_predecessor.weight"), g("selector_successor.weight")
L = [{k: g(f"blk.{i}.{k}" + ("" if k.endswith("base") else ".weight")) for k in
      ("attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_gate", "ffn_up", "ffn_down",
       "attn_conv_base", "attn_conv_proj", "ffn_conv_base", "ffn_conv_proj")} for i in range(NL)]
head = get(rt, "output.weight")
emb_t = rt["token_embd.weight"]
emb_raw = np.asarray(emb_t.data).reshape(VOC, -1)


def embed(ids):
    ids = np.asarray(ids).reshape(-1)
    return torch.from_numpy(quants.dequantize(emb_raw[ids], emb_t.tensor_type).reshape(len(ids), N).astype(np.float32))


print(f"loaded in {time.time() - t00:.0f} s", flush=True)


@torch.no_grad()
def ctx_kv(feats):
    n = feats.shape[0]
    x = torch.cat([rms(F.linear(feats[a:a + 256].float().reshape(-1, 5 * N), fc), enc_norm) for a in range(0, n, 256)])
    pos = torch.arange(n)
    return [(rope(rms(F.linear(x, W["attn_k"]).view(n, NKV, HD), W["attn_k_norm"]), pos), F.linear(x, W["attn_v"]).view(n, NKV, HD)) for W in L]


@torch.no_grad()
def block(kv, P, anchor, emb_rms):
    Bn = P.shape[0]
    e = embed(anchor)
    m = embed([MASK])
    if emb_rms:
        e, m = rms(e), rms(m)
    x = torch.cat([e[:, None], m[None].expand(Bn, R - 1, N)], 1)
    pos = P[:, None] + torch.arange(R)
    lo, hi = max(0, int(P.min()) - (WIN - 1)), int(P.max())
    j = torch.arange(lo, hi)
    ok = (j[None, None, :] < P[:, None, None]) & (j[None, None, :] >= pos[:, :, None] - (WIN - 1))
    for il, W in enumerate(L):
        xn = rms(x, W["attn_norm"])
        d = F.linear(xn, W["attn_conv_proj"]).view(Bn, R, 2, 2, NG)
        cx = conv(xn, d[:, :, 0], W["attn_conv_base"][0])
        q = rope(rms(F.linear(cx, W["attn_q"]).view(Bn, R, NH, HD), W["attn_q_norm"]), pos).view(Bn, R, NKV, GQA, HD)
        k = rope(rms(F.linear(cx, W["attn_k"]).view(Bn, R, NKV, HD), W["attn_k_norm"]), pos)
        v = F.linear(cx, W["attn_v"]).view(Bn, R, NKV, HD)
        Kc, Vc = kv[il][0][lo:hi], kv[il][1][lo:hi]
        sc = (torch.einsum("brkgd,lkd->bkgrl", q, Kc) / math.sqrt(HD)).masked_fill(~ok[:, None, None], float("-inf"))
        sb = torch.einsum("brkgd,bskd->bkgrs", q, k) / math.sqrt(HD)
        p = torch.softmax(torch.cat([sc, sb], -1), -1)
        nc = sc.shape[-1]
        ao = torch.einsum("bkgrl,lkd->brkgd", p[..., :nc], Vc) + torch.einsum("bkgrs,bskd->brkgd", p[..., nc:], v)
        x = x + conv(F.linear(ao.reshape(Bn, R, NH * HD), W["attn_output"]), d[:, :, 1], W["attn_conv_base"][1])
        xn = rms(x, W["ffn_norm"])
        d = F.linear(xn, W["ffn_conv_proj"]).view(Bn, R, 2, 2, NG)
        cx = conv(xn, d[:, :, 0], W["ffn_conv_base"][0])
        x = x + conv(F.linear(F.silu(F.linear(cx, W["ffn_gate"])) * F.linear(cx, W["ffn_up"]), W["ffn_down"]), d[:, :, 1], W["ffn_conv_base"][1])
    return rms(x, out_norm)


@torch.no_grad()
def drafts(hid, anchor, scale, cap):   # cap: 0 none, 1 before the correction, 2 after it
    h = hid[:, 1:]
    u, cand = torch.topk(F.linear(h, head), TOPK, dim=-1)
    u = u * scale
    if cap == 1:
        u = 20 * torch.tanh(u / 20)
    gg = F.linear(h, sel_h)
    pred = torch.cat([anchor[:, None, None].expand(-1, 1, TOPK), cand[:, :-1]], 1)
    sc = u[:, :, None, :] + torch.einsum("blpr,blcr->blpc", A[pred] * gg[:, :, None, :], Bc[cand])
    if cap == 2:
        sc = 20 * torch.tanh(sc / 20)
    Bn, E = cand.shape[:2]
    idx = torch.zeros(Bn, dtype=torch.long)
    toks, qs = [], []
    ar = torch.arange(Bn)
    for e in range(E):
        row = sc[ar, e, idx]
        idx = row.argmax(-1)
        toks.append(cand[ar, e, idx])
        qs.append(torch.softmax(row, -1)[ar, idx])
    return torch.stack(toks, 1), torch.stack(qs, 1), cand[:, :, 0]


meta = json.load(open(D + "/meta.json"))
raw = np.fromfile(D + "/toks.bin", np.int32)
recs, p = [], 0
while p < len(raw):
    recs.append((int(raw[p]), raw[p + 2:p + 2 + raw[p + 1]]))
    p += 2 + int(raw[p + 1])
recs = recs[:len(meta)]
print(len(recs), "replies", flush=True)
VAR = [(e, s, c) for e in (False, True) for s, c in ((1.0, 0), (0.19611613, 0), (0.19611613, 1), (0.19611613, 2))] if VARIANTS else [(False, 1.0, 0)]
if len(sys.argv) > 6 and sys.argv[6] != "variants":
    e, s, c = sys.argv[6].split(",")
    VAR = [(e == "1", float(s), int(c))]
res = {v: [] for v in VAR}
t0 = time.time()
order = list(range(len(recs)))
if MAXSEQ < len(order):
    order = order[::max(1, len(order) // MAXSEQ)][:MAXSEQ]
for n, i in enumerate(order):
    npr, toks = recs[i]
    T = len(toks)
    feats = torch.from_numpy(np.fromfile(f"{D}/f/{i:03d}.f16", np.float16).reshape(-1, 5, N)[:T])
    kv = ctx_kv(feats)
    tk = torch.from_numpy(toks.astype(np.int64))
    P = torch.arange(npr + 1, T - 1, STRIDE)   # the anchor is a reply token at P (not read by the drafter's context: rows 0 .. P - 1)
    for er in {v[0] for v in VAR}:
        for a in range(0, len(P), 16):
            pp = P[a:a + 16]
            hid = block(kv, pp, tk[pp], er)
            ix = (pp[:, None] + torch.arange(1, R)).clamp(max=T - 1)
            valid = (pp[:, None] + torch.arange(1, R)) < T
            for v in VAR:
                if v[0] != er:
                    continue
                d, q, top1 = drafts(hid, tk[pp], v[1], v[2])
                res[v].append(((d == tk[ix]) & valid, q, valid, (top1 == tk[ix]) & valid, i))
    if n % 4 == 3:
        print(f"{n + 1}/{len(order)} {time.time() - t0:.0f} s", flush=True)


def stats(rows):
    hit, q, val = (torch.cat([r[k] for r in rows]) for k in range(3))
    acc = torch.cumprod(hit.int(), 1).sum(1).float()
    s = f"anchors {len(hit)}, all {R - 1} drafts: accepted {acc.mean():.2f}; by place " + " ".join(f"{x:.2f}" for x in hit.float().mean(0).tolist())
    for gt in (0.3, 0.5, 0.7, 0.85):
        ok = torch.cumprod((q >= gt).int() * val.int(), 1)
        s += f" | q>={gt}: {(torch.cumprod(hit.int(), 1) * ok).sum(1).float().mean():.2f} of {ok.sum(1).float().mean():.2f}"
    return s


for v in VAR:
    print("variant emb_rms,scale,cap =", v, "\n   all:", stats(res[v]), flush=True)
    if not VARIANTS:
        for key in ("cat", "mode", "effort"):
            for x in sorted({m[key] for m in meta}):
                rr = [r for r in res[v] if meta[r[4]][key] == x]
                if rr:
                    print(f"   {x:10s}", stats(rr), flush=True)
        torch.save({"hit": torch.cat([r[0] for r in res[v]]), "q": torch.cat([r[1] for r in res[v]]), "valid": torch.cat([r[2] for r in res[v]]),
                    "rec": torch.cat([torch.full((len(r[0]),), r[4]) for r in res[v]])}, f"{D}/judge_R{R}.pt")
