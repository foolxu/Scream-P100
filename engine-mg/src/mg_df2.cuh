// mg_df2.cuh (21 Dec 2026): Muse Glimmer 1.5's DFlash 2 drafter (Meta's GGUF: 5 layers of the target's width, block 16, selector of rank
// 256) in engine-mg. The arithmetic follows llama.cpp's src/models/dflash.cpp + dflash2.cpp and our reference tools/df2/df2_mg_torch.py;
// the attention, its join and the top-16 come from our engine-inkling2 (ink2_dflash2.cuh).
//  - split over the two cards as the target is: card c has query heads 16 c .., KV heads 4 c .., half of the FFN, half of fc's rows; the
//    partials of Wo / Wdown (and fc's halves) are exchanged as k_join does it; both cards keep the same residual
//  - context: per committed position the inputs of the target's layers 2, 14, 26, 38, 50: x = rms(fc . f) * enc_norm; a layer keeps
//    K = rope(rms(k_proj x) k_norm) and V = v_proj x in a ring of D2RING rows (sliding window 2048)
//  - block: [the anchor, the mask token x R - 1] at P .. P + R - 1, no causal mask, each sublayer between two 2-tap grouped convolutions
//  - head: the target's output rows (raw logits), a top-16 a card; the host merges them and walks the selector's lattice
#pragma once
#include "mg_lr.cuh"
#include "mg_xq.cuh"

namespace mg {

#ifndef MG_D2L
#define MG_D2L 5
#endif
constexpr int D2L = MG_D2L, D2H = QHC, D2KV = 4, D2G = 16, D2NG = N / D2G, D2DYN = 4 * D2NG, D2K = 16, D2R = 256, DBLK = WMAXB;
constexpr int D2WIN = 2048, D2RING = 3072, D2QKV = QC + 2 * D2KV * HD, D2FC = 5 * N, D2MASK = VOCAB > 201818 ? 201818 : 5, D2SEG = 13;
static_assert(D2H / D2KV == 4, "the attention kernels: 4 query heads a KV head");
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// f16 weights, rows (a multiple of 32) x N, IL32 (8 weights a lane, 32 rows side by side): y[seg][t][row], D2SEG column parts, one warp a
// block (a lane = a row), x staged as f16; f16 sums of 64 columns, then f32
template <int TT>
__global__ void __launch_bounds__(32) k_d2_hmv(const uint4* __restrict__ W, int rows, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int NC8 = N / 8 / D2SEG;   // 208 pieces of 8 columns
    __shared__ __align__(16) uint4 xs[NC8 * TT];
    const int lane = threadIdx.x, g = blockIdx.x, seg = blockIdx.y;
    for (int i = lane; i < NC8 * TT; i += 32) {
        const int t = i % TT, c = (seg * NC8 + i / TT) * 8;
        const float4 a = __ldg((const float4*) (x + (size_t) t * N + c)), b = __ldg((const float4*) (x + (size_t) t * N + c + 4));
        xs[i] = make_uint4(pk_h2(a.z, a.w), pk_h2(b.x, b.y), pk_h2(b.z, b.w), pk_h2(a.x, a.y));   // a quarter turn (the register banks)
    }
    __syncthreads();
    float s[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) s[t] = 0.f;
    const uint4* w0 = W + ((size_t) g * (N / 8) + seg * NC8) * 32 + lane;
    for (int k = 0; k < NC8; k += 8) {
        uint4 w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __ldg(w0 + (k + j) * 32);
        half2 h[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) h[t] = as_h2(0u);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const uint4 v = xs[(k + j) * TT + t];
                h[t] = __hfma2(as_h2(w[j].x), as_h2(v.w), h[t]);
                h[t] = __hfma2(as_h2(w[j].y), as_h2(v.x), h[t]);
                h[t] = __hfma2(as_h2(w[j].z), as_h2(v.y), h[t]);
                h[t] = __hfma2(as_h2(w[j].w), as_h2(v.z), h[t]);
            }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float2 f = __half22float2(h[t]);
            s[t] += f.x + f.y;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) y[((size_t) seg * TT + t) * rows + g * 32 + lane] = s[t];
}
// y[t][r] = the D2SEG parts' sum
__global__ void k_d2_seg(const float* __restrict__ p, int rows, int T, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = rows * T;
    if (i >= n) return;
    float a = p[i];
#pragma unroll
    for (int s = 1; s < D2SEG; ++s) a += p[(size_t) s * n + i];
    y[i] = a;
}
// the convolution of R rows: out[t][e] = (b[0][e] + d[t][side][0][e/16]) y[t][e] + (t >= 1: (b[1][e] + d[t][side][1][e/16]) y[t-1][e]);
// d = the rows' projections [R][2 sides][2 taps][D2NG], b = the side's base kernel [2 taps][N]
__global__ void k_d2_conv(const float* __restrict__ y, const float* __restrict__ d, const float* __restrict__ b, int side, float* __restrict__ out) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    const float* dt = d + (size_t) t * D2DYN + side * 2 * D2NG;
    float o = (b[e] + dt[e / D2G]) * y[(size_t) t * N + e];
    if (t > 0) o += (b[N + e] + dt[D2NG + e / D2G]) * y[(size_t) (t - 1) * N + e];
    out[(size_t) t * N + e] = o;
}
// q, k heads of the rows: rms (eps 1e-5) * norm, RoPE; K and V to the rings [KV head][D2RING][HD] (f16). Grid (heads, T, layers) blocks of 128:
// heads 0 .. nq - 1 are q's (in place), then D2KV of k. row: q | k | v floats (nq = 0: k | v only, the layers' rows one after another), stride apart.
// The model rotates dims (i, i + 64); its q and k rows lie here as i, i + 64, i + 1, i + 65 .. (up_cat's neox), so the pairs are neighbours as the target's
template <int NSEG>
__global__ void __launch_bounds__(HD) k_d2_heads(float* __restrict__ qkv, int stride, int nq, const float* __restrict__ qw, const float* __restrict__ kw,
                                                 int pos0, float base, __half* __restrict__ Kc, __half* __restrict__ Vc, size_t ss = 0) {
    __shared__ float red[32], sv[HD];
    const int h = blockIdx.x, t = threadIdx.x, pos = pos0 + blockIdx.y, il = blockIdx.z;
    float* row = qkv + (size_t) blockIdx.y * stride + il * 2 * D2KV * HD;
    auto pt = [&](int i) {
        float a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = row[(size_t) s * ss + i];
#pragma unroll
        for (int s = 1; s < NSEG; ++s) a[0] += a[s];
        return a[0];
    };
    float* x = row + h * HD;
    const float* w = h < nq ? qw : kw + il * HD;
    float val = pt(h * HD + t);
    val = val * rsqrtf(block_sum(val * val, red) / HD + EPS) * w[t];
    sv[t] = val;
    __syncthreads();
    const float ts = powf(base, -2.0f / HD);   // (as k_wrot: the block's queries and the context's keys turn by the same angles)
    float th = (float) pos;
    for (int i = 0; i < t >> 1; ++i) th *= ts;
    const float cs = cosf(th), sn = sinf(th), a = sv[t & ~1], b = sv[t | 1];
    val = t & 1 ? a * sn + b * cs : a * cs - b * sn;
    if (h < nq) {
        x[t] = val;
    } else {
        const int g = h - nq;
        const size_t r = ((size_t) (il * D2KV + g) * D2RING + pos % D2RING) * HD + t;
        Kc[r] = __float2half(val);
        Vc[r] = __float2half(pt((nq + D2KV + g) * HD + t));
    }
}
// the exchange of R rows of partials (words of value and count, as k_join), then: conv (the output side of a sublayer): x += conv(s);
// else x = s. xn = rms(x) * wn. Grid R blocks of 1024
__global__ void __launch_bounds__(1024) k_d2_join(const float* __restrict__ part, Xch X, unsigned k, int c, const float* __restrict__ d,
                                                  const float* __restrict__ b, float* __restrict__ x, const float* __restrict__ wn,
                                                  float* __restrict__ xn, int nseg = 1, size_t sst = 0) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    auto pt = [&](size_t i) {
        float a = part[i];
        for (int s = 1; s < nseg; ++s) a += part[(size_t) s * sst + i];
        return a;
    };
    const size_t base = (size_t) (k % XSLOTS) * X.slot + (size_t) t * N, row = (size_t) t * N;
    constexpr int PT = (N + 1023) / 1024;
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) X.send[base + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(pt(row + i));
    }
    float s[PT], ss = 0.f;
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        s[j] = 0.f;
        if (i < N) {
            const float o = x_wait(X.recv, base + i, k), m = pt(row + i);
            float v = c == 0 ? m + o : o + m;
            if (d) {
                v *= b[i] + dt[i / D2G];
                if (t > 0) {
                    const float o1 = x_wait(X.recv, base - N + i, k), m1 = pt(row - N + i);
                    v += (b[N + i] + dt[D2NG + i / D2G]) * (c == 0 ? m1 + o1 : o1 + m1);
                }
                v += x[row + i];
            }
            x[row + i] = v;
            s[j] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) xn[row + i] = s[j] * sc * wn[i];
    }
}
// the drafter's sublayer end, rows of a block: each card convolves its own partial (the convolution is linear), then the exchange as
// k_joinp; x += the sum; xn = rms(x) wn (f32, for the next projection). d = null: x = the sum (fc's halves). Grid R blocks of 1024
template <int W, int NSEG>
__global__ void __launch_bounds__(1024) k_d2_joinp(const float* __restrict__ part, size_t ss, XchF X, Xch XW, unsigned k, int c,
                                                   const float* __restrict__ d, const float* __restrict__ b, float* __restrict__ x,
                                                   const float* __restrict__ wn, float* __restrict__ xn) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
    auto pt = [&](size_t i) {
        float a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = __ldg(part + (size_t) s * ss + i);
#pragma unroll
        for (int s = 1; s < NSEG; ++s) a[0] += a[s];
        return a[0];
    };
    float v[J][W], sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = 0.f;
            if (i >= N) continue;
            v[j][w] = pt(row + i + w);
            if (d) {
                v[j][w] *= b[i + w] + dt[i / D2G];
                if (t > 0) v[j][w] += (b[N + i + w] + dt[D2NG + i / D2G]) * pt(row - N + i + w);
            }
        }
        if (i < N) x_send<W>(X.send, XW.send, slot + i, v[j], k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W];
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = c == 0 ? v[j][w] + o[w] : o[w] + v[j][w];
            if (d) v[j][w] += x[row + i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i < N)
#pragma unroll
            for (int w = 0; w < W; ++w) xn[row + i + w] = v[j][w] * sc * wn[i + w];
    }
}
// the input side: the convolution of the rows xn with their projections (D2SEG parts, dp; their sum also into d for the output side),
// straight into the product's vectors. Grid R blocks of 1024
__global__ void __launch_bounds__(1024) k_d2_convp(const float* __restrict__ y, const float* __restrict__ dp, int R, const float* __restrict__ b,
                                                   float* __restrict__ d, LrX P) {
    __shared__ float ds[D2DYN];
    __shared__ float red[32];
    const int t = blockIdx.x, u = threadIdx.x, base = 64 * (u >> 3) + 4 * (u & 7);
    const bool on = u < N / 8;
    for (int i = u; i < D2DYN; i += 1024) {
        float a = dp[(size_t) t * D2DYN + i];
#pragma unroll
        for (int s = 1; s < D2SEG; ++s) a += dp[((size_t) s * R + t) * D2DYN + i];
        ds[i] = a;
        d[(size_t) t * D2DYN + i] = a;
    }
    __syncthreads();
    float4 v[2];
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = base + 32 * j;
        v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!on) continue;
        const float d0 = ds[i / D2G], d1 = ds[D2NG + i / D2G];
        const float4 b0 = __ldg((const float4*) (b + i));
        v[j] = f4mul(*(const float4*) (y + (size_t) t * N + i), make_float4(b0.x + d0, b0.y + d0, b0.z + d0, b0.w + d0));
        if (t > 0) {
            const float4 b1 = __ldg((const float4*) (b + N + i));
            v[j] = f4add(v[j], f4mul(*(const float4*) (y + (size_t) (t - 1) * N + i), make_float4(b1.x + d1, b1.y + d1, b1.z + d1, b1.w + d1)));
        }
        mx = fmaxf(mx, f4max(v[j]));
    }
    mx = block_max(mx, red);
    lr_store(P, t, NBN, u, on, v[0], v[1], mx);
}
// rows 1 .. R - 1 of the block: the mask token's
__global__ void k_d2_mask(const float* __restrict__ m, int R, float* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (R - 1) * N) x[N + i] = m[i % N];
}
// fc's own rows of the card into full rows (the other half zero): the exchange's sum then puts the halves together
__global__ void k_d2_half(const float* __restrict__ h, int T, int c, float* __restrict__ part, int nseg = 1, size_t ss = 0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const int t = (int) (i / N), e = (int) (i % N), r = e - c * (N / 2);
    float a = 0.f;
    if (r >= 0 && r < N / 2)
        for (int s = 0; s < nseg; ++s) a += h[(size_t) s * ss + (size_t) t * (N / 2) + r];
    part[i] = a;
}
// the features of tap k: x [T][N] -> f [T][5][N] (f32 for a window, f16 for a read chunk)
__global__ void k_d2_feat(const float* __restrict__ x, int T, int k, float* __restrict__ f, __half* __restrict__ f16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const size_t o = (i / N * 5 + k) * N + i % N;
    if (f) f[o] = x[i];
    if (f16) f16[o] = __float2half(x[i]);
}
// ---- 30 Dec 2026: the block through the windows' new kernels (k_lw, k_at1, k_silup). What is its own is of k_joinq's kind (mg_xq.cuh): a row's columns in LWP blocks, a column part of
// the next product each, that meet once. A card has the convolutions' projections of one tap only (half of 2 x 22 MB a layer to read) and gets the other tap's from the other card
constexpr int D2GB = QK / D2G;   // groups a superblock
// the input side: tap c of both sides (dp: [D2SEG][R][2 sides][D2NG]) summed and sent as plain floats, the other tap's received: both to d (for the output side); then the convolution
// of the rows y straight into the product's vectors. Grid (R, LWP) blocks of XQT
__global__ void __launch_bounds__(XQT) k_d2_convq(const float* __restrict__ y, const float* __restrict__ dp, int R, const float* __restrict__ b, float* __restrict__ d,
                                                  uint4* __restrict__ send, uint4* __restrict__ recv, unsigned k, int c, LrX P) {
    constexpr int GP = D2GB * ((NBN + LWP - 1) / LWP);
    __shared__ __align__(16) float ds[2][GP];   // the input side's taps, this part's groups
    __shared__ float redm[XQT / 32];
    const int t = blockIdx.x, kp = blockIdx.y, tid = threadIdx.x, bb = lw_b(NBN, kp), nb = lw_b(NBN, kp + 1) - bb, u0 = bb * 32, nu = nb * 32;
    const bool on = tid < nu;
    const int u = u0 + (on ? tid : 0), base = 64 * (u >> 3) + 4 * (u & 7), g0 = bb * D2GB, nw = nb * D2GB / 4;
    const size_t row = (size_t) t * N;
    const F8 y0 = f8ld(y + row, base), y1 = f8ld(y + (t ? row - N : row), base), b0 = f8ld(b, base), b1 = f8ld(b + N, base);
    if (tid < 2 * nw) {
        const int side = tid >= nw, w = tid - side * nw, g = g0 + 4 * w;
        const float* const p = dp + (size_t) t * 2 * D2NG + side * D2NG + g;
        float4 a[D2SEG];
#pragma unroll
        for (int s = 0; s < D2SEG; ++s) a[s] = __ldg((const float4*) (p + (size_t) s * R * 2 * D2NG));
#pragma unroll
        for (int s = 1; s < D2SEG; ++s) a[0] = f4add(a[0], a[s]);
        const size_t slot = (size_t) (k % XSLOTS) * WMAXB * XQN + (size_t) t * XQN + kp * 64 + tid;
        st128(send + slot, make_uint4(__float_as_uint(a[0].x), __float_as_uint(a[0].y), __float_as_uint(a[0].z), __float_as_uint(a[0].w)));
        float* const o = d + (size_t) t * D2DYN + side * 2 * D2NG + g;
        *(float4*) (o + c * D2NG) = a[0];
        if (!side) *(float4*) &ds[c][4 * w] = a[0];
        const uint4 r = xq_wait(recv + slot, k);
        st128(recv + slot, make_uint4(XNIL, XNIL, XNIL, XNIL));
        const float4 q = make_float4(__uint_as_float(r.x), __uint_as_float(r.y), __uint_as_float(r.z), __uint_as_float(r.w));
        *(float4*) (o + (1 - c) * D2NG) = q;
        if (!side) *(float4*) &ds[1 - c][4 * w] = q;
    }
    __syncthreads();
    float v[8], v1[8], w0[8], w1[8], mx = 0.f;
    f8_to(y0, v), f8_to(y1, v1), f8_to(b0, w0), f8_to(b1, w1);
    const int gl = base / D2G - g0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int g = gl + (i >> 2) * (32 / D2G);
        v[i] *= w0[i] + ds[0][g];
        if (t > 0) v[i] += (w1[i] + ds[1][g]) * v1[i];
        mx = fmaxf(mx, fabsf(v[i]));
    }
    lr_part(P, t, NBN, kp, u, on, v, block_max1(on ? mx : 0.f, redm));
}
// a token's LWP blocks meet: the sum of their a (meet, n: as k_joinq)
__device__ __forceinline__ float d2_meet(float a, uint4* meet, unsigned n, int t, int kp, unsigned k, float* red) {
    const int tid = threadIdx.x;
    if (t == 0 && tid < WMAXB) st128(meet + (((n + 1) & 1) * WMAXB + tid) * LWP + kp, make_uint4(XNIL, XNIL, XNIL, XNIL));
    a = block_sum(a, red);
    uint4* const mt = meet + ((n & 1) * WMAXB + t) * LWP;
    const uint32_t w = __float_as_uint(a);
    if (tid == 0) st128(mt + kp, make_uint4(w, w, w, w));
    float b[LWP];
#pragma unroll
    for (int i = 0; i < LWP; ++i) b[i] = __uint_as_float(xq_wait(mt + i, k).x);
#pragma unroll
    for (int i = 1; i < LWP; ++i) b[0] += b[i];
    return b[0];
}
// the end of a sublayer: each card convolves its own partial (the convolution is linear), then the exchange of k_joinq; x += the sum, xn = rms(x) wn (f32, for the next projections).
// Grid (R, LWP) blocks of XQT
template <int NSEG>
__global__ void __launch_bounds__(XQT) k_d2_joinq(const float* __restrict__ part, size_t ss, uint4* __restrict__ send, uint4* __restrict__ recv, unsigned k, const float* __restrict__ d,
                                                  const float* __restrict__ b, float* __restrict__ x, const float* __restrict__ wn, float* __restrict__ xn, uint4* __restrict__ meet, unsigned n) {
    __shared__ float red[32];
    const int t = blockIdx.x, kp = blockIdx.y, tid = threadIdx.x, u0 = lw_b(NBN, kp) * 32, nu = lw_b(NBN, kp + 1) * 32 - u0;
    const bool on = tid < nu;
    const int u = u0 + (on ? tid : 0), base = 64 * (u >> 3) + 4 * (u & 7), g = base / D2G;
    const size_t row = (size_t) t * N, slot = (size_t) (k % XSLOTS) * WMAXB * XQN + (size_t) t * XQN + u;
    F8 p[NSEG], q[NSEG];
#pragma unroll
    for (int s = 0; s < NSEG; ++s) p[s] = f8ld(part + (size_t) s * ss + row, base);
    if (t > 0)
#pragma unroll
        for (int s = 0; s < NSEG; ++s) q[s] = f8ld(part + (size_t) s * ss + row - N, base);
    const F8 x0 = F8{*(const float4*) (x + row + base), *(const float4*) (x + row + base + 32)}, b0 = f8ld(b, base), b1 = f8ld(b + N, base), ww = f8ld(wn, base);
    const float* const dt = d + (size_t) t * D2DYN + 2 * D2NG + g;
    const float d0[2] = {__ldg(dt), __ldg(dt + 32 / D2G)}, d1[2] = {__ldg(dt + D2NG), __ldg(dt + D2NG + 32 / D2G)};
#pragma unroll
    for (int s = 1; s < NSEG; ++s) p[0].lo = f4add(p[0].lo, p[s].lo), p[0].hi = f4add(p[0].hi, p[s].hi);
    if (t > 0)
#pragma unroll
        for (int s = 1; s < NSEG; ++s) q[0].lo = f4add(q[0].lo, q[s].lo), q[0].hi = f4add(q[0].hi, q[s].hi);
    float v[8], v1[8], w0[8], w1[8], xx[8], wq[8], o[8], sq = 0.f;
    f8_to(p[0], v), f8_to(b0, w0), f8_to(b1, w1), f8_to(x0, xx), f8_to(ww, wq);
    if (t > 0) f8_to(q[0], v1);
    if (on) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= w0[i] + d0[i >> 2];
            if (t > 0) v[i] += (w1[i] + d1[i >> 2]) * v1[i];
        }
        st128(send + slot, xq_pack(v));
        xq_unpack(xq_wait(recv + slot, k), o);
        st128(recv + slot, make_uint4(XNIL, XNIL, XNIL, XNIL));
#pragma unroll
        for (int i = 0; i < 8; ++i) xx[i] += v[i] + o[i], sq = fmaf(xx[i], xx[i], sq);
    }
    const float sc = rsqrtf(d2_meet(sq, meet, n, t, kp, k, red) / N + EPS);
    if (on) {
        *(float4*) (x + row + base) = make_float4(xx[0], xx[1], xx[2], xx[3]);
        *(float4*) (x + row + base + 32) = make_float4(xx[4], xx[5], xx[6], xx[7]);
        *(float4*) (xn + row + base) = make_float4(xx[0] * sc * wq[0], xx[1] * sc * wq[1], xx[2] * sc * wq[2], xx[3] * sc * wq[3]);
        *(float4*) (xn + row + base + 32) = make_float4(xx[4] * sc * wq[4], xx[5] * sc * wq[5], xx[6] * sc * wq[6], xx[7] * sc * wq[7]);
    }
}
// fc's halves (h: [NSEG][T][N / 2], card c has the rows c N / 2 ..) to both cards; the vector rms(x) wn of the K / V rows into P. Two of a token's LWP blocks are this card's own
static_assert(LWP == 4 && lw_b(NBN, 2) * QK == N / 2, "k_d2_fcq: a column part lies in one card's half");
template <int NSEG>
__global__ void __launch_bounds__(XQT) k_d2_fcq(const float* __restrict__ h, size_t ss, uint4* __restrict__ send, uint4* __restrict__ recv, unsigned k, int c, const float* __restrict__ wn,
                                                LrX P, uint4* __restrict__ meet, unsigned n) {
    __shared__ float red[32], redm[XQT / 32];
    const int t = blockIdx.x, kp = blockIdx.y, tid = threadIdx.x, u0 = lw_b(NBN, kp) * 32, nu = lw_b(NBN, kp + 1) * 32 - u0;
    const bool on = tid < nu, mine = (kp >> 1) == c;
    const int u = u0 + (on ? tid : 0), base = 64 * (u >> 3) + 4 * (u & 7);
    const size_t slot = (size_t) (k % XSLOTS) * WMAXB * XQN + (size_t) t * XQN + u;
    const F8 ww = f8ld(wn, base);
    float v[8], wq[8], sq = 0.f, mx = 0.f;
    f8_to(ww, wq);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
    if (on) {
        if (mine) {
            F8 p[NSEG];
            const float* const r = h + (size_t) t * (N / 2);
#pragma unroll
            for (int s = 0; s < NSEG; ++s) p[s] = f8ld(r + (size_t) s * ss, base - c * (N / 2));
#pragma unroll
            for (int s = 1; s < NSEG; ++s) p[0].lo = f4add(p[0].lo, p[s].lo), p[0].hi = f4add(p[0].hi, p[s].hi);
            f8_to(p[0], v);
            st128(send + slot, xq_pack(v));
        } else {
            xq_unpack(xq_wait(recv + slot, k), v);
            st128(recv + slot, make_uint4(XNIL, XNIL, XNIL, XNIL));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
    }
    const float sc = rsqrtf(d2_meet(sq, meet, n, t, kp, k, red) / N + EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc * wq[i], mx = fmaxf(mx, fabsf(v[i]));
    lr_part(P, t, NBN, kp, u, on, v, block_max1(on ? mx : 0.f, redm));
}

// a top-16 (values descending, ties: the smaller id first) of the entries [p * span, min(n, (p + 1) * span)) of row r (r = blockIdx.x,
// p = blockIdx.y; row r's entries at v + r * ldv): each thread its own top-16, then 16 rounds of a block argmax. The ids are the
// entry's index + id0, or ids_in[] at the same place. Out: [rows][gridDim.y][16]. Two passes make a row's top-16 (D2TS parts, then
// the D2TS x 16 kept): ~30 us for 7 rows of 100k instead of 1.2 ms with one block a row (27. 11.)
constexpr int D2TS = 32;
// NP: the values come in NP column parts ss floats apart; the host can merge the first pass's lists itself (merge16, mg_draft.cuh)
__device__ __forceinline__ bool d2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
template <int NP = 1>
__global__ void __launch_bounds__(128) k_d2_top16(const float* __restrict__ v, const int* __restrict__ ids_in, int ldv, int n, int span, int id0,
                                                  float* __restrict__ ov, int* __restrict__ oi, size_t ss = 0) {
    __shared__ float sv[128 * D2K];
    __shared__ int si[128 * D2K];
    __shared__ float rv[4];
    __shared__ int ri[4], rp[4];
    const int tid = threadIdx.x, row = blockIdx.x, p = blockIdx.y;
    const float* x = v + (size_t) row * ldv;
    const int* xi = ids_in ? ids_in + (size_t) row * ldv : nullptr;
    const int e0 = p * span, e1 = min(n, e0 + span);
    float tv[D2K];
    int ti[D2K];
#pragma unroll
    for (int k = 0; k < D2K; ++k) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = e0 + tid; i < e1; i += 128) {
        float a = x[i];
#pragma unroll
        for (int s = 1; s < NP; ++s) a += x[(size_t) s * ss + i];
        const int id = xi ? xi[i] : i + id0;
        if (id >= 0 && d2_better(a, id, tv[D2K - 1], ti[D2K - 1])) {   // an unrolled swap chain: the list stays in registers
            float ca = a;
            int ci = id;
#pragma unroll
            for (int k = 0; k < D2K; ++k)
                if (d2_better(ca, ci, tv[k], ti[k])) {
                    const float sa = tv[k];
                    const int sj = ti[k];
                    tv[k] = ca;
                    ti[k] = ci;
                    ca = sa;
                    ci = sj;
                }
        }
    }
#pragma unroll
    for (int k = 0; k < D2K; ++k) { sv[tid * D2K + k] = tv[k]; si[tid * D2K + k] = ti[k]; }
    __syncthreads();
    int head = 0;   // this thread's next unused entry (its list is sorted)
    float* o = ov + ((size_t) row * gridDim.y + p) * D2K;
    int* oid = oi + ((size_t) row * gridDim.y + p) * D2K;
    for (int r = 0; r < D2K; ++r) {
        float bv = head < D2K ? sv[tid * D2K + head] : -INFINITY;
        int bi = head < D2K ? si[tid * D2K + head] : 0x7fffffff, bp = tid;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, s), p2 = __shfl_xor_sync(0xffffffffu, bp, s);
            if (d2_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bp = p2; }
        }
        if ((tid & 31) == 0) { rv[tid >> 5] = bv; ri[tid >> 5] = bi; rp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 4; ++k)
                if (d2_better(rv[k], ri[k], rv[0], ri[0])) { rv[0] = rv[k]; ri[0] = ri[k]; rp[0] = rp[k]; }
            o[r] = rv[0];
            oid[r] = ri[0] == 0x7fffffff ? -1 : ri[0];
        }
        __syncthreads();
        if (tid == rp[0]) ++head;
        __syncthreads();
    }
}

}  // namespace mg
