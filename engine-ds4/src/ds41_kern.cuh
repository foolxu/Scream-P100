// ds41_kern.cuh (23 Dec 2026): what DeepSeek V4.1 Flash does its own way. The streams are read with the mixing values of the sublayer before, latents
// of 1 or 2 tokens take the place of V4's compressed blocks (four layers make them, the others read theirs), the indexer's lists serve four layers
// or more, two layers add rows of the Engram table, and the experts come in formats of 1.5 to 2.5 bits. Written from llama.cpp's
// src/models/deepseek41.cpp (MIT). Kernels that both models share are in ds4_kern.cuh and ds4_pf.cuh.
#pragma once
#include "ds4_pf.cuh"

namespace ds4 {

// ------------------------------------------------------------------ the streams. hw[t][24]: post (4), comb (16) of the sublayer that was computed last and
// its reading values (4), with which the next one reads. One kernel joins the cards' parts, writes the streams and reads them:
// x[t] = rms(sum_h pre_h streams[h]) * nw. I.p0 null: no join; nw null: no reading. grid (T)
__global__ void __launch_bounds__(BN) k_step41(HcIn I, float* __restrict__ st, const float* __restrict__ hw, float* __restrict__ rs, const float* __restrict__ nw,
                                               float* __restrict__ x, __half* __restrict__ xh, float* __restrict__ xs, float eps, uint32_t* __restrict__ hx, uint32_t hxtag) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    float w[24], full[PN], y[PN], ss = 0.f, sq = 0.f;
#pragma unroll
    for (int i = 0; i < 24; ++i) w[i] = __ldg(hw + t * HWN + i);
    if (I.p[0]) {
        const float* p = I.p[0] + t * N + tid;
        if (I.in) {
            float mine[PN];
#pragma unroll
            for (int j = 0; j < PN; ++j) mine[j] = p[BN * j];
            if (I.X.to)
#pragma unroll
                for (int j = 0; j < PN / 2; ++j) I.X.put(t, tid + BN * j, mine[j], mine[j + PN / 2]);
            if (I.far) {   // over PCIe: all of a thread's words at once; while they are not there only the last one is asked for
                volatile unsigned long long* o = I.in + t * (N / 2) + tid;
                unsigned long long w[PN / 2];
                const long long t0 = clock64();
                for (;;) {
                    bool ok = true;
#pragma unroll
                    for (int j = 0; j < PN / 2; ++j) w[j] = o[BN * j];
#pragma unroll
                    for (int j = 0; j < PN / 2; ++j) ok = ok & ((unsigned) (w[j] >> 48) == I.tag);
                    if (ok) break;
                    do {
                        if (clock64() - t0 > 40000000000LL) __trap();   // 30 s, as in x_wait
                    } while ((unsigned) (o[BN * (PN / 2 - 1)] >> 48) != I.tag);
                }
#pragma unroll
                for (int j = 0; j < PN / 2; ++j) o[BN * j] = 0, full[j] = __uint_as_float((unsigned) w[j] << 8), full[j + PN / 2] = __uint_as_float((unsigned) (w[j] >> 24) << 8);
            } else
#pragma unroll
            for (int j = 0; j < PN / 2; ++j) x_wait(I.in + t * (N / 2) + tid + BN * j, I.tag, full[j], full[j + PN / 2]);
#pragma unroll
            for (int j = 0; j < PN; ++j) full[j] = I.c ? full[j] + r24(mine[j]) : r24(mine[j]) + full[j];
        } else {
#pragma unroll
            for (int j = 0; j < PN; ++j) {
                float v = p[BN * j];
#pragma unroll
                for (int c = 1; c < NC; ++c) v += I.p[c][t * N + tid + BN * j];
                full[j] = v;
            }
        }
    }
    float* s = st + t * HC * N + tid;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        float v[HC];
#pragma unroll
        for (int h = 0; h < HC; ++h) v[h] = s[h * N + BN * j];
        if (I.p[0]) {
            const float a = v[0], b = v[1], c = v[2], d = v[3];
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                v[h] = fmaf(w[16 + h], d, fmaf(w[12 + h], c, fmaf(w[8 + h], b, fmaf(w[4 + h], a, w[h] * full[j]))));
                s[h * N + BN * j] = v[h], ss = fmaf(v[h], v[h], ss);
            }
        }
        y[j] = fmaf(w[23], v[3], fmaf(w[22], v[2], fmaf(w[21], v[1], w[20] * v[0])));
        sq = fmaf(y[j], y[j], sq);
    }
    if (I.p[0]) {
        ss = bsum<BW>(ss, red);
        if (tid == 0) rs[t] = rsqrtf(ss / (HC * N) + eps);
    }
    if (!nw) return;
    const float sc = rsqrtf(bsum<BW>(sq, red) / N + eps);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        y[j] = y[j] * sc * nw[tid + BN * j];
        x[t * N + tid + BN * j] = y[j];
        mx = fmaxf(mx, fabsf(y[j]));
    }
    if (!xh) return;
    mx = bmax<BW>(mx, red);
    const int e = (int) ((__float_as_uint(mx) >> 23) & 255) - 126;   // 2^e > mx >= 2^(e - 1)
    const float inv = __uint_as_float((uint32_t) (127 - e) << 23);
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const __half f = __float2half_rn(y[j] * inv);
        xh[t * N + tid + BN * j] = f;
        if (hx) hx[t * N + tid + BN * j] = hxtag << 16 | __half_as_ushort(f);
    }
    if (tid == 0) xs[t] = __uint_as_float((uint32_t) (127 + e) << 23);
}
// the FFN's input as the streams would give it without the attention that still runs: its weights are known before it
__global__ void __launch_bounds__(BN) k_guess41(const float* __restrict__ st, const float* __restrict__ hw, const float* __restrict__ nw, float* __restrict__ x, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* w = hw + t * HWN;
    float c[HC], y[PN], sq = 0.f;
#pragma unroll
    for (int k = 0; k < HC; ++k) c[k] = fmaf(w[23], w[4 * k + 7], fmaf(w[22], w[4 * k + 6], fmaf(w[21], w[4 * k + 5], w[20] * w[4 * k + 4])));
    const float* s = st + t * HC * N + tid;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        y[j] = fmaf(c[3], s[3 * N + BN * j], fmaf(c[2], s[2 * N + BN * j], fmaf(c[1], s[N + BN * j], c[0] * s[BN * j])));
        sq = fmaf(y[j], y[j], sq);
    }
    const float sc = rsqrtf(bsum<BW>(sq, red) / N + eps);
#pragma unroll
    for (int j = 0; j < PN; ++j) x[t * N + tid + BN * j] = y[j] * sc * nw[tid + BN * j];
}

// what the drafter reads of a layer's input: the mean of the four streams, for position p0 + t in row (p0 + t) & 255 of f. grid (T)
__global__ void __launch_bounds__(BN) k_feat41(const float* __restrict__ st, float* __restrict__ f, int p0) {
    const float* s = st + (size_t) blockIdx.x * HC * N + threadIdx.x;
    float* o = f + (size_t) ((p0 + blockIdx.x) & 255) * N + threadIdx.x;
#pragma unroll
    for (int j = 0; j < PN; ++j) o[BN * j] = 0.25f * (s[BN * j] + s[N + BN * j] + s[2 * N + BN * j] + s[3 * N + BN * j]);
}

// ------------------------------------------------------------------ Engram: 24 rows of 256 values a token and layer out of a table on disk (IQ4_NL: 8 blocks of
// an f16 step and 32 nibbles), a matrix makes four keys and a value of them, and every stream takes the value as far as it agrees with its key
constexpr int EGR = 24, EGD = 256, EGB = 144, EGW = EGR * EGD;   // rows a token, their width, bytes a row, a token's columns
static __constant__ const float nl4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// grid (tokens): a thread a block of 32 values
__global__ void __launch_bounds__(EGR * 8) k_eg_rows41(const uint8_t* __restrict__ raw, float* __restrict__ out) {
    const uint16_t* p = (const uint16_t*) (raw + (size_t) blockIdx.x * EGR * EGB + threadIdx.x * 18);
    float* o = out + (size_t) blockIdx.x * EGW + threadIdx.x * 32;
    const float d = h16(p);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned q = __ldg((const unsigned short*) p + 1 + i);
        o[2 * i] = d * nl4[q & 15], o[2 * i + 1] = d * nl4[(q >> 8) & 15], o[2 * i + 16] = d * nl4[(q >> 4) & 15], o[2 * i + 17] = d * nl4[q >> 12];
    }
}
// kv[t]: the keys of the four streams, the value. grid (tokens)
__global__ void __launch_bounds__(BN) k_engram41(const float* __restrict__ kv, const float* __restrict__ gate, float* __restrict__ st, float* __restrict__ rs, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* k = kv + t * 5 * N + tid;
    float* s = st + t * HC * N + tid;
    float g[HC], ss = 0.f;
#pragma unroll
    for (int h = 0; h < HC; ++h) {
        float xx = 0.f, kk = 0.f, xk = 0.f;
#pragma unroll
        for (int j = 0; j < PN; ++j) {
            const float a = s[h * N + BN * j], b = k[h * N + BN * j];
            xx = fmaf(a, a, xx), kk = fmaf(b, b, kk), xk = fmaf(a * b, gate[h * N + tid + BN * j], xk);
        }
        xx = bsum<BW>(xx, red), kk = bsum<BW>(kk, red), xk = bsum<BW>(xk, red);
        const float dot = xk * rsqrtf(xx / N + eps) * rsqrtf(kk / N + eps) * rsqrtf((float) N), m = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        g[h] = sigm(dot < 0.f ? -m : m);
    }
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const float v = k[HC * N + BN * j];
#pragma unroll
        for (int h = 0; h < HC; ++h) {
            const float a = fmaf(v, g[h], s[h * N + BN * j]);
            s[h * N + BN * j] = a, ss = fmaf(a, a, ss);
        }
    }
    ss = bsum<BW>(ss, red);
    if (tid == 0) rs[t] = rsqrtf(ss / (HC * N) + eps);
}

// ------------------------------------------------------------------ attention's rows. ay[t] = q_a 1280 | kv 512 | latents' values 512 | their scores 512 (the last two only
// where the layer makes latents: comp 1 values, 2 values and scores) -> qr[t] and the rows of position p0 + t. grid (T)
__global__ void __launch_bounds__(BN) k_att_prep41(const float* __restrict__ ay, int lda, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ freq,
                                                   int comp, int p0, float* __restrict__ qr, AttSrc A, float eps) {
    __shared__ float red[BW];
    const int t = blockIdx.x, tid = threadIdx.x, p = p0 + t;
    const float* y = ay + (size_t) t * lda;
    {
        const float a = y[tid], b = y[tid + BN];
        const float sc = rsqrtf(bsum<BW>(fmaf(b, b, a * a), red) / QR + eps);
        qr[(size_t) t * QR + tid] = a * sc * qn[tid], qr[(size_t) t * QR + tid + BN] = b * sc * qn[tid + BN];
    }
    y += QR;
    float a = tid < HD ? y[tid] : 0.f;
    const float sc = rsqrtf(bsum<BW>(a * a, red) / HD + eps);
    if (tid >= HD) return;
    a = a * sc * kn[tid];
    if (tid >= HD - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, a, 1);
        float c0 = tid & 1 ? o : a, c1 = tid & 1 ? a : o;
        rot(c0, c1, (float) p, freq[(tid - (HD - RD)) >> 1], false);
        a = tid & 1 ? c1 : c0;
    }
    A.kv[A.rk(p) * HD + tid] = __float2half_rn(a);
    if (!comp) return;
    const size_t r = A.rc(p) * HD + tid;
    A.ck[r] = y[HD + tid];
    if (comp > 1) A.cs[r] = y[2 * HD + tid];
}
// the latents of the groups of `ratio` tokens that end in positions p0 .. p0 + T - 1: the softmax of a group's scores a channel, rms norm * w -> lat (for
// the indexer's keys), turned to the group's first position -> comp. grid (their number)
__global__ void __launch_bounds__(HD) k_latent41(const float* __restrict__ ck, const float* __restrict__ cs, Ring rc, int ratio, int p0, const float* __restrict__ w,
                                                 const float* __restrict__ freq, __half* __restrict__ comp, float* __restrict__ lat, float eps) {
    __shared__ float red[HD / 32];
    const int b = p0 / ratio + blockIdx.x, tid = threadIdx.x;
    float v;
    if (ratio == 1) v = ck[rc(b) * HD + tid];
    else {
        const size_t r0 = rc(2 * b) * HD + tid, r1 = rc(2 * b + 1) * HD + tid;
        const float g = sigm(cs[r1] - cs[r0]);
        v = ck[r0] * (1.f - g) + ck[r1] * g;
    }
    const float sc = rsqrtf(bsum<HD / 32>(v * v, red) / HD + eps);
    v = v * sc * w[tid];
    lat[(size_t) blockIdx.x * HD + tid] = v;
    if (tid >= HD - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, v, 1);
        float c0 = tid & 1 ? o : v, c1 = tid & 1 ? v : o;
        rot(c0, c1, (float) (b * ratio), freq[(tid - (HD - RD)) >> 1], false);
        v = tid & 1 ? c1 : c0;
    }
    comp[(size_t) b * HD + tid] = __float2half_rn(v);
}
// the indexer's keys from k[i] = attn_k . lat[i]: rms norm * w, turned. grid (their number)
__global__ void __launch_bounds__(ID) k_ikey41(const float* __restrict__ k, const float* __restrict__ w, int ratio, int b0, const float* __restrict__ freq, __half* __restrict__ out, float eps) {
    __shared__ float red[ID / 32];
    const int b = b0 + blockIdx.x, tid = threadIdx.x;
    float v = k[(size_t) blockIdx.x * ID + tid];
    const float sc = rsqrtf(bsum<ID / 32>(v * v, red) / ID + eps);
    v = v * sc * w[tid];
    if (tid >= ID - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, v, 1);
        float c0 = tid & 1 ? o : v, c1 = tid & 1 ? v : o;
        rot(c0, c1, (float) (b * ratio), freq[(tid - (ID - RD)) >> 1], false);
        v = tid & 1 ? c1 : c0;
    }
    out[(size_t) b * ID + tid] = __float2half_rn(v);
}
// k_idx_score8 for 32 heads: a block a token's heads x 128 keys, KT times one behind the other; 8 x 8 a lane, 16 dimensions a step. grid (keys / (128 KT), tokens)
template <int KT>
__global__ void __launch_bounds__(64, 4) k_idx_score41(const __half* __restrict__ q, const float* __restrict__ w, const __half* __restrict__ Ki, int p0, int ld, int ratio,
                                                       float* __restrict__ score) {
    constexpr int KP = 8, KB = 128;
    __shared__ __align__(16) uint32_t ks[KP][KB + 4];
    __shared__ __align__(16) uint32_t hs[KP][IH + 4];
    __shared__ float part[4][KB];
    const int t = blockIdx.y, n = (p0 + t + 1) / ratio, tid = threadIdx.x, hg = (tid >> 4) * 8, kg = (tid & 15) * 8;
    const uint4* qp = (const uint4*) (q + ((size_t) t * IH + (tid & 31)) * ID) + (tid >> 5);
    float wt[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wt[i] = w[(size_t) t * IH + hg + i];
    for (int kt = 0; kt < KT; ++kt) {
        const int b0 = (blockIdx.x * KT + kt) * KB;
        if (b0 >= n) return;
        const uint4* kp[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) kp[j] = b0 + tid + 64 * j < n ? (const uint4*) (Ki + (size_t) (b0 + tid + 64 * j) * ID) : nullptr;
        __half2 acc[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
        uint4 a, k[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) k[j][0] = k[j][1] = make_uint4(0, 0, 0, 0);
        auto fetch = [&](int s) {
            a = __ldg(qp + 2 * s);
#pragma unroll
            for (int j = 0; j < 2; ++j) if (kp[j]) k[j][0] = __ldg(kp[j] + 2 * s), k[j][1] = __ldg(kp[j] + 2 * s + 1);
        };
        fetch(0);
        for (int s = 0; s < ID / 16; ++s) {
            __syncthreads();
            {
                const int c = 4 * (tid >> 5), h = tid & 31;
                hs[c][h] = a.x, hs[c + 1][h] = a.y, hs[c + 2][h] = a.z, hs[c + 3][h] = a.w;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4 v = k[j][c];
                    ks[4 * c][tid + 64 * j] = v.x, ks[4 * c + 1][tid + 64 * j] = v.y, ks[4 * c + 2][tid + 64 * j] = v.z, ks[4 * c + 3][tid + 64 * j] = v.w;
                }
            __syncthreads();
            if (s + 1 < ID / 16) fetch(s + 1);
#pragma unroll
            for (int d = 0; d < KP; ++d) {
                const uint4 a0 = *(const uint4*) &hs[d][hg], a1 = *(const uint4*) &hs[d][hg + 4], c0 = *(const uint4*) &ks[d][kg], c1 = *(const uint4*) &ks[d][kg + 4];
                const uint32_t x[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, y[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = p5_hfma2(as_h2(x[i]), as_h2(y[j]), acc[i][j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) v = fmaf(fmaxf(h2sum(acc[i][j]), 0.f), wt[i], v);
            part[tid >> 4][kg + j] = v;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = tid + 64 * j;
            if (b0 + e < n) score[(size_t) t * ld + b0 + e] = part[0][e] + part[1][e] + part[2][e] + part[3][e];
        }
        __syncthreads();
    }
}
// the candidates of a token for the later lists: of its blocks of 8 latents the CB with the highest score of one of them (the newest always), as bits. Tokens
// with at most CB blocks get none (they are all candidates). key: room for ld / 8 words a token. grid (tokens)
__global__ void __launch_bounds__(1024) k_cand41(const float* __restrict__ score, int ld, int p0, int t0, int ratio, int CB, unsigned* __restrict__ key, int ldk, unsigned* __restrict__ bits, int ldb) {
    __shared__ unsigned hist[256], pre_s, need_s, nxt[2];
    __shared__ int we[32];
    const int tok = t0 + blockIdx.x, n = (p0 + tok + 1) / ratio, nb = (n + 7) / 8, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (nb <= CB) return;
    const float* s = score + (size_t) blockIdx.x * ld;
    unsigned *k = key + (size_t) blockIdx.x * ldk, *o = bits + (size_t) tok * ldb;
    for (int b = tid; b < nb; b += 1024) {
        float m = -INFINITY;
        for (int i = 0; i < 8; ++i) if (8 * b + i < n) m = fmaxf(m, s[8 * b + i]);
        k[b] = b == (n - 1) / 8 ? 0xffffffffu : fkey(m);
    }
    for (int i = tid; i < ldb; i += 1024) o[i] = 0;
    if (tid == 0) pre_s = 0, need_s = CB;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned pre = pre_s, mask = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int b = tid; b < nb; b += 1024) if ((k[b] & mask) == pre) atomicAdd(&hist[(k[b] >> shift) & 255u], 1u);
        __syncthreads();
        if (tid == 0) {
            unsigned a = 0;
            const unsigned need = need_s;
            for (int i = 255; i >= 0; --i) {
                if (a + hist[i] >= need) { nxt[0] = pre | (unsigned) i << shift, nxt[1] = need - a; break; }
                a += hist[i];
            }
            pre_s = nxt[0], need_s = nxt[1];
        }
        __syncthreads();
    }
    const unsigned T = pre_s;
    const int quota = (int) need_s;
    int seen = 0;
    for (int b0 = 0; b0 < nb; b0 += 1024) {
        const int b = b0 + tid;
        const bool gt = b < nb && k[b] > T, eq = b < nb && k[b] == T;
        const unsigned me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) we[w] = __popc(me);
        __syncthreads();
        int before = seen, all = 0;
        for (int i = 0; i < 32; ++i) before += i < w ? we[i] : 0, all += we[i];
        if (gt || (eq && before + __popc(me & ((1u << lane) - 1u)) < quota)) atomicOr(o + (b >> 5), 1u << (b & 31));
        seen += all;
        __syncthreads();
    }

}
// scores outside a token's candidates fall behind all others. grid (keys / 2048, tokens)
__global__ void __launch_bounds__(256) k_mask41(float* __restrict__ score, int ld, int p0, int t0, int ratio, int CB, const unsigned* __restrict__ bits, int ldb) {
    const int tok = t0 + blockIdx.y, n = (p0 + tok + 1) / ratio, b = blockIdx.x * 256 + threadIdx.x;
    if ((n + 7) / 8 <= CB || 8 * b >= n) return;
    if (bits[(size_t) tok * ldb + (b >> 5)] >> (b & 31) & 1) return;
    float4* s = (float4*) (score + (size_t) blockIdx.y * ld + 8 * b);
    const float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    s[0] = v;
    if (8 * b + 4 < n) s[1] = v;   // (ld: a multiple of 8)
}

// ------------------------------------------------------------------ the experts' formats (MatFmt in ds4_quant.hpp)
constexpr int TY_IQ1S = 19, TY_IQ1M = 29, TY_IQ2XXS = 16, TY_IQ2XS = 17, TY_IQ2S = 22;
struct ExpTab {
    uint32_t* g1;    // [2048] 8 values + 1, two bits each: pair j's at bits 6 + 2j and 22 + 2j
    uint2* g1b;      // [2048] the high bytes of 8 f16 values (the low ones are 0): 0, 2, 1, 3 and 4, 6, 5, 7
    uint4* xxs;      // [256] 8 f16
    uint4* xs;       // [512] 8 f16
    uint2* s2;       // [1024] 8 bytes, as g1b
};
struct ExpMat {
    size_t code, aux, aux2, d;
    int un, dn, uo;
};
template <int TY> struct U41 {   // a unit of 32 columns
    uint32_t c, c2, a, b;
    float d;
    __device__ __forceinline__ void load(const uint8_t* half, const ExpMat& M, size_t row, int u, bool step) {   // step: its superblock's scale too
        const size_t k = row * M.un + u;
        if (TY == TY_IQ2XS) {
            const uint2 q = __ldg((const uint2*) (half + M.code) + k);
            c = q.x, c2 = q.y;
        } else c = __ldg((const uint32_t*) (half + M.code) + k);
        if (TY == TY_IQ1S || TY == TY_IQ1M) a = __ldg((const unsigned short*) (half + M.aux) + k);
        if (TY == TY_IQ2XXS || TY == TY_IQ2S) a = __ldg((const uint32_t*) (half + M.aux) + k);
        if (TY == TY_IQ1M || TY == TY_IQ2XS) b = __ldg(half + M.aux2 + k);
        if (TY == TY_IQ2S) b = __ldg((const unsigned short*) (half + M.aux2) + k);
        if (step) d = h16((const uint16_t*) (half + M.d) + row * M.dn + ((u + M.uo) >> 3));
    }
    __device__ __forceinline__ int code(int l) const {   // l: 0 .. 3
        const int k = (c >> (8 * l)) & 255;
        if (TY == TY_IQ1S) return k | ((a >> (3 * l)) & 7) << 8;
        if (TY == TY_IQ1M) return k | ((a >> (4 * l)) & 7) << 8;
        if (TY == TY_IQ2S) return k | ((b >> (2 * l)) & 3) << 8;
        return k;
    }
    __device__ __forceinline__ bool neg(int l) const { return TY == TY_IQ1S ? a >> 15 & 1 : a >> (4 * l + 3) & 1; }
    __device__ __forceinline__ float scale(int h) const {   // of its half h
        if (TY == TY_IQ1S) return d * (float) (2 * ((a >> 12) & 7) + 1);
        if (TY == TY_IQ1M) return d * (float) (2 * ((b >> (3 * h)) & 7) + 1);
        if (TY == TY_IQ2XXS) return d * 0.125f * (float) (2 * (a >> 28) + 1);
        if (TY == TY_IQ2S) return d * 0.125f * (float) (2 * ((b >> (8 + 4 * h)) & 15) + 1);
        return d * 0.125f * (float) (2 * ((b >> (4 * h)) & 15) + 1);
    }
};
__device__ __forceinline__ uint4 signs8(uint32_t p) {   // 8 signs as sign bits of 4 f16 pairs
    return make_uint4(((p << 15) & 0x8000u) | ((p << 30) & 0x80000000u), ((p << 13) & 0x8000u) | ((p << 28) & 0x80000000u),
                      ((p << 11) & 0x8000u) | ((p << 26) & 0x80000000u), ((p << 9) & 0x8000u) | ((p << 24) & 0x80000000u));
}
__device__ __forceinline__ uint4 signs7(uint32_t c) { return signs8(c | ((__popc(c) & 1) << 7)); }
template <int TY> struct Tab41 { static constexpr int CB = TY == TY_IQ2XXS ? 256 : 512; };   // a chunk's table in shared memory, 16-byte words
template <int TY> __device__ __forceinline__ const uint4* tab41(const ExpTab& X) {
    return TY == TY_IQ1S || TY == TY_IQ1M ? (const uint4*) X.g1 : TY == TY_IQ2XXS ? X.xxs : TY == TY_IQ2XS ? X.xs : (const uint4*) X.s2;
}
// the magnitudes with their signs of code l of an IQ2 unit: 4 f16 pairs
template <int TY> __device__ __forceinline__ uint4 mags41(const uint4* cb, const U41<TY>& u, int l) {
    if (TY == TY_IQ2S) {
        const uint2 e = ((const uint2*) cb)[u.code(l)];
        const uint4 g = signs8((u.a >> (8 * l)) & 255);
        const __half2 o = as_h2(0xe400e400u);   // a byte v as f16 by its bits: 0x6400 | v is 1024 + v
        return make_uint4(as_u32(p5_hadd2(as_h2((e.x & 0x00ff00ffu) | 0x64006400u), o)) ^ g.x, as_u32(p5_hadd2(as_h2(((e.x >> 8) & 0x00ff00ffu) | 0x64006400u), o)) ^ g.y,
                          as_u32(p5_hadd2(as_h2((e.y & 0x00ff00ffu) | 0x64006400u), o)) ^ g.z, as_u32(p5_hadd2(as_h2(((e.y >> 8) & 0x00ff00ffu) | 0x64006400u), o)) ^ g.w);
    }
    const uint32_t q = (l < 2 ? u.c : u.c2) >> (16 * (l & 1));
    const uint4 m = cb[TY == TY_IQ2XS ? q & 511 : (uint32_t) u.code(l)], g = signs7(TY == TY_IQ2XS ? (q >> 9) & 127 : (u.a >> (7 * l)) & 127);
    return make_uint4(m.x ^ g.x, m.y ^ g.y, m.z ^ g.z, m.w ^ g.w);
}
// half h of a unit as 8 f16 pairs, times WSC
template <int TY> __device__ __forceinline__ void half41(const uint4* cb, const U41<TY>& u, int h, uint32_t (&w)[8]) {
    const __half2 f = __float2half2_rn(u.scale(h) * WSC);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int l = 2 * h + i;
        if (TY == TY_IQ1S || TY == TY_IQ1M) {   // 16 + v by its bits, then - 17 +- 1/8
            const uint32_t p = ((const uint32_t*) cb)[u.code(l)];
            const __half2 o = as_h2(u.neg(l) ? 0xcc48cc48u : 0xcc38cc38u);
#pragma unroll
            for (int j = 0; j < 4; ++j) w[4 * i + j] = as_u32(p5_hmul2(p5_hadd2(as_h2(((p >> (2 * j)) & 0x00c000c0u) | 0x4c004c00u), o), f));
        } else {
            const uint4 m = mags41<TY>(cb, u, l);
            w[4 * i] = as_u32(p5_hmul2(as_h2(m.x), f)), w[4 * i + 1] = as_u32(p5_hmul2(as_h2(m.y), f)), w[4 * i + 2] = as_u32(p5_hmul2(as_h2(m.z), f)), w[4 * i + 3] = as_u32(p5_hmul2(as_h2(m.w), f));
        }
    }
}
// k_moe8 for these formats: a tile of up to BT picks x 64 rows. grid ((DOWN ? 1 : 2) rows / 64, tiles)
template <int TY, int DOWN, int BT, int CS, int MB>
__global__ void __launch_bounds__(BT, MB) k_moe41(const MoeTile* __restrict__ tiles, int t0, const uint8_t* const* __restrict__ base, const int* __restrict__ rows, ExpMat M0, ExpMat M1,
                                                  ExpTab X, const __half* __restrict__ xin, const float* __restrict__ fac, __half* __restrict__ gv, __half* __restrict__ uv, __half* __restrict__ out) {
    constexpr int KC = DOWN ? FEC : N, NOUT = DOWN ? N : FEC, WT = BR8 * (CS / 16) / BT, XT = CS / 8, WR = BT < BR8 ? BR8 / BT : 1, WH = WT / WR;
    static_assert(WH > 0 && NOUT % BR8 == 0, "tile");
    const bool up = !DOWN && blockIdx.x >= NOUT / BR8;
    const ExpMat M = up ? M1 : M0;
#if DS4_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][BT + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][BT + 4];
#endif
    __shared__ uint4 cb[Tab41<TY>::CB];
    {
        const uint4* src = tab41<TY>(X);
        for (int i = threadIdx.x; i < Tab41<TY>::CB; i += BT) cb[i] = __ldg(src + i);
    }
    const MoeTile tl = tiles[t0 + blockIdx.y];
    const uint8_t* half = base[tl.u];
    const int tid = threadIdx.x, n0 = (up ? blockIdx.x - NOUT / BR8 : blockIdx.x) * BR8, tg = (tid >> 3) * 8, rg = (tid & 7) * 8, r = tid & (BR8 - 1);
    const int h0 = BT > BR8 ? tid / BR8 : 0;
    const uint4* xp = nullptr;
    uint4 x[XT];
#pragma unroll
    for (int j = 0; j < XT; ++j) x[j] = make_uint4(0, 0, 0, 0);
    if (tid < tl.n) xp = (const uint4*) (DOWN ? gv + (size_t) (tl.o0 + tid) * KC : xin + (size_t) (rows[tl.o0 + tid] / TK) * KC);
    U41<TY> q[WR];
    float sum[8][8];
    const bool act = tg < tl.n;
    tile8<BT, CS, 512>(KC, act, ws, xw,
        [&](int s) {
            const int un = CS == 32 ? s : s >> 1;
            if (CS == 32 || !(s & 1))
#pragma unroll
                for (int w = 0; w < WR; ++w) q[w].load(half, M, (size_t) (n0 + r + w * BT), un, !un || !((un + M.uo) & 7));
            if (xp)
#pragma unroll
                for (int j = 0; j < XT; ++j) x[j] = __ldg(xp + s * XT + j);
        },
        [&](int s) {
#pragma unroll
            for (int w = 0; w < WR; ++w)
#pragma unroll
                for (int h = 0; h < WH; ++h) {
                    uint32_t v[8];
                    half41<TY>(cb, q[w], CS == 32 ? h0 + h : s & 1, v);
#if DS4_P5000
                    const int c0 = 16 * (h0 + h);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 ff = h2f(v[i]);
                        ws[c0 + 2 * i][r + w * BT] = ff.x, ws[c0 + 2 * i + 1][r + w * BT] = ff.y;
                    }
#else
#pragma unroll
                    for (int i = 0; i < 8; ++i) ws[8 * (h0 + h) + i][r + w * BT] = v[i];
#endif
                }
            x_store<BT, XT>(xw, x);
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = tg + i;
        if (p >= tl.n) break;
        const size_t o = (size_t) (tl.o0 + p) * NOUT + n0 + rg;
        const float f = DOWN ? 1.f : fac[rows[tl.o0 + p] / TK] * (1.f / WSC);
        uint32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = sum[i][2 * j] * f, b = sum[i][2 * j + 1] * f;
            if (!DOWN) {
                if (up) a = fminf(fmaxf(a, -SWLIM), SWLIM) * HSC, b = fminf(fmaxf(b, -SWLIM), SWLIM) * HSC;
                else a = silu(fminf(a, SWLIM)), b = silu(fminf(b, SWLIM));
            }
            v[j] = as_u32(__floats2half2_rn(a, b));
        }
        *(uint4*) ((DOWN ? out : up ? uv : gv) + o) = make_uint4(v[0], v[1], v[2], v[3]);
    }
}

// ---- a window's: rows of its picks, one by one. The IQ1 weights are g +- 1/8 with g in -1, 0, 1: the products of g and an eighth of the sum of x, a code (8
// columns) at a time
struct Job {              // a pick of a small window
    const uint8_t* half;  // its expert's half
    int pick, t;          // t * TK + k, its token
};
struct Jobs { Job j[4 * TK]; };
template <int TY> struct Win41 { static constexpr int CB = TY == TY_IQ1S || TY == TY_IQ1M ? 1024 : TY == TY_IQ2XXS ? 256 : 512; };
template <int TY> __device__ __forceinline__ const uint4* win41(const ExpTab& X) { return TY == TY_IQ1S || TY == TY_IQ1M ? (const uint4*) X.g1b : tab41<TY>(X); }
template <int TY> __device__ __forceinline__ float dot41(const uint4* cb, const U41<TY>& u, const __half2* x, const float (&sx)[4]) {   // x: 16 pairs; sx: their sums a code
    float r[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        __half2 a = as_h2(0u);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int l = 2 * h + i;
            const __half2* v = x + 4 * l;
            uint4 m;
            if (TY == TY_IQ1S || TY == TY_IQ1M) {
                const uint2 e = ((const uint2*) cb)[u.code(l)];
                m = make_uint4((e.x & 0x00ff00ffu) << 8, e.x & 0xff00ff00u, (e.y & 0x00ff00ffu) << 8, e.y & 0xff00ff00u);
                s += u.neg(l) ? -sx[l] : sx[l];
            } else m = mags41<TY>(cb, u, l);
            a = i ? p5_hfma2(as_h2(m.x), v[0], a) : p5_hmul2(as_h2(m.x), v[0]);
            a = p5_hfma2(as_h2(m.y), v[1], a), a = p5_hfma2(as_h2(m.z), v[2], a), a = p5_hfma2(as_h2(m.w), v[3], a);
        }
        r[h] = h2sum(a) + (TY == TY_IQ1S || TY == TY_IQ1M ? 0.125f * s : 0.f);
    }
    if (TY == TY_IQ1S || TY == TY_IQ2XXS) return (r[0] + r[1]) * u.scale(0);
    return r[0] * u.scale(0) + r[1] * u.scale(1);
}
__device__ __forceinline__ void x41(const uint4* p, __half2 (&x)[16], float (&sx)[4], bool sums) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint4 v = p[l];
        x[4 * l] = as_h2(v.x), x[4 * l + 1] = as_h2(v.y), x[4 * l + 2] = as_h2(v.z), x[4 * l + 3] = as_h2(v.w);
        sx[l] = sums ? h2sum(p5_hadd2(p5_hadd2(x[4 * l], x[4 * l + 1]), p5_hadd2(x[4 * l + 2], x[4 * l + 3]))) : 0.f;
    }
}
// gate and up: h[pick][r] = swiglu(gate_r . x, up_r . x) * HSC. Warp w of all takes rows w, w + W, .. of the n x 1152; a lane 5 units of both. The x of T tokens in shared memory
template <int TY, int T>
__global__ void __launch_bounds__(512) k_iq41_gu(const Jobs jobs, int n, ExpMat G, ExpMat U, ExpTab X, const __half* __restrict__ xh, const float* __restrict__ xs, __half* __restrict__ h) {
    constexpr bool one = TY == TY_IQ1S || TY == TY_IQ1M;
    __shared__ uint4 cb[Win41<TY>::CB], sx[T][N / 8];
    const uint4 *src = win41<TY>(X), *xp = (const uint4*) xh;
    for (int i = threadIdx.x; i < Win41<TY>::CB; i += 512) cb[i] = __ldg(src + i);
    for (int i = threadIdx.x; i < T * (N / 8); i += 512) sx[i / (N / 8)][i % (N / 8)] = __ldg(xp + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * 16;
    for (int w = blockIdx.x * 16 + (threadIdx.x >> 5); w < n * FEC; w += W) {
        const Job J = jobs.j[w / FEC];
        const int r = w % FEC;
        U41<TY> q[2][N / 1024];
#pragma unroll
        for (int k = 0; k < N / 1024; ++k) q[0][k].load(J.half, G, r, lane + 32 * k, true), q[1][k].load(J.half, U, r, lane + 32 * k, true);
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int k = 0; k < N / 1024; ++k) {
            __half2 x[16];
            float s[4];
            x41(&sx[J.t][4 * (lane + 32 * k)], x, s, one);
            g += dot41<TY>(cb, q[0][k], x, s), u += dot41<TY>(cb, q[1][k], x, s);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o), u += __shfl_xor_sync(0xffffffffu, u, o);
        const float sc = xs[J.t];
        if (lane == 0) h[(size_t) J.pick * FEC + r] = __float2half_rn(swiglu(g * sc, u * sc) * HSC);
    }
}
// down: a warp 8 rows at a time, a lane one unit of each, and one of the last 4 units of one row
template <int TY>
__global__ void __launch_bounds__(256) k_iq41_dn(const Jobs jobs, int n, ExpMat D, ExpTab X, const __half* __restrict__ h, const float* __restrict__ wsel, float* __restrict__ y) {
    constexpr bool one = TY == TY_IQ1S || TY == TY_IQ1M;
    constexpr int NU = FEC / 32;
    static_assert(FEC % 32 == 0 && (NU <= 32 || NU == 36), "FEC units a row");
    __shared__ uint4 cb[Win41<TY>::CB];
    const uint4* src = win41<TY>(X);
    for (int i = threadIdx.x; i < Win41<TY>::CB; i += 256) cb[i] = __ldg(src + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * 8;
    int job = -1;
    Job J{};
    __half2 x[16], z[16];
    float sx[4], sz[4], wt = 0.f;
    for (int w = blockIdx.x * 8 + (threadIdx.x >> 5); w < n * (N / 8); w += W) {
        if (w / (N / 8) != job) {
            job = w / (N / 8), J = jobs.j[job], wt = wsel[J.pick] * (1.f / HSC);
            const uint4* p = (const uint4*) (h + (size_t) J.pick * FEC);
            if constexpr (NU == 36) x41(p + 4 * lane, x, sx, one), x41(p + 4 * (32 + (lane & 3)), z, sz, one);
            else if (lane < NU) x41(p + 4 * lane, x, sx, one);
        }
        const int r = w % (N / 8) * 8;
        float s[8];
        if constexpr (NU == 36) {
            U41<TY> q[9];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i].load(J.half, D, r + i, lane, true);
            q[8].load(J.half, D, r + (lane >> 2), 32 + (lane & 3), true);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = dot41<TY>(cb, q[i], x, sx);
            const float e = dot41<TY>(cb, q[8], z, sz);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += i == lane >> 2 ? e : 0.f;
        } else {
            if (lane < NU) {
                U41<TY> q[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) q[i].load(J.half, D, r + i, lane, true);
#pragma unroll
                for (int i = 0; i < 8; ++i) s[i] = dot41<TY>(cb, q[i], x, sx);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) s[i] = 0.f;
            }
        }
        const float v = wsum8(s);
        if ((lane & 3) == 0) y[(size_t) J.pick * N + r + (lane >> 2)] = v * wt;
    }
}
}  // namespace ds4
