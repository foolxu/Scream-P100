// m5n_kern.cuh (18 Dec 2026): the kernels of engine-m5n, our own engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on two
// Tesla P100 (sm_60). Phase 1: correctness first. Every sum in f32 in a fixed order (a warp a matrix row, lanes in order, then a
// fixed shuffle tree), so a run gives the same bits whatever else runs. The model's math follows llama.cpp's
// src/models/nemochonk.cpp (MIT), written here from its description.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace m5n {

#ifndef M5N_P5000
#define M5N_P5000 0   // build.sh --p5000: the Quadro P5000 (sm_61) path and its opt-in DP4A kernels
#endif

// ------------------------------------------------------------------ the model's shapes (checked against the GGUF at load)
constexpr int N = 3072;                 // the embedding
constexpr int HCS = 3;                  // HC streams
constexpr int NC = 2;                   // cards
#ifndef M5N_VOCAB
#define M5N_VOCAB 262144   // (a test of a few blocks beside a loaded model: the first rows of the token table and the head)
#endif
constexpr int VOCAB = M5N_VOCAB, VH = VOCAB / NC;
// GDP (gated delta product): 24 heads, k/q 128, v 64, 3 Householder steps a token, conv 4
constexpr int GH = 24, GHC = GH / NC, GK = 128, GV = 64, GR = 3, GCONV = 4;
constexpr int GQ_C = GHC * GK;                 // a card's q channels (1536)
constexpr int GKK_C = GR * GHC * GK;           // its k channels (4608)
constexpr int GVV_C = GR * GHC * GV;           // its v channels (2304)
constexpr int GCH_C = GQ_C + GKK_C + GVV_C;    // its conv channels (8448)
constexpr int GZ_C = GHC * GV;                 // its gate (z) rows (768)
constexpr int GROWS_C = GCH_C + GZ_C + GR * GHC + GHC;   // q|k|v|z|beta|alpha rows of one matrix (9264)
// MQA (no RoPE): 16 q heads of 256, one K/V head; the indexer: 4 heads of 128, top 2048
constexpr int QH = 16, QHC = QH / NC, HD = 256, IH = 4, ID = 128, ITOP = 2048;
constexpr int AROWS_C = QHC * HD + HD + HD + ID;   // q (8 heads) | k | v | the indexer's k: 2688 rows
// MoE: 512 experts, 10 a token, latent 768, expert FF 4096 (2048 a card), shared expert FF 4096 (2048 a card)
constexpr int NE = 512, TK = 10, LAT = 768, FE = 4096, FEC = FE / NC, FS = 4096, FSC = FS / NC;
constexpr int LATC = LAT / NC;                     // a card's columns of latent_up (384)
constexpr int FD = 12288, FDC = FD / NC;           // the dense FFN
// an expert half (one card's): up rows [2048][24 blocks], down rows [768][64 blocks]; MXFP4 blocks of 32 as 16 B of nibbles
// (ggml's order: byte j = elements j (low) and j + 16 (high)) and one E8M0 byte
constexpr int UPB = LAT / 32, DNB = FEC / 32;      // 24, 64 blocks a row
constexpr size_t UP_QS = (size_t) FEC * UPB * 16, UP_SC = (size_t) FEC * UPB;
constexpr size_t DN_QS = (size_t) LAT * DNB * 16, DN_SC = (size_t) LAT * DNB;
constexpr size_t HALF_EXP = UP_QS + UP_SC + DN_QS + DN_SC;   // 1,671,168 B

constexpr float RELU_CLAMP = 16.f;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
// relu(16 tanh(x / 16))^2: the model's clamped squared ReLU (ggml_scale by 1/16 is a multiply)
__device__ __forceinline__ float relu2c(float x) {
    const float t = RELU_CLAMP * tanhf(x * (1.f / RELU_CLAMP));
    const float r = fmaxf(t, 0.f);
    return r * r;
}
// E8M0 as ggml reads MXFP4 (the values are doubled e2m1, so half the scale): 2^(e - 128)
__device__ __forceinline__ float e8m0_half(uint8_t e) {
    return e < 2 ? __uint_as_float(0x00200000u << e) : __uint_as_float((uint32_t) (e - 1) << 23);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------ matrix x vector
// y[r] = W[r] . x (+ y[r] if acc), W: nrows x ncols BF16 rows; a warp a row, lanes take 8 columns at a time in order. act 1: relu2c
__global__ void k_mv_bf16(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, float* __restrict__ y,
                          int act, int acc) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint4* w = (const uint4*) (W + (size_t) row * ncols);
    float s = 0.f;
    for (int c = lane; c < (ncols >> 3); c += 32) {
        const uint4 q = w[c];
        const float* xx = xs + 8 * c;
        s = fmaf(__uint_as_float(q.x << 16), xx[0], s);
        s = fmaf(__uint_as_float(q.x & 0xffff0000u), xx[1], s);
        s = fmaf(__uint_as_float(q.y << 16), xx[2], s);
        s = fmaf(__uint_as_float(q.y & 0xffff0000u), xx[3], s);
        s = fmaf(__uint_as_float(q.z << 16), xx[4], s);
        s = fmaf(__uint_as_float(q.z & 0xffff0000u), xx[5], s);
        s = fmaf(__uint_as_float(q.w << 16), xx[6], s);
        s = fmaf(__uint_as_float(q.w & 0xffff0000u), xx[7], s);
    }
    s = warp_sum(s);
    if (lane == 0) {
        if (act == 1) s = relu2c(s);
        y[row] = acc ? y[row] + s : s;
    }
}
// the same with F32 rows (the router, the indexer's head weights)
__global__ void k_mv_f32(const float* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const float4* w = (const float4*) (W + (size_t) row * ncols);
    float s = 0.f;
    for (int c = lane; c < (ncols >> 2); c += 32) {
        const float4 q = w[c];
        const float* xx = xs + 4 * c;
        s = fmaf(q.x, xx[0], s);
        s = fmaf(q.y, xx[1], s);
        s = fmaf(q.z, xx[2], s);
        s = fmaf(q.w, xx[3], s);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// ------------------------------------------------------------------ norms (one block of 1024; a fixed tree)
__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}
// HC read: y = rms(sum_s w[s] * streams[s]) * norm (streams: HCS x N)
__global__ void k_hc_read(const float* __restrict__ st, const float* __restrict__ w, const float* __restrict__ nw, float* __restrict__ y,
                          float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = fmaf(w2, st[2 * N + i], fmaf(w1, st[N + i], w0 * st[i]));
        y[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) y[i] = y[i] * sc * nw[i];
}
// HC write: streams[s] = sum_k mix[3 s + k] streams[k] + w[s] u
__global__ void k_hc_write(float* __restrict__ st, const float* __restrict__ mix, const float* __restrict__ w, const float* __restrict__ u) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float a = st[i], b = st[N + i], c = st[2 * N + i], v = u[i];
    float o[HCS];
#pragma unroll
    for (int s = 0; s < HCS; ++s) o[s] = fmaf(w[s], v, fmaf(mix[3 * s + 2], c, fmaf(mix[3 * s + 1], b, mix[3 * s] * a)));
#pragma unroll
    for (int s = 0; s < HCS; ++s) st[s * N + i] = o[s];
}
// y = rms(x) * w over n (eps), in place allowed
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* y, int n, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float sc = rsqrtf(block_sum(ss, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * sc * w[i];
}
// LayerNorm with bias (the indexer's), over n
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* y, int n, float eps) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    const float mean = block_sum(s, red) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = x[i] - mean;
        v = fmaf(d, d, v);
    }
    const float sc = rsqrtf(block_sum(v, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (x[i] - mean) * sc * w[i] + b[i];
}
__global__ void k_add(float* __restrict__ y, const float* __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

// ------------------------------------------------------------------ GDP
// the card's conv channels: y = silu(w0 s0 + w1 s1 + w2 s2 + w3 x), the state moves on (s0 the oldest)
__global__ void k_gdp_conv(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCH_C) return;
    const float* wc = w + 4 * c;
    float* s = st + 3 * c;
    const float s0 = s[0], s1 = s[1], s2 = s[2], xi = x[c];
    float a = s0 * wc[0];
    a = fmaf(s1, wc[1], a);
    a = fmaf(s2, wc[2], a);
    a = fmaf(xi, wc[3], a);
    s[0] = s1;
    s[1] = s2;
    s[2] = xi;
    y[c] = silu(a);
}
// l2-normalize rows of 128 (q: 12 heads, k: 36 rows); a warp a row: x / max(|x|, eps)
__global__ void k_l2n128(float* __restrict__ x, int rows, float eps) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    float* p = x + (size_t) r * 128;
    float v[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = p[lane + 32 * j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) p[lane + 32 * j] = v[j] * sc;
}
// one head a block (256 threads): state S[64 v][128 k] (row j = v index; 4 threads a row, 32 k columns each, in registers).
// conv: the card's channels after conv: q [12][128] | k [3][12][128] | v [3][12][64]; ba: the beta rows [3][12] then alpha [12]
// (raw). Step 0 decays S by exp(g); each step s: d_j = (v_j - S_j . k) beta, S_j += d_j k; after step 2: o_j = (S_j . q) / sqrt(128)
// grid (12 heads, 4): block y takes the rows [16 y, 16 y + 16) of its head (64 threads); rows are independent, so the same bits
__global__ void __launch_bounds__(64) k_gdp_core(float* __restrict__ S, const float* __restrict__ conv, const float* __restrict__ ba,
                                                  const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ o) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * 16 + (t >> 2), part = t & 3;
    __shared__ float kq[GR + 1][GK];   // k of the 3 steps, then q
    __shared__ float vv[GR][GV];
    for (int i = t; i < GK; i += blockDim.x) {
        for (int s = 0; s < GR; ++s) kq[s][i] = conv[GQ_C + (s * GHC + h) * GK + i];
        kq[GR][i] = conv[h * GK + i];
    }
    for (int i = t; i < GR * GV; i += blockDim.x) vv[i / GV][i % GV] = conv[GQ_C + GKK_C + ((i / GV) * GHC + h) * GV + i % GV];
    __syncthreads();
    float* Sh = S + (size_t) h * GV * GK + (size_t) j * GK + part * 32;
    float r[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] = Sh[i];
    const float g = softplus(ba[GR * GHC + h] + dtb[h]) * A[h];
    const float dec = expf(g);
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll
    for (int s = 0; s < GR; ++s) {
        const float beta = sigm(ba[s * GHC + h]);
        const float* k = kq[s] + part * 32;
        float sk = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) sk = fmaf(r[i], k[i], sk);
        sk += __shfl_xor_sync(0xffffffffu, sk, 1);
        sk += __shfl_xor_sync(0xffffffffu, sk, 2);
        const float d = (vv[s][j] - sk) * beta;
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
    }
    const float* q = kq[GR] + part * 32;
    float oq = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) oq = fmaf(r[i], q[i], oq);
    oq += __shfl_xor_sync(0xffffffffu, oq, 1);
    oq += __shfl_xor_sync(0xffffffffu, oq, 2);
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[i] = r[i];
    if (part == 0) o[h * GV + j] = oq * rsqrtf((float) GK);
}
// the output: (o * silu(z)) then rms over each head's 64 (eps) times the card's ssm_norm; a warp a head
__global__ void k_gdp_out(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ nw, float* __restrict__ y,
                          float eps) {
    const int lane = threadIdx.x & 31, h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= GHC) return;
    const int i0 = h * GV + lane, i1 = i0 + 32;
    const float a = o[i0] * silu(z[i0]), b = o[i1] * silu(z[i1]);
    const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
    y[i0] = a * sc * nw[i0];
    y[i1] = b * sc * nw[i1];
}

// ------------------------------------------------------------------ MQA (no RoPE): one K/V head of 256 kept as f16 (llama.cpp's
// default cache type); the card's 8 q heads. K, V: [pos][256]
__global__ void k_kv_store(const float* __restrict__ kv, __half* __restrict__ K, __half* __restrict__ V, int pos) {
    const int i = threadIdx.x;
    K[(size_t) pos * HD + i] = __float2half(kv[i]);
    V[(size_t) pos * HD + i] = __float2half(kv[HD + i]);
}
__global__ void k_idx_store(const float* __restrict__ k, __half* __restrict__ Ki, int pos) {
    const int i = threadIdx.x;
    if (i < ID) Ki[(size_t) pos * ID + i] = __float2half(k[i]);
}
// one head a block (256 threads = the 256 dims); scores of positions 0..n-1 in sc (global, [8][ctx])
__global__ void __launch_bounds__(256) k_attn(const float* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                              int n, float* __restrict__ sc, int ctx, float scale, float* __restrict__ out) {
    __shared__ float qs[HD];
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    qs[t] = q[h * HD + t];
    __syncthreads();
    float* s = sc + (size_t) h * ctx;
    float mx = -INFINITY;
    for (int p = w; p < n; p += 8) {
        const __half* k = K + (size_t) p * HD;
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(qs[lane + 32 * j], __half2float(k[lane + 32 * j]), d);
        d = warp_sum(d) * scale;
        if (lane == 0) s[p] = d;
        mx = fmaxf(mx, d);
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int p = t; p < n; p += 256) {
        const float e = expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < n; ++p) acc = fmaf(s[p], __half2float(V[(size_t) p * HD + t]), acc);
    out[h * HD + t] = acc / sum;
}

// ------------------------------------------------------------------ the indexer (past ITOP positions): score[p] = sum_h relu(q_h . k_p)
// w_h over the 4 heads in order; the attention then sees only the ITOP best positions. q: 4 x 128, w: 4 (already scaled)
__global__ void k_idx_score(const float* __restrict__ q, const float* __restrict__ w, float wscale, const __half* __restrict__ Ki, int n,
                            float* __restrict__ score) {
    __shared__ float qs[IH * ID];
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n) return;
    const __half* k = Ki + (size_t) p * ID;
    float kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kk[j] = __half2float(k[lane + 32 * j]);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d = fmaf(qs[h * ID + lane + 32 * j], kk[j], d);
        d = warp_sum(d);
        s = fmaf(fmaxf(d, 0.f), w[h] * wscale, s);
    }
    if (lane == 0) score[p] = s;
}
__device__ __forceinline__ unsigned fkey(float f) {   // order-preserving: larger float, larger key
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// one block of 1024: flag[p] = 1 for the k largest scores of n (ties: the earlier positions first), else 0
__global__ void k_topk_flags(const float* __restrict__ score, int n, int k, uint8_t* __restrict__ flag) {
    __shared__ float red[32];
    __shared__ unsigned pre;
    if (threadIdx.x == 0) pre = 0;
    __syncthreads();
    for (int b = 31; b >= 0; --b) {   // the largest T with count(key >= T) >= k, bit by bit
        const unsigned cand = pre | (1u << b);
        float cnt = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) cnt += fkey(score[p]) >= cand ? 1.f : 0.f;
        cnt = block_sum(cnt, red);
        if (threadIdx.x == 0 && cnt >= (float) k) pre = cand;
        __syncthreads();
    }
    const unsigned T = pre;
    float gt = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) gt += fkey(score[p]) > T ? 1.f : 0.f;
    int quota = k - (int) block_sum(gt, red);   // how many of the ties (key == T) go in, earliest first
    __shared__ int wcnt[32];
    for (int base = 0; base < n; base += blockDim.x) {
        const int p = base + threadIdx.x;
        const unsigned key = p < n ? fkey(score[p]) : 0u;
        const int tie = p < n && key == T;
        // the ties' rank in this chunk (a block-wide exclusive scan)
        const unsigned m = __ballot_sync(0xffffffffu, tie);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        if (lane == 0) wcnt[w] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
        for (int i = 0; i < 32; ++i) {
            if (i < w) before += wcnt[i];
            total += wcnt[i];
        }
        const int rank = before + __popc(m & ((1u << lane) - 1u));
        if (p < n) flag[p] = key > T || (tie && rank < quota);
        quota -= total;
        __syncthreads();
    }
}
// ------------------------------------------------------------------ 19 Dec night: k_topk_flags's flags with many blocks (the same set:
// the k largest keys, ties at the threshold to the earlier positions). A radix select over the order-preserving key in 3 digits
// (bits 31..21, 20..10, 9..0): each digit's histogram over the keys that match the prefix so far (global atomics), then one block
// picks the digit; then the flags, and (only when the ties at the threshold outnumber the quota) one block ranks the ties as
// k_topk_flags does. TopkSt is zeroed once; k_topk_sel clears the bins it has read.
struct TopkSt {
    unsigned hist[3][2048];
    unsigned pre;      // the threshold's bits found so far
    int krem;          // how many keys >= the current prefix are still to take
    unsigned ties;     // keys equal to the threshold
};
__device__ __forceinline__ int tk_shift(int j) { return j == 0 ? 21 : j == 1 ? 10 : 0; }
__device__ __forceinline__ unsigned tk_bins(int j) { return j == 2 ? 1024u : 2048u; }
__global__ void __launch_bounds__(256) k_topk_hist(const float* __restrict__ score, int n, TopkSt* __restrict__ st, int j) {
    __shared__ unsigned h[2048];
    const unsigned nb = tk_bins(j);
    for (unsigned i = threadIdx.x; i < nb; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const int s = tk_shift(j);
    const unsigned hi = j == 0 ? 0u : (0xffffffffu << (s + (j == 1 ? 11 : 10))), pre = j == 0 ? 0u : st->pre;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const unsigned key = fkey(score[p]);
        if ((key & hi) == pre) atomicAdd(&h[(key >> s) & (nb - 1)], 1u);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < nb; i += blockDim.x)
        if (h[i]) atomicAdd(&st->hist[j][i], h[i]);
}
// one block of 1024: the digit j of the threshold (j == 0 starts from k)
__global__ void __launch_bounds__(1024) k_topk_sel(TopkSt* __restrict__ st, int k, int j) {
    __shared__ unsigned wsum[32];
    const unsigned nb = tk_bins(j);
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int krem = j == 0 ? k : st->krem;
    // bins from the top: thread t takes bins nb-1-2t and nb-2-2t (2048 bins) or nb-1-t (1024)
    const int per = (int) nb / 1024;
    unsigned c[2] = {0u, 0u};
    for (int i = 0; i < per; ++i) {
        unsigned& b = st->hist[j][nb - 1 - (unsigned) (per * t + i)];
        c[i] = b, b = 0;
    }
    unsigned mine = c[0] + c[1];
    unsigned incl = mine;   // inclusive scan over threads in order (the top bins first)
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) wsum[w] = incl;
    __syncthreads();
    unsigned before = 0;
    for (int i = 0; i < w; ++i) before += wsum[i];
    const unsigned excl = before + incl - mine;   // keys in the bins above this thread's
    unsigned run = excl;
    for (int i = 0; i < per; ++i) {
        if (run < (unsigned) krem && run + c[i] >= (unsigned) krem) {   // the k-th largest falls in this bin
            const unsigned d = nb - 1 - (unsigned) (per * t + i);
            st->pre = j == 0 ? d << tk_shift(j) : st->pre | d << tk_shift(j);
            st->krem = krem - (int) run;
            if (j == 2) st->ties = c[i];
        }
        run += c[i];
    }
}
__global__ void __launch_bounds__(256) k_topk_flag2(const float* __restrict__ score, int n, const TopkSt* __restrict__ st,
                                                    uint8_t* __restrict__ flag) {
    const unsigned T = st->pre;
    const bool all_ties = st->ties <= (unsigned) st->krem;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const unsigned key = fkey(score[p]);
        flag[p] = key > T || (key == T && all_ties);
    }
}
// (rare) more ties at the threshold than the quota: the first krem of them by position, as k_topk_flags's loop
__global__ void k_topk_ties(const float* __restrict__ score, int n, const TopkSt* __restrict__ st, uint8_t* __restrict__ flag) {
    if (st->ties <= (unsigned) st->krem) return;
    const unsigned T = st->pre;
    int quota = st->krem;
    __shared__ int wcnt[32];
    for (int base = 0; base < n; base += blockDim.x) {
        const int p = base + threadIdx.x;
        const unsigned key = p < n ? fkey(score[p]) : 0u;
        const int tie = p < n && key == T;
        const unsigned m = __ballot_sync(0xffffffffu, tie);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        if (lane == 0) wcnt[w] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
        for (int i = 0; i < 32; ++i) {
            if (i < w) before += wcnt[i];
            total += wcnt[i];
        }
        const int rank = before + __popc(m & ((1u << lane) - 1u));
        if (tie) flag[p] = rank < quota;
        quota -= total;
        __syncthreads();
    }
}

// the attention over the flagged positions only (flag == nullptr: all of them)
__global__ void __launch_bounds__(256) k_attn_f(const float* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                                                int n, const uint8_t* __restrict__ flag, float* __restrict__ sc, int ctx, float scale,
                                                float* __restrict__ out) {
    __shared__ float qs[HD];
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    qs[t] = q[h * HD + t];
    __syncthreads();
    float* s = sc + (size_t) h * ctx;
    float mx = -INFINITY;
    for (int p = w; p < n; p += 8) {
        if (flag && !flag[p]) {
            if (lane == 0) s[p] = -INFINITY;
            continue;
        }
        const __half* k = K + (size_t) p * HD;
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(qs[lane + 32 * j], __half2float(k[lane + 32 * j]), d);
        d = warp_sum(d) * scale;
        if (lane == 0) s[p] = d;
        mx = fmaxf(mx, d);
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int p = t; p < n; p += 256) {
        const float e = s[p] == -INFINITY ? 0.f : expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    float acc = 0.f;
    for (int p = 0; p < n; ++p) {
        const float e = s[p];
        if (e != 0.f) acc = fmaf(e, __half2float(V[(size_t) p * HD + t]), acc);
    }
    out[h * HD + t] = acc / sum;
}

// ------------------------------------------------------------------ 19 Dec night: k_attn_f's bits in two kernels. k_attn_sc: a warp a key
// for all QHC query heads (the key's row read once), AKB keys a block, each block's largest score a head into pmax[h][block];
// k_attn_v: a block a head, its max over pmax (exact in any order), the exp and their sum as k_attn_f (thread t: p = t, t + 256,
// ..., then block_sum), then the weighted sum of V in ascending positions over the nonzero weights only (k_attn_f skipped the
// zeros: the same chain), their positions listed first and V loaded a batch ahead
constexpr int AKB = 64;
__global__ void __launch_bounds__(256) k_attn_sc(const float* __restrict__ q, const __half* __restrict__ K, int n,
                                                 const uint8_t* __restrict__ flag, float* __restrict__ sc, int ctx, float scale,
                                                 float* __restrict__ pmax) {
    __shared__ float qs[QHC][HD];
    __shared__ float wm[8][QHC];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int i = t; i < QHC * HD; i += 256) qs[i / HD][i % HD] = q[i];
    __syncthreads();
    float mx[QHC];
#pragma unroll
    for (int h = 0; h < QHC; ++h) mx[h] = -INFINITY;
    for (int kk = w; kk < AKB; kk += 8) {
        const int p = blockIdx.x * AKB + kk;
        if (p >= n) break;
        if (flag && !flag[p]) {
            if (lane < QHC) sc[(size_t) lane * ctx + p] = -INFINITY;
            continue;
        }
        const __half* k = K + (size_t) p * HD;
        float kv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = __half2float(k[lane + 32 * j]);
#pragma unroll
        for (int h = 0; h < QHC; ++h) {
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(qs[h][lane + 32 * j], kv[j], d);
            d = warp_sum(d) * scale;
            if (lane == 0) sc[(size_t) h * ctx + p] = d;
            mx[h] = fmaxf(mx[h], d);
        }
    }
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < QHC; ++h) wm[w][h] = mx[h];
    __syncthreads();
    if (t < QHC) {
        float m = wm[0][t];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, wm[i][t]);
        pmax[(size_t) t * gridDim.x + blockIdx.x] = m;
    }
}
__global__ void __launch_bounds__(256) k_attn_v(const __half* __restrict__ V, int n, float* __restrict__ sc, int ctx,
                                                const float* __restrict__ pmax, int nb, float* __restrict__ out) {
    __shared__ float red[32];
    __shared__ int lp[ITOP];
    __shared__ float le[ITOP];
    __shared__ int wcnt[8];
    __shared__ int base_s;
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mx = -INFINITY;
    for (int i = t; i < nb; i += 256) mx = fmaxf(mx, pmax[(size_t) h * nb + i]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    if (t == 0) base_s = 0;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float* s = sc + (size_t) h * ctx;
    float sum = 0.f;
    for (int p = t; p < n; p += 256) {
        const float e = s[p] == -INFINITY ? 0.f : expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    for (int p0 = 0; p0 < n; p0 += 256) {   // the nonzero weights in ascending positions (a thread reads back its own p)
        const int p = p0 + t;
        const float e = p < n ? s[p] : 0.f;
        const unsigned bal = __ballot_sync(0xffffffffu, e != 0.f);
        if (lane == 0) wcnt[w] = __popc(bal);
        __syncthreads();
        int off = base_s;
        for (int i = 0; i < w; ++i) off += wcnt[i];
        off += __popc(bal & ((1u << lane) - 1u));
        if (e != 0.f && off < ITOP) lp[off] = p, le[off] = e;
        __syncthreads();
        if (t == 0) {
            int tot = base_s;
            for (int i = 0; i < 8; ++i) tot += wcnt[i];
            base_s = tot;
        }
        __syncthreads();
    }
    const int L = base_s;
    float acc = 0.f;
    if (L <= ITOP) {
        constexpr int U = 16;
        const __half* vt = V + t;
        float cur[U], nxt[U];
        int i = 0;
        if (L >= U)
#pragma unroll
            for (int u = 0; u < U; ++u) cur[u] = __half2float(vt[(size_t) lp[u] * HD]);
        for (; i + U <= L; i += U) {
            const bool more = i + 2 * U <= L;
            if (more)
#pragma unroll
                for (int u = 0; u < U; ++u) nxt[u] = __half2float(vt[(size_t) lp[i + U + u] * HD]);
#pragma unroll
            for (int u = 0; u < U; ++u) acc = fmaf(le[i + u], cur[u], acc);
            if (more)
#pragma unroll
                for (int u = 0; u < U; ++u) cur[u] = nxt[u];
        }
        for (; i < L; ++i) acc = fmaf(le[i], __half2float(vt[(size_t) lp[i] * HD]), acc);
    } else {   // (more than ITOP nonzero weights cannot happen; k_attn_f's loop all the same)
        for (int p = 0; p < n; ++p) {
            const float e = s[p];
            if (e != 0.f) acc = fmaf(e, __half2float(V[(size_t) p * HD + t]), acc);
        }
    }
    out[h * HD + t] = acc / sum;
}

// ------------------------------------------------------------------ 21 Dec: writing deep in the context. k_attn_v went over every
// position three times in QHC blocks (n / 256 steps with block syncs: ~2.7 ms a layer at 460k); only the indexer's ITOP are used.
// k_flag_cnt + k_flag_list: the flags of k_topk_flag2 / k_topk_ties as the list of their positions in ascending order (nb blocks
// over contiguous segments, a segment's positions after the earlier segments'). The same ITOP positions.
__global__ void __launch_bounds__(256) k_flag_cnt(const uint8_t* __restrict__ flag, int n, int seg, int* __restrict__ cnt) {
    __shared__ int wc[8];
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x;
    int c = 0;
    for (int p = b0 + t; p < b1; p += 256) c += flag[p] ? 1 : 0;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((t & 31) == 0) wc[t >> 5] = c;
    __syncthreads();
    if (t == 0) {
        int s = 0;
        for (int i = 0; i < 8; ++i) s += wc[i];
        cnt[blockIdx.x] = s;
    }
}
__global__ void __launch_bounds__(256) k_flag_list(const uint8_t* __restrict__ flag, int n, int seg, const int* __restrict__ cnt,
                                                   int* __restrict__ list) {
    __shared__ int wc[8];
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x, lane = t & 31, w = t >> 5;
    int off = 0;
    for (int i = 0; i < (int) blockIdx.x; ++i) off += cnt[i];
    for (int q0 = b0; q0 < b1; q0 += 256) {
        const int p = q0 + t;
        const bool f = p < b1 && flag[p];
        const unsigned bal = __ballot_sync(0xffffffffu, f);
        if (lane == 0) wc[w] = __popc(bal);
        __syncthreads();
        int before = off, tot = 0;
        for (int i = 0; i < 8; ++i) {
            if (i < w) before += wc[i];
            tot += wc[i];
        }
        if (f) list[before + __popc(bal & ((1u << lane) - 1u))] = p;
        off += tot;
        __syncthreads();
    }
}
// k_attn_sc's scores of the listed keys only (a warp a key for all QHC heads, its arithmetic): scl[h][i] for list entry i, each
// block's largest a head into pmax[h][block]. grid ITOP / AKL
constexpr int AKL = 16;
__global__ void __launch_bounds__(256) k_attn_scl(const float* __restrict__ q, const __half* __restrict__ K, const int* __restrict__ list,
                                                  float* __restrict__ scl, float scale, float* __restrict__ pmax) {
    __shared__ float qs[QHC][HD];
    __shared__ float wm[8][QHC];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int i = t; i < QHC * HD; i += 256) qs[i / HD][i % HD] = q[i];
    __syncthreads();
    float mx[QHC];
#pragma unroll
    for (int h = 0; h < QHC; ++h) mx[h] = -INFINITY;
    for (int kk = w; kk < AKL; kk += 8) {
        const int i = blockIdx.x * AKL + kk, p = list[i];
        const __half* k = K + (size_t) p * HD;
        float kv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = __half2float(k[lane + 32 * j]);
#pragma unroll
        for (int h = 0; h < QHC; ++h) {
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(qs[h][lane + 32 * j], kv[j], d);
            d = warp_sum(d) * scale;
            if (lane == 0) scl[(size_t) h * ITOP + i] = d;
            mx[h] = fmaxf(mx[h], d);
        }
    }
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < QHC; ++h) wm[w][h] = mx[h];
    __syncthreads();
    if (t < QHC) {
        float m = wm[0][t];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, wm[i][t]);
        pmax[(size_t) t * gridDim.x + blockIdx.x] = m;
    }
}
// k_attn_v's output over the list: a block a head; the max over pmax (exact in any order); e = expf(s - max); thread t's sum over
// the listed positions p with p % 256 == t in ascending order, as k_attn_v's loop over all p (the unlisted ones add +0.f: no change),
// then block_sum; then the nonzero weights in ascending positions and k_attn_v's V sum. grid QHC
__global__ void __launch_bounds__(256) k_attn_vl(const __half* __restrict__ V, const int* __restrict__ list, const float* __restrict__ scl,
                                                 const float* __restrict__ pmax, int nb, float* __restrict__ out) {
    __shared__ float red[32];
    __shared__ int ls[ITOP], lp[ITOP];
    __shared__ float es[ITOP], le[ITOP];
    __shared__ int wcnt[8];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mx = -INFINITY;
    for (int i = t; i < nb; i += 256) mx = fmaxf(mx, pmax[(size_t) h * nb + i]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float* s = scl + (size_t) h * ITOP;
    for (int i = t; i < ITOP; i += 256) {
        const float si = s[i];
        ls[i] = list[i], es[i] = si == -INFINITY ? 0.f : expf(si - mx);
    }
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < ITOP; i += 4) {   // this thread's positions (p % 256 == t) in list order = ascending
        const int4 p4 = *reinterpret_cast<const int4*>(&ls[i]);
        if ((p4.x & 255) == t) sum += es[i];
        if ((p4.y & 255) == t) sum += es[i + 1];
        if ((p4.z & 255) == t) sum += es[i + 2];
        if ((p4.w & 255) == t) sum += es[i + 3];
    }
    sum = block_sum(sum, red);
    int base = 0;
    for (int i0 = 0; i0 < ITOP; i0 += 256) {   // the nonzero weights in list order
        const int i = i0 + t;
        const float e = es[i];
        const unsigned bal = __ballot_sync(0xffffffffu, e != 0.f);
        if (lane == 0) wcnt[w] = __popc(bal);
        __syncthreads();
        int off = base, tot = 0;
        for (int k = 0; k < 8; ++k) {
            if (k < w) off += wcnt[k];
            tot += wcnt[k];
        }
        off += __popc(bal & ((1u << lane) - 1u));
        if (e != 0.f) lp[off] = ls[i], le[off] = e;
        base += tot;
        __syncthreads();
    }
    const int L = base;
    float acc = 0.f;
    constexpr int U = 16;
    const __half* vt = V + t;
    float cur[U], nxt[U];
    int i = 0;
    if (L >= U)
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u] = __half2float(vt[(size_t) lp[u] * HD]);
    for (; i + U <= L; i += U) {
        const bool more = i + 2 * U <= L;
        if (more)
#pragma unroll
            for (int u = 0; u < U; ++u) nxt[u] = __half2float(vt[(size_t) lp[i + U + u] * HD]);
#pragma unroll
        for (int u = 0; u < U; ++u) acc = fmaf(le[i + u], cur[u], acc);
        if (more)
#pragma unroll
            for (int u = 0; u < U; ++u) cur[u] = nxt[u];
    }
    for (; i < L; ++i) acc = fmaf(le[i], __half2float(vt[(size_t) lp[i] * HD]), acc);
    out[h * HD + t] = acc / sum;
}
// k_attn_vl in two kernels (M5N_ATTNL=2): its V sum read the 2,048 listed V rows in each of the QHC blocks, 16 rows in flight a
// thread (~130 us a layer). k_attn_el: a block a head, k_attn_vl's max, weights (written back over scl) and sum (into sums[h]).
// k_attn_vx: a block 32 of the HD dims for all QHC heads (a warp a head, a lane a dim); the listed V rows in tiles of VXT rows
// through shared memory (all threads' loads in flight at once), then each head's sum in list order over its nonzero weights:
// k_attn_vl's fmaf chain for each (head, dim). The same bits. grid QHC; grid HD / 32
__global__ void __launch_bounds__(256) k_attn_el(const int* __restrict__ list, float* __restrict__ scl, const float* __restrict__ pmax, int nb,
                                                 float* __restrict__ sums) {
    __shared__ float red[32];
    __shared__ int ls[ITOP];
    __shared__ float es[ITOP];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mx = -INFINITY;
    for (int i = t; i < nb; i += 256) mx = fmaxf(mx, pmax[(size_t) h * nb + i]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float* s = scl + (size_t) h * ITOP;
    for (int i = t; i < ITOP; i += 256) {
        const float si = s[i];
        const float e = si == -INFINITY ? 0.f : expf(si - mx);
        ls[i] = list[i], es[i] = e, s[i] = e;
    }
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < ITOP; i += 4) {
        const int4 p4 = *reinterpret_cast<const int4*>(&ls[i]);
        if ((p4.x & 255) == t) sum += es[i];
        if ((p4.y & 255) == t) sum += es[i + 1];
        if ((p4.z & 255) == t) sum += es[i + 2];
        if ((p4.w & 255) == t) sum += es[i + 3];
    }
    sum = block_sum(sum, red);
    if (t == 0) sums[h] = sum;
}
constexpr int VXT = 256;
__global__ void __launch_bounds__(256) k_attn_vx(const __half* __restrict__ V, const int* __restrict__ list, const float* __restrict__ es,
                                                 const float* __restrict__ sums, float* __restrict__ out) {
    __shared__ __align__(16) __half vt[VXT][32];
    __shared__ float et[QHC][VXT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, d0 = blockIdx.x * 32;
    float acc = 0.f;
    for (int i0 = 0; i0 < ITOP; i0 += VXT) {
        uint4 u[VXT * 4 / 256];
#pragma unroll
        for (int k = 0; k < VXT * 4 / 256; ++k) {   // row r's 32 dims = 4 x 16 bytes
            const int x = k * 256 + t, r = x >> 2, q = x & 3;
            u[k] = *reinterpret_cast<const uint4*>(V + (size_t) list[i0 + r] * HD + d0 + 8 * q);
        }
        for (int x = t; x < QHC * VXT; x += 256) et[x / VXT][x % VXT] = es[(size_t) (x / VXT) * ITOP + i0 + x % VXT];
#pragma unroll
        for (int k = 0; k < VXT * 4 / 256; ++k) {
            const int x = k * 256 + t, r = x >> 2, q = x & 3;
            *reinterpret_cast<uint4*>(&vt[r][8 * q]) = u[k];
        }
        __syncthreads();
        for (int r = 0; r < VXT; ++r) {
            const float e = et[h][r];
            if (e != 0.f) acc = fmaf(e, __half2float(vt[r][lane]), acc);
        }
        __syncthreads();
    }
    out[h * HD + d0 + lane] = acc / sums[h];
}

// ------------------------------------------------------------------ the router: sigmoid, the pick by sigmoid + bias, the weights
// normalized and scaled; one block of 512. sel/wsel on the card, hsel: the picks in mapped host memory for the host's cache
__global__ void k_router(const float* __restrict__ logit, const float* __restrict__ bias, float scale, int* __restrict__ sel,
                         float* __restrict__ wsel, int* hsel) {
    __shared__ float sv[NE];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[TK];
    __shared__ float pw[TK];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float p = sigm(logit[t]);
    sv[t] = p + bias[t];
    __syncthreads();
    for (int k = 0; k < TK; ++k) {
        float v = sv[t];
        int idx = t;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
        }
        if (lane == 0) bv[w] = v, bi[w] = idx;
        __syncthreads();
        if (t == 0) {
            float bb = bv[0];
            int ii = bi[0];
            for (int i = 1; i < NE / 32; ++i)
                if (bv[i] > bb || (bv[i] == bb && bi[i] < ii)) bb = bv[i], ii = bi[i];
            pick[k] = ii;
            sv[ii] = -INFINITY;
        }
        __syncthreads();
    }
    if (t < TK) pw[t] = sigm(logit[pick[t]]);
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int k = 0; k < TK; ++k) s += pw[k];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < TK; ++k) {
            sel[k] = pick[k];
            wsel[k] = pw[k] / s * scale;
            hsel[k] = pick[k];
        }
        __threadfence_system();
    }
}

// ------------------------------------------------------------------ the experts (MXFP4 halves in VRAM slots)
struct ExpSet {
    const uint8_t* p[TK];                  // each pick's half (slot)
    unsigned long long km = 0x9876543210ull;   // grid row y -> pick (km >> 4y) & 15 (k_exp_up2 / k_exp_down2; all picks in order by default)
    // M5N_DEVCACHE (20 Dec): the slots from the card's own cache (dslot[k]), a pass for the picks whose half was there (pass 0) or
    // copied this layer (pass 1, after k_cache_copy); dslot null: p[] as before
    const uint8_t* pool = nullptr;
    const int* dslot = nullptr;
    const int* dmiss = nullptr;
    int pass = 0;
};
// pick k's pointer without indexing the kernel parameter by a register (that copies all 10 to each thread's stack: 80 B a thread,
// 18 Dec: the expert kernels ran at ~68 GB/s)
__device__ __forceinline__ const uint8_t* pick(const ExpSet& P, int k) {
    const uint8_t* b = P.p[0];
#pragma unroll
    for (int i = 1; i < TK; ++i)
        if (k == i) b = P.p[i];
    return b;
}
__constant__ float kMx[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
// e2m1 nibble -> its value * 2^-14 as f16 bits (exact, also the subnormal 0.5), then f32
__device__ __forceinline__ float nib_f16(uint32_t n) {
    const unsigned short h = (unsigned short) (((n & 7u) << 9) | ((n & 8u) << 12));
    return __half2float(__ushort_as_half(h));
}
// one block of 32 MXFP4 values . x[32]: sum of (value * x) in element order j, j + 16 interleaved as stored, then the scale.
// value = 2 e2m1 * 2^(e - 128) = f16 * 2^(e - 113): the same bits as a 16-entry table (bench/mb_mx.cu v1 == v0), ~13 % faster
__device__ __forceinline__ float mx_dot32(const uint4 q, uint8_t e, const float* __restrict__ x, const float* __restrict__ lut) {
    const uint32_t wv[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t byte = (wv[b] >> (8 * i)) & 0xff;
            const int j = 4 * b + i;
            s = fmaf(nib_f16(byte & 0xf), x[j], s);
            s = fmaf(nib_f16(byte >> 4), x[j + 16], s);
        }
    (void) lut;
    return s * __uint_as_float((uint32_t) (e + 14) << 23);
}
// up: h[k][r] = relu2c(up_k[r] . lat) for the card's 2048 rows of each pick k; a warp a row, lane b < 24 takes block b
__global__ void k_exp_up(ExpSet P, const float* __restrict__ lat, float* __restrict__ h) {
    __shared__ float xs[LAT];
    __shared__ float lut[16];
    for (int i = threadIdx.x; i < LAT; i += blockDim.x) xs[i] = lat[i];
    if (threadIdx.x < 16) lut[threadIdx.x] = kMx[threadIdx.x];
    __syncthreads();
    const int k = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint8_t* base = pick(P, k);
    const uint4* qs = (const uint4*) base + (size_t) r * UPB;
    const uint8_t* sc = base + UP_QS + (size_t) r * UPB;
    float s = 0.f;
    if (lane < UPB) s = mx_dot32(qs[lane], sc[lane], xs + 32 * lane, lut);
    s = warp_sum(s);
    if (lane == 0) h[(size_t) k * FEC + r] = relu2c(s);
}
// down: y[k][r] = wsel[k] * (down_k[r] . h[k]) for the 768 rows; a warp a row, lane takes blocks lane and lane + 32 in order
__global__ void k_exp_down(ExpSet P, const float* __restrict__ h, const float* __restrict__ wsel, float* __restrict__ y) {
    __shared__ float xs[FEC];
    __shared__ float lut[16];
    const int k = blockIdx.y;
    for (int i = threadIdx.x; i < FEC; i += blockDim.x) xs[i] = h[(size_t) k * FEC + i];
    if (threadIdx.x < 16) lut[threadIdx.x] = kMx[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint8_t* base = pick(P, k) + UP_QS + UP_SC;
    const uint4* qs = (const uint4*) base + (size_t) r * DNB;
    const uint8_t* sc = base + DN_QS + (size_t) r * DNB;
    float s = mx_dot32(qs[lane], sc[lane], xs + 32 * lane, lut);
    s += mx_dot32(qs[lane + 32], sc[lane + 32], xs + 32 * (lane + 32), lut);
    s = warp_sum(s);
    if (lane == 0) y[(size_t) k * LAT + r] = s * wsel[k];
}
// the picks' sum in pick order
__global__ void k_exp_sum(const float* __restrict__ y, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= LAT) return;
    float s = y[i];
#pragma unroll
    for (int k = 1; k < TK; ++k) s += y[(size_t) k * LAT + i];
    out[i] = s;
}

// ------------------------------------------------------------------ the exchange between the cards: each card writes its partial
// sum and a counter into page-locked mapped memory; each waits for the other's counter and adds card 0's + card 1's (the same bits
// on both cards). Slots: XR of XN floats a card
constexpr int XR = 4, XN = N;
__global__ void k_put(const float* __restrict__ part, int n, float* slot, volatile unsigned* flag, const unsigned* __restrict__ cnt) {
    const unsigned k = cnt[0];
    float* s = slot + (size_t) (k % XR) * XN;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = k + 1;
}
__global__ void k_get(const float* __restrict__ part, int n, const float* other, volatile unsigned* oflag, unsigned* cnt,
                      float* __restrict__ full, int c) {
    const unsigned k = cnt[0];
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while ((int) (*oflag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {
                printf("m5n: exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const volatile float* o = other + (size_t) (k % XR) * XN;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float mine = part[i], theirs = o[i];
        full[i] = c == 0 ? mine + theirs : theirs + mine;
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}

// ================================================================== phase 2 (19 Dec): the same bits, fewer instructions and launches
// ------------------------------------------------------------------ BF16 matrix x vector, RPW rows a warp (x staged once a block for
// 8 RPW rows instead of 8). A lane's chunks and its 8 products a chunk in k_mv_bf16's order, the same shuffle tree: the same bits.
template <int RPW>
__global__ void __launch_bounds__(256) k_mv2(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x,
                                             float* __restrict__ y, int act, int acc) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc8 = ncols >> 3;
    const uint4* w = (const uint4*) (W + (size_t) r0 * ncols);
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
#pragma unroll 2
    for (int c = lane; c < nc8; c += 32) {
        const float4 xa = ((const float4*) xs)[2 * c], xb = ((const float4*) xs)[2 * c + 1];
        uint4 q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = r0 + r < nrows ? __ldg(w + (size_t) r * nc8 + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float t = s[r];
            t = fmaf(__uint_as_float(q[r].x << 16), xa.x, t);
            t = fmaf(__uint_as_float(q[r].x & 0xffff0000u), xa.y, t);
            t = fmaf(__uint_as_float(q[r].y << 16), xa.z, t);
            t = fmaf(__uint_as_float(q[r].y & 0xffff0000u), xa.w, t);
            t = fmaf(__uint_as_float(q[r].z << 16), xb.x, t);
            t = fmaf(__uint_as_float(q[r].z & 0xffff0000u), xb.y, t);
            t = fmaf(__uint_as_float(q[r].w << 16), xb.z, t);
            t = fmaf(__uint_as_float(q[r].w & 0xffff0000u), xb.w, t);
            s[r] = t;
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) {
            if (act == 1) v = relu2c(v);
            y[r0 + r] = acc ? y[r0 + r] + v : v;
        }
    }
}
// 20 Dec (night): k_mv2's sums (a lane's chunks in order, 8 products a chunk, the same shuffle tree: the same bits) with x read
// through L1 instead of staged in shared memory (no staging and barrier before the first weight load) and the chunk loop
// unrolled UNR deep (more weight loads in flight for short rows)
template <int RPW, int UNR>
__global__ void __launch_bounds__(256) k_mv3(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x,
                                             float* __restrict__ y, int act, int acc) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc8 = ncols >> 3;
    const uint4* w = (const uint4*) (W + (size_t) r0 * ncols);
    const float4* x4 = (const float4*) x;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
#pragma unroll UNR
    for (int c = lane; c < nc8; c += 32) {
        const float4 xa = __ldg(x4 + 2 * c), xb = __ldg(x4 + 2 * c + 1);
        uint4 q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = r0 + r < nrows ? __ldg(w + (size_t) r * nc8 + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float t = s[r];
            t = fmaf(__uint_as_float(q[r].x << 16), xa.x, t);
            t = fmaf(__uint_as_float(q[r].x & 0xffff0000u), xa.y, t);
            t = fmaf(__uint_as_float(q[r].y << 16), xa.z, t);
            t = fmaf(__uint_as_float(q[r].y & 0xffff0000u), xa.w, t);
            t = fmaf(__uint_as_float(q[r].z << 16), xb.x, t);
            t = fmaf(__uint_as_float(q[r].z & 0xffff0000u), xb.y, t);
            t = fmaf(__uint_as_float(q[r].w << 16), xb.z, t);
            t = fmaf(__uint_as_float(q[r].w & 0xffff0000u), xb.w, t);
            s[r] = t;
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) {
            if (act == 1) v = relu2c(v);
            y[r0 + r] = acc ? y[r0 + r] + v : v;
        }
    }
}
// ================================================================== 21 Dec: Q8_0 dense weights (ggml-org's re-upload of 18-19 Dec, #76)
// A Q8_0 matrix on the card: q[rows][cols] int8 and s[rows][cols / 32] f16 scales (ggml's 34-byte blocks split in two arrays, so a
// lane's 16 columns are one 16-byte load). A weight is d * q: exact in f32 (an 11-bit f16 significand times a 7-bit integer), the
// value llama.cpp dequantizes. The Q8_0 order of a dot product (all Q8_0 kernels; bench/mb_q8.cu checks it against a host
// emulation bit for bit): a lane takes chunks of 16 columns c = lane, lane + 32, .. in order, 16 fmaf a chunk in column order, then
// warp_sum's shuffle tree.
// A weight from its byte in one fmaf: byte u = q + 128 (v xor 0x80) put in bits 8..15 of 2^23 gives b = 2^23 + 256 u; with
// e = d / 256 and f = -(2^15 + 128) d (both exact: a power of two, 257 x 2^7 x d), fmaf(b, e, f) = 2^15 d + u d - 2^15 d - 128 d
// = q d before its one rounding, and q d is a float: exact.
__device__ __forceinline__ float q8w(uint32_t v, int k, float e, float f) {
    return fmaf(__int_as_float((int) __byte_perm(v, 0x4B000000u, 0x7504u | ((unsigned) k << 4))), e, f);
}
__device__ __forceinline__ float h16f(const uint16_t* p) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) p))); }
// 16 weights (one uint4 of q + 128 bytes) times x[0..16) onto t in column order
__device__ __forceinline__ float q8dot16(uint4 q, float d, const float4* x4, float t) {
    const float e = d * 0.00390625f, f = d * -32896.f;
    const uint32_t a[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xx = __ldg(x4 + i);
        t = fmaf(q8w(a[i], 0, e, f), xx.x, t);
        t = fmaf(q8w(a[i], 1, e, f), xx.y, t);
        t = fmaf(q8w(a[i], 2, e, f), xx.z, t);
        t = fmaf(q8w(a[i], 3, e, f), xx.w, t);
    }
    return t;
}
// y[r] = W[r] . x (+ y[r] if acc) with Q8_0 rows: RPW rows a warp; a lane's next G chunks of every row loaded before any is used
// (the weight loads in flight together), then summed in chunk order. act 1: relu2c
template <int RPW, int G>
__global__ void __launch_bounds__(256) k_mv3q(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                              const float* __restrict__ x, float* __restrict__ y, int act, int acc) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    const float4* x4 = (const float4*) x;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
    for (int c0 = lane; c0 < nc16; c0 += 32 * G) {
        uint4 q[G][RPW];
        float d[G][RPW];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int c = c0 + 32 * g;
                const bool in = r0 + r < nrows && c < nc16;
                q[g][r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                d[g][r] = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
            }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int c = c0 + 32 * g;
            if (c < nc16) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) s[r] = q8dot16(q[g][r], d[g][r], x4 + 4 * c, s[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) {
            if (act == 1) v = relu2c(v);
            y[r0 + r] = acc ? y[r0 + r] + v : v;
        }
    }
}
// the router's F32 rows stored as BF16 when every value is a BF16 (checked at load): k_mv_f32's order (a lane's chunks of 4), the same bits
__global__ void __launch_bounds__(256) k_mv_bf16x4(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x,
                                                   float* __restrict__ y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint2* w = (const uint2*) (W + (size_t) row * ncols);
    float s = 0.f;
#pragma unroll 4
    for (int c = lane; c < (ncols >> 2); c += 32) {
        const uint2 q = __ldg(w + c);
        const float4 xx = ((const float4*) xs)[c];
        s = fmaf(__uint_as_float(q.x << 16), xx.x, s);
        s = fmaf(__uint_as_float(q.x & 0xffff0000u), xx.y, s);
        s = fmaf(__uint_as_float(q.y << 16), xx.z, s);
        s = fmaf(__uint_as_float(q.y & 0xffff0000u), xx.w, s);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// 20 Dec (night): k_router's picks, order and weights without its 10 block-wide rounds: each warp its own 10 best in order (the
// same comparison: the larger value, then the lower index), then warp 0 merges the 16 x 10 candidates in 10 rounds. The global 10
// best are among the warps' 10 best, so the picks and their order are k_router's; the weights' tail is its code.
// tab (21 Dec night, k_router3): the layer's row of the host's slot table (mapped memory: each expert's VRAM slot or -1); each
// pick's slot and whether it is missing go to dslot / dmiss, so the hits' kernels need no answer from the host
__device__ __forceinline__ void router2_body(const float* __restrict__ logit, const float* __restrict__ bias, float scale,
                                             int* __restrict__ sel, float* __restrict__ wsel, int* hsel, const volatile int* tab,
                                             int* dslot, int* dmiss) {
    constexpr int NW = NE / 32, NC = NW * TK, PL = (NC + 31) / 32;
    __shared__ float cv[NC];
    __shared__ int ci[NC];
    __shared__ int pick[TK];
    __shared__ float pw[TK];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mine = sigm(logit[t]) + bias[t];
    for (int k = 0; k < TK; ++k) {
        float v = mine;
        int idx = t;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
        }
        if (lane == 0) cv[w * TK + k] = v, ci[w * TK + k] = idx;
        if (t == idx) mine = -INFINITY;
    }
    __syncthreads();
    if (w == 0) {
        float a[PL];
        int ai[PL];
#pragma unroll
        for (int j = 0; j < PL; ++j) {
            const int c = lane + 32 * j;
            a[j] = c < NC ? cv[c] : -INFINITY;
            ai[j] = c < NC ? ci[c] : 0x7fffffff;
        }
        for (int k = 0; k < TK; ++k) {
            float v = a[0];
            int idx = ai[0];
#pragma unroll
            for (int j = 1; j < PL; ++j)
                if (a[j] > v || (a[j] == v && ai[j] < idx)) v = a[j], idx = ai[j];
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
                if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
            }
#pragma unroll
            for (int j = 0; j < PL; ++j)
                if (ai[j] == idx) a[j] = -INFINITY, ai[j] = 0x7fffffff;
            if (lane == 0) pick[k] = idx;
        }
    }
    __syncthreads();
    if (t < TK) pw[t] = sigm(logit[pick[t]]);
    if (tab && t < TK) {
        const int sl = tab[pick[t]];
        dslot[t] = sl < 0 ? 0 : sl, dmiss[t] = sl < 0;
    }
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int k = 0; k < TK; ++k) s += pw[k];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < TK; ++k) {
            sel[k] = pick[k];
            wsel[k] = pw[k] / s * scale;
            hsel[k] = pick[k];
        }
        __threadfence_system();
    }
}
__global__ void __launch_bounds__(NE) k_router2(const float* __restrict__ logit, const float* __restrict__ bias, float scale,
                                                int* __restrict__ sel, float* __restrict__ wsel, int* hsel) {
    router2_body(logit, bias, scale, sel, wsel, hsel, nullptr, nullptr, nullptr);
}
__global__ void __launch_bounds__(NE) k_router3(const float* __restrict__ logit, const float* __restrict__ bias, float scale,
                                                int* __restrict__ sel, float* __restrict__ wsel, int* hsel, const volatile int* tab,
                                                int* dslot, int* dmiss) {
    router2_body(logit, bias, scale, sel, wsel, hsel, tab, dslot, dmiss);
}
// k_mv_bf16x4's sums (the same bits) with x through L1 and the loop unrolled 8 deep
__global__ void __launch_bounds__(256) k_mv_bf16x4b(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x,
                                                    float* __restrict__ y) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint2* w = (const uint2*) (W + (size_t) row * ncols);
    const float4* x4 = (const float4*) x;
    float s = 0.f;
#pragma unroll 8
    for (int c = lane; c < (ncols >> 2); c += 32) {
        const uint2 q = __ldg(w + c);
        const float4 xx = __ldg(x4 + c);
        s = fmaf(__uint_as_float(q.x << 16), xx.x, s);
        s = fmaf(__uint_as_float(q.x & 0xffff0000u), xx.y, s);
        s = fmaf(__uint_as_float(q.y << 16), xx.z, s);
        s = fmaf(__uint_as_float(q.y & 0xffff0000u), xx.w, s);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// ------------------------------------------------------------------ the experts, x in registers (lane b keeps x[32 b .. 32 b + 31] for
// all its RPW rows: no shared memory, no bank conflicts) and two ways to turn a nibble into a float:
//   DEC 0: the f16 bits (nib_f16, as phase 1);
//   DEC 1: the f32 bits straight away: magnitude bits at 22..24 (f32 exponent 0..3, mantissa msb: e2m1 * 2^-126, 0.5 a denormal),
//          the sign at 31; x scaled by 2^100 once. Every product is the phase-1 product times 2^-12 (a power of two, far from
//          underflow and overflow), so every sum is too and the block scale 2^(e - 101) gives the same bits. No conversion instruction.
// A lane's chain (j = 0..15: low nibble x[j], high nibble x[j + 16]) and the warp's shuffle tree as phase 1: the same bits.
template <int P>   // the nibble at bit P of w -> f32 bits (DEC 1)
__device__ __forceinline__ float nib_f32(uint32_t w) {
    const uint32_t mag = P <= 22 ? (w << (22 - P)) & 0x01C00000u : (w >> (P - 22)) & 0x01C00000u;
    const uint32_t sgn = P <= 28 ? (w << (28 - P)) & 0x80000000u : (w >> (P - 28)) & 0x80000000u;
    return __uint_as_float(mag | sgn);
}
// 21 Dec night: shifts run at half rate on Pascal and nib_f32 needs two a nibble. Moving all signs of a word next to where their
// magnitudes need them first (one shift, two bit selects) leaves about one shift a nibble (DEC 2: the f32 bits of DEC 1; the bits around
// them are masked last). bench/mb_up.cu, 10 picks at 125 W: UP 42.8 -> 36.9 us, DOWN 42.6 -> 33.8 (4 rows a warp), the same bits
__device__ __forceinline__ uint32_t bsel(uint32_t m, uint32_t a, uint32_t b) { return (a & m) | (b & ~m); }
__device__ __forceinline__ void nib8_f32(uint32_t w, float (&v)[8]) {
    constexpr uint32_t KM = 0x81C00000u;
    const uint32_t t = w << 6, a = bsel(0x22002200u, t, w), b = bsel(0x00220000u, t, w);
    v[0] = __uint_as_float((a << 22) & KM), v[1] = __uint_as_float((a << 18) & KM);
    v[2] = __uint_as_float((b << 14) & KM), v[3] = __uint_as_float((b << 10) & KM);
    v[4] = __uint_as_float((a << 6) & KM), v[5] = __uint_as_float((a << 2) & KM);
    v[6] = __uint_as_float((uint32_t) ((int) (w << 4) >> 6) & KM), v[7] = __uint_as_float((uint32_t) ((int) w >> 6) & KM);
}
template <int DEC>
__device__ __forceinline__ float mx_dot_reg(const uint4 q, uint32_t e, const float (&x)[32]) {
    const uint32_t wv[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t w = wv[b];
        if (DEC == 2) {
            float v[8];
            nib8_f32(w, v);
#pragma unroll
            for (int i = 0; i < 4; ++i) s = fmaf(v[2 * i], x[4 * b + i], s), s = fmaf(v[2 * i + 1], x[4 * b + i + 16], s);
        } else if (DEC == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (w >> (8 * i)) & 0xff;
                s = fmaf(nib_f16(byte & 0xf), x[4 * b + i], s);
                s = fmaf(nib_f16(byte >> 4), x[4 * b + i + 16], s);
            }
        } else {
            s = fmaf(nib_f32<0>(w), x[4 * b + 0], s);
            s = fmaf(nib_f32<4>(w), x[4 * b + 16], s);
            s = fmaf(nib_f32<8>(w), x[4 * b + 1], s);
            s = fmaf(nib_f32<12>(w), x[4 * b + 17], s);
            s = fmaf(nib_f32<16>(w), x[4 * b + 2], s);
            s = fmaf(nib_f32<20>(w), x[4 * b + 18], s);
            s = fmaf(nib_f32<24>(w), x[4 * b + 3], s);
            s = fmaf(nib_f32<28>(w), x[4 * b + 19], s);
        }
    }
    return DEC == 0 ? s * __uint_as_float((e + 14u) << 23) : s * __uint_as_float((e + 26u) << 23);
}
template <int DEC>
__device__ __forceinline__ void load_x32(float (&x)[32], const float* __restrict__ p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = __ldg((const float4*) p + i);
        x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
    }
    if (DEC == 1 || DEC == 2)
#pragma unroll
        for (int i = 0; i < 32; ++i) x[i] *= 0x1p100f;
}
// up: grid (FEC / (8 RPW), TK) x 256; a warp the rows [RPW w, RPW w + RPW) of pick blockIdx.y; lanes 0..23 a block each
template <int DEC, int RPW>
__global__ void __launch_bounds__(256) k_exp_up2(ExpSet P, const float* __restrict__ lat, float* __restrict__ h) {
    const int k = (int) ((P.km >> (4 * blockIdx.y)) & 15ull), lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const bool on = lane < UPB;
    const int b = on ? lane : 0;
    if (P.dslot && P.dmiss[k] != P.pass) return;
    const uint8_t* base = P.dslot ? P.pool + (size_t) P.dslot[k] * HALF_EXP : pick(P, k);
    float x[32];
    load_x32<DEC>(x, lat + 32 * b);
    const uint4* qs = (const uint4*) base + (size_t) r0 * UPB + b;
    const uint8_t* sc = base + UP_QS + (size_t) r0 * UPB + b;
#pragma unroll
    for (int g = 0; g < RPW; g += 4) {
        uint4 q[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = on ? __ldg(qs + (size_t) (g + j) * UPB) : make_uint4(0, 0, 0, 0);
            e[j] = on ? __ldg(sc + (size_t) (g + j) * UPB) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = on ? mx_dot_reg<DEC>(q[j], e[j], x) : 0.f;
            s = warp_sum(s);
            if (lane == 0) h[(size_t) k * FEC + r0 + g + j] = relu2c(s);
        }
    }
}
// down: grid (LAT / (8 RPW), TK) x 256; lane l the blocks l and l + 32 (64 values of x in registers)
template <int DEC, int RPW>
__global__ void __launch_bounds__(256) k_exp_down2(ExpSet P, const float* __restrict__ h, const float* __restrict__ wsel, float* __restrict__ y) {
    const int k = (int) ((P.km >> (4 * blockIdx.y)) & 15ull), lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (P.dslot && P.dmiss[k] != P.pass) return;
    const uint8_t* base = (P.dslot ? P.pool + (size_t) P.dslot[k] * HALF_EXP : pick(P, k)) + UP_QS + UP_SC;
    float xa[32], xb[32];
    load_x32<DEC>(xa, h + (size_t) k * FEC + 32 * lane);
    load_x32<DEC>(xb, h + (size_t) k * FEC + 32 * (lane + 32));
    const float wk = wsel[k];
    const uint4* qs = (const uint4*) base + (size_t) r0 * DNB + lane;
    const uint8_t* sc = base + DN_QS + (size_t) r0 * DNB + lane;
#pragma unroll
    for (int g = 0; g < RPW; g += 2) {
        uint4 q[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            q[2 * j] = __ldg(qs + (size_t) (g + j) * DNB);
            q[2 * j + 1] = __ldg(qs + (size_t) (g + j) * DNB + 32);
            e[2 * j] = __ldg(sc + (size_t) (g + j) * DNB);
            e[2 * j + 1] = __ldg(sc + (size_t) (g + j) * DNB + 32);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = mx_dot_reg<DEC>(q[2 * j], e[2 * j], xa);
            s += mx_dot_reg<DEC>(q[2 * j + 1], e[2 * j + 1], xb);
            s = warp_sum(s);
            if (lane == 0) y[(size_t) k * LAT + r0 + g + j] = s * wk;
        }
    }
}

// ------------------------------------------------------------------ 22 Dec evening (M5N_DNCOL): the experts' DOWN stored by columns, the same bytes: [2048 columns][768 rows]
// nibbles (row r: byte r / 2, even rows low), then [64 blocks][768 rows] E8M0 bytes. relu^2 leaves ~86 % of the hidden units at 0, and a
// written token now fetches and multiplies only the columns of the others. The sums are k_exp_down2's: its lane l chains the blocks l
// and l + 32 and a shuffle tree adds the lanes; here a half warp (16 lanes x 8 rows) takes the blocks of the lanes l = u and u + 16, each
// block's units in the chain's order (0, 16, 1, 17, ...; a unit at 0 adds nothing), and a thread a row adds the 16 parts in the
// tree's order: the same bits. bench/mb_dnc.cu, 10 picks at 125 W, 14 % of the units on: 33.6 -> 17 us
constexpr int DNW = LAT / 8;   // a column's 32-bit words
// M picks of one expert (hk: their hidden units), the rows [128 g, 128 g + 128); res: row 128 g + tid of each pick (tid < 128)
template <int M>
__device__ __forceinline__ void dnc_core(const uint8_t* base, const float* const (&hk)[M], int g, float (*__restrict__ ps)[16][128], float (&res)[M]) {
    const int tid = threadIdx.x, lane = tid & 31, u = tid >> 4, p = tid & 15, hs = lane & 16;
    const uint8_t* cs = base + DN_QS + (size_t) g * 128 + p * 8;
    const uint32_t* cq = (const uint32_t*) (base + (size_t) g * 64) + p;
    float x0[M][4], x1[M][4];
    uint2 e[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = u + 16 * (i >> 1) + 32 * (i & 1);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float* hb = hk[m] + 32 * b + 16 * (p & 1) + (p >> 1);   // the chain's units p and p + 16
            x0[m][i] = __ldg(hb) * 0x1p100f, x1[m][i] = __ldg(hb + 8) * 0x1p100f;
        }
        e[i] = __ldg((const uint2*) (cs + (size_t) b * LAT));
    }
    float t[M][2][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = u + 16 * (i >> 1) + 32 * (i & 1);
        bool o0 = false, o1 = false;
#pragma unroll
        for (int m = 0; m < M; ++m) o0 |= x0[m][i] != 0.f, o1 |= x1[m][i] != 0.f;
        const uint32_t b0 = __ballot_sync(0xffffffffu, o0), b1 = __ballot_sync(0xffffffffu, o1);
        const uint32_t mlo = (b0 & 0xffffu) | (b1 << 16), mhi = (b0 >> 16) | (b1 & 0xffff0000u);
        uint32_t left = hs ? mhi : mlo;
        const int c0 = __popc(mlo), c1 = __popc(mhi), nm = c0 > c1 ? c0 : c1;   // rounds: the fuller half's units
        float s[M][8] = {};
        for (int n = 0; n < nm; ++n) {
            const int f = __ffs(left), c = f ? f - 1 : 0;
            left &= left - 1;
            const uint32_t q = __ldg(cq + (size_t) (32 * b + (c >> 1) + 16 * (c & 1)) * DNW);
            float x[M], v[8];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                x[m] = __shfl_sync(0xffffffffu, c & 16 ? x1[m][i] : x0[m][i], hs + (c & 15));
                if (!f) x[m] = 0.f;
            }
            nib8_f32(q, v);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) s[m][r] = fmaf(v[r], x[m], s[m][r]);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sc = __uint_as_float(((((r < 4 ? e[i].x : e[i].y) >> (8 * (r & 3))) & 0xff) + 26u) << 23);
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (i & 1) t[m][i >> 1][r] += s[m][r] * sc; else t[m][i >> 1][r] = s[m][r] * sc;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r) ps[m][u][p * 8 + r] = t[m][0][r] + t[m][1][r];
    __syncthreads();
    if (tid >= 128) return;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a[2];
#pragma unroll
        for (int o = 0; o < 2; ++o)
            a[o] = ((ps[m][o][tid] + ps[m][8 + o][tid]) + (ps[m][4 + o][tid] + ps[m][12 + o][tid])) + ((ps[m][2 + o][tid] + ps[m][10 + o][tid]) + (ps[m][6 + o][tid] + ps[m][14 + o][tid]));
        res[m] = a[0] + a[1];
    }
}
// one token's picks: grid (LAT / 128, picks) x 256
__global__ void __launch_bounds__(256, 3) k_exp_dnc(ExpSet P, const float* __restrict__ h, const float* __restrict__ wsel, float* __restrict__ y) {
    __shared__ float ps[1][16][128];
    const int k = (int) ((P.km >> (4 * blockIdx.y)) & 15ull), g = blockIdx.x;
    if (P.dslot && P.dmiss[k] != P.pass) return;
    const uint8_t* base = (P.dslot ? P.pool + (size_t) P.dslot[k] * HALF_EXP : pick(P, k)) + UP_QS + UP_SC;
    const float* hk[1] = {h + (size_t) k * FEC};
    float r[1];
    dnc_core<1>(base, hk, g, ps, r);
    if (threadIdx.x < 128) y[(size_t) k * LAT + 128 * g + threadIdx.x] = r[0] * wsel[k];
}

// ------------------------------------------------------------------ M5N_DEVCACHE (20 Dec): the experts' VRAM cache decided on the card,
// without the host between a MoE block's router and its experts. The same policy on both cards (the same picks, one block, a fixed
// order): a pick whose half is in a slot is a hit; a missing one takes the coldest slot (the oldest last use) that holds none of this
// layer's picks, coldest first in pick order; every pick's slot becomes the most recent in pick order. k_cache_copy then copies the
// missing halves from the page-locked RAM (read through the mapping) while the hits compute. The host's Lru is the same cache when
// a chunk or a window runs: the state goes to the card before the one-token path and back before the host decides again.
struct DCache {
    int* slot_of = nullptr;     // [(moe layers + 1) x NE] the key's slot, -1: not in VRAM
    int* owner = nullptr;       // [slots] the slot's key, -1: empty
    unsigned* ts = nullptr;     // [slots] the slot's last use (larger: more recent)
    unsigned* clock = nullptr;  // [1]
    int* dslot = nullptr;       // [TK] this layer's picks' slots
    int* dmiss = nullptr;       // [TK] 1: copied in this layer
    int* cp = nullptr;          // [1 + 2 TK] the copies: their number, then (slot, key) pairs
    unsigned long long* stat = nullptr;   // [2] hits, misses
    int slots = 0, nkeys = 0;
};
__global__ void __launch_bounds__(256) k_cache_pick(DCache D, const int* __restrict__ sel, int mi) {
    __shared__ int key[TK], slot[TK], vic[TK];
    __shared__ unsigned long long red[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    if (t < TK) {
        key[t] = mi * NE + sel[t];
        slot[t] = D.slot_of[key[t]];
    }
    __syncthreads();
    int nm = 0;
#pragma unroll
    for (int k = 0; k < TK; ++k) nm += slot[k] < 0;
    for (int r = 0; r < nm; ++r) {   // the r-th coldest slot no pick of this layer holds
        unsigned long long best = ~0ull;
        for (int s = t; s < D.slots; s += blockDim.x) {
            bool skip = false;
#pragma unroll
            for (int k = 0; k < TK; ++k) skip |= slot[k] == s;
            for (int j = 0; j < r; ++j) skip |= vic[j] == s;
            if (!skip) best = min(best, ((unsigned long long) D.ts[s] << 32) | (unsigned) s);
        }
        for (int o = 16; o; o >>= 1) best = min(best, (unsigned long long) __shfl_xor_sync(0xffffffffu, best, o));
        if (lane == 0) red[w] = best;
        __syncthreads();
        if (t == 0) {
            unsigned long long b = red[0];
            for (int i = 1; i < (int) (blockDim.x >> 5); ++i) b = min(b, red[i]);
            vic[r] = (int) (b & 0xffffffffull);
        }
        __syncthreads();
    }
    if (t == 0) {
        unsigned clk = *D.clock;
        int r = 0, ncp = 0;
        for (int k = 0; k < TK; ++k) {
            int s = slot[k], miss = 0;
            if (s < 0) {
                s = vic[r++], miss = 1;
                const int old = D.owner[s];
                if (old >= 0) D.slot_of[old] = -1;
                D.owner[s] = key[k];
                D.slot_of[key[k]] = s;
                D.cp[1 + 2 * ncp] = s, D.cp[2 + 2 * ncp] = key[k], ++ncp;
            }
            D.ts[s] = ++clk;
            D.dslot[k] = s, D.dmiss[k] = miss;
        }
        D.cp[0] = ncp;
        *D.clock = clk;
        D.stat[0] += (unsigned long long) (TK - ncp), D.stat[1] += (unsigned long long) ncp;
    }
}
// the missing halves from the page-locked RAM (hexp: the device's view of the mapping) into their slots, 16 bytes a load
__global__ void __launch_bounds__(256) k_cache_copy(DCache D, const uint8_t* __restrict__ hexp, uint8_t* __restrict__ pool) {
    const int n = D.cp[0];
    if (n == 0) return;
    constexpr size_t W = HALF_EXP / 16;
    const size_t total = (size_t) n * W, step = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += 4 * step) {
        uint4 v[4];
        size_t at[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            at[u] = i + (size_t) u * step;
            if (at[u] < total) {
                const int j = (int) (at[u] / W);
                v[u] = *((const uint4*) (hexp + (size_t) D.cp[2 + 2 * j] * HALF_EXP) + at[u] % W);
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (at[u] < total) {
                const int j = (int) (at[u] / W);
                *((uint4*) (pool + (size_t) D.cp[1 + 2 * j] * HALF_EXP) + at[u] % W) = v[u];
            }
    }
}

// ------------------------------------------------------------------ the exchange in 8-byte words (q4e's k_w_xchg8): (count + 1) << 32 |
// the float's bits, so a word carries its own "ready" and there is no flag, no fence, no second launch. send: the other card's inbox
// (in its memory with P2P, else in mapped host memory); recv: this card's. Card 0's + card 1's on both cards (the same bits).
constexpr int XR8 = 4;
constexpr int TWMAX = 4;              // the most tokens a window (verify windows, phase 4)
constexpr int XS = TWMAX * N;          // an 8-byte exchange slot: a window's rows
struct Xch {
    unsigned long long* send;
    const unsigned long long* recv;
    unsigned* cnt;
    unsigned *send4 = nullptr, *recv4 = nullptr;   // 27 Dec night: slots of 4-byte words for k_join2 (P2P only; empty: X4_NONE)
};
__device__ __forceinline__ float x_wait(const volatile unsigned long long* o, int i, unsigned k) {
    unsigned long long w = o[i];
    if ((unsigned) (w >> 32) != k + 1) {
        const long long t0 = clock64();
        do {
            w = o[i];
            if (clock64() - t0 > 30000000000LL) {
                printf("m5n: exchange %u waits too long\n", k);
                __trap();
            }
        } while ((unsigned) (w >> 32) != k + 1);
    }
    return __uint_as_float((unsigned) w);
}
struct HcRd {   // an HC read: y = rms(sum_s w[s] streams[s]) * nw
    const float* w = nullptr;
    const float* nw = nullptr;
    float* y = nullptr;
};
// v[j] (column t + 1024 j, the 3 streams' values in sv) -> r.y, as k_hc_read with 1024 threads makes it
__device__ __forceinline__ void hc_read3(const HcRd& r, const float (&sv)[3][HCS], float eps, float* red) {
    const float w0 = r.w[0], w1 = r.w[1], w2 = r.w[2];
    float v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v[j] = fmaf(w2, sv[j][2], fmaf(w1, sv[j][1], w0 * sv[j][0]));
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        r.y[i] = v[j] * sc * r.nw[i];
    }
}
// the exchange of a mixer's or an FFN's partials, the HC write and the next HC reads (r2.y may be nullptr) in one block of 1024
// (k_put + k_get + k_hc_write + k_hc_read [+ k_hc_read]: the same bits)
__global__ void __launch_bounds__(1024) k_join(const float* __restrict__ part, Xch X, int c, float* __restrict__ st, const float* __restrict__ mix,
                                               const float* __restrict__ hw, HcRd r1, HcRd r2, float eps) {
    __shared__ float red[32];
    const unsigned k = X.cnt[0];
    const int t = threadIdx.x;
    unsigned long long* s = X.send + (size_t) (k % XR8) * XS;
    float mine[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = t + 1024 * j;
        mine[j] = part[i];
        s[i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine[j]);
    }
    const volatile unsigned long long* o = X.recv + (size_t) (k % XR8) * XS;
    float sv[3][HCS];
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2], m10 = mix[3], m11 = mix[4], m12 = mix[5], m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float h0 = hw[0], h1 = hw[1], h2 = hw[2];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = t + 1024 * j;
        const float theirs = x_wait(o, i, k);
        const float full = c == 0 ? mine[j] + theirs : theirs + mine[j];
        const float a = st[i], b = st[N + i], cc = st[2 * N + i];
        sv[j][0] = fmaf(h0, full, fmaf(m02, cc, fmaf(m01, b, m00 * a)));
        sv[j][1] = fmaf(h1, full, fmaf(m12, cc, fmaf(m11, b, m10 * a)));
        sv[j][2] = fmaf(h2, full, fmaf(m22, cc, fmaf(m21, b, m20 * a)));
        st[i] = sv[j][0], st[N + i] = sv[j][1], st[2 * N + i] = sv[j][2];
    }
    if (r1.y) hc_read3(r1, sv, eps, red);
    if (r2.y) hc_read3(r2, sv, eps, red);
    __syncthreads();
    if (t == 0) X.cnt[0] = k + 1;
}
// k_join and k_join_w (T tokens, a block each) once more, the same bits (27 Dec night, bench/mb_join.cu): one SM does a token's whole join, and
// there each load waited for the one before it (the count, the partials, then a word of the other card and three stream values, three
// times). Now they go out together, the streams' loads behind the send, and the HC constants come as arguments (18 loads a thread less).
// W4: 4-byte words, half the bytes over the bus: a slot holds X4_NONE until the other card's float arrives, and the reader puts it back.
// (No arithmetic gives that NaN. A slot is written again four exchanges later: the other card gets there only after a word this card
// sent once this kernel had ended.) The last block to have read the count moves it on: no k_cnt_inc
constexpr unsigned X4_NONE = 0x7fc5a5a5u;
struct JoinC {
    float m[9], h[3], w1[3], w2[3];   // mix, write, the two reads
};
template <int W4>
__device__ __forceinline__ void x_send(const Xch& X, unsigned k, int i, float v) {
    if (W4) X.send4[(size_t) (k % XR8) * XS + i] = __float_as_uint(v);
    else X.send[(size_t) (k % XR8) * XS + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(v);
}
template <int W4, int M>
__device__ __forceinline__ void x_get(const Xch& X, unsigned k, const int (&i)[M], float (&v)[M]) {
    const volatile unsigned long long* o = X.recv + (size_t) (k % XR8) * XS;
    volatile unsigned* o4 = X.recv4 + (size_t) (k % XR8) * XS;
    long long t0 = 0;
    for (;;) {
        bool in = true;
        if (W4) {
            unsigned w[M];
#pragma unroll
            for (int j = 0; j < M; ++j) w[j] = o4[i[j]];
#pragma unroll
            for (int j = 0; j < M; ++j) in = in && w[j] != X4_NONE, v[j] = __uint_as_float(w[j]);
        } else {
            unsigned long long w[M];
#pragma unroll
            for (int j = 0; j < M; ++j) w[j] = o[i[j]];
#pragma unroll
            for (int j = 0; j < M; ++j) in = in && (unsigned) (w[j] >> 32) == k + 1, v[j] = __uint_as_float((unsigned) w[j]);
        }
        if (in) break;
        if (!t0) t0 = clock64();
        else if (clock64() - t0 > 30000000000LL) {
            printf("m5n: exchange %u waits too long\n", k);
            __trap();
        }
    }
    if (W4)
#pragma unroll
        for (int j = 0; j < M; ++j) o4[i[j]] = X4_NONE;
}
__device__ __forceinline__ void x_next(const Xch& X, unsigned k) {   // one thread a block, behind a barrier: every thread of the block has its k
    if (gridDim.x == 1) X.cnt[0] = k + 1;
    else if (atomicAdd(X.cnt + 1, 1u) == gridDim.x - 1) X.cnt[1] = 0, X.cnt[0] = k + 1;
}
template <int W4>
__global__ void __launch_bounds__(1024) k_join2(const float* __restrict__ part, Xch X, int c, float* __restrict__ st0, const JoinC q, const float* __restrict__ nw1,
                                                float* __restrict__ y1, const float* __restrict__ nw2, float* __restrict__ y2, float eps, const float* __restrict__ part2 = nullptr) {
    __shared__ float red[32];
    const int t = threadIdx.x, r = blockIdx.x * N, i[3] = {r + t, r + t + 1024, r + t + 2048};
    float* st = st0 + (size_t) blockIdx.x * (HCS - 1) * N;   // (stream s of token b at st0[(3 b + s) N])
    float mine[3], a[3], b[3], cc[3], n1[3], n2[3], theirs[3];
    const unsigned k = X.cnt[0];
#pragma unroll
    for (int j = 0; j < 3; ++j) mine[j] = part[i[j]];
    if (part2) {   // M5N_LATX: the routed experts' part from a buffer of its own (k_mvTp's own last addition)
        float p[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) p[j] = part2[i[j]];
#pragma unroll
        for (int j = 0; j < 3; ++j) mine[j] += p[j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) x_send<W4>(X, k, i[j], mine[j]);
#pragma unroll
    for (int j = 0; j < 3; ++j) a[j] = st[i[j]], b[j] = st[N + i[j]], cc[j] = st[2 * N + i[j]], n1[j] = nw1[t + 1024 * j];
    if (y2)
#pragma unroll
        for (int j = 0; j < 3; ++j) n2[j] = nw2[t + 1024 * j];
    x_get<W4>(X, k, i, theirs);
    float sv[3][HCS];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float full = c == 0 ? mine[j] + theirs[j] : theirs[j] + mine[j];
        sv[j][0] = fmaf(q.h[0], full, fmaf(q.m[2], cc[j], fmaf(q.m[1], b[j], q.m[0] * a[j])));
        sv[j][1] = fmaf(q.h[1], full, fmaf(q.m[5], cc[j], fmaf(q.m[4], b[j], q.m[3] * a[j])));
        sv[j][2] = fmaf(q.h[2], full, fmaf(q.m[8], cc[j], fmaf(q.m[7], b[j], q.m[6] * a[j])));
        st[i[j]] = sv[j][0], st[N + i[j]] = sv[j][1], st[2 * N + i[j]] = sv[j][2];
    }
    float v1[3], v2[3], s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) v1[j] = fmaf(q.w1[2], sv[j][2], fmaf(q.w1[1], sv[j][1], q.w1[0] * sv[j][0])), s1 = fmaf(v1[j], v1[j], s1);
    const float r1 = rsqrtf(block_sum(s1, red) / N + eps);
    if (t == 0) x_next(X, k);
#pragma unroll
    for (int j = 0; j < 3; ++j) y1[i[j]] = v1[j] * r1 * n1[j];
    if (y2) {
#pragma unroll
        for (int j = 0; j < 3; ++j) v2[j] = fmaf(q.w2[2], sv[j][2], fmaf(q.w2[1], sv[j][1], q.w2[0] * sv[j][0])), s2 = fmaf(v2[j], v2[j], s2);
        const float r2 = rsqrtf(block_sum(s2, red) / N + eps);
#pragma unroll
        for (int j = 0; j < 3; ++j) y2[i[j]] = v2[j] * r2 * n2[j];
    }
}
// the token's start: streams = the embedding three times, then the first HC read (one block of 1024)
__global__ void __launch_bounds__(1024) k_start(const float* __restrict__ emb, float* __restrict__ st, HcRd r1, float eps) {
    __shared__ float red[32];
    float sv[3][HCS];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        const float e = emb[i];
        st[i] = e, st[N + i] = e, st[2 * N + i] = e;
        sv[j][0] = sv[j][1] = sv[j][2] = e;
    }
    hc_read3(r1, sv, eps, red);
}
// the experts' sum in pick order (k_exp_sum), the latent's exchange and its RMS norm (k_rms with 768 threads) in one block of 768
__global__ void __launch_bounds__(768) k_join_lat(const float* __restrict__ y, Xch X, int c, const float* __restrict__ rn, float* __restrict__ latn,
                                                  float eps) {
    __shared__ float red[32];
    const unsigned k = X.cnt[0];
    const int t = threadIdx.x;
    float mine = y[t];
#pragma unroll
    for (int p = 1; p < TK; ++p) mine += y[(size_t) p * LAT + t];
    X.send[(size_t) (k % XR8) * XS + t] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine);
    const float theirs = x_wait(X.recv + (size_t) (k % XR8) * XS, t, k);
    const float full = c == 0 ? mine + theirs : theirs + mine;
    const float sc = rsqrtf(block_sum(fmaf(full, full, 0.f), red) / LAT + eps);
    latn[t] = full * sc * rn[t];
    __syncthreads();
    if (t == 0) X.cnt[0] = k + 1;
}
// k_join_lat and k_join_lat_w the same way
template <int W4>
__global__ void __launch_bounds__(768) k_join_lat2(const float* __restrict__ y, Xch X, int c, const float* __restrict__ rn, float* __restrict__ latn,
                                                   float eps) {
    __shared__ float red[32];
    const int t = threadIdx.x, i[1] = {(int) blockIdx.x * N + t};
    const unsigned k = X.cnt[0];
    const float* yt = y + (size_t) blockIdx.x * TK * LAT;
    float v[TK], theirs[1];
#pragma unroll
    for (int p = 0; p < TK; ++p) v[p] = yt[(size_t) p * LAT + t];
    const float n = rn[t];
    float mine = v[0];
#pragma unroll
    for (int p = 1; p < TK; ++p) mine += v[p];
    x_send<W4>(X, k, i[0], mine);
    x_get<W4>(X, k, i, theirs);
    const float full = c == 0 ? mine + theirs[0] : theirs[0] + mine;
    const float sc = rsqrtf(block_sum(fmaf(full, full, 0.f), red) / LAT + eps);
    if (t == 0) x_next(X, k);
    latn[(size_t) blockIdx.x * LAT + t] = full * sc * n;
}
// the GDP conv (k_gdp_conv) and the l2 norm of the q and k rows (k_l2n128) in one launch: a warp a row of 128 channels (66 rows:
// q 12, k 36, v 18 unnormalized); lane l the channels l + 32 j as k_l2n128 reads them: the same bits
__global__ void __launch_bounds__(256) k_gdp_conv_l2n(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ cst,
                                                       float* __restrict__ y, float eps) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= GCH_C / 128) return;
    float v[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ch = r * 128 + lane + 32 * j;
        const float* wc = w + 4 * ch;
        float* s = cst + 3 * ch;
        const float s0 = s[0], s1 = s[1], s2 = s[2], xi = x[ch];
        float a = s0 * wc[0];
        a = fmaf(s1, wc[1], a);
        a = fmaf(s2, wc[2], a);
        a = fmaf(xi, wc[3], a);
        s[0] = s1, s[1] = s2, s[2] = xi;
        v[j] = silu(a);
        ss = fmaf(v[j], v[j], ss);
    }
    if (r < GHC + GR * GHC) {
        const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sc;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) y[r * 128 + lane + 32 * j] = v[j];
}

// the largest of n logits (one block of 1024): value and index (base + i) as two floats (the index's bits)
__global__ void k_argmax(const float* __restrict__ l, int n, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (l[i] > v) v = l[i], idx = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) bv[w] = v, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (bv[i] > v || (bv[i] == v && bi[i] < idx)) v = bv[i], idx = bi[i];
        out[0] = v;
        out[1] = __int_as_float(base + idx);
    }
}
// k_argmax in two steps (19 Dec night; the same result: the largest value, the lowest index among equal ones): AMB blocks of
// 256 a slice each, then one warp over their AMB answers
constexpr int AMB = 64;
__global__ void __launch_bounds__(256) k_argmax_p(const float* __restrict__ l, int n, float* __restrict__ part) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int per = (n + AMB - 1) / AMB, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    float v = -INFINITY;
    int idx = i0;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x)
        if (l[i] > v) v = l[i], idx = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) bv[w] = v, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (bv[i] > v || (bv[i] == v && bi[i] < idx)) v = bv[i], idx = bi[i];
        part[2 * blockIdx.x] = v;
        part[2 * blockIdx.x + 1] = __int_as_float(idx);
    }
}
__global__ void k_argmax_f(const float* __restrict__ part, int base, float* __restrict__ out) {
    const int lane = threadIdx.x;
    float v = part[2 * lane];
    int idx = __float_as_int(part[2 * lane + 1]);
    for (int j = lane + 32; j < AMB; j += 32) {
        const float v2 = part[2 * j];
        const int i2 = __float_as_int(part[2 * j + 1]);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    if (lane == 0) out[0] = v, out[1] = __int_as_float(base + idx);
}


// ================================================================== 21 Dec: a sampled pick's candidates on the card (q4e_serve's
// Picker::pick(e, ..)): a logits row's k highest in the picker's order (value descending, the lower id first on equal values) as
// 64-bit keys (the value's bits made ordered) << 32 | ~id. A block sorts 2048 keys descending (bitonic) and keeps its first k;
// levels of blocks until one is left. Every key is exact (the value comes back bit for bit), so the host's merge of both cards'
// lists is the row's own top k
__device__ __forceinline__ uint32_t ord_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// x (n floats, ids base + i) or kin (n keys); out: k keys a block (descending)
__global__ void __launch_bounds__(1024) k_top_keys(const float* __restrict__ x, const unsigned long long* __restrict__ kin, int n,
                                                   int base, int k, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[2048];
    const int b0 = blockIdx.x * 2048;
    for (int j = threadIdx.x; j < 2048; j += 1024) {
        const int i = b0 + j;
        unsigned long long key = 0ull;
        if (i < n) key = x ? ((unsigned long long) ord_key(x[i]) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : kin[i];
        s[j] = key;
    }
    __syncthreads();
    for (int size = 2; size <= 2048; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    for (int j = threadIdx.x; j < k; j += 1024) kout[(size_t) blockIdx.x * k + j] = s[j];
}
// ... of T rows at once (28 Dec; blockIdx.y): row r's floats at x + r * ld or its keys at kin + r * ld; its lists at kout + r * (blocks a row) * k
__global__ void __launch_bounds__(1024) k_top_keys_T(const float* __restrict__ x, const unsigned long long* __restrict__ kin, int ld, int n,
                                                     int base, int k, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[2048];
    const int b0 = blockIdx.x * 2048;
    const size_t r0 = (size_t) blockIdx.y * ld;
    for (int j = threadIdx.x; j < 2048; j += 1024) {
        const int i = b0 + j;
        unsigned long long key = 0ull;
        if (i < n) key = x ? ((unsigned long long) ord_key(x[r0 + i]) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : kin[r0 + i];
        s[j] = key;
    }
    __syncthreads();
    for (int size = 2; size <= 2048; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    for (int j = threadIdx.x; j < k; j += 1024) kout[((size_t) blockIdx.y * gridDim.x + blockIdx.x) * k + j] = s[j];
}
// out[i] = x[ids[i] - base] for the ids in [base, base + n), others untouched
__global__ void k_gather_row(const float* __restrict__ x, int base, int n, const int* __restrict__ ids, int m, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && ids[i] >= base && ids[i] < base + n) out[i] = x[ids[i] - base];
}

}  // namespace m5n
