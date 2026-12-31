// hy41_kern.cuh (24 Dec 2026): the kernels of the writing path of engine-hy41 (Hy4.1 flash on two Tesla P100): windows of T = 1 .. TW tokens.
// The model's math follows engine-hy4 (checked against llama.cpp's graph of Hy4 flash). Sums in FP32 in a fixed order; the experts' products
// run in FP16 pairs, their block sums in FP32.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "hy41_shapes.h"
#include "hy41_stamp.cuh"
// Whoever waits for a word in the card's memory rests between two looks. Many warps that ask without a pause keep a slice of the memory busy, and everything else that
// has to pass there waits behind them: with 400 of them a copy from RAM took 1300 us instead of 155 (bench/mb_poll.cu)
#ifdef HY41_BACK_VAR
__constant__ int g_back = 300;
#define HY41_REST g_back
#else
#ifndef HY41_REST
#define HY41_REST 300                  // cycles
#endif
#endif
__device__ __forceinline__ void breathe() { for (const unsigned c = (unsigned) clock(); (unsigned) clock() - c < (unsigned) HY41_REST;) {} }

// Explicit guard for the Quadro P5000 (sm_61) paths added for that card only. The default (0) keeps the P100 (sm_60) kernels.
#ifndef HY41_P5000
#define HY41_P5000 0
#endif

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {   // red: shared [32]
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        s = warp_sum(s);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float s = red[0];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf2f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ __half2 as_h2(uint32_t u) { return *(__half2*) &u; }
__device__ __forceinline__ uint32_t h2_bits(__half2 h) { return *(uint32_t*) &h; }
#if HY41_P5000
__device__ __forceinline__ float2 h2f(uint32_t u) { return __half22float2(as_h2(u)); }
// P5000 (GP104): HFMA2 runs at 1/64 of f32, so the remaining FP16-pair arithmetic is done in f32 and rounded back.
__device__ __forceinline__ __half2 p5_hfma2(__half2 a, __half2 b, __half2 c) {
    const float2 x = __half22float2(a), y = __half22float2(b), z = __half22float2(c);
    return __floats2half2_rn(fmaf(x.x, y.x, z.x), fmaf(x.y, y.y, z.y));
}
__device__ __forceinline__ __half2 p5_hmul2(__half2 a, __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x * y.x, x.y * y.y);
}
__device__ __forceinline__ __half2 p5_hadd2(__half2 a, __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x + y.x, x.y + y.y);
}
__device__ __forceinline__ __half p5_hadd(__half a, __half b) { return __float2half_rn(__half2float(a) + __half2float(b)); }
__device__ __forceinline__ float nibf(int q) { return (float) (q - 8); }
__device__ __forceinline__ float word_dot_f(uint32_t w, const uint4 x, float a) {
    const float2 x0 = h2f(x.x), x1 = h2f(x.y), x2 = h2f(x.z), x3 = h2f(x.w);
    a = fmaf(nibf(w & 15), x0.x, a);
    a = fmaf(nibf((w >> 16) & 15), x0.y, a);
    a = fmaf(nibf((w >> 4) & 15), x1.x, a);
    a = fmaf(nibf((w >> 20) & 15), x1.y, a);
    a = fmaf(nibf((w >> 8) & 15), x2.x, a);
    a = fmaf(nibf((w >> 24) & 15), x2.y, a);
    a = fmaf(nibf((w >> 12) & 15), x3.x, a);
    return fmaf(nibf((w >> 28) & 15), x3.y, a);
}
__device__ __forceinline__ float word_dot_f2(uint32_t w, const float* x) {
    float a = fmaf(nibf(w & 15), x[0], 0.f);
    a = fmaf(nibf((w >> 16) & 15), x[1], a);
    a = fmaf(nibf((w >> 4) & 15), x[2], a);
    a = fmaf(nibf((w >> 20) & 15), x[3], a);
    a = fmaf(nibf((w >> 8) & 15), x[4], a);
    a = fmaf(nibf((w >> 24) & 15), x[5], a);
    a = fmaf(nibf((w >> 12) & 15), x[6], a);
    return fmaf(nibf((w >> 28) & 15), x[7], a);
}
#else
#define p5_hfma2 __hfma2
#define p5_hmul2 __hmul2
#define p5_hadd2 __hadd2
#define p5_hadd __hadd
#endif

// ------------------------------------------------------------------ matrix x vectors, several matrices a launch
// y[t][r] = W[r] . x[t] (+ y): FP16 rows with a power of two a row (from BF16: the row's largest weight goes to 0.5 .. 1, and what falls under FP16's
// smallest step is 2^-25 of it), or FP8 (E4M3) rows with a BF16 scale a 128 x 128 block. Row group r / rg reads its input xg floats
// further on (one value matrix a head). A block takes rows of one matrix
constexpr int MVJ = 6;
enum { W_F16 = 0, W_E4M3 = 1, W_P12 = 2 };   // (W_P12: hy41_p12.cuh)
struct MvD {
    const void* w;
    const uint16_t* sc;   // E4M3's
    const float* rs;      // FP16's
    const float* x;
    float* y;
    int rows, cols, ldx, ldy, rg, xg, type, add;
    const float* gate;    // y *= sigmoid(gate), laid out as y
    float nrm;            // E4M3's: a power of two that brings the largest weight below 1
};
struct MvG {
    MvD d[MVJ];
    int end[MVJ], n;
};
// an E4M3 byte (at bit 8 p of w) as FP32 bits: its value * 2^-120, subnormals included
template <int P> __device__ __forceinline__ float e4(uint32_t w) {
    const uint32_t m = P == 3 ? w >> 4 : w << (20 - 8 * P), s = P == 3 ? w : w << (24 - 8 * P);
    return __uint_as_float((m & 0x07F00000u) | (s & 0x80000000u));
}
__device__ __forceinline__ float dot4_e4(uint32_t w, float4 x, float t) {
    t = fmaf(e4<0>(w), x.x, t);
    t = fmaf(e4<1>(w), x.y, t);
    t = fmaf(e4<2>(w), x.z, t);
    return fmaf(e4<3>(w), x.w, t);
}
__device__ __forceinline__ float4 up100(float4 x) { return make_float4(x.x * 0x1p100f, x.y * 0x1p100f, x.z * 0x1p100f, x.w * 0x1p100f); }
template <int RPW, bool E8> __device__ __forceinline__ void mv1_rows(const MvD& M, int r0) {   // r0: the warp's first row
    const int lane = threadIdx.x & 31;
    if (r0 >= M.rows) return;
    const float4* x4 = (const float4*) (M.x + (size_t) (r0 / M.rg) * M.xg);
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
    if (!E8) {
        const int nc = M.cols >> 3;
        const uint4* w = (const uint4*) M.w + (size_t) r0 * nc;
#pragma unroll 6
        for (int c = lane; c < nc; c += 32) {
            const float4 xa = __ldg(x4 + 2 * c), xb = __ldg(x4 + 2 * c + 1);
            uint4 q[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nc + c);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                float t = s[r];
                const float2 a = __half22float2(as_h2(q[r].x)), b = __half22float2(as_h2(q[r].y)), e = __half22float2(as_h2(q[r].z)), f = __half22float2(as_h2(q[r].w));
                t = fmaf(a.y, xa.y, fmaf(a.x, xa.x, t));
                t = fmaf(b.y, xa.w, fmaf(b.x, xa.z, t));
                t = fmaf(e.y, xb.y, fmaf(e.x, xb.x, t));
                t = fmaf(f.y, xb.w, fmaf(f.x, xb.z, t));
                s[r] = t;
            }
        }
    } else {
        const int nc = M.cols >> 4;
        const uint4* w = (const uint4*) M.w + (size_t) r0 * nc;
        const uint16_t* sc = M.sc + (size_t) (r0 >> 7) * (M.cols >> 7);
#pragma unroll 4
        for (int c = lane; c < nc; c += 32) {
            const float4 x0 = up100(__ldg(x4 + 4 * c)), x1 = up100(__ldg(x4 + 4 * c + 1)), x2 = up100(__ldg(x4 + 4 * c + 2)), x3 = up100(__ldg(x4 + 4 * c + 3));
            const float k = bf2f(__ldg(sc + (c >> 3))) * 0x1p20f;
            uint4 q[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nc + c);
#pragma unroll
            for (int r = 0; r < RPW; ++r) s[r] = fmaf(k, dot4_e4(q[r].w, x3, dot4_e4(q[r].z, x2, dot4_e4(q[r].y, x1, dot4_e4(q[r].x, x0, 0.f)))), s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]) * (E8 ? 1.f : M.rs[r0 + r]);
        if (lane == 0 && M.gate) v *= sigm(M.gate[r0 + r]);
        if (lane == 0) M.y[r0 + r] = M.add ? M.y[r0 + r] + v : v;
    }
}
inline constexpr int mv1_per(int type) { return type == W_E4M3 ? 32 : 16; }   // rows a block
__global__ void __launch_bounds__(256) k_mv1(const MvG G) {   // one token: x through L1; four FP8 rows a warp or two FP16 ones (P100: 25 and 21 % faster than the other)
    int j = 0;
    while (j + 1 < G.n && (int) blockIdx.x >= G.end[j]) ++j;
    const MvD M = G.d[j];
    const int b = (int) blockIdx.x - (j ? G.end[j - 1] : 0);
    if (M.type == W_E4M3) mv1_rows<4, true>(M, (b * 8 + (threadIdx.x >> 5)) * 4);
    else mv1_rows<2, false>(M, (b * 8 + (threadIdx.x >> 5)) * 2);
}


// ------------------------------------------------------------------ iHC: a layer reads its 4 streams through sigmoid mixes of the whole residual
constexpr int HCB = DR / 256;
struct HcW { const float *fn, *scale, *base; };
__global__ void __launch_bounds__(256) k_hc_mix(const float* R, const float* fn, int nmix, float* part) {
    __shared__ float red[8][9];
    const int t = blockIdx.x, b = blockIdx.y, i = b * 256 + threadIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float r = R[(size_t) t * DR + i];
    float v[9];
    v[0] = r * r;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[1 + j] = j < nmix ? fn[(size_t) j * DR + i] * r : 0.0f;
#pragma unroll
    for (int j = 0; j < 9; ++j) v[j] = warp_sum(v[j]);
    if (l == 0)
#pragma unroll
        for (int j = 0; j < 9; ++j) red[w][j] = v[j];
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const float s = warp_sum(threadIdx.x < 8 ? red[threadIdx.x][j] : 0.0f);
            if (threadIdx.x == 0) part[(t * HCB + b) * 9 + j] = s;
        }
    }
}
// the mixes' sums, x = sum_c pre_c R_c, xn = x / rms(x) * w; post for the write (nmix = 2 HC) or none (the head). gx: x with
// another norm's weights gw (0: none)
template <int NB = HCB> __global__ void __launch_bounds__(256) k_hc_fin(const float* R, const float* part, HcW h, int nmix, float* post, const float* w, float* xn, const float* gw, float* gx) {
    __shared__ float tot[9], pre[HC], red[32];
    const int t = blockIdx.x;
    if (threadIdx.x <= nmix) {
        float s = 0;
        for (int b = 0; b < NB; ++b) s += part[(t * HCB + b) * 9 + threadIdx.x];   // (NB 1: k_hc_mix8's)
        tot[threadIdx.x] = s;
    }
    __syncthreads();
    const float k = rsqrtf(tot[0] / DR + EPS);
    if (threadIdx.x < HC) {
        pre[threadIdx.x] = sigm(tot[1 + threadIdx.x] * k * h.scale[0] + h.base[threadIdx.x]) + HC_EPS;
        if (nmix == 2 * HC) post[t * HC + threadIdx.x] = sigm(tot[1 + HC + threadIdx.x] * k * h.scale[1] + h.base[HC + threadIdx.x]) * HC_MAG + HC_EPS;
    }
    __syncthreads();
    float v[N / 256], ss = 0;
#pragma unroll
    for (int j = 0; j < N / 256; ++j) {
        const int i = threadIdx.x + 256 * j;
        float a = 0;
#pragma unroll
        for (int c = 0; c < HC; ++c) a += pre[c] * R[(size_t) t * DR + c * N + i];
        v[j] = a, ss += a * a;
    }
    const float kk = rsqrtf(block_sum(ss, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < N / 256; ++j) {
        const int i = threadIdx.x + 256 * j;
        xn[(size_t) t * N + i] = v[j] * kk * w[i];
        if (gx) gx[(size_t) t * N + i] = v[j] * kk * gw[i];
    }
}

// ------------------------------------------------------------------ the exchange: card c's partial sums, 8-byte words (a float and the number of
// the exchange) stored straight into the other card's inbox; each card adds card 0's + card 1's: the same bits on both
constexpr int XR = 4, XS = TW * N;
struct Xch {
    unsigned long long* send;
    const unsigned long long* recv;
};
#ifdef HY41_WHO   // (tests: which wait never ends: line, block, thread, a word, into mapped memory, and then the trap)
__device__ unsigned* g_who;
__device__ __forceinline__ void who(long long t0, unsigned line, unsigned word) {
    if (clock64() - t0 < 1500000000LL) return;
    if (atomicAdd(g_who, 1u) < 60) { const unsigned n = atomicAdd(g_who + 1, 4u); if (n < 240) { volatile unsigned* o = g_who + 4 + n; o[0] = line, o[1] = blockIdx.x, o[2] = threadIdx.x, o[3] = word; } }
    __threadfence_system();
    const long long t1 = clock64();
    while (clock64() - t1 < 1500000000LL) {}
    __trap();
}
#endif
// A warp leaves a waiting loop as one. (On Pascal lanes that left such a loop one by one were not always together again behind it: some passed the next shuffles and the next meeting of the
// block without the others, and put a word back to NONE that the others still waited for. All 32 lanes have to be there)
__device__ __forceinline__ bool all_here(bool c) { return __all_sync(0xffffffffu, c); }
template <bool WARP = false> __device__ __forceinline__ float x_wait(const volatile unsigned long long* o, int i, unsigned k) {
    unsigned long long w = o[i];
    if (WARP) {
        for (const long long t0 = clock64(); !all_here((unsigned) (w >> 32) == k); w = o[i]) { if (clock64() - t0 > 60000000000LL) __trap(); breathe(); }
        return __uint_as_float((unsigned) w);
    }
    if ((unsigned) (w >> 32) != k) {
        const long long t0 = clock64();
        do {
            breathe();
            w = o[i];
#ifdef HY41_WHO
            who(t0, 1, (unsigned) (w >> 32) - k);
#endif
            if (clock64() - t0 > 60000000000LL) __trap();
        } while ((unsigned) (w >> 32) != k);
    }
    return __uint_as_float((unsigned) w);
}
__global__ void __launch_bounds__(1024) k_send(const float* part, const float* add, Xch X, unsigned k) {   // two halves on one card (tests): the words before k_join, which then never waits
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < N; i += 1024) {
        const float v = part[(size_t) t * N + i] + (add ? add[(size_t) t * N + i] : 0.f);
        X.send[(size_t) (k % XR) * XS + (size_t) t * N + i] = ((unsigned long long) k << 32) | __float_as_uint(v);
    }
}
__global__ void k_probe(unsigned long long* p, int n, unsigned long long s) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = s + (unsigned long long) i * 2654435761ull;
}
// full = both cards' part (+ add); full / rms(full) * w goes into the streams: R_c += post_c * it. One block of 1024 a token
__global__ void __launch_bounds__(1024) k_join(const float* __restrict__ part, const float* __restrict__ add, Xch X, unsigned k, int c, const float* __restrict__ w,
                                               float* __restrict__ R, const float* __restrict__ post, float* dump) {
    __shared__ float red[32];
    const int t = blockIdx.x, th = threadIdx.x;
    const size_t at = (size_t) (k % XR) * XS + (size_t) t * N;
    float v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = th + 1024 * j;
        v[j] = part[(size_t) t * N + i] + (add ? add[(size_t) t * N + i] : 0.f);
        X.send[at + i] = ((unsigned long long) k << 32) | __float_as_uint(v[j]);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float o = x_wait(X.recv + at, th + 1024 * j, k);
        v[j] = c == 0 ? v[j] + o : o + v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float s = rsqrtf(block_sum(ss, red) / N + EPS);
    const float p0 = post[t * HC], p1 = post[t * HC + 1], p2 = post[t * HC + 2], p3 = post[t * HC + 3];
    float* r = R + (size_t) t * DR;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = th + 1024 * j;
        const float a = v[j] * s * w[i];
        if (dump) dump[(size_t) t * N + i] = a;
        r[i] += p0 * a, r[N + i] += p1 * a, r[2 * N + i] += p2 * a, r[3 * N + i] += p3 * a;
    }
}

// ------------------------------------------------------------------ attention (MLA over the latent rows, heads split between the cards)
// Where a token turns to. Text: its place in the conversation. With pictures (hy41_vit.cuh) a table gives every place three positions, T, H and W, and the pairs
// take them in turns (the model's interleaved M-RoPE, sections 12 / 10 / 10); bit 30 of T: a picture's place, which gets no Engram part
__constant__ const int* c_rp = nullptr;
constexpr int RP_PIC = 1 << 30;
__device__ __forceinline__ float rope_at(int p, int i) {
    const int* r = c_rp;
    return (float) (r ? r[3 * (size_t) p + (i < 30 ? i % 3 : 0)] & ~RP_PIC : p);
}
__device__ __forceinline__ bool pic_at(int p) { return c_rp && (c_rp[3 * (size_t) p] & RP_PIC); }
__device__ __forceinline__ void rope_pair(float& a, float& b, float pos, int i, float base) {   // pairs (2i, 2i + 1) of 64
    float s, c;
    sincosf(pos * powf(base, -2.0f * i / ROT), &s, &c);
    const float x = a, y = b;
    a = x * c - y * s, b = x * s + y * c;
}
// A window's cosines and sines, once for all its layers (k_start): [RP_N][TW][ROT / 2]. 0: the window layers', 1: the sparse layers', 2: theirs at the first
// position of a token's group of the indexer
constexpr int RP_N = 3;
__device__ __forceinline__ void rope_row(float2* rope, int t, int what, int i, int p, float base) {   // (the numbers rope_pair turns with)
    float s, c;
    sincosf(rope_at(what == 2 ? p / KPOOL * KPOOL : p, i) * powf(base, -2.0f * i / ROT), &s, &c);
    rope[(size_t) (what * TW + t) * (ROT / 2) + i] = make_float2(c, s);
}
__device__ __forceinline__ void rope_by(float& a, float& b, float2 cs) {
    const float x = a, y = b;
    a = x * cs.x - y * cs.y, b = x * cs.y + y * cs.x;
}
// block (t, 0): the query latent / its rms * w, in place; (t, 1): the K/V row [rms(c) w (512) | k_pe roped (64)] into the cache; (t, 2): the
// indexer's key / rms * w
__global__ void __launch_bounds__(256) k_mla_prep(float* qr, const float* qw, const float* kvr, const float* kw, __half* cache, int ring, float* ik, const float* ikw,
                                                  const int* pos, float base) {
    __shared__ float red[32];
    const int t = blockIdx.x, what = blockIdx.y, th = threadIdx.x;
    float ss = 0;
    if (what == 0) {
        float* r = qr + (size_t) t * QLR;
        for (int i = th; i < QLR; i += 256) ss += r[i] * r[i];
        const float k = rsqrtf(block_sum(ss, red) / QLR + EPS);
        for (int i = th; i < QLR; i += 256) r[i] *= k * qw[i];
    } else if (what == 1) {
        const float* r = kvr + (size_t) t * KROW;
        __half* o = cache + (size_t) (ring ? pos[t] % ring : pos[t]) * KROW;
        for (int i = th; i < KVL; i += 256) ss += r[i] * r[i];
        const float k = rsqrtf(block_sum(ss, red) / KVL + EPS);
        for (int i = th; i < KVL; i += 256) o[i] = __float2half(r[i] * k * kw[i]);
        if (th < ROT / 2) {
            float a = r[KVL + 2 * th], b = r[KVL + 2 * th + 1];
            rope_pair(a, b, rope_at(pos[t], th), th, base);
            o[KVL + 2 * th] = __float2half(a), o[KVL + 2 * th + 1] = __float2half(b);
        }
    } else {
        float* r = ik + (size_t) t * IXD;
        if (th < IXD) ss = r[th] * r[th];
        const float k = rsqrtf(block_sum(ss, red) / IXD + EPS);
        if (th < IXD) r[th] *= k * ikw[th];
    }
}
// Every head of a card reads the same latent rows, so a block takes a range of one token's positions for 8 heads: MSUB rows at a time go
// through shared memory, a warp a head keeps its query in registers, scores them and folds them into a running max, sum and output (an online
// softmax). k_mla_comb adds the ranges with the head's sink. Positions: the pools of sel[t] (nsel[t] positions, list_at) or, when nsel[t] < 0, all up to its own
constexpr int MHG = 8, MLA_PART = 8192, MSUB = 16;
// the k-th position of a selection: the four of each picked group, then the token's own group
__device__ __forceinline__ int list_at(const int* grp, int p, int k) { return k < TOPPOOL * KPOOL ? grp[k >> 2] * KPOOL + (k & 3) : p / KPOOL * KPOOL + k - TOPPOOL * KPOOL; }
__global__ void __launch_bounds__(256) k_mla_part(const float* qa, const float* qs, float base, const __half* cache, const int* pos, int window, const int* sel, const int* nsel, int H, int per,
                                                  int dp, float* opart, float* mlpart) {   // dp >= 0: drafts behind position dp - 1, whose choice sel is; then the block up to their own
    constexpr int RV = KROW / 8, NU = (MSUB * RV + 255) / 256;
    constexpr float scale = 1.f / 16.f;   // 1 / sqrt(256)
    __shared__ __align__(16) __half rows[MSUB][KROW];
    const int rg = blockIdx.x, nr = gridDim.x, t = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int h = blockIdx.y * MHG + w, p = pos[t];
    int n, lo = 0;
    const bool dr = dp >= 0, list = nsel && nsel[dr ? 0 : t] >= 0;
    const int nh = list && dr ? nsel[0] : 0;
    if (list) n = dr ? nh + p - dp + 1 : nsel[t];
    else {
        lo = window ? max(0, p - SWA + 1) : 0;
        n = p - lo + 1;
    }
    float2 q[KROW / 64];   // [ q_nope . K_b (512) | q_pe roped (64) ]
#pragma unroll
    for (int k = 0; k < KVL / 64; ++k) {
        const float2 v = *(const float2*) &qa[((size_t) t * H + h) * KVL + 64 * k + 2 * l];
        q[k] = make_float2(v.x * scale, v.y * scale);
    }
    {
        float2 v = *(const float2*) &qs[((size_t) t * H + h) * HD + NOPE + 2 * l];
        rope_pair(v.x, v.y, rope_at(p, l), l, base);
        q[KVL / 64] = make_float2(v.x * scale, v.y * scale);
    }
    float m = -INFINITY, s = 0;
    float2 o[KVL / 64];
#pragma unroll
    for (int k = 0; k < KVL / 64; ++k) o[k] = make_float2(0.0f, 0.0f);
    const int j0 = rg * per * MSUB, j1 = min(n, j0 + per * MSUB);
    for (int c0 = j0; c0 < j1; c0 += MSUB) {
        const int cnt = min(MSUB, j1 - c0), tot = cnt * RV;
        int4 buf[NU];
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = threadIdx.x + 256 * u;
            if (i < tot) {
                const int j = i / RV, k = i - j * RV;
                const int pp = !list ? lo + c0 + j : !dr ? list_at(sel + (size_t) t * TOPPOOL, p, c0 + j) : c0 + j < nh ? list_at(sel, dp - 1, c0 + j) : dp + c0 + j - nh;
                buf[u] = __ldg((const int4*) (cache + (size_t) (window ? pp % RING : pp) * KROW) + k);
            }
        }
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int i = threadIdx.x + 256 * u;
            if (i < tot) ((int4*) &rows[0][0])[i] = buf[u];
        }
        __syncthreads();
        float mine = -INFINITY;   // lane j's score: position c0 + j
        for (int j = 0; j < cnt; j += 2) {
            const int j2 = min(j + 1, cnt - 1);
            float a0 = 0, a1 = 0;
#pragma unroll
            for (int k = 0; k < KROW / 64; ++k) {
                const float2 r0 = __half22float2(*(const __half2*) &rows[j][64 * k + 2 * l]), r1 = __half22float2(*(const __half2*) &rows[j2][64 * k + 2 * l]);
                a0 += q[k].x * r0.x + q[k].y * r0.y, a1 += q[k].x * r1.x + q[k].y * r1.y;
            }
            a0 = warp_sum(a0), a1 = warp_sum(a1);
            if (l == j) mine = a0;
            if (l == j + 1 && j + 1 < cnt) mine = a1;
        }
        float cm = mine;
        for (int k = 16; k; k >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, k));
        const float nm = fmaxf(m, cm), al = __expf(m - nm);
        const float e = l < cnt ? __expf(mine - nm) : 0.0f;
        s = s * al + warp_sum(e);
#pragma unroll
        for (int k = 0; k < KVL / 64; ++k) o[k].x *= al, o[k].y *= al;
        for (int j = 0; j < cnt; ++j) {
            const float pj = __shfl_sync(0xffffffffu, e, j);
#pragma unroll
            for (int k = 0; k < KVL / 64; ++k) {
                const float2 r = __half22float2(*(const __half2*) &rows[j][64 * k + 2 * l]);
                o[k].x += pj * r.x, o[k].y += pj * r.y;
            }
        }
        m = nm;
    }
    const size_t th = ((size_t) t * H + h) * nr + rg;
#pragma unroll
    for (int k = 0; k < KVL / 64; ++k) *(float2*) &opart[th * KVL + 64 * k + 2 * l] = o[k];
    if (l == 0) mlpart[th * 2] = m, mlpart[th * 2 + 1] = s;
}
__global__ void k_mla_comb(const float* opart, const float* mlpart, const float* sinks, int nr, float* o, int H) {   // grid (H, T, 4) x 128
    const int h = blockIdx.x, t = blockIdx.y, i = blockIdx.z * blockDim.x + threadIdx.x;
    const size_t th = ((size_t) t * H + h) * nr;
    float M = sinks[h];
    for (int r = 0; r < nr; ++r) M = fmaxf(M, mlpart[(th + r) * 2]);
    float den = __expf(sinks[h] - M), a = 0;
    for (int r = 0; r < nr; ++r) {
        const float mr = mlpart[(th + r) * 2];
        if (mr > -INFINITY) {
            const float f = __expf(mr - M);
            den += mlpart[(th + r) * 2 + 1] * f, a += opart[(th + r) * KVL + i] * f;
        }
    }
    o[((size_t) t * H + h) * KVL + i] = a / den;
}
__global__ void k_sigmul(float* a, const float* g, int n) {   // a *= sigmoid(g), rows of n; grid (n / 256, T)
    const size_t k = (size_t) blockIdx.y * n + blockIdx.x * 256 + threadIdx.x;
    a[k] *= sigm(g[k]);
}

// ------------------------------------------------------------------ the indexer of the sparse layers: keys pooled four positions at a time
struct IxW { const float *cv, *cg, *ape, *nrm; };   // value and gate [128][128], [4][128], [128]
// token t's value and gate rows into the ring; the groups its window completes are pooled: softmax over the four gates (+ ape) a channel, rms * w,
// rope of the last 64 at the group's first position. One block a window (tokens in order)
// (rope: the window's table 2)
__global__ void __launch_bounds__(128) k_idx_put(const float* ik, IxW W, const int* pos, int T, const float2* rope, float* ivg, __half* pooled) {
    STAMP0(4);
    __shared__ float red[32], v[IXD], x[IXD];
    const int i = threadIdx.x;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int p = pos[t];
        x[i] = ik[(size_t) t * IXD + i];
        __syncthreads();
        float a = 0, b = 0;
#pragma unroll 4
        for (int j = 0; j < IXD; ++j) a = fmaf(W.cv[i * IXD + j], x[j], a), b = fmaf(W.cg[i * IXD + j], x[j], b);
        ivg[(size_t) (p % IVR) * 2 * IXD + i] = a, ivg[(size_t) (p % IVR) * 2 * IXD + IXD + i] = b;
        __syncthreads();
        if (p % KPOOL != KPOOL - 1) continue;
        const int g = p / KPOOL;
        float lg[KPOOL], mx = -INFINITY, s = 0, y = 0;
#pragma unroll
        for (int m = 0; m < KPOOL; ++m) lg[m] = ivg[(size_t) ((g * KPOOL + m) % IVR) * 2 * IXD + IXD + i] + W.ape[m * IXD + i], mx = fmaxf(mx, lg[m]);
#pragma unroll
        for (int m = 0; m < KPOOL; ++m) {
            const float e = __expf(lg[m] - mx);
            s += e, y += e * ivg[(size_t) ((g * KPOOL + m) % IVR) * 2 * IXD + i];
        }
        y /= s;
        v[i] = y * rsqrtf(block_sum(y * y, red) / IXD + EPS) * W.nrm[i];
        __syncthreads();
        if (i < ROT / 2) rope_by(v[IXD - ROT + 2 * i], v[IXD - ROT + 2 * i + 1], rope[t * (ROT / 2) + i]);
        __syncthreads();
        pooled[(size_t) g * IXD + i] = __float2half(v[i]);
        __syncthreads();
    }
}
// scores of the complete groups before each token's own: sum_h w_h relu(q_h . pooled_g) / sqrt(16 * 128). Grid (ng / 8, T): a warp a group
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ iq, const float* __restrict__ iw, const __half* __restrict__ pooled, const int* __restrict__ pos,
                                                   int ng, const float2* __restrict__ rope, float* __restrict__ acc) {   // rope: the window's table 1
    __shared__ float q[IXH][IXD];
    STAMP0(5);
    const int t = blockIdx.y, g = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
#pragma unroll 1
    for (int i = threadIdx.x; i < IXH * IXD; i += 256) q[i / IXD][i % IXD] = iq[(size_t) t * IXH * IXD + i];
    __syncthreads();
#pragma unroll 1
    for (int i = threadIdx.x; i < IXH * ROT / 2; i += 256)
        rope_by(q[i / (ROT / 2)][IXD - ROT + 2 * (i % (ROT / 2))], q[i / (ROT / 2)][IXD - ROT + 2 * (i % (ROT / 2)) + 1], rope[t * (ROT / 2) + i % (ROT / 2)]);
    __syncthreads();
    if (g >= pos[t] / KPOOL) return;
    float k[4], s = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) k[j] = __half2float(pooled[(size_t) g * IXD + l + 32 * j]);
#pragma unroll
    for (int h = 0; h < IXH; ++h) {
        float d = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) d = fmaf(q[h][l + 32 * j], k[j], d);
        s = fmaf(iw[(size_t) t * IXH + h], fmaxf(warp_sum(d), 0.f), s);
    }
    if (l == 0) acc[(size_t) t * ng + g] = s * 0.022097087f;   // 1 / sqrt(2048)
}
// a token's selection: the TOPPOOL best groups (ties at the threshold: the earlier ones), in ascending order (list_at: their 4 positions each, then its own
// group up to itself); up to TOPPOOL groups: every position (nsel -1). One block of 1024 a token: the threshold by 4 byte-wide histogram passes
__device__ __forceinline__ unsigned ix_key(float f) { const unsigned u = __float_as_uint(f + 0.f); return u & 0x80000000u ? ~u : u | 0x80000000u; }
__device__ __forceinline__ int block_scan(int v, int* ws, int* tot) {   // exclusive prefix over 1024 threads
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const unsigned b = __ballot_sync(0xffffffffu, v);
    const int before = __popc(b & ((1u << l) - 1u));
    if (l == 0) ws[w] = __popc(b);
    __syncthreads();
    int a = 0;
    if (threadIdx.x < 32) {
        const int c = ws[threadIdx.x];
        a = c;
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, a, o); if (l >= o) a += z; }
        if (l == 31) *tot = a;
        ws[threadIdx.x] = a - c;
    }
    __syncthreads();
    const int r = ws[w] + before;
    __syncthreads();
    return r;
}
__global__ void __launch_bounds__(1024) k_idx_topk(const float* acc, int ng, const int* pos, int p0, int* grp, int* nsel) {
    __shared__ unsigned hist[256];
    __shared__ int ws[32], tot, base, tb;
    __shared__ unsigned pick, left;
    STAMP0(6);
    const int t = blockIdx.x, th = threadIdx.x, p = pos ? pos[t] : p0 + t, vis = p / KPOOL;
    if (vis <= TOPPOOL) {
        if (th == 0) nsel[t] = -1;
        return;
    }
    const float* a = acc + (size_t) t * ng;
    unsigned prefix = 0, mask = 0;
    if (th == 0) left = TOPPOOL;
    for (int by = 3; by >= 0; --by) {
        if (th < 256) hist[th] = 0;
        __syncthreads();
        for (int g = th; g < vis; g += 1024) {
            const unsigned k = ix_key(a[g]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> (8 * by)) & 255], 1u);
        }
        __syncthreads();
        if (th == 0) {
            unsigned need = left;
            int b = 255;
            while (b > 0 && hist[b] < need) need -= hist[b], --b;
            pick = (unsigned) b, left = need;
        }
        __syncthreads();
        prefix |= pick << (8 * by), mask |= 255u << (8 * by);
        __syncthreads();
    }
    const int need = (int) left;
    if (th == 0) base = 0, tb = 0;
    __syncthreads();
    for (int g0 = 0; g0 < vis; g0 += 1024) {
        const int g = g0 + th;
        const unsigned k = g < vis ? ix_key(a[g]) : 0u;
        const int eq = g < vis && k == prefix, er = block_scan(eq, ws, &tot), teq = tot;
        const int take = g < vis && (k > prefix || (eq && tb + er < need)), r = block_scan(take, ws, &tot);
        if (take) grp[(size_t) t * TOPPOOL + base + r] = g;
        __syncthreads();
        if (th == 0) base += tot, tb += teq;
        __syncthreads();
    }
    if (th == 0) nsel[t] = TOPPOOL * KPOOL + p % KPOOL + 1;
}

// ------------------------------------------------------------------ feed-forward
__global__ void k_swiglu(const float* g, const float* u, float* h, int n) {   // layer 0 and the shared expert; grid (n / 256, T)
    const size_t k = (size_t) blockIdx.y * n + blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.x * 256 + threadIdx.x < (unsigned) n) h[k] = g[k] * sigm(g[k]) * u[k];
}
// The TK best of 512 scores (ties: the lower index). Each warp sorts its 32 in 15 steps (bitonic) and leaves its TK best, best first ...
__device__ __forceinline__ void warp_best(float v, int idx, int w, int lane, float* cv, int* ci) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1)
#pragma unroll
        for (int j = k >> 1; j; j >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, j);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, j);
            const bool other = v2 > v || (v2 == v && i2 < idx), want = !(lane & k) == !(lane & j);   // the partner's is better; this lane keeps the better one
            if (other == want) v = v2, idx = i2;
        }
    if (lane < TK) cv[w * TK + lane] = v, ci[w * TK + lane] = idx;
}
// ... and a candidate's rank among all 256 is found in each warp's sorted list by halving
__device__ __forceinline__ int rank_of(float v, int id, const float* cv, const int* ci) {
    static_assert(TK == 16, "TK");
    int r = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
        int n = 0;   // how many of this warp's are better
#pragma unroll
        for (int o = 8; o; o >>= 1) { const int j = w * TK + n + o - 1; if (cv[j] > v || (cv[j] == v && ci[j] < id)) n += o; }
        const int j = w * TK + n;
        if (cv[j] > v || (cv[j] == v && ci[j] < id)) ++n;   // (n is 15 at most before)
        r += n;
    }
    return r;
}
// The router: sigmoid, the TK largest of it + bias (ties: the lower index), weights normalized and scaled. The card looks its picks up in the
// host's slot table (mapped memory: a slot or -1), tells the host its picks and the latents, and goes on with what it has; the processor
// computes the others. One block of 512 a token; then k_route_jobs groups the hits by expert
struct Route {
    float* w;          // [T][TK] the weights
    int* sel;          // [T][TK] slot << 9 | expert, or -1 - expert for a miss
    __half* x16;       // [T][LAT] the latents / xs, the order the expert kernels read them in
    float* xs;         // [T]
    int* hsel;         // mapped: the same as sel
    float* hw;         // mapped
    float* hlat;       // mapped [T][LAT]
};
__device__ __forceinline__ int x_at(int c) { return (c & ~7) | ((c & 3) << 1) | ((c >> 2) & 1); }   // column c of a block of 8: pairs (c, c + 4)
__global__ void __launch_bounds__(512) k_route(const float* __restrict__ logit, const float* __restrict__ bias, const float* __restrict__ lat, const volatile int* tab, Route Q, unsigned* flag, unsigned seq) {
    __shared__ float cv[256];
    __shared__ int ci[256], pick[TK];
    __shared__ float pw[TK], red[16];
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float mp = sigm(logit[(size_t) b * NE + t]);
    float mine = mp + bias[t];
    warp_best(mine, t, w, lane, cv, ci);
    __syncthreads();
    if (t < 256) {   // a candidate's rank among the 256: the picks are the ranks below TK
        const float v = cv[t];
        const int id = ci[t];
        const int rank = rank_of(v, id, cv, ci);
        if (rank < TK) pick[rank] = id;
    }
    // the latents: their largest value goes to 16 .. 32 (a power of two), so that sums of products stay inside FP16
    float mx = 0, x[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) x[j] = lat[(size_t) b * LAT + t + 512 * j], mx = fmaxf(mx, fabsf(x[j]));
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, red[j]);
    const float down = mx > 0 ? __uint_as_float(__float_as_uint(mx) & 0x7f800000u) * 0.0625f : 1.f, inv = 1.f / down;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c = t + 512 * j;
        Q.x16[(size_t) b * LAT + x_at(c)] = __float2half(x[j] * inv);
        Q.hlat[(size_t) b * LAT + c] = x[j];
    }
    if (t < TK) pw[t] = sigm(logit[(size_t) b * NE + pick[t]]);
    __syncthreads();
    if (t < TK) {
        float s = 0.f;
        for (int k = 0; k < TK; ++k) s += pw[k];
        const float v = pw[t] * (WSCALE / fmaxf(s, 6.103515625e-5f));
        const int e = pick[t], sl = tab[e], q = sl < 0 ? -1 - e : sl << 9 | e;
        Q.w[b * TK + t] = v, Q.sel[b * TK + t] = q, Q.hw[b * TK + t] = v, Q.hsel[b * TK + t] = q;
        if (t == 0) Q.xs[b] = down;
    }
    __threadfence_system();   // this token's picks and latents are there: the host need not wait for another launch to hear it
    __syncthreads();
    if (t == 0) *(volatile unsigned*) (flag + b) = seq;
}
// lists the hits by expert
struct ExpJobs {
    int* n;            // jobs
    int* slot;         // [T TK]
    int* first;        // [T TK + 1]
    int* pick;         // [T TK] the picks (t * TK + k), grouped by job
    int* tick = nullptr;   // [T TK] a pick's: 0, or 1 + the low 16 bits of the ticket of a copy that is still on its way into its slot (hy41_turn.cuh)
};
constexpr int SLOT_BITS = 14;   // an entry of the experts' table: the slot, and above it such a ticket
__global__ void __launch_bounds__(TW * TK) k_route_jobs(const int* sel, int T, ExpJobs J) {
    __shared__ int s[TW * TK], ord[TW * TK], fs[TW * TK];
    const int i = threadIdx.x, n = T * TK;
    s[i] = i < n ? sel[i] : -1;
    __syncthreads();
    // job of a pick = how many distinct slots appear first before its slot's first pick
    int f = i, before = 0;
    if (s[i] >= 0) {
        for (int j = i - 1; j >= 0; --j)
            if (s[j] == s[i]) f = j;
    }
    ord[i] = s[i] >= 0 && f == i, fs[i] = s[i] >= 0 ? f : 0x7fffffff;
    __syncthreads();
    int jobs = 0, job = 0;
    for (int j = 0; j < TW * TK; ++j) jobs += ord[j], job += j < f && ord[j];
    if (s[i] >= 0) {
        // place inside the grouped list: picks of earlier jobs + earlier picks of this one
        for (int j = 0; j < n; ++j) before += fs[j] < f || (fs[j] == f && j < i);
        J.pick[before] = i;
        if (f == i) J.slot[job] = s[i] >> 9, J.first[job] = before;
    }
    if (i == 0) *J.n = jobs;
    int hits = 0;
    if (i == 0) {
        for (int j = 0; j < n; ++j) hits += s[j] >= 0;
    }
    __syncthreads();
    if (i == 0) J.first[jobs] = hits;
}
// int4 rows x FP16 inputs. A lane holds 4 rows (a 16-byte load: 4 words of 8 columns) and every 8th block of columns. A word's nibbles become
// half2 pairs (c, c + 4) with one bit select (1024 + q, 64 + q) and one subtraction
__device__ __forceinline__ __half2 word_dot(uint32_t w, const uint4 x, __half2 a, bool first) {
    const uint32_t v = w >> 8;
    const __half2 k0 = __float2half2_rn(-1032.f), k1 = __float2half2_rn(-72.f);
    const __half2 p0 = p5_hadd2(as_h2((w & 0x000F000Fu) | 0x64006400u), k0), p1 = p5_hadd2(as_h2((w & 0x00F000F0u) | 0x54005400u), k1);
    const __half2 p2 = p5_hadd2(as_h2((v & 0x000F000Fu) | 0x64006400u), k0), p3 = p5_hadd2(as_h2((v & 0x00F000F0u) | 0x54005400u), k1);
    a = first ? p5_hmul2(p0, as_h2(x.x)) : p5_hfma2(p0, as_h2(x.x), a);
    a = p5_hfma2(p1, as_h2(x.y), a);
    a = p5_hfma2(p2, as_h2(x.z), a);
    return p5_hfma2(p3, as_h2(x.w), a);
}
template <int JT>   // rows 4 rq .. + 3 of a strip times JT inputs, added over the strip's G groups (an even number) and the warp's column lanes
__device__ __forceinline__ void strip_dot(const int G, const uint8_t* W, const uint8_t* S, int strip, int lane, const uint4* const (&x)[JT], int jn, float (&acc)[JT][4]) {
    const int rq = lane >> 3, cb = lane & 7;
    const uint4* w = (const uint4*) (W + (size_t) strip * G * 1024) + rq;
    const uint2* sc = (const uint2*) (S + (size_t) strip * G * 32) + rq;
#pragma unroll
    for (int j = 0; j < JT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;
#pragma unroll 1
    for (int g0 = 0; g0 < G; g0 += 2)
#pragma unroll
    for (int g = g0; g < g0 + 2; ++g) {
        const uint4 a = __ldg(w + g * 64 + cb * 4), b = __ldg(w + g * 64 + (cb + 8) * 4);
        const uint2 s2 = __ldg(sc + g * 4);
        const float s[4] = {bf2f(s2.x), __uint_as_float(s2.x & 0xffff0000u), bf2f(s2.y), __uint_as_float(s2.y & 0xffff0000u)};
        const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < JT; ++j) {
            if (j >= jn) break;
            const uint4 xa = __ldg(x[j] + g * 16 + cb), xb = __ldg(x[j] + g * 16 + cb + 8);
#if HY41_P5000
            float xf[16];
            const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float2 f = h2f(xw[i]); xf[2 * i] = f.x, xf[2 * i + 1] = f.y; }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float d = word_dot_f2(wa[r], xf) + word_dot_f2(wb[r], xf + 8);
                acc[j][r] = fmaf(d, s[r], acc[j][r]);
            }
#else
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 f = __half22float2(word_dot(wb[r], xb, word_dot(wa[r], xa, __half2(), true), false));
                acc[j][r] = fmaf(f.x + f.y, s[r], acc[j][r]);
            }
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < JT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int o = 4; o; o >>= 1) acc[j][r] += __shfl_xor_sync(0xffffffffu, acc[j][r], o);
}
// An expert's three matrices for the tokens that picked it, in two launches of one code. 0: gate and up of a job's strips, h = silu(min(g, 10)) clamp(u, 10) of
// 768 units, FP16 in x_at's order: grid (48 / 8, T TK). 1: y[pick] = w * down . h: grid (96 / 8, T TK). JT: tokens at a time (1: a window of one token, where
// no expert is picked twice)
struct ExpA { const uint8_t* pool; ExpJobs J; const __half* x16; const float* xs; __half* h16; const float* wp; float* y; int down; unsigned* arrived; };   // arrived: the copies' last ticket (0: every expert is there)
template <int JT> __global__ void __launch_bounds__(256) k_exp(const ExpA A) {
    const int job = blockIdx.y;
    if (blockIdx.x + job + threadIdx.x == 0) STAMP((A.J.tick ? 9 : 14) + A.down, *A.J.n);
    if (job >= *A.J.n) return;
    if (A.arrived) if (const unsigned k = (unsigned) A.J.tick[A.J.pick[A.J.first[job]]]) {   // (an expert on its way: one thread asks for its block)
        if (threadIdx.x == 0)
            for (const long long t0 = clock64(); ((*(const volatile unsigned*) A.arrived + 1u - k) & 0xffffu) >= 0x8000u; breathe()) if (clock64() - t0 > 60000000000LL) __trap();
        __syncthreads();
        if (blockIdx.x + threadIdx.x == 0 && !A.down) STAMP(20, k);
    }
    const uint8_t* E = A.pool + (size_t) A.J.slot[job] * HALF_EXP;
    const int strip = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, rq = lane >> 3, cb = lane & 7, j0 = A.J.first[job], j1 = A.J.first[job + 1], c = strip * 16 + rq * 4 + cb;
#pragma unroll 1
    for (int j = j0; j < j1; j += JT) {
        const int jn = min(JT, j1 - j);
        int pk[JT];
        const uint4* x[JT];
        float g[JT][4], u[JT][4];
#pragma unroll
        for (int i = 0; i < JT; ++i) {
            pk[i] = A.J.pick[i < jn ? j + i : j], x[i] = (const uint4*) (A.down ? A.h16 + (size_t) pk[i] * FEC : A.x16 + (size_t) (pk[i] / TK) * LAT);
#pragma unroll
            for (int r = 0; r < 4; ++r) u[i][r] = 0.f;
        }
#pragma unroll 1
        for (int m = A.down ? 2 : 0; m < (A.down ? 3 : 2); ++m) {   // gate, up | down: the code once
#pragma unroll
            for (int i = 0; i < JT; ++i)
#pragma unroll
                for (int r = 0; r < 4; ++r) g[i][r] = u[i][r];
            strip_dot<JT>(m == 2 ? 6 : 12, E + (m == 0 ? OFF_G : m == 1 ? OFF_U : OFF_D), E + (m == 0 ? OFF_GS : m == 1 ? OFF_US : OFF_DS), strip, lane, x, jn, u);
        }
        if (cb >= 4) continue;   // lanes 0 .. 3 of a row quad: a row each
#pragma unroll
        for (int i = 0; i < JT; ++i) {
            if (i >= jn) break;
            float a = cb == 0 ? g[i][0] : cb == 1 ? g[i][1] : cb == 2 ? g[i][2] : g[i][3], b = cb == 0 ? u[i][0] : cb == 1 ? u[i][1] : cb == 2 ? u[i][2] : u[i][3];
            if (A.down) A.y[(size_t) pk[i] * LAT + c] = A.wp[pk[i]] * b;
            else {
                const float s = A.xs[pk[i] / TK];
                a = fminf(a * s, CLAMP), b = fmaxf(fminf(b * s, CLAMP), -CLAMP);
                A.h16[(size_t) pk[i] * FEC + x_at(c)] = __float2half(a * sigm(a) * b);
            }
        }
    }
}
// a token's experts: the hits in pick order, then the processor's sum of the misses (mapped memory, there when its flag is seq). Grid T x 512
__global__ void __launch_bounds__(512) k_moe_sum(const float* y, const int* sel, const float* hsum, const volatile unsigned* hflag, unsigned seq, float* moe) {
    const int t = blockIdx.x, i = threadIdx.x;
    float a[3] = {0.f, 0.f, 0.f};
    bool miss = false;
    for (int k = 0; k < TK; ++k) {
        if (sel[t * TK + k] < 0) { miss = true; continue; }
#pragma unroll
        for (int j = 0; j < 3; ++j) a[j] += y[(size_t) (t * TK + k) * LAT + i + 512 * j];
    }
    if (miss) {
        if (i == 0) {
            const long long t0 = clock64();
            while (*hflag != seq)
                if (clock64() - t0 > 60000000000LL) __trap();
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 3; ++j) a[j] += ((const volatile float*) hsum)[(size_t) t * LAT + i + 512 * j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) moe[(size_t) t * LAT + i + 512 * j] = a[j];
}

// ------------------------------------------------------------------ Engram: n-gram rows from a table on the disk
// rows [T][16][96] (mapped memory, there when the flag is seq) / their rms * w. Grid (T, 16) x 96
__global__ void k_engram_rows(const float* rows, const volatile unsigned* flag, unsigned seq, const float* nw, float* out) {
    __shared__ float red[32];
    const int i = threadIdx.x;
    if (i == 0) {
        const long long t0 = clock64();
        while (*flag != seq)
            if (clock64() - t0 > 60000000000LL) __trap();
    }
    __syncthreads();
    const size_t at = ((size_t) blockIdx.x * ECOL + blockIdx.y) * EDIM + i;
    const float v = ((const volatile float*) rows)[at];
    out[at] = v * rsqrtf(block_sum(v * v, red) / EDIM + ENGRAM_EPS) * nw[blockIdx.y * EDIM + i];
}
// kv [T][5][N] (keys for the 4 streams, then the value): a gate a stream from <rms(R_c), rms(key_c) g_c>, R_c += rms(value) gamma (gate_c + s_c)
struct EgW { const float *bias, *gate, *gamma, *scale; };
__global__ void __launch_bounds__(1024) k_engram_apply(float* R, const float* kv, EgW W, const int* pos, int p0) {   // the tokens' places: pos[t], or p0 + t
    __shared__ float red[32];
    const int t = blockIdx.x, th = threadIdx.x;
    if (pic_at(pos ? pos[t] : p0 + t)) return;
    const float* k = kv + (size_t) t * (HC + 1) * N;
    float* r = R + (size_t) t * DR;
    float v[3], sv = 0, gate[HC];
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = k[HC * N + th + 1024 * j] + W.bias[HC * N + th + 1024 * j], sv += v[j] * v[j];
    const float kval = rsqrtf(block_sum(sv, red) / N + ENGRAM_EPS);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float sr = 0, sk = 0, dt = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = c * N + th + 1024 * j;
            const float a = r[i], b = k[i] + W.bias[i];
            sr += a * a, sk += b * b, dt += a * b * W.gate[i];
        }
        sr = block_sum(sr, red), sk = block_sum(sk, red), dt = block_sum(dt, red);
        const float dot = dt * rsqrtf(sr / N + ENGRAM_EPS) * rsqrtf(sk / N + ENGRAM_EPS) / sqrtf((float) N), mg = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        gate[c] = sigm(dot < 0 ? -mg : mg);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = th + 1024 * j;
        const float s = v[j] * kval * W.gamma[i];
#pragma unroll
        for (int c = 0; c < HC; ++c) r[c * N + i] += s * (gate[c] + W.scale[c * N + i]);
    }
}

// ------------------------------------------------------------------ the ends
// the embedding (mapped memory) into every stream, the positions and the table of their turns (b0, b1: the bases of the window and the sparse layers); grid (N / 256, T)
__global__ void k_start(const float* emb, float* R, const int* hpos, int* pos, float2* rope, float b0, float b1) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float v = emb[(size_t) t * N + i];
    if (i == 0) pos[t] = hpos[t];
    if (i < RP_N * ROT / 2) rope_row(rope, t, i / (ROT / 2), i % (ROT / 2), hpos[t], i < ROT / 2 ? b0 : b1);
#pragma unroll
    for (int c = 0; c < HC; ++c) R[(size_t) t * DR + c * N + i] = v;
}
__global__ void __launch_bounds__(1024) k_argmax(const float* logits, int n, int* out, float* outv) {   // a block a token
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* l = logits + (size_t) blockIdx.x * n;
    float best = -INFINITY;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024)
        if (l[i] > best) best = l[i], id = i;
    for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ob > best || (ob == best && oi < id)) best = ob, id = oi;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = best, bi[threadIdx.x >> 5] = id;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < 32; ++w)
            if (bv[w] > best || (bv[w] == best && bi[w] < id)) best = bv[w], id = bi[w];
        out[blockIdx.x] = id, outv[blockIdx.x] = best;
    }
}
// The experts that come over PCIe for this window: the host's list (mapped memory) into JL and sel, and the wait for their copies (ticket: the number
// of the last one that is there, written by the copy engine behind the experts). One block of TW TK
constexpr int LATE = 24;
__global__ void __launch_bounds__(TW * TK) k_late(const volatile int* list, const volatile unsigned* told, unsigned seq, unsigned* ticket, ExpJobs J, int* sel) {
    constexpr int LN = 2 + 2 * LATE + 1 + TW * TK;
    __shared__ int l[LN];
    const int i = threadIdx.x;
    const long long t0 = clock64();
    STAMP0(11);
    if (i == 0)
        while (*told != seq)
            if (clock64() - t0 > 60000000000LL) __trap();
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) if (i + j * TW * TK < LN) l[i + j * TW * TK] = list[i + j * TW * TK];   // (all of it in one trip over PCIe)
    __syncthreads();
    const int n = l[0];
    if (i == 0) STAMP(12, n);
    if (i == 0) *J.n = n;
    const int np = n ? l[2 + LATE + n] : 0;
    if (i < n) J.slot[i] = l[2 + i];
    if (n && i <= n) J.first[i] = l[2 + LATE + i];
    if (i < np) {
        const int p = l[2 + 2 * LATE + 1 + i];
        J.pick[i] = p;
        int j = 0;
        while (l[2 + LATE + j + 1] <= i) ++j;
        sel[p] = l[2 + j] << 9 | (-1 - sel[p]);
    }
    if (i == 0) {
        const unsigned k = (unsigned) l[1];
        for (; (int) (*(const volatile unsigned*) ticket - k) < 0; breathe())
            if (clock64() - t0 > 60000000000LL) __trap();
        STAMP(13, n);
    }
}
