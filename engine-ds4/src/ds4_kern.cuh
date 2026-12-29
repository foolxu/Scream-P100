// ds4_kern.cuh (22 Dec 2026): the kernels of engine-ds4, our own engine for DeepSeek V4 Flash on two Tesla P100 (sm_60). Every
// kernel takes a window of T tokens ([t][...] rows), from one written token to a chunk of a prompt; matrices with many rows of x go
// through ds4_pf.cuh instead. The model's math follows DeepSeek's inference/model.py and llama.cpp's src/models/deepseek4.cpp
// (MIT), written here from them. Sums run in a fixed order, so both cards get the same bits from the same inputs.
#pragma once
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

// Explicit guard for the Quadro P5000 (sm_61) paths added for that card only. The default (0) keeps the P100 (sm_60) kernels.
#ifndef DS4_P5000
#define DS4_P5000 0
#endif

namespace ds4 {

#ifdef DS41   // DeepSeek V4.1 Flash (ds41_kern.cuh has what it does its own way)
constexpr bool V41 = true;
constexpr int N = 5120, QR = 1280, IH = 32, NEMAX = 384, FE = 2304, BN = 640;
#else
constexpr bool V41 = false;
constexpr int N = 4096, QR = 1024, IH = 64, NEMAX = 256, FE = 2048, BN = 1024;
#endif
#ifndef NCARD
#define NCARD 2
#endif
constexpr int HC = 4, NC = NCARD;                             // N: the embedding; hyper-connection streams, cards
constexpr int PN = N / BN, BW = BN / 32;                      // a row of N as PN values of each of a block's BN threads
constexpr int HWN = V41 ? 24 : 20;                            // a sublayer's values that its write (and V4.1's next read) needs
constexpr int PBITS = V41 ? 9 : 8;                            // bits of a pick in a word for the host
constexpr int NH = 64, OG = 8, OGC = (OG + NC - 1) / NC, NHC = OGC * (NH / OG), HD = 512;   // heads/groups (padded to equal groups per card)
constexpr int ORK = 1024;                                     // QR: q's low rank; a group's low rank
constexpr int RD = 64;                                        // RoPE on the last 64 dimensions of a head
constexpr int WIN = 128, R4 = 4, R128 = 128;                  // the sliding window, the CSA and HCA compression ratios
constexpr int ID = 128, ITOP = 512;                           // the indexer's IH heads' width, picked blocks
constexpr int TK = 6, FEC = FE / NC;                          // at most NEMAX experts, picks a token, FE hidden units (a card's)
static_assert(FE % NC == 0, "FE must divide NC");
static_assert(NH % OG == 0, "NH must divide OG");
constexpr int NMIX = (2 + HC) * HC;                           // 24 mixing values a sublayer
constexpr float SWLIM = 10.f;                                 // SwiGLU's clamp
constexpr float HSC = 0.125f;                                 // hidden units are kept as f16 times this (|h| <= 100)
constexpr int KMAX = WIN + 8192;                              // the most keys a token attends to (HCA at 1M)

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// the sum / the largest of v over a block of W warps, the same on every thread
template <int W>
__device__ __forceinline__ float bsum(float v, float* red) {
    v = wsum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const int l = threadIdx.x & 31;
    v = l < W ? red[l] : 0.f;
    v = wsum(v);
    __syncthreads();
    return v;
}
template <int W>
__device__ __forceinline__ float bmax(float v, float* red) {
    v = wmax(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const int l = threadIdx.x & 31;
    v = wmax(l < W ? red[l] : -INFINITY);
    __syncthreads();
    return v;
}
// a pair (x, y) turned by pos * freq (RoPE's consecutive pairs); inv: back
__device__ __forceinline__ void rot(float& x, float& y, float pos, float f, bool inv) {
    float s, c;
    sincosf(pos * f, &s, &c);
    if (inv) s = -s;
    const float a = x * c - y * s;
    y = x * s + y * c, x = a;
}

// ------------------------------------------------------------------ a window's exchange in 8-byte words (q4e's and m5n's), written by the
// kernel that computes them straight into the other card's inbox, so a word carries its own "ready": no copy, no event between the cards, no
// meeting of the host's threads. Here a word is tag << 48 | two values of 24 bits (a float without its last 8): i and i + N / 2 of a row. ring:
// XR exchanges of TW rows, each in one 64 KiB page: a kernel that writes two pages of the other card at once takes 126 us instead of 13
// (bench/mb_xchg.cu; 32 bits a value, 4 tokens = 128 KiB). The reader leaves zeros, so a tag 65536 exchanges old is never met again
constexpr int XR = 4;
__device__ __forceinline__ unsigned f24(float v) { const unsigned u = __float_as_uint(v); return (u >> 8) + ((u >> 7) & 1); }
__device__ __forceinline__ float r24(float v) { return __uint_as_float(f24(v) << 8); }   // both cards add the same numbers
struct Send {
    unsigned long long* to = nullptr;   // the other card's inbox, this exchange's rows
    unsigned tag = 0;                   // 1 .. 65535
    __device__ __forceinline__ void put(size_t t, int i, float a, float b) const {   // values i and i + N / 2 of row t
        to[t * (N / 2) + i] = (unsigned long long) tag << 48 | (unsigned long long) f24(b) << 24 | f24(a);
    }
};
__device__ __forceinline__ void x_wait(volatile unsigned long long* o, unsigned tag, float& a, float& b) {
    unsigned long long w = *o;
    if ((unsigned) (w >> 48) != tag) {
        const long long t0 = clock64();
        do {
            w = *o;
            if (clock64() - t0 > 40000000000LL) __trap();   // 30 s: the other card is gone
        } while ((unsigned) (w >> 48) != tag);
    }
    *o = 0;
    a = __uint_as_float((unsigned) w << 8), b = __uint_as_float((unsigned) (w >> 24) << 8);
}
// the check of an inbox in the host's RAM at the start: one card waits for n words while the other one stores them, as the exchanges do
__device__ __forceinline__ unsigned long long probe(unsigned long long base, int i) { return base + (unsigned long long) i * 2654435761ull; }
__global__ void k_probe_put(unsigned long long* in, int n, unsigned long long base) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) in[i] = probe(base, i);
}
__global__ void k_probe_get(volatile unsigned long long* in, int n, unsigned long long base, int* bad) {
    const long long t0 = clock64();
    int b = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        bool ok;
        while (!(ok = in[i] == probe(base, i)) && clock64() - t0 < 3000000000LL) {}   // 2 s
        b += !ok;
    }
    if (b) atomicAdd(bad, b);
}

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float swiglu(float g, float u) { return silu(fminf(g, SWLIM)) * fminf(fmaxf(u, -SWLIM), SWLIM); }
__device__ __forceinline__ float h16(const uint16_t* p) { return __half2float(__ushort_as_half(__ldg((const unsigned short*) p))); }
__device__ __forceinline__ __half2 as_h2(uint32_t u) { return *(__half2*) &u; }
__device__ __forceinline__ uint32_t as_u32(__half2 h) { return *(uint32_t*) &h; }
__device__ __forceinline__ float h2sum(__half2 h) {
    const float2 f = __half22float2(h);
    return f.x + f.y;
}
#if DS4_P5000
__device__ __forceinline__ float2 h2f(uint32_t u) { return __half22float2(as_h2(u)); }
__device__ __forceinline__ float s8b(uint32_t v, int k) { return (float) ((int) (v << (24 - 8 * k)) >> 24); }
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
#else
#define p5_hfma2 __hfma2
#define p5_hmul2 __hmul2
#define p5_hadd2 __hadd2
#define p5_hadd __hadd
#endif
// a warp: hw = post (4) and the Sinkhorn-normalized comb (16); lanes 0..15: comb[dst + 4 src], dst = lane & 3, src = lane >> 2
__device__ __forceinline__ void hc_comb(const float* m, float r, const float* base, const float* scale, float* hw, float heps, int iters) {
    const int tid = threadIdx.x & 31, l = tid & 15;
    float c = m[8 + l] * r * scale[2] + base[8 + l];
    auto sum4 = [](float a, int o1, int o2) {   // over the 4 lanes that differ in the two bits: a fixed order for every lane
        const float b = a + __shfl_xor_sync(0xffffffffu, a, o1);
        return b + __shfl_xor_sync(0xffffffffu, b, o2);
    };
    float mxc = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mxc = fmaxf(mxc, __shfl_xor_sync(0xffffffffu, mxc, 2));
    c = expf(c - mxc);
    c = c * (1.f / sum4(c, 1, 2)) + heps;
    c *= 1.f / (sum4(c, 4, 8) + heps);
    for (int i = 1; i < iters; ++i) {
        c *= 1.f / (sum4(c, 1, 2) + heps);
        c *= 1.f / (sum4(c, 4, 8) + heps);
    }
    if (tid < 16) hw[4 + l] = c;
    if (tid < 4) hw[l] = 2.f * sigm(m[4 + l] * r * scale[1] + base[4 + l]);
    if (V41 && tid < 4) hw[20 + l] = sigm(m[l] * r * scale[0] + base[l]) + heps;   // the next sublayer reads with them
}
// the comb as blocks in front of a longer kernel that does not need it: no launch and no event of its own (while a half is copied to the card
// an event between two streams takes 5 us more: its semaphore queues up behind the copy's data on PCIe, bench/mb_chain.cu)
struct Comb {
    const float *mix = nullptr, *rs, *base, *scale;
    float* hw;
    float heps;
    int iters;
    __device__ __forceinline__ void run(size_t t) const {
        if (threadIdx.x < 32) hc_comb(mix + t * NMIX, rs[t], base, scale, hw + t * HWN, heps, iters);
    }
};
// ------------------------------------------------------------------ matrix x a few vectors
// a Q8_0 weight from its byte in one fmaf (m5n's k_mv3q, exact): u = q + 128 in bits 8..15 of 2^23; e = d / 256, f = -(2^15 + 128) d
__device__ __forceinline__ float q8w(uint32_t v, int k, float e, float f) {
    return fmaf(__int_as_float((int) __byte_perm(v, 0x4B000000u, 0x7504u | ((unsigned) k << 4))), e, f);
}
// y[t][r] = W[r] . x[t] (+ y[t][r] if acc), W: nrows x ncols in Q8_0 (q, s); RPW rows a warp, lanes take 16 columns at a time.
// gr > 0: every gr rows read the next ncols values of x (the grouped output matrix)
template <int T, int RPW>
__global__ void __launch_bounds__(256) k_mvq(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                             const float* __restrict__ x, int ldx, int gr, float* __restrict__ y, int ldy, int acc) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    const float4* x4 = (const float4*) (x + (gr ? (size_t) (r0 / gr) * ncols : 0));
    float s[T][RPW];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < RPW; ++r) s[t][r] = 0.f;
    for (int c = lane; c < nc16; c += 32) {
        uint4 q[RPW];
        float d[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nc16 + c), d[r] = h16(sc + (size_t) r * nb + (c >> 1));
        float xv[T][16];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = __ldg((const float4*) ((const float*) x4 + (size_t) t * ldx) + 4 * c + i);
                xv[t][4 * i] = v.x, xv[t][4 * i + 1] = v.y, xv[t][4 * i + 2] = v.z, xv[t][4 * i + 3] = v.w;
            }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float e = d[r] * 0.00390625f, f = d[r] * -32896.f;
            const uint32_t a[4] = {q[r].x ^ 0x80808080u, q[r].y ^ 0x80808080u, q[r].z ^ 0x80808080u, q[r].w ^ 0x80808080u};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = q8w(a[i >> 2], i & 3, e, f);
#pragma unroll
                for (int t = 0; t < T; ++t) s[t][r] = fmaf(v, xv[t][i], s[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float v = wsum(s[t][r]);
            if (lane == 0 && r0 + r < nrows) {
                float* o = y + (size_t) t * ldy + r0 + r;
                *o = acc ? *o + v : v;
            }
        }
}
// the same with the block's x in shared memory (m5n's k_mvTs): the caches carry only weights. ncols x T x 4 bytes of it; the same bits.
// With gr a block's rows lie in one group
// GLU: x is [gate ncols | up ncols] and the product is with its SwiGLU
// P: the columns in P parts one after another (x needs a P-th of the shared memory: 4 tokens of 4096 do not fit whole)
extern __shared__ float4 xs4[];
template <int T, int RPW, bool GLU, int P = 1>
__device__ __forceinline__ void mvs_body(int blk, const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                         const float* __restrict__ x, int ldx, int gr, float* __restrict__ y, int ldy, int acc) {
    const int lane = threadIdx.x & 31, b0 = blk * (blockDim.x >> 5) * RPW, r0 = b0 + (threadIdx.x >> 5) * RPW;
    const int nc16 = ncols >> 4, nb = ncols >> 5, np = nc16 / P;
    const float* xb = x + (gr ? (size_t) (b0 / gr) * ncols : 0);
    const bool some = r0 < nrows;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
#pragma unroll
    for (int part = 0; part < P; ++part) {
    if (part) __syncthreads();
    for (int j = threadIdx.x; j < 4 * np; j += blockDim.x)   // j = 4 c + i -> [i][c]
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 v = __ldg((const float4*) (xb + (size_t) t * ldx) + part * 4 * np + j);
            if (GLU) {
                const float4 u = __ldg((const float4*) (xb + (size_t) t * ldx + ncols) + part * 4 * np + j);
                v = make_float4(swiglu(v.x, u.x), swiglu(v.y, u.y), swiglu(v.z, u.z), swiglu(v.w, u.w));
            }
            xs4[(t * 4 + (j & 3)) * np + (j >> 2)] = v;
        }
    __syncthreads();
    if (some) for (int c = part * np + lane; c < (part + 1) * np; c += 32) {
        uint4 q[RPW];
        float e[RPW], f[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nc16 + c);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float d = h16(sc + (size_t) r * nb + (c >> 1));
            e[r] = d * 0.00390625f, f[r] = d * -32896.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 4 + i) * np + c - part * np];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                for (int t = 0; t < T; ++t)
                    s[r][t] = fmaf(w3, xx[t].w, fmaf(w2, xx[t].z, fmaf(w1, xx[t].y, fmaf(w0, xx[t].x, s[r][t]))));
            }
        }
    }
    }
    if (!some) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wsum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) {
                float* o = y + (size_t) t * ldy + r0 + r;
                *o = acc ? *o + v : v;
            }
        }
}
// four weights of a block at 6 bits (ds4_quant.hpp's q5_row), a byte each: group g = i / 4, v its word of nibbles, h the block's fifth bits
__device__ __forceinline__ uint32_t q5g(uint32_t v, uint32_t h, int g) {
    return ((g & 1 ? v >> 4 : v) & 0x0f0f0f0fu) | ((g < 4 ? h << (4 - g) : h >> (g - 4)) & 0x10101010u);
}
// mvs_body with rows at 6 bits a weight: 32 columns a lane, a weight from its byte in one fmaf as in k_mvk
template <int T, int RPW, bool GLU, int P = 1>
__device__ __forceinline__ void mvs5_body(int blk, const uint4* __restrict__ Q, const uint32_t* __restrict__ H, const uint32_t* __restrict__ S, int ncols, int nrows,
                                          const float* __restrict__ x, int ldx, int gr, float* __restrict__ y, int ldy, int acc) {
    const int lane = threadIdx.x & 31, b0 = blk * (blockDim.x >> 5) * RPW, r0 = b0 + (threadIdx.x >> 5) * RPW;
    const int nb = ncols >> 5, np = nb / P;
    const float* xb = x + (gr ? (size_t) (b0 / gr) * ncols : 0);
    const bool some = r0 < nrows;
    const uint4* w = Q + (size_t) r0 * nb;
    const uint32_t *hh = H + (size_t) r0 * nb, *sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
#pragma unroll
    for (int part = 0; part < P; ++part) {
        if (part) __syncthreads();
        for (int j = threadIdx.x; j < 8 * np; j += blockDim.x)   // j = 8 b + i -> [i][b]
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float4 v = __ldg((const float4*) (xb + (size_t) t * ldx) + part * 8 * np + j);
                if (GLU) {
                    const float4 u = __ldg((const float4*) (xb + (size_t) t * ldx + ncols) + part * 8 * np + j);
                    v = make_float4(swiglu(v.x, u.x), swiglu(v.y, u.y), swiglu(v.z, u.z), swiglu(v.w, u.w));
                }
                xs4[(t * 8 + (j & 7)) * np + (j >> 3)] = v;
            }
        __syncthreads();
        if (some) for (int b = part * np + lane; b < (part + 1) * np; b += 32) {
            uint4 q[RPW];
            uint32_t h[RPW];
            float e[RPW], f[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nb + b), h[r] = __ldg(hh + (size_t) r * nb + b);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const float2 sm = __half22float2(as_h2(__ldg(sc + (size_t) r * nb + b)));
                e[r] = sm.x * (1.f / 65536.f), f[r] = fmaf(sm.x, -128.f, -sm.y);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // 4 weights
                float4 xx[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 8 + i) * np + b - part * np];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t a = q5g(i < 2 ? q[r].x : i < 4 ? q[r].y : i < 6 ? q[r].z : q[r].w, h[r], i);
#define DS4_Q5W(k) fmaf(__int_as_float((int) __byte_perm(a, 0x4B000000u, 0x7055u | ((k) << 8))), e[r], f[r])
                    const float w0 = DS4_Q5W(0), w1 = DS4_Q5W(1), w2 = DS4_Q5W(2), w3 = DS4_Q5W(3);
#undef DS4_Q5W
#pragma unroll
                    for (int t = 0; t < T; ++t) s[r][t] = fmaf(w3, xx[t].w, fmaf(w2, xx[t].z, fmaf(w1, xx[t].y, fmaf(w0, xx[t].x, s[r][t]))));
                }
            }
        }
    }
    if (!some) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wsum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) {
                float* o = y + (size_t) t * ldy + r0 + r;
                *o = acc ? *o + v : v;
            }
        }
}
template <int T, int RPW, bool GLU, int P = 1>
__global__ void k_mvs5(const uint4* __restrict__ Q, const uint32_t* __restrict__ H, const uint32_t* __restrict__ S, int ncols, int nrows, const float* __restrict__ x, int ldx,
                       int gr, float* __restrict__ y, int ldy, int acc) {
    mvs5_body<T, RPW, GLU, P>(blockIdx.x, Q, H, S, ncols, nrows, x, ldx, gr, y, ldy, acc);
}
// nc: comb blocks in front (a token each)
template <int T, int RPW, bool GLU, int P = 1>
__global__ void k_mvs(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows, const float* __restrict__ x, int ldx, int gr,
                      float* __restrict__ y, int ldy, int acc, Comb B, int nc) {
    if ((int) blockIdx.x < nc) { B.run(blockIdx.x); return; }
    mvs_body<T, RPW, GLU, P>(blockIdx.x - nc, Q, S, ncols, nrows, x, ldx, gr, y, ldy, acc);
}
// y[t][r] = W[r] . x[t] with Q4_K rows as they are (the output matrix): a block of 32 weights is a uint4 of nibbles and two f16, its step s and
// its minimum m; weight q s - m. A word's bytes hold weights 0 .. 3 in their low, 4 .. 7 in their high nibbles. As in q8w a byte goes into a
// float's mantissa: 0x4Bqq0000 = 2^23 + 2^16 q, times s / 2^16, minus 128 s + m. x in shared memory in P parts, RPW rows a warp
template <int T, int RPW, int P>
__global__ void k_mvk(const uint4* __restrict__ Q, const uint32_t* __restrict__ S, int ncols, int nrows, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const int nb = ncols >> 5, np = nb / P;   // blocks of 32 a row, a part
    const bool some = r0 < nrows;
    const uint4* w = Q + (size_t) r0 * nb;     // (the matrix has rows for whole warps)
    const uint32_t* sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
#pragma unroll
    for (int part = 0; part < P; ++part) {
        if (part) __syncthreads();
        for (int j = threadIdx.x; j < 8 * np; j += blockDim.x)   // j = 8 b + i -> [i][b]
#pragma unroll
            for (int t = 0; t < T; ++t) xs4[(t * 8 + (j & 7)) * np + (j >> 3)] = __ldg((const float4*) (x + (size_t) t * ldx) + part * 8 * np + j);
        __syncthreads();
        if (some) for (int b = part * np + lane; b < (part + 1) * np; b += 32) {
            uint4 q[RPW];
            float e[RPW], f[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) q[r] = __ldg(w + (size_t) r * nb + b);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const float2 sm = __half22float2(as_h2(__ldg(sc + (size_t) r * nb + b)));
                e[r] = sm.x * (1.f / 65536.f), f[r] = fmaf(sm.x, -128.f, -sm.y);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // 4 weights
                float4 xx[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 8 + i) * np + b - part * np];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t v = i < 2 ? q[r].x : i < 4 ? q[r].y : i < 6 ? q[r].z : q[r].w, a = (i & 1 ? v >> 4 : v) & 0x0f0f0f0fu;
#define DS4_NIB(k) fmaf(__int_as_float((int) __byte_perm(a, 0x4B000000u, 0x7055u | ((k) << 8))), e[r], f[r])
                    const float w0 = DS4_NIB(0), w1 = DS4_NIB(1), w2 = DS4_NIB(2), w3 = DS4_NIB(3);
#undef DS4_NIB
#pragma unroll
                    for (int t = 0; t < T; ++t) s[r][t] = fmaf(w3, xx[t].w, fmaf(w2, xx[t].z, fmaf(w1, xx[t].y, fmaf(w0, xx[t].x, s[r][t]))));
                }
            }
        }
    }
    if (!some) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wsum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) y[(size_t) t * ldy + r0 + r] = v;
        }
}
// y[t][r] = W[r] . x[t], F32 rows (the hyper-connections' 24 x 16384, the indexer's 64 x 4096): a block of NT a row and token
template <int NT>
__global__ void __launch_bounds__(NT) k_mvf(const float* __restrict__ W, int ncols, const float* __restrict__ x, int ldx, float* __restrict__ y,
                                             int ldy) {
    __shared__ float red[NT / 32];
    const float4* w = (const float4*) (W + (size_t) blockIdx.x * ncols);
    const float4* xx = (const float4*) (x + (size_t) blockIdx.y * ldx);
    float s = 0.f;
#pragma unroll 4
    for (int c = threadIdx.x; c < (ncols >> 2); c += NT) {
        const float4 a = __ldg(w + c), b = __ldg(xx + c);
        s = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, s))));
    }
    s = bsum<NT / 32>(s, red);
    if (threadIdx.x == 0) y[(size_t) blockIdx.y * ldy + blockIdx.x] = s;
}
// BF16 rows (the router), a row a warp, blocks of 4 warps: more of the card for 2 MB
__global__ void __launch_bounds__(128) k_mvb1(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, int ldx,
                                              float* __restrict__ y, int ldy, Comb B) {   // B: its blocks behind the rows'
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (B.mix && r0 >= nrows) { B.run(blockIdx.y); return; }
    if (r0 >= nrows) return;
    const int nc4 = ncols >> 2;
    const uint2* w = (const uint2*) (W + (size_t) r0 * ncols);
    const float4* xx = (const float4*) (x + (size_t) blockIdx.y * ldx);
    float s0 = 0.f;
#pragma unroll 8
    for (int c = lane; c < nc4; c += 32) {
        const uint2 a = __ldg(w + c);
        const float4 v = __ldg(xx + c);
        s0 = fmaf(__uint_as_float(a.x << 16), v.x, s0), s0 = fmaf(__uint_as_float(a.x & 0xffff0000u), v.y, s0);
        s0 = fmaf(__uint_as_float(a.y << 16), v.z, s0), s0 = fmaf(__uint_as_float(a.y & 0xffff0000u), v.w, s0);
    }
    s0 = wsum(s0);
    if (lane == 0) y[(size_t) blockIdx.y * ldy + r0] = s0;
}
// BF16 rows (the router): 2 rows a warp
__global__ void __launch_bounds__(256) k_mvb(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, int ldx,
                                             float* __restrict__ y, int ldy) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    if (r0 >= nrows) return;
    const int nc4 = ncols >> 2;
    const uint2* w = (const uint2*) (W + (size_t) r0 * ncols);
    const float4* xx = (const float4*) (x + (size_t) blockIdx.y * ldx);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
    for (int c = lane; c < nc4; c += 32) {
        const uint2 a = __ldg(w + c), b = __ldg(w + nc4 + c);
        const float4 v = __ldg(xx + c);
        s0 = fmaf(__uint_as_float(a.x << 16), v.x, s0), s0 = fmaf(__uint_as_float(a.x & 0xffff0000u), v.y, s0);
        s0 = fmaf(__uint_as_float(a.y << 16), v.z, s0), s0 = fmaf(__uint_as_float(a.y & 0xffff0000u), v.w, s0);
        s1 = fmaf(__uint_as_float(b.x << 16), v.x, s1), s1 = fmaf(__uint_as_float(b.x & 0xffff0000u), v.y, s1);
        s1 = fmaf(__uint_as_float(b.y << 16), v.z, s1), s1 = fmaf(__uint_as_float(b.y & 0xffff0000u), v.w, s1);
    }
    s0 = wsum(s0), s1 = wsum(s1);
    if (lane == 0) {
        float* o = y + (size_t) blockIdx.y * ldy + r0;
        o[0] = s0;
        if (r0 + 1 < nrows) o[1] = s1;
    }
}

// ------------------------------------------------------------------ hyper-connections. st: [t][4 streams][4096]; rs[t]: 1 / the rms of its 16384
// values; mix[t][24] = fn . streams; hw[t][20]: post (4), then comb[dst + 4 src] (16) for the write that follows the sublayer
__global__ void __launch_bounds__(BN) k_start(const float* __restrict__ emb, float* __restrict__ st, float* __restrict__ rs, float eps, float* __restrict__ hw = nullptr) {
    __shared__ float red[BW];
    if (hw && threadIdx.x < 4) hw[(size_t) blockIdx.x * HWN + HWN - 4 + threadIdx.x] = threadIdx.x ? 0.f : 1.f;   // V4.1's first read: the first stream
    const int t = blockIdx.x;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const int i = threadIdx.x + BN * j;
        const float e = emb[(size_t) t * N + i];
#pragma unroll
        for (int h = 0; h < HC; ++h) st[(size_t) t * HC * N + h * N + i] = e;
        ss = fmaf(e, e, ss);
    }
    ss = bsum<BW>(ss, red);
    if (threadIdx.x == 0) rs[t] = rsqrtf(ss / N + eps);
}
// the write: streams[dst] = post[dst] (card 0's part + card 1's) + sum_src comb[dst, src] streams[src]
__device__ __forceinline__ void hc_write(const float (&full)[PN], float* __restrict__ st, const float* __restrict__ hw, float* __restrict__ rs,
                                         float eps, float* red) {
    float w[20];
#pragma unroll
    for (int i = 0; i < 20; ++i) w[i] = __ldg(hw + i);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const int i = threadIdx.x + BN * j;
        const float a = st[i], b = st[N + i], c = st[2 * N + i], d = st[3 * N + i];
#pragma unroll
        for (int h = 0; h < HC; ++h) {
            const float v = fmaf(w[16 + h], d, fmaf(w[12 + h], c, fmaf(w[8 + h], b, fmaf(w[4 + h], a, w[h] * full[j]))));
            st[h * N + i] = v;
            ss = fmaf(v, v, ss);
        }
    }
    ss = bsum<BW>(ss, red);
    if (threadIdx.x == 0) *rs = rsqrtf(ss / (HC * N) + eps);
}
struct Parts { const float* p[NC]; };
__global__ void __launch_bounds__(BN) k_join(Parts P, float* __restrict__ st,
                                               const float* __restrict__ hw, float* __restrict__ rs, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    float full[PN];
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        float v = P.p[0][t * N + threadIdx.x + BN * j];
#pragma unroll
        for (int c = 1; c < NC; ++c) v += P.p[c][t * N + threadIdx.x + BN * j];
        full[j] = v;
    }
    hc_write(full, st + t * HC * N, hw + t * HWN, rs + t, eps, red);
}
// the same with the other card's part from this card's inbox as it arrives; c: this card. X: this card's part goes to the other card first
// (neighbouring words in one go: a product's rows by themselves, 8 bytes each over PCIe, take 30 us)
#ifndef DS41
__global__ void __launch_bounds__(1024) k_join_x(const float* __restrict__ part, unsigned long long* in, unsigned tag, int c, float* __restrict__ st,
                                                 const float* __restrict__ hw, float* __restrict__ rs, float eps, Send X) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const int id = threadIdx.x;
    volatile unsigned long long* o = in + t * (N / 2) + id;
    float mine[4], full[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) mine[j] = part[t * N + id + 1024 * j];
    if (X.to) X.put(t, id, mine[0], mine[2]), X.put(t, id + 1024, mine[1], mine[3]);
    x_wait(o, tag, full[0], full[2]), x_wait(o + 1024, tag, full[1], full[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) full[j] = c ? full[j] + r24(mine[j]) : r24(mine[j]) + full[j];
    hc_write(full, st + t * HC * N, hw + t * 20, rs + t, eps, red);
}
#endif
// the read: x[t] = rms(sum_h pre_h streams[h]) * nw; hw gets post and the Sinkhorn-normalized comb. xh / xs (the FFN's): x in f16
// divided by 2^k so its largest value lies in [0.5, 1), and 2^k
#ifndef DS41
__global__ void __launch_bounds__(1024) k_hc_read(const float* __restrict__ st, const float* __restrict__ mix, const float* __restrict__ rs,
                                                  const float* __restrict__ base, const float* __restrict__ scale, const float* __restrict__ nw,
                                                  float* __restrict__ x, __half* __restrict__ xh, float* __restrict__ xs, float* __restrict__ hw,
                                                  float eps, float heps, int iters, uint32_t* __restrict__ hx = nullptr, uint32_t tag = 0) {   // hx: xh for the host, tag << 16 | bits
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const float r = rs[t];
    const float* m = mix + t * NMIX;
    float pre[4], v[4], ss = 0.f;
#pragma unroll
    for (int h = 0; h < HC; ++h) pre[h] = sigm(m[h] * r * scale[0] + base[h]) + heps;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float* s = st + t * HC * N + tid + 1024 * j;
        v[j] = fmaf(pre[3], s[3 * N], fmaf(pre[2], s[2 * N], fmaf(pre[1], s[N], pre[0] * s[0])));
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(bsum<32>(ss, red) / N + eps);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * sc * nw[tid + 1024 * j];
        x[t * N + tid + 1024 * j] = v[j];
        mx = fmaxf(mx, fabsf(v[j]));
    }
    if (xh) {
        mx = bmax<32>(mx, red);
        const int e = (int) ((__float_as_uint(mx) >> 23) & 255) - 126;   // 2^e > mx >= 2^(e - 1)
        const float inv = __uint_as_float((uint32_t) (127 - e) << 23);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half f = __float2half_rn(v[j] * inv);
            xh[t * N + tid + 1024 * j] = f;
            if (hx) hx[t * N + tid + 1024 * j] = tag << 16 | __half_as_ushort(f);
        }
        if (tid == 0) xs[t] = __uint_as_float((uint32_t) (127 + e) << 23);
    }
    if (iters > 0 && tid < 32) hc_comb(m, r, base, scale, hw + t * 20, heps, iters);
}
#endif
// a window between two sublayers in one kernel: the cards' join, the 24 mixes and the streams' reading for the next one. A token is PB
// blocks of NT threads; what all of them need (the mixes, the sums of squares, the largest value) goes through words of the card's memory
// that carry their own "ready" (tag << 32 | a float), added in the same order everywhere. A token's blocks have to be on the card together:
// a P100 has room for 448, blocks are handed out token by token. Wt: the rows of fn by groups of 32 columns, [group][6][32] float4
constexpr int HcG = 64 * 32 + 64 * 2;   // words of a token
struct HcIn {
    const float* p[NC] = {};                    // the NC parts in card order (p[0] null: no join, the streams are ready), or
    unsigned long long* in = nullptr;           // p[0] this card's part and the other's words from the inbox (NC == 2)
    unsigned tag = 0;
    int c = 0;
    Send X{};
    bool far = false;                           // the inbox lies in the host's RAM
};
__device__ __forceinline__ float g_wait(volatile unsigned long long* o, unsigned tag) {
    unsigned long long w = *o;
    if ((unsigned) (w >> 32) != tag) {
        const long long t0 = clock64();
        do {
            w = *o;
            if (clock64() - t0 > 40000000000LL) __trap();
        } while ((unsigned) (w >> 32) != tag);
    }
    return __uint_as_float((unsigned) w);
}
__device__ __forceinline__ void g_put(volatile unsigned long long* o, unsigned tag, float v) { *o = (unsigned long long) tag << 32 | __float_as_uint(v); }
template <int PB, int NT>
__global__ void __launch_bounds__(NT) k_hc_step(HcIn I, float* __restrict__ st, const float* __restrict__ hw, float* __restrict__ rs, const float* __restrict__ Wt,
                                                 const float* __restrict__ base, const float* __restrict__ scale, const float* __restrict__ nw, float* __restrict__ mix,
                                                 float* __restrict__ x, __half* __restrict__ xh, float* __restrict__ xs, float eps, float heps, unsigned long long* g,
                                                 unsigned tag, uint32_t* __restrict__ hx, uint32_t hxtag) {
    constexpr int P = N / PB, HF = P / 2, HT = 4 * P / NT, NW = NT / 32, RW = NW < PB ? NW : PB;   // positions a block: HF and the HF half a row on; streams a thread; warps that read words
    __shared__ float S[HC][P], full[P], red[NW][32], fin[32];
    const size_t t = blockIdx.y;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, j = tid & (P - 1), h0 = (tid / P) * HT;
    const int i = b * HF + (j & (HF - 1)) + (j >= HF ? N / 2 : 0);
    volatile unsigned long long* g0 = g + t * HcG;
    volatile unsigned long long* g1 = g0 + 64 * 32;
    float* s = st + t * HC * N + i;
    float v[HT], ss = 0.f;
#pragma unroll
    for (int k = 0; k < HT; ++k) v[k] = s[(h0 + k) * N];
    if (I.p[0]) {
        const size_t q = t * N + i;
        if (I.in) {
            if (tid < HF) {
                const float a = I.p[0][q], c = I.p[0][q + N / 2];
                if (I.X.to) I.X.put(t, i, a, c);
                float oa, oc;
                x_wait(I.in + t * (N / 2) + i, I.tag, oa, oc);
                full[tid] = I.c ? oa + r24(a) : r24(a) + oa, full[tid + HF] = I.c ? oc + r24(c) : r24(c) + oc;
            }
        } else if (tid < P) {
            float v = I.p[0][q];
#pragma unroll
            for (int c = 1; c < NC; ++c) v += I.p[c][q];
            full[tid] = v;
        }
#pragma unroll
        for (int k = 0; k < HT; ++k) S[h0 + k][j] = v[k];
        __syncthreads();
        const float* w = hw + t * 20;
        const float f = full[j], a0 = S[0][j], a1 = S[1][j], a2 = S[2][j], a3 = S[3][j];
#pragma unroll
        for (int k = 0; k < HT; ++k) {
            const int h = h0 + k;
            v[k] = fmaf(w[16 + h], a3, fmaf(w[12 + h], a2, fmaf(w[8 + h], a1, fmaf(w[4 + h], a0, w[h] * f))));
            s[h * N] = v[k];
            ss = fmaf(v[k], v[k], ss);
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < HT; ++k) S[h0 + k][j] = v[k];
    // the mixes' parts: 24 sums over a warp in 27 shuffles, lane l ends with sum 3 (l >> 2) + (l & 3), lane 3 with the squares
    float m[24];
#pragma unroll
    for (int r = 0; r < 24; ++r) m[r] = 0.f;
#pragma unroll
    for (int k = 0; k < HT; ++k) {
        const int c = (h0 + k) * N + i;
        const float4* w = (const float4*) Wt + (size_t) (c >> 5) * 192 + (c & 31);
#pragma unroll
        for (int q = 0; q < 6; ++q) {
            const float4 a = __ldg(w + 32 * q);
            m[4 * q] = fmaf(a.x, v[k], m[4 * q]), m[4 * q + 1] = fmaf(a.y, v[k], m[4 * q + 1]);
            m[4 * q + 2] = fmaf(a.z, v[k], m[4 * q + 2]), m[4 * q + 3] = fmaf(a.w, v[k], m[4 * q + 3]);
        }
    }
#pragma unroll
    for (int z = 0; z < 3; ++z) {
        const int n = 12 >> z, o = 16 >> z;
        const bool up = lane & o;
#pragma unroll
        for (int r = 0; r < n; ++r) m[r] = (up ? m[r + n] : m[r]) + __shfl_xor_sync(0xffffffffu, up ? m[r] : m[r + n], o);
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) m[r] += __shfl_xor_sync(0xffffffffu, m[r], 1), m[r] += __shfl_xor_sync(0xffffffffu, m[r], 2);
    ss = wsum(ss);
    const int lk = lane & 3;
    const bool has = lk < 3 || lane == 3;
    red[wp][lane] = lk == 0 ? m[0] : lk == 1 ? m[1] : lk == 2 ? m[2] : ss;
    __syncthreads();
    auto fold = [&](int n) {
        float a = red[0][lane];
#pragma unroll
        for (int q = 1; q < NW; ++q) if (q < n) a += red[q][lane];
        return a;
    };
    if (wp == 0 && has) g_put(g0 + b * 32 + lane, tag, fold(NW));
    __syncthreads();
    if (wp < RW) {
        float a = 0.f;
        if (has)
#pragma unroll
            for (int q = 0; q < PB / RW; ++q) a += g_wait(g0 + (wp * (PB / RW) + q) * 32 + lane, tag);
        red[wp][lane] = a;
    }
    __syncthreads();
    if (wp == 0) {
        const float a = fold(RW);
        fin[lane] = a;
        if (b == 0 && lk < 3) mix[t * NMIX + 3 * (lane >> 2) + lk] = a;
    }
    __syncthreads();
    const float r = I.p[0] ? rsqrtf(fin[3] / (HC * N) + eps) : rs[t];
    if (I.p[0] && b == 0 && tid == 0) rs[t] = r;
    // the streams' reading
    float y = 0.f, sq = 0.f, mx = 0.f;
    if (tid < P) {
        const float p0 = sigm(fin[0] * r * scale[0] + base[0]) + heps, p1 = sigm(fin[1] * r * scale[0] + base[1]) + heps;
        const float p2 = sigm(fin[2] * r * scale[0] + base[2]) + heps, p3 = sigm(fin[4] * r * scale[0] + base[3]) + heps;
        y = fmaf(p3, S[3][j], fmaf(p2, S[2][j], fmaf(p1, S[1][j], p0 * S[0][j])));
        sq = y * y;
        y *= nw[i];
        mx = fabsf(y);
        sq = wsum(sq), mx = wmax(mx);
        if (lane < 2) red[wp][lane] = lane ? mx : sq;
    }
    __syncthreads();
    if (tid < 2) {
        float a = red[0][lane];
#pragma unroll
        for (int q = 1; q < P / 32; ++q) a = lane ? fmaxf(a, red[q][1]) : a + red[q][0];
        g_put(g1 + b * 2 + lane, tag, a);
    }
    if (tid < 2 * PB) {   // squares: the first PB threads, largest values: the next
        const int e = tid / PB;
        const float a = g_wait(g1 + (tid % PB) * 2 + e, tag);
        S[e][tid % PB] = a;
    }
    __syncthreads();
    if (wp < 2) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < PB; q += 32) if (lane + q < PB) a = wp ? fmaxf(a, S[1][lane + q]) : a + S[0][lane + q];
        a = wp ? wmax(a) : wsum(a);
        if (lane == 0) fin[wp] = a;
    }
    __syncthreads();
    if (tid >= P) return;
    const float sc = rsqrtf(fin[0] / N + eps);
    y *= sc;
    x[t * N + i] = y;
    if (xh) {
        const float top = fin[1] * sc * 1.000001f;
        const int e = (int) ((__float_as_uint(top) >> 23) & 255) - 126;   // 2^e > top >= 2^(e - 1)
        const __half f = __float2half_rn(y * __uint_as_float((uint32_t) (127 - e) << 23));
        xh[t * N + i] = f;
        if (hx) hx[t * N + i] = hxtag << 16 | __half_as_ushort(f);
        if (b == 0 && tid == 0) xs[t] = __uint_as_float((uint32_t) (127 + e) << 23);
    }
}
// woven rows of fn back to plain ones (a chunk's sgemm): 256 float4 a block
__global__ void k_unweave(const float4* __restrict__ Wt, float* __restrict__ W) {
    const int n = blockIdx.x * 256 + threadIdx.x, c = n / 192 * 32 + (n & 31), r = (n >> 5) % 6 * 4;
    const float4 v = Wt[n];
    W[(size_t) r * HC * N + c] = v.x, W[(size_t) (r + 1) * HC * N + c] = v.y, W[(size_t) (r + 2) * HC * N + c] = v.z, W[(size_t) (r + 3) * HC * N + c] = v.w;
}
// post and comb by themselves, beside what the sublayer computes (they are needed only when it is done): a warp a token
__global__ void k_hc_comb(const float* __restrict__ mix, const float* __restrict__ rs, const float* __restrict__ base, const float* __restrict__ scale,
                          float* __restrict__ hw, float heps, int iters) {
    const size_t t = blockIdx.x;
    hc_comb(mix + t * NMIX, rs[t], base, scale, hw + t * HWN, heps, iters);
}
// the last read before the output matrix: x[t] = rms(sum_h pre_h streams[h]) * nw, 4 mixing values, no Sinkhorn
#ifndef DS41
__global__ void __launch_bounds__(1024) k_hc_head(const float* __restrict__ st, const float* __restrict__ mix, const float* __restrict__ rs,
                                                  const float* __restrict__ base, const float* __restrict__ scale, const float* __restrict__ nw,
                                                  float* __restrict__ x, float eps, float heps) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const float r = rs[t];
    float pre[4], v[4], ss = 0.f;
#pragma unroll
    for (int h = 0; h < HC; ++h) pre[h] = sigm(mix[t * HC + h] * r * scale[0] + base[h]) + heps;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float* s = st + t * HC * N + threadIdx.x + 1024 * j;
        v[j] = fmaf(pre[3], s[3 * N], fmaf(pre[2], s[2 * N], fmaf(pre[1], s[N], pre[0] * s[0])));
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = rsqrtf(bsum<32>(ss, red) / N + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[t * N + threadIdx.x + 1024 * j] = v[j] * sc * nw[threadIdx.x + 1024 * j];
}
#endif

// ------------------------------------------------------------------ attention: the K = V rows, the compressors' states
struct Ring {   // rows by position: row(p) = base + ((p + add) & mask) * width
    int add, mask;
    __device__ __forceinline__ size_t operator()(int p) const { return (size_t) (unsigned) ((p + add) & mask); }
};
struct AttSrc {   // where a layer's rows lie (a small ring a layer for windows, a chunk's own buffers otherwise)
    __half* kv;            // raw K = V [512]
    float *ck, *cs;        // the compressor's values and scores (CSA: [1024] = the block's part for the next block | for its own; HCA [512])
    float *ik, *is;        // the indexer's [256]
    Ring rk, rc;
};
// ay[t] = q_a 1024 | kv 512 | compressor kv CW | gate CW | indexer kv 256 | gate 256 -> qr[t] and the rows of position p0 + t
__global__ void __launch_bounds__(512) k_att_prep(const float* __restrict__ ay, int lda, const float* __restrict__ qn, const float* __restrict__ kn,
                                                  const float* __restrict__ freq, const float* __restrict__ ape, const float* __restrict__ iape,
                                                  int ratio, int p0, float* __restrict__ qr, AttSrc A, float eps) {
    __shared__ float red[16];
    const int t = blockIdx.x, tid = threadIdx.x, p = p0 + t;
    const float* y = ay + (size_t) t * lda;
    {
        const float a = y[tid], b = y[tid + 512];
        const float sc = rsqrtf(bsum<16>(fmaf(b, b, a * a), red) / QR + eps);
        qr[(size_t) t * QR + tid] = a * sc * qn[tid], qr[(size_t) t * QR + tid + 512] = b * sc * qn[tid + 512];
    }
    y += QR;
    {
        float a = y[tid];
        const float sc = rsqrtf(bsum<16>(a * a, red) / HD + eps);
        a = a * sc * kn[tid];
        if (tid >= HD - RD) {
            const float o = __shfl_xor_sync(0xffffffffu, a, 1);
            float c0 = tid & 1 ? o : a, c1 = tid & 1 ? a : o;
            rot(c0, c1, (float) p, freq[(tid - (HD - RD)) >> 1], false);
            a = tid & 1 ? c1 : c0;
        }
        A.kv[A.rk(p) * HD + tid] = __float2half_rn(a);
    }
    if (!ratio) return;
    y += HD;
    const int cw = ratio == R4 ? 2 * HD : HD, m = p % ratio;
    const size_t r = A.rc(p);
    for (int i = tid; i < cw; i += 512) A.ck[r * cw + i] = y[i], A.cs[r * cw + i] = y[cw + i] + ape[(size_t) m * cw + i];
    if (ratio == R4 && tid < 2 * ID) {
        y += 2 * cw;
        A.ik[r * 2 * ID + tid] = y[tid], A.is[r * 2 * ID + tid] = y[2 * ID + tid] + iape[(size_t) m * 2 * ID + tid];
    }
}
// the compressed rows of the blocks that end in positions p0 .. p0 + T - 1 (grid: the most there can be): a channel a thread, softmax
// over the block's rows (ratio 4: the previous block's first half too), rms norm * w, RoPE at the block's first position
template <int D, int RATIO>
__global__ void __launch_bounds__(D) k_compress(const float* __restrict__ ck, const float* __restrict__ cs, Ring rc, int p0, int T,
                                                const float* __restrict__ w, const float* __restrict__ freq, __half* __restrict__ out, float eps) {
    __shared__ float red[16];
    const int b = p0 / RATIO + blockIdx.x, tid = threadIdx.x;   // block b ends at (b + 1) RATIO - 1 >= p0
    if ((b + 1) * RATIO > p0 + T) return;
    float v = 0.f;
    if (RATIO == R4) {
        float s[8], k[8], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = (b - 1) * 4 + j;
            const size_t at = rc(p) * 2 * D + (j < 4 ? 0 : D) + tid;
            const bool in = p >= 0;
            s[j] = in ? cs[at] : -INFINITY, k[j] = in ? ck[at] : 0.f;
            mx = fmaxf(mx, s[j]);
        }
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = expf(s[j] - mx), sum += s[j];
        const float inv = 1.f / sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) v = fmaf(k[j], s[j] * inv, v);
    } else {
        float mx = -INFINITY;
        for (int j = 0; j < RATIO; ++j) mx = fmaxf(mx, cs[rc(b * RATIO + j) * D + tid]);
        float sum = 0.f;
        for (int j = 0; j < RATIO; ++j) {
            const size_t at = rc(b * RATIO + j) * D + tid;
            const float e = expf(cs[at] - mx);
            sum += e, v = fmaf(ck[at], e, v);
        }
        v *= 1.f / sum;
    }
    const float sc = rsqrtf(bsum<D / 32>(v * v, red) / D + eps);
    v = v * sc * w[tid];
    if (tid >= D - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, v, 1);
        float c0 = tid & 1 ? o : v, c1 = tid & 1 ? v : o;
        rot(c0, c1, (float) (b * RATIO), freq[(tid - (D - RD)) >> 1], false);
        v = tid & 1 ? c1 : c0;
    }
    out[(size_t) b * D + tid] = __float2half_rn(v);
}
// the queries in place: rms norm of a head (NORM; no weight), RoPE on its last 64 dimensions: a warp a head of D
template <int D, bool NORM>
__global__ void __launch_bounds__(256) k_q(float* __restrict__ q, int heads, int p0, const float* __restrict__ freq, float eps) {
    const int lane = threadIdx.x & 31, h = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
    if (h >= heads) return;
    constexpr int L = D / 32;   // a lane's consecutive dimensions
    float* x = q + ((size_t) t * heads + h) * D + lane * L;
    float v[L], ss = 0.f;
#pragma unroll
    for (int i = 0; i < L; ++i) v[i] = x[i], ss = fmaf(v[i], v[i], ss);
    if (NORM) {
        const float sc = rsqrtf(wsum(ss) / D + eps);
#pragma unroll
        for (int i = 0; i < L; ++i) v[i] *= sc;
    }
    if (lane * L >= D - RD)
#pragma unroll
        for (int i = 0; i < L; i += 2) rot(v[i], v[i + 1], (float) (p0 + t), freq[(lane * L + i - (D - RD)) >> 1], false);
#pragma unroll
    for (int i = 0; i < L; ++i) x[i] = v[i];
}

// the same with a head over 4 warps (4 dimensions a thread), for a window. grid (heads, T)
__global__ void __launch_bounds__(HD / 4) k_qw(float* __restrict__ q, int heads, int p0, const float* __restrict__ freq, float eps) {
    __shared__ float red[4];
    const int tid = threadIdx.x, t = blockIdx.y, d = tid * 4;
    float4* x = (float4*) (q + ((size_t) t * heads + blockIdx.x) * HD) + tid;
    float4 v = *x;
    const float sc = V41 ? 1.f : rsqrtf(bsum<4>(fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x))), red) / HD + eps);   // (V4.1's queries have no norm)
    v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
    if (d >= HD - RD) {
        const float2 f = *(const float2*) (freq + ((d - (HD - RD)) >> 1));
        rot(v.x, v.y, (float) (p0 + t), f.x, false), rot(v.z, v.w, (float) (p0 + t), f.y, false);
    }
    *x = v;
}

// ------------------------------------------------------------------ the indexer: score[t][b] = sum_h w[t][h] relu(q[t][h] . k[b]) / sqrt(128 * 64)
// for the blocks complete at p0 + t; a thread a key, its 128 values in registers; grid (keys / 128, T)
__global__ void __launch_bounds__(128) k_idx_score(const float* __restrict__ q, const float* __restrict__ w, const __half* __restrict__ Ki, int p0,
                                                   int t0, int ld, float* __restrict__ score, int ratio = R4) {
    const int b = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y, n = (p0 + t0 + t + 1) / ratio;
    if (blockIdx.x * 128 >= (unsigned) n) return;
    __shared__ __align__(16) float qs[2][ID][4];   // 4 heads of a step, double buffered
    float k[ID];
    if (b < n)
#pragma unroll
        for (int i = 0; i < ID / 8; ++i) {
            const uint4 u = __ldg((const uint4*) (Ki + (size_t) b * ID) + i);
            const float2 f0 = __half22float2(as_h2(u.x)), f1 = __half22float2(as_h2(u.y)), f2 = __half22float2(as_h2(u.z)), f3 = __half22float2(as_h2(u.w));
            k[8 * i] = f0.x, k[8 * i + 1] = f0.y, k[8 * i + 2] = f1.x, k[8 * i + 3] = f1.y;
            k[8 * i + 4] = f2.x, k[8 * i + 5] = f2.y, k[8 * i + 6] = f3.x, k[8 * i + 7] = f3.y;
        }
    else
#pragma unroll
        for (int i = 0; i < ID; ++i) k[i] = 0.f;
    const float* qt = q + (size_t) (t0 + t) * IH * ID;
    const float* wt = w + (size_t) (t0 + t) * IH;
    float s = 0.f;
    auto stage = [&](int h, int buf) {
        for (int j = 0; j < 4; ++j) qs[buf][threadIdx.x][j] = __ldg(qt + (size_t) (h + j) * ID + threadIdx.x);
    };
    stage(0, 0);
    for (int h = 0; h < IH; h += 4) {
        const int buf = (h >> 2) & 1;
        __syncthreads();
        if (h + 4 < IH) stage(h + 4, buf ^ 1);
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int i = 0; i < ID; ++i) {
            const float4 v = *(const float4*) qs[buf][i];
            d0 = fmaf(v.x, k[i], d0), d1 = fmaf(v.y, k[i], d1), d2 = fmaf(v.z, k[i], d2), d3 = fmaf(v.w, k[i], d3);
        }
        s = fmaf(fmaxf(d0, 0.f), wt[h], s), s = fmaf(fmaxf(d1, 0.f), wt[h + 1], s);
        s = fmaf(fmaxf(d2, 0.f), wt[h + 2], s), s = fmaf(fmaxf(d3, 0.f), wt[h + 3], s);
    }
    if (b < n) score[(size_t) t * ld + b] = s;
}
// 8 sums over a warp's lanes at once: every step halves the values a lane still holds, 9 shuffles instead of 40. Lane l gets the sum
// number l >> 2 (the four lanes that share it the same bits)
__device__ __forceinline__ float wsum8(const float (&v)[8]) {
    const int l = threadIdx.x;
    float a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = (l & 16 ? v[i + 4] : v[i]) + __shfl_xor_sync(0xffffffffu, l & 16 ? v[i] : v[i + 4], 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) b[i] = (l & 8 ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, l & 8 ? a[i] : a[i + 2], 8);
    float c = (l & 4 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, l & 4 ? b[0] : b[1], 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    return c + __shfl_xor_sync(0xffffffffu, c, 1);
}
// the same scores for the few blocks of a window's tokens: a warp keeps 8 heads' queries in registers (a lane 4 dimensions) and walks
// keys, the block's 8 warps hold the 64 heads. At most KIB keys a block. grid (B, T)
constexpr int KIB = 256, HGN = IH / 8;   // (V4.1's 32 heads: 4 warps)
__global__ void __launch_bounds__(32 * HGN) k_idx_score_w(const float* __restrict__ q, const float* __restrict__ w, const __half* __restrict__ Ki, int p0,
                                                     int t0, int ld, float* __restrict__ score, int ratio = R4) {
    __shared__ float part[HGN][KIB];
    const int t = blockIdx.y, n = (p0 + t0 + t + 1) / ratio, lane = threadIdx.x & 31, hg = threadIdx.x >> 5, B = gridDim.x;
    const float* qt = q + ((size_t) (t0 + t) * IH + hg * 8) * ID + 4 * lane;
    float4 qv[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) qv[h] = __ldg((const float4*) (qt + h * ID));
    const float wt = __ldg(w + (size_t) (t0 + t) * IH + hg * 8 + (lane >> 2));
    int i = 0;
    for (int b = blockIdx.x; b < n; b += 2 * B, i += 2) {
        uint2 u[2];
        u[0] = __ldg((const uint2*) (Ki + (size_t) b * ID) + lane), u[1] = b + B < n ? __ldg((const uint2*) (Ki + (size_t) (b + B) * ID) + lane) : make_uint2(0, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 x = __half22float2(as_h2(u[j].x)), y = __half22float2(as_h2(u[j].y));
            float v[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) v[h] = fmaf(qv[h].w, y.y, fmaf(qv[h].z, y.x, fmaf(qv[h].y, x.y, qv[h].x * x.x)));
            float r = fmaxf(wsum8(v), 0.f) * wt;
            r += __shfl_xor_sync(0xffffffffu, r, 4), r += __shfl_xor_sync(0xffffffffu, r, 8), r += __shfl_xor_sync(0xffffffffu, r, 16);
            if (lane == 0) part[hg][i + j] = r;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < i; j += 32 * HGN) {
        const int b = blockIdx.x + j * B;
        if (b >= n) break;
        float a = part[0][j];
#pragma unroll
        for (int g = 1; g < HGN; ++g) a += part[g][j];
        score[(size_t) t * ld + b] = a;
    }
}
__device__ __forceinline__ unsigned fkey(float f) {   // order-preserving: larger float, larger key
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// the ITOP best blocks of a token as a list of ascending block numbers (ties: the earlier ones): m5n's sampled bound, radix select and
// scan. A block of 1024 a token; tokens with at most ITOP blocks get no list (they see them all)
constexpr int TKS = 2048, TKC = 16384, TKMIN = 16384;
template <class KeyAt, class PosAt>
__device__ __forceinline__ void tk_select_list(KeyAt key_at, PosAt pos_at, int n, int* __restrict__ out) {
    __shared__ unsigned hist[256], above_s[256];
    __shared__ unsigned pre_s, need_s, nxt_s[2];
    __shared__ int wcnt[32], wcnt2[32];
    if (threadIdx.x == 0) pre_s = 0, need_s = ITOP;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned pre = pre_s, mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const unsigned key = key_at(p);
            if ((key & mask) == pre) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 256) {   // the bin in which the count from the top reaches need: a thread a bin
            const unsigned h = hist[threadIdx.x];
            const int ln = threadIdx.x & 31, wp = threadIdx.x >> 5;
            unsigned a = h;
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, a, o);
                if (ln + o < 32) a += u;
            }
            if (ln == 0) wcnt[wp] = (int) a;
            __syncwarp(0xffffffffu);
            above_s[threadIdx.x] = a - h;
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            unsigned a = above_s[threadIdx.x];
            for (int i = (threadIdx.x >> 5) + 1; i < 8; ++i) a += (unsigned) wcnt[i];
            const unsigned h = hist[threadIdx.x], need = need_s;
            if (a < need && a + h >= need) nxt_s[0] = pre | ((unsigned) threadIdx.x << shift), nxt_s[1] = need - a;
        }
        __syncthreads();
        if (threadIdx.x == 0) pre_s = nxt_s[0], need_s = nxt_s[1];
        __syncthreads();
    }
    const unsigned Tt = pre_s;
    const int quota = (int) need_s;
    int base_gt = 0, base_eq = 0;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int base = 0; base < n; base += blockDim.x) {
        const int p = base + threadIdx.x;
        const unsigned key = p < n ? key_at(p) : 0u;
        const bool gt = p < n && key > Tt, eq = p < n && key == Tt;
        const unsigned mg = __ballot_sync(0xffffffffu, gt), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wcnt[w] = __popc(mg), wcnt2[w] = __popc(me);
        __syncthreads();
        int bg = 0, be = 0, tg = 0, te = 0;
        for (int i = 0; i < 32; ++i) {
            if (i < w) bg += wcnt[i], be += wcnt2[i];
            tg += wcnt[i], te += wcnt2[i];
        }
        const int rg = base_gt + bg + __popc(mg & ((1u << lane) - 1u));
        const int re = base_eq + be + __popc(me & ((1u << lane) - 1u));
        if (gt || (eq && re < quota)) out[rg + min(re, quota)] = pos_at(p);
        base_gt += tg, base_eq += te;
        __syncthreads();
    }
}
__global__ void __launch_bounds__(1024) k_topk(const float* __restrict__ score, int ld, int p0, int t0, int* __restrict__ list,
                                               unsigned* __restrict__ cand, int ratio = R4) {
    __shared__ unsigned smp[TKS];
    __shared__ int wc[8 * 32], we[8 * 32];
    __shared__ int tot_s[2];
    const int qi = blockIdx.x, tok = t0 + qi, n = (p0 + tok + 1) / ratio;
    if (n <= ITOP) return;
    const float* sc = score + (size_t) qi * ld;
    int* out = list + (size_t) tok * ITOP;
    auto full_key = [sc](int p) { return fkey(sc[p]); };
    auto full_pos = [](int p) { return p; };
    if (n < TKMIN) {
        tk_select_list(full_key, full_pos, n, out);
        return;
    }
    for (int s = threadIdx.x; s < TKS; s += blockDim.x) smp[s] = fkey(sc[(int) ((long long) s * n / TKS)]);
    __syncthreads();
    for (int k = 2; k <= TKS; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = threadIdx.x; t < TKS / 2; t += blockDim.x) {
                const int i = 2 * j * (t / j) + (t % j), l = i + j;
                const unsigned a = smp[i], b = smp[l];
                if ((a > b) == ((i & k) == 0)) smp[i] = b, smp[l] = a;
            }
            __syncthreads();
        }
    const int R = min(TKS, 2 * ((ITOP * TKS + n - 1) / n) + 8);
    const unsigned tlo = smp[TKS - R];
    unsigned* ck = cand + (size_t) qi * 2 * TKC;
    int* cp = reinterpret_cast<int*>(ck + TKC);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int bgt = 0, beq = 0;
    bool ovf = false;
    for (int b0 = 0; b0 < n; b0 += 8 * 1024) {
        unsigned kk[8], mg[8], me[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = b0 + j * 1024 + threadIdx.x;
            kk[j] = p < n ? fkey(sc[p]) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool in = b0 + j * 1024 + (int) threadIdx.x < n;
            mg[j] = __ballot_sync(0xffffffffu, in && kk[j] > tlo);
            me[j] = __ballot_sync(0xffffffffu, in && kk[j] == tlo);
        }
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < 8; ++j) wc[j * 32 + w] = __popc(mg[j]), we[j * 32 + w] = __popc(me[j]);
        __syncthreads();
        if (w < 2) {
            int* c = w ? we : wc;
            int v[8], s = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = c[lane * 8 + e], s += v[e];
            int incl = s;
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += u;
            }
            int ex = incl - s;
#pragma unroll
            for (int e = 0; e < 8; ++e) c[lane * 8 + e] = ex, ex += v[e];
            if (lane == 31) tot_s[w] = incl;
        }
        __syncthreads();
        const int tg = tot_s[0], te = tot_s[1];
        if (bgt + tg + min(beq + te, ITOP) > TKC) {
            ovf = true;
            break;
        }
        const unsigned lt = (1u << lane) - 1u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int G = bgt + wc[j * 32 + w] + __popc(mg[j] & lt), E = beq + we[j * 32 + w] + __popc(me[j] & lt);
            if (((mg[j] >> lane) & 1u) || (((me[j] >> lane) & 1u) && E < ITOP)) {
                const int r = G + min(E, ITOP);
                ck[r] = kk[j], cp[r] = b0 + j * 1024 + threadIdx.x;
            }
        }
        bgt += tg, beq += te;
        __syncthreads();
    }
    const int base = bgt + min(beq, ITOP);
    if (ovf || bgt + beq < ITOP) {
        tk_select_list(full_key, full_pos, n, out);
        return;
    }
    tk_select_list([ck](int i) { return ck[i]; }, [cp](int i) { return cp[i]; }, base, out);
}

// ------------------------------------------------------------------ attention of a token's 32 heads over its keys: the raw window (at most 128
// positions, the oldest first), then its compressed blocks (all, or its list). One K = V row serves every head, so the scores
// and the sums are two small matrix products. S: [t][32 heads][ldS]
struct Keys {
    const __half* raw;
    Ring rk;
    const __half* comp;
    const int* list;   // [t][ITOP], used by tokens with more than ITOP blocks when lid
    int ratio, lid;
#ifdef DS41
    int lo = 0, end = -1, most = WIN;   // the drafter: its first row that holds something; its last one, which every token of a block sees; the rows a token sees
    __device__ __forceinline__ int last(int p) const { return end >= 0 ? end : p; }
    __device__ __forceinline__ int nraw(int p) const { return min(last(p) + 1 - lo, most); }
#else
    __device__ __forceinline__ int last(int p) const { return p; }
    __device__ __forceinline__ int nraw(int p) const { return min(p + 1, WIN); }
#endif
    __device__ __forceinline__ int ncomp(int p) const {
        if (!ratio) return 0;
        const int n = (p + 1) / ratio;
        return lid ? min(n, ITOP) : n;
    }
    __device__ __forceinline__ const __half* row(int p, int t, int i) const {   // key i of token t (at position p)
        const int nr = nraw(p);
        if (i < nr) return raw + rk(last(p) - nr + 1 + i) * HD;
        i -= nr;
        if (lid && (p + 1) / ratio > ITOP) i = list[(size_t) t * ITOP + i];
        return comp + (size_t) i * HD;
    }
};
// S = q . K / sqrt(512), in f16 pairs with f32 sums every 32 dimensions. A block: all 32 heads x 32 LK WK keys, so a key row is read once;
// a warp 8 heads, a lane 8 heads x LK keys. grid (key tiles, T). A chunk: <4, 2>; a window: <2, 1>, more and shorter blocks
constexpr float QSC = 0.25f;   // queries are held times this in f16
template <int LK, int WK>
__global__ void __launch_bounds__(128 * WK) k_att_s(const float* __restrict__ q, Keys K, int p0, int t0, float* __restrict__ S, int ldS) {
    constexpr int KB = 32 * LK * WK, TH = 128 * WK;
    __shared__ __align__(16) uint32_t ks[16 * KB];
    __shared__ __align__(16) uint32_t qs[16 * 32];
    const int t = t0 + blockIdx.y, p = p0 + t, k0 = blockIdx.x * KB, tid = threadIdx.x, lane = tid & 31, hg = (tid >> 5) & 3, wk = tid >> 7;
    const int nk = K.nraw(p) + K.ncomp(p);
    if (k0 >= nk) return;
    const uint4* r[LK];   // unit tid + TH i: a key, 8 of a step's 32 dimensions
#pragma unroll
    for (int i = 0; i < LK; ++i) {
        const int u = tid + TH * i, k = k0 + (u >> 2);
        r[i] = k < nk ? (const uint4*) K.row(p, t, k) + (u & 3) : nullptr;
    }
    const float* qt = q + (size_t) blockIdx.y * NHC * HD;
    __half2 acc[8][LK];
    float sum[8][LK];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LK; ++j) acc[h][j] = as_h2(0u), sum[h][j] = 0.f;
    const int kc = (wk * 32 + lane) * LK;
    for (int s = 0; s < HD / 32; ++s) {
        uint4 v[LK];
#pragma unroll
        for (int i = 0; i < LK; ++i) v[i] = r[i] ? __ldg(r[i] + 4 * s) : make_uint4(0, 0, 0, 0);
        uint32_t qw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // 512 words: pair w / 32 of head w % 32
            const int w = tid + 128 * i;
            if (tid < 128) {
                const float2 f = __ldg((const float2*) (qt + (size_t) (w & 31) * HD + 32 * s) + (w >> 5));
                qw[i] = as_u32(__floats2half2_rn(f.x * QSC, f.y * QSC));
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < LK; ++i) {
            const int u = tid + TH * i, k = u >> 2, c = (u & 3) * 4;
            ks[c * KB + k] = v[i].x, ks[(c + 1) * KB + k] = v[i].y, ks[(c + 2) * KB + k] = v[i].z, ks[(c + 3) * KB + k] = v[i].w;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) if (tid < 128) qs[tid + 128 * i] = qw[i];
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const uint4 a = *(const uint4*) &qs[d * 32 + hg * 8], b = *(const uint4*) &qs[d * 32 + hg * 8 + 4];
            const uint32_t qv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint32_t kv[4];
            if (LK == 4) {
                const uint4 c = *(const uint4*) &ks[d * KB + kc];
                kv[0] = c.x, kv[1] = c.y, kv[2] = c.z, kv[3] = c.w;
            } else {
                const uint2 c = *(const uint2*) &ks[d * KB + kc];
                kv[0] = c.x, kv[1] = c.y;
            }
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LK; ++j) acc[h][j] = p5_hfma2(as_h2(qv[h]), as_h2(kv[j]), acc[h][j]);
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int j = 0; j < LK; ++j) sum[h][j] += h2sum(acc[h][j]), acc[h][j] = as_h2(0u);
    }
    constexpr float f = 0.044194173824159216f / QSC;   // 1 / sqrt(512)
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LK; ++j)
            if (k0 + kc + j < nk) S[((size_t) blockIdx.y * NHC + hg * 8 + h) * ldS + k0 + kc + j] = sum[h][j] * f;
}
// the same for a window's tokens, spread over the card: a warp keeps 8 heads' queries in registers (a lane 16 dimensions, f16 pairs) and
// walks keys. grid (B, T)
__global__ void __launch_bounds__(256) k_att_sw(const float* __restrict__ q, Keys K, int p0, int t0, float* __restrict__ S, int ldS) {
    const int t = t0 + blockIdx.y, p = p0 + t, lane = threadIdx.x & 31, W = blockIdx.x * 8 + (threadIdx.x >> 5), hg = W & 3, NW = gridDim.x * 2;
    const int nk = K.nraw(p) + K.ncomp(p);
    if (W >> 2 >= nk) return;
    const float* qt = q + ((size_t) blockIdx.y * NHC + hg * 8) * HD + 16 * lane;
    __half2 qv[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = __ldg((const float4*) (qt + h * HD) + i);
            qv[h][2 * i] = __floats2half2_rn(f.x * QSC, f.y * QSC), qv[h][2 * i + 1] = __floats2half2_rn(f.z * QSC, f.w * QSC);
        }
    constexpr float f = 0.044194173824159216f / QSC;
    float* o = S + ((size_t) blockIdx.y * NHC + hg * 8 + (lane >> 2)) * ldS;
    for (int k = W >> 2; k < nk; k += NW) {
        const uint4* r = (const uint4*) K.row(p, t, k) + 2 * lane;
        const uint4 a = __ldg(r), b = __ldg(r + 1);
        const uint32_t kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float v[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            __half2 c = p5_hmul2(qv[h][0], as_h2(kv[0]));
#pragma unroll
            for (int i = 1; i < 8; ++i) c = p5_hfma2(qv[h][i], as_h2(kv[i]), c);
            v[h] = h2sum(c);
        }
        const float s = wsum8(v);
        if ((lane & 3) == 0) o[k] = s * f;
    }
}
// the same, KS keys a step: their loads in flight together
template <int KS>
__global__ void __launch_bounds__(2 * OGC * 32) k_att_sx(const float* __restrict__ q, Keys K, int p0, int t0, float* __restrict__ S, int ldS) {
    const int t = t0 + blockIdx.y, p = p0 + t, lane = threadIdx.x & 31, W = blockIdx.x * (2 * OGC) + (threadIdx.x >> 5), hg = W % OGC, k0 = W / OGC, NW = gridDim.x * 2;
    const int nk = K.nraw(p) + K.ncomp(p);
    if (k0 >= nk) return;
    const float* qt = q + ((size_t) blockIdx.y * NHC + hg * 8) * HD + 16 * lane;
    float4 qf[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) qf[h][i] = __ldg((const float4*) (qt + h * HD) + i);
    __half2 qv[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            qv[h][2 * i] = __floats2half2_rn(qf[h][i].x * QSC, qf[h][i].y * QSC), qv[h][2 * i + 1] = __floats2half2_rn(qf[h][i].z * QSC, qf[h][i].w * QSC);
    constexpr float f = 0.044194173824159216f / QSC;
    float* o = S + ((size_t) blockIdx.y * NHC + hg * 8 + (lane >> 2)) * ldS;
    for (int k = k0; k < nk; k += KS * NW) {
        uint4 a[KS], b[KS];
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            const uint4* r = (const uint4*) K.row(p, t, min(k + j * NW, nk - 1)) + 2 * lane;
            a[j] = __ldg(r), b[j] = __ldg(r + 1);
        }
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            const uint32_t kv[8] = {a[j].x, a[j].y, a[j].z, a[j].w, b[j].x, b[j].y, b[j].z, b[j].w};
            float v[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                __half2 c = p5_hmul2(qv[h][0], as_h2(kv[0]));
#pragma unroll
                for (int i = 1; i < 8; ++i) c = p5_hfma2(qv[h][i], as_h2(kv[i]), c);
                v[h] = h2sum(c);
            }
            const float r = wsum8(v);
            if ((lane & 3) == 0 && k + j * NW < nk) o[k + j * NW] = r * f;
        }
    }
}
// the softmax of a head's scores with its sink (one more score, no value), in place: grid (32, T)
__global__ void __launch_bounds__(256) k_att_e(float* __restrict__ S, int ldS, Keys K, int p0, int t0, const float* __restrict__ sink) {
    __shared__ float red[8];
    const int p = p0 + t0 + blockIdx.y, nk = K.nraw(p) + K.ncomp(p), h = blockIdx.x;
    float* s = S + ((size_t) blockIdx.y * NHC + h) * ldS;
    const float sk = sink[h];
    float mx = sk;
    for (int i = threadIdx.x; i < nk; i += 256) mx = fmaxf(mx, s[i]);
    mx = bmax<8>(mx, red);
    float sum = threadIdx.x == 0 ? expf(sk - mx) : 0.f;
    for (int i = threadIdx.x; i < nk; i += 256) {
        const float e = expf(s[i] - mx);
        s[i] = e, sum += e;
    }
    const float inv = 1.f / bsum<8>(sum, red);
    for (int i = threadIdx.x; i < nk; i += 256) s[i] *= inv;
}
// the same for at most 1024 keys, all of a thread's four scores in registers: one load, no loop
__global__ void __launch_bounds__(256) k_att_ew(float* __restrict__ S, int ldS, Keys K, int p0, int t0, const float* __restrict__ sink) {
    __shared__ float red[8];
    const int p = p0 + t0 + blockIdx.y, nk = K.nraw(p) + K.ncomp(p), h = blockIdx.x, i = threadIdx.x;
    float* s = S + ((size_t) blockIdx.y * NHC + h) * ldS + 4 * i;
    const int n = nk - 4 * i;   // this thread's keys: four in a row
    const float sk = sink[h];
    float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    if (n > 0) {
        v = *(const float4*) s;
        if (n < 4) v.w = -INFINITY;
        if (n < 3) v.z = -INFINITY;
        if (n < 2) v.y = -INFINITY;
    }
    const float mx = fmaxf(sk, bmax<8>(fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)), red));
    v.x = expf(v.x - mx), v.y = expf(v.y - mx), v.z = expf(v.z - mx), v.w = expf(v.w - mx);
    const float inv = 1.f / (bsum<8>(v.x + v.y + v.z + v.w, red) + expf(sk - mx));
    if (n > 0) {   // (what lies behind the last key becomes 0: ldS is a multiple of 4)
        v.x *= inv, v.y *= inv, v.z *= inv, v.w *= inv;
        *(float4*) s = v;
    }
}
// out[t][32][512] = S . V, then the RoPE of the query's position taken back. In f16 pairs of keys, f32 sums every 32 keys or fewer. A block:
// all 32 heads x 32 LD WD dimensions, so a value row is read once; a warp 8 heads, a lane 8 heads x LD dimensions; KS keys a step.
// grid (512 / (32 LD WD), T). A chunk: <4, 4, 16>; a window: <2, 1, 64>, more and shorter blocks
constexpr float SSC = 64.f;   // softmax weights are held times this in f16
template <int LD, int WD, int KS>
__global__ void __launch_bounds__(128 * WD) k_att_v(const float* __restrict__ S, int ldS, Keys K, int p0, int t0, const float* __restrict__ freq,
                                                    float* __restrict__ out) {
    constexpr int BD = 32 * LD * WD, TH = 128 * WD, KP = KS / 2, UP = BD / 8, UT = KP * UP / TH, WT = KP * 32 / (TH < KP * 32 ? TH : KP * 32);
    static_assert(UT * TH == KP * UP, "whole units a thread");
    __shared__ __align__(16) uint32_t vs[KP * BD];
    __shared__ __align__(16) uint32_t ws[KP * 32];
    const int t = t0 + blockIdx.y, p = p0 + t, tid = threadIdx.x, lane = tid & 31, hg = (tid >> 5) & 3, d0 = blockIdx.x * BD, dl = ((tid >> 7) * 32 + lane) * LD;
    const int nr = K.nraw(p), nk = nr + K.ncomp(p);
    const bool lid = K.lid && nk - nr == ITOP && (p + 1) / K.ratio > ITOP;
    const int* list = K.list + (size_t) t * ITOP;
    auto row = [&](int i) {
        if (i < nr) return K.raw + (size_t) K.rk(p - nr + 1 + i) * HD;
        i -= nr;
        return K.comp + (size_t) (lid ? __ldg(list + i) : i) * HD;
    };
    const float* st = S + (size_t) blockIdx.y * NHC * ldS;
    __half2 acc[8][LD];
    float sum[8][LD];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LD; ++j) acc[h][j] = as_h2(0u), sum[h][j] = 0.f;
    for (int k0 = 0; k0 < nk; k0 += KS) {
        uint4 v[UT][2];
#pragma unroll
        for (int i = 0; i < UT; ++i) {   // unit u: 8 dimensions of a pair of keys
            const int u = tid + TH * i, k = k0 + 2 * (u / UP), d = d0 + (u % UP) * 8;
            v[i][0] = k < nk ? __ldg((const uint4*) (row(k) + d)) : make_uint4(0, 0, 0, 0);
            v[i][1] = k + 1 < nk ? __ldg((const uint4*) (row(k + 1) + d)) : make_uint4(0, 0, 0, 0);
        }
        uint32_t w[WT];
#pragma unroll
        for (int i = 0; i < WT; ++i) {
            const int u = tid + TH * i, k = k0 + 2 * (u >> 5);
            if (u < KP * 32) {
                const float* sp = st + (size_t) (u & 31) * ldS + k;
                w[i] = as_u32(__floats2half2_rn(k < nk ? sp[0] * SSC : 0.f, k + 1 < nk ? sp[1] * SSC : 0.f));
            }
        }
        __syncthreads();   // before the buffers just read are written again
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const int u = tid + TH * i;
            uint32_t* o = vs + (u / UP) * BD + (u % UP) * 8;
            const uint32_t a[4] = {v[i][0].x, v[i][0].y, v[i][0].z, v[i][0].w}, b[4] = {v[i][1].x, v[i][1].y, v[i][1].z, v[i][1].w};
            uint32_t m[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) m[2 * j] = (a[j] & 0xffffu) | (b[j] << 16), m[2 * j + 1] = (a[j] >> 16) | (b[j] & 0xffff0000u);
            *(uint4*) o = make_uint4(m[0], m[1], m[2], m[3]), *(uint4*) (o + 4) = make_uint4(m[4], m[5], m[6], m[7]);
        }
#pragma unroll
        for (int i = 0; i < WT; ++i) if (tid + TH * i < KP * 32) ws[tid + TH * i] = w[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const uint4 a = *(const uint4*) &ws[i * 32 + hg * 8], b = *(const uint4*) &ws[i * 32 + hg * 8 + 4];
            const uint32_t wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint32_t x[4];
            if (LD == 4) {
                const uint4 c = *(const uint4*) &vs[i * BD + dl];
                x[0] = c.x, x[1] = c.y, x[2] = c.z, x[3] = c.w;
            } else {
                const uint2 c = *(const uint2*) &vs[i * BD + dl];
                x[0] = c.x, x[1] = c.y;
            }
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LD; ++j) acc[h][j] = p5_hfma2(as_h2(wv[h]), as_h2(x[j]), acc[h][j]);
            if ((i & 15) == 15 || i == KP - 1)
#pragma unroll
                for (int h = 0; h < 8; ++h)
#pragma unroll
                    for (int j = 0; j < LD; ++j) sum[h][j] += h2sum(acc[h][j]), acc[h][j] = as_h2(0u);
        }
    }
    const int d = d0 + dl;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int j = 0; j < LD; ++j) sum[h][j] *= 1.f / SSC;
        if (d >= HD - RD)
#pragma unroll
            for (int j = 0; j < LD; j += 2) rot(sum[h][j], sum[h][j + 1], (float) p, freq[(d + j - (HD - RD)) >> 1], true);
        float* o = out + ((size_t) blockIdx.y * NHC + hg * 8 + h) * HD + d;
        if (LD == 4) *(float4*) o = make_float4(sum[h][0], sum[h][1], sum[h][LD - 2], sum[h][LD - 1]);
        else *(float2*) o = make_float2(sum[h][0], sum[h][1]);
    }
}

// the same for a window's tokens, spread over the card, in f32: a block 16 dimensions of all 32 heads; a warp 8 heads and half of the keys,
// a lane 2 dimensions and a quarter of those. grid (32, T)
__global__ void __launch_bounds__(256) k_att_vw(const float* __restrict__ S, int ldS, Keys K, int p0, int t0, const float* __restrict__ freq,
                                                float* __restrict__ out) {
    __shared__ float2 part[4][8][8];
    const int t = t0 + blockIdx.y, p = p0 + t, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, hg = wp & 3, dp = lane & 7, d = blockIdx.x * 16 + 2 * dp;
    const int nk = K.nraw(p) + K.ncomp(p), nq = (nk + 3) >> 2;
    const float4* st = (const float4*) (S + ((size_t) blockIdx.y * NHC + hg * 8) * ldS);
    const int ld4 = ldS >> 2;
    float2 a[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) a[h] = make_float2(0.f, 0.f);
    for (int q0 = (lane >> 3) + 4 * (wp >> 2); q0 < nq; q0 += 16) {   // two times 4 keys a step
        float4 w[2][8];
        uint32_t v[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = q0 + 8 * j;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = 4 * g + i < nk ? __ldg((const uint32_t*) (K.row(p, t, 4 * g + i) + d)) : 0u;
#pragma unroll
            for (int h = 0; h < 8; ++h) w[j][h] = g < nq ? __ldg(st + (size_t) h * ld4 + g) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 x = __half22float2(as_h2(v[j][i]));
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float c = i == 0 ? w[j][h].x : i == 1 ? w[j][h].y : i == 2 ? w[j][h].z : w[j][h].w;
                    a[h].x = fmaf(c, x.x, a[h].x), a[h].y = fmaf(c, x.y, a[h].y);
                }
            }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        a[h].x += __shfl_xor_sync(0xffffffffu, a[h].x, 8), a[h].y += __shfl_xor_sync(0xffffffffu, a[h].y, 8);
        a[h].x += __shfl_xor_sync(0xffffffffu, a[h].x, 16), a[h].y += __shfl_xor_sync(0xffffffffu, a[h].y, 16);
    }
    if (wp >= 4 && lane < 8)
#pragma unroll
        for (int h = 0; h < 8; ++h) part[hg][h][dp] = a[h];
    __syncthreads();
    if (wp >= 4 || lane >= 8) return;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float2 b = part[hg][h][dp];
        a[h].x += b.x, a[h].y += b.y;
        if (d >= HD - RD) rot(a[h].x, a[h].y, (float) p, freq[(d - (HD - RD)) >> 1], true);
        *(float2*) (out + ((size_t) blockIdx.y * NHC + hg * 8 + h) * HD + d) = a[h];
    }
}

// the same with every weight read by one thread and a value by 8: a thread all 16 dimensions of 4 heads and a 32nd of the keys; the lanes'
// sums meet by halves, so a lane ends with one RoPE pair of one head. grid (32, T)
__global__ void __launch_bounds__(NHC * 8) k_att_vx(const float* __restrict__ S, int ldS, Keys K, int p0, int t0, const float* __restrict__ freq,
                                                float* __restrict__ out) {
    const int t = t0 + blockIdx.y, p = p0 + t, lane = threadIdx.x & 31, hg = threadIdx.x >> 5, d0 = blockIdx.x * 16;
    const int nk = K.nraw(p) + K.ncomp(p), nq = (nk + 3) >> 2, ld4 = ldS >> 2;
    const float4* st = (const float4*) (S + ((size_t) blockIdx.y * NHC + hg * 4) * ldS);
    float2 a[32];   // [head][pair]
#pragma unroll
    for (int i = 0; i < 32; ++i) a[i] = make_float2(0.f, 0.f);
    for (int g = lane; g < nq; g += 32) {
        float4 w[4];
        uint4 v[4][2];
#pragma unroll
        for (int h = 0; h < 4; ++h) w[h] = __ldg(st + (size_t) h * ld4 + g);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool in = 4 * g + i < nk;
            const uint4* r = (const uint4*) (K.row(p, t, in ? 4 * g + i : 0) + d0);
            v[i][0] = in ? __ldg(r) : make_uint4(0, 0, 0, 0), v[i][1] = in ? __ldg(r + 1) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint4 q = v[i][u >> 2];
                const float2 x = __half22float2(as_h2((u & 3) == 0 ? q.x : (u & 3) == 1 ? q.y : (u & 3) == 2 ? q.z : q.w));
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float c = i == 0 ? w[h].x : i == 1 ? w[h].y : i == 2 ? w[h].z : w[h].w;
                    a[h * 8 + u].x = fmaf(c, x.x, a[h * 8 + u].x), a[h * 8 + u].y = fmaf(c, x.y, a[h * 8 + u].y);
                }
            }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float2 keep = up ? a[i + o] : a[i], give = up ? a[i] : a[i + o];
            a[i].x = keep.x + __shfl_xor_sync(0xffffffffu, give.x, o), a[i].y = keep.y + __shfl_xor_sync(0xffffffffu, give.y, o);
        }
    }
    const int h = lane >> 3, d = d0 + 2 * (lane & 7);
    if (d >= HD - RD) rot(a[0].x, a[0].y, (float) p, freq[(d - (HD - RD)) >> 1], true);
    *(float2*) (out + ((size_t) blockIdx.y * NHC + hg * 4 + h) * HD + d) = a[0];
}

// ------------------------------------------------------------------ the router: sqrt(softplus(logit)); the 6 largest with the bias (ties: the
// lower number), or the token's fixed experts (fix: [t][6]); weights without the bias, normalized, times 1.5. A block of 256 a token
__global__ void __launch_bounds__(NEMAX) k_router(const float* __restrict__ logit, int ne, const float* __restrict__ bias, const uint8_t* __restrict__ fix,
                                                  float scale, int* __restrict__ sel, float* __restrict__ wsel, int* hsel, float* hwsel) {
    __shared__ float cv[NEMAX / 32];
    __shared__ int ci[NEMAX / 32];
    __shared__ int pick[TK];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float* l = logit + (size_t) t * ne;
    auto score = [&](int e) {
        const float x = l[e];
        return sqrtf(x > 20.f ? x + expf(-x) : log1pf(expf(x)));
    };
    if (fix) {
        if (tid < TK) pick[tid] = fix[(size_t) t * TK + tid];
        __syncthreads();
    } else {
        float mine = tid < ne ? score(tid) + bias[tid] : -INFINITY;
        for (int k = 0; k < TK; ++k) {
            float v = mine;
            int i = tid;
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
                if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
            }
            if (lane == 0) cv[w] = v, ci[w] = i;
            __syncthreads();
            if (tid < NEMAX / 32) {
                v = cv[tid], i = ci[tid];
            } else
                v = -INFINITY, i = 0x7fffffff;
            if (w == 0) {
                for (int o = V41 ? 8 : 4; o; o >>= 1) {
                    const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
                    const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
                    if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
                }
                if (tid == 0) pick[k] = i;
            }
            __syncthreads();
            if (tid == pick[k]) mine = -INFINITY;
        }
    }
    if (w == 0) {
        const float s = tid < TK ? score(pick[tid]) : 0.f;
        const float sum = wsum(s);
        if (tid < TK) {
            const size_t o = (size_t) t * TK + tid;
            sel[o] = pick[tid], wsel[o] = s / sum * scale;
            if (hsel) hsel[o] = pick[tid], hwsel[o] = s / sum * scale;
        }
    }
}
// k_router's picks, order and weights (ties: the lower number) without its six rounds across the block: each warp its own TK best in order,
// warp 0 then the best TK of those
// host: the picks as tag << PBITS | pick behind their weights (and xs, the scale of the host's copy of x), so that the host sees them while the
// kernel still runs: no event
struct Host {
    volatile uint32_t* sel = nullptr;
    float* w = nullptr;
    float* xs = nullptr;
    uint32_t tag = 0;
    int tk = TK;   // picks a token (the drafter's layers: 3; the others behind them weigh nothing)
};
__device__ __forceinline__ void router2_body(int t, const float* __restrict__ logit, int ne, const float* __restrict__ bias,
                                             const uint8_t* __restrict__ fix, float scale, int* __restrict__ sel, float* __restrict__ wsel,
                                             const float* xs, Host H, float* cv, int* ci) {   // cv, ci: [warps][TK]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float* l = logit + (size_t) t * ne;
    auto score = [&](int e) {
        const float x = l[e];
        return sqrtf(x > 20.f ? x + expf(-x) : log1pf(expf(x)));
    };
    auto best = [](float& v, int& i) {
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
    };
    int mine_pick = 0;
    if (!fix) {
        float mine = tid < ne ? score(tid) + bias[tid] : -INFINITY;
        for (int k = 0; k < TK; ++k) {
            float v = mine;
            int i = tid;
            best(v, i);
            if (lane == 0) cv[w * TK + k] = v, ci[w * TK + k] = i;
            if (i == tid) mine = -INFINITY;
        }
        __syncthreads();
        if (w) return;
        if (V41) {   // 12 warps: three candidates a lane
            float c[3];
            int ic[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int o = lane + 32 * j;
                c[j] = o < NEMAX / 32 * TK ? cv[o] : -INFINITY, ic[j] = o < NEMAX / 32 * TK ? ci[o] : 0x7fffffff;
            }
            for (int k = 0; k < TK; ++k) {
                float v = c[0];
                int i = ic[0];
#pragma unroll
                for (int j = 1; j < 3; ++j) if (c[j] > v || (c[j] == v && ic[j] < i)) v = c[j], i = ic[j];
                best(v, i);
#pragma unroll
                for (int j = 0; j < 3; ++j) if (ic[j] == i) c[j] = -INFINITY;
                if (lane == k) mine_pick = i;
            }
        } else {
        float a = lane < 24 ? cv[lane] : -INFINITY, b = lane < 24 ? cv[24 + lane] : -INFINITY;
        const int ia = lane < 24 ? ci[lane] : 0x7fffffff, ib = lane < 24 ? ci[24 + lane] : 0x7fffffff;
        for (int k = 0; k < TK; ++k) {
            const bool fb = b > a || (b == a && ib < ia);
            float v = fb ? b : a;
            int i = fb ? ib : ia;
            best(v, i);
            if (i == ia) a = -INFINITY;
            if (i == ib) b = -INFINITY;
            if (lane == k) mine_pick = i;
        }
        }
    } else {
        if (w) return;
        if (tid < TK) mine_pick = fix[(size_t) t * TK + tid];
    }
    const float s = tid < (V41 ? H.tk : TK) ? score(mine_pick) : 0.f;
    const float sum = wsum(s);
    if (tid < TK) {
        const size_t o = (size_t) t * TK + tid;
        sel[o] = mine_pick, wsel[o] = s / sum * scale;
        if (H.sel) {
            H.w[o] = s / sum * scale;
            if (H.xs && tid == 0) H.xs[t] = xs[t];
            __threadfence_system();
            H.sel[o] = H.tag << PBITS | (uint32_t) mine_pick;
        }
    }
}
__global__ void __launch_bounds__(NEMAX) k_router2(const float* __restrict__ logit, int ne, const float* __restrict__ bias, const uint8_t* __restrict__ fix,
                                                   float scale, int* __restrict__ sel, float* __restrict__ wsel, const float* xs, Host H) {
    __shared__ float cv[NEMAX / 32 * TK + 16];
    __shared__ int ci[NEMAX / 32 * TK + 16];
    router2_body(blockIdx.x, logit, ne, bias, fix, scale, sel, wsel, xs, H, cv, ci);
}
// the same, and behind its T blocks the shared expert's gate and up: they fill the time until the host has planned the experts. grid (T + rows / 16)
template <int T>
__global__ void __launch_bounds__(NEMAX) k_router_gu(const float* __restrict__ logit, int ne, const float* __restrict__ bias, const uint8_t* __restrict__ fix,
                                                     float scale, int* __restrict__ sel, float* __restrict__ wsel, const float* xs, Host H,
                                                     const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                                     const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float cv[NEMAX / 32 * TK + 16];
    __shared__ int ci[NEMAX / 32 * TK + 16];
    if (blockIdx.x < T) router2_body(blockIdx.x, logit, ne, bias, fix, scale, sel, wsel, xs, H, cv, ci);
    else mvs_body<T, 2, false>(blockIdx.x - T, Q, S, ncols, nrows, x, ncols, 0, y, nrows, 0);
}
template <int T>
__global__ void __launch_bounds__(NEMAX) k_router_gu5(const float* __restrict__ logit, int ne, const float* __restrict__ bias, const uint8_t* __restrict__ fix,
                                                      float scale, int* __restrict__ sel, float* __restrict__ wsel, const float* xs, Host H,
                                                      const uint4* __restrict__ Q, const uint32_t* __restrict__ Q5, const uint32_t* __restrict__ S, int ncols, int nrows,
                                                      const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float cv[NEMAX / 32 * TK + 16];
    __shared__ int ci[NEMAX / 32 * TK + 16];
    if (blockIdx.x < T) router2_body(blockIdx.x, logit, ne, bias, fix, scale, sel, wsel, xs, H, cv, ci);
    else mvs5_body<T, 2, false>(blockIdx.x - T, Q, Q5, S, ncols, nrows, x, ncols, 0, y, nrows, 0);
}
// the shared expert's hidden half: ay[t] = gate 1024 | up 1024
__global__ void k_swiglu(const float* __restrict__ gu, int T, float* __restrict__ h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < FEC) h[(size_t) t * FEC + i] = swiglu(gu[(size_t) t * 2 * FEC + i], gu[(size_t) t * 2 * FEC + FEC + i]);
}

#ifndef DS41
// ------------------------------------------------------------------ the experts of a few tokens: f16 products two at a time (the FP16 trick), f32
// sums. A unit = 32 columns: IQ2_XS 4 codes of 9 bits (8 magnitudes a code) + 7 signs, a scale a 16; IQ3_XXS 8 codes of 8 bits (4
// magnitudes) and a word with 4 x 7 signs and the scale; MXFP4 32 nibbles and an exponent. Codebooks as f16 pairs in shared memory.
constexpr int TY_IQ2XS = 17, TY_IQ3XXS = 18, TY_MXFP4 = 39;
struct ExpTab {              // one a card
    uint4* iq2;              // [512] 8 f16
    uint2* iq3;              // [256] 4 f16
    uint4* sgn;              // [128] the sign bits of 8 f16 values
    uint32_t* mx;            // [256] a byte's two nibbles (k, k + 16) as f16 pairs
};
template <int TY> struct TabW;   // the shared tables' 16-byte words: codebook, signs
template <> struct TabW<TY_IQ2XS> { static constexpr int CB = 512, SG = 128; };
template <> struct TabW<TY_IQ3XXS> { static constexpr int CB = 128, SG = 128; };
template <> struct TabW<TY_MXFP4> { static constexpr int CB = 64, SG = 0; };
template <int TY>
__device__ __forceinline__ void tab_load(const ExpTab& X, uint4* cb, uint4* sg) {
    const uint4* src = TY == TY_IQ2XS ? X.iq2 : TY == TY_IQ3XXS ? (const uint4*) X.iq3 : (const uint4*) X.mx;
    for (int i = threadIdx.x; i < TabW<TY>::CB; i += blockDim.x) cb[i] = __ldg(src + i);
    if (sg) for (int i = threadIdx.x; i < TabW<TY>::SG; i += blockDim.x) sg[i] = __ldg(X.sgn + i);
}
struct ExpMat {   // a matrix of a half as the kernels see it
    size_t code, aux, d;
    int sb;
};
// a unit's 32 weights as 16 f16 pairs in x's pairing (IQ: columns 2i, 2i + 1; MXFP4: i, i + 16) before the scales; sc: the scales
// of its two halves of 16 columns (MXFP4 and IQ3_XXS: the same)
template <int TY>
struct Unit {
    uint4 c;
    uint32_t a;
    float d;
    __device__ __forceinline__ void load(const uint8_t* half, const ExpMat& m, size_t row, int u) {   // u: the row's unit
        const size_t k = row * m.sb + (u >> 3);
        const int j = u & 7;
        if (TY == TY_MXFP4) {
            c = __ldg((const uint4*) (half + m.code + k * 128) + j), a = __ldg(half + m.aux + k * 8 + j), d = 1.f;
        } else {
            const uint2 q = __ldg((const uint2*) (half + m.code + k * 64) + j);
            c.x = q.x, c.y = q.y;
            a = TY == TY_IQ2XS ? __ldg(half + m.aux + k * 8 + j) : __ldg((const uint32_t*) (half + m.aux + k * 32) + j);
            d = h16((const uint16_t*) (half + m.d) + k);
        }
    }
    __device__ __forceinline__ void decode(const uint4* cb, const uint4* sg, uint32_t (&w)[16], float& s0, float& s1) const {
        if (TY == TY_IQ2XS) {
            const uint32_t q[2] = {c.x, c.y};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 m0 = cb[q[i] & 511], m1 = cb[(q[i] >> 16) & 511];
                const uint4 g0 = sg[(q[i] >> 9) & 127], g1 = sg[q[i] >> 25];
                w[8 * i] = m0.x ^ g0.x, w[8 * i + 1] = m0.y ^ g0.y, w[8 * i + 2] = m0.z ^ g0.z, w[8 * i + 3] = m0.w ^ g0.w;
                w[8 * i + 4] = m1.x ^ g1.x, w[8 * i + 5] = m1.y ^ g1.y, w[8 * i + 6] = m1.z ^ g1.z, w[8 * i + 7] = m1.w ^ g1.w;
            }
            s0 = d * 0.125f * (float) (2 * (a & 15) + 1), s1 = d * 0.125f * (float) (2 * (a >> 4) + 1);
        } else if (TY == TY_IQ3XXS) {
            const uint2* cb2 = (const uint2*) cb;
            const uint32_t q[2] = {c.x, c.y};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b = i & 1 ? q[i >> 1] >> 16 : q[i >> 1];
                const uint2 m0 = cb2[b & 255], m1 = cb2[(b >> 8) & 255];
                const uint4 g = sg[(a >> (7 * i)) & 127];
                w[4 * i] = m0.x ^ g.x, w[4 * i + 1] = m0.y ^ g.y, w[4 * i + 2] = m1.x ^ g.z, w[4 * i + 3] = m1.y ^ g.w;
            }
            s0 = s1 = d * 0.25f * (float) (2 * (a >> 28) + 1);
        } else {
            const uint32_t* cb1 = (const uint32_t*) cb;
            const uint32_t q[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = cb1[(q[i >> 2] >> (8 * (i & 3))) & 255];
            s0 = s1 = __uint_as_float((a - 1u) << 23);   // 2^(a - 128)
        }
    }
    __device__ __forceinline__ float dot(const uint4* cb, const uint4* sg, const __half2 (&x)[16]) const {
        uint32_t w[16];
        float s0, s1;
        decode(cb, sg, w, s0, s1);
        __half2 h0 = p5_hmul2(as_h2(w[0]), x[0]), h1 = p5_hmul2(as_h2(w[8]), x[8]);
#pragma unroll
        for (int i = 1; i < 8; ++i) h0 = p5_hfma2(as_h2(w[i]), x[i], h0), h1 = p5_hfma2(as_h2(w[8 + i]), x[8 + i], h1);
        return h2sum(h0) * s0 + h2sum(h1) * s1;
    }
};
// the 8 signs of a 7-bit code (the last one their parity) as sign bits of 4 f16 pairs: cheaper than a table in shared memory
__device__ __forceinline__ uint4 signs(uint32_t c) {
    const uint32_t p = c | ((__popc(c) & 1) << 7);
    return make_uint4(((p << 15) & 0x8000u) | ((p << 30) & 0x80000000u), ((p << 13) & 0x8000u) | ((p << 28) & 0x80000000u),
                      ((p << 11) & 0x8000u) | ((p << 26) & 0x80000000u), ((p << 9) & 0x8000u) | ((p << 24) & 0x80000000u));
}
// half h (0, 1) of a unit: 8 pairs before the scale, which it returns. q: its codes (MXFP4: 8 bytes, else 4 in q.x); a: the unit's aux word
template <int TY>
__device__ __forceinline__ float half_unit(const uint4* cb, uint2 q, uint32_t a, float d, int h, uint32_t (&w)[8]) {
    if (TY == TY_IQ2XS) {
        const uint4 m0 = cb[q.x & 511], m1 = cb[(q.x >> 16) & 511], g0 = signs((q.x >> 9) & 127), g1 = signs(q.x >> 25);
        w[0] = m0.x ^ g0.x, w[1] = m0.y ^ g0.y, w[2] = m0.z ^ g0.z, w[3] = m0.w ^ g0.w;
        w[4] = m1.x ^ g1.x, w[5] = m1.y ^ g1.y, w[6] = m1.z ^ g1.z, w[7] = m1.w ^ g1.w;
        return d * 0.125f * (float) (2 * ((a >> (4 * h)) & 15) + 1);
    } else if (TY == TY_IQ3XXS) {
        const uint2* cb2 = (const uint2*) cb;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t b = q.x >> (16 * i);
            const uint2 m0 = cb2[b & 255], m1 = cb2[(b >> 8) & 255];
            const uint4 g = signs((a >> (14 * h + 7 * i)) & 127);
            w[4 * i] = m0.x ^ g.x, w[4 * i + 1] = m0.y ^ g.y, w[4 * i + 2] = m1.x ^ g.z, w[4 * i + 3] = m1.y ^ g.w;
        }
        return d * 0.25f * (float) (2 * (a >> 28) + 1);
    } else {
        const uint32_t* cb1 = (const uint32_t*) cb;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = cb1[((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 255];
        return __uint_as_float((a - 1u) << 23);   // 2^(a - 128)
    }
}
// 32 f16 values of x in the unit's pairing
template <int TY>
__device__ __forceinline__ void x_unit(const __half* p, __half2 (&x)[16]) {
    const uint4 a = __ldg((const uint4*) p), b = __ldg((const uint4*) p + 1), c = __ldg((const uint4*) p + 2), d = __ldg((const uint4*) p + 3);
    const uint32_t v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (TY != TY_MXFP4) x[i] = as_h2(v[i]);
        else x[i] = as_h2(i & 1 ? (v[i >> 1] >> 16) | (v[8 + (i >> 1)] & 0xffff0000u) : (v[i >> 1] & 0xffffu) | (v[8 + (i >> 1)] << 16));
    }
}
struct Job {              // a pick of a small window
    const uint8_t* half;  // its expert's half
    int pick, t;          // t * TK + k, its token
};
struct Jobs { Job j[4 * TK]; };   // by value: read from the host's memory by every warp they cost more than the products (174 us instead of 84)
// The IQ types of a written token in one wave of big blocks that walk the rows of all its picks (bench/mb_exp.cu: 82 -> 68 us, 45 -> 37)
template <int TY> __device__ __forceinline__ float unit_dot(const uint4* cb, uint2 q, uint32_t a, float d, const __half2* x) {
    const uint32_t c[2] = {q.x, q.y};
    if (TY == TY_IQ2XS) {
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 m0 = cb[c[i] & 511], m1 = cb[(c[i] >> 16) & 511], g0 = signs((c[i] >> 9) & 127), g1 = signs(c[i] >> 25);
            __half2 h = p5_hmul2(as_h2(m0.x ^ g0.x), x[8 * i]);
            h = p5_hfma2(as_h2(m0.y ^ g0.y), x[8 * i + 1], h), h = p5_hfma2(as_h2(m0.z ^ g0.z), x[8 * i + 2], h), h = p5_hfma2(as_h2(m0.w ^ g0.w), x[8 * i + 3], h);
            h = p5_hfma2(as_h2(m1.x ^ g1.x), x[8 * i + 4], h), h = p5_hfma2(as_h2(m1.y ^ g1.y), x[8 * i + 5], h);
            h = p5_hfma2(as_h2(m1.z ^ g1.z), x[8 * i + 6], h), h = p5_hfma2(as_h2(m1.w ^ g1.w), x[8 * i + 7], h);
            r = fmaf(h2sum(h), (float) (2 * ((a >> (4 * i)) & 15) + 1), r);
        }
        return r * (d * 0.125f);
    }
    const uint2* cb2 = (const uint2*) cb;
    float r = 0.f;
    __half2 h = as_h2(0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = c[i >> 1] >> (16 * (i & 1));
        const uint2 m0 = cb2[b & 255], m1 = cb2[(b >> 8) & 255];
        const uint4 g = signs((a >> (7 * i)) & 127);
        h = i & 1 ? p5_hfma2(as_h2(m0.x ^ g.x), x[4 * i], h) : p5_hmul2(as_h2(m0.x ^ g.x), x[4 * i]);
        h = p5_hfma2(as_h2(m0.y ^ g.y), x[4 * i + 1], h), h = p5_hfma2(as_h2(m1.x ^ g.z), x[4 * i + 2], h), h = p5_hfma2(as_h2(m1.y ^ g.w), x[4 * i + 3], h);
        if (i & 1) r += h2sum(h);
    }
    return r * (d * 0.25f) * (float) (2 * (a >> 28) + 1);
}
template <int TY> __device__ __forceinline__ void unit_load(const uint8_t* half, const ExpMat& m, size_t row, int u, uint2& c, uint32_t& a, float& d) {
    const size_t k = row * m.sb + (u >> 3);
    const int j = u & 7;
    c = __ldg((const uint2*) (half + m.code + k * 64) + j);
    a = TY == TY_IQ2XS ? __ldg(half + m.aux + k * 8 + j) : __ldg((const uint32_t*) (half + m.aux + k * 32) + j);
    d = h16((const uint16_t*) (half + m.d) + k);
}
// gate and up: warp w of W takes rows w, w + W, .. of the n x 1024, a lane 4 units of both matrices. 56 blocks of 512 (more threads: spills)
template <int TY>
__global__ void __launch_bounds__(512) k_iq_gu(const Jobs jobs, int n, ExpMat G, ExpMat U, ExpTab X, const __half* __restrict__ xh,
                                               const float* __restrict__ xs, __half* __restrict__ h) {
    __shared__ uint4 cb[TabW<TY>::CB];
    const uint4* src = TY == TY_IQ2XS ? X.iq2 : (const uint4*) X.iq3;
    for (int i = threadIdx.x; i < TabW<TY>::CB; i += 512) cb[i] = __ldg(src + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * 16;
    int job = -1, tok = -1;
    Job J{};
    __half2 x[4][16];
    float sc = 0.f;
    for (int w = blockIdx.x * 16 + (threadIdx.x >> 5); w < n * FEC; w += W) {
        if (w / FEC != job) {
            job = w / FEC, J = jobs.j[job];
            if (J.t != tok) {
                tok = J.t, sc = xs[tok];
#pragma unroll
                for (int k = 0; k < 4; ++k) x_unit<TY>(xh + (size_t) tok * N + 32 * (lane + 32 * k), x[k]);
            }
        }
        const int r = w % FEC;
        uint2 c[8];
        uint32_t a[8];
        float d[8];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            unit_load<TY>(J.half, G, r, lane + 32 * k, c[2 * k], a[2 * k], d[2 * k]), unit_load<TY>(J.half, U, r, lane + 32 * k, c[2 * k + 1], a[2 * k + 1], d[2 * k + 1]);
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) g += unit_dot<TY>(cb, c[2 * k], a[2 * k], d[2 * k], x[k]), u += unit_dot<TY>(cb, c[2 * k + 1], a[2 * k + 1], d[2 * k + 1], x[k]);
#pragma unroll
        for (int o = 16; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o), u += __shfl_xor_sync(0xffffffffu, u, o);
        if (lane == 0) h[(size_t) J.pick * FEC + r] = __float2half_rn(swiglu(g * sc, u * sc) * HSC);
    }
}
// down: a warp 8 rows at a time, a lane one unit of each. 224 blocks of 256
template <int TY>
__global__ void __launch_bounds__(256) k_iq_dn(const Jobs jobs, int n, ExpMat D, ExpTab X, const __half* __restrict__ h, const float* __restrict__ wsel,
                                               float* __restrict__ y) {
    __shared__ uint4 cb[TabW<TY>::CB];
    const uint4* src = TY == TY_IQ2XS ? X.iq2 : (const uint4*) X.iq3;
    for (int i = threadIdx.x; i < TabW<TY>::CB; i += 256) cb[i] = __ldg(src + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * 8;
    int job = -1;
    Job J{};
    __half2 x[16];
    float wt = 0.f;
    for (int w = blockIdx.x * 8 + (threadIdx.x >> 5); w < n * (N / 8); w += W) {
        if (w / (N / 8) != job) job = w / (N / 8), J = jobs.j[job], wt = wsel[J.pick] * (1.f / HSC), x_unit<TY>(h + (size_t) J.pick * FEC + 32 * lane, x);
        const int r = w % (N / 8) * 8;
        uint2 c[8];
        uint32_t a[8];
        float d[8], s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) unit_load<TY>(J.half, D, r + i, lane, c[i], a[i], d[i]);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = unit_dot<TY>(cb, c[i], a[i], d[i], x);
        const float v = wsum8(s);
        if ((lane & 3) == 0) y[(size_t) J.pick * N + r + (lane >> 2)] = v * wt;
    }
}
// gate and up: h[pick][r] = swiglu(gate_r . x, up_r . x) * HSC in f16. A warp 2 rows; a lane 4 units. grid (1024 / 16, jobs)
template <int TY>
__global__ void __launch_bounds__(256) k_exp_gu(const Jobs jobs, ExpMat G, ExpMat U, ExpTab X, const __half* __restrict__ xh,
                                                const float* __restrict__ xs, __half* __restrict__ h) {
    __shared__ uint4 cb[TabW<TY>::CB], sg[TabW<TY>::SG + 1];
    tab_load<TY>(X, cb, sg);
    const Job J = jobs.j[blockIdx.y];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int u = lane + 32 * k;
        __half2 x[16];
        x_unit<TY>(xh + (size_t) J.t * N + 32 * u, x);
        Unit<TY> q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i].load(J.half, i & 1 ? U : G, r0 + (i >> 1), u);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] += q[i].dot(cb, sg, x);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = wsum(s[i]);
    if (lane == 0) {
        const float sc = xs[J.t];
        h[(size_t) J.pick * FEC + r0] = __float2half_rn(swiglu(s[0] * sc, s[1] * sc) * HSC);
        h[(size_t) J.pick * FEC + r0 + 1] = __float2half_rn(swiglu(s[2] * sc, s[3] * sc) * HSC);
    }
}
// down: y[pick][r] = weight * down_r . h[pick]. A warp 8 rows, a lane the unit of its number. grid (4096 / 64, jobs)
template <int TY>
__global__ void __launch_bounds__(256) k_exp_dn(const Jobs jobs, ExpMat D, ExpTab X, const __half* __restrict__ h,
                                                const float* __restrict__ wsel, float* __restrict__ y) {
    __shared__ uint4 cb[TabW<TY>::CB], sg[TabW<TY>::SG + 1];
    tab_load<TY>(X, cb, sg);
    const Job J = jobs.j[blockIdx.y];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 8;
    __half2 x[16];
    x_unit<TY>(h + (size_t) J.pick * FEC + 32 * lane, x);
    const float w = wsel[J.pick] * (1.f / HSC);
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 8; g += 4) {
        Unit<TY> q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i].load(J.half, D, r0 + g + i, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = wsum(q[i].dot(cb, sg, x));
            if (lane == 0) y[(size_t) J.pick * N + r0 + g + i] = s * w;
        }
    }
}
#endif
// part[t] += the token's picks this card computed (bits of mask[t]) in pick order, then the CPU's experts (hy: mapped rows)
// grid (N / 2 / 256, T); a thread's values lie N / 2 apart
__global__ void k_exp_sum(const float* __restrict__ y, uint4 mask, const float* __restrict__ hy, float* __restrict__ part, Send X) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const unsigned m = t == 0 ? mask.x : t == 1 ? mask.y : t == 2 ? mask.z : mask.w;
    float s[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int at = i + h * (N / 2);
        s[h] = part[(size_t) t * N + at];
#pragma unroll
        for (int k = 0; k < TK; ++k)
            if (m >> k & 1) s[h] += y[((size_t) t * TK + k) * N + at];
        if (hy) s[h] += hy[(size_t) t * N + at];
        part[(size_t) t * N + at] = s[h];
    }
    if (X.to) X.put(t, i, s[0], s[1]);
}

// the largest of a card's logits: value, id (as float bits) for the host. One block of 1024 a token
__global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ l, int n, int ld, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* x = l + (size_t) blockIdx.x * ld;
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024)
        if (x[i] > v) v = x[i], idx = i;
    for (int r = 0; r < 2; ++r) {
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
        }
        if (r) break;
        if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = idx;
        __syncthreads();
        v = bv[threadIdx.x & 31], idx = bi[threadIdx.x & 31];
    }
    if (threadIdx.x == 0) out[2 * blockIdx.x] = v, out[2 * blockIdx.x + 1] = __int_as_float(base + idx);
}

// the same with the sum of exp(x - the largest): out = {value, id, sum}
__global__ void __launch_bounds__(1024) k_argmax_p(const float* __restrict__ x, int n, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024)
        if (x[i] > v) v = x[i], idx = i;
    for (int r = 0; r < 2; ++r) {
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
        }
        if (r) break;
        if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = idx;
        __syncthreads();
        v = bv[threadIdx.x & 31], idx = bi[threadIdx.x & 31];
    }
    if (threadIdx.x == 0) bi[0] = idx;
    __syncthreads();
    // (every warp ends the second round with the block's largest value)
    float e = 0.f;
    for (int i = threadIdx.x; i < n; i += 1024) e += expf(x[i] - v);
    e = bsum<32>(e, bv);
    if (threadIdx.x == 0) out[0] = v, out[1] = __int_as_float(base + bi[0]), out[2] = e;
}
// the draft head's input: rows of N, each its rms norm times w; then streams[t][h] = e[t] + h[t][h] and the streams' 1 / rms
__global__ void __launch_bounds__(BN) k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps) {
    __shared__ float red[BW];
    const float *a = x + (size_t) blockIdx.x * N + threadIdx.x, *b = w + threadIdx.x;
    float v[PN], ss = 0.f;
#pragma unroll
    for (int j = 0; j < PN; ++j) v[j] = a[BN * j], ss = fmaf(v[j], v[j], ss);
    const float sc = rsqrtf(bsum<BW>(ss, red) / N + eps);
#pragma unroll
    for (int j = 0; j < PN; ++j) y[(size_t) blockIdx.x * N + threadIdx.x + BN * j] = v[j] * sc * b[BN * j];
}
__global__ void __launch_bounds__(BN) k_mtp_in(const float* __restrict__ e, const float* __restrict__ h, float* __restrict__ st, float* __restrict__ rs, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const int i = threadIdx.x + BN * j;
        const float a = e[t * N + i];
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = a + h[(t * HC + k) * N + i];
            st[(t * HC + k) * N + i] = v, ss = fmaf(v, v, ss);
        }
    }
    ss = bsum<BW>(ss, red);
    if (threadIdx.x == 0) rs[t] = rsqrtf(ss / (HC * N) + eps);
}

// a logits row's k highest (m5n's): 64-bit keys (the value's bits made ordered) << 32 | ~id. A block sorts 2048 keys and keeps its
// first k; levels of blocks until one is left; the host merges both cards' lists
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

}  // namespace ds4
