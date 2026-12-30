// q4e_kern.cuh: the kernels of q4e, our own engine for Qwen4-35B-A3B on two Tesla P100 (sm_60), first version (4 Dec 2026).
// Correctness first: every sum in f32, one warp a matrix row, every weight type read in groups of 32 values. The faster kernels
// (q4e_fast.cuh, q4e_win.cuh, q4e_pf.cuh) came later and give the same sums. The model's math follows llama.cpp's
// src/models/qwen4exp.cpp (MIT), written here from its description, not from its code.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace q4e {

// ------------------------------------------------------------------ weight types (GGUF numbering)
enum : int { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ4_XS = 23, T_BF16 = 30 };
// T_Q6_KX (12 Dec): q4e's own layout of the experts' Q6_K without the pad (q4e_fast.cuh), the same values and sums as T_Q6_K
enum : int { T_Q6_KX = 114 };
__host__ __device__ constexpr bool q6t(int t) { return t == T_Q6_K || t == T_Q6_KX; }

// the residual: HC = 4 streams of N
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;

__device__ __forceinline__ float h2f(const uint8_t* p) {
    __half h;
    memcpy(&h, p, 2);
    return __half2float(h);
}
__device__ __forceinline__ float bf2f(const uint8_t* p) {
    const uint32_t u = (uint32_t) p[0] | ((uint32_t) p[1] << 8);
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ void k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}  // namespace q4e
#include "q4e_iq.cuh"   // IQ3_S / IQ4_XS experts (UD-Q3_K_XL, 12 Dec 2026)
namespace q4e {

// group g (32 values, g = column / 32) of one row: dot with x[32 * g .. 32 * g + 31]
template <int TY>
__device__ __forceinline__ float dot32(const uint8_t* row, int g, const float* x) {
    float s = 0.f;
    const float* xg = x + 32 * g;
    if constexpr (TY == T_F32) {
        const float* w = (const float*) row + 32 * g;
        for (int l = 0; l < 32; ++l) s += w[l] * xg[l];
    } else if constexpr (TY == T_F16) {
        const uint8_t* w = row + 64 * g;
        for (int l = 0; l < 32; ++l) s += h2f(w + 2 * l) * xg[l];
    } else if constexpr (TY == T_BF16) {
        const uint8_t* w = row + 64 * g;
        for (int l = 0; l < 32; ++l) s += bf2f(w + 2 * l) * xg[l];
    } else if constexpr (TY == T_Q8_0) {
        const uint8_t* b = row + 34 * g;
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) s += (float) q[l] * xg[l];
        s *= h2f(b);
    } else if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {
        s = iq_blk32<TY>(row + (TY == T_IQ3_S ? IQ3S_SB : IQ4XS_SB) * (g >> 3), g & 7, xg);
    } else if constexpr (TY == T_IQ4_NL) {
        const uint8_t* b = row + 18 * g;
        const uint8_t* q = b + 2;
        for (int l = 0; l < 16; ++l) s += (float) kIq4nl[q[l] & 0xF] * xg[l] + (float) kIq4nl[q[l] >> 4] * xg[l + 16];
        s *= h2f(b);
    } else if constexpr (TY == T_Q4_K) {
        const uint8_t* b = row + 144 * (g >> 3);
        const int sub = g & 7, j = sub >> 1, hi = sub & 1;
        int sc, m;
        k_scale_min(2 * j + hi, b + 4, sc, m);
        const float d = h2f(b) * sc, dm = h2f(b + 2) * m;
        const uint8_t* q = b + 16 + 32 * j;
        float a = 0.f, xs = 0.f;
        for (int l = 0; l < 32; ++l) {
            const int v = hi ? (q[l] >> 4) : (q[l] & 0xF);
            a += (float) v * xg[l];
            xs += xg[l];
        }
        s = d * a - dm * xs;
    } else if constexpr (TY == T_Q5_K) {
        const uint8_t* b = row + 176 * (g >> 3);
        const int sub = g & 7, j = sub >> 1, hi = sub & 1;
        int sc, m;
        k_scale_min(2 * j + hi, b + 4, sc, m);
        const float d = h2f(b) * sc, dm = h2f(b + 2) * m;
        const uint8_t* qh = b + 16;
        const uint8_t* q = b + 48 + 32 * j;
        const int bit = 2 * j + hi;
        float a = 0.f, xs = 0.f;
        for (int l = 0; l < 32; ++l) {
            const int v = (hi ? (q[l] >> 4) : (q[l] & 0xF)) + (((qh[l] >> bit) & 1) << 4);
            a += (float) v * xg[l];
            xs += xg[l];
        }
        s = d * a - dm * xs;
    } else if constexpr (TY == T_Q6_K) {
        const uint8_t* b = row + 224 * (g >> 3);   // Q6_K superblocks padded to 224 at the load
        const int sub = g & 7, n = sub >> 2, r = sub & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192 + 8 * n);
        const float d = h2f(b + 208);
        float a0 = 0.f, a1 = 0.f;
        for (int l = 0; l < 32; ++l) {
            int v;
            if (r == 0) v = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (r == 1) v = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (r == 2) v = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else v = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            if (l < 16) a0 += (float) (v - 32) * xg[l];
            else a1 += (float) (v - 32) * xg[l];
        }
        s = d * ((float) sc[2 * r] * a0 + (float) sc[2 * r + 1] * a1);
    }
    return s;
}

// Integers to floats without I2F, which sm_60 runs at a quarter of the FMA rate: a byte goes into the mantissa of 2^23 (PRMT)
// and 2^23 (plus the offset) comes off (FADD); exact, the same floats as the conversions.
// u8x4: 4 unsigned bytes minus off; s8x4: 4 signed bytes.
__device__ __forceinline__ float4 u8x4(uint32_t u, float off) {
    const float b = 8388608.f + off;
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - b,
                       __int_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - b);
}
__device__ __forceinline__ float4 s8x4(uint32_t w) { return u8x4(w ^ 0x80808080u, 128.f); }
// 28 Dec 2026, 404 Engine: a signed byte as a float in ONE issue slot: I2F with a byte selector (I2F.F32.S8 R, R.B1). The converter is a unit of its
// own, a quarter as fast, but other instructions go out beside it at the full rate (bench/mb_isa.cu: I2F + 3 others 62.7 a clock and SM); s8x4's PRMT
// (half rate) and FADD take 3 slots a weight. ptxas makes the selector from bfe.s32 + cvt.f32.s32 only: (float) (int8_t) (w >> 8) comes out as BFE,
// SHR, I2F. Exact both ways, so every product and sum keeps its bits
template <int K>
__device__ __forceinline__ float i8f(uint32_t w) {
    float f;
    asm("{\n\t.reg .b32 t;\n\tbfe.s32 t, %1, %2, 8;\n\tcvt.rn.f32.s32 %0, t;\n\t}" : "=f"(f) : "r"(w), "n"(8 * K));
    return f;
}
// 4 signed bytes. DC 0: s8x4. 1: four I2F, 16 clocks of the converter: hidden from 3 products a weight on. 2: three, and the top byte by SHR, IADD and FADD:
// 12 clocks, for 1 and 2 products a weight
template <int DC>
__device__ __forceinline__ float4 s8x4d(uint32_t w) {
    if constexpr (DC == 0) return s8x4(w);
    else if constexpr (DC == 1) return make_float4(i8f<0>(w), i8f<1>(w), i8f<2>(w), i8f<3>(w));
    else return make_float4(i8f<0>(w), i8f<1>(w), i8f<2>(w), __int_as_float(((int) w >> 24) + 0x4B400000) - 12582912.f);
}
__host__ __device__ constexpr int dc_of(int products) { return products >= 3 ? 1 : 2; }
// 8 six-bit values of Q6_K, less 32 and times 4, an I2F each: u's low nibbles (l) and its high ones (f), their upper two bits in hb at bits q2 and q2 + 4 of
// every byte (sl = 6 - q2, sh = 2 - q2). The value sits in a byte's upper six bits with its top bit turned round: that is 4 (v - 32) as an int8
__device__ __forceinline__ void q6x4(uint32_t u, uint32_t hb, int sl, int sh, float4& l, float4& f) {
    uint32_t a, b;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 500   // Kepler has no LOP3
    a = (((u << 2) & 0x3C3C3C3Cu) | ((hb << sl) & 0xC3C3C3C3u)) & 0xFCFCFCFCu ^ 0x80808080u;
    b = (((u >> 2) & 0x3C3C3C3Cu) | ((hb << sh) & 0xC3C3C3C3u)) & 0xFCFCFCFCu ^ 0x80808080u;
#else
    asm("lop3.b32 %0, %1, %2, 0x3C3C3C3C, 0xE4;" : "=r"(a) : "r"(u << 2), "r"(hb << sl));   // (x & c) | (y & ~c)
    asm("lop3.b32 %0, %1, %2, 0x3C3C3C3C, 0xE4;" : "=r"(b) : "r"(u >> 2), "r"(hb << sh));
    asm("lop3.b32 %0, %0, %1, 0x80808080, 0x6A;" : "+r"(a) : "r"(0xFCFCFCFCu));             // (x & y) ^ c
    asm("lop3.b32 %0, %0, %1, 0x80808080, 0x6A;" : "+r"(b) : "r"(0xFCFCFCFCu));
#endif
    l = s8x4d<1>(a), f = s8x4d<1>(b);
}
// Q4E_HCVT (27 Dec, 404 Engine): bytes to f32 through f16. PRMT runs at half rate on the P100 (31 a clock and SM against 61 for FADD / FFMA),
// so u8x4 costs 12 issue slots for 4 values. A byte masked into a half is an f16 subnormal, value * 2^-24 exactly, and HADD2.F32 widens it at full
// rate. The callers put the 2^24 back into a scale: every sum is the old one times a power of two, so the bits after it are the same.
#ifdef Q4E_HCVT
constexpr float HCV = 16777216.f;   // 2^24
__device__ __forceinline__ float2 h2x(uint32_t v) {   // two halves -> two floats
    return __half22float2(*(const __half2*) &v);
}
__device__ __forceinline__ float2 h2xb(uint32_t v, uint32_t bias) {   // (halves + bias), exact below 2^11 units
    return __half22float2(__hadd2(*(const __half2*) &v, *(const __half2*) &bias));
}
__device__ __forceinline__ float4 u8x4v(uint32_t u) {   // u8x4(u, 0) * 2^-24
    const float2 e = h2x(u & 0x00FF00FFu), o = h2x((u >> 8) & 0x00FF00FFu);
    return make_float4(e.x, o.x, e.y, o.y);
}
__device__ __forceinline__ float4 u8x4v32(uint32_t u) {   // u8x4(u, 32) * 2^-24 (-32 units: 0x8020)
    const float2 e = h2xb(u & 0x00FF00FFu, 0x80208020u), o = h2xb((u >> 8) & 0x00FF00FFu, 0x80208020u);
    return make_float4(e.x, o.x, e.y, o.y);
}
__device__ __forceinline__ float4 s8x4v(uint32_t w) {   // s8x4(w) * 2^-24 (-128 units: 0x8080)
    const float2 e = h2xb((w ^ 0x80808080u) & 0x00FF00FFu, 0x80808080u), o = h2xb(((w >> 8) ^ 0x80808080u) & 0x00FF00FFu, 0x80808080u);
    return make_float4(e.x, o.x, e.y, o.y);
}
#else
constexpr float HCV = 1.f;
__device__ __forceinline__ float4 u8x4v(uint32_t u) { return u8x4(u, 0.f); }
__device__ __forceinline__ float4 u8x4v32(uint32_t u) { return u8x4(u, 32.f); }
__device__ __forceinline__ float4 s8x4v(uint32_t w) { return s8x4(w); }
#endif
// Q4E_CHK builds (-DQ4E_CHK): bounds checks in the K/V and QSA kernels, a message and a trap on the first wrong index
#ifdef Q4E_CHK
#define Q4E_ASSERT(c, ...) do { if (!(c)) { printf(__VA_ARGS__); __trap(); } } while (0)
#else
#define Q4E_ASSERT(c, ...) do { } while (0)
#endif
// 4 f16 values (8-byte aligned) as a float4: K/V and QSA's keys (5 Dec)
__device__ __forceinline__ float4 h4f(uint2 u) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 ldh4(const __half* p) { return h4f(__ldg((const uint2*) p)); }
// the dot of 4 signed bytes with y0..y3, in the order the kernels wrote it before
__device__ __forceinline__ float dot_s8x4(uint32_t w, float y0, float y1, float y2, float y3) {
    const float4 f = s8x4(w);
    return f.x * y0 + f.y * y1 + f.z * y2 + f.w * y3;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// y[r] (+)= scale * W[r, :] . x, one warp a row; W rows of rb bytes, ncols columns
template <int TY>
__global__ void k_mv(const uint8_t* __restrict__ W, size_t rb, int ncols, const float* __restrict__ x, float* __restrict__ y,
                     int nrows, float scale, int accumulate) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const uint8_t* row = W + (size_t) r * rb;
    float s = 0.f;
    for (int g = lane; g < ncols / 32; g += 32) s += dot32<TY>(row, g, x);
    s = warp_sum(s);
    if (lane == 0) y[r] = (accumulate ? y[r] : 0.f) + scale * s;
}

// Q8_0 repacked at the load: the int8 values of a row one after another (q, nrows x ncols) and the scales apart
// (d, nrows x ncols/32). One warp a row, each lane 16 values a step: the loads are 512 contiguous bytes a warp.
__global__ void k_mv_q8(const int8_t* __restrict__ q, const __half* __restrict__ d, int ncols, const float* __restrict__ x,
                        float* __restrict__ y, int nrows, float scale, int accumulate) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const int8_t* qr = q + (size_t) r * ncols;
    const __half* dr = d + (size_t) r * (ncols >> 5);
    float s = 0.f;
    for (int c0 = lane * 16; c0 < ncols; c0 += 512) {
        const int4 w = *(const int4*) (qr + c0);
        const int8_t* wb = (const int8_t*) &w;
        const float4* xv = (const float4*) (x + c0);
        float a = 0.f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float4 xx = xv[v];
            a += (float) wb[4 * v] * xx.x + (float) wb[4 * v + 1] * xx.y + (float) wb[4 * v + 2] * xx.z + (float) wb[4 * v + 3] * xx.w;
        }
        s += __half2float(dr[c0 >> 5]) * a;
    }
    s = warp_sum(s);
    if (lane == 0) y[r] = (accumulate ? y[r] : 0.f) + scale * s;
}

// K-quant superblocks (256 values) by quarters of 64: lane q of 4 reads one quarter's bytes once.
// Q4_K / Q5_K quarter j: groups 2j (low nibbles of qs[32j..]) and 2j+1 (high nibbles), x at 64j.
// Q6_K quarter q: half n = q / 2 and runs (0, 2) or (1, 3): ql[64n + 32(q&1) + l], qh[32n + l].
template <int TY>
__device__ __forceinline__ float dotq(const uint8_t* __restrict__ b, int q, const float* __restrict__ x) {
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {   // values in order: quarter q is x[64 q ..]
        return iq_dot64<TY>(b, q, x + 64 * q);
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        int sc0, m0, sc1, m1;
        k_scale_min(2 * q, b + 4, sc0, m0);
        k_scale_min(2 * q + 1, b + 4, sc1, m1);
        const float d = h2f(b), dm = h2f(b + 2);
        const uint8_t* qs = b + (TY == T_Q4_K ? 16 : 48) + 32 * q;
        const float* x0 = x + 64 * q;
        float a0 = 0.f, a1 = 0.f, s0 = 0.f, s1 = 0.f;
        if constexpr (TY == T_Q4_K) {
#pragma unroll 8
            for (int l = 0; l < 32; ++l) {
                const int v = __ldg(qs + l);
                a0 += (float) (v & 0xF) * x0[l];
                a1 += (float) (v >> 4) * x0[32 + l];
                s0 += x0[l];
                s1 += x0[32 + l];
            }
        } else {
            const uint8_t* qh = b + 16;
#pragma unroll 8
            for (int l = 0; l < 32; ++l) {
                const int v = __ldg(qs + l), h = __ldg(qh + l) >> (2 * q);
                a0 += (float) ((v & 0xF) | ((h & 1) << 4)) * x0[l];
                a1 += (float) ((v >> 4) | ((h & 2) << 3)) * x0[32 + l];
                s0 += x0[l];
                s1 += x0[32 + l];
            }
        }
        return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
    } else {   // Q6_K
        const int n = q >> 1, o = q & 1;
        const uint8_t* ql = b + 64 * n + 32 * o;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192 + 8 * n);
        const float d = h2f(b + 208);
        const float* xr0 = x + 128 * n + 32 * o;        // run r0 = o:     128n + 32 o
        const float* xr1 = x + 128 * n + 64 + 32 * o;   // run r1 = o + 2: 128n + 64 + 32 o
        const int sh0 = 2 * o, sh1 = 2 * o + 4;
        float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll 8
        for (int l = 0; l < 32; ++l) {
            const int v = __ldg(ql + l), h = __ldg(qh + l);
            const float w0 = (float) (((v & 0xF) | (((h >> sh0) & 3) << 4)) - 32);
            const float w1 = (float) (((v >> 4) | (((h >> sh1) & 3) << 4)) - 32);
            if (l < 16) {
                a00 += w0 * xr0[l];
                a10 += w1 * xr1[l];
            } else {
                a01 += w0 * xr0[l];
                a11 += w1 * xr1[l];
            }
        }
        const int r0 = o, r1 = o + 2;
        return d * (sc[2 * r0] * a00 + sc[2 * r0 + 1] * a01 + sc[2 * r1] * a10 + sc[2 * r1 + 1] * a11);
    }
}
// y[r] (+)= scale * W[r, :] . x for K-quant rows: lane = superblock * 4 + quarter (8 superblocks a step)
template <int TY>
__global__ void k_mv_k(const uint8_t* __restrict__ W, size_t rb, int ncols, const float* __restrict__ x, float* __restrict__ y, int nrows,
                       float scale, int accumulate) {
    constexpr int SB = TY == T_Q4_K ? 144 : TY == T_Q5_K ? 176 : 224;   // Q6_K padded at the load
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const uint8_t* row = W + (size_t) r * rb;
    float s = 0.f;
    for (int sb = lane >> 2; sb < ncols / 256; sb += 8) s += dotq<TY>(row + (size_t) sb * SB, lane & 3, x + 256 * sb);
    s = warp_sum(s);
    if (lane == 0) y[r] = (accumulate ? y[r] : 0.f) + scale * s;
}
// F32 rows, float4 a lane (the router)
__global__ void k_mv_f32(const float* __restrict__ W, int ncols, const float* __restrict__ x, float* __restrict__ y, int nrows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const float4* w = (const float4*) (W + (size_t) r * ncols);
    const float4* xv = (const float4*) x;
    float s = 0.f;
    for (int i = lane; i < ncols / 4; i += 32) {
        const float4 a = __ldg(w + i), b = xv[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) y[r] = s;
}

// ------------------------------------------------------------------ the exchange of partial sums between the two cards
// Each card writes its partial sum and a counter; each waits for the other's counter and adds card 0's + card 1's (the same
// bits on both). host: through page-locked host memory both cards map; p2p: straight into the other card's memory.
constexpr int XR = 4;   // ring slots (a card is at most one exchange ahead of the other)
struct Xchg {
    float* slot[2];             // [XR][N] where card c's partials land, as card c writes them (host: mapped; p2p: in the reader's memory)
    volatile unsigned* flag[2]; // card c's counter, as the reader sees it
    float* rd_slot[2];          // the same, as the reading card sees them
    volatile unsigned* rd_flag[2];
};
// card c: its partial into slot c[k % XR], then its counter k + 1 (k: this card's exchange count in cnt[0])
__global__ void k_put(const float* __restrict__ part, float* slot, volatile unsigned* flag, const unsigned* __restrict__ cnt) {
    const unsigned k = cnt[0];
    float* s = slot + (size_t) (k % XR) * 16 * N;   // slots of TMAX (16) x N (q4e_win.cuh)
    for (int i = threadIdx.x; i < N; i += blockDim.x) s[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = k + 1;
}
// wait for the other card's counter k + 1, then full = slot0 + slot1 (own values from part), counter + 1
__global__ void k_get(const float* __restrict__ part, const float* other_slot, volatile unsigned* other_flag, unsigned* cnt, float* __restrict__ full,
                      int c) {
    const unsigned k = cnt[0];
    if (threadIdx.x == 0) {
        long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {   // ~20 s: the other card is gone
                printf("q4e: exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float* o = other_slot + (size_t) (k % XR) * 16 * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float mine = part[i], theirs = __ldcv(o + i);
        full[i] = c == 0 ? mine + theirs : theirs + mine;
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}
// the index and value of the largest of n logits (one block of 1024); base: the index of logits[0] in the vocabulary
__global__ void k_argmax(const float* __restrict__ l, int n, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int ix = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (l[i] > v) v = l[i], ix = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
        if (v2 > v || (v2 == v && i2 < ix)) v = v2, ix = i2;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = ix;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (bv[w] > v || (bv[w] == v && bi[w] < ix)) v = bv[w], ix = bi[w];
        out[0] = v;
        out[1] = __int_as_float(base + ix);
    }
}

// ------------------------------------------------------------------ small math
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

// block-wide sum of 256 threads (or fewer: blockDim.x a multiple of 32)
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = lane < nw ? part[lane] : 0.f;
    t = warp_sum(t);
    return t;
}

// y[seg][i] = x[seg][i] * rsqrt(mean(x[seg]^2) + eps) * w[seg * n_w_seg + i] (one block a segment of n values);
// w may be nullptr; wseg: the weight's stride between segments (0: one weight row for all)
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, int wseg, float eps) {
    const float* xs = x + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xs[i] * xs[i];
    s = block_sum(s);
    const float r = rsqrtf(s / n + eps);
    const float* ws = w ? w + (size_t) blockIdx.x * wseg : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) blockIdx.x * n + i] = xs[i] * r * (ws ? ws[i] : 1.f);
}

// ------------------------------------------------------------------ hyper-connections (HC = 4 streams of N)

// res[s][i] = e[i] for every stream
__global__ void k_hc_init(const float* __restrict__ e, float* __restrict__ res) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) res[i] = e[i % N];
}
// li[0..LR) -> lo = silu(li), li[LR..LR+HC) stays as the inject logits (both already scaled by 1/HC by k_mv)
__global__ void k_hc_lo(const float* __restrict__ li, float* __restrict__ lo) {
    const int i = threadIdx.x;
    if (i < LR) lo[i] = silu(li[i]);
}
// mixed[i] = mean_s xn[s][i] * sigmoid(gate[s][i])
__global__ void k_hc_mixed(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
    for (int c = 0; c < HC; ++c) s += xn[c * N + i] * sigm(gate[c * N + i]);
    mixed[i] = s * (1.f / HC);
}
// res[s][i] += out[i] * 2 sigmoid(inject[s])
__global__ void k_hc_combine(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    res[i] += out[i % N] * 2.f * sigm(inject[i / N]);
}

// ------------------------------------------------------------------ gated DeltaNet (this card's heads)
// conv1d with kernel 4 over the channels: out = silu(w0 s0 + w1 s1 + w2 s2 + w3 x); the state moves on by one
__global__ void k_gdn_conv(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ y, int nch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;
    const float* wc = w + 4 * c;
    float* sc = st + 3 * c;
    const float v = x[c];
    const float o = wc[0] * sc[0] + wc[1] * sc[1] + wc[2] * sc[2] + wc[3] * v;
    sc[0] = sc[1];
    sc[1] = sc[2];
    sc[2] = v;
    y[c] = silu(o);
}
// x / sqrt(sum x^2 + eps) per head of 128 (one block of 128 a head)
__global__ void k_l2norm128(float* __restrict__ x, float eps) {
    float* h = x + blockIdx.x * 128;
    const float v = h[threadIdx.x];
    const float s = block_sum(v * v);
    h[threadIdx.x] = v * rsqrtf(s + eps);
}
// one block of 128 threads a value head: thread j owns row j of the transposed state (S[:, j], 128 floats)
// S *= exp(g); d_j = (v_j - S[:, j] . k) beta; S[:, j] += k d_j; o_j = S[:, j] . q / sqrt(128)
// q, k: [8 key heads][128] (a value head h reads key head h % 8 here: this card's value heads are its key heads' two groups)
__global__ void k_gdn_step(float* __restrict__ S, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                           const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                           float* __restrict__ o, int nvh) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % (nvh / 2);
    __shared__ float ks[128], qs[128];
    ks[j] = k[kh * 128 + j];
    qs[j] = q[kh * 128 + j];
    __syncthreads();
    const float beta = sigm(ba[h]);
    const float a = ba[nvh + h] + dt_bias[h];
    const float sp = a > 20.f ? a : log1pf(__expf(a));
    const float g = __expf(sp * ssm_a[h]);
    float* row = S + ((size_t) h * 128 + j) * 128;
    float sk = 0.f;
    for (int i = 0; i < 128; ++i) {
        const float s = row[i] * g;
        row[i] = s;
        sk += s * ks[i];
    }
    const float d = (v[h * 128 + j] - sk) * beta;
    float sq = 0.f;
    for (int i = 0; i < 128; ++i) {
        const float s = row[i] + ks[i] * d;
        row[i] = s;
        sq += s * qs[i];
    }
    o[h * 128 + j] = sq * 0.08838834764831845f;   // 1/sqrt(128)
}
// o[h] = rms(o[h]) * w * sigmoid(z[h]) per head of 128 (one block of 128 a head)
__global__ void k_gdn_out(float* __restrict__ o, const float* __restrict__ w, const float* __restrict__ z, float eps) {
    float* h = o + blockIdx.x * 128;
    const float v = h[threadIdx.x];
    const float s = block_sum(v * v);
    h[threadIdx.x] = v * rsqrtf(s / 128.f + eps) * w[threadIdx.x] * sigm(z[blockIdx.x * 128 + threadIdx.x]);
}

// ------------------------------------------------------------------ full attention (this card's 8 query heads, its KV head)
// rms norm per head of 256 with weight, then NEOX rope on the first 64 dims at pos; one block of 256 a head
__global__ void k_qk_norm_rope(float* __restrict__ x, int stride, const float* __restrict__ w, const int* __restrict__ ppos, float base,
                               float eps) {
    const int pos = ppos[0];
    float* h = x + (size_t) blockIdx.x * stride;
    const int i = threadIdx.x;
    const float v = h[i];
    const float s = block_sum(v * v);
    __shared__ float t[256];
    t[i] = v * rsqrtf(s / 256.f + eps) * w[i];
    __syncthreads();
    float r = t[i];
    if (i < 64) {
        const int p = i & 31;
        const float th = (float) pos * powf(base, -(float) (2 * p) / 64.f);
        float sn, cs;
        sincosf(th, &sn, &cs);
        r = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i - 32] * sn + t[i] * cs;
    }
    h[i] = r;
}
// one block a query head: softmax over the cached keys 0..n-1 of the card's KV head, then the weighted values
// K, V: [n][256] f32; q: the head's 256 values (stride between heads 512 in the [q|gate] layout); out [8][256]
__global__ void k_attn_dec(const float* __restrict__ q, int qstride, const float* __restrict__ K, const float* __restrict__ V,
                           const int* __restrict__ ppos, int maxpos, float scale, float* __restrict__ sc, float* __restrict__ out) {
    const int h = blockIdx.x, t = threadIdx.x;   // 256 threads
    const int n = ppos[0] + 1;
    const float* qh = q + (size_t) h * qstride;
    float* s = sc + (size_t) h * maxpos;
    __shared__ float qs[256];
    qs[t] = qh[t];
    __syncthreads();
    float mx = -INFINITY;
    for (int p = t; p < n; p += blockDim.x) {
        const float* kp = K + (size_t) p * 256;
        float a = 0.f;
        for (int i = 0; i < 256; ++i) a += qs[i] * kp[i];
        a *= scale;
        s[p] = a;
        mx = fmaxf(mx, a);
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < (int) (blockDim.x >> 5); ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int p = t; p < n; p += blockDim.x) {
        const float e = __expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < n; ++p) acc += s[p] * V[(size_t) p * 256 + t];
    out[h * 256 + t] = acc / sum;
}
// this token's K and V rows into the cache at pos
__global__ void k_kv_store(const float* __restrict__ kv, float* __restrict__ K, float* __restrict__ V, const int* __restrict__ ppos) {
    const int i = threadIdx.x, pos = ppos[0];
    K[(size_t) pos * 256 + i] = kv[i];
    V[(size_t) pos * 256 + i] = kv[256 + i];
}
// out[h][i] *= sigmoid(gate[h][i]), gate at q + h * 512 + 256
__global__ void k_attn_gate(float* __restrict__ out, const float* __restrict__ qfull) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * 256) return;
    out[i] *= sigm(qfull[(i / 256) * 512 + 256 + (i % 256)]);
}

// ------------------------------------------------------------------ MoE
// softmax over 256 router logits, the top 8 and their weights normalized to sum 1 (one block of 256)
__global__ void k_route(const float* __restrict__ logit, int* __restrict__ sel, float* __restrict__ wsel) {
    __shared__ float p[256];
    const int t = threadIdx.x;
    const float l = logit[t];
    __shared__ float red[8];
    float mx = l;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    const float e = __expf(l - mx);
    const float s = block_sum(e);
    p[t] = e / s;
    __syncthreads();
    if (t == 0) {
        float ws = 0.f;
        bool used[256] = {};
        for (int k = 0; k < 8; ++k) {
            int b = -1;
            for (int i = 0; i < 256; ++i)
                if (!used[i] && (b < 0 || p[i] > p[b])) b = i;
            used[b] = true;
            sel[k] = b;
            wsel[k] = p[b];
            ws += p[b];
        }
        for (int k = 0; k < 8; ++k) wsel[k] /= ws;
    }
}
// h[e][r] = silu(gate_e[r] . x) * (up_e[r] . x) for the 8 picked experts and this card's 256 rows; one warp a (expert, row)
template <int TY>
__global__ void k_moe_gu(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes, const int* __restrict__ sel,
                         const float* __restrict__ x, float* __restrict__ h, int rows, int nexp) {
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= nexp * rows) return;
    const int k = w / rows, r = w % rows;
    const size_t off = (size_t) sel[k] * ebytes + (size_t) r * rb;
    float a = 0.f, b = 0.f;
    for (int g = lane; g < N / 32; g += 32) {
        a += dot32<TY>(G + off, g, x);
        b += dot32<TY>(U + off, g, x);
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) h[w] = silu(a) * b;
}
// y[r] += sum_k wsel[k] * down_k[r] . h[k] (down rows of 256 columns, this card's half of the FF)
template <int TY>
__global__ void k_moe_down(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                           const float* __restrict__ h, float* __restrict__ y, int cols, int nexp) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= N) return;
    float s = 0.f;
    for (int k = 0; k < nexp; ++k) {
        const uint8_t* row = Dw + (size_t) sel[k] * ebytes + (size_t) r * rb;
        float a = 0.f;
        for (int g = lane; g < cols / 32; g += 32) a += dot32<TY>(row, g, h + k * cols);
        s += wsel[k] * a;
    }
    s = warp_sum(s);
    if (lane == 0) y[r] += s;
}
// the same two with K-quant experts by quarters: gate|up one warp an (expert, row), lane = superblock * 4 + quarter
template <int TY>
__global__ void k_moe_gu_k(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes, const int* __restrict__ sel,
                           const float* __restrict__ x, float* __restrict__ h, int rows, int nexp) {
    constexpr int SB = TY == T_Q4_K ? 144 : TY == T_Q5_K ? 176 : 224;   // Q6_K padded at the load
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= nexp * rows) return;
    const int k = w / rows, r = w % rows;
    const size_t off = (size_t) sel[k] * ebytes + (size_t) r * rb + (size_t) (lane >> 2) * SB;   // 8 superblocks a 2048 row
    const float* xs = x + 256 * (lane >> 2);
    float a = dotq<TY>(G + off, lane & 3, xs), b = dotq<TY>(U + off, lane & 3, xs);
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) h[w] = silu(a) * b;
}
// down rows of one superblock (this card's 256 of the FF): one warp an output row, lane = expert * 4 + quarter
template <int TY>
__global__ void k_moe_down_k(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                             const float* __restrict__ h, float* __restrict__ y) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= N) return;
    const int k = lane >> 2;
    const uint8_t* row = Dw + (size_t) sel[k] * ebytes + (size_t) r * rb;
    float s = wsel[k] * dotq<TY>(row, lane & 3, h + 256 * k);
    s = warp_sum(s);
    if (lane == 0) y[r] += s;
}
// softmax over 256 router logits, the top 8 (by rounds of a block argmax, the lower index on ties) normalized to sum 1
__global__ void k_route2(const float* __restrict__ logit, int* __restrict__ sel, float* __restrict__ wsel) {
    __shared__ float red[8];
    __shared__ int redi[8];
    __shared__ float pk[8];
    const int t = threadIdx.x;
    const float l = logit[t];
    float mx = l;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    const float e = __expf(l - mx);
    const float s = block_sum(e);
    float p = e / s;
    for (int k = 0; k < 8; ++k) {
        float v = p;
        int ix = t;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) v = v2, ix = i2;
        }
        __syncthreads();
        if ((t & 31) == 0) red[t >> 5] = v, redi[t >> 5] = ix;
        __syncthreads();
        v = red[0];
        ix = redi[0];
        for (int w = 1; w < 8; ++w)
            if (red[w] > v || (red[w] == v && redi[w] < ix)) v = red[w], ix = redi[w];
        if (t == 0) sel[k] = ix, pk[k] = v;
        if (t == ix) p = -1.f;
    }
    __syncthreads();
    if (t == 0) {
        float ws = 0.f;
        for (int k = 0; k < 8; ++k) ws += pk[k];
        for (int k = 0; k < 8; ++k) wsel[k] = pk[k] / ws;
    }
}
// GDN step with the state as [head][i][j] (j: the value dimension): thread j of a head reads S[h][i][j] for all i, so a warp's
// loads are 128 contiguous bytes. Grid: heads x 4 blocks of 32 threads (j = 32 b + lane).
__global__ void k_gdn_step2(float* __restrict__ S, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                            const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                            float* __restrict__ o, int nvh) {
    const int h = blockIdx.x >> 2, j = (blockIdx.x & 3) * 32 + threadIdx.x;
    const int kh = h % (nvh / 2);
    __shared__ float ks[128], qs[128];
    for (int i = threadIdx.x; i < 128; i += 32) {
        ks[i] = k[kh * 128 + i];
        qs[i] = q[kh * 128 + i];
    }
    __syncthreads();
    const float beta = sigm(ba[h]);
    const float a = ba[nvh + h] + dt_bias[h];
    const float sp = a > 20.f ? a : log1pf(__expf(a));
    const float g = __expf(sp * ssm_a[h]);
    float* Sh = S + (size_t) h * 128 * 128 + j;
    float sk = 0.f;
#pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s = Sh[i * 128] * g;
        Sh[i * 128] = s;
        sk += s * ks[i];
    }
    const float d = (v[h * 128 + j] - sk) * beta;
    float sq = 0.f;
#pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s = Sh[i * 128] + ks[i] * d;
        Sh[i * 128] = s;
        sq += s * qs[i];
    }
    o[h * 128 + j] = sq * 0.08838834764831845f;
}
// silu(a) * b for the shared expert's rows
__global__ void k_swiglu(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(a[i]) * b[i];
}
// y[i] += sigmoid(g[0]) * s[i]
__global__ void k_add_gated(float* __restrict__ y, const float* __restrict__ s, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sigm(g[0]) * s[i];
}

// ------------------------------------------------------------------ PLE (layer 1)
// key [4][N] and the residual's query [4][N] are normed already: s_c = key_c . q_c / sqrt(N),
// gate_c = sigmoid(sign(s) sqrt(max(|s|, 1e-6))), gated[c][i] = value[i] * gate_c (one block of 256 a stream)
__global__ void k_ple_gate(const float* __restrict__ key, const float* __restrict__ qn, const float* __restrict__ value, float* __restrict__ gated) {
    const int c = blockIdx.x;
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += key[c * N + i] * qn[c * N + i];
    s = block_sum(s) * rsqrtf((float) N);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = sigm(s > 0.f ? mag : (s < 0.f ? -mag : 0.f));
    for (int i = threadIdx.x; i < N; i += blockDim.x) gated[c * N + i] = value[i] * g;
}
// depthwise causal conv over D channels, kernel 4, dilation 3: out = silu(sum_k w[c][k] x[c][t - (3 - k) 3]);
// hist holds the inputs at t-1 .. t-9 ([9][D], hist[0] = t-1); res[c] += gated[c] + out
__global__ void k_ple_conv(const float* __restrict__ xn, const float* __restrict__ w, float* __restrict__ hist, const float* __restrict__ gated,
                           float* __restrict__ res) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const float* wc = w + 4 * c;
    const float x = xn[c];
    const float o = wc[0] * hist[8 * D + c] + wc[1] * hist[5 * D + c] + wc[2] * hist[2 * D + c] + wc[3] * x;
    for (int k = 8; k > 0; --k) hist[k * D + c] = hist[(k - 1) * D + c];
    hist[c] = x;
    res[c] += gated[c] + silu(o);
}

}  // namespace q4e
