// p5000_dense.cuh (2026-12-21): the prompt path's dense Q8_0 products on Quadro P5000 (sm_61).
// GP104's FP16 runs at 1/64 of FP32, so prefill.cu runs the dense products in f32 on sm_61.  The old path expanded a
// whole slice of the Q8_0 weights to f32 (k_q8s_f32: 4x the weight bytes written and read again) and converted the f16
// activations to f32, then called cuBLAS SGEMM.  Here a block decodes a TM-row x 32-value step of the Q8_0 weights
// straight into a f32 shared tile (scale times int8 value, exact in f32) and multiplies it against BN token rows of the
// activations (f16 or f32 read directly).  Sums are in f32 in ascending k order (rounding-level equal to the SGEMM path,
// not its bits); there is no activation quantization.  Shared tiles are float4 chunks XOR-swizzled by k>>2 so both the
// transposed fill and the compute loads are bank-conflict free.
//
// FNX_P5000_DENSE_DP4A=1 (default 0, lossy): the same products with the activations quantized to int8 per 32 values
// (q8, f32 scale) and native DP4A on the int8 Q8_0 weights.  The f32 kernel stays the default.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "env.hpp"

namespace fnx {
namespace p5d {

constexpr int kTileK = 32;

// 4 values of XT (f32 or f16) at p as floats
template <typename XT> __device__ __forceinline__ float4 ld4(const XT* p);
template <> __device__ __forceinline__ float4 ld4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 ld4<__half>(const __half* p) {
    const __half2* h = reinterpret_cast<const __half2*>(p);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// out[t * ldo + row] = sum_k W[row][k] * X[t][k], W split Q8_0 [rows][cols], X [C][cols]
// TM rows per block, BN tokens per block, NT threads; each thread holds (TM >= 128 ? 8 : 4) rows and BN / TY tokens.
template <typename XT, int TM, int BN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB)
k_q8s_gemm32(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols, const XT* __restrict__ x,
             int C, float* __restrict__ out, int ldo) {
    constexpr int ROWS = TM >= 128 ? 8 : 4;
    constexpr int TX = TM / ROWS;           // threads along rows (one 4-row chunk per 4 rows a thread)
    constexpr int TY = NT / TX;             // threads along tokens
    constexpr int TOK = BN / TY;            // tokens a thread
    constexpr int NCHUNK = BN / 4;          // token chunks of 4 in Bs
    constexpr int ACH = TM / 4;             // row chunks of 4 in As
    constexpr int NRG = NT / 8;             // fill row-groups (rg = tid >> 3)
    static_assert(TOK >= 1 && BN == TOK * TY && BN % 4 == 0, "BN must divide into whole token chunks");
    static_assert(TX <= 32 && TY <= 32 && NRG <= 32, "thread layout");
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * BN;
    const int nb = cols >> 5;

    __shared__ float4 As[kTileK][ACH];
    __shared__ float4 Bs[kTileK][NCHUNK];

    float acc[ROWS][TOK];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TOK; ++t) acc[r][t] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += kTileK) {
        const int kb = k0 >> 5;
        const int rg = tid >> 3, kg = tid & 7, kbase = kg * 4;
        // weights: this thread's row chunks of 4 rows and 4 k values, global loads 32 bytes a row
        for (int c = rg; c < ACH; c += NRG) {
            uint32_t w[4];
            float sc[4];
            const int row = r0 + c * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int grow = row + r;
                if (grow < rows) {
                    w[r] = __ldg(reinterpret_cast<const uint32_t*>(q + (size_t) grow * cols + k0 + kbase));
                    sc[r] = __half2float(__ushort_as_half(__ldg(d + (size_t) grow * nb + kb)));
                } else {
                    w[r] = 0;
                    sc[r] = 0.0f;
                }
            }
            const int phys = c ^ (kg & (ACH - 1));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                As[kbase + j][phys] = make_float4((float) (int8_t) (w[0] >> (8 * j)) * sc[0], (float) (int8_t) (w[1] >> (8 * j)) * sc[1],
                                                  (float) (int8_t) (w[2] >> (8 * j)) * sc[2], (float) (int8_t) (w[3] >> (8 * j)) * sc[3]);
            }
        }
        // activations: the same row-group index is the token chunk
        for (int c = rg; c < NCHUNK; c += NRG) {
            const int tbase = t0 + c * 4;
            float4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int token = tbase + r;
                if (token < C) xv[r] = ld4<XT>(x + (size_t) token * cols + k0 + kbase);
                else xv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const int phys = c ^ (kg & (NCHUNK - 1));
            const float* v0 = reinterpret_cast<const float*>(&xv[0]);
            const float* v1 = reinterpret_cast<const float*>(&xv[1]);
            const float* v2 = reinterpret_cast<const float*>(&xv[2]);
            const float* v3 = reinterpret_cast<const float*>(&xv[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) Bs[kbase + j][phys] = make_float4(v0[j], v1[j], v2[j], v3[j]);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTileK; ++k) {
            const int sw = (k >> 2) & 7;
            const int swa = sw & (ACH - 1);
            const float4 a0 = As[k][tx ^ swa];
            const float4 a1 = ROWS == 8 ? As[k][(tx + TX) ^ swa] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float a[ROWS];
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            if constexpr (ROWS == 8) { a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w; }
            float b[TOK];
            const int swb = sw & (NCHUNK - 1);
            if constexpr (TOK >= 4) {
#pragma unroll
                for (int i = 0; i < TOK / 4; ++i) {
                    const float4 bv = Bs[k][(ty * (TOK / 4) + i) ^ swb];
                    b[4 * i + 0] = bv.x; b[4 * i + 1] = bv.y; b[4 * i + 2] = bv.z; b[4 * i + 3] = bv.w;
                }
            } else if constexpr (TOK == 2) {
                const float4 bv = Bs[k][(ty >> 1) ^ swb];
                if (ty & 1) { b[0] = bv.z; b[1] = bv.w; }
                else { b[0] = bv.x; b[1] = bv.y; }
            } else {
                const float4 bv = Bs[k][(ty >> 2) ^ swb];
                const float* bp = reinterpret_cast<const float*>(&bv);
                b[0] = bp[ty & 3];
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int t = 0; t < TOK; ++t) acc[r][t] = fmaf(a[r], b[t], acc[r][t]);
        }
        __syncthreads();
    }

    // epilogue: rows are in 4-row chunks, stored as float4 when the row tile is complete
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        const int token = t0 + ty * TOK + t;
        if (token >= C) continue;
#pragma unroll
        for (int ch = 0; ch < ROWS / 4; ++ch) {
            const int grow = r0 + (tx + ch * TX) * 4;
            float* dst = out + (size_t) token * ldo + grow;
            if (grow + 4 <= rows && ((uintptr_t) dst & 15) == 0) {
                *reinterpret_cast<float4*>(dst) =
                    make_float4(acc[4 * ch + 0][t], acc[4 * ch + 1][t], acc[4 * ch + 2][t], acc[4 * ch + 3][t]);
            } else {
                for (int r = 0; r < 4 && grow + r < rows; ++r) out[(size_t) token * ldo + grow + r] = acc[4 * ch + r][t];
            }
        }
    }
}

template <typename XT, int TM, int BN, int MINB, int NT = 256>
inline void launch_dense(const int8_t* q, const uint16_t* d, int rows, int cols, const XT* x, int C, float* out, int ldo,
                         cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + TM - 1) / TM), (unsigned) ((C + BN - 1) / BN));
    k_q8s_gemm32<XT, TM, BN, MINB, NT><<<grid, NT, 0, s>>>(q, d, rows, cols, x, C, out, ldo);
}

// FNX_P5000_DENSE_DP4A=1: out[t * ldo + row] = sum_k W[row][k] * X[t][k], W split Q8_0, X f32 or f16, with the
// activations quantized to int8 per 32 values (f32 scale) and native DP4A on the Q8_0 int8 weights.  Lossy against the
// f32 kernel above.  The activations are quantized once per call into a workspace (k_q8_quant: q8 words [C][cols] and
// f32 scales [C][cols/32]), then the GEMM reads the pre-quantized words directly: the row blocks share one quantization
// instead of repeating it per block.  k_q8s_dp4a has the same tile shapes as k_q8s_gemm32 (TM rows x BN tokens, NT
// threads): 16 row groups x 16 token groups, each thread holds RL = TM/16 rows (in 4-row chunks) and TL = BN/16
// tokens.  The k-step is one Q8_0 block (32 values): the weights go to shared word-major (Aw[word][row], 4 rows
// loaded at once), the quantized activations go to Bq[token][0..7] with the scale in word 8, then each thread runs its
// rows' and tokens' 8 DP4A per pair and folds the int32 sums into f32 with the product of the row and token scales.
template <typename XT>
__global__ void k_q8_quant(const XT* __restrict__ x, int C, int cols, int8_t* __restrict__ xq, float* __restrict__ xs) {
    const int nb = cols >> 5;
    const int cpad = (C + 255) & ~255;               // the DP4A kernel reads token tiles of up to 256 rows
    const size_t total = (size_t) cpad * nb, step = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int token = (int) (idx / nb), kb = (int) (idx - (size_t) token * nb);
        uint4* const dst = reinterpret_cast<uint4*>(xq + (size_t) token * cols + (size_t) kb * 32);
        if (token >= C) {
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
            xs[idx] = 0.0f;
            continue;
        }
        const XT* const xp = x + (size_t) token * cols + (size_t) kb * 32;
        float f[32];
        if constexpr (std::is_same<XT, float>::value) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(xp) + i);
                f[4 * i + 0] = v.x; f[4 * i + 1] = v.y; f[4 * i + 2] = v.z; f[4 * i + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(xp) + i);
                const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    f[8 * i + 2 * j] = __half2float(__ushort_as_half((uint16_t) (u[j] & 0xFFFFu)));
                    f[8 * i + 2 * j + 1] = __half2float(__ushort_as_half((uint16_t) (u[j] >> 16)));
                }
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(f[i]));
        const float dsc = amax * (1.0f / 127.0f);
        float inv;
        asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(amax));
        if (amax <= 0.0f) inv = 0.0f;
        inv *= 127.0f;
        auto qv = [inv](const float v) -> uint32_t {
            return uint32_t(__float_as_int(fmaf(v, inv, 12582912.0f)) - 0x4B400000) & 255u;
        };
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = qv(f[4 * j]) | (qv(f[4 * j + 1]) << 8) | (qv(f[4 * j + 2]) << 16) | (qv(f[4 * j + 3]) << 24);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        xs[idx] = dsc;
    }
}

template <int TM, int BN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB)
k_q8s_dp4a(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols,
           const int8_t* __restrict__ xq, const float* __restrict__ xs, int C, float* __restrict__ out, int ldo) {
    constexpr int RG = 16, TG = 16;
    constexpr int RL = TM / RG, TL = BN / TG;
    constexpr int NCH = RL / 4;                       // 4-row chunks a thread
    constexpr int AWS = TM + 4;                       // Aw stride in words (16-byte aligned)
    constexpr int NW = TM * 8 / NT;                   // weight words a thread loads a step
    constexpr int WPR = NT / TM;                      // threads per weight row
    static_assert(NT == 256 && RG * TG == NT && TM % (4 * RG) == 0 && BN % (4 * TG) == 0, "p5000 dense dp4a tile");
    static_assert(RL % 4 == 0 && (BN == 128 || BN == 256) && TM % 4 == 0 && (NW == 2 || NW == 4), "p5000 dense dp4a tile");
    static_assert(NT % TM == 0 && NT / TM == WPR, "p5000 dense dp4a load");
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * BN;
    const int nb = cols >> 5;

    __shared__ __align__(16) uint32_t Aw[8][AWS];   // [word][row] of the step's int8 weights
    __shared__ __align__(16) float Ws[TM];          // the step's weight scales
    __shared__ __align__(16) uint32_t Bq[BN][12];   // [token]: 8 q8 words, word 8 = f32 scale

    float acc[RL][TL];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TL; ++t) acc[r][t] = 0.0f;

    // 32-bit element offsets (the host checks rows*cols and cpad*cols < 2^32)
    const int row_local = tid / WPR, wbase = (tid % WPR) * NW;
    const int grow_raw = r0 + row_local;
    const uint32_t woff = (uint32_t) ((size_t) (grow_raw < rows ? grow_raw : 0) * cols) + wbase * 4;
    const bool scale_thr = tid < TM;
    const int srow_raw = r0 + tid;
    const bool srow_ok = srow_raw < rows;
    const uint32_t doff = (uint32_t) ((size_t) (srow_ok ? srow_raw : 0) * nb);
    const int act_tok = BN == NT ? t0 + tid : t0 + (tid >> 1);
    const uint32_t xoff = (uint32_t) ((size_t) act_tok * cols);
    const uint32_t soff = (uint32_t) ((size_t) (BN == NT ? t0 + tid : t0 + (tid < BN ? tid : 0)) * nb);

    for (int k0 = 0, kb = 0; k0 < cols; k0 += kTileK, ++kb) {
        // weights
        {
            const int8_t* const wp = q + woff + k0;
            if constexpr (NW == 4) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(wp));
                Aw[wbase + 0][row_local] = v.x;
                Aw[wbase + 1][row_local] = v.y;
                Aw[wbase + 2][row_local] = v.z;
                Aw[wbase + 3][row_local] = v.w;
            } else {
                const uint2 v = __ldg(reinterpret_cast<const uint2*>(wp));
                Aw[wbase + 0][row_local] = v.x;
                Aw[wbase + 1][row_local] = v.y;
            }
        }
        if (scale_thr) {
            const float sc = __half2float(__ushort_as_half(__ldg(d + doff + kb)));
            Ws[tid] = srow_ok ? sc : 0.0f;
        }
        // activations (padded workspace, no bounds checks)
        {
            const uint4* const xp = reinterpret_cast<const uint4*>(xq + xoff + k0);
            if constexpr (BN == NT) {
                const uint4 v0 = __ldg(xp + 0), v1 = __ldg(xp + 1);
                *reinterpret_cast<uint4*>(&Bq[tid][0]) = v0;
                *reinterpret_cast<uint4*>(&Bq[tid][4]) = v1;
                Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            } else {
                const int t = tid >> 1, half = tid & 1;
                *reinterpret_cast<uint4*>(&Bq[t][half * 4]) = __ldg(xp + half);
                if (tid < BN) Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            }
        }
        __syncthreads();

        // compute: one 4-row chunk at a time
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int rbase = 64 * c + 4 * ni;
            const float4 wsv = *reinterpret_cast<const float4*>(&Ws[rbase]);
            const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
            uint32_t ww[8][4];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint4 v = *reinterpret_cast<const uint4*>(&Aw[w][rbase]);
                ww[w][0] = v.x; ww[w][1] = v.y; ww[w][2] = v.z; ww[w][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const int t = 16 * i + ti;
                const uint4 xa = *reinterpret_cast<const uint4*>(&Bq[t][0]);
                const uint4 xb = *reinterpret_cast<const uint4*>(&Bq[t][4]);
                const float dx = __uint_as_float(Bq[t][8]);
                const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int a = __dp4a((int) ww[0][r], (int) xw[0], 0);
                    a = __dp4a((int) ww[1][r], (int) xw[1], a);
                    a = __dp4a((int) ww[2][r], (int) xw[2], a);
                    a = __dp4a((int) ww[3][r], (int) xw[3], a);
                    a = __dp4a((int) ww[4][r], (int) xw[4], a);
                    a = __dp4a((int) ww[5][r], (int) xw[5], a);
                    a = __dp4a((int) ww[6][r], (int) xw[6], a);
                    a = __dp4a((int) ww[7][r], (int) xw[7], a);
                    acc[4 * c + r][i] = fmaf(ws[r] * dx, (float) a, acc[4 * c + r][i]);
                }
            }
        }
        __syncthreads();
    }

    // epilogue: rows are 4-row chunks, stored as float4 when the row tile is complete and aligned
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int token = t0 + 16 * i + ti;
        if (token >= C) continue;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int grow_e = r0 + 64 * c + 4 * ni;
            float* dst = out + (size_t) token * ldo + grow_e;
            if (grow_e + 4 <= rows && ((uintptr_t) dst & 15) == 0) {
                *reinterpret_cast<float4*>(dst) = make_float4(acc[4 * c + 0][i], acc[4 * c + 1][i], acc[4 * c + 2][i],
                                                              acc[4 * c + 3][i]);
            } else {
                for (int r = 0; r < 4 && grow_e + r < rows; ++r) out[(size_t) token * ldo + grow_e + r] = acc[4 * c + r][i];
            }
        }
    }
}

template <int TM, int BN, int MINB, int NT = 256>
inline void launch_dense_dp4a(const int8_t* q, const uint16_t* d, int rows, int cols, const int8_t* xq,
                              const float* xs, int C, float* out, int ldo, cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + TM - 1) / TM), (unsigned) ((C + BN - 1) / BN));
    k_q8s_dp4a<TM, BN, MINB, NT><<<grid, NT, 0, s>>>(q, d, rows, cols, xq, xs, C, out, ldo);
}

struct DenseDp4aPlan {
    int tm, bn, minb;
};

// choose a (TM, BN) tile for the DP4A dense kernel, or return false to leave the product to the f32 paths.
// Measured on the P5000 (dense_plan_bench): 64x256 (2 blocks/SM) for C > 128, 64x128 (2 blocks/SM) for C <= 128;
// the 3-block 64x128 shape spills at its 80-register cap and is far slower.
inline bool dense_dp4a_plan(int rows, int cols, int C, DenseDp4aPlan& plan) {
    if (cols <= 0 || cols % kTileK != 0 || rows <= 0 || C < 64) return false;
    if ((long long) rows * cols >= (1LL << 32) || (long long) (C + 255) * cols >= (1LL << 32)) return false;
    auto blocks = [&](int tm, int bn) { return (long) ((rows + tm - 1) / tm) * ((C + bn - 1) / bn); };
    if (C <= 128) {
        if (blocks(64, 128) < 20) return false;
        plan = {64, 128, 2};
        return true;
    }
    if (blocks(64, 256) >= 20) {
        plan = {64, 256, 2};
        return true;
    }
    if (blocks(64, 128) >= 20) {
        plan = {64, 128, 2};
        return true;
    }
    return false;
}

template <typename XT>
inline bool dense_gemm32_dp4a(const int8_t* q, const uint16_t* d, int rows, int cols, const XT* x, int C, float* out,
                              int ldo, int8_t* xq, float* xs, size_t wcap, cudaStream_t s) {
    DenseDp4aPlan plan;
    if (!dense_dp4a_plan(rows, cols, C, plan)) return false;
    const int nb = cols >> 5;
    const size_t cpad = (size_t) ((C + 255) & ~255);
    if (cpad * (size_t) cols > wcap) return false;
    const size_t total = cpad * nb;
    k_q8_quant<XT><<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(x, C, cols, xq, xs);
    if (plan.bn == 256) launch_dense_dp4a<64, 256, 2>(q, d, rows, cols, xq, xs, C, out, ldo, s);
    else launch_dense_dp4a<64, 128, 2>(q, d, rows, cols, xq, xs, C, out, ldo, s);
    return true;
}

// pick a (TM, BN) tile, or return false to leave the product to the old expand + cuBLAS path (call only when dense_on()):
// the old path's cuBLAS SGEMM is slow from 64 tokens on (its kernel choice) and fast below; its fixed weight expansion
// is cheap for short columns once C is large, and for small matrices the direct kernel's grid is too small to hide the
// shared-tile latency.  Measured on the P5000 against the production shapes (dense_bench7..10): 64x256 for tall or
// few-row matrices at many tokens (reuses the weight tile over 256 tokens), 128x128 when its grid fills the 20 SMs,
// 64x128 for fewer rows (3 blocks/SM) and up to 128 tokens.
template <typename XT>
inline bool dense_gemm32(const int8_t* q, const uint16_t* d, int rows, int cols, const XT* x, int C, float* out, int ldo,
                         cudaStream_t s) {
    if (cols <= 0 || cols % kTileK != 0 || rows <= 0 || C < 64) return false;
    auto blocks = [&](int tm, int bn) { return (long) ((rows + tm - 1) / tm) * ((C + bn - 1) / bn); };
    if (cols <= 512 && C >= 512) return false;
    if (rows < 1024 && cols <= 4096) return false;
    if (C >= 1024 && blocks(64, 256) >= 40 && (rows >= 4096 || rows < 1024)) {
        launch_dense<XT, 64, 256, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (rows < 4096 && C <= 128 && blocks(64, 128) >= 40) {
        launch_dense<XT, 64, 128, 3>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(128, 128) >= 40) {
        launch_dense<XT, 128, 128, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(64, 128) >= 40) {
        launch_dense<XT, 64, 128, 3>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    if (blocks(64, 256) >= 40) {
        launch_dense<XT, 64, 256, 2>(q, d, rows, cols, x, C, out, ldo, s);
        return true;
    }
    return false;
}

// FNX_P5000_DENSE=1: the sm_61 dense prompt products through the direct Q8_0 f32 tile kernel (unset: on for sm_61).
// The P5000 prefix names the port, not a card check: the switch is compiled into every sm_61 build (all GP102/GP104 cards)
inline bool dense_on() {
    static const bool on = env_int("FNX_P5000_DENSE", 1) != 0;
    return on;
}

// FNX_P5000_DENSE_DP4A=1: the sm_61 dense prompt products on int8 activations and native DP4A instead of the f32 tile
// kernel (default 0, lossy against the f32 path)
inline bool dense_dp4a_on() {
    static const bool on = [] {
        const long long v = env_int("FNX_P5000_DENSE_DP4A", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_P5000_DENSE_DP4A: 0 (off) or 1 (on)");
        return v == 1;
    }();
    return on;
}

}  // namespace p5d
}  // namespace fnx
