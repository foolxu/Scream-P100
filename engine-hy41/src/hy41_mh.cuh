// hy41_mh.cuh (24 Dec 2026): a window's dense products in FP16 pairs: the vectors go through shared memory as FP16 (the FP8 matrices' scales of 128 columns
// already in them), up to 16 products a half are added in FP16 and then go to an FP32 sum. Half of k_mw's instructions, 2e-4 .. 4e-4 of rounding error
#pragma once
#include "hy41_mw.cuh"
#include "hy41_step.cuh"
__device__ __forceinline__ uint32_t e4h(uint32_t t) {   // two E4M3 numbers in bits 8-15 and 24-31 as FP16 ones, times 2^-8
    return ((t & 0x80008000u) | ((t >> 1) & 0x7FFF7FFFu)) & 0xBF80BF80u;
}
template <int RPW, int TM, int NT>
__global__ void __launch_bounds__(NT) k_mh(const MvG G, int T) {
#if HY41_P5000
    __shared__ __align__(16) float xs[TM][2][8][32];
#else
    __shared__ __align__(16) uint4 xs[TM][2][32];
#endif
    constexpr int P = RPW * TM <= 2 ? 2 : RPW * TM <= 4 ? 4 : RPW * TM <= 8 ? 8 : RPW * TM <= 16 ? 16 : 32, KS = 2;
    int j = 0;
    while (j + 1 < G.n && (int) blockIdx.x >= G.end[j]) ++j;
    const MvD M = G.d[j];
    const int lane = threadIdx.x & 31, rb = ((int) blockIdx.x - (j ? G.end[j - 1] : 0)) * (NT / 32) * RPW, r0 = min(rb + (int) (threadIdx.x >> 5) * RPW, M.rows - RPW);
    const float* xb = M.x + (size_t) (rb / M.rg) * M.xg;
    const bool e8 = M.type == W_E4M3;
    const int NG = e8 ? 4 : 2, nq = M.cols / (4 * NG);
    const uint4* w = (const uint4*) M.w + (size_t) r0 * nq + lane;
    const uint16_t* sc = M.sc + (size_t) (rb >> 7) * (M.cols >> 7);
#if HY41_P5000
    float s[RPW * TM < P ? P : RPW * TM];
#pragma unroll
    for (int i = 0; i < P; ++i) s[i] = 0.f;
#else
    __half2 a[RPW][TM];
    float s[RPW * TM < P ? P : RPW * TM];
#pragma unroll
    for (int i = 0; i < P; ++i) s[i] = 0.f;
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < TM; ++t) a[r][t] = as_h2(0u);
#endif
    uint4 q[RPW], n[RPW];
    auto fetch = [&](int c) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) n[r] = c + lane < nq ? __ldg(w + (size_t) r * nq + c) : make_uint4(0, 0, 0, 0);
    };
    fetch(0);
    int k = 0;
    for (int c = 0; c < nq; c += 32) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = n[r];
        __syncthreads();
#if HY41_P5000
#pragma unroll
        for (int z = 0; z < (TM * 128 + NT - 1) / NT; ++z) {
            const int u = threadIdx.x + NT * z, m = 32 * NG, t = u / m, i = u % m;
            if (t < T && t < TM) {
                const int at = c * NG + i, l = i / NG, p = i & (NG - 1), g = p >> 1, base = (p & 1) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (at < M.cols / 4) v = __ldg((const float4*) (xb + (size_t) t * M.ldx) + at);
                if (e8) {
                    const float f = at < M.cols / 4 ? bf2f(__ldg(sc + (at >> 5))) * 256.f * M.nrm : 0.f;
                    xs[t][g][base + 0][l] = v.x * f, xs[t][g][base + 1][l] = v.z * f, xs[t][g][base + 2][l] = v.y * f, xs[t][g][base + 3][l] = v.w * f;
                } else {
                    xs[t][g][base + 0][l] = v.x, xs[t][g][base + 1][l] = v.y, xs[t][g][base + 2][l] = v.z, xs[t][g][base + 3][l] = v.w;
                }
            }
        }
        __syncthreads();
        if (c + 32 < nq) fetch(c + 32);
        if (e8) {
            uint32_t v[RPW][8];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t b[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
                for (int g = 0; g < 4; ++g) v[r][2 * g] = e4h(b[g] << 8), v[r][2 * g + 1] = e4h(b[g]);
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 w = h2f(v[r][4 * g + j]);
#pragma unroll
                        for (int t = 0; t < TM; ++t) s[r * TM + t] = fmaf(w.x, xs[t][g][2 * j][lane], fmaf(w.y, xs[t][g][2 * j + 1][lane], s[r * TM + t]));
                    }
        } else
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t qw[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 w = h2f(qw[j]);
#pragma unroll
                    for (int t = 0; t < TM; ++t) s[r * TM + t] = fmaf(w.x, xs[t][0][2 * j][lane], fmaf(w.y, xs[t][0][2 * j + 1][lane], s[r * TM + t]));
                }
            }
#else
#pragma unroll
        for (int z = 0; z < (TM * 128 + NT - 1) / NT; ++z) {
            const int u = threadIdx.x + NT * z, m = 32 * NG, t = u / m, i = u % m;
            if (t < T && t < TM) {
                const int at = c * NG + i;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (at < M.cols / 4) v = __ldg((const float4*) (xb + (size_t) t * M.ldx) + at);
                uint2 h;
                if (e8) {
                    const float f = at < M.cols / 4 ? bf2f(__ldg(sc + (at >> 5))) * 256.f * M.nrm : 0.f;
                    h.x = h2_bits(__floats2half2_rn(v.x * f, v.z * f)), h.y = h2_bits(__floats2half2_rn(v.y * f, v.w * f));
                } else h.x = h2_bits(__floats2half2_rn(v.x, v.y)), h.y = h2_bits(__floats2half2_rn(v.z, v.w));
                const int p = i & (NG - 1);
                ((uint2*) &xs[t][p >> 1][i / NG])[p & 1] = h;
            }
        }
        __syncthreads();
        if (c + 32 < nq) fetch(c + 32);
        if (e8) {
            uint32_t v[RPW][8];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t b[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
                for (int g = 0; g < 4; ++g) v[r][2 * g] = e4h(b[g] << 8), v[r][2 * g + 1] = e4h(b[g]);
            }
#pragma unroll
            for (int t = 0; t < TM; ++t)
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint4 x = xs[t][g][lane];
#pragma unroll
                    for (int r = 0; r < RPW; ++r)
                        a[r][t] = p5_hfma2(as_h2(v[r][4 * g + 3]), as_h2(x.w), p5_hfma2(as_h2(v[r][4 * g + 2]), as_h2(x.z), p5_hfma2(as_h2(v[r][4 * g + 1]), as_h2(x.y), p5_hfma2(as_h2(v[r][4 * g]), as_h2(x.x), a[r][t]))));
                }
        } else
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const uint4 x = xs[t][0][lane];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    a[r][t] = p5_hfma2(as_h2(q[r].w), as_h2(x.w), p5_hfma2(as_h2(q[r].z), as_h2(x.z), p5_hfma2(as_h2(q[r].y), as_h2(x.y), p5_hfma2(as_h2(q[r].x), as_h2(x.x), a[r][t]))));
            }
        if (++k == (e8 ? KS : 2 * KS) || c + 32 >= nq) {
            k = 0;
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    const float2 f = __half22float2(a[r][t]);
                    s[r * TM + t] += f.x + f.y, a[r][t] = as_h2(0u);
                }
        }
#endif
    }
    const float v = sums_to_lanes<P>(s);
    constexpr int D = 32 / P;
    const int id = lane / D, r = id / TM, t = id % TM;
    if (lane % D == 0 && r < RPW && t < T && rb + (int) (threadIdx.x >> 5) * RPW < M.rows) {
        float o = v * (e8 ? 1.f / M.nrm : M.rs[r0 + r]);
        const size_t at = (size_t) t * M.ldy + r0 + r;
        if (M.gate) o *= sigm(M.gate[at]);
        M.y[at] = M.add ? M.y[at] + o : o;
    }
}
