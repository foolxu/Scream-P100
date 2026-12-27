// hy41_mw.cuh (24 Dec 2026): the dense matrices times a window's T = 2 .. 8 vectors, the weights read once. k_mv1's sums in k_mv1's order, so a
// token's numbers do not depend on the window it is in. The block's x go through shared memory a segment at a time (32 lanes x 16 or 8 columns),
// four at a time and in lane order (no bank conflicts); a warp's weights are decoded once and the next segment's are on their way meanwhile
#pragma once
#include "hy41_kern.cuh"
__device__ __forceinline__ float h2f_lo(uint32_t w) { return __half2float(__low2half(as_h2(w))); }
template <int RPW, int TM, int NT = 256>
__global__ void __launch_bounds__(NT) k_mw(const MvG G, int T) {
    __shared__ __align__(16) float4 xs[TM][4][32];
    int j = 0;
    while (j + 1 < G.n && (int) blockIdx.x >= G.end[j]) ++j;
    const MvD M = G.d[j];
    const int lane = threadIdx.x & 31, rb = ((int) blockIdx.x - (j ? G.end[j - 1] : 0)) * (NT / 32) * RPW, r0 = min(rb + (int) (threadIdx.x >> 5) * RPW, M.rows - RPW);
    const float* xb = M.x + (size_t) (rb / M.rg) * M.xg;
    const bool e8 = M.type == W_E4M3;
    const int NG = e8 ? 4 : 2, CH = 128 * NG, nq = M.cols / (4 * NG);   // float4 a lane, columns a segment, uint4 a row
    const uint4* w = (const uint4*) M.w + (size_t) r0 * nq + lane;
    float s[RPW][TM];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < TM; ++t) s[r][t] = 0.f;
    uint4 q[RPW], n[RPW];
    auto fetch = [&](int c) {   // segment c / 32's
#pragma unroll
        for (int r = 0; r < RPW; ++r) n[r] = c + lane < nq ? __ldg(w + (size_t) r * nq + c) : make_uint4(0, 0, 0, 0);
    };
    fetch(0);
    for (int c = 0; c < nq; c += 32) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = n[r];
        __syncthreads();
        // the segment's x: row t, float4 (c * NG + i) of the vector to lane i / NG, place i % NG
#pragma unroll
        for (int k = 0; k < (TM * 128 + NT - 1) / NT; ++k) {
            const int u = threadIdx.x + NT * k, m = 32 * NG, t = u / m, i = u % m;
            if (t < T && t < TM) xs[t][i & (NG - 1)][i / NG] = c * NG + i < M.cols / 4 ? (e8 ? up100(__ldg((const float4*) (xb + (size_t) t * M.ldx) + c * NG + i)) : __ldg((const float4*) (xb + (size_t) t * M.ldx) + c * NG + i)) : make_float4(0, 0, 0, 0);
        }
        __syncthreads();
        if (c + 32 < nq) fetch(c + 32);
        if (e8) {
            const float k = bf2f(__ldg(M.sc + (size_t) (r0 >> 7) * (M.cols >> 7) + min((c + lane) >> 3, (M.cols >> 7) - 1))) * 0x1p20f;
            float v[RPW][16];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t a[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
#pragma unroll
                for (int g = 0; g < 4; ++g) v[r][4 * g] = e4<0>(a[g]), v[r][4 * g + 1] = e4<1>(a[g]), v[r][4 * g + 2] = e4<2>(a[g]), v[r][4 * g + 3] = e4<3>(a[g]);
            }
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                float a[RPW];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 x = xs[t][g][lane];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float b = g ? fmaf(v[r][4 * g], x.x, a[r]) : fmaf(v[r][0], x.x, 0.f);
                        a[r] = fmaf(v[r][4 * g + 3], x.w, fmaf(v[r][4 * g + 2], x.z, fmaf(v[r][4 * g + 1], x.y, b)));
                    }
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) s[r][t] = fmaf(k, a[r], s[r][t]);
            }
        } else {
            float v[RPW][8];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const float2 a = __half22float2(as_h2(q[r].x)), b = __half22float2(as_h2(q[r].y)), e = __half22float2(as_h2(q[r].z)), f = __half22float2(as_h2(q[r].w));
                v[r][0] = a.x, v[r][1] = a.y, v[r][2] = b.x, v[r][3] = b.y, v[r][4] = e.x, v[r][5] = e.y, v[r][6] = f.x, v[r][7] = f.y;
            }
#pragma unroll
            for (int t = 0; t < TM; ++t)
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float4 x = xs[t][g][lane];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) s[r][t] = fmaf(v[r][4 * g + 3], x.w, fmaf(v[r][4 * g + 2], x.z, fmaf(v[r][4 * g + 1], x.y, fmaf(v[r][4 * g], x.x, s[r][t]))));
                }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float f = e8 ? 1.f : M.rs[r0 + r];
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            float v = warp_sum(s[r][t]) * f;
            if (lane == 0 && M.gate && t < T) v *= sigm(M.gate[(size_t) t * M.ldy + r0 + r]);
            float* y = M.y + (size_t) t * M.ldy + r0 + r;
            if (lane == 0 && t < T && rb + (int) (threadIdx.x >> 5) * RPW < M.rows) *y = M.add ? *y + v : v;
        }
    }
}
