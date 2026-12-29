// hy41_p12.cuh (24 Dec 2026): BF16 matrices in 12 bits a weight, nothing lost: a sign, 7 bits of mantissa and 4 of exponent under the row's power of two.
// FP16 numbers below 1 leave bits 14 and 2 .. 0 free, so of 8 weights three words hold the first six where FP16 has them and the last two in the words' free
// bits. A row: every 32 groups of 16 weights (two such triples a, b, c), first the groups' a0 b0 a1 b1, then their c0 c1
#pragma once
#include "hy41_mh.cuh"
__device__ __forceinline__ uint4 p12(uint32_t a, uint32_t b, uint32_t c) {   // 8 weights as FP16 pairs
    const uint32_t lo = ((a << 3) & 0x00380038u) | ((b << 6) & 0x01C001C0u) | ((c << 9) & 0x0E000E00u), hi = ((a << 1) & 0x80008000u) | ((b >> 1) & 0x20002000u) | ((c >> 2) & 0x10001000u);
    return make_uint4(a & 0xBFF8BFF8u, b & 0xBFF8BFF8u, c & 0xBFF8BFF8u, lo | hi);
}
struct P12 {
    uint4 ab;
    uint2 c;
    __device__ __forceinline__ void load(const uint32_t* row, int nq, int s, int l) {   // group s + l of a row of nq, s a multiple of 32
        const uint32_t* p = row + 6 * s;
        ab = __ldg((const uint4*) p + l), c = __ldg((const uint2*) (p + 4 * min(32, nq - s)) + l);
    }
    __device__ __forceinline__ uint4 lo() const { return p12(ab.x, ab.y, c.x); }
    __device__ __forceinline__ uint4 hi() const { return p12(ab.z, ab.w, c.y); }
};
// one token, x through L1
template <int RPW, int NT = 256>
__global__ void __launch_bounds__(NT) k_mv1p(const MvG G) {
    int j = 0;
    while (j + 1 < G.n && (int) blockIdx.x >= G.end[j]) ++j;
    const MvD M = G.d[j];
    const int lane = threadIdx.x & 31, r0 = (((int) blockIdx.x - (j ? G.end[j - 1] : 0)) * (NT / 32) + (threadIdx.x >> 5)) * RPW, nq = M.cols >> 4;
    if (M.type == W_E4M3) { mv1_rows<RPW, true>(M, r0); return; }
    if (r0 >= M.rows) return;
    const float4* x4 = (const float4*) (M.x + (size_t) (r0 / M.rg) * M.xg);
    const uint32_t* w = (const uint32_t*) M.w + (size_t) r0 * nq * 6;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
#pragma unroll 4
    for (int c = 0; c + lane < nq; c += 32) {
        const float4 x[4] = {__ldg(x4 + 4 * (c + lane)), __ldg(x4 + 4 * (c + lane) + 1), __ldg(x4 + 4 * (c + lane) + 2), __ldg(x4 + 4 * (c + lane) + 3)};
        P12 q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r].load(w + (size_t) r * nq * 6, nq, c, lane);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float t = s[r];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 v = h ? q[r].hi() : q[r].lo();
                const float2 a = __half22float2(as_h2(v.x)), b = __half22float2(as_h2(v.y)), e = __half22float2(as_h2(v.z)), f = __half22float2(as_h2(v.w));
                const float4 xa = x[2 * h], xb = x[2 * h + 1];
                t = fmaf(a.y, xa.y, fmaf(a.x, xa.x, t));
                t = fmaf(b.y, xa.w, fmaf(b.x, xa.z, t));
                t = fmaf(e.y, xb.y, fmaf(e.x, xb.x, t));
                t = fmaf(f.y, xb.w, fmaf(f.x, xb.z, t));
            }
            s[r] = t;
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(s[r]) * M.rs[r0 + r];
        if (lane == 0 && M.gate) v *= sigm(M.gate[r0 + r]);
        if (lane == 0) M.y[r0 + r] = M.add ? M.y[r0 + r] + v : v;
    }
}
// k_mh for these and the FP8 ones: T tokens, a segment is 512 columns for both
template <int RPW, int TM, int NT>
__global__ void __launch_bounds__(NT) k_mp(const MvG G, int T) {
#if HY41_P5000
    __shared__ __align__(16) float xs[TM][2][8][32];
#else
    __shared__ __align__(16) uint4 xs[TM][2][32];
#endif
    constexpr int P = RPW * TM <= 2 ? 2 : RPW * TM <= 4 ? 4 : RPW * TM <= 8 ? 8 : RPW * TM <= 16 ? 16 : 32;
    int j = 0;
    while (j + 1 < G.n && (int) blockIdx.x >= G.end[j]) ++j;
    const MvD M = G.d[j];
    const int lane = threadIdx.x & 31, rb = ((int) blockIdx.x - (j ? G.end[j - 1] : 0)) * (NT / 32) * RPW, r0 = min(rb + (int) (threadIdx.x >> 5) * RPW, M.rows - RPW), nq = M.cols >> 4;
    const float* xb = M.x + (size_t) (rb / M.rg) * M.xg;
    const bool e8 = M.type == W_E4M3;
    const uint32_t* w = (const uint32_t*) M.w + (size_t) r0 * nq * (e8 ? 4 : 6);
    const uint16_t* sc = M.sc + (size_t) (rb >> 7) * (M.cols >> 7);
    auto load = [&](P12& q, int r, int c) {
        if (e8) q.ab = __ldg((const uint4*) w + (size_t) r * nq + c + lane); else q.load(w + (size_t) r * nq * 6, nq, c, lane);
    };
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
    P12 n[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) n[r].ab = make_uint4(0, 0, 0, 0), n[r].c = make_uint2(0, 0);
    if (lane < nq)
#pragma unroll
        for (int r = 0; r < RPW; ++r) load(n[r], r, 0);
    for (int c = 0; c < nq; c += 32) {
        uint4 v[RPW][2];
        if (e8) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint4 b = n[r].ab;
                v[r][0] = make_uint4(e4h(b.x << 8), e4h(b.x), e4h(b.y << 8), e4h(b.y)), v[r][1] = make_uint4(e4h(b.z << 8), e4h(b.z), e4h(b.w << 8), e4h(b.w));
            }
        } else
#pragma unroll
            for (int r = 0; r < RPW; ++r) v[r][0] = n[r].lo(), v[r][1] = n[r].hi();
        __syncthreads();
#if HY41_P5000
#pragma unroll
        for (int z = 0; z < (TM * 128 + NT - 1) / NT; ++z) {
            const int u = threadIdx.x + NT * z, t = u >> 7, i = u & 127, at = 4 * c + i;
            if (t < T && t < TM) {
                const int l = i >> 2, p = i & 3, g = p >> 1, base = (p & 1) * 4;
                float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
                if (at < M.cols / 4) f = __ldg((const float4*) (xb + (size_t) t * M.ldx) + at);
                if (e8) {
                    const float k = at < M.cols / 4 ? bf2f(__ldg(sc + (at >> 5))) * 256.f * M.nrm : 0.f;
                    xs[t][g][base + 0][l] = f.x * k, xs[t][g][base + 1][l] = f.z * k, xs[t][g][base + 2][l] = f.y * k, xs[t][g][base + 3][l] = f.w * k;
                } else {
                    xs[t][g][base + 0][l] = f.x, xs[t][g][base + 1][l] = f.y, xs[t][g][base + 2][l] = f.z, xs[t][g][base + 3][l] = f.w;
                }
            }
        }
        __syncthreads();
        if (c + 32 < nq) {
            if (c + 32 + lane < nq) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) load(n[r], r, c + 32);
            } else
#pragma unroll
                for (int r = 0; r < RPW; ++r) n[r].ab = make_uint4(0, 0, 0, 0), n[r].c = make_uint2(0, 0);
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t vw[4] = {v[r][h].x, v[r][h].y, v[r][h].z, v[r][h].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 w = h2f(vw[j]);
#pragma unroll
                    for (int t = 0; t < TM; ++t) s[r * TM + t] = fmaf(w.x, xs[t][h][2 * j][lane], fmaf(w.y, xs[t][h][2 * j + 1][lane], s[r * TM + t]));
                }
            }
#else
#pragma unroll
        for (int z = 0; z < (TM * 128 + NT - 1) / NT; ++z) {
            const int u = threadIdx.x + NT * z, t = u >> 7, i = u & 127, at = 4 * c + i;
            if (t < T && t < TM) {
                float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
                if (at < M.cols / 4) f = __ldg((const float4*) (xb + (size_t) t * M.ldx) + at);
                if (e8) {   // (its bytes come out as the pairs 0 2 and 1 3; the scale of the 128 columns goes into x)
                    const float k = at < M.cols / 4 ? bf2f(__ldg(sc + (at >> 5))) * 256.f * M.nrm : 0.f;
                    f = make_float4(f.x * k, f.z * k, f.y * k, f.w * k);
                }
                ((uint2*) &xs[t][(i >> 1) & 1][i >> 2])[i & 1] = make_uint2(h2_bits(__floats2half2_rn(f.x, f.y)), h2_bits(__floats2half2_rn(f.z, f.w)));
            }
        }
        __syncthreads();
        if (c + 32 < nq) {
            if (c + 32 + lane < nq) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) load(n[r], r, c + 32);
            } else
#pragma unroll
                for (int r = 0; r < RPW; ++r) n[r].ab = make_uint4(0, 0, 0, 0), n[r].c = make_uint2(0, 0);
        }
#pragma unroll
        for (int t = 0; t < TM; ++t)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 x = xs[t][h][lane];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    a[r][t] = p5_hfma2(as_h2(v[r][h].w), as_h2(x.w), p5_hfma2(as_h2(v[r][h].z), as_h2(x.z), p5_hfma2(as_h2(v[r][h].y), as_h2(x.y), p5_hfma2(as_h2(v[r][h].x), as_h2(x.x), a[r][t]))));
            }
        if ((c & 32) || c + 32 >= nq)   // 16 products a half at most in FP16
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    const float2 f = __half22float2(a[r][t]);
                    s[r * TM + t] += f.x + f.y, a[r][t] = as_h2(0u);
                }
#endif
    }
    const float o1 = sums_to_lanes<P>(s);
    constexpr int D = 32 / P;
    const int id = lane / D, r = id / TM, t = id % TM;
    if (lane % D == 0 && r < RPW && t < T && rb + (int) (threadIdx.x >> 5) * RPW < M.rows) {
        float o = o1 * (e8 ? 1.f / M.nrm : M.rs[r0 + r]);
        const size_t at = (size_t) t * M.ldy + r0 + r;
        if (M.gate) o *= sigm(M.gate[at]);
        M.y[at] = M.add ? M.y[at] + o : o;
    }
}
