// hy41_av.cuh (24 Dec 2026): the values of a chunk's attention: k_att_v (hy41_pf.cuh) with 64 sums a lane instead of 32, so that a word read from shared
// memory feeds more products. A block: 16 heads of a token, 128 threads: a lane 8 heads x 8 of the rows' 512 values. The sums over 128 keys go to a second FP16
// sum, two values in a register, times 2^-6 (weights are exp(s - max) x ESC, not yet divided by their sum: a flat attention adds up to thousands)
#pragma once
#include "hy41_pf.cuh"

constexpr float AV_XS = 16.f;   // the output's power of two: averages of normed rows stay far below it, and FP16 sums hold rows up to 64 times that
// S, M: k_att_s's. Grid (H / 16, T)
__global__ void __launch_bounds__(128) k_att_v8(const float* __restrict__ S, int ldS, const float* __restrict__ M, int MS, int nm, int H, Keys K, int p0, const float* __restrict__ sink,
                                                __half* __restrict__ out, float* __restrict__ xs) {
    constexpr int KS = 16, KP = KS / 2, TH = 128, UP = KVL / 8, UT = KP * UP / TH, PS = TH / UP, FB = 128;   // units: a pair of keys, 8 values
    __shared__ __align__(16) uint32_t vs[KP * KVL];
#if HY41_P5000
    __shared__ __align__(16) float2 ws2[KP * 16];
#else
    __shared__ __align__(16) uint32_t ws[KP * 16];
#endif
    const int hb = blockIdx.x * 16, t = blockIdx.y, p = p0 + t, tid = threadIdx.x, hd = tid & 15, kp = tid >> 4, hg = tid >> 6, dl = (tid & 63) * 8, od = tid & 1;
    const int nk = K.count(t, p);
    const bool li = K.listed(t);
    const int* list = K.list + (size_t) t * TOPPOOL;
    const float* st = S + ((size_t) t * H + hb + hd) * ldS + 2 * kp;
    const float sk = __ldg(sink + hb + hd);
    float mx = sk;
    for (int i = 0; i < nm; ++i) mx = fmaxf(mx, M[((size_t) t * MS + i) * H + hb + hd]);
    float es = kp ? 0.f : __expf(sk - mx);
#if HY41_P5000
    float acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.f;
#else
    __half2 acc[8][8], hi[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = as_h2(0u);
#pragma unroll
        for (int j = 0; j < 4; ++j) hi[h][j] = as_h2(0u);
    }
#endif
    const int pr = tid / UP, d8 = (tid % UP) * 8;   // this thread's first pair of keys (the next one PS further), its 8 values
    uint4 a[UT], b[UT];
    float2 sc = make_float2(-INFINITY, -INFINITY);
    int at[UT];   // the pair's first position; the second is the next one (a list names groups of four, a window is a run)
    auto names = [&](int k0) {
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const int k = k0 + 2 * (pr + PS * i);
            at[i] = k >= nk ? -1 : li ? list_at(list, p, k) : p - nk + 1 + k;
        }
    };
    auto fetch = [&](int k0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const uint4* r = (const uint4*) (K.rows + (size_t) (at[i] - K.base) * KROW + d8);
            a[i] = at[i] >= 0 ? __ldg(r) : z;
            b[i] = at[i] >= 0 && k0 + 2 * (pr + PS * i) + 1 < nk ? __ldg(r + KROW / 8) : z;
        }
        sc = k0 + 2 * kp < nk ? __ldg((const float2*) (st + k0)) : make_float2(-INFINITY, -INFINITY);
        names(k0 + KS);
    };
#if HY41_P5000
    const uint32_t *v0 = vs + dl + od * 4, *v1 = vs + dl + (1 - od) * 4;
#else
    const uint32_t *wp = ws + hg * 8, *v0 = vs + dl + od * 4, *v1 = vs + dl + (1 - od) * 4;   // (every other lane takes its two words in turn: all banks at work)
#endif
    names(0), fetch(0);
    for (int k0 = 0; k0 < nk; k0 += KS) {
        const float e0 = __expf(sc.x - mx), e1 = __expf(sc.y - mx);   // (behind the last key: -inf)
        es += e0 + e1;
#if HY41_P5000
        __syncthreads();
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            uint32_t* o = vs + (pr + PS * i) * KVL + d8;
            const uint4 u = a[i], v = b[i];
            *(uint4*) o = make_uint4(__byte_perm(u.x, v.x, 0x5410u), __byte_perm(u.x, v.x, 0x7632u), __byte_perm(u.y, v.y, 0x5410u), __byte_perm(u.y, v.y, 0x7632u));
            *(uint4*) (o + 4) = make_uint4(__byte_perm(u.z, v.z, 0x5410u), __byte_perm(u.z, v.z, 0x7632u), __byte_perm(u.w, v.w, 0x5410u), __byte_perm(u.w, v.w, 0x7632u));
        }
        ws2[kp * 16 + hd] = make_float2(e0, e1);
        __syncthreads();
        if (k0 + KS < nk) fetch(k0 + KS);
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            float2 wv[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) wv[h] = ws2[i * 16 + hg * 8 + h];
            const uint4 c = *(const uint4*) (v0 + i * KVL), d = *(const uint4*) (v1 + i * KVL);
            const uint32_t vv[8] = {c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
            float2 vf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) vf[j] = h2f(vv[j]);
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(wv[h].x, vf[j].x, fmaf(wv[h].y, vf[j].y, acc[h][j]));
        }
#else
        const uint32_t w = h2_of(e0 * ESC, e1 * ESC);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            uint32_t* o = vs + (pr + PS * i) * KVL + d8;
            const uint4 u = a[i], v = b[i];
            *(uint4*) o = make_uint4(__byte_perm(u.x, v.x, 0x5410u), __byte_perm(u.x, v.x, 0x7632u), __byte_perm(u.y, v.y, 0x5410u), __byte_perm(u.y, v.y, 0x7632u));
            *(uint4*) (o + 4) = make_uint4(__byte_perm(u.z, v.z, 0x5410u), __byte_perm(u.z, v.z, 0x7632u), __byte_perm(u.w, v.w, 0x5410u), __byte_perm(u.w, v.w, 0x7632u));
        }
        ws[kp * 16 + hd] = w;
        __syncthreads();
        if (k0 + KS < nk) fetch(k0 + KS);
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const uint4 x = *(const uint4*) (wp + i * 16), y = *(const uint4*) (wp + i * 16 + 4), c = *(const uint4*) (v0 + i * KVL), d = *(const uint4*) (v1 + i * KVL);
            const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, v[8] = {c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] = add_h(wv[h], v[j], acc[h][j]);
        }
        if ((k0 & (FB - KS)) == FB - KS || k0 + KS >= nk) {
            const __half2 c = as_h2(0x24002400u);   // 2^-6
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 u = acc[h][2 * j], v = acc[h][2 * j + 1];
                    hi[h][j] = p5_hfma2(__halves2half2(p5_hadd(__low2half(u), __high2half(u)), p5_hadd(__low2half(v), __high2half(v))), c, hi[h][j]);
                    acc[h][2 * j] = acc[h][2 * j + 1] = as_h2(0u);
                }
        }
#endif
    }
    __syncthreads();
#if HY41_P5000
    float* fs = (float*) vs;
#else
    float* fs = (float*) ws;
#endif
    fs[kp * 16 + hd] = es;
    __syncthreads();
    if (kp == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < KP; ++i) s += fs[i * 16 + hd];
#if HY41_P5000
        fs[hd] = 1.f / (AV_XS * s);
#else
        fs[hd] = 64.f / (ESC * AV_XS * s);
#endif
    }
    __syncthreads();
    __half* o = out + ((size_t) t * H + hb + hg * 8) * KVL + dl;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float inv = fs[hg * 8 + h];
        uint32_t r[4];
#if HY41_P5000
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = h2_of(acc[h][2 * j] * inv, acc[h][2 * j + 1] * inv);
#else
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 v = __half22float2(hi[h][j]); r[j] = h2_of(v.x * inv, v.y * inv); }
#endif
        *(uint4*) (o + h * KVL) = od ? make_uint4(r[2], r[3], r[0], r[1]) : make_uint4(r[0], r[1], r[2], r[3]);
    }
    if (tid == 0 && blockIdx.x == 0) xs[t] = AV_XS;
}

// the residual streams' mixes (k_hc_mix) of 8 tokens a block: their sums over all of a row, so that a weight read serves 8 tokens. Grid (T / 8)
__global__ void __launch_bounds__(256) k_hc_mix8(const float* __restrict__ R, int T, const float* __restrict__ fn, float* __restrict__ part) {
    __shared__ float red[8][72];
    const int t0 = blockIdx.x * 8, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    float s[8][9];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int j = 0; j < 9; ++j) s[t][j] = 0.f;
    const int nt = min(8, T - t0);
    for (int b = 0; b < HCB / 4; ++b) {   // four columns a thread and step
        const int i = b * 1024 + tid * 4;
        float4 f[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = __ldg((const float4*) (fn + (size_t) j * DR + i));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= nt) break;
            const float4 x = __ldg((const float4*) (R + (size_t) (t0 + t) * DR + i));
            s[t][0] = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, s[t][0]))));
#pragma unroll
            for (int j = 0; j < 8; ++j) s[t][1 + j] = fmaf(x.x, f[j].x, fmaf(x.y, f[j].y, fmaf(x.z, f[j].z, fmaf(x.w, f[j].w, s[t][1 + j]))));
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const float a = warp_sum(s[t][j]);
            if (l == 0) red[w][t * 9 + j] = a;
        }
    __syncthreads();
    if (tid < 72 && tid / 9 < nt) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += red[i][tid];
        part[(size_t) (t0 + tid / 9) * HCB * 9 + tid % 9] = a;
    }
}
