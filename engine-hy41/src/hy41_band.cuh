// hy41_band.cuh (24 Dec 2026): the window layers' attention of a long chunk with keys and values per head. The rows in memory are latent ones (512 + 64)
// all heads share, and a token's 512 of them are scored in 576 dimensions and summed in 512, a head at a time. A long chunk's neighbours see nearly the
// same window, so every position's keys (192 of K_b c and the 64 roped ones) and values (256, V_b c) are made once, and a head's 128 tokens x 640 positions
// are two plain products of 256 dimensions (tile8), with the softmax in between:
//   k_kt         K_b turned round: rows of 192 dimensions x 512 of the latent (the writing path keeps it the other way)
//   k_band_rows  the products' FP32 rows as FP16 ones, a head after another; a power of two a position
//   k_band_q     a token's queries [K_b's 192 | 64 roped] / 16 a head, a power of two a head
//   k_band_s     scores of 128 tokens x 64 positions of one head, and their largest a token
//   k_band_w     exp(s - max) over their sum with the head's sink, times the positions' powers of two, as FP16
//   k_band_v     their products with the values: 128 tokens x 64 of the 256 dimensions
#pragma once
#include "hy41_pf8.cuh"

constexpr int BKT = 64, BKW = SWA + 128, BKN = BKW / BKT;   // positions a tile, positions a block of 128 tokens looks at, their tiles
constexpr float BWS = 32.f;                                 // the weights in FP16 are held times this
struct Band {
    const __half *Q, *K, *V;             // [head][ldq][256], [head][ldk][256]: position b0 + i at i
    const float *qs, *ks, *vs, *sink;    // [head][ldq], [ldk], [ldk], [head]
    float *S, *M;                        // [token][head][BKW], [token][head][BKN]
    __half* W;                           // [head][ldq][BKW]
    float* O;                            // [token][head][256]
    int H, n, p0, b0, ldq, ldk;          // tokens at positions p0 ..
};
__global__ void __launch_bounds__(256) k_ones(float* p, int n) { for (int i = threadIdx.x; i < n; i += 256) p[i] = 1.f; }
// grid (H, NOPE / 16)
__global__ void __launch_bounds__(128) k_kt(const void* __restrict__ w, const float* __restrict__ rs, int type, __half* __restrict__ out, float* __restrict__ os) {
    __shared__ float v[16][KVL];
    __shared__ float inv[16];
    const int h = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    for (int c = tid; c < KVL; c += 128) {
        const size_t r = (size_t) h * KVL + c;
        uint4 a, b;
        if (type == W_P12) {
            P12 q;
            q.load((const uint32_t*) w + r * (NOPE / 16 * 6), NOPE / 16, 0, g);
            a = q.lo(), b = q.hi();
        } else {
            const uint4* p = (const uint4*) w + r * (NOPE / 8) + 2 * g;
            a = __ldg(p), b = __ldg(p + 1);
        }
        const float k = rs[r];
        const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float2 f = __half22float2(as_h2(x[i])); v[2 * i][c] = f.x * k, v[2 * i + 1][c] = f.y * k; }
    }
    __syncthreads();
    const int j = tid >> 3;   // eight threads a row
    float mx = 0.f;
    for (int c = tid & 7; c < KVL; c += 8) mx = fmaxf(mx, fabsf(v[j][c]));
#pragma unroll
    for (int o = 4; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = up_exp(mx);
    if ((tid & 7) == 0) inv[j] = pow2(-e), os[(size_t) h * NOPE + 16 * g + j] = pow2(e);
    __syncthreads();
    __half* o = out + ((size_t) h * NOPE + 16 * g + j) * KVL;
    const float k = inv[j];
    for (int c = tid & 7; c < KVL / 8; c += 8) {
        const float* p = v[j] + 8 * c;
        *(uint4*) (o + 8 * c) = make_uint4(h2_of(p[0] * k, p[1] * k), h2_of(p[2] * k, p[3] * k), h2_of(p[4] * k, p[5] * k), h2_of(p[6] * k, p[7] * k));
    }
}
// f: [t][H][192] and the latent rows' last 64 (KEY), or [t][H][256]. Block t is position pos0 + t; before the text's start and behind the chunk: zeros
template <bool KEY>
__global__ void __launch_bounds__(256) k_band_rows(const float* __restrict__ f, const __half* __restrict__ rows, int H, int n, int pos0, __half* __restrict__ out, int ldk, float* __restrict__ xs) {
    __shared__ float red[32];
    constexpr int HW = KEY ? NOPE : HD;
    const int t = blockIdx.x, tid = threadIdx.x, U = H * HD / 8;   // units of 8 values
    const bool on = t < n && pos0 + t >= 0;
    auto get = [&](int u, float4& a, float4& b) {
        const int h = u / (HD / 8), d = u % (HD / 8) * 8;
        if (KEY && d >= NOPE) {
            const uint4 v = __ldg((const uint4*) (rows + (size_t) t * KROW + KVL + d - NOPE));
            const float2 p = __half22float2(as_h2(v.x)), q = __half22float2(as_h2(v.y)), r = __half22float2(as_h2(v.z)), s = __half22float2(as_h2(v.w));
            a = make_float4(p.x, p.y, q.x, q.y), b = make_float4(r.x, r.y, s.x, s.y);
        } else {
            const float4* p = (const float4*) (f + (size_t) t * H * HW + h * HW + d);
            a = __ldg(p), b = __ldg(p + 1);
        }
    };
    float mx = 0.f;
    float4 a, b;
    if (on) for (int u = tid; u < U; u += 256) get(u, a, b), mx = fmaxf(mx, fmaxf(amax4(a), amax4(b)));
    const int e = up_exp(block_max(mx, red));
    const float inv = pow2(-e);
    for (int u = tid; u < U; u += 256) {
        uint4 o = make_uint4(0, 0, 0, 0);
        if (on) get(u, a, b), o = pairs8<0>(mul4(a, inv), mul4(b, inv));
        *(uint4*) (out + ((size_t) (u / (HD / 8)) * ldk + t) * HD + u % (HD / 8) * 8) = o;
    }
    if (tid == 0) xs[t] = on ? pow2(e) : 1.f;
}
// a warp a head; grid (H / 8, n)
__global__ void __launch_bounds__(256) k_band_q(const float* __restrict__ q, int H, int p0, float base, __half* __restrict__ out, int ldq, float* __restrict__ qs) {
    const int t = blockIdx.y, h = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const float* r = q + ((size_t) t * H + h) * HD;
    float2 v[4];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __ldg((const float2*) r + 32 * i + l);
        if (i == 3) rope_pair(v[i].x, v[i].y, rope_at(p0 + t, l), l, base);
        mx = fmaxf(mx, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = up_exp(mx);
    const float inv = pow2(-e);
    uint32_t* o = (uint32_t*) (out + ((size_t) h * ldq + t) * HD);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[32 * i + l] = h2_of(v[i].x * inv, v[i].y * inv);
    if (l == 0) qs[(size_t) h * ldq + t] = pow2(e) * (1.f / 16.f);
}
// Token i of a block (its position is SWA + i of the block's BKW) sees the positions i + 1 .. i + SWA. Grid (BKN, H, n / 128)
__global__ void __launch_bounds__(128, 3) k_band_s(const Band B) {
    constexpr int CS = 32, NS = HD / CS;
#if HY41_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][128 + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][128 + 4];
#endif
    const int tid = threadIdx.x, kt = blockIdx.x, h = blockIdx.y, t0 = blockIdx.z * 128, tg = (tid >> 3) * 8, rg = (tid & 7) * 8;
    const int first = B.p0 + t0 - SWA + kt * BKT, at = first - B.b0;   // the tile's first position, its place in K
    float* M = B.M + ((size_t) (t0 + tg) * B.H + h) * BKN + kt;
    if (first + BKT <= 0) {   // before the text
        if ((tid & 7) == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (t0 + tg + i < B.n) M[(size_t) i * B.H * BKN] = -INFINITY;
        return;
    }
    const uint4* wp[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { const int u = tid + 128 * j; wp[j] = (const uint4*) (B.K + ((size_t) h * B.ldk + at + (u & 63)) * HD) + (u >> 6); }
    const uint4* xp = t0 + tid < B.n ? (const uint4*) (B.Q + ((size_t) h * B.ldq + t0 + tid) * HD) : nullptr;
    uint4 q[2], x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = make_uint4(0, 0, 0, 0);
    float sum[8][8];
    const bool act = t0 + tg < B.n;
    tile8<128, CS, HD>(HD, act, ws, xw,
        [&](int s) {
#pragma unroll
            for (int j = 0; j < 2; ++j) q[j] = __ldg(wp[j] + s * 4);
            if (xp)
#pragma unroll
                for (int j = 0; j < 4; ++j) x[j] = __ldg(xp + s * 4 + j);
        },
        [&](int) {
#if HY41_P5000
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u = tid + 128 * j, r = u & 63, g = u >> 6;
                const uint32_t qv[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 ff = h2f(qv[i]);
                    ws[8 * g + 2 * i][r] = ff.x, ws[8 * g + 2 * i + 1][r] = ff.y;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t xv[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 ff = h2f(xv[i]);
                    xw[8 * j + 2 * i][tid] = ff.x, xw[8 * j + 2 * i + 1][tid] = ff.y;
                }
            }
#else
#pragma unroll
            for (int j = 0; j < 2; ++j) { const int u = tid + 128 * j, r = u & 63, g = u >> 6; ws[4 * g][r] = q[j].x, ws[4 * g + 1][r] = q[j].y, ws[4 * g + 2][r] = q[j].z, ws[4 * g + 3][r] = q[j].w; }
#pragma unroll
            for (int j = 0; j < 4; ++j) xw[4 * j][tid] = x[j].x, xw[4 * j + 1][tid] = x[j].y, xw[4 * j + 2][tid] = x[j].z, xw[4 * j + 3][tid] = x[j].w;
#endif
        }, sum);
    if (!act) return;
    const float4 ka = __ldg((const float4*) (B.ks + at + rg)), kb = __ldg((const float4*) (B.ks + at + rg + 4));   // (unaligned: see the caller)
    const float ks[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + tg + i, k = kt * BKT + rg, lo = max(tg + i + 1, k - first - rg), hi = tg + i + SWA;   // k - first - rg = kt BKT - first: the text's first position
        if (t >= B.n) break;
        const float f = B.qs[(size_t) h * B.ldq + t];
        float v[8], mx = -INFINITY;
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = k + r >= lo && k + r <= hi ? sum[i][r] * f * ks[r] : -INFINITY, mx = fmaxf(mx, v[r]);
        float4* o = (float4*) (B.S + ((size_t) t * B.H + h) * BKW + k);
        o[0] = make_float4(v[0], v[1], v[2], v[3]), o[1] = make_float4(v[4], v[5], v[6], v[7]);
#pragma unroll
        for (int s = 4; s; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        if ((tid & 7) == 0) M[(size_t) i * B.H * BKN] = mx;
    }
}
// a warp a token's head; grid (n H / 8)
__global__ void __launch_bounds__(256) k_band_w(const Band B) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, t = r / B.H, h = r % B.H;
    if (t >= B.n) return;
    const float *m = B.M + (size_t) r * BKN, sk = __ldg(B.sink + h);
    float mx = sk;
    uint32_t on = 0;   // tiles with a score
#pragma unroll
    for (int i = 0; i < BKN; ++i) { const float v = __ldg(m + i); mx = fmaxf(mx, v), on |= (uint32_t) (v != -INFINITY) << i; }
    const float4* s = (const float4*) (B.S + (size_t) r * BKW);
    const float* vs = B.vs + (B.p0 + (t & ~127) - SWA - B.b0);
    float4 e[BKW / 128];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < BKW / 128; ++i) {
        const int j = 32 * i + l;
        e[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!(on >> (j >> 4) & 1)) continue;
        const float4 v = __ldg(s + j);
        e[i] = make_float4(__expf(v.x - mx), __expf(v.y - mx), __expf(v.z - mx), __expf(v.w - mx));
        sum += e[i].x + e[i].y + e[i].z + e[i].w;
    }
    const float inv = BWS / (warp_sum(sum) + __expf(sk - mx));
    uint2* o = (uint2*) (B.W + ((size_t) h * B.ldq + t) * BKW);
#pragma unroll
    for (int i = 0; i < BKW / 128; ++i) {
        const int j = 32 * i + l;
        const float4 k = __ldg((const float4*) (vs + 4 * j));
        o[j] = make_uint2(h2_of(e[i].x * inv * k.x, e[i].y * inv * k.y), h2_of(e[i].z * inv * k.z, e[i].w * inv * k.w));
    }
}
// grid (HD / 64, H, n / 128)
__global__ void __launch_bounds__(128, 3) k_band_v(const Band B) {
    constexpr int CS = 32;
#if HY41_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][128 + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][128 + 4];
#endif
    const int tid = threadIdx.x, d0 = blockIdx.x * BR8, h = blockIdx.y, t0 = blockIdx.z * 128, tg = (tid >> 3) * 8, rg = (tid & 7) * 8, kp = tid >> 3;
    const int at = B.p0 + t0 - SWA - B.b0;
    const uint4* vp = (const uint4*) (B.V + ((size_t) h * B.ldk + at + 2 * kp) * HD + d0 + rg);   // a pair of positions, 8 dimensions
    const uint4* xp = t0 + tid < B.n ? (const uint4*) (B.W + ((size_t) h * B.ldq + t0 + tid) * BKW) : nullptr;
    uint4 a, b, x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = make_uint4(0, 0, 0, 0);
    float sum[8][8];
    const bool act = t0 + tg < B.n;
    tile8<128, CS, 128>(BKW, act, ws, xw,
        [&](int s) {
            const uint4* p = vp + (size_t) s * CS * (HD / 8);
            a = __ldg(p), b = __ldg(p + HD / 8);
            if (xp)
#pragma unroll
                for (int j = 0; j < 4; ++j) x[j] = __ldg(xp + s * 4 + j);
        },
        [&](int) {
#if HY41_P5000
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fa = h2f(av[i]), fb = h2f(bv[i]);
                ws[2 * kp][rg + 2 * i] = fa.x, ws[2 * kp][rg + 2 * i + 1] = fa.y;
                ws[2 * kp + 1][rg + 2 * i] = fb.x, ws[2 * kp + 1][rg + 2 * i + 1] = fb.y;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t xv[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 ff = h2f(xv[i]);
                    xw[8 * j + 2 * i][tid] = ff.x, xw[8 * j + 2 * i + 1][tid] = ff.y;
                }
            }
#else
            uint4* o = (uint4*) &ws[kp][rg];
            o[0] = make_uint4(__byte_perm(a.x, b.x, 0x5410u), __byte_perm(a.x, b.x, 0x7632u), __byte_perm(a.y, b.y, 0x5410u), __byte_perm(a.y, b.y, 0x7632u));
            o[1] = make_uint4(__byte_perm(a.z, b.z, 0x5410u), __byte_perm(a.z, b.z, 0x7632u), __byte_perm(a.w, b.w, 0x5410u), __byte_perm(a.w, b.w, 0x7632u));
#pragma unroll
            for (int j = 0; j < 4; ++j) xw[4 * j][tid] = x[j].x, xw[4 * j + 1][tid] = x[j].y, xw[4 * j + 2][tid] = x[j].z, xw[4 * j + 3][tid] = x[j].w;
#endif
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + tg + i;
        if (t >= B.n) break;
        float4* o = (float4*) (B.O + ((size_t) t * B.H + h) * HD + d0 + rg);
        o[0] = make_float4(sum[i][0] / BWS, sum[i][1] / BWS, sum[i][2] / BWS, sum[i][3] / BWS), o[1] = make_float4(sum[i][4] / BWS, sum[i][5] / BWS, sum[i][6] / BWS, sum[i][7] / BWS);
    }
}
