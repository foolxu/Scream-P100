// hy41_pf8.cuh (24 Dec 2026): the reading path's products in blocks of few warps, after engine-ds4's tile8 (bench/mb_blk.cu there: 14.3 TFLOPS against
// 12-13 for blocks of 256 threads, which stand still at every barrier unless a second one fits beside them). A block: BT tokens x 64 rows, BT threads,
// 8 tokens x 8 rows a lane, CS columns a step through shared memory as FP16 pairs: 16 words read for 64 HFMA2. 64 sums a lane leave no registers for
// FP32 ones, so every HI columns a sum's halves are added and go to a second FP16 sum, two rows in a register.
#pragma once
#include "hy41_p12.cuh"
#include "hy41_pf.cuh"
constexpr int BR8 = 64;
#if HY41_P5000
// P5000 (GP104): f32 shared tiles, f32 accumulators in ascending k order, no periodic f16 flush.
template <int BT, int CS, int HI, class F, class S>
__device__ __forceinline__ void tile8(int ncols, bool act, const float (&ws)[CS][BR8 + 4], const float (&xw)[CS][BT + 4], F&& fetch, S&& store, float (&r)[8][8]) {
    const int tg = (threadIdx.x >> 3) * 8, rg = (threadIdx.x & 7) * 8, ns = ncols / CS;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) r[i][j] = 0.f;
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int k = 0; k < CS / 2; ++k) {
            const float4 a0 = *(const float4*) &xw[2 * k][tg], a1 = *(const float4*) &xw[2 * k][tg + 4];
            const float4 a2 = *(const float4*) &xw[2 * k + 1][tg], a3 = *(const float4*) &xw[2 * k + 1][tg + 4];
            const float4 b0 = *(const float4*) &ws[2 * k][rg], b1 = *(const float4*) &ws[2 * k][rg + 4];
            const float4 b2 = *(const float4*) &ws[2 * k + 1][rg], b3 = *(const float4*) &ws[2 * k + 1][rg + 4];
            const float ax[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float ay[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            const float bx[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            const float by[8] = {b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) r[i][j] = fmaf(ax[i], bx[j], fmaf(ay[i], by[j], r[i][j]));
        }
    }
}
#else
template <int BT, int CS, int HI, class F, class S>
__device__ __forceinline__ void tile8(int ncols, bool act, const uint32_t (&ws)[CS / 2][BR8 + 4], const uint32_t (&xw)[CS / 2][BT + 4], F&& fetch, S&& store, float (&r)[8][8]) {
    const int tg = (threadIdx.x >> 3) * 8, rg = (threadIdx.x & 7) * 8, ns = ncols / CS;
    __half2 acc[8][8], hi[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
#pragma unroll
        for (int j = 0; j < 4; ++j) hi[i][j] = as_h2(0u);
    }
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int k = 0; k < CS / 2; ++k) {
            const uint4 a0 = *(const uint4*) &xw[k][tg], a1 = *(const uint4*) &xw[k][tg + 4], b0 = *(const uint4*) &ws[k][rg], b1 = *(const uint4*) &ws[k][rg + 4];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = p5_hfma2(as_h2(a[i]), as_h2(b[j]), acc[i][j]);
        }
        if (s % (HI / CS) == HI / CS - 1 || s + 1 == ns)
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 a = acc[i][2 * j], b = acc[i][2 * j + 1];
                    hi[i][j] = p5_hadd2(hi[i][j], __halves2half2(p5_hadd(__low2half(a), __high2half(a)), p5_hadd(__low2half(b), __high2half(b))));
                    acc[i][2 * j] = acc[i][2 * j + 1] = as_h2(0u);
                }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __half22float2(hi[i][j]);
            r[i][2 * j] = v.x, r[i][2 * j + 1] = v.y;
        }
}
#endif
// k_gm's products (Gm: hy41_pf.cuh), tokens t0 .. of them. Grid (tokens / BT, rows / 64). FP8's scales go into the weights, times M.nrm (a power of
// two that brings the matrix's largest weight below 1)
template <int TY, int BT, int CS, int HI, int MB>
__global__ void __launch_bounds__(BT, MB) k_gm8(const Gm M, int t0) {
#if HY41_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][BT + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][BT + 4];
#endif
    constexpr bool E8 = TY == W_E4M3, P = TY == W_P12;
    constexpr int UR = CS / (E8 || P ? 16 : 8), WT = BR8 * UR / BT, XT = CS / 8;   // 16-byte loads: a row and step; a thread and step: weights, its token's x
    static_assert(WT > 0, "tile");
    const int tid = threadIdx.x, tt = t0 + blockIdx.x * BT, r0 = blockIdx.y * BR8, tg = (tid >> 3) * 8, rg = (tid & 7) * 8;
    const uint4* wp[WT];
#pragma unroll
    for (int j = 0; j < WT; ++j) { const int u = tid + j * BT; wp[j] = (const uint4*) M.w + (size_t) min(r0 + (u & 63), M.rows - 1) * (M.cols / (E8 ? 16 : 8)) + (u >> 6); }
    const uint32_t* wr = (const uint32_t*) M.w + (size_t) min(r0 + (tid & 63), M.rows - 1) * (M.cols / 16 * 6);   // P12's row
    P12 qp;
    if (P) static_assert(!P || WT == 1, "a thread, a row's 16 weights");
    const uint4* xp = tt + tid < M.T ? (const uint4*) (M.x + (size_t) (r0 / M.rg) * M.xg + (size_t) (tt + tid) * M.ldx) : nullptr;
    const uint16_t* sp = E8 ? M.sc + (size_t) (r0 >> 7) * (M.cols >> 7) : nullptr;
    uint4 q[WT], x[XT];
#if HY41_P5000
    float fs = 1.f;
#else
    __half2 f = as_h2(0u);
#endif
#pragma unroll
    for (int j = 0; j < XT; ++j) x[j] = make_uint4(0, 0, 0, 0);
    float sum[8][8];
    const bool act = tt + tg < M.T;
    tile8<BT, CS, HI>(M.cols, act, ws, xw,
        [&](int s) {
            if (P) { const int c = s * UR + (tid >> 6); qp.load(wr, M.cols / 16, c & ~31, c & 31); }
            else
#pragma unroll
                for (int j = 0; j < WT; ++j) q[j] = __ldg(wp[j] + s * UR);
            if (xp)
#pragma unroll
                for (int j = 0; j < XT; ++j) x[j] = __ldg(xp + s * XT + j);
            if (E8 && !(s & (128 / CS - 1))) {
#if HY41_P5000
                fs = bf2f(__ldg(sp + s / (128 / CS))) * 256.f * M.nrm;
#else
                f = __float2half2_rn(bf2f(__ldg(sp + s / (128 / CS))) * 256.f * M.nrm);
#endif
            }
        },
        [&](int) {
#if HY41_P5000
            if (P) {
                const int r = tid & 63, h = tid >> 6;
                const uint4 a = qp.lo(), b = qp.hi();
                const uint32_t wv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 ff = h2f(wv[i]);
                    ws[2 * (8 * h + i)][r] = ff.x, ws[2 * (8 * h + i) + 1][r] = ff.y;
                }
            } else
#pragma unroll
            for (int j = 0; j < WT; ++j) {
                const int u = tid + j * BT, r = u & 63, h = u >> 6;
                if (!E8) {
                    const uint32_t wv[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 ff = h2f(wv[i]);
                        ws[2 * (4 * h + i)][r] = ff.x, ws[2 * (4 * h + i) + 1][r] = ff.y;
                    }
                } else {
                    const uint32_t v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = h2f(GmF<W_E4M3, 256, 8>::e2(__byte_perm(v[i], 0u, 0x1404u)));
                        const float2 f1 = h2f(GmF<W_E4M3, 256, 8>::e2(__byte_perm(v[i], 0u, 0x3424u)));
                        ws[2 * (8 * h + 2 * i)][r] = f0.x * fs, ws[2 * (8 * h + 2 * i) + 1][r] = f0.y * fs;
                        ws[2 * (8 * h + 2 * i + 1)][r] = f1.x * fs, ws[2 * (8 * h + 2 * i + 1) + 1][r] = f1.y * fs;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < XT; ++j) {
                const uint32_t xv[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 ff = h2f(xv[i]);
                    xw[2 * (4 * j + i)][tid] = ff.x, xw[2 * (4 * j + i) + 1][tid] = ff.y;
                }
            }
#else
            if (P) {
                const int r = tid & 63, h = tid >> 6;
                const uint4 a = qp.lo(), b = qp.hi();
                ws[8 * h][r] = a.x, ws[8 * h + 1][r] = a.y, ws[8 * h + 2][r] = a.z, ws[8 * h + 3][r] = a.w;
                ws[8 * h + 4][r] = b.x, ws[8 * h + 5][r] = b.y, ws[8 * h + 6][r] = b.z, ws[8 * h + 7][r] = b.w;
            } else
#pragma unroll
            for (int j = 0; j < WT; ++j) {
                const int u = tid + j * BT, r = u & 63, h = u >> 6;
                if (!E8) ws[4 * h][r] = q[j].x, ws[4 * h + 1][r] = q[j].y, ws[4 * h + 2][r] = q[j].z, ws[4 * h + 3][r] = q[j].w;
                else {
                    const uint32_t v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ws[8 * h + 2 * i][r] = h2_bits(p5_hmul2(as_h2(GmF<W_E4M3, 256, 8>::e2(__byte_perm(v[i], 0u, 0x1404u))), f));
                        ws[8 * h + 2 * i + 1][r] = h2_bits(p5_hmul2(as_h2(GmF<W_E4M3, 256, 8>::e2(__byte_perm(v[i], 0u, 0x3424u))), f));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < XT; ++j) xw[4 * j][tid] = x[j].x, xw[4 * j + 1][tid] = x[j].y, xw[4 * j + 2][tid] = x[j].z, xw[4 * j + 3][tid] = x[j].w;
#endif
        }, sum);
    if (!act) return;
    float rs[8];
    const float un = E8 ? 1.f / M.nrm : 1.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) rs[r] = !E8 && r0 + rg + r < M.rows ? M.rs[r0 + rg + r] : un;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tt + tg + i;
        if (t >= M.T) break;
        const float xs = M.xs[t];
        float* y = M.y + (size_t) t * M.ldy + r0 + rg;
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = sum[i][r] * xs * rs[r];
        if (r0 + rg + 8 <= M.rows) {
            float4 a = make_float4(v[0], v[1], v[2], v[3]), b = make_float4(v[4], v[5], v[6], v[7]);
            if (M.add) {
                const float4 c = *(const float4*) y, d = *(const float4*) (y + 4);
                a = make_float4(a.x + c.x, a.y + c.y, a.z + c.z, a.w + c.w), b = make_float4(b.x + d.x, b.y + d.y, b.z + d.z, b.w + d.w);
            }
            *(float4*) y = a, *(float4*) (y + 4) = b;
        } else
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r0 + rg + r < M.rows) y[r] = M.add ? y[r] + v[r] : v[r];
    }
}
// k_ex's products: a tile of up to BT picks of one expert x 64 rows, GU: 32 of the gate and 32 of up, four and four a lane. Grid (GU 24, down 24; tiles).
// The scales go into the weights, times XN
constexpr float XN = 32.f;
// down's rows, a pick's part of its token's sum, are FP16 times Y16 (values up to 4,000 fit; steps of 4e-9 at the small end), and the sums FP32
constexpr float Y16 = 16.f;
__global__ void __launch_bounds__(384) k_ex_sum16(const SumRow* __restrict__ r, const __half* __restrict__ y, float* __restrict__ moe) {
    const SumRow R = r[blockIdx.x];
    float4* o = (float4*) (moe + (size_t) R.t * LAT) + threadIdx.x;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < R.n; ++k) {
        const uint2 v = __ldg((const uint2*) (y + (size_t) R.pos[k] * LAT) + threadIdx.x);
        const float2 a = __half22float2(as_h2(v.x)), b = __half22float2(as_h2(v.y));
        s.x += a.x, s.y += a.y, s.z += b.x, s.w += b.y;
    }
    const float4 m = *o;
    *o = make_float4(fmaf(s.x, 1.f / Y16, m.x), fmaf(s.y, 1.f / Y16, m.y), fmaf(s.z, 1.f / Y16, m.z), fmaf(s.w, 1.f / Y16, m.w));
}
template <bool GU, int BT, int CS, int HI, int MB>
__global__ void __launch_bounds__(BT, MB) k_ex8(const ExTile* __restrict__ tiles, const ExW P) {
#if HY41_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][BT + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][BT + 4];
#endif
    constexpr int KC = GU ? LAT : FEC, G = KC / 128, UN = 16 * (CS / 8), WT = (UN + BT - 1) / BT, XT = CS / 8;   // units: 4 rows x 8 columns, 16 bytes
    const ExTile T = tiles[blockIdx.y];
    const int tid = threadIdx.x, r0 = blockIdx.x * (GU ? 32 : 64), tg = (tid >> 3) * 8, ni = tid & 7;
    const uint8_t* E = P.base[T.e];
    const uint4 *wp[WT], *xp = nullptr;
    const uint2* sp[WT];
#pragma unroll
    for (int j = 0; j < WT; ++j) {
        const int u = tid + j * BT, q = u & 15, row = GU ? r0 + (q >> 1) * 4 : r0 + q * 4;
        wp[j] = (const uint4*) (E + (GU ? ((q & 1) ? OFF_U : OFF_G) : OFF_D)) + (size_t) (row >> 4) * G * 64 + (u >> 4) * 4 + ((row >> 2) & 3);
        sp[j] = (const uint2*) (E + (GU ? ((q & 1) ? OFF_US : OFF_GS) : OFF_DS)) + (size_t) (row >> 4) * G * 4 + ((row >> 2) & 3);
    }
    if (tid < T.n) xp = (const uint4*) (P.x + (GU ? (size_t) (P.rows[T.o + tid] / TK) * LAT : (size_t) (T.o + tid) * FEC));
    uint4 w[WT], x[XT];
#if HY41_P5000
    float f[WT][4];
#else
    __half2 f[WT][4];
#endif
#pragma unroll
    for (int j = 0; j < XT; ++j) x[j] = make_uint4(0, 0, 0, 0);
    float s8[8][8];
    const bool act = tg < T.n;
    tile8<BT, CS, HI>(KC, act, ws, xw,
        [&](int s) {
#pragma unroll
            for (int j = 0; j < WT; ++j) if (tid + j * BT < UN) {
                w[j] = __ldg(wp[j] + s * (CS / 2));
                if (!(s & (128 / CS - 1))) {
                    const uint2 c = __ldg(sp[j] + s / (128 / CS) * 4);
#if HY41_P5000
                    f[j][0] = bf2f(c.x) * XN, f[j][1] = __uint_as_float(c.x & 0xffff0000u) * XN;
                    f[j][2] = bf2f(c.y) * XN, f[j][3] = __uint_as_float(c.y & 0xffff0000u) * XN;
#else
                    const __half2 a = __floats2half2_rn(bf2f(c.x) * XN, __uint_as_float(c.x & 0xffff0000u) * XN), b = __floats2half2_rn(bf2f(c.y) * XN, __uint_as_float(c.y & 0xffff0000u) * XN);
                    const uint32_t ua = h2_bits(a), ub = h2_bits(b);
                    f[j][0] = as_h2(__byte_perm(ua, 0u, 0x1010u)), f[j][1] = as_h2(__byte_perm(ua, 0u, 0x3232u)), f[j][2] = as_h2(__byte_perm(ub, 0u, 0x1010u)), f[j][3] = as_h2(__byte_perm(ub, 0u, 0x3232u));
#endif
                }
            }
            if (xp)
#pragma unroll
                for (int j = 0; j < XT; ++j) x[j] = __ldg(xp + s * XT + j);
        },
        [&](int) {
#if HY41_P5000
#pragma unroll
            for (int j = 0; j < WT; ++j) {
                const int u = tid + j * BT, r = (u & 15) * 4, h = u >> 4;
                if (u >= UN) break;
                const uint32_t v[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
                const int cb = 8 * h;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sc = f[j][i];
#pragma unroll
                    for (int c = 0; c < 8; ++c) ws[cb + c][r + i] = ((float) (int) ((v[i] >> (4 * c)) & 15) - 8.f) * sc;
                }
            }
#pragma unroll
            for (int j = 0; j < XT; ++j) {
                const uint32_t xv[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 ff = h2f(xv[i]);
                    xw[8 * j + i][tid] = ff.x, xw[8 * j + i + 4][tid] = ff.y;
                }
            }
#else
            const __half2 k0 = as_h2(0xE408E408u), k1 = as_h2(0xD480D480u);   // -1032, -72
#pragma unroll
            for (int j = 0; j < WT; ++j) {
                const int u = tid + j * BT, r = (u & 15) * 4, h = u >> 4;
                if (u >= UN) break;
                const uint32_t v[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {   // 8 nibbles as pairs (c, c + 4) of q - 8, times the row's scale
                    const uint32_t a = v[i], b = a >> 8;
                    ws[4 * h][r + i] = h2_bits(p5_hmul2(p5_hadd2(as_h2((a & 0x000F000Fu) | 0x64006400u), k0), f[j][i]));
                    ws[4 * h + 1][r + i] = h2_bits(p5_hmul2(p5_hadd2(as_h2((a & 0x00F000F0u) | 0x54005400u), k1), f[j][i]));
                    ws[4 * h + 2][r + i] = h2_bits(p5_hmul2(p5_hadd2(as_h2((b & 0x000F000Fu) | 0x64006400u), k0), f[j][i]));
                    ws[4 * h + 3][r + i] = h2_bits(p5_hmul2(p5_hadd2(as_h2((b & 0x00F000F0u) | 0x54005400u), k1), f[j][i]));
                }
            }
#pragma unroll
            for (int j = 0; j < XT; ++j) xw[4 * j][tid] = x[j].x, xw[4 * j + 1][tid] = x[j].y, xw[4 * j + 2][tid] = x[j].z, xw[4 * j + 3][tid] = x[j].w;
#endif
        }, s8);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (tg + i >= T.n) break;
        const int p = T.o + tg + i, pick = P.rows[p];
        if (GU) {
            const float xs = P.xs[pick / TK] * (1.f / XN);
            __half* o = (__half*) P.out + (size_t) p * FEC;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float g = fminf(s8[i][r] * xs, CLAMP), u = fmaxf(fminf(s8[i][4 + r] * xs, CLAMP), -CLAMP);
                o[x_at(r0 + ni * 4 + r)] = __float2half_rn(g * sigm(g) * u * 0.5f);
            }
        } else {
            const float c = P.w[pick] * (2.f / XN * Y16);
            *(uint4*) ((__half*) P.out + (size_t) p * LAT + r0 + ni * 8) =
                make_uint4(h2_of(s8[i][0] * c, s8[i][1] * c), h2_of(s8[i][2] * c, s8[i][3] * c), h2_of(s8[i][4] * c, s8[i][5] * c), h2_of(s8[i][6] * c, s8[i][7] * c));
        }
    }
}
