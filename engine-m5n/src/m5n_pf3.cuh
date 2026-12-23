// m5n_pf3.cuh (23 Dec 2026): the FP16 read's dense product once more, k_hgc's sums in the same order (the same bits), staged the other way round in
// shared memory. k_hgc keeps four ROWS of one column pair in a uint4: a lane's 8 rows x 8 tokens then meet two operands of the same register bank in
// a quarter of all HFMA2 (R4a+i times R4b+i, whatever ptxas or sassfix.py do), a cycle lost each time. Here a uint4 holds four COLUMN PAIRS of one
// row, the weights a quarter turn on: w.y x.x, w.z x.y, w.w x.z, w.x x.w never share a bank (as engine-mg's k_gemm3, whose lanes start at different
// column groups; here all go through the columns in order, so the sums keep their bits). Fewer instructions beside the products too: a thread stages
// whole uint4s and the Q8_0 decoder is one HFMA2. bench/mb_pf3.cu, 125 W, after sassfix.py: 11.4 -> 12.0 TFLOPS. The experts' UP the same way was
// slower than k_moe_up64 / k_moe_half2 (240 registers a thread: one block an SM instead of two)
#pragma once
namespace m5n {

// four column pairs, a quarter turn on
__device__ __forceinline__ uint4 turn4(__half2 p0, __half2 p1, __half2 p2, __half2 p3) { return make_uint4(h2_bits(p3), h2_bits(p0), h2_bits(p1), h2_bits(p2)); }
#define M5N_MAC3(WF, XF)            \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) _Pragma("unroll") for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(xr[i].XF), as_h2(wr[j].WF), acc[i][j]);

// Y16[T][rows] = X16[T][cols] . W^T, W in Q8_0 (q int8 [rows][cols], s f16 a 32 columns), k_hgc<4, LV, OUT>'s bits. Tiles of 128 tokens x 128 rows,
// 256 threads, steps of 64 columns; cols a multiple of 64. Token rows past T are read up to a whole tile (their sums are not written).
// SD 1: a byte is the f16 subnormal u 2^-24, times d 2^24, minus 128 d: (u - 128) d rounded once, as before; needs every |d| < 2^-8 (hg3_fits)
template <int LV, class OUT, int SD>
__global__ void __launch_bounds__(256) k_hg3(const int8_t* __restrict__ q, const uint16_t* __restrict__ sc, int rows, int cols, const __half* __restrict__ x, int T,
                                             OUT* __restrict__ y, int ldy) {
    __shared__ uint4 sw[8 * 8 * 16];   // [row of the lane][column group][lane & 15]: a warp's 16 places lie side by side
    __shared__ uint4 sx[8 * 8 * 16];   // [token of the lane][column group][token group]
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4, t0 = blockIdx.x * 128, r0 = blockIdx.y * 128, KN = cols / 64;
    // this thread's part of the staging: columns 16 h .. of the step's two blocks of row (wn, wr); two column groups (four times) of token (xn, xi)
    const int h = tid & 1, wn = (tid >> 1) & 15, wr0 = tid >> 5, xn = tid & 15, xb = (tid >> 4) & 1, xi = tid >> 5;
    const size_t row = (size_t) min(r0 + wn * 8 + wr0, rows - 1);
    const uint4* qp = (const uint4*) (q + row * cols) + h;
    const uint32_t* sp = (const uint32_t*) (sc + row * (cols / 32));
    const uint4* xp = (const uint4*) (x + (size_t) (t0 + xn * 8 + xi) * cols) + xb;
    uint4* const wo = sw + (wr0 * 8 + 2 * h) * 16 + wn;
    uint4* const xo = sx + (xi * 8 + xb) * 16 + xn;
    const uint4 *const wa = sw + ni, *const xa = sx + ti;
    const bool act = t0 + ti * 8 < T;
    __half2 acc[8][8], hi[8][8];
    float su[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = as_h2(0u);
            if (LV == 1) hi[i][j] = as_h2(0u);
            if (LV == 2) su[i][j] = 0.f;
        }
    uint4 qa = __ldg(qp), qb = __ldg(qp + 2), xv[4];
    uint32_t sv = __ldg(sp);
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(xp + 2 * j);
    for (int ks = 0; ks < KN; ++ks) {
        uint4 o[4];   // decoded before the barrier: registers only
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4 v = b ? qb : qa;
            const __half2 d = as_h2(b ? (sv >> 16) | (sv & 0xFFFF0000u) : (sv & 0xFFFFu) | (sv << 16));
            const uint32_t w[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
            __half2 p[8];
            if constexpr (SD) {
                const __half2 a = __hmul2(__hmul2(d, as_h2(0x6C006C00u)), as_h2(0x6C006C00u)), m = __hmul2(d, as_h2(0xD800D800u));   // 2^24 d, -128 d
#pragma unroll
                for (int j = 0; j < 4; ++j) p[2 * j] = __hfma2(as_h2(__byte_perm(w[j], 0u, 0x4140u)), a, m), p[2 * j + 1] = __hfma2(as_h2(__byte_perm(w[j], 0u, 0x4342u)), a, m);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {   // k_hgc's: the f16 256 + u, - 384, times d
                    const uint32_t u = w[j], e = 0x5C005C00u | (u & 0xffu) << 2 | (u & 0xff00u) << 10, f = 0x5C005C00u | ((u >> 14) & 0x3fcu) | ((u >> 6) & 0x3fc0000u);
                    p[2 * j] = __hmul2(__hadd2(as_h2(e), as_h2(0xDE00DE00u)), d), p[2 * j + 1] = __hmul2(__hadd2(as_h2(f), as_h2(0xDE00DE00u)), d);
                }
            }
            o[2 * b] = turn4(p[0], p[1], p[2], p[3]), o[2 * b + 1] = turn4(p[4], p[5], p[6], p[7]);
        }
        __syncthreads();
        wo[0] = o[0], wo[16] = o[1], wo[64] = o[2], wo[80] = o[3];   // column groups 2 h, 2 h + 1, 2 h + 4, 2 h + 5
#pragma unroll
        for (int j = 0; j < 4; ++j) xo[32 * j] = xv[j];              // column groups xb + 2 j
        if (ks + 1 < KN) {
            qp += 4, sp += 1, xp += 8;
            qa = __ldg(qp), qb = __ldg(qp + 2), sv = __ldg(sp);
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = __ldg(xp + 2 * j);
        }
        __syncthreads();
        if (!act) continue;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint4 wr[8], xr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wr[j] = wa[(j * 8 + g) * 16];
#pragma unroll
            for (int i = 0; i < 8; ++i) xr[i] = xa[(i * 8 + g) * 16];
            M5N_MAC3(y, x) M5N_MAC3(z, y) M5N_MAC3(w, z) M5N_MAC3(x, w)
        }
        if (LV && (ks & 1)) {   // every 128 columns
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (LV == 1) hi[i][j] = __hadd2(hi[i][j], acc[i][j]);
                    else { const float2 f = __half22float2(acc[i][j]); su[i][j] += f.x + f.y; }
                    acc[i][j] = as_h2(0u);
                }
        }
    }
    if (!act) return;
    const int rc = ni * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + ti * 8 + i;
        if (t >= T) break;
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y;
            if (LV == 1) { const float2 g = __half22float2(hi[i][j]); r[j] += g.x + g.y; }
            if (LV == 2) r[j] += su[i][j];
        }
        OUT* o = y + (size_t) t * ldy + r0 + rc;
        if constexpr (sizeof(OUT) == 4) {
            if (r0 + rc + 8 <= rows) *(float4*) o = make_float4(r[0], r[1], r[2], r[3]), *(float4*) (o + 4) = make_float4(r[4], r[5], r[6], r[7]);
            else
                for (int j = 0; j < 8 && r0 + rc + j < rows; ++j) o[j] = r[j];
        } else if (r0 + rc + 8 <= rows) {
            uint4 v;
            *(__half2*) &v.x = __floats2half2_rn(r[0], r[1]), *(__half2*) &v.y = __floats2half2_rn(r[2], r[3]);
            *(__half2*) &v.z = __floats2half2_rn(r[4], r[5]), *(__half2*) &v.w = __floats2half2_rn(r[6], r[7]);
            *(uint4*) o = v;
        } else
            for (int j = 0; j < 8 && r0 + rc + j < rows; ++j) o[j] = __float2half_rn(r[j]);
    }
}

}  // namespace m5n

namespace m5n {
// ------------------------------------------------------------------ the read's GDP steps, 8 tokens at a time (M5N_GDPB)
// A token's step: S = dec S, then for its three keys d = (v - S k) beta, S += d k^T, and out = S q. k_gdp_core_T3 does that token after token,
// every dot waiting for the update before it. Here the 24 keys and 8 queries of 8 tokens are the columns of one product with the S before them,
// and the updates between them come from the keys' own products (k_gdp_pre, which needs no S: every block of 8 tokens at once):
//   d_c = beta_c (v_c - D_c S k_c - sum over l < c of (D_c / D_l) (k_l . k_c) d_l),   D: the decays so far
// The same recurrence, f32 throughout, its sums in another order than T3's: as exact, other last bits

// a warp's 4 rows (r[j]: the lane's 4 of 128 dimensions) times the 32 columns X[c][lane]; the lane keeps column c = lane. Slot u of a lane is
// column u ^ lane: the partner lane ^ M has it in slot u + M, so halving the sum needs no selects
template <int U, int M>
struct GdpCol {
    static __device__ __forceinline__ void get(const float4 (&r)[4], const float4 (*X)[32], int lane, float (&p)[4]) {
        float q[4];
        GdpCol<U, 2 * M>::get(r, X, lane, p);
        GdpCol<U + M, 2 * M>::get(r, X, lane, q);
#pragma unroll
        for (int j = 0; j < 4; ++j) p[j] += __shfl_xor_sync(0xffffffffu, q[j], M);
    }
};
template <int U>
struct GdpCol<U, 32> {
    static __device__ __forceinline__ void get(const float4 (&r)[4], const float4 (*X)[32], int lane, float (&p)[4]) {
        const float4 x = X[U ^ lane][lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) p[j] = fmaf(r[j].w, x.w, fmaf(r[j].z, x.z, fmaf(r[j].y, x.y, r[j].x * x.x)));
    }
};
constexpr int GPRE = 7 * 32;   // float4 a head and block of 8 tokens: 24 x 32 coefficients, a row of (-+beta D, beta, the decay after it)

// T a multiple of 8. grid (T / 8, 12 heads) x 192 threads: a warp has 4 of the 24 keys
__global__ void __launch_bounds__(192) k_gdp_pre(const float* __restrict__ gc, const float* __restrict__ gy, const float* __restrict__ dtb,
                                                 const float* __restrict__ A, float4* __restrict__ pre, int T) {
    __shared__ float4 X[32][32];
    __shared__ float dec[8], beta[24];
    const int b = blockIdx.x, h = blockIdx.y, t = threadIdx.x, c = t & 31, w = t >> 5;
    for (int i = t; i < 32 * 32; i += 192) {
        const int cc = i >> 5, tok = b * 8 + (cc < 24 ? cc / 3 : cc - 24);
        const float* x = gc + (size_t) tok * GCH_C + (cc < 24 ? GQ_C + (cc % 3 * GHC + h) * GK : h * GK);
        X[cc][i & 31] = ((const float4*) x)[i & 31];
    }
    if (t < 8) dec[t] = expf(softplus(gy[(size_t) (b * 8 + t) * GROWS_C + GCH_C + GZ_C + 3 * GHC + h] + dtb[h]) * A[h]);
    if (t < 24) beta[t] = sigm(gy[(size_t) (b * 8 + t / 3) * GROWS_C + GCH_C + GZ_C + t % 3 * GHC + h]);
    __syncthreads();
    float4 r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = X[w * 4 + j][c];
    float p[4];
    GdpCol<0, 1>::get(r, X, c, p);
    const int tc = c < 24 ? c / 3 : c - 24;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int l = w * 4 + j, tl = l / 3;
        float f = c < 24 ? (l < c ? -beta[c] : 0.f) : (tl <= tc ? 1.f : 0.f);
        for (int u = tl + 1; u <= tc; ++u) f *= dec[u];
        p[j] *= f;
    }
    float4* o = pre + ((size_t) h * (T / 8) + b) * GPRE;
    o[t] = make_float4(p[0], p[1], p[2], p[3]);
    if (w == 0) {
        float d = 1.f, f = 1.f;
        for (int u = 0; u < 8; ++u) (u <= tc ? d : f) *= dec[u];
        o[192 + c] = c < 24 ? make_float4(-beta[c] * d, beta[c], f, 0.f) : make_float4(d, 0.f, d * f, 0.f);
    }
}
// grid (12 heads, 4) x 128 threads: a warp has 4 of S's 64 rows
__global__ void __launch_bounds__(128) k_gdp_core8(float* __restrict__ S, const float* __restrict__ gc, const float4* __restrict__ pre, float* __restrict__ go, int T) {
    __shared__ float4 X[2][32][32];
    const int h = blockIdx.x, t = threadIdx.x, c = t & 31, w = t >> 5, j0 = blockIdx.y * 16 + w * 4, nb = T / 8;
    float4* const Sh = (float4*) (S + ((size_t) h * GV + j0) * GK) + c;
    float4 r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = Sh[j * 32];
    // the warp's 8 columns, its rows of the lane's key's values, the lane's coefficients: a block of 8 tokens ahead
    float4 nx[8], nv, ne[7];
    const float4 *px[8], *pv = (const float4*) (gc + (size_t) (c < 24 ? c / 3 : 0) * GCH_C + GQ_C + GKK_C + ((c < 24 ? c % 3 : 0) * GHC + h) * GV + j0);
    const float4* pe = pre + (size_t) h * nb * GPRE + c;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int cc = w * 8 + i;
        px[i] = (const float4*) (cc < 24 ? gc + (size_t) (cc / 3) * GCH_C + GQ_C + (cc % 3 * GHC + h) * GK : gc + (size_t) (cc - 24) * GCH_C + h * GK) + c;
    }
    float4* po = (float4*) (go + (size_t) (c & 7) * GZ_C + h * GV + j0);
    auto fetch = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) nx[i] = *px[i], px[i] += 2 * GCH_C;
        nv = *pv, pv += 2 * GCH_C;
#pragma unroll
        for (int i = 0; i < 7; ++i) ne[i] = pe[i * 32];
        pe += GPRE;
    };
    auto put = [&](int s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) X[s][w * 8 + i][c] = nx[i];
    };
    fetch();
    put(0);
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        const float4 (*const Xb)[32] = X[b & 1];
        const float4 v = nv, pr = ne[6];
        float4 e[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = ne[i];
        if (b + 1 < nb) fetch();
        float a[4];
        GdpCol<0, 1>::get(r, Xb, c, a);
        a[0] = fmaf(pr.x, a[0], pr.y * v.x), a[1] = fmaf(pr.x, a[1], pr.y * v.y), a[2] = fmaf(pr.x, a[2], pr.y * v.z), a[3] = fmaf(pr.x, a[3], pr.y * v.w);
        const float all = __shfl_sync(0xffffffffu, pr.z, 31);
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j].x *= all, r[j].y *= all, r[j].z *= all, r[j].w *= all;
#pragma unroll
        for (int l = 0; l < 24; ++l) {
            const float f = __shfl_sync(0xffffffffu, pr.z, l);
            const float4 q = e[l >> 2], k = Xb[l][c];
            const float el = (l & 3) == 0 ? q.x : (l & 3) == 1 ? q.y : (l & 3) == 2 ? q.z : q.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float d = __shfl_sync(0xffffffffu, a[j], l), g = d * f;
                a[j] = fmaf(el, d, a[j]);
                r[j].x = fmaf(g, k.x, r[j].x), r[j].y = fmaf(g, k.y, r[j].y), r[j].z = fmaf(g, k.z, r[j].z), r[j].w = fmaf(g, k.w, r[j].w);
            }
        }
        if (c >= 24) {
            const float n = rsqrtf((float) GK);
            *po = make_float4(a[0] * n, a[1] * n, a[2] * n, a[3] * n);
            po += 2 * GZ_C;
        }
        if (b + 1 < nb) put((b & 1) ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) Sh[j * 32] = r[j];
}
}  // namespace m5n
