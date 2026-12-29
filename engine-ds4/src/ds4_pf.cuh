// ds4_pf.cuh (22 Dec 2026): the kernels that only a chunk of a prompt uses (T tokens at once, hundreds to thousands). Its dense products
// and its experts run in FP16 pairs, twice a P100's FP32 rate, with their sums taken to FP32 every 256 columns: a block takes 128
// tokens (or an expert's picks) x 64 rows, 8 x 8 a lane (k_gemm8, k_moe8). The rest of a chunk (hyper-
// connections, attention, compressors, indexer, router) are ds4_kern.cuh's kernels with a bigger grid.
#pragma once
#include "ds4_kern.cuh"

namespace ds4 {

__global__ void k_bf16_wide(const uint16_t* __restrict__ w, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) w[i] << 16);
}
// T rows of cols floats (row stride ldx) as f16 rows of cols, a row divided by a power of two so that its largest value is in [0.5, 1)
// (xs[t]: that power); cols a multiple of 1024. SW: columns 4i, 4i + 2 and 4i + 1, 4i + 3 side by side, as k_gemm_half pairs them
template <int SW>
__global__ void __launch_bounds__(256) k_rows_half(const float* __restrict__ x, int ldx, int cols, __half* __restrict__ out, float* __restrict__ xs) {
    __shared__ float red[8];
    const float4* r = (const float4*) (x + (size_t) blockIdx.x * ldx);
    uint2* o = (uint2*) (out + (size_t) blockIdx.x * cols);
    float mx = 0.f;
    for (int i = threadIdx.x; i < cols / 4; i += 256) {
        const float4 v = r[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = bmax<8>(mx, red);
    int e = (int) ((__float_as_uint(mx) >> 23) & 255) - 126;
    e = max(-100, min(100, e));
    const float inv = __uint_as_float((uint32_t) (127 - e) << 23);
    for (int i = threadIdx.x; i < cols / 4; i += 256) {
        const float4 v = r[i];
        uint2 u;
        *(__half2*) &u.x = __floats2half2_rn(v.x * inv, (SW ? v.z : v.y) * inv), *(__half2*) &u.y = __floats2half2_rn((SW ? v.y : v.z) * inv, v.w * inv);
        o[i] = u;
    }
    if (threadIdx.x == 0) xs[blockIdx.x] = __uint_as_float((uint32_t) (127 + e) << 23);
}
// The tiled products of a chunk. A block: TP tokens (8 a warp, NT = 4 TP threads) x 128 rows (4 a lane), 32 columns a step: the weights
// and x of a step go through shared memory as f16 pairs, the sums to f32 every 256 columns (cuBLAS's Hgemm keeps them in f16: ten times
// the error on this model's 4096-wide rows). What counts on a P100 (bench/mb_tile.cu): few enough registers for two blocks an SM (8 rows
// a lane and their sums leave room for one, which stands still at every barrier and load: 7.1 against 11.3 TFLOPS), the next step's
// global loads issued before this step's products, the decode spread over all threads.
// fetch(s): this thread's global loads of step s; store(s): into ws[pair][row], xw[pair][token]
constexpr int TR = 128;
#if DS4_P5000
// P5000 (GP104): f32 shared tiles and f32 accumulators instead of FP16 pairs (HFMA2 runs at 1/64 of f32 there).
// The shared layout keeps the P100 pair ordering: for pair kk, rows 2*kk and 2*kk+1 hold its two values.
template <int TP, class F, class S>
__device__ __forceinline__ void tile_run(int ns, bool act, const float (&ws)[32][TR + 4], const float (&xw)[32][TP + 4], F&& fetch, S&& store,
                                         float (&sum)[8][4]) {
    const int pg = threadIdx.x >> 5, rc = (threadIdx.x & 31) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = 0.f;
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float4 a0 = *(const float4*) &xw[2 * kk][pg * 8], a1 = *(const float4*) &xw[2 * kk][pg * 8 + 4];
            const float4 a2 = *(const float4*) &xw[2 * kk + 1][pg * 8], a3 = *(const float4*) &xw[2 * kk + 1][pg * 8 + 4];
            const float4 b0 = *(const float4*) &ws[2 * kk][rc], b1 = *(const float4*) &ws[2 * kk + 1][rc];
            const float ax[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float ay[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            const float bx[4] = {b0.x, b0.y, b0.z, b0.w}, by[4] = {b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] = fmaf(ax[i], bx[j], fmaf(ay[i], by[j], sum[i][j]));
        }
    }
}
#else
template <int TP, class F, class S>
__device__ __forceinline__ void tile_run(int ns, bool act, const uint32_t (&ws)[16][TR + 4], const uint32_t (&xw)[16][TP + 4], F&& fetch, S&& store,
                                         float (&sum)[8][4]) {
    const int pg = threadIdx.x >> 5, rc = (threadIdx.x & 31) * 4;
    __half2 acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = as_h2(0u), sum[i][j] = 0.f;
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 a0 = *(const uint4*) &xw[kk][pg * 8], a1 = *(const uint4*) &xw[kk][pg * 8 + 4], v = *(const uint4*) &ws[kk][rc];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(b[j]), acc[i][j]);
        }
        if ((s & 7) == 7 || s + 1 == ns)
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[i][j] += h2sum(acc[i][j]), acc[i][j] = as_h2(0u);
    }
}
#endif
// Y[t][r] = xs[t] * W[r] . X[t] (+ Y[t][r] if acc): a Q8_0 matrix times a chunk's f16 rows (k_rows_half<1>). grid (T / 64, rows / 128, G):
// G matrices of nrows rows one behind the other, token t's rows for them at X[t * G + g]. A P100 converts f32 to f16 at a quarter of its
// rate, so a weight becomes f16 by its bits: 0x6400 | (q + 128) is 1152 + q, and (that - 1152) * scale is rounded once, as the f32
// product was
constexpr int GP = 64;
constexpr float GSC = 32.f;   // weights are held times this in f16
__global__ void __launch_bounds__(256) k_gemm_half(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                                   const __half* __restrict__ X, const float* __restrict__ xs, int T, float* __restrict__ Y, int ldy, int acc) {
#if DS4_P5000
    __shared__ __align__(16) float ws[32][TR + 4];
    __shared__ __align__(16) float xw[32][GP + 4];
#else
    __shared__ __align__(16) uint32_t ws[16][TR + 4];
    __shared__ __align__(16) uint32_t xw[16][GP + 4];
#endif
    const int tt = blockIdx.x * GP, g = blockIdx.z, G = gridDim.z, tid = threadIdx.x, r = tid & 127, h = tid >> 7, xp = tid >> 2, xk = tid & 3;
    const int pg = tid >> 5, rc = (tid & 31) * 4, row = g * nrows + blockIdx.y * TR + r, ns = ncols >> 5;
    const uint4* xr = tt + xp < T ? (const uint4*) (X + ((size_t) (tt + xp) * G + g) * ncols) + xk : nullptr;   // 8 of a step's 32 values a thread
    const uint4* p = (const uint4*) (Q + (size_t) row * ncols) + h;                                             // and 16 of a row's 32 weights
    const uint16_t* sc = S + (size_t) row * ns;
#if !DS4_P5000
    const __half2 off = as_h2(0xe480e480u);   // -1152
#endif
    uint4 q, x = make_uint4(0, 0, 0, 0);
    float d;
    float sum[8][4];
    const bool act = tt + pg * 8 < T;
    tile_run<GP>(ns, act, ws, xw,
        [&](int s) {
            q = __ldg(p + 2 * s), d = h16(sc + s);
            if (xr) x = __ldg(xr + 4 * s);
        },
        [&](int) {
#if DS4_P5000
            const float e = d * GSC;
            const uint32_t v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p0 = 8 * h + 2 * j, p1 = p0 + 1;
                ws[2 * p0][r] = s8b(v[j], 0) * e, ws[2 * p0 + 1][r] = s8b(v[j], 2) * e;
                ws[2 * p1][r] = s8b(v[j], 1) * e, ws[2 * p1 + 1][r] = s8b(v[j], 3) * e;
            }
            const uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = h2f(w[j]);
                xw[2 * (4 * xk + j)][xp] = f.x, xw[2 * (4 * xk + j) + 1][xp] = f.y;
            }
#else
            const __half2 e = __float2half2_rn(d * GSC);
            const uint32_t v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws[8 * h + 2 * j][r] = as_u32(__hmul2(__hadd2(as_h2((v[j] & 0x00ff00ffu) ^ 0x64806480u), off), e));
                ws[8 * h + 2 * j + 1][r] = as_u32(__hmul2(__hadd2(as_h2(((v[j] >> 8) & 0x00ff00ffu) ^ 0x64806480u), off), e));
            }
            uint32_t* o = &xw[4 * xk][xp];
            o[0] = x.x, o[GP + 4] = x.y, o[2 * (GP + 4)] = x.z, o[3 * (GP + 4)] = x.w;
#endif
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tt + pg * 8 + i;
        if (t >= T) break;
        const float f = xs[t * G + g] * (1.f / GSC);
        float4* o = (float4*) (Y + (size_t) t * ldy + g * nrows + blockIdx.y * TR + rc);
        float4 v = make_float4(sum[i][0] * f, sum[i][1] * f, sum[i][2] * f, sum[i][3] * f);
        if (acc) {
            const float4 w = *o;
            v.x += w.x, v.y += w.y, v.z += w.z, v.w += w.w;
        }
        *o = v;
    }
}
// The same products in blocks of BT tokens x 64 rows, 8 x 8 a lane, BT threads, CS columns a step (bench/mb_blk.cu: 14.3 TFLOPS against 12-13 for
// tile_run's; products alone reach 17). 64 sums of f16 pairs a lane leave no registers for f32 ones, so every HI columns a sum's two halves are added
// and go to a second f16 sum, two rows in one register: 0.24 % error over 4096 columns (HI 512), tile_run's f32 sums 0.17 %
constexpr int BR8 = 64;
#if DS4_P5000
// P5000: f32 shared tiles, f32 accumulators in ascending k order, no periodic f16 flush.
template <int BT, int CS, int HI, class F, class S>
__device__ __forceinline__ void tile8(int ncols, bool act, const float (&ws)[CS][BR8 + 4], const float (&xw)[CS][BT + 4], F&& fetch, S&& store,
                                      float (&r)[8][8]) {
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
__device__ __forceinline__ void tile8(int ncols, bool act, const uint32_t (&ws)[CS / 2][BR8 + 4], const uint32_t (&xw)[CS / 2][BT + 4], F&& fetch, S&& store,
                                      float (&r)[8][8]) {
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
                for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(b[j]), acc[i][j]);
        }
        if (s % (HI / CS) == HI / CS - 1 || s + 1 == ns)
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 a = acc[i][2 * j], b = acc[i][2 * j + 1];
                    hi[i][j] = __hadd2(hi[i][j], __halves2half2(__hadd(__low2half(a), __high2half(a)), __hadd(__low2half(b), __high2half(b))));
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
// a thread's token's x into the step's shared table
#if DS4_P5000
template <int BT, int XT> __device__ __forceinline__ void x_store(float (&xw)[XT * 8][BT + 4], const uint4 (&x)[XT]) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int j = 0; j < XT; ++j) {
        const uint32_t w[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = h2f(w[p]);
            xw[8 * j + 2 * p][tid] = f.x;
            xw[8 * j + 2 * p + 1][tid] = f.y;
        }
    }
}
#else
template <int BT, int XT> __device__ __forceinline__ void x_store(uint32_t (&xw)[XT * 4][BT + 4], const uint4 (&x)[XT]) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int j = 0; j < XT; ++j) xw[4 * j][tid] = x[j].x, xw[4 * j + 1][tid] = x[j].y, xw[4 * j + 2][tid] = x[j].z, xw[4 * j + 3][tid] = x[j].w;
}
#endif
// k_gemm_half with tile8: tokens t0 .. T - 1, grid ((T - t0) / BT, rows / 64, G)
// Q5: rows at 6 bits a weight, Q their nibbles, H the fifth bits, S the pairs of step and minimum
template <int BT, int CS, int MB, bool Q5 = false>
__global__ void __launch_bounds__(BT, MB) k_gemm8(const int8_t* __restrict__ Q, const uint32_t* __restrict__ H, const uint16_t* __restrict__ S, int ncols, int nrows, const __half* __restrict__ X,
                                                  const float* __restrict__ xs, int t0, int T, float* __restrict__ Y, int ldy, int add) {
#if DS4_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][BT + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][BT + 4];
#endif
    constexpr int WT = BR8 * (CS / 16) / BT, XT = CS / 8;   // this thread's 16-byte loads a step: 16 weights of a row each, and its token's x
    static_assert(WT > 0, "tile");
    const int tid = threadIdx.x, tt = t0 + blockIdx.x * BT, g = blockIdx.z, G = gridDim.z, r0 = g * nrows + blockIdx.y * BR8, r = tid & (BR8 - 1);
    constexpr int WR = BT < BR8 ? BR8 / BT : 1, WH = WT / WR;   // rows a thread, halves of 32 columns a row
    static_assert(WH > 0 && (!Q5 || (WR == 1 && WH == 1)), "tile");
    const int h0 = BT > BR8 ? tid / BR8 : 0;
    const size_t k5 = (size_t) (r0 + r) * (ncols >> 5);   // Q5: the row's first block of 32 columns
    uint2 q5;
    uint32_t h5 = 0, m5 = 0;
    const uint4* qp = (const uint4*) (Q + (size_t) (r0 + r) * ncols) + h0;
    const uint16_t* sp = S + (size_t) (r0 + r) * (ncols >> 5);
    const uint4* xp = tt + tid < T ? (const uint4*) (X + ((size_t) (tt + tid) * G + g) * ncols) : nullptr;
    uint4 q[WT], x[XT];
    float d[WR];
#pragma unroll
    for (int j = 0; j < XT; ++j) x[j] = make_uint4(0, 0, 0, 0);
#if !DS4_P5000
    const __half2 off = as_h2(0xe480e480u);   // -1152
#endif
    float sum[8][8];
    const int tg = (tid >> 3) * 8, rg = (tid & 7) * 8;
    const bool act = tt + tg < T;
    tile8<BT, CS, 512>(ncols, act, ws, xw,
        [&](int s) {
            if (Q5) {
                const size_t b = k5 + (CS == 32 ? s : s >> 1);
                q5 = __ldg((const uint2*) Q + 2 * b + (CS == 32 ? h0 : s & 1));
                if (CS == 32 || !(s & 1)) h5 = __ldg(H + b), m5 = __ldg((const uint32_t*) S + b);
            } else
#pragma unroll
            for (int w = 0; w < WR; ++w) {
#pragma unroll
                for (int h = 0; h < WH; ++h) q[w * WH + h] = __ldg((const uint4*) ((const int8_t*) qp + (size_t) w * BT * ncols) + s * (CS / 16) + h);
                if (CS == 32 || !(s & 1)) d[w] = h16(sp + (size_t) w * BT * (ncols >> 5) + (CS == 32 ? s : s >> 1));
            }
            if (xp)
#pragma unroll
                for (int j = 0; j < XT; ++j) x[j] = __ldg(xp + s * XT + j);
        },
        [&](int s) {
            if (Q5) {
#if DS4_P5000
                const float2 sm = __half22float2(as_h2(m5));
                const float e = sm.x * GSC, m = -sm.y * GSC;
                const int hh = CS == 32 ? h0 : s & 1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a = q5g(i < 2 ? q5.x : q5.y, h5, 4 * hh + i);
                    const int q0 = 8 * h0 + 2 * i;
                    ws[2 * q0][r] = fmaf((float) (a & 0xffu), e, m);
                    ws[2 * q0 + 1][r] = fmaf((float) ((a >> 16) & 0xffu), e, m);
                    ws[2 * (q0 + 1)][r] = fmaf((float) ((a >> 8) & 0xffu), e, m);
                    ws[2 * (q0 + 1) + 1][r] = fmaf((float) ((a >> 24) & 0xffu), e, m);
                }
#else
                const float2 sm = __half22float2(as_h2(m5));
                const __half2 e = __float2half2_rn(sm.x * GSC), m = __float2half2_rn(-sm.y * GSC), o5 = as_h2(0xe400e400u);   // -1024
                const int hh = CS == 32 ? h0 : s & 1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a = q5g(i < 2 ? q5.x : q5.y, h5, 4 * hh + i);
                    ws[8 * h0 + 2 * i][r] = as_u32(__hfma2(__hadd2(as_h2((a & 0x00ff00ffu) | 0x64006400u), o5), e, m));
                    ws[8 * h0 + 2 * i + 1][r] = as_u32(__hfma2(__hadd2(as_h2(((a >> 8) & 0x00ff00ffu) | 0x64006400u), o5), e, m));
                }
#endif
            } else {
#pragma unroll
                for (int w = 0; w < WR; ++w) {
#if DS4_P5000
                    const float e = d[w] * GSC;
#pragma unroll
                    for (int h = 0; h < WH; ++h) {
                        const uint4 u = q[w * WH + h];
                        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int q0 = 8 * (h0 + h) + 2 * i, o = r + w * BT;
                            ws[2 * q0][o] = s8b(v[i], 0) * e, ws[2 * q0 + 1][o] = s8b(v[i], 2) * e;
                            ws[2 * (q0 + 1)][o] = s8b(v[i], 1) * e, ws[2 * (q0 + 1) + 1][o] = s8b(v[i], 3) * e;
                        }
                    }
#else
                    const __half2 e = __float2half2_rn(d[w] * GSC);
#pragma unroll
                    for (int h = 0; h < WH; ++h) {
                        const uint4 u = q[w * WH + h];
                        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ws[8 * (h0 + h) + 2 * i][r + w * BT] = as_u32(__hmul2(__hadd2(as_h2((v[i] & 0x00ff00ffu) ^ 0x64806480u), off), e));
                            ws[8 * (h0 + h) + 2 * i + 1][r + w * BT] = as_u32(__hmul2(__hadd2(as_h2(((v[i] >> 8) & 0x00ff00ffu) ^ 0x64806480u), off), e));
                        }
                    }
#endif
                }
            }
            x_store<BT, XT>(xw, x);
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tt + tg + i;
        if (t >= T) break;
        if (add == 2) {   // the f16 sums as they are, for who knows xs
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = as_u32(__floats2half2_rn(sum[i][2 * j], sum[i][2 * j + 1]));
            *(uint4*) ((__half*) Y + (size_t) t * ldy + r0 + rg) = make_uint4(v[0], v[1], v[2], v[3]);
            continue;
        }
        const float f = xs[t * G + g] * (1.f / GSC);
        float4* o = (float4*) (Y + (size_t) t * ldy + r0 + rg);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 v = make_float4(sum[i][4 * j] * f, sum[i][4 * j + 1] * f, sum[i][4 * j + 2] * f, sum[i][4 * j + 3] * f);
            if (add) {
                const float4 w = o[j];
                v.x += w.x, v.y += w.y, v.z += w.z, v.w += w.w;
            }
            o[j] = v;
        }
    }
}
// rows p0 .. p0 + n - 1 of w 4-byte words from one place to another
__global__ void k_cp_rows(const unsigned* __restrict__ src, Ring rs, unsigned* __restrict__ dst, Ring rd, int p0, int w) {
    const int p = p0 + blockIdx.x;
    for (int i = threadIdx.x; i < w; i += blockDim.x) dst[rd(p) * w + i] = src[rs(p) * w + i];
}

// ------------------------------------------------------------------ a chunk's experts. A group of experts at a time; its picks are numbered
// 0 .. n - 1 in the order (expert, token): rows[i] = t * TK + k. A tile: up to MP (64, or 32 for an expert's last few) of them of one expert
struct MoeTile { int u, o0, n, pad; };   // u: the expert's place in base[]
constexpr int MPX = 128, MPL = 64, MPS = 32;
constexpr float WSC = 64.f;              // weights are held times this in f16
#ifndef DS41
// DOWN 0: gate (blockIdx.z 0) gv[i] = silu(min(g, 10)) and up (1) uv[i] = clamp(u) * HSC, f16, one launch for both; 1: out[i] = weight *
// down . gv[i], f32, with gv * uv in gv by then (k_mul_half)
template <int TY, int DOWN, int MP>
__global__ void __launch_bounds__(4 * MP) k_moe(const MoeTile* __restrict__ tiles, int t0, const uint8_t* const* __restrict__ base,
                                                const int* __restrict__ rows, ExpMat M0, ExpMat M1, ExpTab X, const __half* __restrict__ xin,
                                                const float* __restrict__ fac, __half* __restrict__ gv, __half* __restrict__ uv, __half* __restrict__ out) {
    constexpr int KC = DOWN ? FEC : N, NS = KC / 32, NOUT = DOWN ? N : FEC, NT = 4 * MP, HT = 256 / NT;   // HT: half units of 16 weights a thread
    const bool up = blockIdx.z;
    const ExpMat M = up ? M1 : M0;
#if DS4_P5000
    __shared__ __align__(16) float ws[32][TR + 4];
    __shared__ __align__(16) float xw[32][MP + 4];
#else
    __shared__ __align__(16) uint32_t ws[16][TR + 4];
    __shared__ __align__(16) uint32_t xw[16][MP + 4];
#endif
    __shared__ uint4 cb[TabW<TY>::CB];
    tab_load<TY>(X, cb, nullptr);
    const MoeTile tl = tiles[t0 + blockIdx.x];
    const uint8_t* half = base[tl.u];
    const int n0 = blockIdx.y * TR, tid = threadIdx.x, pg = tid >> 5, rc = (tid & 31) * 4;   // picks pg * 8 .. + 7, rows rc .. + 3
    const int xp = tid >> 2, xk = tid & 3;   // this thread's x: pick xp, 8 of a unit's 32 values
    const uint2* xr = nullptr;
    if (xp < tl.n) {
        const int i = tl.o0 + xp;
        if (DOWN) xr = (const uint2*) (gv + (size_t) i * KC);
        else xr = (const uint2*) (xin + (size_t) (rows[i] / TK) * KC);
    }
    const size_t row = (size_t) (n0 + (tid & 127)) * M.sb;
    uint2 q[HT], ax;
    float dd = 1.f;
    uint4 x0 = make_uint4(0, 0, 0, 0);
    float sum[8][4];
    const bool act = pg * 8 < tl.n;
    tile_run<MP>(NS, act, ws, xw,
        [&](int s) {
            const size_t k = row + (s >> 3);
            const int j = s & 7;
#pragma unroll
            for (int v = 0; v < HT; ++v) {
                const int h = (tid >> 7) + v;
                if (TY == TY_MXFP4) q[v] = __ldg((const uint2*) (half + M.code + k * 128) + 2 * j + h);
                else q[v].x = __ldg((const uint32_t*) (half + M.code + k * 64) + 2 * j + h);
            }
            if (TY == TY_IQ3XXS) ax.x = __ldg((const uint32_t*) (half + M.aux + k * 32) + j);
            if (j == 0) {
                if (TY != TY_IQ3XXS) ax = __ldg((const uint2*) (half + M.aux) + k);
                if (TY != TY_MXFP4) dd = h16((const uint16_t*) (half + M.d) + k);
            }
            if (!xr) return;
            if (TY == TY_MXFP4) *(uint2*) &x0.x = __ldg(xr + 8 * s + xk), *(uint2*) &x0.z = __ldg(xr + 8 * s + 4 + xk);   // values 4 xk .. + 3, and 16 further
            else x0 = __ldg((const uint4*) (xr + 8 * s) + xk);                                                            // values 8 xk .. + 7
        },
        [&](int s) {
            const int j = s & 7;
            const uint32_t a = TY == TY_IQ3XXS ? ax.x : ((j < 4 ? ax.x : ax.y) >> (8 * (j & 3))) & 255;
#pragma unroll
            for (int v = 0; v < HT; ++v) {
                const int h = (tid >> 7) + v;
                uint32_t w[8];
                const float sc = half_unit<TY>(cb, q[v], a, dd, h, w);
#if DS4_P5000
                const float f = sc * WSC;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 ff = h2f(w[i]);
                    ws[2 * (8 * h + i)][tid & 127] = ff.x * f, ws[2 * (8 * h + i) + 1][tid & 127] = ff.y * f;
                }
#else
                const __half2 f = __float2half2_rn(sc * WSC);
#pragma unroll
                for (int i = 0; i < 8; ++i) ws[8 * h + i][tid & 127] = as_u32(__hmul2(as_h2(w[i]), f));
#endif
            }
            const uint4 x = x0;
#if DS4_P5000
            uint32_t xp4[4];
            if (TY == TY_MXFP4) {
                xp4[0] = (x.x & 0xffffu) | (x.z << 16), xp4[1] = (x.x >> 16) | (x.z & 0xffff0000u);
                xp4[2] = (x.y & 0xffffu) | (x.w << 16), xp4[3] = (x.y >> 16) | (x.w & 0xffff0000u);
            } else
                xp4[0] = x.x, xp4[1] = x.y, xp4[2] = x.z, xp4[3] = x.w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 ff = h2f(xp4[j]);
                xw[2 * (4 * xk + j)][xp] = ff.x, xw[2 * (4 * xk + j) + 1][xp] = ff.y;
            }
#else
            uint32_t* o = &xw[4 * xk][xp];
            constexpr int ST = MP + 4;
            if (TY == TY_MXFP4) {
                o[0] = (x.x & 0xffffu) | (x.z << 16), o[ST] = (x.x >> 16) | (x.z & 0xffff0000u);
                o[2 * ST] = (x.y & 0xffffu) | (x.w << 16), o[3 * ST] = (x.y >> 16) | (x.w & 0xffff0000u);
            } else
                o[0] = x.x, o[ST] = x.y, o[2 * ST] = x.z, o[3 * ST] = x.w;
#endif
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const size_t o = (size_t) (tl.o0 + p) * NOUT + n0 + rc;
        const int pick = rows[tl.o0 + p];
        const float f = DOWN ? 1.f : fac[pick / TK] * (1.f / WSC);
        if (DOWN) *(uint2*) (out + o) = make_uint2(as_u32(__floats2half2_rn(sum[i][0], sum[i][1])), as_u32(__floats2half2_rn(sum[i][2], sum[i][3])));
        else {
            __half2 r[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float a = sum[i][2 * j] * f, b = sum[i][2 * j + 1] * f;
                if (up) a = fminf(fmaxf(a, -SWLIM), SWLIM) * HSC, b = fminf(fmaxf(b, -SWLIM), SWLIM) * HSC;
                else a = silu(fminf(a, SWLIM)), b = silu(fminf(b, SWLIM));
                r[j] = __floats2half2_rn(a, b);
            }
            *(uint2*) ((up ? uv : gv) + o) = make_uint2(as_u32(r[0]), as_u32(r[1]));
        }
    }
}
// k_moe with tile8, for the two IQ types: tiles of up to BT picks x 64 rows, grid (rows / 64, tiles). Gate's and up's blocks (one launch, 2 x 1024 rows)
// of a tile run together and share its x through the L2: 12.4-13.3 TFLOPS, k_moe 10.6-10.9 (bench/mb_moe8.cu). DOWN: gv holds gv * uv (k_mul_half)
template <int TY, int DOWN, int BT, int CS, int MB>
__global__ void __launch_bounds__(BT, MB) k_moe8(const MoeTile* __restrict__ tiles, int t0, const uint8_t* const* __restrict__ base, const int* __restrict__ rows,
                                                 ExpMat M0, ExpMat M1, ExpTab X, const __half* __restrict__ xin, const float* __restrict__ fac, __half* __restrict__ gv,
                                                 __half* __restrict__ uv, __half* __restrict__ out) {
    constexpr int KC = DOWN ? FEC : N, NOUT = DOWN ? N : FEC, WT = BR8 * (CS / 16) / BT, XT = CS / 8, WR = BT < BR8 ? BR8 / BT : 1, WH = WT / WR;
    static_assert(TY != TY_MXFP4 && WH > 0, "tile");
    const bool up = !DOWN && blockIdx.x >= NOUT / BR8;
    const ExpMat M = up ? M1 : M0;
#if DS4_P5000
    __shared__ __align__(16) float ws[CS][BR8 + 4];
    __shared__ __align__(16) float xw[CS][BT + 4];
#else
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4];
    __shared__ __align__(16) uint32_t xw[CS / 2][BT + 4];
#endif
    __shared__ uint4 cb[TabW<TY>::CB];
    tab_load<TY>(X, cb, nullptr);
    const MoeTile tl = tiles[t0 + blockIdx.y];
    const uint8_t* half = base[tl.u];
    const int tid = threadIdx.x, n0 = (up ? blockIdx.x - NOUT / BR8 : blockIdx.x) * BR8, tg = (tid >> 3) * 8, rg = (tid & 7) * 8, r = tid & (BR8 - 1);
    const int h0 = BT > BR8 ? tid / BR8 : 0;
    const uint4* xp = nullptr;
    uint4 x[XT];
#pragma unroll
    for (int j = 0; j < XT; ++j) x[j] = make_uint4(0, 0, 0, 0);
    if (tid < tl.n) xp = (const uint4*) (DOWN ? gv + (size_t) (tl.o0 + tid) * KC : xin + (size_t) (rows[tl.o0 + tid] / TK) * KC);
    const uint32_t* cp = (const uint32_t*) (half + M.code + (size_t) (n0 + r) * M.sb * 64);   // the first of this thread's rows
    const uint32_t* ap = (const uint32_t*) (half + M.aux + (size_t) (n0 + r) * M.sb * (TY == TY_IQ3XXS ? 32 : 8));
    const uint16_t* dp = (const uint16_t*) (half + M.d) + (size_t) (n0 + r) * M.sb;
    uint32_t q[WT], ax[WR];
    float dd[WR];
    float sum[8][8];
    const bool act = tg < tl.n;
    tile8<BT, CS, 512>(KC, act, ws, xw,
        [&](int s) {
            const int un = CS == 32 ? s : s >> 1;
#pragma unroll
            for (int w = 0; w < WR; ++w) {
#pragma unroll
                for (int h = 0; h < WH; ++h) q[w * WH + h] = __ldg(cp + w * BT * M.sb * 16 + (CS == 32 ? 2 * s : s) + h0 + h);
                if (CS == 32 || !(s & 1)) {
                    if (TY == TY_IQ3XXS) ax[w] = __ldg(ap + w * BT * M.sb * 8 + un);
                    else if (!(un & 3)) ax[w] = __ldg(ap + w * BT * M.sb * 2 + (un >> 2));
                    if (!(un & 7)) dd[w] = h16(dp + w * BT * M.sb + (un >> 3));
                }
            }
            if (xp)
#pragma unroll
                for (int j = 0; j < XT; ++j) x[j] = __ldg(xp + s * XT + j);
        },
        [&](int s) {
            const int un = CS == 32 ? s : s >> 1;
#pragma unroll
            for (int w = 0; w < WR; ++w) {
                const uint32_t a = TY == TY_IQ3XXS ? ax[w] : (ax[w] >> (8 * (un & 3))) & 255;
#pragma unroll
                for (int h = 0; h < WH; ++h) {
                    uint32_t v[8];
                    const float sc = half_unit<TY>(cb, make_uint2(q[w * WH + h], 0), a, dd[w], CS == 32 ? h0 + h : s & 1, v);
#if DS4_P5000
                    const float f = sc * WSC;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 ff = h2f(v[i]);
                        const int o = r + w * BT, q0 = 8 * (h0 + h) + i;
                        ws[2 * q0][o] = ff.x * f, ws[2 * q0 + 1][o] = ff.y * f;
                    }
#else
                    const __half2 f = __float2half2_rn(sc * WSC);
#pragma unroll
                    for (int i = 0; i < 8; ++i) ws[8 * (h0 + h) + i][r + w * BT] = as_u32(__hmul2(as_h2(v[i]), f));
#endif
                }
            }
            x_store<BT, XT>(xw, x);
        }, sum);
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = tg + i;
        if (p >= tl.n) break;
        const size_t o = (size_t) (tl.o0 + p) * NOUT + n0 + rg;
        const int pick = rows[tl.o0 + p];
        const float f = DOWN ? 1.f : fac[pick / TK] * (1.f / WSC);
        if (DOWN) {
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = as_u32(__floats2half2_rn(sum[i][2 * j], sum[i][2 * j + 1]));
            *(uint4*) (out + o) = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = sum[i][2 * j] * f, b = sum[i][2 * j + 1] * f;
                if (up) a = fminf(fmaxf(a, -SWLIM), SWLIM) * HSC, b = fminf(fmaxf(b, -SWLIM), SWLIM) * HSC;
                else a = silu(fminf(a, SWLIM)), b = silu(fminf(b, SWLIM));
                v[j] = as_u32(__floats2half2_rn(a, b));
            }
            *(uint4*) ((up ? uv : gv) + o) = make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
}
#endif
// g *= u, f16; a block a pick's FEC values
__global__ void __launch_bounds__(FEC / 8) k_mul_half(__half* __restrict__ g, const __half* __restrict__ u) {
    uint4* p = (uint4*) (g + (size_t) blockIdx.x * FEC) + threadIdx.x;
    const uint4 a = *p, b = __ldg((const uint4*) (u + (size_t) blockIdx.x * FEC) + threadIdx.x);
    *p = make_uint4(as_u32(p5_hmul2(as_h2(a.x), as_h2(b.x))), as_u32(p5_hmul2(as_h2(a.y), as_h2(b.y))), as_u32(p5_hmul2(as_h2(a.z), as_h2(b.z))), as_u32(p5_hmul2(as_h2(a.w), as_h2(b.w))));
}
// part[t] += the group's outputs of token t, in the order of its picks, each times its weight: a block of 256 a token. y: the products' f16 sums as they are
struct SumRow { int t, n, pos[TK]; };
__global__ void __launch_bounds__(256) k_moe_sum(const SumRow* __restrict__ r, const __half* __restrict__ y, const int* __restrict__ rows, const float* __restrict__ w, float* __restrict__ part) {
    const SumRow R = r[blockIdx.x];
    float4* o = (float4*) (part + (size_t) R.t * N);
    const uint2* yp[TK];
    float f[TK];
#pragma unroll
    for (int k = 0; k < TK; ++k) f[k] = 0.f, yp[k] = (const uint2*) (y + (size_t) R.pos[k] * N);
#pragma unroll
    for (int k = 0; k < TK; ++k) if (k < R.n) f[k] = w[rows[R.pos[k]]] * (1.f / (HSC * WSC));
    constexpr int J = N / 1024 % 2 ? N / 1024 : 2;
    for (int i = threadIdx.x; i < N / 4; i += 256 * J) {   // two steps' loads together (V4.1: all five)
        float4 s[J];
        uint2 v[J][TK];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            s[j] = o[i + 256 * j];
#pragma unroll
            for (int k = 0; k < TK; ++k) if (k < R.n) v[j][k] = __ldg(yp[k] + i + 256 * j);
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
#pragma unroll
            for (int k = 0; k < TK; ++k) if (k < R.n) {
                const float2 a = __half22float2(as_h2(v[j][k].x)), b = __half22float2(as_h2(v[j][k].y));
                s[j].x = fmaf(a.x, f[k], s[j].x), s[j].y = fmaf(a.y, f[k], s[j].y), s[j].z = fmaf(b.x, f[k], s[j].z), s[j].w = fmaf(b.y, f[k], s[j].w);
            }
            o[i + 256 * j] = s[j];
        }
    }
}

// y += the CPU's sums, read from mapped host memory. A block: 1024 values
__global__ void __launch_bounds__(256) k_add_host(const float* h, float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * 1024 + 4 * threadIdx.x;
    if (i >= n) return;
    const float4 a = *(const float4*) (h + i), b = *(const float4*) (y + i);
    *(float4*) (y + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// a slice's streams with a sublayer's output: the cards' parts (f16 rows, their powers of two behind them) and the CPU's sums, y[row[t] - r0] for the tokens
// with row[t] >= 0 (row null: none)
struct HalfParts { const __half* p[NC]; const float* x[NC]; };
__global__ void __launch_bounds__(BN) k_join_half(HalfParts H,
                                                    const __half* __restrict__ y, const int* __restrict__ row, int r0, float* __restrict__ st,
                                                    const float* __restrict__ hw, float* __restrict__ rs, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    float fc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) fc[c] = H.x[c][t];
    const int r = row ? row[t] : -1;
    float full[PN];
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const size_t i = t * N + threadIdx.x + BN * j;
        float v = __half2float(H.p[0][i]) * fc[0];
#pragma unroll
        for (int c = 1; c < NC; ++c) v += __half2float(H.p[c][i]) * fc[c];
        if (r >= 0) v += __half2float(y[(size_t) (r - r0) * N + threadIdx.x + BN * j]);
        full[j] = v;
    }
    hc_write(full, st + t * HC * N, hw + t * HWN, rs + t, eps, red);
}
// the same where only this card keeps the tokens' streams: its own part as it is
__global__ void __launch_bounds__(BN) k_join_own(const float* __restrict__ part, int self, HalfParts H, const __half* __restrict__ y,
                                                   const int* __restrict__ row, int r0, float* __restrict__ st, const float* __restrict__ hw, float* __restrict__ rs, float eps) {
    __shared__ float red[BW];
    const size_t t = blockIdx.x;
    float fc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) fc[c] = H.x[c] ? H.x[c][t] : 0.f;
    const int r = row ? row[t] : -1;
    float full[PN];
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const size_t i = t * N + threadIdx.x + BN * j;
        float v = part[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) if (c != self) v += __half2float(H.p[c][i]) * fc[c];
        if (r >= 0) v += __half2float(y[(size_t) (r - r0) * N + threadIdx.x + BN * j]);
        full[j] = v;
    }
    hc_write(full, st + t * HC * N, hw + t * HWN, rs + t, eps, red);
}
// f16 rows in the products' order (k_rows_half<1>'s): columns 4i + 1 and 4i + 2 change places. grid (values / 1024)
__global__ void __launch_bounds__(128) k_pairs(const __half* __restrict__ x, __half* __restrict__ o) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < (int) (blockIdx.x + 1) * 256; i += 128) {
        const uint2 v = __ldg((const uint2*) x + i);
        ((uint2*) o)[i] = make_uint2((v.x & 0xffffu) | (v.y << 16), (v.x >> 16) | (v.y & 0xffff0000u));
    }
}
// n values from page-locked RAM by a few blocks of a kernel: a copy would wait behind all the experts' that the copy engine has in its queue
template <class U> __global__ void __launch_bounds__(1024) k_fetch(const U* __restrict__ a, U* __restrict__ b, unsigned n) {
    for (unsigned i = blockIdx.x * 1024 + threadIdx.x; i < n; i += gridDim.x * 1024) b[i] = a[i];
}
// rows as bytes for the CPU: x = step * (byte - 128), a step each 512 values. grid (8, tokens)
__global__ void __launch_bounds__(128) k_x8(const float* __restrict__ x, uint8_t* __restrict__ o, float* __restrict__ step) {
    __shared__ float m[128];
    const int t = blockIdx.y, b = blockIdx.x, id = threadIdx.x;
    const float4 v = ((const float4*) (x + (size_t) t * N + b * 512))[id];
    m[id] = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int s = 64; s; s >>= 1) {
        __syncthreads();
        if (id < s) m[id] = fmaxf(m[id], m[id + s]);
    }
    __syncthreads();
    const float st = m[0] > 0.f ? m[0] / 127.f : 1.f, q = 1.f / st;
    ((uchar4*) (o + (size_t) t * N + b * 512))[id] = make_uchar4(__float2int_rn(v.x * q) + 128, __float2int_rn(v.y * q) + 128, __float2int_rn(v.z * q) + 128, __float2int_rn(v.w * q) + 128);
    if (!id) step[t * (N / 512) + b] = st;
}

// k_idx_score for a chunk, in f16 pairs: score[t][b] = sum_h w[t][h] relu(q[t][h] . k[b]) / sqrt(128 * 64). A block: a token's 64 heads x 64 keys at a
// time (KT times), 8 x 8 a lane, 16 dimensions a step. q: k_rows_half<0>'s rows of 64 x 128 with their scale. grid (keys / (64 KT), tokens)
template <int KT>
__global__ void __launch_bounds__(64, 6) k_idx_score8(const __half* __restrict__ q, const float* __restrict__ qs, const float* __restrict__ w,
                                                      const __half* __restrict__ Ki, int p0, int ld, float* __restrict__ score) {
    constexpr int KP = 8;
#if DS4_P5000
    __shared__ __align__(16) float ks[2 * KP][64 + 4];
    __shared__ __align__(16) float hs[2 * KP][64 + 4];
#else
    __shared__ __align__(16) uint32_t ks[KP][64 + 4];
    __shared__ __align__(16) uint32_t hs[KP][64 + 4];
#endif
    __shared__ float part[8][64];
    const int t = blockIdx.y, n = (p0 + t + 1) / R4, tid = threadIdx.x, hg = (tid >> 3) * 8, kg = (tid & 7) * 8;
    const uint4* qp = (const uint4*) (q + ((size_t) t * IH + tid) * ID);
    float wt[8];
    const float sc = qs[t];
#pragma unroll
    for (int i = 0; i < 8; ++i) wt[i] = w[(size_t) t * IH + hg + i] * sc;
    for (int kt = 0; kt < KT; ++kt) {
        const int b0 = (blockIdx.x * KT + kt) * 64;
        if (b0 >= n) return;
        const uint4* kp = b0 + tid < n ? (const uint4*) (Ki + (size_t) (b0 + tid) * ID) : nullptr;
#if DS4_P5000
        float acc[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
#else
        __half2 acc[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
#endif
        uint4 a[2], k[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        auto fetch = [&](int s) {
            a[0] = __ldg(qp + 2 * s), a[1] = __ldg(qp + 2 * s + 1);
            if (kp) k[0] = __ldg(kp + 2 * s), k[1] = __ldg(kp + 2 * s + 1);
        };
        fetch(0);
        for (int s = 0; s < ID / 16; ++s) {
            __syncthreads();
            x_store<64, 2>(hs, a), x_store<64, 2>(ks, k);
            __syncthreads();
            if (s + 1 < ID / 16) fetch(s + 1);
#if DS4_P5000
#pragma unroll
            for (int d = 0; d < KP; ++d) {
                const float4 a0 = *(const float4*) &hs[2 * d][hg], a1 = *(const float4*) &hs[2 * d][hg + 4];
                const float4 a2 = *(const float4*) &hs[2 * d + 1][hg], a3 = *(const float4*) &hs[2 * d + 1][hg + 4];
                const float4 b0 = *(const float4*) &ks[2 * d][kg], b1 = *(const float4*) &ks[2 * d][kg + 4];
                const float4 b2 = *(const float4*) &ks[2 * d + 1][kg], b3 = *(const float4*) &ks[2 * d + 1][kg + 4];
                const float ax[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float ay[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
                const float bx[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                const float by[8] = {b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(ax[i], bx[j], fmaf(ay[i], by[j], acc[i][j]));
            }
#else
#pragma unroll
            for (int d = 0; d < KP; ++d) {
                const uint4 a0 = *(const uint4*) &hs[d][hg], a1 = *(const uint4*) &hs[d][hg + 4], b0 = *(const uint4*) &ks[d][kg], b1 = *(const uint4*) &ks[d][kg + 4];
                const uint32_t x[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, y[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(x[i]), as_h2(y[j]), acc[i][j]);
            }
#endif
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if DS4_P5000
                v = fmaf(fmaxf(acc[i][j], 0.f), wt[i], v);
#else
                v = fmaf(fmaxf(h2sum(acc[i][j]), 0.f), wt[i], v);
#endif
            }
            part[tid >> 3][kg + j] = v;
        }
        __syncthreads();
        if (b0 + tid < n) {
            float v = part[0][tid];
#pragma unroll
            for (int i = 1; i < 8; ++i) v += part[i][tid];
            score[(size_t) t * ld + b0 + tid] = v;
        }
        __syncthreads();
    }
}
// ---- a chunk's attention: the same sums as k_q, k_att_s, k_att_e and k_att_v, with less traffic. The queries are f16 rows (times QSC), the scores' largest value of
// a head and a tile of keys goes to M, and the softmax is part of the sum: exp(s - max) of a head's keys on the way into it, their sum at its end
// the queries: rms norm of a head, RoPE on its last 64 dimensions. q: k_gemm8's f16 sums (add 2), xs[t] their rows' factor. grid (heads / 8, T)
__global__ void __launch_bounds__(256) k_qh(const __half* __restrict__ q, const float* __restrict__ xs, int heads, int p0, const float* __restrict__ freq, float eps, uint32_t* __restrict__ out) {
    const int lane = threadIdx.x & 31, h = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
    constexpr int L = HD / 32;
    const size_t at = ((size_t) t * heads + h) * HD + lane * L;
    const uint4* x = (const uint4*) (q + at);
    float v[L], ss = 0.f;
    uint4 in[L / 8];
#pragma unroll
    for (int i = 0; i < L / 8; ++i) in[i] = x[i];
#pragma unroll
    for (int i = 0; i < L / 8; ++i) {
        const uint32_t w[4] = {in[i].x, in[i].y, in[i].z, in[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = __half22float2(as_h2(w[j]));
            v[8 * i + 2 * j] = a.x, v[8 * i + 2 * j + 1] = a.y;
        }
    }
#pragma unroll
    for (int i = 0; i < L; ++i) ss = fmaf(v[i], v[i], ss);
    const float x1 = xs[t] * (1.f / GSC), sc = V41 ? x1 : x1 * rsqrtf(wsum(ss) * x1 * x1 / HD + eps);
#pragma unroll
    for (int i = 0; i < L; ++i) v[i] *= sc;
    if (lane * L >= HD - RD)
#pragma unroll
        for (int i = 0; i < L; i += 2) rot(v[i], v[i + 1], (float) (p0 + t), freq[(lane * L + i - (HD - RD)) >> 1], false);
    uint4* o = (uint4*) (out + at / 2);
#pragma unroll
    for (int i = 0; i < L / 8; ++i) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = as_u32(__floats2half2_rn(v[8 * i + 2 * j] * QSC, v[8 * i + 2 * j + 1] * QSC));
        o[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}
// S = q . K / sqrt(512) as k_att_s, a block all 32 heads x 32 LK WK keys; M[t][tile][head]: the largest. MS: tiles a token in M. grid (key tiles, T)
template <int LK, int WK>
__global__ void __launch_bounds__(128 * WK) k_att_sm(const uint32_t* __restrict__ q, Keys K, int p0, int t0, float* __restrict__ S, int ldS, float* __restrict__ M, int MS) {
    constexpr int KB = 32 * LK * WK, TH = 128 * WK;
#if DS4_P5000
    __shared__ __align__(16) float ks[32 * KB];
    __shared__ __align__(16) float qs[32 * 32];
#else
    __shared__ __align__(16) uint32_t ks[16 * KB];
    __shared__ __align__(16) uint32_t qs[16 * 32];
#endif
    __shared__ float mxs[WK][32];
    const int t = t0 + blockIdx.y, p = p0 + t, k0 = blockIdx.x * KB, tid = threadIdx.x, lane = tid & 31, hg = (tid >> 5) & 3, wk = tid >> 7;
    const int nk = K.nraw(p) + K.ncomp(p);
    if (k0 >= nk) {
        if (tid < NHC) M[((size_t) blockIdx.y * MS + blockIdx.x) * NHC + tid] = -INFINITY;
        return;
    }
    const uint4* r[LK];   // unit tid + TH i: a key, 8 of a step's 32 dimensions
#pragma unroll
    for (int i = 0; i < LK; ++i) {
        const int u = tid + TH * i, k = k0 + (u >> 2);
        r[i] = k < nk ? (const uint4*) K.row(p, t, k) + (u & 3) : nullptr;
    }
    const uint32_t* qt = q + (size_t) blockIdx.y * (NHC * HD / 2);
#if DS4_P5000
    float sum[8][LK];
#else
    __half2 acc[8][LK];
    float sum[8][LK];
#endif
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LK; ++j) {
#if DS4_P5000
            sum[h][j] = 0.f;
#else
            acc[h][j] = as_h2(0u), sum[h][j] = 0.f;
#endif
        }
    const int kc = (wk * 32 + lane) * LK;
    for (int s = 0; s < HD / 32; ++s) {
        uint4 v[LK], qw;
#pragma unroll
        for (int i = 0; i < LK; ++i) v[i] = r[i] ? __ldg(r[i] + 4 * s) : make_uint4(0, 0, 0, 0);
        if (tid < 128) qw = lane < NHC ? __ldg((const uint4*) (qt + (size_t) lane * (HD / 2) + 16 * s) + hg) : make_uint4(0, 0, 0, 0);   // head lane, its pairs 4 hg ..
        __syncthreads();
#if DS4_P5000
#pragma unroll
        for (int i = 0; i < LK; ++i) {
            const int u = tid + TH * i, k = u >> 2, c = (u & 3) * 4;
            const uint32_t vw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = h2f(vw[j]);
                ks[2 * (c + j) * KB + k] = f.x, ks[(2 * (c + j) + 1) * KB + k] = f.y;
            }
        }
        if (tid < 128) {
            const int c = hg * 4;
            const uint32_t qv4[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = h2f(qv4[j]);
                qs[2 * (c + j) * 32 + lane] = f.x, qs[(2 * (c + j) + 1) * 32 + lane] = f.y;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < LK; ++i) {
            const int u = tid + TH * i, k = u >> 2, c = (u & 3) * 4;
            ks[c * KB + k] = v[i].x, ks[(c + 1) * KB + k] = v[i].y, ks[(c + 2) * KB + k] = v[i].z, ks[(c + 3) * KB + k] = v[i].w;
        }
        if (tid < 128) {
            const int c = hg * 4;
            qs[c * 32 + lane] = qw.x, qs[(c + 1) * 32 + lane] = qw.y, qs[(c + 2) * 32 + lane] = qw.z, qs[(c + 3) * 32 + lane] = qw.w;
        }
#endif
        __syncthreads();
#if DS4_P5000
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const float4 a0 = *(const float4*) &qs[2 * d * 32 + hg * 8], a1 = *(const float4*) &qs[2 * d * 32 + hg * 8 + 4];
            const float4 a2 = *(const float4*) &qs[(2 * d + 1) * 32 + hg * 8], a3 = *(const float4*) &qs[(2 * d + 1) * 32 + hg * 8 + 4];
            const float qx[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float qy[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            float kx[LK], ky[LK];
            if (LK == 4) {
                const float4 c = *(const float4*) &ks[2 * d * KB + kc], e = *(const float4*) &ks[(2 * d + 1) * KB + kc];
                kx[0] = c.x, kx[1] = c.y, kx[2] = c.z, kx[3] = c.w, ky[0] = e.x, ky[1] = e.y, ky[2] = e.z, ky[3] = e.w;
            } else {
                const float2 c = *(const float2*) &ks[2 * d * KB + kc], e = *(const float2*) &ks[(2 * d + 1) * KB + kc];
                kx[0] = c.x, kx[1] = c.y, ky[0] = e.x, ky[1] = e.y;
            }
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LK; ++j) sum[h][j] = fmaf(qx[h], kx[j], fmaf(qy[h], ky[j], sum[h][j]));
        }
#else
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
                for (int j = 0; j < LK; ++j) acc[h][j] = __hfma2(as_h2(qv[h]), as_h2(kv[j]), acc[h][j]);
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int j = 0; j < LK; ++j) sum[h][j] += h2sum(acc[h][j]), acc[h][j] = as_h2(0u);
#endif
    }
    constexpr float f = 0.044194173824159216f / QSC;   // 1 / sqrt(512)
    if (hg < OGC) {
        float* o = S + ((size_t) blockIdx.y * NHC + hg * 8) * ldS + k0 + kc;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < LK; ++j) sum[h][j] = k0 + kc + j < nk ? sum[h][j] * f : -INFINITY, mx = fmaxf(mx, sum[h][j]);
            if (LK == 4) *(float4*) (o + (size_t) h * ldS) = make_float4(sum[h][0], sum[h][1], sum[h][LK - 2], sum[h][LK - 1]);   // (ldS: a multiple of the block's keys)
            else *(float2*) (o + (size_t) h * ldS) = make_float2(sum[h][0], sum[h][1]);
            mx = wmax(mx);
            if (lane == 0) mxs[wk][hg * 8 + h] = mx;
        }
    }
    __syncthreads();
    if (tid < NHC) {
        float mx = mxs[0][tid];
#pragma unroll
        for (int i = 1; i < WK; ++i) mx = fmaxf(mx, mxs[i][tid]);
        M[((size_t) blockIdx.y * MS + blockIdx.x) * NHC + tid] = mx;
    }
}
// softmax(S with a head's sink) . V, the RoPE of the query's position taken back, as f16 rows for the output's first matrices: out[t][group][8 heads x 512] in
// k_rows_half<1>'s order, xs[t][group] its power of two. A block: a token; the keys of a layer behind the last one are -inf in S. grid (T)
constexpr float ESC = 8.f;   // exp(s - max) is held times this in f16
template <int KS>
__global__ void __launch_bounds__(512) k_att_vm(const float* __restrict__ S, int ldS, const float* __restrict__ M, int MS, int nm, Keys K, int p0, int t0, const float* __restrict__ freq,
                                                const float* __restrict__ sink, uint32_t* __restrict__ out, float* __restrict__ xs) {
    constexpr int KP = KS / 2, UP = HD / 8, UT = KP * UP / 512;   // UT: units (a pair of keys, 8 dimensions) a thread
#if DS4_P5000
    __shared__ __align__(16) float vs[KP][2][HD];
    __shared__ __align__(16) float ws[KP * 64];
#else
    __shared__ __align__(16) uint32_t vs[KP * HD];
    __shared__ __align__(16) uint32_t ws[KP * 32];
#endif
    const int t = t0 + blockIdx.x, p = p0 + t, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hg = wp & 3, dl = ((tid >> 7) * 32 + lane) * 4;
    const int nr = K.nraw(p), nk = nr + K.ncomp(p);
    const bool lid = K.lid && nk - nr == ITOP && (p + 1) / K.ratio > ITOP;
    const int* list = K.list + (size_t) t * ITOP - nr;
    int l0[UT], l1[UT];   // a listed pair's blocks, loaded a step before the pair
#pragma unroll
    for (int i = 0; i < UT; ++i) l0[i] = l1[i] = 0;
    auto row = [&](int i, int l) { return i < nr ? K.raw + (size_t) K.rk(p - nr + 1 + i) * HD : K.comp + (size_t) (lid ? l : i - nr) * HD; };
    const float* st = S + ((size_t) blockIdx.x * NHC + min(lane, NHC - 1)) * ldS;   // head lane's scores: warp w (of 8) has pair w of a step
    float mx = 0.f, es = 0.f;
    if (wp < KP && lane < NHC) {
        const float sk = __ldg(sink + lane);
        mx = sk;
        for (int i = 0; i < nm; ++i) mx = fmaxf(mx, M[((size_t) blockIdx.x * MS + i) * NHC + lane]);
        es = wp ? 0.f : expf(sk - mx);
    }
#if !DS4_P5000
    __half2 acc[8][4];
#endif
    float sum[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[h][j] = 0.f;
    const int pr = tid / UP, d8 = (tid % UP) * 8;   // this thread's first pair of keys (the next one 8 further), its 8 dimensions
    uint4 a[UT], b[UT];
    auto names = [&](int k0) {
        if (lid)
#pragma unroll
            for (int i = 0; i < UT; ++i) {
                const int k = k0 + 2 * (pr + 8 * i);
                l0[i] = k >= nr && k < nk ? __ldg(list + k) : 0, l1[i] = k + 1 >= nr && k + 1 < nk ? __ldg(list + k + 1) : 0;
            }
    };
    float2 sc = make_float2(-INFINITY, -INFINITY);
    auto fetch = [&](int k0) {   // a step's loads, on their way during the products of the one before
        const int j = k0 + 2 * wp;
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const int k = k0 + 2 * (pr + 8 * i);
            a[i] = k < nk ? __ldg((const uint4*) (row(k, l0[i]) + d8)) : make_uint4(0, 0, 0, 0), b[i] = k + 1 < nk ? __ldg((const uint4*) (row(k + 1, l1[i]) + d8)) : make_uint4(0, 0, 0, 0);
        }
        names(k0 + KS);
        if (wp < KP) sc = (j < nk && lane < NHC) ? __ldg((const float2*) (st + j)) : make_float2(-INFINITY, -INFINITY);
    };
    names(0), fetch(0);
    for (int k0 = 0; k0 < nk; k0 += KS) {
#if DS4_P5000
        if (wp < KP) {
            const float e0 = expf(sc.x - mx), e1 = expf(sc.y - mx);   // (behind the last key: -inf)
            es += e0 + e1;
            ws[(wp * 32 + lane) * 2] = e0 * ESC, ws[(wp * 32 + lane) * 2 + 1] = e1 * ESC;
        }
#else
        uint32_t w = 0;
        if (wp < KP && lane < NHC) {
            const float e0 = expf(sc.x - mx), e1 = expf(sc.y - mx);   // (behind the last key: -inf)
            es += e0 + e1, w = as_u32(__floats2half2_rn(e0 * ESC, e1 * ESC));
        }
#endif
        __syncthreads();   // before the buffers just read are written again
#if DS4_P5000
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const int pair = pr + 8 * i;
            const uint32_t aw[4] = {a[i].x, a[i].y, a[i].z, a[i].w}, bw[4] = {b[i].x, b[i].y, b[i].z, b[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = h2f(aw[j]), fb = h2f(bw[j]);
                vs[pair][0][d8 + 2 * j] = fa.x, vs[pair][0][d8 + 2 * j + 1] = fa.y;
                vs[pair][1][d8 + 2 * j] = fb.x, vs[pair][1][d8 + 2 * j + 1] = fb.y;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            uint32_t* o = vs + (pr + 8 * i) * HD + d8;
            const uint4 u = a[i], v = b[i];
            *(uint4*) o = make_uint4((u.x & 0xffffu) | (v.x << 16), (u.x >> 16) | (v.x & 0xffff0000u), (u.y & 0xffffu) | (v.y << 16), (u.y >> 16) | (v.y & 0xffff0000u));
            *(uint4*) (o + 4) = make_uint4((u.z & 0xffffu) | (v.z << 16), (u.z >> 16) | (v.z & 0xffff0000u), (u.w & 0xffffu) | (v.w << 16), (u.w >> 16) | (v.w & 0xffff0000u));
        }
        if (wp < KP) ws[wp * 32 + lane] = w;
#endif
        __syncthreads();
        if (k0 + KS < nk) fetch(k0 + KS);
#if DS4_P5000
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const float4 v0 = *(const float4*) &vs[i][0][dl], v1 = *(const float4*) &vs[i][1][dl];
            const float vx[4] = {v0.x, v0.y, v0.z, v0.w}, vy[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float2 ww = *(const float2*) &ws[(i * 32 + hg * 8 + h) * 2];
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[h][j] = fmaf(ww.x, vx[j], fmaf(ww.y, vy[j], sum[h][j]));
            }
        }
#else
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const uint4 x = *(const uint4*) &ws[i * 32 + hg * 8], y = *(const uint4*) &ws[i * 32 + hg * 8 + 4], c = *(const uint4*) &vs[i * HD + dl];
            const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, v[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[h][j] = i ? __hfma2(as_h2(wv[h]), as_h2(v[j]), acc[h][j]) : __hmul2(as_h2(wv[h]), as_h2(v[j]));
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[h][j] += h2sum(acc[h][j]);
#endif
    }
    __syncthreads();
    float* fs = (float*) ws;
    if (wp < KP) fs[wp * 32 + lane] = es;
    __syncthreads();
    if (wp == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < KP; ++i) s += fs[i * 32 + lane];
        fs[lane] = lane < NHC ? 1.f / (ESC * s) : 0.f;
    }
    __syncthreads();
    float mg = 0.f;
    const bool turn = dl >= HD - RD;
    float2 cs[2];
    if (turn)
#pragma unroll
        for (int j = 0; j < 2; ++j) sincosf((float) p * freq[(dl + 2 * j - (HD - RD)) >> 1], &cs[j].y, &cs[j].x);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float inv = fs[hg * 8 + h];
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[h][j] *= inv;
        if (turn)
#pragma unroll
            for (int j = 0; j < 2; ++j) {   // (rot, inverted)
                const float x = sum[h][2 * j], y = sum[h][2 * j + 1];
                sum[h][2 * j] = x * cs[j].x + y * cs[j].y, sum[h][2 * j + 1] = y * cs[j].x - x * cs[j].y;
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) mg = fmaxf(mg, fabsf(sum[h][j]));
    }
    __syncthreads();
    mg = wmax(mg);
    if (lane == 0) fs[wp] = mg;
    __syncthreads();
    mg = fmaxf(fmaxf(fs[hg], fs[hg + 4]), fmaxf(fs[hg + 8], fs[hg + 12]));
    int e = (int) ((__float_as_uint(mg) >> 23) & 255) - 126;
    e = max(-100, min(100, e));
    const float inv = __uint_as_float((uint32_t) (127 - e) << 23);
    if (hg < OGC) {
        uint32_t* o = out + ((size_t) blockIdx.x * NHC + hg * 8) * (HD / 2) + dl / 2;
#pragma unroll
        for (int h = 0; h < 8; ++h)
            *(uint2*) (o + h * (HD / 2)) = make_uint2(as_u32(__floats2half2_rn(sum[h][0] * inv, sum[h][2] * inv)), as_u32(__floats2half2_rn(sum[h][1] * inv, sum[h][3] * inv)));
    }
    if (lane == 0 && wp < OGC) xs[(size_t) blockIdx.x * OGC + hg] = __uint_as_float((uint32_t) (127 + e) << 23);
}
}  // namespace ds4
