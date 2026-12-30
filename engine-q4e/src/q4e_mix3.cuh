// q4e_mix3.cuh (28 Dec 2026, 404 Engine): q4e_mix2.cuh's launch made anew after its first runs on a card (x was there after 7.6 us instead of 14.8, mixed after 24.5 instead of 37, and
// then its warps stood waiting for their rows) and after bench/mb_icap: a window's kernels go round in 128 KB of instruction cache; one KB more and every launch fetches its code anew.
//   k_w_mix3<TT, SENT>   the exchange, the combine, the mixer and the next step, windows of 1 to 5 rows: ONE kernel for both kinds of next step (a dense product, the router), so that
//   both mixers of a layer run the same code. A block an SM, 20 warps of two kinds:
//     D (10 warps)  two rows of di, then two rows of the next step after another
//     U (10 warps)  what the SMs hand each other (the combine, the norms, x, li, mixed) and the products with up; then rows of the next step as D
//   Rows are asked for in one place and multiplied in one place, whatever matrix they are of: a loop.
//   An SM's loads come in one queue, so what everybody waits for never stands behind rows: they are asked for all at once, but only when nothing else is on its way:
//     di's at the start (x can not be there before them), up's while D multiplies di (3 us), the next step's first while U multiplies up (3 us), all others when mixed has come.
// Its words (Mix2Buf, all XNONE between launches), why each may be written or cleared when: q4e_mix2.cuh.
// prog, a word in shared memory that only grows, says how far the block is: 1, 2: x is there (its columns 0 .. 1023, all), 3: silu(li), 4, 5: mixed. c_d: D warps through with x
#pragma once
#include "q4e_mix2.cuh"
namespace q4e {
constexpr int M3_D = 10, M3_U = 10, M3_W = M3_D + M3_U, M3_UN = 2, M3_NB = JRG * HC, M3_T = M2_T;   // warps, units of up a U warp at most, blocks, the largest window
#ifndef M3_FLY   // loads of 512 bytes a warp has under way at most (0: a pair of rows at once)
#define M3_FLY 0
#endif
struct Mix3Next {   // the next step: Y[t ldy + r] = row r . mixed[t], M rows of q (W null), or the router: its rows W, the shared expert's gate rows and behind them its up rows in q
    const int8_t* q;
    const __half* d;
    float* Y;
    int ldy, M;
    const uint16_t* W;
    float* gate;
    int gstride;
    unsigned* lg;
    int* sel;
    float *wsel, *hsh;
};
struct M3Pair {
    int4 q[2][4];     // two rows, 64 columns a lane: 16 of every 512
    uint32_t sc[2];   // their 64 scales, two a lane
};
// asks for rows r and r + step of a Q8_0 matrix, FLY loads under way at most (0: all at once), its scales first
template <int FLY>
__device__ __forceinline__ void m3_rows(M3Pair& R, const int8_t* q, const __half* d, int r, int step, int lane, uint32_t z) {
    const uint32_t* h = (const uint32_t*) d + (size_t) r * (N >> 6) + lane;
    R.sc[0] = h[0], R.sc[1] = h[step * (N >> 6)];
    const int4* p[2] = {(const int4*) (q + (size_t) r * N) + lane, (const int4*) (q + (size_t) (r + step) * N) + lane};
    m2_each<8>([&](auto k) {
        constexpr int n = decltype(k)::value, F = FLY ? FLY : 8, m = n < F ? 0 : n - F;
        if (n >= F) p[n & 1] = m2_after(p[n & 1], (uint32_t) R.q[m & 1][m >> 1].x, z);
        R.q[n & 1][n >> 1] = m2_ld4<512 * (n >> 1)>(p[n & 1]);
    });
}
// a pair's rows against the tokens in xs: this lane's part of the sums (k_gq8's: LeapRows::dots). The tokens come in two halves of their columns: prog from + 1, from + 2
template <int TT, int DC>
__device__ __forceinline__ void m3_dots(const M3Pair& R, const float* xs, int lane, volatile int* prog, int from, float (&a)[2][TT]) {
    const float* xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!(j & 1)) m2_wait(prog, from + 1 + (j >> 1));
        float acc[2][TT];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 f[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int4 q = R.q[i][j];
                f[i] = s8x4d<DC>((uint32_t) (k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w));
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 x4 = *(const float4*) (xb + 576 * j + t * (N + N / 8) + 4 * k);
#pragma unroll
                for (int i = 0; i < 2; ++i) fma4(acc[i][t], f[i], x4);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float sf = h2f(__shfl_sync(0xffffffffu, R.sc[i], 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf, acc[i][t], a[i][t]);
        }
    }
}
// both rows' sums over the warp, the pairs warp_sum makes: row 0's at lane 0, row 1's at lane 16
template <int TT>
__device__ __forceinline__ void m3_sums(const float (&a)[2][TT], int lane, float (&s)[TT]) {
    const bool h = lane & 16;
#pragma unroll
    for (int t = 0; t < TT; ++t) s[t] = (h ? a[1][t] : a[0][t]) + __shfl_xor_sync(0xffffffffu, h ? a[0][t] : a[1][t], 16);
#pragma unroll
    for (int o = 8; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
}

// ---------------------------------------------------------------- the picks
// k_router_w's (leap_picks, q4e_leap.cuh) with the same bits: the eight largest of 256 softmax values, of equal ones the lowest index first, and each divided by their sum. There a warp looks
// for the largest eight times, 2,400 clocks one after another; here each lane sorts its own eight, then pairs of lanes keep the best eight of both, five times.
// A key: the value's bits (never negative) above 255 - index
__device__ __forceinline__ void m3_cx(uint2& a, uint2& b) {   // a: the larger key. (x: 255 - index, y: the value)
    const bool c = a.y > b.y || (a.y == b.y && a.x >= b.x);
    const uint2 u = a, v = b;
    a.x = c ? u.x : v.x, a.y = c ? u.y : v.y, b.x = c ? v.x : u.x, b.y = c ? v.y : u.y;
}
__device__ __forceinline__ void m3_picks(unsigned* lt, int lane, int* sel, float* wsel) {
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {   // (first a rehearsal on made-up numbers: it brings the code in while the logits are made)
        float v[8];
        if (pass) {
            unsigned u[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = m2_cv(lt + 32 * j);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = x_take(lt + 32 * j, u[j]);
        } else {
            const float f = 0.01f * (float) (lane + 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = f + (float) j;
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
        uint2 k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = make_uint2(255u - (lane + 32 * j), __float_as_uint(v[j] / s));
        // Batcher's merge exchange for eight
        m3_cx(k[0], k[4]), m3_cx(k[1], k[5]), m3_cx(k[2], k[6]), m3_cx(k[3], k[7]);
        m3_cx(k[0], k[2]), m3_cx(k[1], k[3]), m3_cx(k[4], k[6]), m3_cx(k[5], k[7]);
        m3_cx(k[2], k[4]), m3_cx(k[3], k[5]);
        m3_cx(k[0], k[1]), m3_cx(k[2], k[3]), m3_cx(k[4], k[5]), m3_cx(k[6], k[7]);
        m3_cx(k[1], k[4]), m3_cx(k[3], k[6]);
        m3_cx(k[1], k[2]), m3_cx(k[3], k[4]), m3_cx(k[5], k[6]);
#pragma unroll 1
        for (int o = 16; o; o >>= 1) {
            uint2 p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) p[j].x = __shfl_xor_sync(0xffffffffu, k[j].x, o), p[j].y = __shfl_xor_sync(0xffffffffu, k[j].y, o);
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // the larger of k[j] and the other's 7 - j: the best eight of both, rising and then falling
                const uint2 q = p[7 - j];
                const bool c = k[j].y > q.y || (k[j].y == q.y && k[j].x >= q.x);
                k[j].x = c ? k[j].x : q.x, k[j].y = c ? k[j].y : q.y;
            }
            m3_cx(k[0], k[4]), m3_cx(k[1], k[5]), m3_cx(k[2], k[6]), m3_cx(k[3], k[7]);
            m3_cx(k[0], k[2]), m3_cx(k[1], k[3]), m3_cx(k[4], k[6]), m3_cx(k[5], k[7]);
            m3_cx(k[0], k[1]), m3_cx(k[2], k[3]), m3_cx(k[4], k[5]), m3_cx(k[6], k[7]);
        }
        float ws = 0.f, pv = 0.f;
        unsigned pi = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float m = __uint_as_float(k[j].y);
            ws += m;
            if (lane == j) pv = m, pi = k[j].x;
        }
        if (pass && lane < 8) sel[lane] = (int) (255u - pi), wsel[lane] = pv / ws;
    }
}

// a router row's 2048 BF16 in a pair's words (chunk c's quarters 0 1 | 2 3 in q[c >> 1][2 (c & 1) + (0 | 1)]) and its dots: k_router's sums, fused as nvcc fuses them there
template <int FLY>
__device__ __forceinline__ void m3_router_row(M3Pair& R, const uint16_t* W, int r, int lane, uint32_t z) {
    const uint2* p = (const uint2*) W + (size_t) r * (N / 4) + lane;
    m2_each<16>([&](auto k) {
        constexpr int n = decltype(k)::value, F = FLY ? 2 * FLY : 16, m = n < F ? 0 : n - F;
        if (n >= F) p = m2_after(p, (uint32_t) (m & 1 ? R.q[m >> 3][(m >> 1) & 3].z : R.q[m >> 3][(m >> 1) & 3].x), z);
        const uint2 v = m2_ld2<256 * n>(p);
        int4& q = R.q[n >> 3][(n >> 1) & 3];
        if (n & 1) q.z = (int) v.x, q.w = (int) v.y;
        else q.x = (int) v.x, q.y = (int) v.y;
    });
}
template <int TT>
__device__ __forceinline__ void m3_router_dots(const M3Pair& R, const float* xs, int lane, float (&a)[TT]) {
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = 0.f;
    const float* xb = xs + 4 * lane + 4 * (lane >> 3);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float s[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) s[t] = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int4 q = R.q[c >> 1][2 * (c & 1) + (u >> 1)];
            const float4 f = bf4(u & 1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 z = *(const float4*) (xb + t * (N + N / 8) + 576 * c + 144 * u);
                s[t] = __fadd_rn(s[t], fmaf(f.w, z.w, fmaf(f.z, z.z, fmaf(f.x, z.x, __fmul_rn(f.y, z.y)))));
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = __fadd_rn(a[t], s[t]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
}

// asks for the K words of 16 bytes until all of the warp's have come
template <int K, class F>
__device__ __forceinline__ void m3_take(uint4 (&u)[K], F ask) {
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        ask(u);
        bool ok = true;
#pragma unroll
        for (int j = 0; j < K; ++j) ok = ok && come(u[j]);
        if (__all_sync(0xffffffffu, ok)) break;
        if (n == FLOW_TRIES) __trap();
    }
}
// where a thread is, read anew: what a loop reckons from it is not taken out of the loop and kept in registers that the rows need
__device__ __forceinline__ int m3_tid() {
    int v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return v;
}
__device__ __forceinline__ int m3_blk() {
    int v;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
    return v;
}
__device__ __forceinline__ int m3_ticket(int* tk, int lane) {
    unsigned n = 0;
    if (lane == 0) n = atomicInc((unsigned*) tk, 0x7FFFFFFFu);   // (q4e_moe_t.cuh, xp_ticket: why inc)
    return (int) __shfl_sync(0xffffffffu, n, 0);
}
// res .. xin as k_w_flow's; bf: this launch's own words; na: the next step
template <int TT, bool SENT = false, int DC = dc_of(TT)>
__global__ void __launch_bounds__(M3_W * 32) k_w_mix3(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, float* li, const int8_t* upq, const __half* upd, float* mixed,
                                                      const float* part, float* xout, unsigned* xin, Mix2Buf bf, Mix3Next na) {
    static_assert(TT >= 1 && TT <= M3_T, "k_w_mix3: windows of 1 to 5 tokens");
    constexpr int KP = N + N / 8, LP = LR + LR / 8, LH = LR + HC, NB = M3_NB, TU = M3_U * 32, HX = M2_T * N, NR = RW_ROWS, NS = RW_FH;
    static_assert(2 * M3_D * NB >= LH * HC && M3_UN * M3_U * NB >= N / 2 && M3_U * NB >= TT * 64 && NR + NS <= M3_D * NB && LR == 256 && TU >= 256, "k_w_mix3: the warps' shares");
    extern __shared__ __align__(16) float xs[];   // x (TT x KP), then silu(li) (TT x LP), then mixed (TT x KP)
    __shared__ float rsq[TT * HC];
    __shared__ volatile int prog, hf;
    __shared__ int c_d, tk;
    static_assert((size_t) (TT * KP + TT * HC + 8) * 4 <= BLK_SM, "k_w_mix3: more shared memory than a block may take");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, s = b & (HC - 1);
    const bool rt = na.W != nullptr;
    int ph = w < M3_D ? 0 : 1, it = -1;   // 0: rows of di, 1: pair it of the next step (-1: none)
    Q4E_ST(0);
    if (w < M3_D) {
        __syncthreads();   // the block's words are set up, and U's first loads have gone out before the rows
    } else {
        const int wu = w - M3_D, tb = tid - M3_D * 32, te = tb & 255;
        const bool duty = wu < 8;   // 256 threads take a half's 1,024 columns in words of 16 bytes
        // ---- the combine of 32 columns of a token, all four streams
        const int u = wu * NB + b, t0 = u >> 6, k0 = u & 63, col = 32 * k0 + lane;
        const bool cu = u < TT * 64;
        float pm = 0.f, q[HC];
        float4 ig = make_float4(0.f, 0.f, 0.f, 0.f);
        unsigned th = XNONE, m0 = 0u;
        if (tb == 0) m0 = bf.mf[b], prog = 0, c_d = 0, tk = M3_D;
#pragma unroll
        for (int g = 0; g < HC; ++g) q[g] = 0.f;
        if (cu) {
            pm = part[t0 * N + col];
            ig = *(const float4*) (li + t0 * LH + LR);
#pragma unroll
            for (int g = 0; g < HC; ++g) q[g] = res[t0 * D + g * N + col];
            th = m2_cv(xin + t0 * N + col);
        }
        __syncthreads();
        const float4* pw = (const float4*) (nw + s * N) + te;   // the norm's weights at this thread's columns: 4 te .. and 1024 + 4 te .. (asked for behind the units' words)
        float4 nv = pw[0], nv1 = pw[256];
        if (cu) {
            if (!SENT) xout[t0 * N + col] = pm;
            const float gt[HC] = {sigm(ig.x), sigm(ig.y), sigm(ig.z), sigm(ig.w)};
#pragma unroll 1
            for (unsigned n = 0; !__all_sync(0xffffffffu, come(th)); ++n) {
                if (n == FLOW_TRIES) __trap();
                th = m2_cv(xin + t0 * N + col);
            }
            Q4E_ST(11);
            const float f = (pm + __uint_as_float(th)) * 2.f;
#pragma unroll
            for (int g = 0; g < HC; ++g) {
                q[g] = fmaf(f, gt[g], q[g]);
                bf.rnew[t0 * D + g * N + col] = __float_as_uint(q[g]);
            }
            xin[t0 * N + col] = XNONE;
            // block_sum's first half for all four streams: warp_sum's steps 16, 8, 4, 2, 1 columns apart, every step a lane keeps half of what it has; lanes 8 g .. end with stream g's
            float z[HC];
#pragma unroll
            for (int g = 0; g < HC; ++g) z[g] = __fmul_rn(q[g], q[g]);
            const bool h = lane & 16, h2 = lane & 8;
            const float a0 = __fadd_rn(h ? z[2] : z[0], __shfl_xor_sync(0xffffffffu, h ? z[0] : z[2], 16)), a1 = __fadd_rn(h ? z[3] : z[1], __shfl_xor_sync(0xffffffffu, h ? z[1] : z[3], 16));
            float v = __fadd_rn(h2 ? a1 : a0, __shfl_xor_sync(0xffffffffu, h2 ? a0 : a1, 8));
#pragma unroll
            for (int o = 4; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if ((lane & 7) == 0) bf.prt[(t0 * HC + (lane >> 3)) * 64 + k0] = __float_as_uint(v);
        }
        if (tb == 0) hf = (int) (m0 & 1u);
        Q4E_ST(12);

        // ---- what every block reads: first the new residual of its stream (times norm and weight: x), then mixed
        const uint4* px = (const uint4*) (bf.rnew + s * N) + te;
        int ts = D / 4;   // words from a token to the next
#pragma unroll 1
        for (int mx = 0;; ++mx) {
            uint4 v[2 * TT];   // token t's columns 1024 h + 4 te ..: v[h TT + t]
            auto words = [&] {
#pragma unroll
                for (int j = 0; j < 2 * TT; ++j) v[j] = m2_cv(px + (j % TT) * ts + (j / TT) * 256);
            };
            if (duty) {   // one word a thread looks out for the rest (of token 0, 1, ..: they are other blocks' work)
                uint4 one[1];
                const uint4* po = px + (lane % TT) * ts + ((lane >> 4) & 1) * 256;
                m2_poll(one, [&](uint4 (&o)[1]) { o[0] = m2_cv(po); });
            }
            Q4E_ST(13 + 5 * mx);
            uint4 pv[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            const uint4* pp = (const uint4*) (bf.prt + 8 * tb);
            if (mx == 0 && wu < TT) pv[0] = m2_cv(pp), pv[1] = m2_cv(pp + 1);
            if (duty) words();
            if (mx == 0 && wu < TT) {   // the norms of all four streams. Token wu, 8 lanes a stream, a chunk of 256 columns each: block_sum's second half
#pragma unroll 1
                for (unsigned n = 0; !__all_sync(0xffffffffu, come(pv[0]) && come(pv[1])); ++n) {
                    if (n == FLOW_TRIES) __trap();
                    pv[0] = m2_cv(pp), pv[1] = m2_cv(pp + 1);
                }
                const float4 x = as_f4(pv[0]), y = as_f4(pv[1]);
                const float v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
                float a = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) a += __shfl_sync(0xffffffffu, v, (lane & 24) + k);
                if ((lane & 7) == 0) rsq[tb >> 3] = rsqrtf(a / N + eps);
            }
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
#pragma unroll 1
                for (unsigned n = 0; duty; ++n) {
                    bool ok = true;
#pragma unroll
                    for (int t = 0; t < TT; ++t) ok = ok && come(v[t]);
                    if (__all_sync(0xffffffffu, ok)) break;
                    if (n == FLOW_TRIES) __trap();
#pragma unroll
                    for (int t = 0; t < TT; ++t) v[t] = m2_cv(px + t * ts + h * 256);
                }
                if (h == 0) m2_bar(1, TU);   // x: the norms are there; mixed: every U warp is through with li
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 r = as_f4(v[t]);
                    const float rq = mx ? 1.f : rsq[t * HC + s];
                    if (duty) *(float4*) (xs + t * KP + h * (KP / 2) + 4 * te + 4 * (te >> 3)) = make_float4(r.x * rq * nv.x, r.y * rq * nv.y, r.z * rq * nv.z, r.w * rq * nv.w);
                }
                m2_bar(1, TU);
                if (tb == 0) prog = 3 * mx + h + 1;
                nv = nv1;
#pragma unroll
                for (int t = 0; t < TT; ++t) v[t] = v[TT + t];
            }
            Q4E_ST(14 + 5 * mx);
            if (mx) break;
            nv = nv1 = make_float4(1.f, 1.f, 1.f, 1.f);

            // ---- D multiplies: the residual to its place; units of up on their way: columns 2 u and 2 u + 1 of mixed (16 lanes each), a lane a pair of streams (pr) and a part of 32 (pt)
            if (cu)
#pragma unroll
                for (int g = 0; g < HC; ++g) res[t0 * D + g * N + col] = q[g];
            const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, st = 2 * pr + (pt & 1);
            struct Unit {
                int4 q[2][2];
                unsigned r[TT];
                float wc;
                uint32_t sc;
                int i;
            } U[M3_UN];
            const int u0 = 2 * wu * NB + b, un = u0 + NB < N / 2 ? 2 : u0 < N / 2 ? 1 : 0;   // units u0 and u0 + 56 (none for the last warp from block 16 on)
            auto cols = [&](Unit& a) {   // the new residual at these columns
#pragma unroll
                for (int t = 0; t < TT; ++t) a.r[t] = m2_cv(bf.rnew + t * D + st * N + a.i);
            };
#pragma unroll
            for (int n = 0; n < M3_UN; ++n) {
                U[n].i = un ? 2 * (u0 + (n < un ? n : 0) * NB) + cl : 0;
                cols(U[n]);
                U[n].wc = nw[st * N + U[n].i];
                // two scales in a word: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
                U[n].sc = ((const uint32_t*) upd)[(size_t) (st * N + U[n].i) * (LR >> 6) + (pt >> 1)];
            }
#pragma unroll
            for (int n = 0; n < M3_UN; ++n) {
                const int4* a = (const int4*) (upq + (size_t) (2 * pr * N + U[n].i) * LR) + 2 * pt;
                if (un)
#pragma unroll
                    for (int g = 0; g < 2; ++g) U[n].q[g][0] = m2_ld4<0>(a + (size_t) g * (N * LR / 16)), U[n].q[g][1] = m2_ld4<16>(a + (size_t) g * (N * LR / 16));
            }

            // ---- li: its four parts a row, silu; the next inject
            m2_wait((volatile int*) &c_d, M3_D);   // (this block's D warps are through with x, the others are about to be)
            Q4E_ST(15);
            if (duty) {
                uint4 v[TT];
                const uint4* pl = (const uint4*) bf.lip + te;
                m2_poll(v, [&](uint4 (&v)[TT]) {
#pragma unroll
                    for (int t = 0; t < TT; ++t) v[t] = m2_cv(pl + t * LH);
                });
                float* const lo = xs + te + 4 * (te >> 5);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 l = as_f4(v[t]);
                    lo[t * LP] = silu(((l.x + l.y) + l.z) + l.w);
                }
            }
            if (b == 0 && wu < TT) {
                uint4 i1[1];
                const uint4* pi = (const uint4*) bf.lip + wu * LH + LR + (lane & 3);
                m3_take(i1, [&](uint4 (&v)[1]) { v[0] = m2_cv(pi); });
                const float4 l = as_f4(i1[0]);
                if (lane < HC) li[wu * LH + LR + lane] = ((l.x + l.y) + l.z) + l.w;
            }
            m2_bar(1, TU);
            if (tb == 0) prog = 3;
            Q4E_ST(16);

            // ---- mixed at the units' columns, one unit after the other
            const float* lv = xs + 36 * pt;
            const int half = hf;
            const bool b0 = pt & 1, own = pr == 1 && pt == 1;
#pragma unroll 1
            for (int n = 0; n < un; ++n) {
                float acc[2][TT];
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[g][t] = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float4 f[2];
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int4 c = U[0].q[g][k >> 2];
                        f[g] = s8x4d<DC>((uint32_t) ((k & 3) == 0 ? c.x : (k & 3) == 1 ? c.y : (k & 3) == 2 ? c.z : c.w));
                    }
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float4 x4 = *(const float4*) (lv + t * LP + 4 * k);
#pragma unroll
                        for (int g = 0; g < 2; ++g) fma4(acc[g][t], f[g], x4);
                    }
                }
#pragma unroll 1
                for (unsigned m = 0;; ++m) {   // (they came long ago: li needs them all)
                    bool ok = true;
#pragma unroll
                    for (int t = 0; t < TT; ++t) ok = ok && come(U[0].r[t]);
                    if (__all_sync(0xffffffffu, ok)) break;
                    if (m == FLOW_TRIES) __trap();
                    cols(U[0]);
                }
                // (joint_run's sums, line by line)
                const uint32_t sb = U[0].sc, sp = __shfl_xor_sync(0xffffffffu, sb, 1);
                float pp[2][TT], m[TT], tm[TT], gt[TT];
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float sf = h2f(((pt & 1) == g ? sb : sp) >> ((pt & 1) << 4));
#pragma unroll
                    for (int t = 0; t < TT; ++t) pp[g][t] = __fmul_rn(sf, acc[g][t]);
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(b0 ? pp[1][t] : pp[0][t], __shfl_xor_sync(0xffffffffu, b0 ? pp[0][t] : pp[1][t], 1));
#pragma unroll
                for (int o = 2; o < 8; o <<= 1)
#pragma unroll
                    for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(m[t], __shfl_xor_sync(0xffffffffu, m[t], o));
#pragma unroll
                for (int t = 0; t < TT; ++t) tm[t] = __uint_as_float(U[0].r[t]) * rsq[t * HC + st] * U[0].wc, gt[t] = sigm(m[t]), m[t] = fmaf(tm[t], gt[t], 0.f);
#pragma unroll
                for (int g = 1; g < HC; ++g)
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float y = fmaf(tm[t], gt[t], __shfl_up_sync(0xffffffffu, m[t], g == 2 ? 7 : 1));
                        if (st == g) m[t] = y;
                    }
                if (own) {
                    unsigned* to = bf.mx + half * HX + U[0].i;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float v = m[t] * (1.f / HC);
                        to[t * N] = __float_as_uint(v);
                        mixed[t * N + U[0].i] = v;   // (for the experts, the draft model's taps, the attention's index)
                    }
                }
                U[0] = U[1];
            }
            Q4E_ST(17);
            px = (const uint4*) (bf.mx + half * HX) + te, ts = N / 4;
        }
        // ---- mixed is here: everybody is through with the residual's words and its sums; the other half of mx was read by the launch before
        if (cu) {
#pragma unroll
            for (int g = 0; g < HC; ++g) bf.rnew[t0 * D + g * N + col] = XNONE;
            if ((lane & 7) == 0) bf.prt[(t0 * HC + (lane >> 3)) * 64 + k0] = XNONE;
        }
        if (duty && b < HX / 4 / 256) ((uint4*) (bf.mx + (1 - hf) * HX))[b * 256 + te] = make_uint4(XNONE, XNONE, XNONE, XNONE);
        if (tb == 0) bf.mf[b] = m0 + 1u;
        if (rt) {
            if (wu == 0 && b >= NB - TT) {
                const int t = NB - 1 - b;
                m3_picks(na.lg + t * (NR - 1) + lane, lane, na.sel + 8 * t, na.wsel + 8 * t);
            }
        } else {
            it = m3_ticket(&tk, lane) * NB + b;
        }
    }
    // ---- pairs of rows against what is in xs: two rows of di (this block's stream), then of the next step: rows 2 it and 2 it + 1 of the matrix, or gate row and up row it - NR
    if (!ph || it >= 0)
#pragma unroll 1
        for (;;) {
            M3Pair R;
            const int td = m3_tid(), ln = td & 31, up = ln >> 4, bk = m3_blk(), rd = 2 * (td >> 5) * JRG + (bk >> 2);
            const int8_t* q = na.q;
            const __half* d = na.d;
            int r = 2 * it, step = 1;
            if (!ph) q = diq, d = did, r = min(rd, M - 1) * HC + (bk & (HC - 1)), step = rd + JRG < M ? JRG * HC : 0;
            else if (na.W != nullptr) r = it - NR, step = NS;
            m3_rows<M3_FLY>(R, q, d, r, step, ln, bf.zero);
            if (!ph) Q4E_ST(1);
            float a[2][TT], v[TT];
            m3_dots<TT, DC>(R, xs, ln, &prog, 3 * ph, a);
            m3_sums<TT>(a, ln, v);
            const bool out = (ln & 15) == 0;
            if (!ph) {
                Q4E_ST(2);
                const int rr = rd + up * JRG;
                if (out && rr < M)
#pragma unroll
                    for (int t = 0; t < TT; ++t) bf.lip[(t * LH + rr) * HC + (bk & (HC - 1))] = __float_as_uint(0.f + 1.f * (1.f / HC) * v[t]);
                m2_count(&c_d, ln);
                ph = 1, it = (td >> 5) * NB + bk;
                m2_wait(&prog, 3);   // (rows now would stand before li's parts)
                Q4E_ST(3);
            } else if (na.W != nullptr) {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float gv = 0.f + 1.f * 1.f * v[t], uv = 0.f + 1.f * 1.f * __shfl_sync(0xffffffffu, v[t], 16);
                    if (ln == 0) na.hsh[t * NS + it - NR] = silu(gv) * uv;
                }
                break;
            } else {
                if (out)
#pragma unroll
                    for (int t = 0; t < TT; ++t) na.Y[(size_t) t * na.ldy + 2 * it + up] = 0.f + v[t];
                it = m3_ticket(&tk, ln) * NB + bk;
            }
            if (na.W != nullptr ? it >= NR + NS : 2 * it >= na.M) break;
            if (na.W != nullptr && it < NR) {   // a row of the router
                M3Pair B;
                m3_router_row<M3_FLY>(B, na.W, it, m3_tid() & 31, bf.zero);
                m2_wait(&prog, 5);
                Q4E_ST(4);
                m3_router_dots<TT>(B, xs, m3_tid() & 31, v);
                if ((m3_tid() & 31) == 0)
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (it < NR - 1) na.lg[t * (NR - 1) + it] = x_bits(v[t]);
                        else na.gate[t * na.gstride] = v[t];
                    }
                break;
            }
        }
    Q4E_ST(5);
    {
        const int td = m3_tid(), ln = td & 31, bk = m3_blk(), r = 2 * (td >> 5) * JRG + (bk >> 2) + (ln >> 4) * JRG;
        if (td < M3_D * 32) {   // li's parts: whoever sees mixed knows that every block has read them
            m2_wait(&prog, 5);
            if ((ln & 15) == 0 && r < M)
#pragma unroll
                for (int t = 0; t < TT; ++t) bf.lip[(t * LH + r) * HC + (bk & (HC - 1))] = XNONE;
        }
    }
    Q4E_ST(6);
    Q4E_ST_SYNC();
}
}  // namespace q4e
