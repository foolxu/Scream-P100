// q4e_mix4.cuh (28 Dec 2026, 404 Engine): the exchange, the combine, the mixer and the next step in one launch, windows of 1 to 5 rows, the same bits as k_w_flow. What the time lines of
// q4e_mix2.cuh and q4e_mix3.cuh taught (bench/mb_mix2 -DQ4E_STAMP, 3 rows):
//   - x took 7.6 to 11.8 us to reach every block: the new residual went through the L2 twice, and small loads stood behind rows in the SM's one queue
//   - rows held ready while mixed is on its way win nothing: all of a block's warps multiply theirs at the same time, and the way in is empty meanwhile
// So here
//   - a block owns columns: 64 of every 512 (range m = b & 7, 256 in all). It makes the combine of its own columns for all four streams itself (7 blocks the same ones), so x of its columns and
//     the new residual that up's gates are for never leave the block. Only the norms' 64 partial sums a stream go round
//   - di's rows are split by columns: block b multiplies its 256 columns of rows g, g + 7, .. (g = b >> 3) of all four streams. A finisher warp a (token, row) adds the 32 parts of k_gq8's lanes in
//     warp_sum's order and the four streams, and writes silu(li)
//   - up: the 36 or 37 columns of its range that are this block's
//   - the next step: pairs of rows; behind the dots of a chunk the same registers ask for that chunk of the next pair, so loads and dots run side by side
//   - all 20 warps do the same thing at the same time; block barriers between the parts
// Words others wait for hold XNONE until their value lands. They come in two halves: launch n writes half n & 1 and clears what launch n - 1 left in the other (its readers have ended).
//   A token's words (M4_TW): parts [260][lane 32][stream 4], mixed [2048], silu(li) [7][256], sums of squares [7][4][64]: a copy for each group g of eight blocks. (28 Dec, with one copy:
//   56 blocks asking for the same few lines again and again kept the words themselves from getting there: 2.2 to 3.4 us after the last one was written, 0.65 where each block has lines of its own)
// What must not be overwritten before every block has read it (the residual, the inject, the other card's words) is written when all of mixed has come: every block's own columns of it are
// made from all of those. Until then the new residual and the new inject wait in rt and lt
#pragma once
#include "q4e_mix3.cuh"
namespace q4e {
constexpr int M4_W = 20, M4_NB = JRG * HC, M4_R = 8, M4_G = M4_NB / M4_R, M4_MD = LR + HC;   // warps, blocks, ranges of columns, groups of rows, di's rows a stream
constexpr int M4_OM = M4_MD * 128, M4_OL = M4_OM + N, M4_OS = M4_OL + M4_G * LR, M4_TW = M4_OS + M4_G * HC * 64;   // where mixed, silu(li) and the sums of squares begin in a token's words; how many it has
static_assert(M4_NB == 56 && N == 2048 && LR == 256 && HC == 4 && M4_TW == 304 * 128, "k_w_mix4: the shares");
struct Mix4Buf {   // w [2][M2_T][M4_TW]: XNONE at first; mf [56]: 0 at first (16 x launches made + the last one's tokens); rt [M2_T][D], lt [M2_T][HC]; zero: 0, which the compiler does not know
    unsigned *w, *mf;
    float *rt, *lt;
    unsigned zero;
};
#ifndef M4_HOLD   // clocks the rows wait at the start, so that the small loads get to the memory first
#define M4_HOLD 500
#endif
__device__ __forceinline__ float4 f4bits(uint4 u) { return as_f4(u); }
__device__ __forceinline__ uint4 bits4(float4 v) { return make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)); }

// one chunk (512 columns) of a pair of rows
template <int J>
__device__ __forceinline__ void m4_ask(M3Pair& R, const int4* p0, const int4* p1) {
    R.q[0][J] = m2_ld4<512 * J>(p0), R.q[1][J] = m2_ld4<512 * J>(p1);
}

template <int TT, bool SENT = false, int DC = dc_of(TT)>
__global__ void __launch_bounds__(M4_W * 32) k_w_mix4(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, float* li, const int8_t* upq, const __half* upd, float* mixed,
                                                      const float* part, float* xout, unsigned* xin, Mix4Buf bf, Mix3Next na) {
    static_assert(TT >= 1 && TT <= M2_T, "k_w_mix4: windows of 1 to 5 tokens");
    constexpr int KP = N + N / 8, XP = 68, XS = 16 * XP, LP = LR + LR / 8, LH = LR + HC, NB = M4_NB, NW = M4_W * NB, NR = RW_ROWS, NS = RW_FH, TS = 12;   // TS: the first of the 8 warps that stage x
    constexpr int KS = (16 * TT + M4_W - 1) / M4_W;   // words of mixed a thread stages at most
    static_assert(2 * TT <= TS && TS + TT <= M4_W && 2 * M4_W * M4_G >= M4_MD + M4_G, "k_w_mix4: the warps' shares");
    extern __shared__ __align__(16) float xs[];   // x [TT][stream 4][chunk 4][XP], behind it silu(li) [TT][LP]; then mixed [TT][KP]
    __shared__ float rsq[TT * HC];
    __shared__ int tk;
    static_assert((size_t) (TT * KP + TT * HC + 4) * 4 <= BLK_SM && XS + LP <= KP, "k_w_mix4: more shared memory than a block may take");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, m = b & (M4_R - 1), g = b >> 3;
    const bool rt = na.W != nullptr;
    Q4E_ST(0);

    // ---- 1. the inputs at this block's columns, before everything else in the queue. Warps 2 t, 2 t + 1: token t, 4 columns a lane
    const unsigned m0 = bf.mf[b];
    const int t0 = w >> 1, qi = (w & 1) * 32 + lane, c0 = 512 * (qi >> 4) + 64 * m + 4 * (qi & 15);
    const bool cb = w < 2 * TT, sg = w >= TS;
    float4 pm = make_float4(0.f, 0.f, 0.f, 0.f), ig = pm, nv = pm, ro[HC] = {pm, pm, pm, pm};
    uint4 th = make_uint4(0u, 0u, 0u, 0u);
    if (cb) {
        ig = *(const float4*) (li + t0 * LH + LR);
        th = m2_cv((const uint4*) (xin + t0 * N + c0));
        pm = *(const float4*) (part + t0 * N + c0);
#pragma unroll
        for (int s = 0; s < HC; ++s) ro[s] = *(const float4*) (res + t0 * D + s * N + c0);
    }
    const int se = tid - TS * 32, ss = (se >> 6) & 3, sq = se & 63;   // the 8 warps that stage x: a stream and 4 columns a lane
    if (sg) nv = *(const float4*) (nw + ss * N + 512 * (sq >> 4) + 64 * m + 4 * (sq & 15));
    unsigned* const W = bf.w + (size_t) ((m0 >> 4) & 1u) * M2_T * M4_TW;
    const bool nb = sg && w - TS < TT;   // the warps that make the norms
    if (w == M4_W - 1 && lane == 0) tk = M4_W;
    if (cb) {
        if (!SENT && g == t0) *(float4*) (xout + t0 * N + c0) = pm;
    } else if (!nb) {
        m2_pause(M4_HOLD);
    }
    // ---- di: a warp two rows of all four streams; a lane stream ds, half dh of the chunks, 16 columns of a chunk in each of two chunks
    const int ds = lane >> 3, dh = (lane >> 2) & 1, di4 = lane & 3, r0 = g + M4_G * 2 * w, r1 = r0 + M4_G;
    int4 dq[2][2];
    uint32_t dw;
    // (a warp's loads share one of ptxas's six counters: whoever has asked for rows waits for them before it can use a small load. So the warps with a small part to play ask behind it)
    auto rows_di = [&] {
        const int a0 = min(r0, M4_MD - 1), a1 = min(r1, M4_MD - 1);
        const int8_t* const p = diq + 1024 * dh + 64 * m + 16 * di4;
        const int8_t *const p0 = p + (size_t) (a0 * HC + ds) * N, *const p1 = p + (size_t) (a1 * HC + ds) * N;
#ifdef M4_DRY   // (an experiment: the chain with no rows on their way; wrong bits)
        dq[0][0] = dq[1][0] = dq[0][1] = dq[1][1] = make_int4(tid, w, lane, b); if (p0 == p1) dq[0][0].x = 1; dw = 0x10001000u; return;
#endif
        dq[0][0] = m2_ld4<0>(p0), dq[1][0] = m2_ld4<0>(p1), dq[0][1] = m2_ld4<512>(p0), dq[1][1] = m2_ld4<512>(p1);
        dw = ((const uint32_t*) did)[((di4 >> 1 ? a1 : a0) * HC + ds) * (N >> 6) + 8 * (2 * dh + (di4 & 1)) + m];   // two scales: this range's two blocks of 32 columns in one chunk
    };
    if (!cb && !nb) rows_di();

    // ---- 2. the combine, the sums of squares of its eight chunks of 32 columns a stream
    if (cb) {
        const float gt[HC] = {sigm(ig.x), sigm(ig.y), sigm(ig.z), sigm(ig.w)};
#pragma unroll 1
        for (unsigned n = 0; !__all_sync(0xffffffffu, come(th)); ++n) {
            if (n == FLOW_TRIES) __trap();
            th = m2_cv((const uint4*) (xin + t0 * N + c0));
        }
        Q4E_ST(1);
        const float4 o = as_f4(th);
        const float f[4] = {(pm.x + o.x) * 2.f, (pm.y + o.y) * 2.f, (pm.z + o.z) * 2.f, (pm.w + o.w) * 2.f};
        float z[HC][4];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 r = ro[s], q = make_float4(fmaf(f[0], gt[s], r.x), fmaf(f[1], gt[s], r.y), fmaf(f[2], gt[s], r.z), fmaf(f[3], gt[s], r.w));
            *(float4*) (xs + t0 * XS + (4 * s + (qi >> 4)) * XP + 4 * (qi & 15) + 4 * ((qi & 15) >> 3)) = q;
            if (g == t0) *(float4*) (bf.rt + t0 * D + s * N + c0) = q;
            z[s][0] = __fmul_rn(q.x, q.x), z[s][1] = __fmul_rn(q.y, q.y), z[s][2] = __fmul_rn(q.z, q.z), z[s][3] = __fmul_rn(q.w, q.w);
        }
        // warp_sum's steps 16, 8, 4 columns apart are 4, 2, 1 lanes apart here, 2 and 1 columns apart are in a lane; every step a lane keeps half of what it has
        const bool h4 = lane & 4, h2 = lane & 2, h1 = lane & 1;
        float a[2][4], c[4], d[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) a[i][e] = __fadd_rn(h4 ? z[2 + i][e] : z[i][e], __shfl_xor_sync(0xffffffffu, h4 ? z[i][e] : z[2 + i][e], 4));
#pragma unroll
        for (int e = 0; e < 4; ++e) c[e] = __fadd_rn(h2 ? a[1][e] : a[0][e], __shfl_xor_sync(0xffffffffu, h2 ? a[0][e] : a[1][e], 2));
#pragma unroll
        for (int e = 0; e < 2; ++e) d[e] = __fadd_rn(h1 ? c[2 * e + 1] : c[2 * e], __shfl_xor_sync(0xffffffffu, h1 ? c[2 * e] : c[2 * e + 1], 1));
        const float v = __fadd_rn(d[0], d[1]), v2 = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (!h1) W[t0 * M4_TW + M4_OS + g * HC * 64 + (2 * h4 + h2) * 64 + 16 * (qi >> 4) + 2 * m + ((qi >> 3) & 1)] = __float_as_uint(v2);
        Q4E_ST(2);
    }
    __syncthreads();   // (nobody asks for the sums before its own block has made its own: the others are no earlier)
    // ---- 3. the norms: token w - TS, 8 lanes a stream, a chunk of 256 columns each: block_sum's second half
    if (nb) {
        const uint4* pp = (const uint4*) (W + (w - TS) * M4_TW + M4_OS + g * HC * 64) + 2 * lane;
        uint4 pv[2];
        m2_poll(pv, [&](uint4 (&v)[2]) { v[0] = m2_cv(pp), v[1] = m2_cv(pp + 1); });
        Q4E_ST(13);
        const float4 x = as_f4(pv[0]), y = as_f4(pv[1]);
        const float v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += __shfl_sync(0xffffffffu, v, (lane & 24) + k);
        if ((lane & 7) == 0) rsq[(w - TS) * HC + (lane >> 3)] = rsqrtf(a / N + eps);
        Q4E_ST(3);
    }
    if (cb || nb) rows_di();
    __syncthreads();   // the new residual and the norms are there
    if (sg)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float4* const p = (float4*) (xs + t * XS + (4 * ss + (sq >> 4)) * XP + 4 * (sq & 15) + 4 * ((sq & 15) >> 3));
            const float4 r = *p;
            const float rq = rsq[t * HC + ss];
            *p = make_float4(r.x * rq * nv.x, r.y * rq * nv.y, r.z * rq * nv.z, r.w * rq * nv.w);
        }
    __syncthreads();   // x is there
    Q4E_ST(4);

    // ---- up's rows for two columns of mixed, asked for while di is multiplied: 16 lanes a column (cl), a lane a pair of streams (pr) and a part of 32 (pt)
    const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, st = 2 * pr + (pt & 1), up = g + M4_G * w;
    const bool hu = up < N / M4_R / 2;
    const int uc = 2 * (hu ? up : 0) + cl, ucol = 512 * (uc >> 6) + 64 * m + (uc & 63);
    int4 uq[2][2];
    {
        const int8_t *const p0 = upq + (size_t) (2 * pr * N + ucol) * LR + 32 * pt, *const p1 = p0 + (size_t) N * LR;
#ifdef M4_DRY
        uq[0][0] = uq[0][1] = uq[1][0] = uq[1][1] = make_int4(tid, w, lane, b); if (p0 == p1) uq[0][0].x = 1;
#else
        uq[0][0] = m2_ld4<0>(p0), uq[0][1] = m2_ld4<16>(p0), uq[1][0] = m2_ld4<0>(p1), uq[1][1] = m2_ld4<16>(p1);
#endif
    }
    // two scales in a word: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
    const uint32_t usc = ((const uint32_t*) upd)[(size_t) (st * N + ucol) * (LR >> 6) + (pt >> 1)];

    // ---- 4. di's dots: k_gq8's lanes 4 m + di4
    {
        const float* const xb = xs + (4 * ds + 2 * dh) * XP + 16 * di4 + 4 * (di4 >> 1);
        float acc[2][2][TT];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[i][j][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 f[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int4 q = dq[i][j];
                    f[i] = s8x4d<DC>((uint32_t) (k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w));
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (xb + t * XS + j * XP + 4 * k);
#pragma unroll
                    for (int i = 0; i < 2; ++i) fma4(acc[i][j][t], f[i], x4);
                }
            }
        }
        // a = fmaf(scale, sum, a) over the four chunks in turn: the lanes of chunks 0, 1 hand theirs to the lanes of 2, 3
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float s0 = h2f(__shfl_sync(0xffffffffu, dw, (lane & 28) + 2 * i) >> ((di4 >> 1) << 4)), s1 = h2f(__shfl_sync(0xffffffffu, dw, (lane & 28) + 2 * i + 1) >> ((di4 >> 1) << 4));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float h = __shfl_xor_sync(0xffffffffu, fmaf(s1, acc[i][1][t], fmaf(s0, acc[i][0][t], 0.f)), 4);
                const float v = fmaf(s1, acc[i][1][t], fmaf(s0, acc[i][0][t], h));
                const int r = i ? r1 : r0;
                if (dh && r < M4_MD) W[t * M4_TW + (r * 32 + 4 * m + di4) * HC + ds] = __float_as_uint(v);
            }
        }
    }
    Q4E_ST(5);

    // ---- 5. li: a (token, row) a warp: warp_sum over the 32 parts, every step a lane keeps half of what it has; the four streams; silu. The last four rows: the next inject
#pragma unroll 1
    for (int n = w * NB + b; n < TT * M4_MD; n += NW) {
        const int t = n / M4_MD, r = n - t * M4_MD;
        const uint4* pl = (const uint4*) (W + t * M4_TW) + r * 32 + lane;
        uint4 u[1];
        m2_poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
        Q4E_ST(14);
        const float4 v = as_f4(u[0]);
        const bool h16 = lane & 16, h8 = lane & 8;
        const float a0 = __fadd_rn(h16 ? v.z : v.x, __shfl_xor_sync(0xffffffffu, h16 ? v.x : v.z, 16)), a1 = __fadd_rn(h16 ? v.w : v.y, __shfl_xor_sync(0xffffffffu, h16 ? v.y : v.w, 16));
        float c = __fadd_rn(h8 ? a1 : a0, __shfl_xor_sync(0xffffffffu, h8 ? a0 : a1, 8));
#pragma unroll
        for (int o = 4; o; o >>= 1) c = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, o));
        c = 0.f + 1.f * (1.f / HC) * c;
        const float l = ((c + __shfl_sync(0xffffffffu, c, 8)) + __shfl_sync(0xffffffffu, c, 16)) + __shfl_sync(0xffffffffu, c, 24);
        if (r < LR) {
            const float y = silu(l);   // (lanes 0 .. 7 hold the same l)
            if (lane < M4_G) W[t * M4_TW + M4_OL + lane * LR + r] = __float_as_uint(y);
        } else if (lane == 0) bf.lt[t * HC + r - LR] = l;
    }
    Q4E_ST(6);
    if (tid < TT * 64) {
        const uint4* pl = (const uint4*) (W + t0 * M4_TW + M4_OL + g * LR) + qi;
        uint4 u[1];
        m2_poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
        Q4E_ST(15);
        *(float4*) (xs + TT * XS + t0 * LP + 4 * qi + 4 * (qi >> 3)) = as_f4(u[0]);
    }
    __syncthreads();   // silu(li) is there
    Q4E_ST(7);

    // ---- the next step's first rows, half of them while up is multiplied. Item w NB + b: a pair of rows, or a router row / a pair of the shared expert's gate and up
    int it = w * NB + b;
    const bool hn = !rt || it < NR + NS, rr = rt && it < NR;
    M3Pair R;
    uint32_t sn[2];
    auto rows = [&](int i, const int4*& p0, const int4*& p1) {   // item i's two rows
        const size_t r = rt ? i - NR : 2 * i, r2 = r + (rt ? NS : 1);
        p0 = (const int4*) (na.q + r * N) + lane, p1 = (const int4*) (na.q + r2 * N) + lane;
        sn[0] = ((const uint32_t*) na.d)[r * (N >> 6) + lane], sn[1] = ((const uint32_t*) na.d)[r2 * (N >> 6) + lane];
    };
    const int4 *p0 = nullptr, *p1 = nullptr;
    const uint2* pw = (const uint2*) na.W + (size_t) (rr ? it : 0) * (N / 4) + lane;
    auto half = [&](auto h) {   // chunks 0, 1 or 2, 3
        constexpr int H = decltype(h)::value;
#ifdef M4_DRY
        R.q[0][2 * H] = R.q[1][2 * H] = R.q[0][2 * H + 1] = R.q[1][2 * H + 1] = make_int4(tid, w, lane, b); if (p0 == p1) R.q[0][0].x = 1; return;
#endif
        if (rr)
            m2_each<8 * H + 8, 8 * H>([&](auto k) {
                constexpr int n = decltype(k)::value;
                const uint2 v = m2_ld2<256 * n>(pw);
                int4& q = R.q[n >> 3][(n >> 1) & 3];
                if (n & 1) q.z = (int) v.x, q.w = (int) v.y;
                else q.x = (int) v.x, q.y = (int) v.y;
            });
        else m4_ask<2 * H>(R, p0, p1), m4_ask<2 * H + 1>(R, p0, p1);
    };
    if (hn) {
        if (!rr) rows(it, p0, p1), R.sc[0] = sn[0], R.sc[1] = sn[1];
        half(std::integral_constant<int, 0>{});
    }

    // ---- 6. mixed at two columns (joint_run's sums, line by line)
    if (hu) {
        const float* const lv = xs + TT * XS + 36 * pt;
        const bool b0 = pt & 1, own = pr == 1 && pt == 1;
        float acc[2][TT];
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[e][t] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 f[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int4 c = uq[e][k >> 2];
                f[e] = s8x4d<DC>((uint32_t) ((k & 3) == 0 ? c.x : (k & 3) == 1 ? c.y : (k & 3) == 2 ? c.z : c.w));
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 x4 = *(const float4*) (lv + t * LP + 4 * k);
#pragma unroll
                for (int e = 0; e < 2; ++e) fma4(acc[e][t], f[e], x4);
            }
        }
        Q4E_ST(16);
        const uint32_t sp = __shfl_xor_sync(0xffffffffu, usc, 1);
        float pp[2][TT], v[TT], tm[TT], gt[TT];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float sf = h2f(((pt & 1) == e ? usc : sp) >> ((pt & 1) << 4));
#pragma unroll
            for (int t = 0; t < TT; ++t) pp[e][t] = __fmul_rn(sf, acc[e][t]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t] = __fadd_rn(b0 ? pp[1][t] : pp[0][t], __shfl_xor_sync(0xffffffffu, b0 ? pp[0][t] : pp[1][t], 1));
#pragma unroll
        for (int o = 2; o < 8; o <<= 1)
#pragma unroll
            for (int t = 0; t < TT; ++t) v[t] = __fadd_rn(v[t], __shfl_xor_sync(0xffffffffu, v[t], o));
        const float* const xc = xs + (4 * st + (uc >> 6)) * XP + (uc & 63) + 4 * ((uc & 63) >> 5);
#pragma unroll
        for (int t = 0; t < TT; ++t) tm[t] = xc[t * XS], gt[t] = sigm(v[t]), v[t] = fmaf(tm[t], gt[t], 0.f);   // (x: the new residual times the norm times this column's weight)
#pragma unroll
        for (int e = 1; e < HC; ++e)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float y = fmaf(tm[t], gt[t], __shfl_up_sync(0xffffffffu, v[t], e == 2 ? 7 : 1));
                if (st == e) v[t] = y;
            }
        if (own)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float y = v[t] * (1.f / HC);
                W[t * M4_TW + M4_OM + ucol] = __float_as_uint(y);
                mixed[t * N + ucol] = y;   // (for the experts, the draft model's taps, the attention's index)
            }
    }
    Q4E_ST(8);

    // ---- 7. all of mixed
    {
        uint4 u[KS];
        auto src = [&](int k) { const int n = w + k * M4_W; return (const uint4*) (W + (n >> 4) * M4_TW + M4_OM) + (n & 15) * 32 + lane; };
        auto got = [&](int k) { return w + k * M4_W < 16 * TT; };
        if (got(0)) {   // the first looks out for the others
            uint4 one[1];
            const uint4* p = src(0);
            m2_poll(one, [&](uint4 (&v)[1]) { v[0] = m2_cv(p); });
            u[0] = one[0];
            Q4E_ST(17);
        }
#pragma unroll
        for (int k = 1; k < KS; ++k) u[k] = got(k) ? m2_cv(src(k)) : make_uint4(0u, 0u, 0u, 0u);
        if (hn) half(std::integral_constant<int, 1>{});
#pragma unroll 1
        for (unsigned n = 0;; ++n) {
            bool ok = true;
#pragma unroll
            for (int k = 1; k < KS; ++k) ok = ok && come(u[k]);
            if (__all_sync(0xffffffffu, ok)) break;
            if (n == FLOW_TRIES) __trap();
#pragma unroll
            for (int k = 1; k < KS; ++k)
                if (got(k)) u[k] = m2_cv(src(k));
        }
        Q4E_ST(9);
        __syncthreads();   // everybody is through with x and li
#pragma unroll
        for (int k = 0; k < KS; ++k)
            if (got(k)) {
                const int n = w + k * M4_W, c = 4 * ((n & 15) * 32 + lane);
                *(float4*) (xs + (n >> 4) * KP + c + 4 * (c >> 5)) = as_f4(u[k]);
            }
        __syncthreads();   // mixed is there
    }
    Q4E_ST(10);

    // ---- 8. the next step
    if (rr) {   // a router row
        float v[TT];
        m3_router_dots<TT>(R, xs, lane, v);
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (it < NR - 1) na.lg[t * (NR - 1) + it] = x_bits(v[t]);
                else na.gate[t * na.gstride] = v[t];
            }
    } else if (hn) {
        const float* const xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
        for (;;) {
            int nx = 0;
            bool more = false;
            if (!rt) nx = m3_ticket(&tk, lane) * NB + b, more = 2 * nx < na.M;
            if (more) rows(nx, p0, p1);
            float a[2][TT], v[TT];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
            m2_each<4>([&](auto jj) {
                constexpr int j = decltype(jj)::value;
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
                        const float4 x4 = *(const float4*) (xb + 576 * j + t * KP + 4 * k);
#pragma unroll
                        for (int i = 0; i < 2; ++i) fma4(acc[i][t], f[i], x4);
                    }
                }
                if (more) m4_ask<j>(R, p0, p1);   // the next pair's chunk in the place of the one just used
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sf = h2f(__shfl_sync(0xffffffffu, R.sc[i], 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
#pragma unroll
                    for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf, acc[i][t], a[i][t]);
                }
            });
            m3_sums<TT>(a, lane, v);
            if (rt) {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float gv = 0.f + 1.f * 1.f * v[t], uv = 0.f + 1.f * 1.f * __shfl_sync(0xffffffffu, v[t], 16);
                    if (lane == 0) na.hsh[t * NS + it - NR] = silu(gv) * uv;
                }
                break;
            }
            if ((lane & 15) == 0)
#pragma unroll
                for (int t = 0; t < TT; ++t) na.Y[(size_t) t * na.ldy + 2 * it + (lane >> 4)] = 0.f + v[t];
            if (!more) break;
            it = nx, R.sc[0] = sn[0], R.sc[1] = sn[1];
        }
    }
    Q4E_ST(11);
    if (rt && w == M4_W - 1 && b >= NB - TT) {   // (its warp has no item)
        const int t = NB - 1 - b;
        m3_picks(na.lg + t * (NR - 1) + lane, lane, na.sel + 8 * t, na.wsel + 8 * t);
    }

    // ---- 9. what had to wait until every block had read it: the residual, the inject, the other card's words; the other half's words are cleared
    {
        const int n = w * NB + b;
        if (n < TT * 64) {
            const float4 v = ((const float4*) bf.rt)[n * 32 + lane];   // (512 bytes a warp: token n / 64)
            ((float4*) res)[n * 32 + lane] = v;
        }
        if (n < TT * 16) ((uint4*) xin)[n * 32 + lane] = make_uint4(XNONE, XNONE, XNONE, XNONE);
        if (w == 1 && b == 0 && lane < TT * HC) li[(lane >> 2) * LH + LR + (lane & 3)] = bf.lt[lane];
        uint4* const old = (uint4*) (bf.w + (size_t) (~(m0 >> 4) & 1u) * M2_T * M4_TW);
        const int no = (int) (m0 & 15u) * (M4_TW / 128);
#pragma unroll 1
        for (int k = n; k < no; k += NW) old[k * 32 + lane] = make_uint4(XNONE, XNONE, XNONE, XNONE);
        if (tid == M4_W * 32 - 1) bf.mf[b] = ((m0 >> 4) + 1u) * 16u + TT;
    }
    Q4E_ST(12);
    Q4E_ST_SYNC();
}
}  // namespace q4e
