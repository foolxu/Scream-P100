// q4e_flow.cuh (28 Dec 2026, 404 Engine): the joint launch of q4e_leap.cuh without a meeting: every word says for itself that it has come.
// A meeting of all blocks costs four ways to the L2 and back (the own words read back, the counter, the look at it, the words themselves: ~2 us), and k_w_joint_x has three.
// Here a word that others wait for holds XNONE until its value lands on it (no sum or product of the card has that pattern), and who needs it asks again until it has come.
//   k_w_flow<.., NextDense | NextRoute>   the cards' exchange, the combine, both halves of a mixer, then the product or the router that reads what it makes; windows of 1 to 8 rows
// Its steps and what each block must know before it may write over something:
//   0  the first loads; mixed's words are set to XNONE and read back
//   1  every block makes the combine of its own stream (2048 columns) from the residual as it was, this card's partial sums and the other's; norm; x staged. The residual stays as it was
//   2  its 19 rows of di; their sums go out to lip. (So whoever has seen a warp's lip words knows: its block is through with 0 and 1, and the warp's words of mixed are XNONE or new. Every
//      warp with columns of mixed has a row)
//   3  all of lip has come: silu(li) staged; what the last sum needs of the residual made anew from the same three. (Every block has read li: the next inject may be written)
//   4  the next step's rows asked for; its 38 columns of up; their sums go out to mixed. (Whoever has seen all of mixed knows: everybody is through with 1, 3 and lip)
//   5  all of mixed has come: the residual is written, the exchange's words, lip and the norms are set to XNONE for the next launch, and the next step begins
// lip and rsm are this kernel's own buffers: all XNONE before the first launch. All 56 blocks must be on the card at once. The bits are k_w_joint_x's.
// (WRITTEN AND COMPILED ONLY: not run on a card)
#pragma once
#include "q4e_leap.cuh"
namespace q4e {
template <int TT>
struct FlowT {
    static constexpr int NP = JointT<TT>::NP, TP = JointT<TT>::TP;
    static constexpr bool WS = JointT<TT>::WS;
    static constexpr size_t SM = JointT<TT>::SM;   // dynamic shared memory
    static_assert(SM + (WS ? N * 4 : 16) + (2 * TT * HC + TP * 64) * 4 <= BLK_SM, "k_w_flow: more shared memory than a block may take");
};
// what may be written over once all of mixed has come (step 5). A warp: 32 columns of a token, all four streams
template <int TT>
struct FlowTail {
    float r[HC], pm;
    unsigned th;
    bool on;
    int t, col;
    __device__ __forceinline__ void ask(const float* res, const float* part, const unsigned* xin, int b, int w, int lane, int NB) {
        const int it = w * NB + b;
        on = it < TT * (N / 32), t = it >> 6, col = (it & 63) * 32 + lane;
        if (on) {
#pragma unroll
            for (int g = 0; g < HC; ++g) r[g] = __ldcg(res + (size_t) t * D + g * N + col);
            pm = __ldcg(part + (size_t) t * N + col), th = __ldcg(xin + (size_t) t * N + col);
        }
    }
    __device__ __forceinline__ void done(float* res, unsigned* xin, const float* gsh) const {
        if (on) {
            const float f = (pm + __uint_as_float(th)) * 2.f;
#pragma unroll
            for (int g = 0; g < HC; ++g) res[(size_t) t * D + g * N + col] = fmaf(f, gsh[t * HC + g], r[g]);
            xin[(size_t) t * N + col] = XNONE;
        }
    }
};

// lip: [token][row of di][stream], rsm: [token][stream]; the other arguments as k_w_joint's. wp: words to be set to XNONE for a later launch (nwp of them; none: 0)
template <int TT, bool SENT, int DC, class NEXT>
__device__ __forceinline__ void flow_run(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, unsigned* lip, unsigned* rsm, float* li, const int8_t* upq,
                                         const __half* upd, float* mixed, const float* part, float* xout, unsigned* xin, const typename NEXT::Args& na) {
    constexpr int TP = FlowT<TT>::TP, NP = FlowT<TT>::NP, NT = JW * 32, KP = N + N / 8, LP = LR + LR / 8, LH = LR + HC;
    constexpr int NX = TP * (N / 4), NI = (NX + NT - 1) / NT, NLO = TT * LR, NL = (NLO + NT - 1) / NT;
    constexpr bool WS = FlowT<TT>::WS;
    constexpr int DA = DC < 0 ? dc_of(TP) : DC, DB = DC < 0 ? dc_of(TT) : DC, NW = WS ? 1 : NI;
    constexpr bool SAL = TT >= 4;   // no room in the registers beside the combine: mixed's words read back during the dots, up's scales asked for with its words
    extern __shared__ __align__(16) float xs[];   // a pass's x (TP x KP), then silu(li) (TT x LP), then the next step's x
    __shared__ __align__(16) float ws[WS ? N : 4], prt[TP * 64];
    __shared__ float rsq[TT * HC], gsh[TT * HC];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, s = blockIdx.y, NB = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
    const int r = w * gridDim.x + blockIdx.x, rr = min(r, M - 1);                      // the warp's row of di (its stream's 2048 columns)
    const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7;                    // up: column (16 lanes) | pair of streams (8) | part (0..7)
    const int ic = (w * NB + blockIdx.x * HC + s) * 2 + cl, i = min(ic, N - 1), st = 2 * pr + (pt & 1);   // the warp's two columns, spread so that every block has some (each must show that it is through); st: the stream whose sum the lane ends up with
    const bool own = pr == 1 && pt == 1 && ic < N;                                     // it writes mixed[ic]
    static_assert(JW * JRG >= LR + HC && (JW - 1) * JRG < LR + HC && ((LR + HC) - (JW - 1) * JRG) * HC >= N / 2 - (JW - 1) * JRG * HC, "k_w_flow: a warp with columns has a row (its words of lip tell that its words of mixed are cleared)");
    NEXT nx;
    Q4E_ST(0);

    // ---- 0. first in the queue what the other card waits for, then what the exchange needs, then the rows
    const int pq = w * NB + b;
    float ps = 0.f, ig = 0.f;
    if (!SENT && pq < TT * (N / 32)) ps = part[32 * pq + lane];
    if (tid < TT * HC) ig = li[(tid / HC) * LH + LR + tid % HC];
    float4 ro[NI], pm[NI], rv[NI];
    uint4 th[NI];
    auto theirs = [&](int p0, int j0) {   // the other card's words for the items j0 ..
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, t = p0 + (e >> 9);
            if (j >= j0 && e < NX && t < TT) th[j] = __ldcv((const uint4*) (xin + (size_t) t * N) + (e & 511));
        }
    };
    auto ask = [&](int p0, bool r_, bool p_) {   // the residual's, this card's
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, t = p0 + (e >> 9);
            if (r_ && e < NX && t < TT) ro[j] = ((const float4*) (res + (size_t) t * D + s * N))[e & 511];
            if (p_ && e < NX && t < TT) pm[j] = ((const float4*) (part + (size_t) t * N))[e & 511];
        }
    };
    if (own)
#pragma unroll
        for (int t = 0; t < TT; ++t) ((volatile unsigned*) mixed)[t * N + ic] = XNONE;
    ask(0, true, true);
    unsigned uc[TT];   // mixed's words read back: they are XNONE in the L2 before this block sends anything to lip
    auto back = [&] {
#pragma unroll
        for (int t = 0; t < TT; ++t) uc[t] = own ? ((const volatile unsigned*) mixed)[t * N + ic] : XNONE;
    };
    auto seen = [&] {   // (they are long there)
#pragma unroll 1
        for (unsigned n = 0;; ++n) {
            bool ok = true;
#pragma unroll
            for (int t = 0; t < TT; ++t) ok = ok && uc[t] == XNONE;
            if (__all_sync(0xffffffffu, ok)) break;   // (lane 0 speaks for the warp)
            if (n == FLOW_TRIES) __trap();
            back();
        }
    };
    if (!SAL) back();
    float4 nv[NW];
    if constexpr (WS) {
        nv[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tid < N / 4) nv[0] = ((const float4*) (nw + s * N))[tid];
    }
    int4 wa[4];
    uint32_t sa;   // two of the row's 64 scales (the lane's own four would take four registers all the way)
    {
        const int4* p = (const int4*) (diq + (size_t) rr * D + s * N) + lane;
        sa = ((const uint32_t*) did)[(size_t) rr * (D >> 6) + s * (N >> 6) + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) wa[j] = p[32 * j];
    }
    if (!SENT && pq < TT * (N / 32)) xout[32 * pq + lane] = ps;
    if (tid < TT * HC) gsh[tid] = sigm(ig);
    if constexpr (WS)
        if (tid < N / 4) ((float4*) ws)[tid] = nv[0];
    Q4E_ST(1);
    if (w == JW - 1)   // one warp looks out for the first of the other card's words, 32 of them far apart; the block asks for all of them when there is something to get
#pragma unroll 1
        for (unsigned n = 0; !__any_sync(0xffffffffu, come(__ldcv(xin + lane * (TT * (N / 32))))); ++n)
            if (n == FLOW_TRIES) __trap();
    __syncthreads();   // the gates, the norm's weights
    Q4E_ST(2);
    theirs(0, 0);

    // ---- 1. the combine of this block's stream, its chunks' sums of squares as block_sum makes them, its norm, x
    auto comb = [&](int p0) {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, t = p0 + (e >> 9);
            if (e < NX && t < TT) {
#pragma unroll 1
                for (unsigned n = 0; !come(th[j]); ++n) {
                    if (n == FLOW_TRIES) __trap();
                    theirs(p0, j);
                }
                const float g = gsh[t * HC + s];
                const float4 a = as_f4(th[j]);
                const float4 q = make_float4(fmaf((pm[j].x + a.x) * 2.f, g, ro[j].x), fmaf((pm[j].y + a.y) * 2.f, g, ro[j].y), fmaf((pm[j].z + a.z) * 2.f, g, ro[j].z), fmaf((pm[j].w + a.w) * 2.f, g, ro[j].w));
                rv[j] = q;
                // 32 columns are 8 lanes of 4: warp_sum's five steps (16, 8, 4, 2, 1 columns apart), every step a lane keeps half of what it has
                const float z0 = __fmul_rn(q.x, q.x), z1 = __fmul_rn(q.y, q.y), z2 = __fmul_rn(q.z, q.z), z3 = __fmul_rn(q.w, q.w);
                const bool h4 = lane & 4, h2 = lane & 2;
                const float a0 = __fadd_rn(h4 ? z2 : z0, __shfl_xor_sync(0xffffffffu, h4 ? z0 : z2, 4)), a1 = __fadd_rn(h4 ? z3 : z1, __shfl_xor_sync(0xffffffffu, h4 ? z1 : z3, 4));
                float v = __fadd_rn(h2 ? a1 : a0, __shfl_xor_sync(0xffffffffu, h2 ? a0 : a1, 2));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
                if ((lane & 7) == 0) prt[(e >> 9) * 64 + ((e & 511) >> 3)] = v;
                if constexpr (!WS) {   // (5 tokens: no room for the weights in shared memory, and none in the registers before this item's other values are used)
                    nv[j] = ((const float4*) (nw + s * N))[e & 511];
                    __syncwarp();
                }
            }
        }
    };
    auto norm = [&](int p0) {   // 8 lanes a token, a chunk of 256 columns each: block_sum's second half; then the chunks one after another
        if (w < (TP * 8 + 31) / 32) {
            const int tt = tid >> 3, t = p0 + tt;
            const bool in = tt < TP && t < TT;
            float v = 0.f;
            if (in) {
                const float4 *p = (const float4*) (prt + tt * 64 + 8 * (lane & 7)), x = p[0], y = p[1];
                v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
            }
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) a += __shfl_sync(0xffffffffu, v, (lane & 24) + k);
            if (in && (lane & 7) == 0) {
                const float q = rsqrtf(a / N + eps);
                rsq[t * HC + s] = q;
                if (blockIdx.x == 0) rsm[t * HC + s] = __float_as_uint(q);
            }
        }
    };
    comb(0);
    Q4E_ST(3);
    if (NP > 1) ask(TP, true, false);   // (no room for the rest before x is staged)
    __syncthreads();
    Q4E_ST(4);
    norm(0);
    __syncthreads();
    Q4E_ST(5);
    int4 wb[2][2];
    uint32_t sb;   // up's scales, two in a word: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
    auto upsc = [&] { sb = ((const uint32_t*) upd)[((size_t) (2 * pr + (pt & 1)) * N + i) * (LR >> 6) + (pt >> 1)]; };
#pragma unroll
    for (int p0 = 0; p0 < TT; p0 += TP) {   // (each pass its own code: what one holds in registers is not the other's)
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511, t = p0 + (e >> 9);
            if (e < NX && t < TT) {
                const float4 rj = rv[j];
                const float rq = rsq[t * HC + s];
                float4 ww;
                if constexpr (WS) ww = ((const float4*) ws)[c4];
                else ww = nv[j];
                *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = make_float4(rj.x * rq * ww.x, rj.y * rq * ww.y, rj.z * rq * ww.z, rj.w * rq * ww.w);
            }
        }
        if (NP > 1 && p0 == 0) {
            ask(TP, false, true), theirs(TP, 0);
            comb(TP);
        }
        if (p0 == 0) {
            if (SAL) back();
            else seen();
        }
        if (p0 + TP >= TT) {
            if (SAL) upsc();   // (in front of the words: ptxas puts one or two on the stack, and the store waits for all that was asked for before)
#pragma unroll
            for (int g = 0; g < 2; ++g) {   // up's columns: they come in during the (last) dots with di
                const size_t row = (size_t) (2 * pr + g) * N + i;
                const int4* p = (const int4*) (upq + row * LR) + 2 * pt;
                wb[g][0] = p[0], wb[g][1] = p[1];
            }
        }
        __syncthreads();
        if (NP > 1 && p0 == 0) norm(TP);
        if (p0 == 0) Q4E_ST(6);

        // ---- 2. this block's rows of di
        float a[TP];
#pragma unroll
        for (int t = 0; t < TP; ++t) a[t] = 0.f;
        const float* xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4[4] = {(uint32_t) wa[j].x, (uint32_t) wa[j].y, (uint32_t) wa[j].z, (uint32_t) wa[j].w};
            const float sf = h2f(__shfl_sync(0xffffffffu, sa, 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
            float acc[TP];
#pragma unroll
            for (int t = 0; t < TP; ++t) acc[t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 f = s8x4d<DA>(q4[k]);
#pragma unroll
                for (int t = 0; t < TP; ++t) fma4(acc[t], f, *(const float4*) (xb + 576 * j + t * KP + 4 * k));
            }
#pragma unroll
            for (int t = 0; t < TP; ++t) a[t] = fmaf(sf, acc[t], a[t]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int t = 0; t < TP; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
        if (SAL && p0 == 0) seen();
        if (lane == 0 && r < M)
#pragma unroll
            for (int t = 0; t < TP; ++t)
                if (p0 + t < TT) lip[((p0 + t) * LH + r) * HC + s] = __float_as_uint(0.f + 1.f * (1.f / HC) * a[t]);
        if (p0 + TP < TT) __syncthreads();   // every warp has read this pass's x
    }

    Q4E_ST(7);

    // ---- 3. li's four parts a row, the four norms; what the last sum needs of the residual
    const bool inj = b == 0 && tid < TT * HC, nrm = tid < TT * HC;
    uint4 u4[NL], ui = make_uint4(0u, 0u, 0u, 0u);
    unsigned un = 0u;
    auto parts = [&] {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int e = tid + j * NT;
            u4[j] = make_uint4(0u, 0u, 0u, 0u);
            if (e < NLO) u4[j] = __ldcv((const uint4*) lip + (e >> 8) * LH + (e & 255));
        }
        if (inj) ui = __ldcv((const uint4*) lip + (tid / HC) * LH + LR + tid % HC);
        if (nrm) un = __ldcv(rsm + tid);
    };
    parts();
    float r1[TT], p1[TT], rn[TT], wc = 0.f;
    unsigned t1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) r1[t] = p1[t] = 0.f, t1[t] = 0u;
    if (!SAL) upsc();   // (behind the words up there ptxas put one on the stack, and the store waited for them)
    if (pt < 2) {
        wc = nw[st * N + i];
#pragma unroll
        for (int t = 0; t < TT; ++t) r1[t] = __ldcg(res + (size_t) t * D + st * N + i), p1[t] = __ldcg(part + (size_t) t * N + i), t1[t] = __ldcg(xin + (size_t) t * N + i);
    }
    __syncthreads();   // every warp has read x
    Q4E_ST(8);
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        bool ok = come(ui) && come(un);
#pragma unroll
        for (int j = 0; j < NL; ++j) ok = ok && come(u4[j]);
        if (ok) break;
        if (n == FLOW_TRIES) __trap();
        parts();
    }
    Q4E_ST(9);
    float* lo = xs;
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int e = tid + j * NT, k = e & 255;
        const float4 l = as_f4(u4[j]);
        if (e < NLO) lo[(e >> 8) * LP + k + 4 * (k >> 5)] = silu(((l.x + l.y) + l.z) + l.w);
    }
    if (nrm) rsq[tid] = __uint_as_float(un);
#pragma unroll
    for (int t = 0; t < TT; ++t) rn[t] = fmaf((p1[t] + __uint_as_float(t1[t])) * 2.f, gsh[t * HC + st], r1[t]);
    __syncthreads();   // all of lip has come: every block has read li
    Q4E_ST(10);
    if (inj) {
        const float4 l = as_f4(ui);
        li[(tid / HC) * LH + LR + tid % HC] = ((l.x + l.y) + l.z) + l.w;
    }

    // ---- 4. the next step's rows on their way (nothing that is needed before them is asked for behind them), this block's columns of up
    nx.template load<2>(na, b, w, lane, NB);
    __syncwarp();
    float p[2][TT];
    const float* lv = lo + 36 * pt;
    const uint32_t sp = __shfl_xor_sync(0xffffffffu, sb, 1);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t q8[8] = {(uint32_t) wb[g][0].x, (uint32_t) wb[g][0].y, (uint32_t) wb[g][0].z, (uint32_t) wb[g][0].w,
                                (uint32_t) wb[g][1].x, (uint32_t) wb[g][1].y, (uint32_t) wb[g][1].z, (uint32_t) wb[g][1].w};
        const float sf = h2f(((pt & 1) == g ? sb : sp) >> ((pt & 1) << 4));
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 f = s8x4d<DB>(q8[k]);
#pragma unroll
            for (int t = 0; t < TT; ++t) fma4(acc[t], f, *(const float4*) (lv + t * LP + 4 * k));
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) p[g][t] = __fmul_rn(sf, acc[t]);
    }
    const bool b0 = pt & 1;   // (joint_run's sums, line by line)
    float m[TT], tm[TT], gt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(b0 ? p[1][t] : p[0][t], __shfl_xor_sync(0xffffffffu, b0 ? p[0][t] : p[1][t], 1));
#pragma unroll
    for (int o = 2; o < 8; o <<= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(m[t], __shfl_xor_sync(0xffffffffu, m[t], o));
#pragma unroll
    for (int t = 0; t < TT; ++t) tm[t] = rn[t] * rsq[t * HC + st] * wc, gt[t] = sigm(m[t]), m[t] = fmaf(tm[t], gt[t], 0.f);
#pragma unroll
    for (int g = 1; g < HC; ++g)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float y = fmaf(tm[t], gt[t], __shfl_up_sync(0xffffffffu, m[t], g == 2 ? 7 : 1));
            if (st == g) m[t] = y;
        }
    if (own)
#pragma unroll
        for (int t = 0; t < TT; ++t) mixed[t * N + ic] = m[t] * (1.f / HC);

    Q4E_ST(11);

    // ---- 5. the next step; when all of mixed has come (all warps of this block have seen their part of it) the rest is cleared up
    nx.template load<3>(na, b, w, lane, NB);
    __syncwarp();
    FlowTail<TT> tail;
    nx.template run<true>(na, mixed, xs, b, w, lane, tid, NB, [&] { tail.ask(res, part, xin, b, w, lane, NB); }, [&] {
        tail.done(res, xin, gsh);
        if (lane == 0 && r < M)
#pragma unroll
            for (int t = 0; t < TT; ++t) lip[(t * LH + r) * HC + s] = XNONE;
        if (blockIdx.x == 0 && tid < TP * 8 && (tid & 7) == 0)   // (the threads that wrote them)
#pragma unroll
            for (int t = tid >> 3; t < TT; t += TP) rsm[t * HC + s] = XNONE;
    });
}
template <int TT, class NX, bool SENT = false, int DC = -1>
__global__ void __launch_bounds__(JW * 32) k_w_flow(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, unsigned* lip, unsigned* rsm, float* li, const int8_t* upq,
                                                    const __half* upd, float* mixed, const float* part, float* xout, unsigned* xin, typename NX::Args na) {
    static_assert(TT <= 8 && NX::ON, "k_w_flow: windows of 1 to 8 tokens");
    flow_run<TT, SENT, DC, NX>(res, nw, eps, diq, did, M, lip, rsm, li, upq, upd, mixed, part, xout, xin, na);
    Q4E_ST_SYNC();
}
}  // namespace q4e
