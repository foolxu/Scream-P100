// q4e_mixer1.cuh (27 Dec 2026, 404 Engine): a window's hyper-connection mixer in ONE launch: k_hcM<TT> does the work of k_hcA + k_hcB (q4e_win.cuh) on a
// window of exactly TT = 1 .. TS tokens and leaves the same bits (mixed, li's inject, the four partials lip). Include after q4e_win.cuh.
//
// WRITTEN, NOT COMPILED, NOT RUN. Bench and proof: mb_mixer1.cu (next to this file). tools/check_order.py carries both kernels' index arithmetic and order of additions over to
// numpy: the same bits for 1 to 8, 13 and 16 tokens, 260 and 256 rows (that checks the logic, not the compiled code).
//
// Where the pair's time goes at 3 rows (from its machine code and the trace; tools/time_model.py fits 1 to 4 rows within 3 %):
//   k_hcA has 448 places for 260 rows a stream: 32 of the 56 SMs do the work, 32 rows each, and what counts there is the 644 instructions a warp runs, not the bytes;
//   k_hcB makes silu(li) in 2 T turns, each a trip to memory + a division, in all of its 128 blocks; its weights come in 3 turns; one lane makes 4 T sigmoids one after
//   the other; 128 blocks are 3 on 16 SMs and 2 on 40; and the second launch waits for the first.
// Here:
//   52 blocks (13 a stream), one an SM, 20 rows of di (260 = 13 x 20) and 40 columns of up each (2048 <= 52 x 40);
//   all loads are out before the first of them is waited for: residual, norm weights, sums of squares, then di. What is needed first goes first: a warp's loads come back in
//   order, and that all of an SM's do is INFERRED from the authors' variants with the weights in front (slower: the input waited behind them); PD, PA, PB test it;
//   the two halves meet at a barrier over all blocks inside the kernel (a counter: every block's partials are in before any block adds them), not at a launch;
//   silu(li) once a block, several values in one piece of code; a lane makes one stream's gate of one column and token, the 4 streams are added from lane to lane;
//   loops of UA chunks / UB half rows a turn: less code to fetch. (Review, 28 Dec: up to 4 rows that may cost more than it saves. At 640 threads the arithmetic hides the fetching
//   of straight code (E5), and the loop's moves wait for the chunks still to come, as ptxas has them in k_hcB_t<3, 1>, 0xda8-0x1010. In tools/sim <T, 1, 4, 2, 2, 2, 1> is 1.2 to
//   2.1 us a mixer faster at 1 to 4 rows than the defaults; mb_mixer1 times both.)
// TIME, ESTIMATE, launch included, no profiler: 16.5-18.6 us at 3 rows where the pair takes 28.7 (tools/time_model.py, tools/sim).
//
// The same bits: every sum has k_hcA's / k_hcB's own order for every TT (di: a lane's 4 x 16 columns in order, then the warp's xor tree; up: 32 columns in order, then the xor
// tree over the 8 parts, whose lanes all hold the same sum since a + b = b + a; streams 0, 1, 2, 3), so a token's row does not depend on the window's size.
//
// NEEDS: all gridDim.x * gridDim.y blocks on the card at the same time (they wait for each other): 52 blocks of 640 or 320 threads and at most 46.3 KB on 56 SMs; other kernels
// on the card must be able to end without this one. cnt: one unsigned, 0 before the launch (it is 0 again after it), used by one launch at a time.
//
// FIRST, without this file: k_hcA itself in blocks of 20 warps, 13 a stream (the same kernel and bits; 52 SMs with 20 rows instead of 32 SMs with 32). In the engine since 28 Dec
// as Q4E_ON=hca20 (hca_go in q4e.cu, EXPERIMENTS.md E12; compiled, not run). ESTIMATE: 1.8-2.9 us a mixer at 3 rows, 0.15-0.24 ms a window (tools/sim, tools/time_model.py); it is
// a part of what k_hcM saves, not on top of it.
//
// LAUNCH (q4e.cu, w_hc_mix, right behind `s_cb = false;`; replaces all its launches for s_T = 1 .. TS). In the merge branch the s_joint block stands before that line and must stay
// first: it makes the exchange that was left to it. Q4E_ON=joint (k_w_joint, design/launches) replaces this mixer's two launches as well: the two savings do not add up.
//   if (s_T && s_T <= TS && !cb && on("hcm") && di.q8 && up.q8 && di.nrows <= 260) {   // Q4E_ON=hcm: one launch (the same bits)
//       with_T([&](auto tt) {
//           constexpr int T = decltype(tt)::value;
//           if constexpr (T <= TS)
//               k_hcM<T><<<dim3(13, HC), HcM<T>::TH, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, up.q8, up.q8d, kc.w_lip, kc.w_li, kc.w_mixed, kc.d_hcnt);
//       });
//       return;
//   }
#pragma once
#include "q4e_win.cuh"

namespace q4e {

// Plain global loads (not .nc). ptxas may put an .nc load behind a barrier, next to its first use (it did so with half of k_hcA's and k_hcB's weights); a plain one has to
// stay on its side of bar.sync. On that side it can still sink (review, 28 Dec): in the compiled k_w_joint<1 .. 4, 0, 3> (design/launches) up's loads, which the source has before
// the dots of di, stand behind 34 to 81 % of them, and the store put there to hold them moved as well. A loop or a branch behind the loads stops that, straight code (UA 4) does not.
// tools/sim (sunk, sunk2): -1.0 to +0.9 us a mixer. So look at the order in the machine code before reading anything into PA and PB.
__device__ __forceinline__ int4 mx_ld4i(const void* p) {
    int4 r;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float4 mx_ld4f(const float* p) {
    float4 r;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float mx_ld1f(const float* p) {
    float r;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ unsigned short mx_ldh(const __half* p) {   // the half's bits: made a float where it is used, not where it is loaded (that would wait)
    unsigned short r;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float mx_ldcg(const float* p) {   // from L2: values other SMs wrote in this launch
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float mx_h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint32_t mx_word(const int4& w, int k) { return (uint32_t) (k == 0 ? w.x : k == 1 ? w.y : k == 2 ? w.z : w.w); }
// 4 signed bytes as floats: q4e_kern.cuh's s8x4d (DC 0: PRMT and FADD; 1, 2: I2F with a byte selector, one place in the issue a weight)
template <int DC>
__device__ __forceinline__ float4 mx_dec(uint32_t u) { return s8x4d<DC>(u); }

// silu and sigm with the steps nvcc's own division / reciprocal takes when nothing is out of range (k_hcB<3, 16> 0x3d0-0x410, k_w_combine 0x1c8-0x238: rcp, one Newton
// step; for the division the quotient and its remainder put back): the same operations on the same values, so the same bits, but no branch a value: several run side by
// side. ok turns false where the operands leave a range far inside the one the compiler's check allows; the caller then takes silu() / sigm().
__device__ __forceinline__ float mx_rcp0(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float mx_silu(float v, bool& ok) {
    const float d = 1.f + __expf(-v), r0 = mx_rcp0(d), r = fmaf(r0, fmaf(-d, r0, 1.f), r0), q = __fmul_rn(v, r), a = fabsf(v);
    ok = ok & (a > 1e-15f) & (a < 1e15f) & (d < 1e15f);
    return fmaf(r, fmaf(-d, q, v), q);
}
__device__ __forceinline__ float mx_sigm(float v, bool& ok) {
    const float d = 1.f + __expf(-v), r0 = mx_rcp0(d), e = fmaf(d, r0, -1.f);
    ok = ok & (d < 1e15f);
    return fmaf(r0, -e, r0);
}

// k_hcM<TT>'s defaults: RW rows of di a warp (and 2 RW columns of up), TH = 640 / RW threads a block. 2 from 5 tokens up: x is read from the shared memory once for two rows
// (20 rows x TT x 8 KB at 128 bytes a clock pass the 3.8 us that di needs to come in at about 4 tokens)
template <int TT>
struct HcM {
    static constexpr int RW = TT > 4 ? 2 : 1, TH = 640 / RW;
};

// TT: the window's tokens. RW: above. UA: chunks of 512 columns of di a turn of the loop (1, 2, 4). UB: halves of an up row a turn (1, 2).
// PD: chunks of di asked for before x is staged (0 .. 4; the others right after it). PA: quarters of the block's up asked for right behind di; PB: quarters asked for
// while the blocks wait for each other; the rest behind the partials (PA + PB <= 4).
// PH: 3 both halves; 1 / 2: the first / second alone (no waiting between blocks: two launches, for timing or if the counter is not wanted). DC: how bytes become floats.
template <int TT, int RW = HcM<TT>::RW, int UA = 2, int UB = 1, int PD = 2, int PA = 1, int PB = 0, int PH = 3, int DC = dc_of(TT)>
__global__ void __launch_bounds__(640 / RW) k_hcM(const float* res, const float* w, const float* sqp, float eps, const int8_t* dq, const __half* dd, int M, const int8_t* uq,
                                                  const __half* ud, float* lip, float* li, float* mixed, unsigned* cnt) {
    constexpr int NP = (TT + TG - 1) / TG, PM = (TT + NP - 1) / NP;   // the first half in NP passes of PM <= TG tokens (their x fills the shared memory), di kept in registers
    constexpr int NW = 20 / RW, NTH = 32 * NW, NC = N / 512, NCOL = 2 * RW, NS = (NCOL * TT + 7) / 8;
    constexpr int KP = N + N / 8, LP = LR + LR / 8, LH = LR + HC;   // 4 floats after every 32: a warp's 16-byte reads in different banks (k_hcA's / k_hcB's layout)
    constexpr int NI = (N / 4 + NTH - 1) / NTH, NL = (TT * LR + NTH - 1) / NTH;
    constexpr size_t PS = (size_t) TMAX * LH;
    constexpr bool H1 = (PH & 1) != 0, H2 = (PH & 2) != 0;
    static_assert(TT >= 1 && TT <= TS && (RW == 1 || RW == 2) && (NP == 1 || RW == 2), "k_hcM: tokens, rows a warp");
    static_assert(NC == 4 && (UA == 1 || UA == 2 || UA == 4) && (UB == 1 || UB == 2), "k_hcM: loops");
    static_assert(PD >= 0 && PD <= NC && PA >= 0 && PB >= 0 && PA + PB <= 4 && PH >= 1 && PH <= 3, "k_hcM: loads ahead");
    static_assert(TT * LP <= PM * KP && (PM * KP + TT * HC) * 4 <= 49152 && HC * TT <= 64, "k_hcM: shared memory");
    __shared__ __align__(16) float xs[PM * KP];   // x of a pass; in the second half lo = silu(li) of all tokens
    __shared__ float rsq[TT * HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, s = blockIdx.y, nb = gridDim.x * gridDim.y, bi = blockIdx.y * gridDim.x + blockIdx.x;
    const int r0 = (blockIdx.x * NW + warp) * RW;                             // this warp's rows of di: r0 .. r0 + RW - 1 (of stream s's columns)
    const int i0 = bi * 40 + warp * NCOL, part = lane & 7, g = lane >> 3;     // its columns of up: i0 .. i0 + NCOL - 1; the lane: 32 weights (part) of stream g's row
    const int es = tid - (NTH - HC * TT);                                     // the last 4 TT threads: token es / 4, stream es % 4
    const bool rows = r0 < M, cols = i0 < N, sums = es >= 0;

    float4 rv[NI][PM], wf[NI], sq[2];
    int4 wq[RW][NC], wv[NCOL][2];
    unsigned short hq[RW][NC], hv[NCOL];
    auto ldx = [&](int t0) {   // the residual of tokens t0 .. t0 + PM - 1 (past the window: its last token again, not written)
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NTH;
            if (e < N / 4) {
#pragma unroll
                for (int t = 0; t < PM; ++t) rv[j][t] = mx_ld4f(res + s * N + 4 * e + (size_t) min(t0 + t, TT - 1) * D);
            }
        }
    };
    auto ldd = [&](int j) {   // chunk j of the warp's rows of di
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const size_t r = min(r0 + i, M - 1);
            wq[i][j] = mx_ld4i(dq + r * D + s * N + 16 * lane + 512 * j);
            hq[i][j] = mx_ldh(dd + r * (D >> 5) + s * (N >> 5) + (lane >> 1) + 16 * j);
        }
    };
    const int8_t* ub = uq + ((size_t) g * N + i0) * LR + 32 * part;   // this lane's 32 weights of the warp's first column, and their scale
    const __half* us = ud + ((size_t) g * N + i0) * (LR >> 5) + part;
    auto ldu = [&](int k0, int k1) {   // quarters k0 .. k1 - 1 of the block's columns of up (RW 1: a quarter is one column of every second warp)
#pragma unroll
        for (int c = 0; c < NCOL; ++c) {
            const int k = RW == 1 ? 2 * c + (warp & 1) : c;
            if (k >= k0 && k < k1) {   // both halves together: they share their 32-byte sectors
                wv[c][0] = mx_ld4i(ub + c * LR);
                wv[c][1] = mx_ld4i(ub + c * LR + 16);
                hv[c] = mx_ldh(us + c * (LR >> 5));
            }
        }
    };

    // ---- everything the first half needs, in the order it is needed
    if constexpr (H1) {
        ldx(0);
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NTH;
            if (e < N / 4) wf[j] = mx_ld4f(w + s * N + 4 * e);
        }
    }
    if (sums) {
        sq[0] = mx_ld4f(sqp + 8 * es);
        sq[1] = mx_ld4f(sqp + 8 * es + 4);
    }
    if constexpr (H1) {
        if (rows) {
#pragma unroll
            for (int j = 0; j < PD; ++j) ldd(j);
        }
    }
    if (sums) {
        float a = 0.f;
        a += sq[0].x, a += sq[0].y, a += sq[0].z, a += sq[0].w;
        a += sq[1].x, a += sq[1].y, a += sq[1].z, a += sq[1].w;
        rsq[es] = rsqrtf(a / N + eps);
    }
    __syncthreads();

    if constexpr (H1) {
#pragma unroll 1
        for (int p = 0; p < NP; ++p) {
            const int t0 = p * PM;
            if (p) __syncthreads();   // the pass before's reads of xs
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int e = tid + j * NTH;
                if (e < N / 4) {
                    float4* o = (float4*) (xs + 4 * e + 4 * (e >> 3));
                    const float4 v = wf[j];
#pragma unroll
                    for (int t = 0; t < PM; ++t) {
                        const float q = rsq[min(t0 + t, TT - 1) * HC + s];
                        const float4 r = rv[j][t];
                        o[t * (KP / 4)] = make_float4(r.x * q * v.x, r.y * q * v.y, r.z * q * v.z, r.w * q * v.w);
                    }
                }
            }
            __syncthreads();
            if (p == 0) {
                if (rows) {
#pragma unroll
                    for (int j = PD; j < NC; ++j) ldd(j);
                }
                if constexpr (H2 && PA > 0) {
                    if (cols) ldu(0, PA);
                }
            }
            if (p + 1 < NP) ldx(t0 + PM);
            if (rows) {
                float a[RW][PM];
#pragma unroll
                for (int i = 0; i < RW; ++i)
#pragma unroll
                    for (int t = 0; t < PM; ++t) a[i][t] = 0.f;
#pragma unroll 1
                for (int j0 = 0; j0 < NC; j0 += UA) {
                    const float* xb = xs + 576 * j0 + 16 * lane + 4 * (lane >> 1);
#pragma unroll
                    for (int u = 0; u < UA; ++u) {
                        float b[RW][PM];
#pragma unroll
                        for (int i = 0; i < RW; ++i)
#pragma unroll
                            for (int t = 0; t < PM; ++t) b[i][t] = 0.f;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {   // 4 weights of each row, every token's 4 values read once for them
                            float4 f[RW];
#pragma unroll
                            for (int i = 0; i < RW; ++i) f[i] = mx_dec<DC>(mx_word(wq[i][u], k));
#pragma unroll
                            for (int t = 0; t < PM; ++t) {
                                const float4 x = *(const float4*) (xb + 576 * u + t * KP + 4 * k);
#pragma unroll
                                for (int i = 0; i < RW; ++i) {
                                    float v = b[i][t];
                                    v = fmaf(f[i].x, x.x, v);
                                    v = fmaf(f[i].y, x.y, v);
                                    v = fmaf(f[i].z, x.z, v);
                                    v = fmaf(f[i].w, x.w, v);
                                    b[i][t] = v;
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < RW; ++i) {
                            const float sc = mx_h2f(hq[i][u]);
#pragma unroll
                            for (int t = 0; t < PM; ++t) a[i][t] = fmaf(sc, b[i][t], a[i][t]);
                        }
                    }
                    if constexpr (UA < NC) {   // the chunks to come move down; if another pass follows, those done move in behind them
#pragma unroll
                        for (int i = 0; i < RW; ++i) {
                            int4 q0[UA];
                            unsigned short h0[UA];
#pragma unroll
                            for (int u = 0; u < UA; ++u) q0[u] = wq[i][u], h0[u] = hq[i][u];
#pragma unroll
                            for (int j = 0; j + UA < NC; ++j) wq[i][j] = wq[i][j + UA], hq[i][j] = hq[i][j + UA];
                            if constexpr (NP > 1) {
#pragma unroll
                                for (int u = 0; u < UA; ++u) wq[i][NC - UA + u] = q0[u], hq[i][NC - UA + u] = h0[u];
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < RW; ++i)
#pragma unroll
                    for (int t = 0; t < PM; ++t) {
                        const float v = warp_sum(a[i][t]);
                        if (lane == 0 && t0 + t < TT && r0 + i < M) lip[((size_t) s * TMAX + t0 + t) * LH + r0 + i] = 0.f + 1.f * (1.f / HC) * v;
                    }
            }
        }
    }

    // ---- every block's partials in L2 before any block reads them: the last block to arrive turns the counter back to 0
    if constexpr (PH == 3) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned last = nb - 1;
            if (atomicInc(cnt, last) != last) {
                unsigned n = 0;
                while (*(volatile unsigned*) cnt)
                    if (++n >> 26) __trap();   // (~20 s: a block never got its SM)
            }
        }
        if constexpr (PB > 0) {
            if (cols) ldu(PA, PA + PB);
        }
        __syncthreads();
    }

    if constexpr (H2) {
        // ---- the partials first, then the rest of up, then the residual and norm weight this lane's gated terms need
        float* lo = xs;
        float l4[NL][HC], ij[HC], rr[NS], wc = 0.f;
        const bool inj = bi == nb - 1 && sums && M >= LH;   // li's inject by the last block's last threads (they have no columns); not for the head's 256 rows
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const unsigned e = tid + j * NTH;
            if (j < NL - 1 || e < (unsigned) (TT * LR)) {
                const float* o = lip + e + (size_t) HC * (e / LR);
#pragma unroll
                for (int k = 0; k < HC; ++k) l4[j][k] = mx_ldcg(o + k * PS);
            }
        }
        if (inj) {
            const float* o = lip + (size_t) (es >> 2) * LH + LR + (es & 3);
#pragma unroll
            for (int k = 0; k < HC; ++k) ij[k] = mx_ldcg(o + k * PS);
        }
        const int cc = part % NCOL;   // the lane's column of the warp's NCOL, and its tokens: value n = NCOL t + c of the warp ends in part n % 8
        if (cols) {
            ldu(PH == 2 ? 0 : PA + PB, 4);
            const size_t o = (size_t) g * N + i0 + cc;
            wc = mx_ld1f(w + o);
#pragma unroll
            for (int h = 0; h < NS; ++h) {
                const int t = (part + 8 * h) / NCOL;
                rr[h] = 0.f;
                if (t < TT) rr[h] = mx_ld1f(res + (size_t) t * D + o);
            }
        }
        bool ok = true;
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const unsigned e = tid + j * NTH;
            if (j < NL - 1 || e < (unsigned) (TT * LR)) {
                const unsigned k = e % LR;
                lo[(e / LR) * LP + k + 4 * (k >> 5)] = mx_silu(((l4[j][0] + l4[j][1]) + l4[j][2]) + l4[j][3], ok);
            }
        }
        if (!ok) {   // (a sum that is 0, not a number or huge: this thread's values again, by the compiler's division)
#pragma unroll 1
            for (unsigned e = tid; e < (unsigned) (TT * LR); e += NTH) {
                const float* o = lip + e + (size_t) HC * (e / LR);
                const unsigned k = e % LR;
                lo[(e / LR) * LP + k + 4 * (k >> 5)] = silu(((mx_ldcg(o) + mx_ldcg(o + PS)) + mx_ldcg(o + 2 * PS)) + mx_ldcg(o + 3 * PS));
            }
        }
        if (inj) li[(size_t) (es >> 2) * LH + LR + (es & 3)] = ((ij[0] + ij[1]) + ij[2]) + ij[3];
        __syncthreads();
        if (!cols) return;

        float b[NCOL][TT];
#pragma unroll
        for (int c = 0; c < NCOL; ++c)
#pragma unroll
            for (int t = 0; t < TT; ++t) b[c][t] = 0.f;
#pragma unroll 1
        for (int u0 = 0; u0 < 2; u0 += UB) {
            const float* lv = lo + 36 * part + 16 * u0;
#pragma unroll
            for (int u = 0; u < UB; ++u)
#pragma unroll
                for (int k = 0; k < 4; ++k) {   // 4 weights of each column's row, every token's 4 values read once for them
                    float4 f[NCOL];
#pragma unroll
                    for (int c = 0; c < NCOL; ++c) f[c] = mx_dec<DC>(mx_word(wv[c][u], k));
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float4 x = *(const float4*) (lv + 16 * u + t * LP + 4 * k);
#pragma unroll
                        for (int c = 0; c < NCOL; ++c) {
                            float v = b[c][t];
                            v = fmaf(f[c].x, x.x, v);
                            v = fmaf(f[c].y, x.y, v);
                            v = fmaf(f[c].z, x.z, v);
                            v = fmaf(f[c].w, x.w, v);
                            b[c][t] = v;
                        }
                    }
                }
            if constexpr (UB == 1) {
#pragma unroll
                for (int c = 0; c < NCOL; ++c) wv[c][0] = wv[c][1];
            }
        }
        // the sums over the 8 parts, 8 values at a time: k_hcB's xor 1, 2, 4 pairs, each step keeping the half of the values that is this lane's; value n ends in part n % 8
        // (7 shuffles for 8 values instead of 24)
        const bool b0 = part & 1, b1 = part & 2, b2 = part & 4;
        float sc[NCOL], z[NS], gt[NS], tm[NS], m[NS];
#pragma unroll
        for (int c = 0; c < NCOL; ++c) sc[c] = mx_h2f(hv[c]);
#pragma unroll
        for (int h = 0; h < NS; ++h) {
            float v[8], q[4], y[2];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int n = 8 * h + e, t = n / NCOL;
                v[e] = t < TT ? __fmul_rn(sc[n % NCOL], b[n % NCOL][t < TT ? t : 0]) : 0.f;   // (rounded before it is added, as k_hcB's)
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) q[e] = (b0 ? v[2 * e + 1] : v[2 * e]) + __shfl_xor_sync(0xffffffffu, b0 ? v[2 * e] : v[2 * e + 1], 1);
#pragma unroll
            for (int e = 0; e < 2; ++e) y[e] = (b1 ? q[2 * e + 1] : q[2 * e]) + __shfl_xor_sync(0xffffffffu, b1 ? q[2 * e] : q[2 * e + 1], 2);
            z[h] = (b2 ? y[1] : y[0]) + __shfl_xor_sync(0xffffffffu, b2 ? y[0] : y[1], 4);
        }
        ok = true;
#pragma unroll
        for (int h = 0; h < NS; ++h) {
            gt[h] = mx_sigm(z[h], ok);
            tm[h] = rr[h] * rsq[min((part + 8 * h) / NCOL, TT - 1) * HC + g] * wc;
        }
        if (!ok) {
#pragma unroll
            for (int h = 0; h < NS; ++h) gt[h] = sigm(z[h]);
        }
        // the 4 streams' gated terms added in order: stream k's lanes take the sum of streams 0 .. k - 1 from the 8 lanes below
#pragma unroll
        for (int h = 0; h < NS; ++h) m[h] = fmaf(tm[h], gt[h], 0.f);
#pragma unroll
        for (int k = 1; k < HC; ++k)
#pragma unroll
            for (int h = 0; h < NS; ++h) {
                const float y = fmaf(tm[h], gt[h], __shfl_up_sync(0xffffffffu, m[h], 8));
                if (g == k) m[h] = y;
            }
        if (g == HC - 1) {
#pragma unroll
            for (int h = 0; h < NS; ++h) {
                const int t = (part + 8 * h) / NCOL;
                if (t < TT) mixed[(size_t) t * N + i0 + cc] = m[h] * (1.f / HC);
            }
        }
    }
}
}  // namespace q4e
