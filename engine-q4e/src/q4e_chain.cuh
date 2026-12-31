// q4e_chain.cuh (27 Dec 2026, 404 Engine, design/launches): a decode window in fewer, wider launches. WRITTEN ONLY: not compiled, not run.
//   k_w_joint                the cards' exchange, the combine and both halves of a hyper-connection mixer: one launch of 56 blocks, one an SM
//   k_w_dense                k_gq8's product, the rows spread evenly over the SMs, x staged in one go; PUT: its rows straight into the other card too
//   k_w_head                 the output head and its argmax: one launch, x staged once a block
//   k_w_ple_p / _n / _c      PLE's two products in one launch; its six small kernels in two
// Each is meant to give the bits of the kernels it stands for (bench: mb_chain.cu). What they have in common: every load that does not depend on another one
// goes out at once, and what must be in flight early is a plain load (no __restrict__, no __ldg) with a block barrier behind it: ptxas moves
// `ld.global.nc` loads down to their first use (k_gq8<3> loads chunk 2 after chunk 1 has come), but no plain load past a barrier. (A store that could hit the same memory is
// not enough: it moves down with them. 28 Dec, seen in k_w_joint's machine code.)
// 28 Dec, from the machine code (bench/firstuse.py): a conversion written beside its load (__half2float(d[..])) stays there, and the warp waits for the load in front of the barrier
// or the meeting that the load was meant to pass. So a scale waits as it lies in memory and becomes a float where it is used (h2f). A store that waits for its value holds back
// every load behind it in the source: loads first
#pragma once
#include "q4e_win.cuh"
#include "q4e_meet.cuh"    // grid_meet, seen, h2f
#include "q4e_moe_t.cuh"   // xp_dec
namespace q4e {
static_assert(N == 2048 && HC == 4 && LR == 256 && TMAX == 16, "q4e_chain.cuh: its shifts and shapes are for this model");
// What a block may take on a GP100: 48 KB of its SM's 64 KB of shared memory (engine/src/p5000_rows.cuh, docs/SWITCHES.md), so x of 5 tokens and little else; and at 19 or 20 warps
// 96 registers a thread: an SM is two halves of 32,768 registers given out 8 at a time, and 10 of the warps share one half (cuda_occupancy.h)
constexpr size_t BLK_SM = 48 * 1024;
// Titan Xp (GP102, 30 SMs of 128 cores, 256 KB of registers and 96 KB of shared memory each): the 56 blocks that wait for each other are all on the card with two of them an SM,
// if a thread takes no more than half of what it may take on a GP100 (ptxas: 48 registers at 19 warps)
#ifdef Q4E_TITAN
#define Q4E_BOUND2(NT) __launch_bounds__(NT, 2)
#else
#define Q4E_BOUND2(NT) __launch_bounds__(NT)
#endif

// The bits: ptxas may fuse a product with the sum it goes into, or not, and the rounding differs. Every such place is written out here as the stock kernel was compiled
// (read off results/q4e-base.sass): fmaf where it fused, __fmul_rn / __fadd_rn where it did not.
// four more terms of a dot, one after the other
__device__ __forceinline__ void fma4(float& s, const float4 f, const float4 x) {
    s = fmaf(f.x, x.x, s);
    s = fmaf(f.y, x.y, s);
    s = fmaf(f.z, x.z, s);
    s = fmaf(f.w, x.w, s);
}

// ---------------------------------------------------------------- the joint launch between two half layers
// An exchange word says for itself that it has come: the slot holds XNONE until the other card's float lands on it, its reader puts XNONE back. 4 bytes a value (k_w_xchg8: 8),
// no flag, no fence. No FADD or FFMA gives this pattern (their NaN is 0x7FFFFFFF). A new slot is set with cudaMemset(.., 0xFF, ..)
constexpr unsigned XNONE = 0xFFFFFFFFu;
constexpr int JW = 19, JRG = 14;   // warps a block; row groups a stream: JRG x HC = 56 blocks x 19 warps hold all 260 rows of di and all 2048 columns of up at once
template <int TT>
struct JointT {
    static constexpr int NP = (TT + TG - 1) / TG, TP = (TT + NP - 1) / NP;   // passes over the tokens (1 up to 5 tokens), tokens a pass
    static constexpr bool WS = TP <= 4;                                      // the norm's weights (8 KB) once in shared memory; beside 5 tokens there is no room for them
    static constexpr size_t SM = (size_t) TP * (N + N / 8) * 4;              // dynamic shared memory
    static_assert(SM + (WS ? N * 4 : 16) + (TT * HC + 2 * HC * 8) * 4 <= BLK_SM, "k_w_joint: more shared memory than a block may take");
};
// For a window of TT tokens: part (this card's partial sums) to the other card and the other's in; res += (mine + theirs) 2 sigmoid(inject); each stream's
// norm; li = di . xn / HC; mixed = mean_s xn_s sigmoid(up_s . silu(li)); the next inject into li. Grid (JRG, HC), blocks of JW * 32.
//   A (di, 260 x 8192): block (g, s) takes rows g JW .. + JW - 1 of stream s, a warp a row: k_hcA's sums.
//   B (up, 8192 x 256): block b takes columns 2 JW b .. + 2 JW - 1, two a warp, 16 lanes a column = 2 pairs of streams x the 8 parts: k_hcB's sums.
// xout: where this card's words go (the other card's memory); xin: where the other's land (this card's): one of XR slots of TMAX N words, the launch's place in the
// window's chain decides which, both cards the same. A slot starts on a 64 KiB boundary and a launch fills at most 8 tokens of it: a kernel that wrote to two such pages of the
// other card at once took 86 - 126 us instead of 13 (engine-ds4/README.md). A slot is clean when it is used again: the other card gets there only after an exchange that this
// card's kernel behind the one that emptied the slot has answered. jb: 65 words, zero at the start: [0] launches made, [32] and [64] the two meetings.
// LA: di's rows are loaded 0 before the exchange, 1 after it. LB: up's 0 before the exchange, 1 after the first meeting, 2 after the second, 3 when x is staged (they come in while
// the dots with di run). SENT: the kernel before has already put part into xout (k_w_dense<PUT>). DC: how the bytes become floats (q4e_kern.cuh s8x4d; -1: by the tokens)
// NEXT: what the launch goes on with behind its mixer (q4e_leap.cuh: the product or the router that reads mixed). Its weights are asked for at the places it picks (load<P>:
// 0 with up's rows, 1 before the second meeting, 2 behind the last loads of the mixer, 3 before the third meeting) and wait in registers; the third meeting (jb + 96, launches
// counted in jb[1]) says that mixed is whole
struct NextNone {
    static constexpr bool ON = false;
    struct Args {};
    template <int P>
    __device__ __forceinline__ void load(const Args&, int, int, int, int) {}
    template <bool, class FA, class FD>
    __device__ __forceinline__ void run(const Args&, const float*, float*, int, int, int, int, int, FA, FD) {}
};
template <int TT, int LA, int LB, bool SENT, int DC, class NEXT>
__device__ __forceinline__ void joint_run(float* res, const float* nw, float* sqp, float eps, const int8_t* diq, const __half* did, int M, float* lip, float* li,
                                          const int8_t* upq, const __half* upd, float* mixed, const float* part, float* xout, unsigned* xin, int c, unsigned* jb,
                                          const typename NEXT::Args& na) {
    constexpr int TP = JointT<TT>::TP, NT = JW * 32, KP = N + N / 8, LP = LR + LR / 8, LH = LR + HC, PS = TMAX * LH;
    constexpr int NX = TP * (N / 4), NI = (NX + NT - 1) / NT, NLO = TT * LR, NL = (NLO + NT - 1) / NT;
    constexpr bool WS = JointT<TT>::WS;
    constexpr int DA = DC < 0 ? dc_of(TP) : DC, DB = DC < 0 ? dc_of(TT) : DC;
    constexpr int NW = WS ? 1 : NI;
    static_assert(TT >= 1 && TT * 8 <= 2 * JRG * HC, "k_w_joint: at most 14 tokens");
    extern __shared__ __align__(16) float xs[];   // a pass's x (TP x KP), then silu(li) (TT x LP)
    __shared__ __align__(16) float ws[WS ? N : 4];
    __shared__ float rsq[TT * HC], prt[2][HC][8];
    __shared__ unsigned js[2];   // jb[0] and jb[1] as the launch found them (thread 0 alone needs them: no register of all threads for the launch's whole life)
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, s = blockIdx.y, NB = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned jn = jb[0], jx = NEXT::ON ? jb[1] : 0u;
    NEXT nx;

    // ---- 1. first in the queue what the exchange waits for: 256 columns of one token (8 warps a unit), that token's four streams of the residual and their gates
    const int grp = tid >> 8, u = grp * NB + b, ut = u >> 3, col = (u & 7) * 256 + (tid & 255);
    const bool cmb = grp < 2 && u < TT * 8;
    float r0[HC], ga[HC], mine = 0.f;
#pragma unroll
    for (int g = 0; g < HC; ++g) r0[g] = 0.f, ga[g] = 0.f;
    if (cmb) {
        mine = part[ut * N + col];
#pragma unroll
        for (int g = 0; g < HC; ++g) r0[g] = res[(size_t) ut * D + g * N + col], ga[g] = li[ut * LH + LR + g];
    }
    const int pq = w * NB + b;   // !SENT: my partial sums to the other card, 32 neighbouring words a warp (one 128-byte packet)
    float ps = 0.f;
    if (!SENT && pq < TT * (N / 32)) ps = part[32 * pq + lane];
    float4 nv[NW];   // the norm's weights: 512 threads load them for the block (WS), or every thread those of its own values of x
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int e = tid + j * NT;
        nv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (e < (WS ? N / 4 : NX)) nv[j] = ((const float4*) (nw + s * N))[e & 511];
    }
    // a row of di (this stream's 2048 columns), a warp
    const int r = blockIdx.x * JW + w, rr = min(r, M - 1);
    int4 wa[4];
    uint32_t sa[4];
    auto lda = [&] {
        const int4* p = (const int4*) (diq + (size_t) rr * D + s * N) + lane;
        const unsigned short* h = (const unsigned short*) did + (size_t) rr * (D >> 5) + s * (N >> 5) + (lane >> 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) wa[j] = p[32 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) sa[j] = h[16 * j];
    };
    // two columns of up a warp: lane = column (16) | pair of streams (8) | part (0..7)
    const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, ic = b * (2 * JW) + 2 * w + cl, i = min(ic, N - 1);
    int4 wb[2][2];
    uint32_t sb[2];
    auto ldb = [&] {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const size_t row = (size_t) (2 * pr + g) * N + i;
            const int4* p = (const int4*) (upq + row * LR) + 2 * pt;
            wb[g][0] = p[0], wb[g][1] = p[1], sb[g] = ((const unsigned short*) upd)[row * (LR >> 5) + pt];
        }
    };
    if (LA == 0) lda();
    if (LB == 0) ldb();
    if (!SENT && pq < TT * (N / 32)) xout[32 * pq + lane] = ps;   // (behind the loads: this store waits for its value)

    // ---- 2. the exchange and the combine: k_w_xchg8's and k_w_combine's sums
    if (cmb) {
#pragma unroll
        for (int g = 0; g < HC; ++g) ga[g] = sigm(ga[g]);
        volatile unsigned* px = xin + ut * N + col;
        unsigned v = *px;
        if (v == XNONE) {
            const long long t0 = clock64();
            while ((v = *px) == XNONE)
                if (clock64() - t0 > 30000000000LL) __trap();
        }
        *px = XNONE;
        const float theirs = __uint_as_float(v), full = c == 0 ? mine + theirs : theirs + mine;
        float z[HC];
#pragma unroll
        for (int g = 0; g < HC; ++g) {
            r0[g] = fmaf(full * 2.f, ga[g], r0[g]);
            res[(size_t) ut * D + g * N + col] = r0[g];
            z[g] = __fmul_rn(r0[g], r0[g]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int g = 0; g < HC; ++g) z[g] = __fadd_rn(z[g], __shfl_xor_sync(0xffffffffu, z[g], o));
        if (lane == 0)
#pragma unroll
            for (int g = 0; g < HC; ++g) prt[grp][g][w & 7] = z[g];
    }
    if (LA == 1) lda();
    if constexpr (WS)
        if (tid < N / 4) ((float4*) ws)[tid] = nv[0];
    if (tid == 0) js[0] = jn, js[1] = jx;
    __syncthreads();
    if (cmb && (w & 7) < HC) {   // block_sum's last step, a warp a stream
        float v[1] = {lane < 8 ? prt[grp][w & 7][lane] : 0.f};
        v[0] = warp_sum(v[0]);
        float* q = sqp + ut * 32 + (w & 7) * 8 + (u & 7);
        if (lane == 0) *q = v[0];
        seen(lane == 0, v, [&](int) { return q; });
    }
    seen(cmb, r0, [&](int g) { return res + (size_t) ut * D + g * N + col; });
    grid_meet(jb + 32, (js[0] + 1u) * (unsigned) NB);

    // ---- 3. x of this block's stream, then its rows of di
    float4 rv[NI];
    auto ldr = [&](int p0) {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, t = p0 + (e >> 9);
            if (e < NX && t < TT) rv[j] = __ldcg((const float4*) (res + (size_t) t * D + s * N) + (e & 511));
        }
    };
    ldr(0);
    if (LB == 1) ldb();
    if (tid < TT * HC) {   // every stream's (B takes all four)
        const float* p = sqp + (tid / HC) * 32 + (tid % HC) * 8;
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += __ldcg(p + k);
        rsq[tid] = rsqrtf(a / N + eps);
    }
    static_assert(JointT<TT>::NP <= 2, "k_w_joint: at most two passes");
    float lw[2][TP], lq[TT];   // what this warp has put into lip in the last two passes, by token
#pragma unroll
    for (int t = 0; t < TP; ++t) lw[0][t] = lw[1][t] = 0.f;
#pragma unroll 1
    for (int p0 = 0; p0 < TT; p0 += TP) {
        __syncthreads();   // rsq, ws; the pass before has read its x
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
        if (p0 + TP < TT) ldr(p0 + TP);   // (its registers are free: on its way during this pass's dots)
        if (LB == 3 && p0 == 0) ldb();   // in front of the barrier: behind it ptxas put these loads 57 to 91 % of the way down the dots
        if (p0 == 0) nx.template load<0>(na, b, w, lane, NB);
        __syncthreads();
        float a[TP];
#pragma unroll
        for (int t = 0; t < TP; ++t) a[t] = 0.f;
        const float* xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4[4] = {(uint32_t) wa[j].x, (uint32_t) wa[j].y, (uint32_t) wa[j].z, (uint32_t) wa[j].w};
            const float sf = h2f(sa[j]);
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
        for (int o = 16; o; o >>= 1)   // the tokens' warp sums side by side
#pragma unroll
            for (int t = 0; t < TP; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
#pragma unroll
        for (int t = 0; t < TP; ++t) lw[0][t] = lw[1][t], lw[1][t] = 0.f + 1.f * (1.f / HC) * a[t];
        if (lane == 0 && r < M)
#pragma unroll
            for (int t = 0; t < TP; ++t)
                if (p0 + t < TT) lip[s * PS + (p0 + t) * LH + r] = lw[1][t];
    }
    nx.template load<1>(na, b, w, lane, NB);
#pragma unroll
    for (int t = 0; t < TT; ++t) lq[t] = JointT<TT>::NP == 1 ? lw[1][t % TP] : lw[t / TP][t % TP];
    seen(lane == 0 && r < M, lq, [&](int t) { return lip + s * PS + t * LH + r; });
    grid_meet(jb + 64, (js[0] + 1u) * (unsigned) NB);
    if (LB == 2) ldb();

    // ---- 4. silu(li), then this block's columns of up
    float l4[NL][HC];
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int e = tid + j * NT;
        if (e < NLO) {
            const float* p = lip + (e >> 8) * LH + (e & 255);
#pragma unroll
            for (int k = 0; k < HC; ++k) l4[j][k] = __ldcg(p + k * PS);
        }
    }
    if (b == 0) {
        if (tid < TT * HC) {   // the inject for the next combine, as k_hcB's block 0 leaves it
            const int o = (tid / HC) * LH + LR + tid % HC;
            const float* p = lip + o;
            li[o] = ((__ldcg(p) + __ldcg(p + PS)) + __ldcg(p + 2 * PS)) + __ldcg(p + 3 * PS);
        }
        if (tid == 0) jb[0] = js[0] + 1u;   // (every block has read it: two meetings ago)
        if constexpr (NEXT::ON)
            if (tid == 0) jb[1] = js[1] + 1u;
    }
    float* lo = xs;
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int e = tid + j * NT, k = e & 255;
        if (e < NLO) lo[(e >> 8) * LP + k + 4 * (k >> 5)] = silu(((l4[j][0] + l4[j][1]) + l4[j][2]) + l4[j][3]);
    }
    // what the last sum needs of the residual: on its way during the dots (asked for here, not with li: ptxas put it on the stack, and the store to the stack waited for it)
    const int st = 2 * pr + (pt & 1);   // the stream whose sum this lane ends up with
    float rn[TT], wc = 0.f;
#pragma unroll
    for (int t = 0; t < TT; ++t) rn[t] = 0.f;
    if (pt < 2) {
        wc = nw[st * N + i];
#pragma unroll
        for (int t = 0; t < TT; ++t) rn[t] = __ldcg(res + (size_t) t * D + st * N + i);
    }
    __syncthreads();
    if constexpr (NEXT::ON) {   // (behind the barrier: all that this block needs before the rows has been asked for)
        nx.template load<2>(na, b, w, lane, NB);
        __syncwarp();
    }
    float p[2][TT];
    const float* lv = lo + 36 * pt;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t q8[8] = {(uint32_t) wb[g][0].x, (uint32_t) wb[g][0].y, (uint32_t) wb[g][0].z, (uint32_t) wb[g][0].w,
                                (uint32_t) wb[g][1].x, (uint32_t) wb[g][1].y, (uint32_t) wb[g][1].z, (uint32_t) wb[g][1].w};
        const float sf = h2f(sb[g]);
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
    // the 8 parts' sums as k_hcB adds them (1, 2, 4 lanes apart); the first step leaves the pair's stream g in the lanes with bit 0 = g
    const bool b0 = pt & 1;
    float m[TT], tm[TT], gt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(b0 ? p[1][t] : p[0][t], __shfl_xor_sync(0xffffffffu, b0 ? p[0][t] : p[1][t], 1));
#pragma unroll
    for (int o = 2; o < 8; o <<= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) m[t] = __fadd_rn(m[t], __shfl_xor_sync(0xffffffffu, m[t], o));
    // k_hcB: m = fma(res rsq w, gate, m) over s = 0 .. 3: stream s sits in lane 0, 1, 8, 9 of the column's 16 and takes the sum so far from the one before
#pragma unroll
    for (int t = 0; t < TT; ++t) tm[t] = rn[t] * rsq[t * HC + st] * wc, gt[t] = sigm(m[t]), m[t] = fmaf(tm[t], gt[t], 0.f);
#pragma unroll
    for (int g = 1; g < HC; ++g)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float y = fmaf(tm[t], gt[t], __shfl_up_sync(0xffffffffu, m[t], g == 2 ? 7 : 1));
            if (st == g) m[t] = y;
        }
    const bool own = pr == 1 && pt == 1 && ic < N;
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = m[t] * (1.f / HC);
    if (own)
#pragma unroll
        for (int t = 0; t < TT; ++t) mixed[t * N + ic] = m[t];
    if constexpr (NEXT::ON) {
        nx.template load<3>(na, b, w, lane, NB);
        seen(own, m, [&](int t) { return mixed + t * N + ic; });
        grid_meet(jb + 96, (js[1] + 1u) * (unsigned) NB);
        nx.template run<false>(na, mixed, xs, b, w, lane, tid, NB, [] {}, [] {});
    }
}
template <int TT, int LA = 0, int LB = 3, bool SENT = false, int DC = -1>
__global__ void Q4E_BOUND2(JW * 32) k_w_joint(float* res, const float* nw, float* sqp, float eps, const int8_t* diq, const __half* did, int M, float* lip, float* li,
                                                     const int8_t* upq, const __half* upd, float* mixed, const float* part, float* xout, unsigned* xin, int c, unsigned* jb) {
    joint_run<TT, LA, LB, SENT, DC, NextNone>(res, nw, sqp, eps, diq, did, M, lip, li, upq, upd, mixed, part, xout, xin, c, jb, NextNone::Args{});
}

// ---------------------------------------------------------------- the dense products (2048 columns)
// k_gq8's sums (scale 1, no gate, y not added to) with a block an SM and the rows spread evenly: 56 x 19 warps x 2 rows = 2128 rows a turn, so the GDN's and the attention's
// output matrices (2048 rows) are one turn and the GDN's input (6176) 2.9. k_gq8 at 3 tokens: 1792 warps of one row, so 256 of the 2048 rows wait for a second turn. The
// first turn's rows are loaded before x is staged; an x value read from shared memory serves two rows (one row a warp needs 128 bytes a clock for half the FFMA rate).
// Blocks (row groups, token groups). PUT (one turn only, M <= gridDim.x WPB RPW): the rows also into xout, the other card's slot for k_w_joint<SENT>
// DC: how the bytes become floats (q4e_kern.cuh s8x4d). BH: the first rows are asked for behind the barrier (the input's way in is free then), not before it
template <int TT, int WPB = 19, int RPW = 2, bool PUT = false, int DC = dc_of(TT), bool BH = false>
__global__ void __launch_bounds__(WPB * 32) k_w_dense(const int8_t* q, const __half* d, const float* X, int ldx, float* Y, int ldy, int M, float* xout) {
    constexpr int KP = N + N / 8, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT, RB = WPB * RPW;
    static_assert(!PUT || TT * WPB * RPW <= WPB * 32, "k_w_dense: a thread a word out");
    static_assert((size_t) (TT * KP + (PUT ? TT * RB : 1)) * 4 <= BLK_SM, "k_w_dense: more shared memory than a block may take (at most 5 tokens)");
    extern __shared__ __align__(16) float xs[];
    __shared__ float ys[PUT ? TT * WPB * RPW : 1];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    X += (size_t) blockIdx.y * TT * ldx, Y += (size_t) blockIdx.y * TT * ldy;
    float4 v[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = tid + j * NT;
        if (e < NX) v[j] = ((const float4*) (X + (size_t) (e >> 9) * ldx))[e & 511];
    }
    int4 wq[RPW][4];
    uint32_t sc[RPW][4];
    auto ldw = [&](int r0) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(r0 + i, M - 1);
            const int4* p = (const int4*) (q + (size_t) r * N) + lane;
            const unsigned short* h = (const unsigned short*) d + (size_t) r * (N >> 5) + (lane >> 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) wq[i][j] = p[32 * j], sc[i][j] = h[16 * j];
        }
    };
    const int r1 = (blockIdx.x * WPB + w) * RPW;
    if (!BH) ldw(r1);
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = tid + j * NT, c4 = e & 511;
        if (e < NX) *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = v[j];
    }
    __syncthreads();
    const float* xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
    for (int r0 = r1; r0 < M; r0 += gridDim.x * RB) {
        if (BH || r0 != r1) ldw(r0);
        float a[RPW][TT];
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc[RPW][TT], sf[RPW];
#pragma unroll
            for (int i = 0; i < RPW; ++i) sf[i] = h2f(sc[i][j]);
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 f[RPW];
#pragma unroll
                for (int i = 0; i < RPW; ++i) f[i] = s8x4d<DC>((uint32_t) (k == 0 ? wq[i][j].x : k == 1 ? wq[i][j].y : k == 2 ? wq[i][j].z : wq[i][j].w));
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (xb + 576 * j + t * KP + 4 * k);
#pragma unroll
                    for (int i = 0; i < RPW; ++i) fma4(acc[i][t], f[i], x4);
                }
            }
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf[i], acc[i][t], a[i][t]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] += __shfl_xor_sync(0xffffffffu, a[i][t], o);
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < RPW; ++i)
                if (r0 + i < M)
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float y = 0.f + a[i][t];
                        Y[(size_t) t * ldy + r0 + i] = y;
                        if constexpr (PUT) ys[t * RB + w * RPW + i] = y;
                    }
    }
    if constexpr (PUT) {   // side by side, so a warp's words are one or two packets on the bus
        __syncthreads();
        if (tid < TT * RB) {
            const int r = blockIdx.x * RB + tid % RB;
            if (r < M) xout[(tid / RB) * N + r] = ys[tid];
        }
    }
}

// ---------------------------------------------------------------- the output head (Q6_K, 2048 columns) and its argmax
// k_bk<T_Q6_K, 4, TT>'s sums and k_w_argmax's answer. k_bk runs 970 blocks of 128 rows, each staging x again in 4 pieces of 2 TT loads one after another and stopping its 8 warps
// at 8 barriers; here a block an SM stages x once (stage68's order: the 8 lanes of a row read 8 different sets of 4 banks, the 4 rows of a warp share the reads) and its warps
// take 4 rows after 4 rows on their own. A quarter's bytes become floats a word at a time (k_bk keeps 64 of them), so 20 warps an SM fit.
// Blocks (row groups, token groups): TT <= 5 tokens a group (x: 8.5 KB a token). best: a key a token, done: one count, all 0 at the start and left 0
// DC: Q6_K's values by 0 u8x4v32, 1 xp_dec (f16 subnormals), 2 an I2F each (q4e_kern.cuh q6x4). The powers of two they carry are in d's factor: the same bits
// ROLL (28 Dec): a chunk's words are asked for while the chunk before is used up, so a warp does not wait for the memory once a chunk (28 rows x 4 chunks a warp). The matrix is
// 209 MB a card: 0.35 ms at the memory's rate, whatever the window; __syncwarp() makes no instruction, it keeps ptxas from moving the loads down (as in q4e_moe_t.cuh)
struct HeadCk {   // a lane's share of a chunk of 512 columns: 32 values of low and high bits, its half's scales, d
    uint4 l[2], h[2];
    uint2 sv;
    uint32_t d;
    template <int P>
    __device__ __forceinline__ void load(const uint8_t* br, int n2, int o) {   // P 0, 1: the first, the last 16 values' words, 2: the scales
        if (P < 2) l[P & 1] = *(const uint4*) (br + 64 * n2 + 32 * o + 16 * P), h[P & 1] = *(const uint4*) (br + 128 + 32 * n2 + 16 * P);
        else sv = *(const uint2*) (br + 192 + 8 * n2), d = *(const unsigned short*) (br + 208);
    }
};
// rows 4 g .. 4 g + 3 of a warp (8 lanes each) for g = g0, g0 + step, ...: each(r, a): the lane's row and its lanes' sums, every token's, on every lane
struct HeadAll { __device__ __forceinline__ int operator()(int i) const { return i; } };   // row(i): the i-th of the M rows (q4e_head.cuh: those of a list)
template <int TT, int DC, bool ROLL, class F, class R = HeadAll>
__device__ __forceinline__ void head_rows(const uint8_t* W, const float* xs, int M, int g0, int step, int lane, F each, R row = {}) {
    constexpr int KP = (N / 64) * 68, RBY = (N / 256) * Q6K_SB;
    const int rs = lane >> 3, sb = (lane >> 2) & 1, qq = lane & 3, n2 = qq >> 1, o = qq & 1, sh0 = 2 * o, sh1 = 2 * o + 4;
    if (4 * g0 >= M) return;
    auto at = [&](int g) { return W + (size_t) row(min(4 * g + rs, M - 1)) * RBY + sb * Q6K_SB; };
    const uint8_t* br = at(g0);
    HeadCk c;
    if (ROLL) c.load<0>(br, n2, o), c.load<1>(br, n2, o), c.load<2>(br, n2, o);
#pragma unroll 1
    for (int g = g0;;) {
        const int gn = g + step;
        const bool go = 4 * gn < M;
        const uint8_t* bn = at(gn);
        const float* xq = xs + 68 * (4 * sb + qq);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
        for (int cc = 0; cc < N / 512; ++cc, xq += 68 * 8) {
            const uint8_t* nx = cc < N / 512 - 1 ? br + 2 * Q6K_SB : bn;
            const bool more = cc < N / 512 - 1 || go;
            if (!ROLL) c.load<0>(br, n2, o), c.load<1>(br, n2, o), c.load<2>(br, n2, o);
            float s0[TT], s1[TT], p0[TT], p1[TT];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // the first 16 values of each 32 (one scale), then the last 16
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (h) p0[t] = s0[t], p1[t] = s1[t];
                    s0[t] = s1[t] = 0.f;
                }
                const uint32_t wl[4] = {c.l[h].x, c.l[h].y, c.l[h].z, c.l[h].w}, wh[4] = {c.h[h].x, c.h[h].y, c.h[h].z, c.h[h].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 f0, f1;
                    if constexpr (DC == 2) q6x4(wl[k], wh[k], 6 - sh0, 2 - sh0, f0, f1);
                    else if constexpr (DC == 1) xp_dec<T_Q6_KX, false>(wl[k], wh[k], sh0, f0, f1);
                    else f0 = u8x4v32((wl[k] & 0x0F0F0F0Fu) | (((wh[k] >> sh0) & 0x03030303u) << 4)), f1 = u8x4v32(((wl[k] >> 4) & 0x0F0F0F0Fu) | (((wh[k] >> sh1) & 0x03030303u) << 4));
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        fma4(s0[t], f0, *(const float4*) (xq + t * KP + 16 * h + 4 * k));
                        fma4(s1[t], f1, *(const float4*) (xq + t * KP + 32 + 16 * h + 4 * k));
                    }
                }
                if (ROLL) {
                    if (more) {
                        if (h == 0) c.load<0>(nx, n2, o);
                        else c.load<1>(nx, n2, o);
                    }
                    __syncwarp();
                }
            }
            const float dh = h2f(c.d) * (DC == 2 ? 0.25f : DC == 1 ? XP_24 : HCV);
            const float c0 = (int8_t) (c.sv.x >> (16 * o)), c1 = (int8_t) (c.sv.x >> (16 * o + 8)), c2 = (int8_t) (c.sv.y >> (16 * o)), c3 = (int8_t) (c.sv.y >> (16 * o + 8));
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = fmaf(dh, fmaf(c3, s1[t], fmaf(c2, p1[t], fmaf(c0, p0[t], __fmul_rn(c1, s0[t])))), a[t]);
            if (ROLL) {
                if (more) c.load<2>(nx, n2, o);
                __syncwarp();
            }
            br = nx;
        }
#pragma unroll
        for (int f = 1; f < 8; f <<= 1)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], f);
        each(4 * g + rs, a);
        if (!go) break;
        g = gn;
    }
}
template <int TT, int WPB = 20, int DC = 2, bool ROLL = true>
__global__ void __launch_bounds__(WPB * 32) k_w_head(const uint8_t* W, const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int M, int base,
                                                     float* __restrict__ out, unsigned long long* best, unsigned* done) {
    constexpr int KP = (N / 64) * 68, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    static_assert((size_t) (TT * KP + WPB * TT * 2 + 1) * 4 <= BLK_SM, "k_w_head: more shared memory than a block may take (at most 5 tokens)");
    extern __shared__ __align__(16) float xs[];
    __shared__ float mv[WPB][TT];
    __shared__ int mi[WPB][TT];
    __shared__ bool last;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t0 = blockIdx.y * TT;
    X += (size_t) t0 * ldx, Y += (size_t) t0 * ldy;
    {
        float4 v[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT;
            if (e < NX) v[j] = ((const float4*) (X + (size_t) (e >> 9) * ldx))[e & 511];
        }
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;   // values 4 c4 ..: superblock c4 >> 6, chunk of 64 (c4 >> 4) & 3, half (c4 >> 3) & 1
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 68 * (4 * (c4 >> 6) + 2 * ((c4 >> 5) & 1) + ((c4 >> 3) & 1)) + 32 * ((c4 >> 4) & 1) + 4 * (c4 & 7)) = v[j];
        }
    }
    __syncthreads();
    float bv[TT];
    int bi[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) bv[t] = -INFINITY, bi[t] = 0;
    head_rows<TT, DC, ROLL>(W, xs, M, blockIdx.x * WPB + w, gridDim.x * WPB, lane, [&](int r, const float (&a)[TT]) {
        if ((lane & 7) == 0 && r < M)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                Y[(size_t) t * ldy + r] = a[t];
                if (a[t] > bv[t]) bv[t] = a[t], bi[t] = r;   // (rows only grow: the first of equals, as k_w_argmax)
            }
    });
#pragma unroll
    for (int f = 16; f >= 8; f >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv[t], f);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi[t], f);
            if (v2 > bv[t] || (v2 == bv[t] && i2 < bi[t])) bv[t] = v2, bi[t] = i2;
        }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < TT; ++t) mv[w][t] = bv[t], mi[w][t] = bi[t];
    __syncthreads();
    if (tid < TT) {   // the block's best as a key that orders as (value, then the lower row)
        float v = mv[0][tid];
        int ix = mi[0][tid];
        for (int k = 1; k < WPB; ++k)
            if (mv[k][tid] > v || (mv[k][tid] == v && mi[k][tid] < ix)) v = mv[k][tid], ix = mi[k][tid];
        const unsigned f = __float_as_uint(v + 0.f), key = f >> 31 ? ~f : f | 0x80000000u;
        atomicMax(best + t0 + tid, ((unsigned long long) key << 32) | (unsigned long long) (0xFFFFFFFFu - (unsigned) ix));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < TT * (int) gridDim.y) {
        const unsigned long long k = __ldcg(best + tid);
        const unsigned key = (unsigned) (k >> 32), f = key >> 31 ? key & 0x7FFFFFFFu : ~key;
        out[2 * tid] = __uint_as_float(f);
        out[2 * tid + 1] = __int_as_float(base + (int) (0xFFFFFFFFu - (unsigned) k));
        best[tid] = 0ull;
    }
    if (tid == 0) *done = 0u;
}

// ---------------------------------------------------------------- PLE (one layer)
// k_bbf16's sums for PLE's key (MK rows) and value (MV rows) in one launch: a block an SM, x (TT tokens' PLE rows) staged once instead of 4 pieces a block in 2 waves.
// Blocks (row groups, token groups of TT <= 5)
template <int TT, int WPB = 19>
__global__ void __launch_bounds__(WPB * 32) k_w_ple_p(const uint16_t* __restrict__ WK, const uint16_t* __restrict__ WV, const float* __restrict__ X, float* __restrict__ PK,
                                                      int MK, float* __restrict__ PV, int MV) {
    constexpr int KP = N + N / 8, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    static_assert((size_t) TT * KP * 4 <= BLK_SM, "k_w_ple_p: more shared memory than a block may take (at most 5 tokens)");
    extern __shared__ __align__(16) float xs[];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    X += (size_t) blockIdx.y * TT * N, PK += (size_t) blockIdx.y * TT * D, PV += (size_t) blockIdx.y * TT * N;
    {
        float4 v[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j)
            if (tid + j * NT < NX) v[j] = ((const float4*) X)[tid + j * NT];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = v[j];
        }
    }
    __syncthreads();
    const float* xb = xs + 4 * lane + 4 * (lane >> 3);
#pragma unroll 1
    for (int r = blockIdx.x * WPB + w; r < MK + MV; r += gridDim.x * WPB) {
        const bool key = r < MK;
        const uint2* p = (const uint2*) (key ? WK + (size_t) r * N : WV + (size_t) (r - MK) * N) + lane;
        uint2 q[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int u = 0; u < 4; ++u) q[c][u] = __ldg(p + 128 * c + 32 * u);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 wv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
                wv[u] = make_float4(__uint_as_float(q[c][u].x << 16), __uint_as_float(q[c][u].x & 0xFFFF0000u), __uint_as_float(q[c][u].y << 16),
                                    __uint_as_float(q[c][u].y & 0xFFFF0000u));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float4 x0 = *(const float4*) (xb + t * KP + 576 * c + 144 * u);
                    s = __fadd_rn(s, fmaf(wv[u].w, x0.w, fmaf(wv[u].z, x0.z, fmaf(wv[u].x, x0.x, __fmul_rn(wv[u].y, x0.y)))));
                }
                a[t] += s;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (key) PK[(size_t) t * D + r] = a[t];
                else PV[(size_t) t * N + r - MK] = a[t];
            }
    }
}
// k_w_rms (key), k_w_rms (residual), k_w_ple_gate, k_w_rms (gated) for stream blockIdx.x of token blockIdx.y: blocks (HC, T) of 256, every input loaded at once
__global__ void __launch_bounds__(256) k_w_ple_n(const float* __restrict__ pk, const float* __restrict__ res, const float* __restrict__ pv, const float* __restrict__ nk,
                                                 const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ pg, float* __restrict__ pgn, float eps) {
    const int th = threadIdx.x, wo = blockIdx.x * N + th;
    const size_t o = (size_t) blockIdx.y * D + wo, ov = (size_t) blockIdx.y * N + th;
    float k[8], q[8], v[8], wk[8], wq[8], wc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        k[i] = pk[o + 256 * i], q[i] = res[o + 256 * i], v[i] = pv[ov + 256 * i], wk[i] = nk[wo + 256 * i], wq[i] = nq[wo + 256 * i], wc[i] = nc[wo + 256 * i];
    float a = 0.f, z = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaf(k[i], k[i], a);
    a = block_sum(a);
    const float rk = rsqrtf(a / N + eps);
    a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaf(q[i], q[i], a);
    a = block_sum(a);
    const float rq = rsqrtf(a / N + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float kn = k[i] * rk * wk[i], qn = q[i] * rq * wq[i];
        z = fmaf(kn, qn, z);
    }
    z = block_sum(z) * rsqrtf((float) N);
    const float mag = sqrtf(fmaxf(fabsf(z), 1e-6f));
    const float g = sigm(z > 0.f ? mag : (z < 0.f ? -mag : 0.f));
    a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __fmul_rn(v[i], g);
        a = fmaf(v[i], v[i], a);
    }
    a = block_sum(a);
    const float rc = rsqrtf(a / N + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) pg[o + 256 * i] = v[i], pgn[o + 256 * i] = v[i] * rc * wc[i];
}
// k_w_ple_conv (one conversation) and k_w_part: blocks D / 256 of 256, a channel a thread, all its loads at once
template <int TT>
__global__ void __launch_bounds__(256) k_w_ple_c(const float* __restrict__ xn, const float* __restrict__ w, float* __restrict__ hist, const float* __restrict__ gated,
                                                 float* __restrict__ res, float* __restrict__ sqp, float* __restrict__ snap, const int* __restrict__ psnap) {
    const bool sn = psnap[0];
    const int c = blockIdx.x * 256 + threadIdx.x;
    const float4 w4 = ((const float4*) w)[c];
    float h[9], x[TT], g[TT], r[TT];
#pragma unroll
    for (int k = 0; k < 9; ++k) h[k] = hist[k * D + c];
#pragma unroll
    for (int t = 0; t < TT; ++t) x[t] = xn[(size_t) t * D + c], g[t] = gated[(size_t) t * D + c], r[t] = res[(size_t) t * D + c];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float o = fmaf(w4.w, x[t], fmaf(w4.z, h[2], fmaf(w4.x, h[8], __fmul_rn(w4.y, h[5]))));
#pragma unroll
        for (int k = 8; k > 0; --k) h[k] = h[k - 1];
        h[0] = x[t];
        r[t] += g[t] + silu(o);
        res[(size_t) t * D + c] = r[t];
        if (sn && t < TT - 1)
#pragma unroll
            for (int k = 0; k < 9; ++k) snap[(size_t) t * 9 * D + k * D + c] = h[k];
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) hist[k * D + c] = h[k];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float s = block_sum(__fmul_rn(r[t], r[t]));
        if (threadIdx.x == 0) sqp[t * 32 + blockIdx.x] = s;
    }
}
}  // namespace q4e
