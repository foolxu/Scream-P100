// q4e_leap.cuh (28 Dec 2026, 404 Engine): the next step's weights are in registers before its input is ready.
// A P100 has 14.3 MB of registers, 3.5 times its L2, and a decode window leaves its memory idle about two thirds of the time: the steps that wait (the exchange, the mixers,
// the recurrence, the router) read little, the products behind them read much and start with a launch, their code and the way of the first weights from the memory (2 to 5 us).
// Here such a pair is one launch of a block an SM: while the first step runs, warps ask for the second step's rows; when its input is whole (all blocks meet), they go on at once.
//   k_w_joint_x<.., NextDense>   the joint launch (q4e_chain.cuh), then the GDN's or the attention's input matrix (windows of 1 to 8 rows, as all here)
//   k_w_joint_x<.., NextRoute>   the joint launch, then the router, the shared expert's gate | up and the picks
//   k_w_gdn_out                  the recurrence on 32 SMs (q4e_gdnstate.cuh), its output matrix waiting on all 56; PUT: its rows straight into the other card too
//   k_w_att_out                  the attention's parts added up, then its output matrix, the same way
//   k_moe_x                      the experts' gate | up and their down (q4e_moe_t.cuh): a warp with no gate | up row left asks for its first pair of down rows at once
// Each is meant to give the bits of the launches it stands for. (WRITTEN AND COMPILED ONLY: not run on a card)
#pragma once
#include "q4e_chain.cuh"
#include "q4e_exchange.cuh"
#include "q4e_gdnstate.cuh"
namespace q4e {
// a word that others wait for holds XNONE (q4e_chain.cuh) until its value lands on it: has it come?
__device__ __forceinline__ bool come(unsigned u) { return u != XNONE; }
__device__ __forceinline__ bool come(const uint4& u) { return u.x != XNONE && u.y != XNONE && u.z != XNONE && u.w != XNONE; }
__device__ __forceinline__ float4 as_f4(const uint4& u) { return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
constexpr unsigned FLOW_TRIES = 1u << 25;   // half a minute: a block is missing or the other card has stopped
constexpr int LEAP_T = 8;                   // the largest window these launches take
// Windows of 6 to 8 tokens: x of a token takes 9.2 KB of the 48 KB a block may have, so the tokens go in two passes of TP (3 or 4) over the same weights in registers.
// a pass's x: tokens p0 .. p0 + TP - 1 of x (rows of N floats), 4 floats of padding after 32 (token stride KP), by the block's NT threads. fetch: from the L2 into registers (what other
// SMs have just written: past the L1); put: into shared memory (every reader of the pass before is done: a barrier in front, one behind).
// FL (q4e_flow.cuh): a word that has not come yet holds XNONE: wait() asks again until all of this thread's are there
template <int TT, int TP, int NT>
struct LeapX {
    static constexpr int KP = N + N / 8, NX = TP * (N / 4), NI = (NX + NT - 1) / NT;
    float4 v[NI];
    template <bool FL>
    __device__ __forceinline__ void fetch(const float* x, int tid, int p0) {
        const float4* p = (const float4*) (x + (size_t) p0 * N) + tid;
        const int n = min(NX, (TT - p0) * (N / 4));
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            if (FL) v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tid + j * NT < n) v[j] = FL ? __ldcv(p + j * NT) : __ldcg(p + j * NT);
        }
    }
    __device__ __forceinline__ void wait(const float* x, int tid, int p0) {
#pragma unroll 1
        for (unsigned n = 0;; ++n) {
            bool ok = true;
#pragma unroll
            for (int j = 0; j < NI; ++j)
                ok = ok && __float_as_uint(v[j].x) != XNONE && __float_as_uint(v[j].y) != XNONE && __float_as_uint(v[j].z) != XNONE && __float_as_uint(v[j].w) != XNONE;
            if (ok) break;
            if (n == FLOW_TRIES) __trap();
            fetch<true>(x, tid, p0);
        }
    }
    __device__ __forceinline__ void put(float* xs, int tid) const {   // (a pass with fewer tokens: the rest gets what was there)
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = v[j];
        }
    }
};
// RPW rows of a Q8_0 matrix of 2048 columns in a warp's registers, and their dots with TT tokens: k_gq8's sums (as k_w_dense makes them). Plain loads: they go out where they
// stand if a barrier is behind them. The scales wait as they lie in memory (h2f). PS: a row's 64 scales in one register a lane (128 bytes, 4 a lane) instead of the lane's own four in four:
// a shuffle and a shift more a chunk of a row, 6 registers less for a pair of rows
template <int TT, int RPW, int DC, bool PS = false>
struct LeapRows {
    int4 wq[RPW][4];
    uint32_t sc[RPW][PS ? 1 : 4];
    // row I of the RPW that begin with row r (step: rows from one to the next)
    template <int I>
    __device__ __forceinline__ void words(const int8_t* q, int r, int lane, int step = 1) {
        const int4* p = (const int4*) (q + (size_t) r * N) + lane + I * step * (N / 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) wq[I][j] = p[32 * j];
    }
    // rows I and I + 1 chunk by chunk: a warp waits for its loads by their count, in the order they went out
    template <int I>
    __device__ __forceinline__ void both(const int8_t* q, int r, int lane, int step = 1) {
        const int4* p = (const int4*) (q + (size_t) r * N) + lane + I * step * (N / 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) wq[I][j] = p[32 * j], wq[I + 1][j] = p[32 * j + step * (N / 16)];
    }
    template <int I>
    __device__ __forceinline__ void scales(const __half* d, int r, int lane, int step = 1) {
        if constexpr (PS) {
            sc[I][0] = ((const uint32_t*) d)[(size_t) r * (N >> 6) + lane + I * step * (N >> 6)];
            return;
        }
        const unsigned short* h = (const unsigned short*) d + (size_t) r * (N >> 5) + (lane >> 1) + I * step * (N >> 5);
#pragma unroll
        for (int j = 0; j < (PS ? 1 : 4); ++j) sc[I][j] = h[16 * j];
    }
    __device__ __forceinline__ float scale(int i, int j, int lane) const {   // row i's for this lane's 16 columns of chunk j
        return h2f(PS ? __shfl_sync(0xffffffffu, sc[i][0], 8 * j + (lane >> 2)) >> ((lane & 2) << 3) : sc[i][PS ? 0 : j]);
    }
    // rows I0, I0 + 1 against the tokens in xs: this lane's part of the sums. free(j): chunk j's words are not needed any more
    template <int I0, class F>
    __device__ __forceinline__ void dots(const float* xs, int lane, float (&a)[2][TT], F free) const {
        const float* xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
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
                    const int4 q = wq[I0 + i][j];
                    f[i] = s8x4d<DC>((uint32_t) (k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w));
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (xb + 576 * j + t * (N + N / 8) + 4 * k);
#pragma unroll
                    for (int i = 0; i < 2; ++i) fma4(acc[i][t], f[i], x4);
                }
            }
            float sf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) sf[i] = scale(I0 + i, j, lane);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf[i], acc[i][t], a[i][t]);
            free(j);
        }
    }
};
template <int TT>
__device__ __forceinline__ void leap_sums(float (&a)[2][TT]) {   // both rows' warp sums of every token, the same pairs as warp_sum's
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] += __shfl_xor_sync(0xffffffffu, a[i][t], o);
}
// where the next step's weights are asked for (joint_run, q4e_chain.cuh: 0 .. 3; 4: when x has come), first half and second half.
// (28 Dec, from the machine code: all loads of a warp from the card's memory wait on one counter, in the order they went out: nothing that is needed before the rows may be asked for
// behind them. So 2, not 1: the meeting's own loads would come in behind 4.6 MB of rows. And x itself waits for all rows asked for before it, up to 8 us: up to 5 tokens the memory is the
// limit and has to have work all the time; from 6 on the arithmetic is, and it should begin with the first rows that come in: 4. There is no room in the registers beside that mixer either)
constexpr int leap_at(int TT) { return TT <= 5 ? 2 : 4; }

// ---------------------------------------------------------------- behind a mixer: a dense product of mixed
// Y[t ldy + r] = row r . mixed[t], M rows (M even). The first turn's rows (2 a warp, 2128 of them, 4.6 MB) wait in registers: a warp's first row is asked for at place A0, the second at
// A1, their scales at 3 at the latest. ROLL: a further turn's words are asked for chunk by chunk, as the chunks before them are used up; else all behind the last dots.
// Warp w of block b takes rows 2 (w NB + b), + 1, so what is left for the last turn lies on all SMs alike. FL (q4e_flow.cuh): x's words say for themselves that they have come; ask():
// called with x's loads, done(): called when every word of the (first) pass's x has come to this block (behind a barrier): it holds words of every block, written behind the barrier each
// of them made when it was through with all the rest
struct NextDenseArgs {
    const int8_t* q;
    const __half* d;
    float* Y;
    int ldy, M;
};
template <int TT, int A0 = leap_at(TT), int A1 = A0, bool ROLL = true, int DC = dc_of(TT)>
struct NextDense {
    static constexpr bool ON = true;
    static constexpr int NP = JointT<TT>::NP, TP = JointT<TT>::TP;
    static constexpr bool PS = NP > 1;   // (two passes: no register left for all scales, and a store to the stack would wait for the loads)
    using Args = NextDenseArgs;
    LeapRows<TP, 2, DC, PS> R;
    template <int P>
    __device__ __forceinline__ void load(const Args& a, int b, int w, int lane, int NB) {
        const int r = (w * NB + b) * 2;   // (2128 rows at most: below M)
        if (P == (A0 > 3 ? A0 : 3)) R.template scales<0>(a.d, r, lane), R.template scales<1>(a.d, r, lane);
        if (A0 == A1) {
            if (P == A0) R.template both<0>(a.q, r, lane);
        } else {
            if (P == A0) R.template words<0>(a.q, r, lane);
            if (P == A1) R.template words<1>(a.q, r, lane);
        }
    }
    template <bool FL, class FA, class FD>
    __device__ __forceinline__ void run(const Args& a, const float* x, float* xs, int b, int w, int lane, int tid, int NB, FA ask, FD done) {
        const int step = NB * JW * 2, first = (w * NB + b) * 2;
        const int turns = ((NP == 1 ? a.M - first : a.M) + step - 1) / step;   // (two passes: barriers, so all warps of a block make the same number)
        LeapX<TT, TP, JW * 32> X;
        X.template fetch<FL>(x, tid, 0);
        if (FL) {
            ask();
            X.wait(x, tid, 0);
            Q4E_ST(12);
            __syncthreads();   // every warp has read what was in xs
        }
        X.put(xs, tid);
        load<4>(a, b, w, lane, NB);
        if (FL) done();
        __syncthreads();
        Q4E_ST(13);
        int p0 = 0;   // the first of the tokens in xs
#pragma unroll 1
        for (int k = 0; k < turns; ++k) {
            const int r = first + k * step, rn = min(r + step, a.M - 2);
            const bool more = k + 1 < turns;
            const int4* np = (const int4*) (a.q + (size_t) rn * N) + lane;
            const unsigned short* nh = (const unsigned short*) a.d + (size_t) rn * (N >> 5) + (lane >> 1);
#pragma unroll 1
            for (int i = 0; i < NP; ++i) {
                const bool last = i == NP - 1;
                float s[2][TP];
                uint32_t sn[2] = {0u, 0u};
                auto next = [&](int j) {   // the next turn's chunk j into the registers of this one's; its scales (PS) first
                    if (last && more) {
                        if (PS && j == 0) sn[0] = ((const uint32_t*) a.d)[(size_t) rn * (N >> 6) + lane], sn[1] = ((const uint32_t*) a.d)[(size_t) (rn + 1) * (N >> 6) + lane];
                        R.wq[0][j] = np[32 * j], R.wq[1][j] = np[32 * j + N / 16];
                        if (!PS) R.sc[0][PS ? 0 : j] = nh[16 * j], R.sc[1][PS ? 0 : j] = nh[16 * j + (N >> 5)];
                    }
                    if (ROLL) __syncwarp();   // (no instruction on a P100; without it ptxas gathers all these loads behind the last dots)
                };
                R.template dots<0>(xs, lane, s, [&](int j) { if (ROLL) next(j); });
                if (!ROLL)
#pragma unroll
                    for (int j = 0; j < 4; ++j) next(j);
                if (PS && last && more) R.sc[0][0] = sn[0], R.sc[1][0] = sn[1];
                if (NP > 1 && !last) X.template fetch<FL>(x, tid, TP - p0);   // (its way takes as long as the sums)
                leap_sums<TP>(s);
                if (lane == 0)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        if (r + h < a.M)
#pragma unroll
                            for (int t = 0; t < TP; ++t)
                                if (NP == 1 || p0 + t < TT) a.Y[(size_t) (p0 + t) * a.ldy + r + h] = 0.f + s[h][t];
                if (NP > 1 && !last) {
                    if (FL) X.wait(x, tid, TP - p0);
                    __syncthreads();
                    X.put(xs, tid);
                    __syncthreads();
                    p0 = TP - p0;
                }
            }
            if (k == 0) Q4E_ST(14);
            Q4E_ST(15);
        }
    }
};

// ---------------------------------------------------------------- behind a mixer: the router
// k_router_w's work and bits (q4e_exchange.cuh): 256 experts' logits and the shared expert's gate (row 256) from BF16 rows, the 8 picks a token and their weights, the shared
// expert's silu(gate row) * up row. A warp holds one router row or one gate | up pair, 513 of them spread evenly over the SMs (9 or 10 of a block's 19 warps); the picks are made
// by idle warps of the last block, which run their code once on made-up numbers while the others work, then take the logits word by word as they come (lg: XNIL before and after)
struct NextRouteArgs {
    const uint16_t* W;
    const int8_t* q;
    const __half* d;
    float* gate;
    int gstride;
    unsigned* lg;
    int* sel;
    float* wsel;
    float* hsh;
};
// k_router_w's picks for token t (32 lanes, 8 logits each). mid(): called between the rehearsal and the real pass
template <class F>
__device__ __forceinline__ void leap_picks(unsigned* lt, int lane, int* sel, float* wsel, F mid) {
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        float v[8];
        if (pass) {
            mid();
            unsigned u[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = __ldcv(lt + 32 * j);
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
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        float ws = 0.f, pv = 0.f;
        int pi = 0;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {   // eight times the largest; equal values: the lowest index
            const float lm = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
            float m = lm;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            int id = 1024;
#pragma unroll
            for (int j = 7; j >= 0; --j)
                if (v[j] == m) id = lane + 32 * j;
            const unsigned hit = __ballot_sync(0xffffffffu, lm == m);
            if (hit & (hit - 1)) {
#pragma unroll 1
                for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
            } else {
                id = __shfl_sync(0xffffffffu, id, __ffs(hit) - 1);
            }
            ws += m;
            if (lane == k) pv = m, pi = id;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (id == lane + 32 * j) v[j] = -1.f;
        }
        if (pass && lane < 8) sel[lane] = pi & 255, wsel[lane] = pv / ws;
    }
}
// half<0> at place A0, half<1> at A1: a router row's first and last 1024 columns; the gate row, the up row; the pair's scales when x is staged.
// RF: the router's rows first: the pairs' warps wait until those of their block are done, for only the logits stand in front of the picks. FL, ask, done: as NextDense's
template <int TT, int A0 = leap_at(TT), int A1 = A0, int DC = dc_of(TT), bool RF = (TT >= 3)>
struct NextRoute {
    static constexpr bool ON = true;
    static constexpr int NP = JointT<TT>::NP, TP = JointT<TT>::TP, NR = RW_ROWS, NS = RW_FH, WP = JW - TT < 12 ? JW - TT : 12;   // WP: the first of the warps that pick (the rows end at warp 9)
    static_assert(WP >= 10, "NextRoute: a warp a token beside the rows'");
    using Args = NextRouteArgs;
    LeapRows<TP, 2, DC, true> R;   // a gate row (0) and its up row (1), or a router row's 64 BF16 a lane in the same 32 words: chunk c's quarters 0 1 | 2 3 in wq[c >> 1][2 (c & 1) + (0 | 1)]
    template <int H>
    __device__ __forceinline__ void half(const Args& a, int it, int lane) {
        if (it < NR) {   // columns 1024 H ..: chunk c (512 columns), quarter u (128): 4 columns a lane
            const uint2* p = (const uint2*) a.W + (size_t) it * (N / 4) + lane + 256 * H;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                const uint2 v = p[32 * k], z = p[32 * k + 32];
                R.wq[H][k >> 1] = make_int4(v.x, v.y, z.x, z.y);
            }
        } else if (it < NR + NS) {
            R.template words<H>(a.q, it - NR, lane, NS);
        }
    }
    template <int P>
    __device__ __forceinline__ void load(const Args& a, int b, int w, int lane, int NB) {
        const int it = w * NB + b;
        if (A0 == A1 && P == A0 && it >= NR) {
            if (it < NR + NS) R.template both<0>(a.q, it - NR, lane, NS);
            return;
        }
        if (P == A0) half<0>(a, it, lane);
        if (P == A1) half<1>(a, it, lane);
    }
    template <bool FL, class FA, class FD>
    __device__ __forceinline__ void run(const Args& g, const float* x, float* xs, int b, int w, int lane, int tid, int NB, FA ask, FD done) {
        constexpr int KP = N + N / 8;
        const int it = w * NB + b;
        LeapX<TT, TP, JW * 32> X;
        X.template fetch<FL>(x, tid, 0);
        if (FL) {
            ask();
            X.wait(x, tid, 0);
            Q4E_ST(12);
            __syncthreads();
        }
        X.put(xs, tid);
        if (it >= NR && it < NR + NS) R.template scales<0>(g.d, it - NR, lane, NS), R.template scales<1>(g.d, it - NR, lane, NS);   // (at place 3 there was no register for them: on the stack, and the store waited for all rows)
        load<4>(g, b, w, lane, NB);
        if (FL) done();
        __syncthreads();
        Q4E_ST(13);
#pragma unroll 1
        for (int p0 = 0; p0 < TT; p0 += TP) {
            const bool more = p0 + TP < TT;
            if (it < NR) {
                const float* xb = xs + 4 * lane + 4 * (lane >> 3);
                float a[TP];
#pragma unroll
                for (int t = 0; t < TP; ++t) a[t] = 0.f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {   // k_router's sums, fused as nvcc fuses them there (read from its machine code)
                    float s[TP];
#pragma unroll
                    for (int t = 0; t < TP; ++t) s[t] = 0.f;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int4 q = R.wq[c >> 1][2 * (c & 1) + (u >> 1)];
                        const float4 f = bf4(u & 1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y));
#pragma unroll
                        for (int t = 0; t < TP; ++t) {
                            const float4 z = *(const float4*) (xb + t * KP + 576 * c + 144 * u);
                            s[t] = __fadd_rn(s[t], fmaf(f.w, z.w, fmaf(f.z, z.z, fmaf(f.x, z.x, __fmul_rn(f.y, z.y)))));
                        }
                    }
#pragma unroll
                    for (int t = 0; t < TP; ++t) a[t] = __fadd_rn(a[t], s[t]);
                }
#pragma unroll
                for (int t = 0; t < TP; ++t) {
                    const float s = warp_sum(a[t]);
                    if (lane == 0 && (NP == 1 || p0 + t < TT)) {
                        if (it < NR - 1) g.lg[(p0 + t) * (NR - 1) + it] = x_bits(s);
                        else g.gate[(p0 + t) * g.gstride] = s;
                    }
                }
                if (RF) __syncthreads();
            } else if (it < NR + NS) {
                if (RF) __syncthreads();
                float a[2][TP];
                R.template dots<0>(xs, lane, a, [](int) {});
#pragma unroll
                for (int t = 0; t < TP; ++t) {
                    const float s = warp_sum2(a[0][t], a[1][t]), up = __shfl_sync(0xffffffffu, s, 16);
                    if (lane == 0 && (NP == 1 || p0 + t < TT)) {
                        const float gv = 0.f + 1.f * 1.f * s, uv = 0.f + 1.f * 1.f * up;
                        g.hsh[(p0 + t) * NS + it - NR] = silu(gv) * uv;
                    }
                }
            } else if (!more && b == NB - 1 && w >= WP && w < WP + TT) {   // (in the last pass: the last logits come then)
                const int t = w - WP;
                leap_picks(g.lg + t * (NR - 1) + lane, lane, g.sel + 8 * t, g.wsel + 8 * t, [] { if (RF) __syncthreads(); });
            } else if (RF) {
                __syncthreads();
            }
            Q4E_ST(15);
            if (more) {   // the other tokens, when every warp is done with the first ones
                X.template fetch<FL>(x, tid, TP);
                if (FL) X.wait(x, tid, TP);
                __syncthreads();
                X.put(xs, tid);
                __syncthreads();
            }
        }
    }
};
// the joint launch and what comes behind its mixer (grid and shared memory as k_w_joint's; at most 8 tokens)
template <int TT, class NX, int LA = 0, int LB = 3, bool SENT = false, int DC = -1>
__global__ void __launch_bounds__(JW * 32) k_w_joint_x(float* res, const float* nw, float* sqp, float eps, const int8_t* diq, const __half* did, int M, float* lip, float* li,
                                                       const int8_t* upq, const __half* upd, float* mixed, const float* part, float* xout, unsigned* xin, int c, unsigned* jb,
                                                       typename NX::Args na) {
    static_assert(TT <= 8 && NX::ON, "k_w_joint_x: windows of 1 to 8 tokens");
    joint_run<TT, LA, LB, SENT, DC, NX>(res, nw, sqp, eps, diq, did, M, lip, li, upq, upd, mixed, part, xout, xin, c, jb, na);
}

// ---------------------------------------------------------------- the recurrence and its output matrix
// k_w_gdn_s (32 of the 56 blocks) and k_gq8's product with ssm_out (2048 rows) in one launch: the 24 blocks without a head hold their 4 rows a warp from the start, the others ask
// for theirs when their last walk over the state is done, before they wait for the norms' words. gb: 33 words, 0 at the start ([0] launches made, [32] the meeting).
// PUT: the rows also into xout, the other card's slot for the joint launch behind it. The block's shared memory first holds the recurrence's arrays, then a pass's x
constexpr int GO_BLOCKS = 56, GO_R0 = 4 * (GS_THREADS / 32) * (GO_BLOCKS - GS_BLOCKS), GO_RB = (N - GO_R0 + GS_BLOCKS - 1) / GS_BLOCKS;   // rows of the free blocks together (960), of a head's block (34)
static_assert(GO_RB <= 4 * (GS_THREADS / 32), "k_w_gdn_out: a warp takes 4 rows");
template <int TT, bool PUT>
struct GoT {
    static constexpr int NP = JointT<TT>::NP, TP = JointT<TT>::TP, RB = 4 * GS_THREADS / 32;   // rows a block at most
    static constexpr size_t X = (size_t) TP * (N + N / 8) * 4 + (PUT ? (size_t) TT * RB * 4 : 0), SM = X > sizeof(GdnSh<TT>) ? X : sizeof(GdnSh<TT>);   // dynamic shared memory
    static_assert(SM <= BLK_SM, "k_w_gdn_out: more shared memory than a block may take");
    static_assert(!PUT || TT * RB <= GS_THREADS, "k_w_gdn_out: a thread a word out");
};
// the product with a 2048 x 2048 matrix whose rows wait in R, and what of it goes to the other card: a block's nb rows from rb on, a warp's 4 from rb + 4 w. X: the first pass's x, there already.
// late(): asks for the rows that would have stood in front of x. UP: rows 0, 1 first, else 2, 3 (a warp waits for its loads by their count, and ptxas takes the smallest count of all paths: what is
// used first must have gone out first, and the pair that some warps have not got in front of the one they all have)
template <int TT, bool PUT, bool FL, bool UP, int DC, class O, class L>
__device__ __forceinline__ void leap_out(LeapRows<GoT<TT, PUT>::TP, 4, DC>& R, LeapX<TT, GoT<TT, PUT>::TP, GS_THREADS>& X, float* xd, O now, int rb, int nb, float* Y, int ldy, float* xout, L late) {
    constexpr int KP = N + N / 8, NP = GoT<TT, PUT>::NP, TP = GoT<TT, PUT>::TP, RB = GoT<TT, PUT>::RB;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r0 = rb + 4 * w, n = nb - 4 * w;
    float* ys = xd + TP * KP;
#pragma unroll 1
    for (int p0 = 0; p0 < TT; p0 += TP) {
        if (FL && p0) X.wait(now(0), tid, p0);
        if (p0) __syncthreads();   // every warp is done with the tokens before
        X.put(xd, tid);
#ifndef GO_LATE
        if (p0 == 0) late();
#endif
        __syncthreads();
#ifdef GO_LATE   // (the barrier in front: behind the rows' loads it waits until the last of them has gone out, 4 us)
        if (p0 == 0) late();
#endif
        Q4E_ST(13);
        const bool other = NP > 1 && p0 + TP < TT;   // the other tokens' x is asked for behind a warp's first dots
        auto two = [&](auto i0, bool get) {
            constexpr int I0 = decltype(i0)::value;
            float s[2][TP];
            R.template dots<I0>(xd, lane, s, [](int) {});
            if (get) X.template fetch<FL>(now(0), tid, TP);
            leap_sums<TP>(s);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int t = 0; t < TP; ++t)
                        if (NP == 1 || p0 + t < TT) {
                            const float y = 0.f + s[i][t];
                            Y[(size_t) (p0 + t) * ldy + r0 + I0 + i] = y;
                            if constexpr (PUT) ys[(p0 + t) * RB + 4 * w + I0 + i] = y;
                        }
        };
        if (!UP && n > 2) two(std::integral_constant<int, 2>{}, other);
        if (n > 0) two(std::integral_constant<int, 0>{}, other && (UP || n <= 2));
        else if (other) X.template fetch<FL>(now(0), tid, TP);
        if (UP && n > 2) two(std::integral_constant<int, 2>{}, false);
        Q4E_ST(15);
    }
    if constexpr (PUT) {
        __syncthreads();
        if (tid < TT * RB && tid % RB < nb) xout[(tid / RB) * N + rb + tid % RB] = ys[tid];
    }
}
// FL: no meeting: o's words hold XNONE until their value lands on them (o is two buffers of TMAX N words then, a launch uses one and clears the other for the next; gb: launches made, a counter a block). The
// blocks with a head ask for their rows when all of o has come to them (rows asked for before would stand in front of o); the others ask GO_WAIT clocks after the start, behind the
// state's 1 MB, which everybody waits for
#ifndef GO_WAIT
#define GO_WAIT 3000
#endif
template <int TT, bool LOG = false, bool PUT = false, bool FL = true, int DC = dc_of(TT)>
__global__ void GS_BOUND k_w_gdn_out(const float* qkvz, const float* cw, float* __restrict__ cst, float* __restrict__ csnap, float* __restrict__ S_, const float* dt_bias,
                                     const float* ssm_a, const float* nw, float* o, float eps, float* __restrict__ snap, const int* psnap, unsigned long long* xw, unsigned* xn,
                                     const int8_t* q, const __half* d, float* Y, int ldy, float* xout, unsigned* gb) {
    constexpr int TP = GoT<TT, PUT>::TP, RB = GoT<TT, PUT>::RB;
    extern __shared__ __align__(16) float xd[];   // GdnSh<TT>, then TP x KP; PUT: + TT x RB
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, bk = blockIdx.x;
    const bool head = bk < GS_BLOCKS;
    __shared__ unsigned ng;   // gb's word as the launch found it: launches made (FL: by this block)
    unsigned g0 = 0u;
    if (tid == GS_THREADS - 1) g0 = gb[FL ? bk : 0];
    auto now = [&](int i) { return o + (FL && !(ng & 1u) ? (size_t) TMAX * N : 0) + i; };   // word i of the buffer this launch uses (its number is ng + 1)
    const int rb = head ? GO_R0 + bk * GO_RB : (bk - GS_BLOCKS) * RB, nb = head ? min(GO_RB, N - rb) : RB;   // the block's rows
    const int r0 = rb + 4 * w, n = nb - 4 * w;                                                               // the warp's: its first, how many are left from there (4 at most are its own)
    LeapRows<TP, 4, DC> R;
    auto ask = [&] {   // (rows in pairs: past the matrix's end nothing is read, GO_RB and N are even; the scales first, they are used with the first chunk)
        if (n > 2) R.template scales<2>(d, r0, lane), R.template scales<3>(d, r0, lane), R.template both<2>(q, r0, lane);
        if (n > 0) R.template scales<0>(d, r0, lane), R.template scales<1>(d, r0, lane), R.template both<0>(q, r0, lane);
    };
    static_assert(GO_RB % 2 == 0 && RB % 2 == 0 && GO_R0 % 2 == 0, "k_w_gdn_out: rows in pairs");
    LeapX<TT, TP, GS_THREADS> X;
    if constexpr (FL) {
        if (head) {
            gdn_s_run<TT, LOG, true, false>(*(GdnSh<TT>*) xd, qkvz, cw, cst, csnap, S_, dt_bias, ssm_a, nw, now, eps, snap, psnap, xw, xn, [&] { if (tid == GS_THREADS - 1) ng = g0; __syncthreads(); });
        } else {
            const unsigned t0 = (unsigned) clock();
            while ((unsigned) clock() - t0 < (unsigned) GO_WAIT) {}
            if (tid == GS_THREADS - 1) ng = g0;
            __syncthreads();
            ask();
            __syncwarp();
            if (w == 0)   // one warp looks out: a word of each head's block
#pragma unroll 1
                for (unsigned n = 0; !__all_sync(0xffffffffu, __ldcv((const unsigned*) now((TT - 1) * N + lane * 64 + 63)) != XNONE); ++n)
                    if (n == FLOW_TRIES) __trap();
            __syncthreads();
        }
        Q4E_ST(11);
        X.template fetch<true>(now(0), tid, 0);
        X.wait(now(0), tid, 0);
        Q4E_ST(12);
        if (head) __syncthreads();   // (every warp's words have come: the rows, asked for when x is staged, hold up nobody)
    } else {
        if (head) gdn_s_run<TT, LOG, true, true>(*(GdnSh<TT>*) xd, qkvz, cw, cst, csnap, S_, dt_bias, ssm_a, nw, now, eps, snap, psnap, xw, xn, ask);
        else ask();
        if (tid == GS_THREADS - 1) ng = g0;
        __syncthreads();
        grid_meet(gb + 32, (ng + 1u) * gridDim.x);
        if (bk == 0 && tid == 0) gb[0] = ng + 1u;
        X.template fetch<false>(o, tid, 0);
    }
    leap_out<TT, PUT, FL, false, DC>(R, X, xd, now, rb, nb, Y, ldy, xout, [&] { if (FL && head) ask(); });
    if constexpr (FL) {   // the other buffer, whatever window it served
        static_assert(LEAP_T * N <= GO_BLOCKS * GS_THREADS, "k_w_gdn_out: a word a thread");
        const int e = bk * GS_THREADS + tid;
        if (e < LEAP_T * N) ((unsigned*) o + (ng & 1u ? (size_t) TMAX * N : 0))[e] = XNONE;
        if (tid == 0) gb[bk] = ng + 1u;
    }
    Q4E_ST(14);
    Q4E_ST_SYNC();
}

// ---------------------------------------------------------------- the attention's parts added up and its output matrix
// k_w_attn3c's sums (a head's 56 blocks in block order, each scaled to the largest exponent) and k_gq8's product with wo (2048 rows) in one launch, without a meeting: a, gf: as k_w_gdn_out's
// two buffers and counters (the two may share them). A warp: 32 columns of a head of a token, and 4 rows of wo: two of them asked for with the parts, two when all of a has come
template <int TT, bool PUT, int DC = dc_of(TT)>
__global__ void GS_BOUND k_w_att_out(const float* part, const int* ppos, const int* pl, const int* pln, const float* qkv, float* a, const int8_t* q, const __half* d, float* Y, int ldy, float* xout,
                                     unsigned* gf) {
    constexpr int TP = GoT<TT, PUT>::TP, G = 56, PS = 8 * 258;   // G: blocks a token (q4e_win.cuh's ATT_G), a part: m, l and 256 values a head
    static_assert(G == ATT_G && TT <= LEAP_T, "k_w_att_out");
    extern __shared__ __align__(16) float xd[];   // TP x KP; PUT: + TT x RB
    __shared__ unsigned ng;                       // launches made
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, bk = blockIdx.x;
    auto now = [&](int i) { return a + (ng & 1u ? 0 : (size_t) TMAX * N) + i; };
    const int it = w * GO_BLOCKS + bk, t = it >> 6, h = (it >> 3) & 7, c = (it & 7) * 32 + lane;   // the warp's token, head and columns
    const bool on = it < TT * 64;
    const int rb = 36 * bk + 2 * min(bk, 16), nb = bk < 16 ? 38 : 36, r0 = rb + 4 * w, n = nb - 4 * w;   // rows: 56 x 36 + 16 x 2
    unsigned g0 = 0u;
    if (tid == GS_THREADS - 1) g0 = gf[bk];
    int np = 0, p0 = 0;
    float v[G], m0 = 0.f, m1 = 0.f, l0 = 0.f, l1 = 0.f, z = 0.f;
#pragma unroll
    for (int b = 0; b < G; ++b) v[b] = 0.f;
    if (on) {   // (all 56 parts are asked for, how many count is known when the position has come)
        const float* pp = part + (size_t) t * G * PS + h * 258;
        np = pl ? pln[t] : 0, p0 = ppos[0];
        m0 = pp[(size_t) lane * PS], l0 = pp[(size_t) lane * PS + 1];
        if (lane < G - 32) m1 = pp[(size_t) (lane + 32) * PS], l1 = pp[(size_t) (lane + 32) * PS + 1];
        z = qkv[(size_t) t * 4608 + h * 512 + 256 + c];
#pragma unroll
        for (int b = 0; b < G; ++b) v[b] = pp[(size_t) b * PS + 2 + c];
    }
    LeapRows<TP, 4, DC> R;
    if (n > 0) R.template scales<0>(d, r0, lane), R.template scales<1>(d, r0, lane), R.template both<0>(q, r0, lane);
    Q4E_ST(0);
    if (tid == GS_THREADS - 1) ng = g0;
    __syncthreads();
    Q4E_ST(1);
    if (on) {
        const int S = min(G, ((np > 0 ? np : p0 + t + 1) + 31) / 32);
        const bool b0 = lane < S, b1 = lane + 32 < S;
        float M = fmaxf(b0 ? m0 : -INFINITY, b1 ? m1 : -INFINITY);
#pragma unroll
        for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float f0 = b0 ? __expf(m0 - M) : 0.f, f1 = b1 ? __expf(m1 - M) : 0.f;
        float L = 0.f, o = 0.f;
#pragma unroll
        for (int b = 0; b < G; ++b) {   // fused as nvcc fuses them in k_w_attn3c (read from its machine code)
            const float f = __shfl_sync(0xffffffffu, b < 32 ? f0 : f1, b & 31), l = __shfl_sync(0xffffffffu, b < 32 ? l0 : l1, b & 31);
            if (b < S) L = fmaf(l, f, L), o = fmaf(v[b], f, o);
        }
        *now(t * 2048 + h * 256 + c) = __fmul_rn(o / L, sigm(z));
    }
    LeapX<TT, TP, GS_THREADS> X;
    Q4E_ST(11);
    X.template fetch<true>(now(0), tid, 0);
    X.wait(now(0), tid, 0);
    Q4E_ST(12);
    __syncthreads();
    leap_out<TT, PUT, true, true, DC>(R, X, xd, now, rb, nb, Y, ldy, xout, [&] { if (n > 2) R.template scales<2>(d, r0, lane), R.template scales<3>(d, r0, lane), R.template both<2>(q, r0, lane); });
    const int e = bk * GS_THREADS + tid;
    if (e < LEAP_T * N) ((unsigned*) a + (ng & 1u ? (size_t) TMAX * N : 0))[e] = XNONE;
    if (tid == 0) gf[bk] = ng + 1u;
}

// ---------------------------------------------------------------- the experts in one launch
// k_moe_gu_t's rows, then k_moe_down_t's (the same bits). 512 threads, a block an SM. FL: h is two buffers of LEAP_T N words, all XNONE at first: a launch writes one, whose words say for
// themselves that they have come (a token's blocks wait for that token's rows only), and clears the other for the next launch; mb: launches made, a word a block. Else: h is one buffer,
// all blocks meet between the two; mb: 33 words, 0 at the start ([0] launches made, [32] the meeting). ROLL: as moe_gu_run's; behind the dots is faster (28 Dec, on the card: gate | up 38.9 ->
// 31.4 us, down 35.1 -> 29.8 us a launch for three rows)
template <int TYG, int TYD, bool SH = true, bool FL = true, bool ROLL = false>
__global__ void __launch_bounds__(512) k_moe_x(const uint8_t* G, const uint8_t* U, const uint8_t* Dw, const int* sel, const float* wsel, const float* x, float* h, float* y,
                                               const int8_t* shq, const __half* shd, const float* shh, const float* gs, int gstride, int T, int inv, unsigned* cnt, unsigned* mb) {
    __shared__ int ps[8];
    const int tid = threadIdx.x, bk = blockIdx.x;
    const unsigned m0 = mb[FL ? bk : 0];
    float* const hn = h + (FL && !(m0 & 1u) ? (size_t) LEAP_T * N : 0);
    moe_gu_run<TYG, true, false, ROLL>(ps, G, U, sel, x, hn, T, inv, cnt);
    moe_down_run<TYD, SH, true, false, FL ? 2 : 1, ROLL>(Dw, [&](int i) { return ps[i & 7]; }, wsel, hn, y, shq, shd, shh, gs, gstride, T, inv, cnt, [&](const float4* p) {
        if (FL) {
            uint4 u = __ldcv((const uint4*) p);
#pragma unroll 1
            for (unsigned n = 0; !come(u); ++n) {
                if (n == FLOW_TRIES) __trap();
                const unsigned t0 = (unsigned) clock();
                while ((unsigned) clock() - t0 < 100u) {}   // (the last rows of the others come the same way)
                u = __ldcv((const uint4*) p);
            }
            return as_f4(u);
        }
        grid_meet(mb + 32, (m0 + 1u) * gridDim.x);
        if (bk == 0 && tid == 0) mb[0] = m0 + 1u;
        return __ldcg(p);
    });
    if constexpr (FL) {
        const int e = bk * 512 + tid;   // (at least LEAP_T N / 512 = 32 blocks)
        if (e < LEAP_T * N) ((unsigned*) h)[(m0 & 1u ? (size_t) LEAP_T * N : 0) + e] = XNONE;
        if (tid == 0) mb[bk] = m0 + 1u;
    }
    Q4E_ST_SYNC();
}
// the same with every expert read once for all tokens of a group that have picked it (moe_gum_run). n0, nb0: the first group's tokens and blocks (one group: T and all of them). Dynamic shared
// memory: moem_sm(T). mf: 60 words, all 0 at first: launches made, a word a block (56), then moe_gum_run's four
__host__ __device__ constexpr int moem_n0(int T) { return T <= 5 ? T : (T + 1) / 2; }
__host__ __device__ constexpr int moem_nb0(int T, int blocks) { return T <= 5 ? blocks : (blocks * moem_n0(T) + T / 2) / T; }
__host__ __device__ constexpr size_t moem_sm(int T) { return (size_t) moem_n0(T) * 32 * 68 * 4; }
template <int TYG, int TYD, bool SH = true>
__global__ void __launch_bounds__(512) k_moe_m(const uint8_t* G, const uint8_t* U, const uint8_t* Dw, const int* sel, const float* wsel, const float* x, float* h, float* y,
                                               const int8_t* shq, const __half* shd, const float* shh, const float* gs, int gstride, int T, int inv, int n0, int nb0, unsigned* cnt, unsigned* mf) {
    extern __shared__ __align__(16) float xs[];
    __shared__ __align__(16) uint8_t pk[64];
    const int tid = threadIdx.x, bk = blockIdx.x;
    const unsigned m0 = mf[bk];
    float* const hn = h + (!(m0 & 1u) ? (size_t) LEAP_T * N : 0);
    uint32_t c0;
    int nr;
    moe_gum_run<TYG>(xs, pk, G, U, sel, x, hn, T, n0, nb0, mf + 56, c0, nr);
    moe_down_run<TYD, SH, true, false, 3>(Dw, [&](int i) { return (int) pk[i]; }, wsel, hn, y, shq, shd, shh, gs, gstride, T, inv, cnt, [&](const float4* p) {
        uint4 u = __ldcv((const uint4*) p);
#pragma unroll 1
        for (unsigned n = 0; !come(u); ++n) {
            if (n == FLOW_TRIES) __trap();
            const unsigned t0 = (unsigned) clock();
            while ((unsigned) clock() - t0 < 100u) {}
            u = __ldcv((const uint4*) p);
        }
        return as_f4(u);
    }, xs);
    const int e = bk * 512 + tid;
    if (e < LEAP_T * N) ((unsigned*) h)[(m0 & 1u ? (size_t) LEAP_T * N : 0) + e] = XNONE;
    if (tid == 0) {
        mf[bk] = m0 + 1u;
        // the tickets' number for the next launch, by a block whose down needed the group's first rows: all blocks of the group had made those, so they had read the old number
        const int gp = bk >= nb0, t0 = gp ? n0 : 0;
        if (bk % T == t0 && bk - T < (gp ? nb0 : 0)) mf[58 + gp] = (c0 + (unsigned) nr) & 0x7FFFFFFFu;
    }
}
}  // namespace q4e
