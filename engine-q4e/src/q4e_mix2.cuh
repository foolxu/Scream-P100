// q4e_mix2.cuh (28 Dec 2026, 404 Engine): the joint launch (exchange, combine, mixer, the next step) made anew around what q4e_flow.cuh's time line showed (bench/mb_leap -DQ4E_STAMP, 3 rows):
// its mixer takes 28 us and its weights only 7.6 us of the memory's time. The rest is waiting: every block reads 80 KB to make its stream's combine again, small loads that everything
// waits for stand behind rows in the SM's one queue to the memory (3,650 clocks instead of 319: bench/mb_fence), a warp that has asked for rows cannot use a later load before they are in,
// and 20 KB of code run once.
//   k_w_mix2<TT, NX, SENT>   k_w_flow's work and bits, windows of 1 to 5 rows. A block an SM, 18 warps of two kinds:
//     A (10 warps)  hold the weights: two rows of di, then two units of up (a unit: two columns of mixed, all four streams), then the next step's rows. They never wait for a small load.
//                   At most M2_FLY loads of 512 bytes a warp are under way: enough to keep the memory busy (56 x 10 x 512 = 287 KB), and the queue stays short
//     B (8 warps)   move what the SMs hand each other: the combine (each column once on the whole card), x, li's sums, mixed. They never ask for rows before mixed is there. 256 threads: two
//                   words of 16 bytes a token hold a row of 2048, one holds li's 256: every thread does the same at offsets known to the compiler
// Every word that others wait for holds XNONE until its value lands on it (q4e_flow.cuh). Why each may be written or cleared when:
//   rnew  the new residual [t][stream][column], prt its sums of squares by 32 columns: written by the unit's owner. A block's words of lip need all of its stream's rnew and prt, so whoever has
//         seen all of mixed (which needs all of lip) knows that everybody is through with them: then the owner copies its columns to res and clears both
//   lip   li's parts [t][row][stream]: cleared by their writers when all of mixed has come (mixed needs li's silu, which needs all of lip; block 0 reads the inject's rows before its part of mixed)
//   li    the next inject: written by a thread that has seen a word of lip (so every column's combine is done, and with it every use of the old inject)
//   mx    mixed, two halves: a launch writes one (which: mf, launches made, a word a block) and clears the other, which the launch before it has read
//   xin   the other card's words: cleared by the one thread that reads them
// Inside a block the warps wait for each other by words in shared memory (f_x: x is there, f_l: silu(li) and the norms, f_m: mixed; c_a, c_b: A warps through with di, with up); the B warps
// have a barrier of their own. x, silu(li) and mixed lie in the same place one after another: li is whole only when every A warp is through with x, mixed only when all are through with li.
#pragma once
#include "q4e_leap.cuh"
namespace q4e {
constexpr int M2_A = 10, M2_B = 8, M2_W = M2_A + M2_B, M2_NB = JRG * HC, M2_T = 5;   // warps; blocks; the largest window
#ifndef M2_FLY
#define M2_FLY 1
#endif
struct Mix2Buf {   // rnew [M2_T][D], prt [M2_T][HC][64], lip [M2_T][LR + HC][HC], mx [2][M2_T][N]: all XNONE at first; mf [56]: 0. zero: 0, which the compiler does not know
    unsigned *rnew, *prt, *lip, *mx, *mf;
    unsigned* cn;   // q4e_mix3.cuh's counters, [2][4][32], all 0 at first
    unsigned zero;
};
static_assert(2 * M2_A * JRG >= LR + HC && (2 * M2_A - 2) * M2_NB + 16 == N / 2, "k_w_mix2: two rows of di and two units of up a warp");
// the same address, but known only when v has landed (z: 0). (A MEMBAR does not hold a load back that ptxas knows to be of memory nobody writes)
template <class T>
__device__ __forceinline__ const T* m2_after(const T* p, uint32_t v, uint32_t z) {
    const uint64_t a = (uint64_t) p;
    return (const T*) ((a & 0xFFFFFFFF00000000ull) | (uint64_t) ((uint32_t) a | (v & z)));
}
// (ptxas takes such an address for one of any memory and makes the slower LD of it: so by hand)
template <int OFF>
__device__ __forceinline__ int4 m2_ld4(const void* p) {
    int4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4 + %5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "n"(OFF));
    return v;
}
template <int OFF>
__device__ __forceinline__ uint2 m2_ld2(const void* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2 + %3];" : "=r"(v.x), "=r"(v.y) : "l"(p), "n"(OFF));
    return v;
}
// a word that another block writes: asked for anew every time. (28 Dec, on the card: ptxas took __ldcv out of a loop that did nothing but ask, pause and ask again, so it looked at the same
// old words for ever)
__device__ __forceinline__ uint4 m2_cv(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned m2_cv(const unsigned* p) {
    unsigned v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned m2_clock() {   // (clock() reads both halves and looks whether the upper one has moved: 12 instructions)
    unsigned c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c));
    return c;
}
// f(0), f(1), .., f(K - 1) with the number as a type
template <int K, int I = 0, class F>
__device__ __forceinline__ void m2_each(F f) {
    if constexpr (I < K) f(std::integral_constant<int, I>{}), m2_each<K, I + 1>(f);
}
__device__ __forceinline__ void m2_bar(int id, int threads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(threads) : "memory"); }   // a barrier for some of the block's warps
__device__ __forceinline__ void m2_wait(volatile int* p, int v) {
#pragma unroll 1
    while (*p < v) {}
    asm volatile("" ::: "memory");
}
__device__ __forceinline__ void m2_pause(unsigned clocks) {
    const unsigned t0 = m2_clock();
#pragma unroll 1
    while (m2_clock() - t0 < clocks) {}
}
__device__ __forceinline__ void m2_count(volatile int* p, int lane) { if (lane == 0) atomicInc((unsigned*) p, 0x7FFFFFFFu); }   // (q4e_moe_t.cuh, xp_ticket: why inc)
// asks for the K words of 16 bytes until all of the warp's have come. ask(u): asks for all of them
template <int K, class F>
__device__ __forceinline__ void m2_poll(uint4 (&u)[K], F ask) {
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        ask(u);
        bool ok = true;
#pragma unroll
        for (int j = 0; j < K; ++j) ok = ok && come(u[j]);
        if (__all_sync(0xffffffffu, ok)) break;
        if (n == FLOW_TRIES) __trap();
        m2_pause(100u);
    }
}
// two rows of a Q8_0 matrix (row r and row r + step of N columns each) into R's rows 0 and 1, at most M2_FLY loads under way: loads A .. A + K - 1 of the eight
template <int A = 0, int K = 8, class RW>
__device__ __forceinline__ void m2_rows(RW& R, const int8_t* q, int r, int step, int lane, uint32_t z) {
    const int4* p = (const int4*) (q + (size_t) r * N) + lane;
    const int4* p1 = p + (size_t) step * (N / 16);
    m2_each<A + K, A>([&](auto k) {
        constexpr int n = decltype(k)::value, m = n < M2_FLY ? 0 : n - M2_FLY;
        if (n >= M2_FLY) (n & 1 ? p1 : p) = m2_after(n & 1 ? p1 : p, (uint32_t) R.wq[m & 1][m >> 1].x, z);
        R.wq[n & 1][n >> 1] = m2_ld4<512 * (n >> 1)>(n & 1 ? p1 : p);
    });
}

// ---------------------------------------------------------------- the next step: a dense product of mixed (NextDense's work and bits)
// Pairs of rows; pair n of block b is pair n 56 + b of the matrix. A warp holds two pairs: the dots of one are made while the other comes in. The A warps' first two are fixed, every further one goes
// to whoever asks next
template <int TT, int DC = dc_of(TT)>
struct Mix2Dense {
    using Args = NextDenseArgs;
    static constexpr int TK0 = 2 * M2_A;
    LeapRows<TT, 2, DC, true> R0, R1;
    int n0, n1;
    __device__ __forceinline__ bool has(const Args& a, int n, int b) const { return n * M2_NB + b < (a.M >> 1); }
    template <bool PACED>
    __device__ __forceinline__ void get(LeapRows<TT, 2, DC, true>& R, const Args& a, int n, int b, int lane, uint32_t z = 0) {
        const int r = 2 * (n * M2_NB + b);
        R.template scales<0>(a.d, r, lane), R.template scales<1>(a.d, r, lane);
        if (PACED) m2_rows(R, a.q, r, 1, lane, z);
        else R.template both<0>(a.q, r, lane);
    }
    __device__ __forceinline__ void hold(const Args& a, int b, int w, int lane, uint32_t z) {   // an A warp behind its part of the mixer (the matrix has rows for all of these)
        n0 = w, n1 = M2_A + w;
        get<true>(R0, a, n0, b, lane, z);
        __syncwarp();
        get<true>(R1, a, n1, b, lane, z);
    }
    __device__ __forceinline__ int take(int* tk, int lane) {
        unsigned n = 0;
        if (lane == 0) n = atomicInc((unsigned*) tk, 0x7FFFFFFFu);
        return (int) __shfl_sync(0xffffffffu, n, 0);
    }
    __device__ __forceinline__ void begin(const Args& a, int* tk, int b, int lane) {   // a B warp
        n0 = take(tk, lane), n1 = take(tk, lane);
        if (has(a, n0, b)) get<false>(R0, a, n0, b, lane);
        __syncwarp();
        if (has(a, n1, b)) get<false>(R1, a, n1, b, lane);
    }
    __device__ __forceinline__ void run(const Args& a, const float* xs, int* tk, int b, int, int lane) {
#pragma unroll 1
        while (has(a, n0, b)) {
            float s[2][TT];
            R0.template dots<0>(xs, lane, s, [](int) {});
            leap_sums<TT>(s);
            const int r = 2 * (n0 * M2_NB + b);
            if (lane == 0)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int t = 0; t < TT; ++t) a.Y[(size_t) t * a.ldy + r + h] = 0.f + s[h][t];
            R0 = R1, n0 = n1;
            __syncwarp();
            n1 = take(tk, lane);
            if (has(a, n1, b)) get<false>(R1, a, n1, b, lane);
            __syncwarp();
        }
    }
};
// ---------------------------------------------------------------- the next step: the router (NextRoute's work and bits)
// 513 items: a router row, or a pair of the shared expert's gate | up; item w 56 + b is A warp w's of block b (9 or 10 a block). The router's rows first: only they stand in front of the picks,
// which the first B warp of the last TT blocks makes
template <int TT, int DC = dc_of(TT)>
struct Mix2Route {
    using Args = NextRouteArgs;
    static constexpr int TK0 = 0, NR = RW_ROWS, NS = RW_FH;
    static_assert(NR + NS <= M2_A * M2_NB, "Mix2Route: an item an A warp");
    LeapRows<TT, 2, DC, true> R;   // a pair, or a router row's 64 BF16 a lane in the same 32 words
    int it;
    __device__ __forceinline__ void hold(const Args& a, int b, int w, int lane, uint32_t z) {
        it = w * M2_NB + b;
        if (it < NR) {
            const uint2* p = (const uint2*) a.W + (size_t) it * (N / 4) + lane;   // chunk n >> 2 (512 columns), quarter n & 3: 4 columns a lane
            m2_each<16>([&](auto k) {
                constexpr int n = decltype(k)::value, m = n < 2 * M2_FLY ? 0 : n - 2 * M2_FLY;
                if (n >= 2 * M2_FLY) p = m2_after(p, (uint32_t) (m & 1 ? R.wq[m >> 3][(m >> 1) & 3].z : R.wq[m >> 3][(m >> 1) & 3].x), z);
                const uint2 v = m2_ld2<256 * n>(p);
                int4& q = R.wq[n >> 3][(n >> 1) & 3];
                if (n & 1) q.z = (int) v.x, q.w = (int) v.y;
                else q.x = (int) v.x, q.y = (int) v.y;
            });
        } else if (it < NR + NS) {
            const int r = it - NR;
            R.template scales<0>(a.d, r, lane, NS), R.template scales<1>(a.d, r, lane, NS);
            m2_rows(R, a.q, r, NS, lane, z);
        }
    }
    __device__ __forceinline__ void begin(const Args&, int*, int, int) { it = -1; }
    __device__ __forceinline__ void run(const Args& g, const float* xs, int*, int b, int w, int lane) {
        if (it < 0) {
            if (w == M2_A && b >= M2_NB - TT) {
                const int t = M2_NB - 1 - b;
                leap_picks(g.lg + t * (NR - 1) + lane, lane, g.sel + 8 * t, g.wsel + 8 * t, [] {});
            }
            return;
        }
        constexpr int KP = N + N / 8;
        if (it < NR) {   // k_router's sums, fused as nvcc fuses them there
            float a[TT];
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
                    const int4 q = R.wq[c >> 1][2 * (c & 1) + (u >> 1)];
                    const float4 f = bf4(u & 1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y));
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float4 z = *(const float4*) (xb + t * KP + 576 * c + 144 * u);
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
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (it < NR - 1) g.lg[t * (NR - 1) + it] = x_bits(a[t]);
                    else g.gate[t * g.gstride] = a[t];
                }
        }
        m2_bar(2, M2_A * 32);
        if (it >= NR && it < NR + NS) {
            float a[2][TT];
            R.template dots<0>(xs, lane, a, [](int) {});
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum2(a[0][t], a[1][t]), up = __shfl_sync(0xffffffffu, s, 16);
                if (lane == 0) {
                    const float gv = 0.f + 1.f * 1.f * s, uv = 0.f + 1.f * 1.f * up;
                    g.hsh[t * NS + it - NR] = silu(gv) * uv;
                }
            }
        }
    }
};

// res .. xin, na as k_w_flow's; bf: this launch's own words
template <int TT, class NX, bool SENT = false, int DC = dc_of(TT)>
__global__ void __launch_bounds__(M2_W * 32) k_w_mix2(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, float* li, const int8_t* upq, const __half* upd, float* mixed,
                                                      const float* part, float* xout, unsigned* xin, Mix2Buf bf, typename NX::Args na) {
    static_assert(TT >= 1 && TT <= M2_T, "k_w_mix2: windows of 1 to 5 tokens");
    constexpr int KP = N + N / 8, LP = LR + LR / 8, LH = LR + HC, NB = M2_NB, TA = M2_A * 32, TB = M2_B * 32, HX = M2_T * N;
    static_assert(TB * 8 == N && TB == LR, "k_w_mix2: a B thread's words");
    extern __shared__ __align__(16) float xs[];   // x (TT x KP), then silu(li) (TT x LP), then mixed (TT x KP)
    __shared__ float rsq[TT * HC];
    __shared__ volatile int f_x, f_l, f_m, c_a, c_b, hf;
    __shared__ int tk;
    static_assert((size_t) (TT * KP + TT * HC + 16) * 4 <= BLK_SM, "k_w_mix2: more shared memory than a block may take");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, s = b & (HC - 1), bx = b >> 2;
    NX nx;
    Q4E_ST(0);
    if (w < M2_A) {
        // ================================================================ A
        // ---- two rows of di, this block's stream
        LeapRows<TT, 2, DC, true> R;
        const int r0 = 2 * w * JRG + bx, r1 = r0 + JRG, rr = min(r0, M - 1), step = r1 < M ? JRG * HC : 0;
        m2_rows<0, M2_FLY>(R, diq, rr * HC + s, step, lane, bf.zero);
        __syncthreads();   // (the block's words are set up)
        m2_rows<M2_FLY, 8 - M2_FLY>(R, diq, rr * HC + s, step, lane, bf.zero);
        R.template scales<0>(did, rr * HC + s, lane, step), R.template scales<1>(did, rr * HC + s, lane, step);
        Q4E_ST(1);
        m2_wait(&f_x, 1);
        Q4E_ST(2);
        {
            float a[2][TT];
            R.template dots<0>(xs, lane, a, [](int) {});
            leap_sums<TT>(a);
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (r0 < M) bf.lip[(t * LH + r0) * HC + s] = __float_as_uint(0.f + 1.f * (1.f / HC) * a[0][t]);
                    if (r1 < M) bf.lip[(t * LH + r1) * HC + s] = __float_as_uint(0.f + 1.f * (1.f / HC) * a[1][t]);
                }
            m2_count(&c_a, lane);
        }
        Q4E_ST(3);
        // ---- two units of up: columns 2 u and 2 u + 1 of mixed (16 lanes each), a lane a pair of streams (pr) and a part of 32 (pt)
        const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, st = 2 * pr + (pt & 1);
        const int u0 = 2 * w * NB + b, u1 = u0 + NB;
        if (u0 < N / 2) {
            const bool two = u1 < N / 2;
            struct Unit {
                int4 q[2][2];
                unsigned r[TT];
                float acc[2][TT], wc;
                uint32_t sc;
                int i;
            } U[2];
            U[0].i = 2 * u0 + cl, U[1].i = 2 * (two ? u1 : u0) + cl;
            auto cols = [&] {   // the new residual at these columns
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int t = 0; t < TT; ++t) U[n].r[t] = m2_cv(bf.rnew + t * D + st * N + U[n].i);
            };
            cols();
            const int4 *p[2][2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                U[n].wc = nw[st * N + U[n].i];
                // two scales in a word: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
                U[n].sc = ((const uint32_t*) upd)[(size_t) (st * N + U[n].i) * (LR >> 6) + (pt >> 1)];
#pragma unroll
                for (int g = 0; g < 2; ++g) p[n][g] = (const int4*) (upq + (size_t) ((2 * pr + g) * N + U[n].i) * LR) + 2 * pt;
            }
            m2_each<8>([&](auto k) {   // unit n >> 2, stream (n >> 1) & 1 of the pair, half n & 1
                constexpr int n = decltype(k)::value, m = n < M2_FLY ? 0 : n - M2_FLY;
                const int4*& a = p[n >> 2][(n >> 1) & 1];
                if (n >= M2_FLY) a = m2_after(a, (uint32_t) U[m >> 2].q[(m >> 1) & 1][m & 1].x, bf.zero);
                U[n >> 2].q[(n >> 1) & 1][n & 1] = m2_ld4<16 * (n & 1)>(a);
            });
            Q4E_ST(4);
            m2_wait(&f_l, 1);
            Q4E_ST(5);
            const float* lv = xs + 36 * pt;
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int t = 0; t < TT; ++t) U[n].acc[g][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float4 f[2][2], x4[TT];
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int4 q = U[n].q[g][k >> 2];
                        f[n][g] = s8x4d<DC>((uint32_t) ((k & 3) == 0 ? q.x : (k & 3) == 1 ? q.y : (k & 3) == 2 ? q.z : q.w));
                    }
#pragma unroll
                for (int t = 0; t < TT; ++t) x4[t] = *(const float4*) (lv + t * LP + 4 * k);
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int g = 0; g < 2; ++g)
#pragma unroll
                        for (int t = 0; t < TT; ++t) fma4(U[n].acc[g][t], f[n][g], x4[t]);
            }
            const int half = hf;
            const bool b0 = pt & 1, own = pr == 1 && pt == 1;
#pragma unroll 1
            for (unsigned n = 0;; ++n) {   // (they came long ago: li needs them all)
                bool ok = true;
#pragma unroll
                for (int t = 0; t < TT; ++t) ok = ok && come(U[0].r[t]) && come(U[1].r[t]);
                if (__all_sync(0xffffffffu, ok)) break;
                if (n == FLOW_TRIES) __trap();
                cols();
            }
#pragma unroll 1
            for (int n = 0; n < 2; ++n) {   // (joint_run's sums, line by line)
                const uint32_t sb = U[0].sc, sp = __shfl_xor_sync(0xffffffffu, sb, 1);
                float pp[2][TT], m[TT], tm[TT], gt[TT];
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float sf = h2f(((pt & 1) == g ? sb : sp) >> ((pt & 1) << 4));
#pragma unroll
                    for (int t = 0; t < TT; ++t) pp[g][t] = __fmul_rn(sf, U[0].acc[g][t]);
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
                if (own && (n == 0 || two)) {
                    unsigned* to = bf.mx + half * HX + U[0].i;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float v = m[t] * (1.f / HC);
                        to[t * N] = __float_as_uint(v);
                        mixed[t * N + U[0].i] = v;   // (for the experts, the draft model's taps, the attention's index)
                    }
                }
                U[0].sc = U[1].sc, U[0].wc = U[1].wc, U[0].i = U[1].i;
#pragma unroll
                for (int t = 0; t < TT; ++t) U[0].r[t] = U[1].r[t], U[0].acc[0][t] = U[1].acc[0][t], U[0].acc[1][t] = U[1].acc[1][t];
            }
        }
        m2_count(&c_b, lane);
        Q4E_ST(6);
        // ---- the next step's rows
        nx.hold(na, b, w, lane, bf.zero);
        Q4E_ST(7);
        m2_wait(&f_m, 1);
        Q4E_ST(8);
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (r0 < M) bf.lip[(t * LH + r0) * HC + s] = XNONE;
                if (r1 < M) bf.lip[(t * LH + r1) * HC + s] = XNONE;
            }
    } else {
        // ================================================================ B
        const int tb = tid - TA, wb = w - M2_A;
        // ---- the combine of 32 columns of a token, all four streams
        const int u = wb * NB + b, t0 = u >> 6, k0 = u & 63, col = 32 * k0 + lane;
        const bool cu = u < TT * 64;
        float pm = 0.f, ro[HC], q[HC];
        float4 ig = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int g = 0; g < HC; ++g) ro[g] = q[g] = 0.f;
        if (cu) {
            pm = part[t0 * N + col];
            ig = *(const float4*) (li + t0 * LH + LR);
#pragma unroll
            for (int g = 0; g < HC; ++g) ro[g] = res[t0 * D + g * N + col];
        }
        const float4* pw = (const float4*) (nw + s * N) + tb;   // the norm's weights at this thread's columns: 4 tb .. and 1024 + 4 tb ..
        const float4 nv[2] = {pw[0], pw[TB]};
        unsigned m0 = 0u;
        if (tb == 0) {
            m0 = bf.mf[b];
            f_x = 0, f_l = 0, f_m = 0, c_a = 0, c_b = 0, tk = NX::TK0;
        }
        __syncthreads();
        if (cu) {
            if (!SENT) xout[t0 * N + col] = pm;
            const float gt[HC] = {sigm(ig.x), sigm(ig.y), sigm(ig.z), sigm(ig.w)};
            unsigned th;
#pragma unroll 1
            for (unsigned n = 0;; ++n) {
                th = m2_cv(xin + t0 * N + col);
                if (__all_sync(0xffffffffu, come(th))) break;
                if (n == FLOW_TRIES) __trap();
            }
            Q4E_ST(11);
            const float f = (pm + __uint_as_float(th)) * 2.f;
#pragma unroll
            for (int g = 0; g < HC; ++g) {
                q[g] = fmaf(f, gt[g], ro[g]);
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
        Q4E_ST(12);

        // ---- the norms of all four streams, x of this block's
        constexpr int NI = 2 * TT;   // item j: token j >> 1, columns 1024 (j & 1) + 4 tb ..
        float* const xb = xs + 4 * tb + 4 * (tb >> 3);
        auto put = [&](int j, const float4& v) { *(float4*) (xb + (j >> 1) * KP + (j & 1) * (KP / 2)) = v; };
        uint4 xv[NI];
        {
            const uint4* px = (const uint4*) (bf.rnew + s * N) + tb;
            uint4 one[1];
            m2_poll(one, [&](uint4 (&v)[1]) { v[0] = m2_cv(px); });   // one word a thread looks out for the rest
            m2_poll(xv, [&](uint4 (&v)[NI]) {
#pragma unroll
                for (int j = 0; j < NI; ++j) v[j] = m2_cv(px + (j >> 1) * (D / 4) + (j & 1) * TB);
            });
        }
        if (wb < TT) {   // token wb: 8 lanes a stream, a chunk of 256 columns each: block_sum's second half
            uint4 pv[2];
            const uint4* pp = (const uint4*) (bf.prt + 8 * tb);
            m2_poll(pv, [&](uint4 (&v)[2]) { v[0] = m2_cv(pp), v[1] = m2_cv(pp + 1); });
            const float4 x = as_f4(pv[0]), y = as_f4(pv[1]);
            const float v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) a += __shfl_sync(0xffffffffu, v, (lane & 24) + k);
            if ((lane & 7) == 0) rsq[tb >> 3] = rsqrtf(a / N + eps);
        }
        m2_bar(1, TB);
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const float4 r = as_f4(xv[j]), v = nv[j & 1];
            const float rq = rsq[(j >> 1) * HC + s];
            put(j, make_float4(r.x * rq * v.x, r.y * rq * v.y, r.z * rq * v.z, r.w * rq * v.w));
        }
        m2_bar(1, TB);
        if (tb == 0) hf = (int) (m0 & 1u), f_x = 1;
        Q4E_ST(13);

        // ---- li: its four parts a row, silu; the next inject
        {
            m2_wait(&c_a, M2_A);   // (this block's own rows are done: the others' are about to be)
            uint4 v[TT];
            const uint4* pl = (const uint4*) bf.lip + tb;
            m2_poll(v, [&](uint4 (&v)[TT]) {
#pragma unroll
                for (int t = 0; t < TT; ++t) v[t] = m2_cv(pl + t * LH);
            });
            Q4E_ST(14);
            float* const lo = xs + tb + 4 * (tb >> 5);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 l = as_f4(v[t]);
                lo[t * LP] = silu(((l.x + l.y) + l.z) + l.w);
            }
            if (b == 0 && wb < TT) {
                uint4 i1[1];
                const uint4* pi = (const uint4*) bf.lip + wb * LH + LR + (lane & 3);
                m2_poll(i1, [&](uint4 (&v)[1]) { v[0] = m2_cv(pi); });
                const float4 l = as_f4(i1[0]);
                if (lane < HC) li[wb * LH + LR + lane] = ((l.x + l.y) + l.z) + l.w;
            }
            m2_bar(1, TB);
            if (tb == 0) f_l = 1;
        }
        Q4E_ST(15);

        // ---- mixed
        {
            const int half = hf;
            const uint4* pm2 = (const uint4*) (bf.mx + half * HX) + tb;
            m2_wait(&c_b, M2_A);
            Q4E_ST(16);
            m2_poll(xv, [&](uint4 (&v)[NI]) {
#pragma unroll
                for (int j = 0; j < NI; ++j) v[j] = m2_cv(pm2 + j * TB);
            });
            Q4E_ST(17);
#pragma unroll
            for (int j = 0; j < NI; ++j) put(j, as_f4(xv[j]));
            m2_bar(1, TB);
            if (tb == 0) f_m = 1;
            Q4E_ST(18);
            // everybody is through with the residual's words and its sums; the other half of mx was read by the launch before
            if (cu) {
#pragma unroll
                for (int g = 0; g < HC; ++g) res[t0 * D + g * N + col] = q[g], bf.rnew[t0 * D + g * N + col] = XNONE;
                if ((lane & 7) == 0) bf.prt[(t0 * HC + (lane >> 3)) * 64 + k0] = XNONE;
            }
            if (b < HX / 4 / TB) ((uint4*) (bf.mx + (1 - half) * HX))[b * TB + tb] = make_uint4(XNONE, XNONE, XNONE, XNONE);
            if (tb == 0) bf.mf[b] = m0 + 1u;
        }
        nx.begin(na, &tk, b, lane);
    }
    nx.run(na, xs, &tk, b, w, lane);
    Q4E_ST(9);
}
}  // namespace q4e
