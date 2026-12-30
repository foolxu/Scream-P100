// q4e_mix5.cuh (28 Dec 2026, 404 Engine): the exchange, the combine, the mixer and the next step in one launch, windows of 1 to 5 rows, the same bits as k_w_flow. q4e_mix4.cuh's shares of the
// work (a block owns 64 of every 512 columns and a seventh of the rows), made anew around what its time lines showed (bench/mb_mix5 -DQ4E_STAMP, 3 rows, 28 Dec):
//   - words that all 56 blocks ask for again and again take 2 to 3.4 us to get there, words with 8 readers 0.6: silu(li), the sums of squares and the word "my part of mixed is out" have a copy for
//     each group of eight blocks, and nobody looks for a word before its own block is through with that part
//   - an SM issues two instructions a clock whoever they are of: what the others wait for runs alone, the other warps stand at a barrier meanwhile
//   - code that runs for the first time costs a lone warp 4.4 clocks an instruction, and a jump more: no divisions with a slow way (a CAL also waits for every load of its warp), no loops over tokens
//     where lanes can hold them
//   - all loads of a warp share one counter: whoever uses one waits for all it has asked for by then. So rows come in units of 1 KB a warp (two rows, 16 bytes a lane of each), and the next unit is
//     asked for when the one before has come (m2_after), just before its dots. KN: where the units of the next part are asked for
//   Without an exchange in front (the first mixer behind an embedding): part and xin both point to zeros, xout null.
//   A launch's words: p, the parts of di's rows [token][260][lane 32][stream 4], cleared by the one warp that reads them; w, two halves: launch n writes half n & 1 and clears the other (its
//   readers have ended): a token's mixed [2048], silu(li) [7][256], sums of squares [7][4][64], and of token 0 the blocks that are through [8][64]
#pragma once
#include "q4e_mix3.cuh"
namespace q4e {
constexpr int M5_W = 20, M5_NB = JRG * HC, M5_R = 8, M5_G = M5_NB / M5_R, M5_MD = LR + HC, M5_PW = M5_MD * 128;   // warps, blocks, ranges of columns, groups of rows, di's rows a stream, words of a token's parts
constexpr int M5_OL = N, M5_OS = M5_OL + M5_G * LR, M5_OD = M5_OS + M5_G * HC * 64, M5_TW = M5_OD + 512;
static_assert(M5_NB == 56 && N == 2048 && LR == 256 && HC == 4 && M5_TW == 48 * 128, "k_w_mix5: the shares");
struct Mix5Buf {   // p [M2_T][M5_PW], w [2][M2_T][M5_TW]: XNONE at first; mf [56]: 0 at first (16 x launches made + the last one's tokens); rt [M2_T][D], lt [M2_T][HC]; zero: 0, which the compiler does not know
    unsigned *p, *w, *mf;
    float *rt, *lt;
    unsigned zero;
};
struct Mix5Next : Mix3Next {   // the next step, and how many of a block's warps share the rows of a dense product: (m5_warps)
    int wn;
};
// bench/mb_stream, mb_mix5 (28 Dec, MX_W): 6176 rows 19 or 20 warps, 4608 rows 14 to 16
__host__ __device__ constexpr int m5_warps(int M) { return M > 5376 ? 20 : 16; }
// KN, decimal digits from the right: when rows are asked for (a warp's 512 bytes are a load, two of them a unit; an SM has one queue to the memory, and small loads stand in it too)
//   NX  units of the next step on hand or under way when its dots begin (1 to 3)
//   A4  where the first of them is asked for: 0 behind li's sums, 1 / 2 with up's first / second unit; the others at the places after it, the last place behind all of mixed
//   PR  units of up's rows (0 to 2) that the warps with nothing to do before x is there ask for meanwhile
//   PC  1: di's rows one load at a time, 0: all four at once
//   CB  the combine's warps ask for di's rows 1 before they look for the other card's words, 0 behind the combine
//   UP  where the other warps ask for up's two units: 0 with di's first and second, 1 with the first and behind the parts, 2 with the second and behind the parts
#ifndef M5_KN
#define M5_KN 11211
#endif
#ifndef M5_P1   // clocks a warp stands before it looks for words for the first time (its own block has just written its part, and a word takes 500 clocks and more to get there)
#define M5_P1 250
#endif
#ifndef M5_P2   // and between two looks
#define M5_P2 250
#endif
// asks for the K words of 16 bytes until all of the warp's have come
template <int K, class F>
__device__ __forceinline__ void m5_poll(uint4 (&u)[K], F ask) {
    m2_pause(M5_P1);
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        ask(u);
        bool ok = true;
#pragma unroll
        for (int j = 0; j < K; ++j) ok = ok && come(u[j]);
        if (__all_sync(0xffffffffu, ok)) break;
        if (n == FLOW_TRIES) __trap();
        m2_pause(M5_P2);
    }
}
template <int OFF>
__device__ __forceinline__ uint32_t m5_ld1(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1 + %2];" : "=r"(v) : "l"(p), "n"(OFF));
    return v;
}
// stands here until v has come, and gives 0 (z: 0). ptxas counts the loads that are under way and lets a use wait until few enough are left (DEPBAR.LE SB5, n); behind a load that only some warps
// make (an if, a predicate) it can not know the count and lets everybody wait for the new load too. So: outside of any if, and for all that has been asked for before, ahead of such a load. And
// everybody must need the 0 for something (the place of x), or ptxas moves the wait into the if
__device__ __forceinline__ uint32_t m5_here(int v, uint32_t z) {
    uint32_t r;
    asm volatile("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(z));
    return r;
}
__device__ __forceinline__ float4 f4i(const int4& v) { return make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w)); }
// sigm of K numbers, the bits of 1.f / d as nvcc makes it: its quick way for every d below 2^126, and all K at once. (Its own code asks and jumps for each)
template <int K>
__device__ __forceinline__ void m5_sigm(const float (&x)[K], float (&y)[K]) {
    float d[K];
    bool big = false;
#pragma unroll
    for (int i = 0; i < K; ++i) d[i] = 1.f + __expf(-x[i]);
#pragma unroll
    for (int i = 0; i < K; ++i) {
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d[i]));
        y[i] = fmaf(r, -fmaf(d[i], r, -1.f), r);
        big = big || !(d[i] < 0x1p126f);
    }
    if (__builtin_expect(__any_sync(0xffffffffu, big), 0))
#pragma unroll
        for (int i = 0; i < K; ++i) y[i] = 1.f / d[i];
}

// silu of K numbers, the bits of v / d as nvcc makes it (its quick way, right to the last bit, for every pair away from the ends of the range), and all K at once
template <int K>
__device__ __forceinline__ void m5_silu(const float (&x)[K], float (&y)[K]) {
    float d[K];
    bool odd = false;
#pragma unroll
    for (int i = 0; i < K; ++i) d[i] = 1.f + __expf(-x[i]);
#pragma unroll
    for (int i = 0; i < K; ++i) {
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d[i]));
        r = fmaf(r, fmaf(-d[i], r, 1.f), r);
        float a = __fmul_rn(x[i], r);
        a = fmaf(r, fmaf(-d[i], a, x[i]), a);
        y[i] = fmaf(r, fmaf(-d[i], a, x[i]), a);
        odd = odd || !(fabsf(x[i]) > 0x1p-60f && d[i] < 0x1p60f);
    }
    if (__builtin_expect(__any_sync(0xffffffffu, odd), 0))
#pragma unroll
        for (int i = 0; i < K; ++i) y[i] = x[i] / d[i];
}

template <int TT, bool SENT = false, int KN = M5_KN, int DC = dc_of(TT)>
__global__ void __launch_bounds__(M5_W * 32) k_w_mix5(float* res, const float* nw, float eps, const int8_t* diq, const __half* did, int M, float* li, const int8_t* upq, const __half* upd, float* mixed,
                                                      const float* part, float* xout, unsigned* xin, Mix5Buf bf, Mix5Next na) {
    static_assert(TT >= 1 && TT <= M2_T, "k_w_mix5: windows of 1 to 5 tokens");
    constexpr int KP = N + N / 8, XP = 68, XS = 16 * XP, LP = LR + LR / 8, LH = LR + HC, NB = M5_NB, NW = M5_W * NB, NR = RW_ROWS, NS = RW_FH, TS = 12;   // TS: the first of the 8 warps that stage x
    constexpr int KS = (16 * TT + M5_W - 1) / M5_W;   // pieces of mixed (512 bytes) a warp stages at most
    constexpr int NX = KN % 10, A4 = KN / 10 % 10, PR = KN / 100 % 10, PC = KN / 1000 % 10, CB = KN / 10000 % 10, UP = KN / 100000 % 10;
    static_assert(NX >= 1 && NX <= 3 && A4 <= 2 && A4 + NX <= 4 && PR <= 2 && PC <= 1 && CB <= 1 && UP <= 2, "k_w_mix5: KN");
    static_assert(2 * TT <= TS && 2 * M5_W * M5_G >= M5_MD + M5_G, "k_w_mix5: the warps' shares");
    extern __shared__ __align__(16) float xs[];   // x [TT][stream 4][chunk 4][XP], behind it silu(li) [TT][LP]; then mixed [TT][KP]
    __shared__ int tk;
    __shared__ unsigned hf;
    static_assert((size_t) (TT * KP + 4) * 4 <= BLK_SM && XS + LP <= KP, "k_w_mix5: more shared memory than a block may take");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, m = b & (M5_R - 1), g = b >> 3;
    const bool rt = na.W != nullptr, cb = w < 2 * TT, sg = w >= TS, idle = !cb && !sg;
    const uint4 none = make_uint4(XNONE, XNONE, XNONE, XNONE);
    Q4E_ST(0);

    // ---- A. the inputs at this block's columns, the others asleep. Warps 2 t, 2 t + 1: token t, 4 columns a lane
    const int t0 = w >> 1, qi = (w & 1) * 32 + lane;
    int4 sig, spm, sro[HC];
    uint4 th;
    const uint4* px;
    unsigned m0;
    if (cb) {
        const uint32_t cB = ((uint32_t) (qi >> 4) << 11) | ((uint32_t) m << 8) | ((uint32_t) (qi & 15) << 4), o1 = (uint32_t) t0 * (N * 4) + cB, o2 = (uint32_t) t0 * (D * 4) + cB;
        px = (const uint4*) ((const char*) xin + o1);
        const char* const pr = (const char*) res + o2;
        if (!CB) th = m2_cv(px);
        spm = m2_ld4<0>((const char*) part + o1);
        sro[0] = m2_ld4<0>(pr), sro[1] = m2_ld4<N * 4>(pr), sro[2] = m2_ld4<N * 8>(pr), sro[3] = m2_ld4<N * 12>(pr);
        sig = m2_ld4<LR * 4>(li + t0 * LH);
        m0 = m5_ld1<0>(bf.mf + b);
    }
    __syncthreads();
    Q4E_ST(1);

    // ---- di: a warp two rows of all four streams; a lane stream ds, half dh of the chunks, 16 columns of a chunk in each of two chunks (units)
    const int ds = lane >> 3, dh = (lane >> 2) & 1, di4 = lane & 3, r0 = g + M5_G * 2 * w, r1 = r0 + M5_G;
    int4 dq[2][2];
    uint32_t dw;
    auto ask_di = [&](auto pace) {
        const int a0 = min(r0, M - 1), a1 = min(r1, M - 1);   // (a mixer in front of a head has no rows for the next inject: its last row again, nobody uses what comes out)
        const int8_t* const p = diq + 1024 * dh + 64 * m + 16 * di4;
        const int8_t *const p0 = p + (size_t) (a0 * HC + ds) * N, *const p1 = p + (size_t) (a1 * HC + ds) * N;
        dw = m5_ld1<0>((const uint32_t*) did + ((di4 >> 1 ? a1 : a0) * HC + ds) * (N >> 6) + 8 * (2 * dh + (di4 & 1)) + m);   // two scales: this range's two blocks of 32 columns in one chunk
        dq[0][0] = m2_ld4<0>(p0);
        if constexpr (decltype(pace)::value) {
            dq[1][0] = m2_ld4<0>(m2_after(p1, (uint32_t) dq[0][0].x, bf.zero));
            dq[0][1] = m2_ld4<512>(m2_after(p0, (uint32_t) dq[1][0].x, bf.zero));
            dq[1][1] = m2_ld4<512>(m2_after(p1, (uint32_t) dq[0][1].x, bf.zero));
        } else dq[1][0] = m2_ld4<0>(p1), dq[0][1] = m2_ld4<512>(p0), dq[1][1] = m2_ld4<512>(p1);
    };
    const std::integral_constant<int, 0> c_0;
    const std::integral_constant<int, 1> c_1;
    const std::integral_constant<int, PC> c_pc;

    // ---- up's rows for two columns of mixed: 16 lanes a column (cl), a lane a pair of streams (pr) and a part of 32 (pt)
    const int cl = lane >> 4, pr = (lane >> 3) & 1, pt = lane & 7, st = 2 * pr + (pt & 1), up = g + M5_G * w;
    const bool hu = up < N / M5_R / 2;
    const int uc = 2 * (hu ? up : 0) + cl, ucol = 512 * (uc >> 6) + 64 * m + (uc & 63);
    int4 uq[2][2];
    uint32_t usc;   // two scales in a word: lanes pt and pt ^ 1 hold those of parts pt & 6 and pt | 1, the even one of the pair's first stream, the odd one of its second
    auto ask_up = [&](auto h, uint32_t v) {   // a unit, once v has come
        constexpr int H = decltype(h)::value;
        const int8_t* const p = m2_after(upq + (size_t) (2 * pr * N + ucol) * LR + 32 * pt, v, bf.zero);
        uq[0][H] = m2_ld4<16 * H>(p), uq[1][H] = m2_ld4<16 * H + N * LR>(p);
        if (H == 0) usc = m5_ld1<0>(m2_after((const uint32_t*) upd + (size_t) (st * N + ucol) * (LR >> 6) + (pt >> 1), v, bf.zero));
    };

    // ---- B. the combine and the sums of squares of its eight chunks of 32 columns a stream; meanwhile rows of di for the warps that have no part in the next two steps
    const int ss = (w - TS) >> 1, sq = ((w - TS) & 1) * 32 + lane;   // the 8 warps that stage x: a stream and 4 columns a lane
    int4 snv;
    if (cb) {
        if (!SENT && xout && g == t0) *(int4*) (xout + t0 * N + 512 * (qi >> 4) + 64 * m + 4 * (qi & 15)) = spm;
        if (tid == 0) hf = m0;
        Q4E_ST(19);   // (the first word is there, and with it all of the warp's)
        const float4 ig = f4i(sig), pm = f4i(spm);
        const float gx[HC] = {ig.x, ig.y, ig.z, ig.w};
        float gt[HC];
        m5_sigm(gx, gt);
        if (CB) {   // (the other card's words are still on their way: rows meanwhile, and the look for the words behind them)
            ask_di(c_0);
            th = m2_cv(px);
        }
#pragma unroll 1
        for (unsigned n = 0; !__all_sync(0xffffffffu, come(th)); ++n) {
            if (n == FLOW_TRIES) __trap();
            th = m2_cv(px);
        }
        Q4E_ST(2);
        const float4 o = as_f4(th);
        const float f[4] = {(pm.x + o.x) * 2.f, (pm.y + o.y) * 2.f, (pm.z + o.z) * 2.f, (pm.w + o.w) * 2.f};
        float4 q[HC];
        float z[HC][4];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 r = f4i(sro[s]);
            q[s] = make_float4(fmaf(f[0], gt[s], r.x), fmaf(f[1], gt[s], r.y), fmaf(f[2], gt[s], r.z), fmaf(f[3], gt[s], r.w));
            z[s][0] = __fmul_rn(q[s].x, q[s].x), z[s][1] = __fmul_rn(q[s].y, q[s].y), z[s][2] = __fmul_rn(q[s].z, q[s].z), z[s][3] = __fmul_rn(q[s].w, q[s].w);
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
        unsigned* const Wc = bf.w + (size_t) ((m0 >> 4) & 1u) * M2_T * M5_TW;
        if (!h1) Wc[t0 * M5_TW + M5_OS + g * HC * 64 + (2 * h4 + h2) * 64 + 16 * (qi >> 4) + 2 * m + ((qi >> 3) & 1)] = __float_as_uint(v2);
#pragma unroll
        for (int s = 0; s < HC; ++s) *(float4*) (xs + t0 * XS + (4 * s + (qi >> 4)) * XP + 4 * (qi & 15) + 4 * ((qi & 15) >> 3)) = q[s];
        if (g == t0) {   // the new residual waits here until every block has read the old one
            float4* const p = (float4*) (bf.rt + t0 * D + 512 * (qi >> 4) + 64 * m + 4 * (qi & 15));
#pragma unroll
            for (int s = 0; s < HC; ++s) p[s * (N / 4)] = q[s];
        }
        Q4E_ST(3);
    } else {
        if (sg) snv = m2_ld4<0>(nw + ss * N + 512 * (sq >> 4) + 64 * m + 4 * (sq & 15));
        ask_di(c_pc);
    }
    if (tid == 0) tk = na.wn;
    __syncthreads();   // the new residual of this block's columns is in shared memory, their sums of squares are on their way
    const unsigned mh = hf;
    unsigned* const W = bf.w + (size_t) ((mh >> 4) & 1u) * M2_T * M5_TW;

    // ---- C. the norms and x: a warp half a stream, all tokens: 8 lanes a token, a chunk of 256 columns each: block_sum's second half
    if (sg) {
        constexpr int K4 = (TT + 3) / 4;
        const unsigned* const ps = W + M5_OS + (g * HC + ss) * 64 + 8 * (lane & 7);
        uint4 pv[2 * K4];
        m5_poll(pv, [&](uint4 (&v)[2 * K4]) {
#pragma unroll
            for (int k = 0; k < K4; ++k) {
                const uint4* const p = (const uint4*) (ps + min(4 * k + (lane >> 3), TT - 1) * M5_TW);
                v[2 * k] = m2_cv(p), v[2 * k + 1] = m2_cv(p + 1);
            }
        });
        Q4E_ST(4);
        const float4 nv = f4i(snv);
        float rq[4 * K4];
#pragma unroll
        for (int k = 0; k < K4; ++k) {
            const float4 x = as_f4(pv[2 * k]), y = as_f4(pv[2 * k + 1]);
            const float v = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
            float e[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = __shfl_sync(0xffffffffu, v, (lane & 24) + i);
            float a = e[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) a += e[i];
            const float q = rsqrtf(a / N + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (4 * k + i < TT) rq[4 * k + i] = __shfl_sync(0xffffffffu, q, 8 * i);
        }
        float4* const p = (float4*) (xs + (4 * ss + (sq >> 4)) * XP + 4 * (sq & 15) + 4 * ((sq & 15) >> 3));
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4 r = p[t * (XS / 4)];
            p[t * (XS / 4)] = make_float4(r.x * rq[t] * nv.x, r.y * rq[t] * nv.y, r.z * rq[t] * nv.z, r.w * rq[t] * nv.w);
        }
    } else if (cb) {   // (behind the others' loads for the sums)
        if (!CB) m2_pause(120), ask_di(c_0);
    } else if (PR > 0 && hu) {
        ask_up(c_0, (uint32_t) dq[1][1].x);
        if (PR > 1) ask_up(c_1, (uint32_t) uq[1][0].x);
    }
    __syncthreads();   // x is there
    Q4E_ST(5);

    // ---- D. di's dots: k_gq8's lanes 4 m + di4
    {
        const uint32_t f0 = m5_here(dq[0][0].x | dq[1][0].x | dq[0][1].x | dq[1][1].x | (int) dw, bf.zero);
        const float* const xb = xs + (4 * ds + 2 * dh) * XP + 16 * di4 + 4 * (di4 >> 1) + (int) f0;
        float acc[2][2][TT];
        m2_each<2>([&](auto jj) {
            constexpr int j = decltype(jj)::value;
            if (j == (UP == 2) && hu && !(PR > 0 && idle)) ask_up(c_0, f0);
            if (j == 1 && UP == 0 && hu && !(PR > 1 && idle)) ask_up(c_1, f0);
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
        });
        Q4E_ST(6);
        // a = fmaf(scale, sum, a) over the four chunks in turn: the lanes of chunks 0, 1 hand theirs to the lanes of 2, 3
        float* const po = (float*) bf.p + (r0 * 32 + 4 * m + di4) * HC + ds;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float s0 = h2f(__shfl_sync(0xffffffffu, dw, (lane & 28) + 2 * i) >> ((di4 >> 1) << 4)), s1 = h2f(__shfl_sync(0xffffffffu, dw, (lane & 28) + 2 * i + 1) >> ((di4 >> 1) << 4));
            const bool out = dh && (i ? r1 : r0) < M5_MD;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float h = __shfl_xor_sync(0xffffffffu, fmaf(s1, acc[i][1][t], fmaf(s0, acc[i][0][t], 0.f)), 4);
                const float v = fmaf(s1, acc[i][1][t], fmaf(s0, acc[i][0][t], h));
                if (out) po[t * M5_PW + i * M5_G * 128] = v;
            }
        }
    }
    Q4E_ST(7);

    __syncthreads();   // (this block's parts are on their way)

    // ---- E. li: a (token, row) a warp: warp_sum over the 32 parts, every step a lane keeps half of what it has; the four streams; silu. The last four rows: the next inject
    {
        auto one = [&](int n) {
            const int t = n / M5_MD, r = n - t * M5_MD;
            uint4* const pl = (uint4*) (bf.p + t * M5_PW) + r * 32 + lane;
            uint4 u[1];
            m5_poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
            Q4E_ST(8);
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
                if (lane < M5_G) W[t * M5_TW + M5_OL + lane * LR + r] = __float_as_uint(y);
            } else if (lane == 0) bf.lt[t * HC + r - LR] = l;
            *pl = none;
        };
        const int n = w * NB + b;
        if (n < TT * M5_MD) one(n);
        if (TT == 5 && n + NW < TT * M5_MD) one(n + NW);
    }
    if (UP > 0 && hu && !(PR > 1 && idle)) ask_up(c_1, 0u);
    Q4E_ST(9);
    // ---- the next step's rows. Item w NB + b: a pair of rows, or a router row / a pair of the shared expert's gate and up
    int it = w * NB + b;
    const bool hn = rt ? it < NR + NS : w < na.wn, rr = rt && it < NR;
    M3Pair R;
    uint32_t sn[2];
    auto ask_pair = [&](auto u, int i, uint32_t v, bool real) {   // unit u (a chunk of 512 columns) of item i's two rows, with unit 0 the scales of both. Not real: the matrix's first words for all lanes
        constexpr int U = decltype(u)::value;
        const uint32_t r = rt ? i - NR : 2 * i, st2 = rt ? NS : 1;
        const int4 *p0 = (const int4*) na.q, *p1 = p0;
        if (real) p0 += (size_t) r * (N / 16) + lane, p1 = p0 + st2 * (N / 16);
        R.q[0][U] = m2_ld4<512 * U>(m2_after(p0, v, bf.zero)), R.q[1][U] = m2_ld4<512 * U>(m2_after(p1, v, bf.zero));
        if (U == 0) {
            const uint32_t *d0 = (const uint32_t*) na.d, *d1 = d0;
            if (real) d0 += (size_t) r * (N >> 6) + lane, d1 = d0 + st2 * (N >> 6);
            sn[0] = m5_ld1<0>(m2_after(d0, v, bf.zero)), sn[1] = m5_ld1<0>(m2_after(d1, v, bf.zero));
        }
    };
    auto ask_nx = [&](auto u, uint32_t v) {   // unit u of this warp's first item
        constexpr int U = decltype(u)::value;
        if (rr) {
            const uint2* const pw = m2_after((const uint2*) na.W + (size_t) it * (N / 4) + lane, v, bf.zero);
            const uint2 a = m2_ld2<1024 * U>(pw), c = m2_ld2<1024 * U + 256>(pw), d = m2_ld2<1024 * U + 512>(pw), e = m2_ld2<1024 * U + 768>(pw);
            R.q[U >> 1][2 * (U & 1)] = make_int4((int) a.x, (int) a.y, (int) c.x, (int) c.y), R.q[U >> 1][2 * (U & 1) + 1] = make_int4((int) d.x, (int) d.y, (int) e.x, (int) e.y);
        } else ask_pair(u, it, v, true);
    };

    auto place = [&](auto k, uint32_t v) {   // place k in the order above: what is asked for there
        constexpr int u = decltype(k)::value - A4;
        if constexpr (u >= 0 && u < NX) if (hn) ask_nx(std::integral_constant<int, u>{}, v);
    };
    const std::integral_constant<int, 2> c_2;
    const std::integral_constant<int, 3> c_3;
    if (w < M5_W - 2 * TT) place(c_0, 0u);
    __syncthreads();   // (this block's li too)
    if (w >= M5_W - 2 * TT) {
        const int tl = (w - (M5_W - 2 * TT)) >> 1;
        const uint4* const pl = (const uint4*) (W + tl * M5_TW + M5_OL + g * LR) + qi;
        uint4 u[1];
        m5_poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pl); });
        Q4E_ST(10);
        *(uint4*) (xs + TT * XS + tl * LP + 4 * qi + 4 * (qi >> 3)) = u[0];
        place(c_0, 0u);
    }
    __syncthreads();   // silu(li) is there
    Q4E_ST(11);

    // ---- G. mixed at two columns (joint_run's sums, line by line)
    if (hu) {
        const uint32_t f0 = m5_here(uq[0][0].x | uq[1][0].x | uq[0][1].x | uq[1][1].x | (int) usc, bf.zero);
        const float* const lv = xs + TT * XS + 36 * pt + (int) f0;
        float acc[2][TT];
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[e][t] = 0.f;
        m2_each<2>([&](auto hh) {
            constexpr int h = decltype(hh)::value;
            place(std::integral_constant<int, h + 1>{}, f0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 f[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int4 c = uq[e][h];
                    f[e] = s8x4d<DC>((uint32_t) (k == 0 ? c.x : k == 1 ? c.y : k == 2 ? c.z : c.w));
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (lv + t * LP + 16 * h + 4 * k);
#pragma unroll
                    for (int e = 0; e < 2; ++e) fma4(acc[e][t], f[e], x4);
                }
            }
        });
        Q4E_ST(12);
        // the eight parts' tree; every step a lane keeps half of what it has: first one of the two streams, then of the tokens. K4 tokens a lane are left
        constexpr int I2 = (TT + 1) / 2, K4 = (I2 + 1) / 2;
        const bool b0 = pt & 1, b1 = pt & 2, b2 = pt & 4;
        const uint32_t sp = __shfl_xor_sync(0xffffffffu, usc, 1);
        float pp[2][TT], v1[TT], v2[I2], v3[K4], gt[K4], tm[K4], y[K4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float sf = h2f(((pt & 1) == e ? usc : sp) >> ((pt & 1) << 4));
#pragma unroll
            for (int t = 0; t < TT; ++t) pp[e][t] = __fmul_rn(sf, acc[e][t]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) v1[t] = __fadd_rn(b0 ? pp[1][t] : pp[0][t], __shfl_xor_sync(0xffffffffu, b0 ? pp[0][t] : pp[1][t], 1));
#pragma unroll
        for (int i = 0; i < I2; ++i) {
            const float lo = v1[2 * i], hi = v1[2 * i + 1 < TT ? 2 * i + 1 : 2 * i];
            v2[i] = __fadd_rn(b1 ? hi : lo, __shfl_xor_sync(0xffffffffu, b1 ? lo : hi, 2));
        }
#pragma unroll
        for (int k = 0; k < K4; ++k) {
            const float lo = v2[2 * k], hi = v2[2 * k + 1 < I2 ? 2 * k + 1 : 2 * k];
            v3[k] = __fadd_rn(b2 ? hi : lo, __shfl_xor_sync(0xffffffffu, b2 ? lo : hi, 4));
        }
        m5_sigm(v3, gt);
        const float* const xc = xs + (4 * st + (uc >> 6)) * XP + (uc & 63) + 4 * ((uc & 63) >> 5);   // (x: the new residual times the norm times this column's weight)
        auto tok = [&](int k) { return min(2 * min(2 * k + (int) b2, I2 - 1) + (int) b1, TT - 1); };
#pragma unroll
        for (int k = 0; k < K4; ++k) tm[k] = xc[tok(k) * XS], y[k] = fmaf(tm[k], gt[k], 0.f);
#pragma unroll
        for (int e = 1; e < HC; ++e)
#pragma unroll
            for (int k = 0; k < K4; ++k) {
                const float q = fmaf(tm[k], gt[k], __shfl_up_sync(0xffffffffu, y[k], e == 2 ? 7 : 1));
                if (st == e) y[k] = q;
            }
        if (st == HC - 1)
#pragma unroll
            for (int k = 0; k < K4; ++k) {
                const float q = y[k] * (1.f / HC);
                const int t = tok(k);
                W[t * M5_TW + ucol] = __float_as_uint(q);
                mixed[t * N + ucol] = q;   // (for the experts, the draft model's taps, the attention's index)
            }
    } else place(c_1, 0u), place(c_2, 0u);
    Q4E_ST(13);
    __syncthreads();   // this block's words of mixed are on their way, everybody is through with x and li
    if (w == 0) {      // one warp looks for the blocks that are through
        if (lane < M5_G) W[M5_OD + lane * 64 + b] = 0u;
        const uint4* const pd = (const uint4*) (W + M5_OD + g * 64) + min(lane, NB / 4 - 1);
        uint4 u[1];
        m5_poll(u, [&](uint4 (&v)[1]) { v[0] = m2_cv(pd); });
        Q4E_ST(14);
    }
    __syncthreads();

    // ---- H. all of mixed
    {
        uint4 u[KS];
        auto src = [&](int k) { const int n = w + k * M5_W; return (const uint4*) (W + (n >> 4) * M5_TW) + (n & 15) * 32 + lane; };
        auto got = [&](int k) { return w + k * M5_W < 16 * TT; };
#pragma unroll
        for (int k = 0; k < KS; ++k) u[k] = got(k) ? m2_cv(src(k)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (unsigned n = 0;; ++n) {
            bool ok = true;
#pragma unroll
            for (int k = 0; k < KS; ++k) ok = ok && come(u[k]);
            if (__all_sync(0xffffffffu, ok)) break;
            if (n == FLOW_TRIES) __trap();
#pragma unroll
            for (int k = 0; k < KS; ++k)
                if (got(k)) u[k] = m2_cv(src(k));
        }
        place(c_3, 0u);
        Q4E_ST(15);
#pragma unroll
        for (int k = 0; k < KS; ++k)
            if (got(k)) {
                const int n = w + k * M5_W, c = 4 * ((n & 15) * 32 + lane);
                *(uint4*) (xs + (n >> 4) * KP + c + 4 * (c >> 5)) = u[k];
            }
    }
    __syncthreads();   // mixed is there
    Q4E_ST(16);

    // ---- I. the next step: with the dots of unit j unit j + NX is asked for
    if (rr) {   // a router row: m3_router_dots with the units that are not here yet
        float v[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t] = 0.f;
        const float* const xb = xs + 4 * lane + 4 * (lane >> 3);
        m2_each<4>([&](auto cc) {
            constexpr int c = decltype(cc)::value;
            const uint32_t f0 = m5_here(R.q[c >> 1][2 * (c & 1)].x | R.q[c >> 1][2 * (c & 1)].z | R.q[c >> 1][2 * (c & 1) + 1].x | R.q[c >> 1][2 * (c & 1) + 1].z, bf.zero);
            const float* const xc = xb + (int) f0;
            if constexpr (c + NX < 4) ask_nx(std::integral_constant<int, c + NX>{}, f0);
            float s[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) s[t] = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int4 q = R.q[c >> 1][2 * (c & 1) + (u >> 1)];
                const float4 f = bf4(u & 1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y));
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 z = *(const float4*) (xc + t * KP + 576 * c + 144 * u);
                    s[t] = __fadd_rn(s[t], fmaf(f.w, z.w, fmaf(f.z, z.z, fmaf(f.x, z.x, __fmul_rn(f.y, z.y)))));
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) v[t] = __fadd_rn(v[t], s[t]);
        });
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int t = 0; t < TT; ++t) v[t] += __shfl_xor_sync(0xffffffffu, v[t], o);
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
            if (!rt) nx = m3_ticket(&tk, lane) * NB + b, more = 2 * nx < na.M;   // (one counter for the whole card: 5 to 8 us slower, bench/mb_stream)
            float a[2][TT], v[TT];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
            m2_each<4>([&](auto jj) {
                constexpr int j = decltype(jj)::value;
                const uint32_t f0 = m5_here(R.q[0][j].x | R.q[1][j].x | (j ? 0 : (int) (sn[0] | sn[1])), bf.zero);
                const float* const xj = xb + (int) f0;
                if (j == 0) R.sc[0] = sn[0], R.sc[1] = sn[1];
                if constexpr (j + NX < 4) ask_pair(std::integral_constant<int, j + NX>{}, it, f0, true);
                else ask_pair(std::integral_constant<int, j + NX - 4>{}, nx, f0, more);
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
                        const float4 x4 = *(const float4*) (xj + 576 * j + t * KP + 4 * k);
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
            it = nx;
        }
    }
    Q4E_ST(17);
    if (rt && w == M5_W - 1 && b >= NB - TT) {   // (its warp has no item)
        const int t = NB - 1 - b;
        m3_picks(na.lg + t * (NR - 1) + lane, lane, na.sel + 8 * t, na.wsel + 8 * t);
    }

    // ---- J. what had to wait until every block had read it: the residual, the inject, the other card's words; the other half's words are cleared
    {
        const int n = w * NB + b;
        if (n < TT * 64) ((float4*) res)[n * 32 + lane] = ((const float4*) bf.rt)[n * 32 + lane];   // (512 bytes a warp: token n / 64)
        if (n < TT * 16 && (const void*) xin != (const void*) part) ((uint4*) xin)[n * 32 + lane] = none;
        if (w == 1 && b == 0 && lane < TT * HC) li[(lane >> 2) * LH + LR + (lane & 3)] = bf.lt[lane];
        uint4* const old = (uint4*) (bf.w + (size_t) (~(mh >> 4) & 1u) * M2_T * M5_TW);
        const int no = (int) (mh & 15u) * (M5_TW / 128);
#pragma unroll 1
        for (int k = n; k < no; k += NW) old[k * 32 + lane] = none;
        if (tid == M5_W * 32 - 1) bf.mf[b] = ((mh >> 4) + 1u) * 16u + TT;
    }
    Q4E_ST(18);
    Q4E_ST_SYNC();
}
}  // namespace q4e
