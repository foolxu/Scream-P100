// q4e_head.cuh (28 Dec 2026, 404 Engine): the two output heads in two steps (switch `qhead`). A window asks the output matrix one question a row: which word wins? Most rows are nowhere near.
//   1. every row against a copy of the matrix in 4 bits a weight, one scale a row (1 KB a row where the file has 1.7), in half precision: the P100 does two such FMAs in the slot of one, and the bits of
//      a weight are a half already (n 2^-24, a subnormal: a mask is all the decoding there is). It gives c with |c - logit| <= E = |x| |w - w4|, Cauchy and Schwarz, |w - w4| computed when the copy is made
//   2. every block computes the logit of its row with the largest c, all blocks of both cards meet, L is the largest of these: a row with c + E < L can not win. (Each card by itself: the one without
//      the winner had thousands of rows left and took 370 - 610 us, the other 260.) What is left (28 Dec, 4,172 rows out of nine replies: half the time under 40 of the 248,320, one in ten over 760, the
//      most 30,000) gets the file's weights and the stock's sums, in its order: the winner's logit and the winner are the stock's bits
//   E covers what the 4 bits leave out; the half precision's own rounding is covered by QH_SLACK (measured: the largest error ever seen is a quarter of E)
//   The draft head (DRAFT): 2 bits, E a quarter of the bound (a draft may be wrong, the window checks it), and the sum of exp over the words that are not computed exactly comes from their c
// With the reply's noise (q4e_noise.hpp) the winner is that of l + T G; the logits themselves are not kept: who needs them asks k_w_head for them (q4e.cu, need_logits)
#pragma once
#include "q4e_couple.cuh"
#include "q4e_mix5.cuh"
namespace q4e {
constexpr int QH_NB = 56, QH_W = 14, QH_T = 5, QH_G = 32, QH_CAP = 90;   // blocks, warps a block, tokens, rows a group (a lane a row), groups a block may take (5 tokens: 71)
constexpr float QH_SLACK = 1.05f, QH_FAR = 500.f, QH_DRAFT = 0.25f;   // |x| from which on the half precision may overflow: every row is then computed exactly
constexpr int QH_GR = 7;                                               // groups of eight blocks, each with its own copy of the words all blocks wait for
struct QhWords { unsigned *lo, *mf, *tk; float* sum; unsigned zero; unsigned *mine, *peer; };      // lo [2][QH_GR][QH_T][QH_NB]: XNONE at first; mf [QH_NB]: launches made; tk: groups given out, 0; sum [QH_T]: 0; mine [2][QH_GR][QH_T]: the other
                                                                       // card's largest, which writes it there, XNONE at first; peer: that card's `mine`
template <int BITS> constexpr int qh_chunks = 64 * BITS / 4;           // 16 bytes a row: 32 columns of 4 bits, 64 of 2

// ---------------------------------------------------------------- the copy: a block a row, a thread 32 columns
// P [group][chunk][row of 32][4 words]; se [row]: the scale, |w - copy|, the word's number (ids, null: the row)
template <int BITS>
__global__ void k_qh_pack(const uint8_t* W, int M, uint32_t* P, float4* se, const int* ids, int r0, int word) {   // from row r0 on; word: this row's (-1: by ids)
    constexpr int CW = 128 / BITS, HALF = 1 << (BITS - 1);
    const int r = r0 + blockIdx.x, i = threadIdx.x;   // 64 threads
    __shared__ float acc[64];
    const uint8_t* b = W + (size_t) min(r, M - 1) * (N / 256) * Q6K_SB + (i >> 3) * Q6K_SB;
    const int j = i & 7, h = j >> 2, k = j & 3;
    const float d = __half2float(*(const __half*) (b + 208));
    float v[32];
    for (int l = 0; l < 32; ++l) {
        const int lo = b[64 * h + 32 * (k & 1) + l] >> ((k >> 1) * 4) & 15, hi = b[128 + 32 * h + l] >> (2 * k) & 3;
        v[l] = d * (float) (int8_t) b[192 + 2 * j + (l >> 4)] * (float) ((lo | hi << 4) - 32);
    }
    auto total = [&](float x) {
        acc[i] = x;
        __syncthreads();
        float s = 0.f;
        for (int n = 0; n < 64; ++n) s += acc[n];
        __syncthreads();
        return s;
    };
    float q = 0.f;
    for (int l = 0; l < 32; ++l) q += v[l] * v[l];
    const float sd = sqrtf(total(q) / N);
    float be = 1e30f, bs = 1.f;
    auto level = [&](float x, float s) { return min(2 * HALF - 1, max(0, (int) floorf(x / s) + HALF)); };
    for (int t = 0; t < 24 && sd > 0.f; ++t) {
        const float s = sd * (BITS == 4 ? .25f : .8f) * (1.f + .03f * t);
        float e = 0.f;
        for (int l = 0; l < 32; ++l) { const float y = v[l] - s * ((float) level(v[l], s) - HALF + .5f); e += y * y; }
        e = total(e);
        if (e < be) be = e, bs = s;
    }
    if (!(sd > 0.f)) be = bs * bs * .25f * N;
    uint32_t o[4] = {0u, 0u, 0u, 0u};
    for (int l = 0; l < 32; ++l) {
        const int c = 32 * i + l, a = c & (CW - 1), u = a & (32 / BITS - 1);   // column of the chunk, of the word: the pair's halves are neighbours
        o[a / (32 / BITS)] |= (uint32_t) level(v[l], bs) << (16 * (u & 1) + BITS * (u >> 1));
    }
    uint32_t* const p = P + ((size_t) (r / QH_G) * qh_chunks<BITS> * QH_G + (32 * i / CW) * QH_G + r % QH_G) * 4;
    if (r < M) {
        if (BITS == 4) for (int n = 0; n < 4; ++n) p[n] = o[n];
        else p[2 * (i & 1)] = o[2 * (i & 1)], p[2 * (i & 1) + 1] = o[2 * (i & 1) + 1];
        if (i == 0) se[r] = make_float4(bs, sqrtf(be) * 1.00001f, __int_as_float(word >= 0 ? word : ids ? ids[r] : r), 0.f);
    }
}

// ---------------------------------------------------------------- the launch
__device__ __forceinline__ uint32_t qh_fma2(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530   // Maxwell and Kepler have no f16 arithmetic: q4e_sm52.cuh's stand-in, compiled there and never run (56 SMs only)
    const half2 d = __hfma2(*(const half2*) &a, *(const half2*) &b, *(const half2*) &c);
    return *(const uint32_t*) &d;
#else
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#endif
}
__device__ __forceinline__ float qh_flush(uint32_t a) {   // both halves' sum
    const half2 h = *(const half2*) &a;
    return __low2float(h) + __high2float(h);
}
// a token's x lies in shared memory as halves, the pairs of a word's columns divided by the power of two that their place in the word brings
template <int BITS> __device__ __forceinline__ float qh_fac(int pair) { return BITS == 4 ? (pair & 1 ? 8.f : 128.f) : 128.f / (float) (1 << 2 * (pair < 5 ? pair : pair - 5)); }
template <int BITS, int P> __device__ __forceinline__ uint32_t qh_bits(uint32_t w, uint32_t w2) {   // pair P of a word, its later ones out of the word moved down
    if constexpr (BITS == 4) return (P < 2 ? w : w2) & (0x000F000Fu << (4 * (P & 1)));
    else return (P < 5 ? w : w2) & (0x00030003u << (2 * (P < 5 ? P : P - 5)));
}
// a logit to within 1e-3, a warp a row: 64 columns a lane
__device__ __forceinline__ float qh_logit(const uint8_t* W, int r, const float* x, int lane) {
    const uint8_t* const br = W + (size_t) r * (N / 256) * Q6K_SB;
    const float4* const xp = (const float4*) x + 16 * lane;
    float4 xv[16];
#pragma unroll
    for (int l = 0; l < 16; ++l) xv[l] = xp[l];
    int4 ql[2][2], qh[2][2];
    uint32_t sc[2], d[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int i = 2 * lane + m, j = i & 7, h = j >> 2, k = j & 3;
        const uint8_t* const p = br + (i >> 3) * Q6K_SB;
        ql[m][0] = m2_ld4<0>(p + 64 * h + 32 * (k & 1)), ql[m][1] = m2_ld4<16>(p + 64 * h + 32 * (k & 1)), qh[m][0] = m2_ld4<128>(p + 32 * h), qh[m][1] = m2_ld4<144>(p + 32 * h);
        sc[m] = *(const unsigned short*) (p + 192 + 2 * j), d[m] = *(const unsigned short*) (p + 208);
    }
    float y = 0.f;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int k = (2 * lane + m) & 3;
        float s[2] = {0.f, 0.f};
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int4 a = ql[m][l >> 4], b = qh[m][l >> 4];
            const int q = l >> 2 & 3, sh = 8 * (l & 3);
            const uint32_t u = q == 0 ? a.x : q == 1 ? a.y : q == 2 ? a.z : a.w, v = q == 0 ? b.x : q == 1 ? b.y : q == 2 ? b.z : b.w;
            const int n = (int) ((u >> (sh + 4 * (k >> 1)) & 15u) | (v >> (sh + 2 * k) & 3u) << 4) - 32;
            const float4 f = xv[8 * m + (l >> 2)];
            s[l >> 4] = fmaf((float) n, (l & 3) == 0 ? f.x : (l & 3) == 1 ? f.y : (l & 3) == 2 ? f.z : f.w, s[l >> 4]);
        }
        y += h2f(d[m]) * ((float) (int8_t) (sc[m] & 255u) * s[0] + (float) (int8_t) (sc[m] >> 8) * s[1]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
    return y;
}
__host__ __device__ constexpr int qh_max(int a, int b) { return a > b ? a : b; }
template <int TT, bool DRAFT>
struct QhShape {
    static constexpr int CAP = DRAFT ? QH_W : TT == 5 ? 71 : QH_CAP, RB = CAP * QH_G, KP = (N / 64) * 68;   // rows a block; head_rows' x
    static constexpr int U = TT * N * 2, LIST = qh_max(U + (TT + 1) * RB * 2 * (DRAFT ? 1 : 0) + (DRAFT ? 0 : TT * RB * 2), TT * KP * 4);   // bytes: behind x the rows' c (and E); the list of rows left over
    static constexpr size_t SM = LIST + RB * 2 + CAP * 2;   // (behind the list: which group lies in which place)
};
// P, se: the copy (NG groups); W: the file's rows, M of them; X [t][N]; out: k_w_head's (value, word) or k_d_head's (value, row, sum) a token; hx: x once more for need_logits (null: not)
template <int TT, bool DRAFT, int DC = 2>
__global__ void __launch_bounds__(QH_W * 32, 1) k_q_head(const uint32_t* P, const float4* se, const uint8_t* W, int M, int base, const float* X, float* out, float* hx, QhWords ws, unsigned long long* best,
                                                         unsigned* done, const int* pos, const NoiseKey* nk) {
    using S = QhShape<TT, DRAFT>;
    constexpr int BITS = DRAFT ? 2 : 4, CH = qh_chunks<BITS>, UN = CH / 2, NT = QH_W * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT, KP = S::KP, RB = S::RB, WC = 32 / BITS, NP = WC / 2;
    static_assert(TT <= QH_T && S::SM + 4 * qh_max(2 * QH_W * TT, 32 * TT) + 12 * TT + 16 <= BLK_SM, "k_q_head: more shared memory than a block may take");
    extern __shared__ __align__(16) float xs[];
    __shared__ float pool[qh_max(2 * QH_W * TT, 32 * TT)], nx[TT], x0[TT], lt[TT];   // pool: at first the squares and sums of x's sixteenths [2][token][16], later the warps' best values and rows
    float (*const sq)[16] = (float (*)[16]) pool, (*const mv)[TT] = (float (*)[TT]) pool;
    int (*const mi)[TT] = (int (*)[TT]) (pool + QH_W * TT);
    __shared__ unsigned left, slots;
    unsigned short* const gid = (unsigned short*) xs + S::LIST / 2 + RB;
    __shared__ bool last;
    unsigned short* const us = (unsigned short*) xs + S::U / 2;
    unsigned short* const list = (unsigned short*) xs + S::LIST / 2;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, NG = (M + QH_G - 1) / QH_G;
    Q4E_ST(0);
    const unsigned mh = ws.mf[b];
    unsigned* const lo = ws.lo + (size_t) (mh & 1u) * QH_GR * QH_T * QH_NB;
    const NoiseKey key = cp_key(nk);
    const int p0 = *pos;

    // ---- x as halves, its length and its sum
    auto group = [&](int g) { return (const int4*) P + (size_t) min(g, NG - 1) * CH * QH_G + lane; };
    int g = w * QH_NB + b, at = w;   // the warp's group and its place in the block; the first two are given, the others come from a counter of the card, drawn a group ahead
    int4 u[2][2];
    float4 v[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = min(tid + j * NT, NX - 1);
        v[j] = f4i(m2_ld4<0>(X + 4 * e));
    }
    u[0][0] = m2_ld4<0>(group(g)), u[0][1] = m2_ld4<QH_G * 16>(group(g));
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = tid + j * NT, c4 = e & 511, pr = 2 * c4 % NP;
        const bool on = e < NX;
        const float f0 = qh_fac<BITS>(pr), f1 = qh_fac<BITS>(pr + 1);
        if (on) ((half2*) xs)[2 * e] = __floats2half2_rn(v[j].x * f0, v[j].y * f0), ((half2*) xs)[2 * e + 1] = __floats2half2_rn(v[j].z * f1, v[j].w * f1);
        if (on && hx && b == 0) ((float4*) hx)[e] = v[j];
        float a = on ? v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w : 0.f, c = on ? v[j].x + v[j].y + v[j].z + v[j].w : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o), c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0 && on) sq[e >> 9][(e >> 5) & 15] = a, sq[TT + (e >> 9)][(e >> 5) & 15] = c;
    }
    __syncthreads();
    if (w < TT) {
        float a = sq[w][lane & 15], c = sq[TT + w][lane & 15];
#pragma unroll
        for (int o = 8; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o), c += __shfl_xor_sync(0xffffffffu, c, o);
        a = sqrtf(a);
        if (lane == 0) nx[w] = a < QH_FAR ? a * QH_SLACK * (DRAFT ? QH_DRAFT : 1.f) : INFINITY, x0[w] = c * (BITS == 4 ? 7.5f : 1.5f);
    }
    if (tid == 0) left = 0u, slots = 2 * QH_W;
    if (tid < S::CAP) gid[tid] = tid < QH_W && tid * QH_NB + b < NG ? tid * QH_NB + b : 0xFFFF;
    __syncthreads();
    Q4E_ST(1);

    // ---- 1. all rows against the copy, a warp a group of 32 at a time: the next 64 (128) columns are asked for when the last ones have come, just before their sums
    float lb[TT], nl[TT], xl[TT];   // (lb, li: the largest c and its row)
    int li[TT];
    NoiseRow z[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) lb[t] = -INFINITY, li[t] = b * QH_G, nl[t] = nx[t], xl[t] = x0[t], z[t] = noise_row(key, p0 + t + 1);
    int gn = g + QH_W * QH_NB, an = w + QH_W;   // the next one
    if (g < NG)
#pragma unroll 1
        for (;;) {
            const bool more = gn < NG;
            const int4 *pg = group(g), *pn = group(more ? gn : g);
            unsigned dr = 0x7FFFFFFFu;   // the one behind it
            int as = 0x7FFFFFFF;
            if (!DRAFT && more) {
                if (lane == 0) {
                    as = (int) atomicAdd(&slots, 1u);
                    if (as < S::CAP) dr = 2 * QH_W * QH_NB + atomicAdd(ws.tk, 1u);
                }
                if (lane == 0 && an < S::CAP) gid[an] = (unsigned short) gn;
            }
            const float4 sr = f4i(m2_ld4<0>(se + min(g * QH_G + lane, M - 1)));
            float s[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) s[t] = 0.f;
#pragma unroll 1
            for (int k = 0; k < UN; k += 2)
                m2_each<2>([&](auto jj) {
                    constexpr int J = decltype(jj)::value;
                    const uint32_t f0 = m5_here(u[J][0].x | u[J][1].x, ws.zero);
                    const int4* const q = (k + J + 1 < UN ? pg + (k + J + 1) * 2 * QH_G : pn) + (int) f0;
                    u[J ^ 1][0] = m2_ld4<0>(q), u[J ^ 1][1] = m2_ld4<QH_G * 16>(q);
                    uint32_t a[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) a[t] = 0u;
                    const uint4* const xb = (const uint4*) xs + (k + J) * WC;   // (16 bytes: 8 columns; a unit: 8 words)
                    m2_each<8>([&](auto cc) {
                        constexpr int C = decltype(cc)::value;
                        const int4 y = u[J][C >> 2];
                        const uint32_t wd = (uint32_t) ((C & 3) == 0 ? y.x : (C & 3) == 1 ? y.y : (C & 3) == 2 ? y.z : y.w), wh = wd >> (BITS == 4 ? 8 : 10);
                        m2_each<NP / 4>([&](auto hh) {
                            constexpr int H = decltype(hh)::value;
                            const uint32_t d0 = qh_bits<BITS, 4 * H>(wd, wh), d1 = qh_bits<BITS, 4 * H + 1>(wd, wh), d2 = qh_bits<BITS, 4 * H + 2>(wd, wh), d3 = qh_bits<BITS, 4 * H + 3>(wd, wh);
#pragma unroll
                            for (int t = 0; t < TT; ++t) {
                                const uint4 x4 = xb[t * (N / 8) + C * (NP / 4) + H];
                                a[t] = qh_fma2(d0, x4.x, a[t]), a[t] = qh_fma2(d1, x4.y, a[t]), a[t] = qh_fma2(d2, x4.z, a[t]), a[t] = qh_fma2(d3, x4.w, a[t]);
                            }
                        });
                    });
#pragma unroll
                    for (int t = 0; t < TT; ++t) s[t] += qh_flush(a[t]);
                });
            const int r = g * QH_G + lane, ia = at * QH_G + lane;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float e = sr.y * nl[t];
                float c = sr.x * fmaf(s[t], 131072.f, -xl[t]);
                if (key.temp > 0.f) c += key.temp * gumbel(z[t], base + __float_as_int(sr.z));
                if (!(e < 1e30f)) c = 0.f;   // (out of range: everything is left over)
                const float up = r >= M ? -INFINITY : DRAFT ? c : c + e + 1e-3f;
                us[t * RB + ia] = __half_as_ushort(__float2half_ru(up));
                if (r < M && c > lb[t]) lb[t] = c, li[t] = r;
            }
            if (DRAFT) us[TT * RB + ia] = __half_as_ushort(__float2half_ru(sr.y));
            if (!more) break;
            g = gn, at = an, gn = (int) __shfl_sync(0xffffffffu, dr, 0), an = __shfl_sync(0xffffffffu, as, 0);
        }
    Q4E_ST(2);

    // ---- 2. the largest logit of the blocks' own favourites
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float c2 = __shfl_xor_sync(0xffffffffu, lb[t], o);
            const int i2 = __shfl_xor_sync(0xffffffffu, li[t], o);
            if (c2 > lb[t] || (c2 == lb[t] && i2 < li[t])) lb[t] = c2, li[t] = i2;
        }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < TT; ++t) mv[w][t] = lb[t], mi[w][t] = li[t];
    __syncthreads();
    if (w < TT) {
        float m = lane < QH_W ? mv[lane][w] : -INFINITY;
        int r = lane < QH_W ? mi[lane][w] : 0x7FFFFFFF;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float c2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, r, o);
            if (c2 > m || (c2 == m && i2 < r)) m = c2, r = i2;
        }
        m = qh_logit(W, min(r, M - 1), X + (size_t) w * N, lane);   // (all blocks have a row: the first group of block b)
        if (key.temp > 0.f) m += key.temp * gumbel(noise_row(key, p0 + w + 1), base + (DRAFT ? __float_as_int(se[min(r, M - 1)].z) : r));
        m -= .01f;
        if (lane < QH_GR) lo[(lane * QH_T + w) * QH_NB + b] = __float_as_uint(m);
        const uint4* const pl = (const uint4*) (lo + ((b >> 3) * QH_T + w) * QH_NB) + min(lane, QH_NB / 4 - 1);
        uint4 y[1];
        m5_poll(y, [&](uint4 (&q)[1]) { q[0] = m2_cv(pl); });
        const float4 f = as_f4(y[0]);
        m = fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w));
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        unsigned* const pm = ws.mine + ((mh & 1u) * QH_GR + (b >> 3)) * QH_T + w;
        if ((b & 7) == 0 && lane == 0) ws.peer[((mh & 1u) * QH_GR + (b >> 3)) * QH_T + w] = __float_as_uint(m);
        unsigned q = m2_cv(pm);
#pragma unroll 1
        for (unsigned n = 0; !__all_sync(0xffffffffu, q != XNONE); ++n) {
            if (n == FLOW_TRIES) __trap();
            m2_pause(100u);
            q = m2_cv(pm);
        }
        m = fmaxf(m, __uint_as_float(q));
        if (lane == 0) lt[w] = m;
    }
    if (w < QH_T && (b & 7) == 0 && lane == 0) ws.mine[((~mh & 1u) * QH_GR + (b >> 3)) * QH_T + w] = XNONE;   // (between two of these launches the cards wait for each other's words many times)
    if (w < QH_T && lane < QH_GR) ws.lo[((size_t) (~mh & 1u) * QH_GR + lane) * QH_T * QH_NB + w * QH_NB + b] = XNONE;   // (the launch before has ended; it may have had more tokens)
    __syncthreads();
    Q4E_ST(3);

    // ---- the rows that are left
    float rest[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) rest[t] = 0.f, lb[t] = lt[t];
    const int mine = min((int) slots, S::CAP) * QH_G;   // (places that nobody filled: number 0xFFFF)
#pragma unroll 1
    for (int i = tid; i < mine; i += NT) {
        bool in = false;
        const float er = DRAFT ? __half2float(__ushort_as_half(us[TT * RB + i])) : 0.f;
        float c[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            c[t] = __half2float(__ushort_as_half(us[t * RB + i]));
            const float e = DRAFT ? fminf(er * nl[t], 1e30f) : 0.f;
            in = in || c[t] + e >= lb[t];
            if (DRAFT) c[t] = c[t] - lb[t] - .005f * e * e;   // (the copy's errors, sd a tenth of E, lift a mean of exp by half their square)
        }
        const int gg = gid[i >> 5];
        const bool real = gg != 0xFFFF && gg * QH_G + (i & 31) < M;
        in = in && real;
        if (in) list[atomicAdd(&left, 1u)] = (unsigned short) i;
        else if (DRAFT && real)
#pragma unroll
            for (int t = 0; t < TT; ++t) rest[t] += __expf(c[t]);
    }
    __syncthreads();
    const int n = (int) left;
#ifdef QH_COUNT
    if (tid == 0) atomicAdd(ws.mf + QH_NB, left);
#endif
    float bv[TT];
    int bi[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) bv[t] = -INFINITY, bi[t] = 0x7FFFFFFF;
    if (n > 0) {   // ---- the file's weights, the stock's sums
#pragma unroll
        for (int j = 0; j < NI; ++j) v[j] = f4i(m2_ld4<0>(X + 4 * min(tid + j * NT, NX - 1)));
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;   // k_w_head's order
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 68 * (4 * (c4 >> 6) + 2 * ((c4 >> 5) & 1) + ((c4 >> 3) & 1)) + 32 * ((c4 >> 4) & 1) + 4 * (c4 & 7)) = v[j];
        }
        __syncthreads();
        auto row = [&](int q) { const int i = list[q]; return (int) gid[i >> 5] * QH_G + (i & 31); };
        head_rows<TT, DC, false>(W, xs, n, w, QH_W, lane, [&](int q, const float (&a)[TT]) {
            if ((lane & 7) == 0 && q < n) {
                const int r = row(q);
                const int id = DRAFT && key.temp > 0.f ? __float_as_int(se[r].z) : base + r;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float y = a[t];
                    if (key.temp > 0.f) y += key.temp * gumbel(z[t], id);
                    if (DRAFT) rest[t] += __expf(y - lb[t]);
                    if (y > bv[t] || (y == bv[t] && r < bi[t])) bv[t] = y, bi[t] = r;
                }
            }
        }, row);
    }
    Q4E_ST(4);

    // ---- k_w_head's end: the best of the block, of the card
#pragma unroll
    for (int f = 16; f >= 1; f >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (DRAFT) rest[t] += __shfl_xor_sync(0xffffffffu, rest[t], f);
            if (f < 8) continue;
            const float v2 = __shfl_xor_sync(0xffffffffu, bv[t], f);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi[t], f);
            if (v2 > bv[t] || (v2 == bv[t] && i2 < bi[t])) bv[t] = v2, bi[t] = i2;
        }
    __syncthreads();   // (lt has been read)
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < TT; ++t) mv[w][t] = bv[t], mi[w][t] = bi[t], ((float*) list)[w * TT + t] = rest[t];
    __syncthreads();
    if (tid < TT) {
        float y = mv[0][tid], c = ((float*) list)[tid];
        int ix = mi[0][tid];
        for (int k = 1; k < QH_W; ++k) {
            c += ((float*) list)[k * TT + tid];
            if (mv[k][tid] > y || (mv[k][tid] == y && mi[k][tid] < ix)) y = mv[k][tid], ix = mi[k][tid];
        }
        const unsigned f = __float_as_uint(y + 0.f), kf = f >> 31 ? ~f : f | 0x80000000u;
        if (ix != 0x7FFFFFFF) atomicMax(best + tid, ((unsigned long long) kf << 32) | (unsigned long long) (0xFFFFFFFFu - (unsigned) ix));
        if (DRAFT) atomicAdd(ws.sum + tid, c);
    }
    if (tid == 0) ws.mf[b] = mh + 1u;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last) {
        __threadfence();
        if (tid < TT) {
            const unsigned long long k = __ldcg(best + tid);
            const unsigned kf = (unsigned) (k >> 32), f = kf >> 31 ? kf & 0x7FFFFFFFu : ~kf;
            const float y = k ? __uint_as_float(f) : lt[tid];   // (no row left: the winner is the other card's, and lt a little under it)
            const int ix = k ? (int) (0xFFFFFFFFu - (unsigned) k) : 0;
            if (DRAFT) out[3 * tid] = y, out[3 * tid + 1] = __int_as_float(ix), out[3 * tid + 2] = __ldcg(ws.sum + tid) * __expf(lt[tid] - y), ws.sum[tid] = 0.f;
            else out[2 * tid] = y, out[2 * tid + 1] = __int_as_float(base + ix);
            best[tid] = 0ull;
        }
        if (tid == 0) *done = 0u, *ws.tk = 0u;
    }
    Q4E_ST(5);
    Q4E_ST_SYNC();
}
}  // namespace q4e
