// m5n_atw.cuh (30 Dec 2026, evening): the attention of a window's T tokens past ITOP (2,048) positions, one launch a step for all of them. Until now each token had its own top-k, scores,
// weights and V sum, one behind the other and each on a part of the card (a window of three: ~415 us of a 570 us block). The same bits as m5n_att.cuh's kernels for each token.
// 31 Dec (SH = true): the same steps for a conversation of up to ITOP positions, where the keys are simply positions 0 .. n - 1: until now k_attn_T (a block a head and token, every one of them reading all
// keys and values by itself: 277 us a block at 1,500 positions, 2.2 ms a window). k_attn_T's bits: the same trees for a score, the same threads' sums of the weights, the values in the positions' order
#pragma once
#ifndef M5N_KRATKO
#include "m5n_att.cuh"
#endif
namespace m5n {
// ------------------------------------------------------------------ the lists: query q (a block, or a row of the grid) has the scores of positions 0 .. n0 + inc * q - 1 at score + q * ld
template <int M> __global__ void __launch_bounds__(1024) k_sel1_T(const float* __restrict__ score, size_t ld, int n0, int inc, int* __restrict__ list) {   // k_sel1; grid T
    __shared__ unsigned h[2048], ws[M][32], tot[M], st[2];
    const int t = threadIdx.x, n = n0 + inc * blockIdx.x;
    score += blockIdx.x * ld, list += (size_t) blockIdx.x * ITOP;
    unsigned key[M];
    int at[M];
#pragma unroll
    for (int i = 0; i < M; ++i) key[i] = i * 1024 + t < n ? fkey(score[i * 1024 + t]) : 0u;
    pick_keys<M>(key, ITOP, h, ws, tot, st, at);
#pragma unroll
    for (int i = 0; i < M; ++i)
        if (at[i] >= 0) list[at[i]] = i * 1024 + t;
}
// ------------------------------------------------------------------ k_attn_scl for T queries. A warp a key as there; the xor trees of 4 keys x 8 heads go together: a lane keeps one of two sums
// and hands on the half of the other that it does not need, so 32 sums take 31 shuffles, not 160, and end one in each lane. grid: any, 256 threads
// stage O of 32 xor trees at once, then the ones below it (x: the sums a lane holds). A template: with a loop over the stages the compiler kept x in memory
template <int O> __device__ __forceinline__ void half_trees(float* x, int lane) {
    const bool hi = lane & O;
#pragma unroll
    for (int m = 0; m < O; ++m) {
        const float keep = hi ? x[m + O] : x[m], send = hi ? x[m] : x[m + O];
        x[m] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
    if constexpr (O > 1) half_trees<O / 2>(x, lane);
}
// SH: n keys (positions 0 .. n - 1), list is not read; the rows past n - 1 of the last four are n - 1 again (k_ats_e leaves them out)
template <int T, bool SH = false> __global__ void __launch_bounds__(256) k_atw_s(const float* __restrict__ q, int ldq, const __half* __restrict__ K, const int* __restrict__ list, float* __restrict__ scl, float scale, int n = ITOP) {
    __shared__ float4 qs[T][QHC][2][32];   // q_h[lane + 32 j], j = 0 .. 3 and 4 .. 7
    constexpr int KU = 4;
    const int UQ = SH ? (n + KU - 1) / KU : ITOP / KU, UN = T * UQ;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    static_assert(QHC == 8 && HD == 256, "k_atw_s");
    int u = w * gridDim.x + blockIdx.x;
    const auto query = [&](int v) { return SH ? (v >= UQ) + (v >= 2 * UQ) + (v >= 3 * UQ) : v / UQ; };
    const auto names = [&](int v) {
        if (!SH) return *reinterpret_cast<const int4*>(list + (size_t) v * KU);
        const int i = (v - query(v) * UQ) * KU;
        return make_int4(i, min(i + 1, n - 1), min(i + 2, n - 1), min(i + 3, n - 1));
    };
    int4 p = u < UN ? names(u) : make_int4(0, 0, 0, 0);
    {
        float4 v[T][2];
#pragma unroll
        for (int a = 0; a < T; ++a)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float* r = q + (size_t) a * ldq + w * HD + 128 * k + lane;
                v[a][k] = make_float4(r[0], r[32], r[64], r[96]);
            }
#pragma unroll
        for (int a = 0; a < T; ++a)
#pragma unroll
            for (int k = 0; k < 2; ++k) qs[a][w][k][lane] = v[a][k];
    }
    __half kh[KU][8];
    const auto load = [&]() {
        const int pp[KU] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (int k = 0; k < KU; ++k)
#pragma unroll
            for (int j = 0; j < 8; ++j) kh[k][j] = K[(size_t) pp[k] * HD + lane + 32 * j];
    };
    if (u < UN) load();
    __syncthreads();
    while (u < UN) {
        const int a = query(u), i0 = (u - a * UQ) * KU, nu = u + 8 * gridDim.x;
        if (nu < UN) p = names(nu);
        float x[32], kv[KU][8];
#pragma unroll
        for (int k = 0; k < KU; ++k)
#pragma unroll
            for (int j = 0; j < 8; ++j) kv[k][j] = __half2float(kh[k][j]);
        if (nu < UN) load();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float4 qa = qs[a][h][0][lane], qb = qs[a][h][1][lane];
#pragma unroll
            for (int k = 0; k < KU; ++k) {
                float d = 0.f;
                d = fmaf(qa.x, kv[k][0], d), d = fmaf(qa.y, kv[k][1], d), d = fmaf(qa.z, kv[k][2], d), d = fmaf(qa.w, kv[k][3], d);
                d = fmaf(qb.x, kv[k][4], d), d = fmaf(qb.y, kv[k][5], d), d = fmaf(qb.z, kv[k][6], d), d = fmaf(qb.w, kv[k][7], d);
                x[8 * k + h] = d;
            }
        }
        half_trees<16>(x, lane);
        scl[((size_t) a * QHC + (lane & 7)) * ITOP + i0 + (lane >> 3)] = x[0] * scale;
        u = nu;
    }
}
// ------------------------------------------------------------------ k_attn_el2 for T queries, the largest score from the scores themselves. grid (QHC, T)
__global__ void __launch_bounds__(256) k_atw_e(const int* __restrict__ list, float* __restrict__ scl, float* __restrict__ sums) {
    __shared__ float red[32];
    __shared__ int head[256];
    __shared__ short nxt[ITOP];
    __shared__ float es[ITOP];
    constexpr int U = ITOP / 256;
    const int g = blockIdx.y * QHC + blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float* s = scl + (size_t) g * ITOP;
    list += (size_t) blockIdx.y * ITOP;
    float si[U], mx = -INFINITY;
    int r[U];
#pragma unroll
    for (int i = 0; i < U; ++i) si[i] = s[i * 256 + t], r[i] = list[i * 256 + t] & 255;
#pragma unroll
    for (int i = 0; i < U; ++i) mx = fmaxf(mx, si[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    head[t] = -1;
    __syncthreads();
    mx = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const float e = si[i] == -INFINITY ? 0.f : expf(si[i] - mx);
        es[i * 256 + t] = e, s[i * 256 + t] = e;
        nxt[i * 256 + t] = (short) atomicExch(&head[r[i]], i * 256 + t);
    }
    __syncthreads();
    int a = -1;
    for (int i = head[t]; i >= 0;) {
        const int nx = nxt[i];
        if (a < 0 || i < a) nxt[i] = (short) a, a = i;
        else {
            int c = a;
            while (nxt[c] >= 0 && nxt[c] < i) c = nxt[c];
            nxt[i] = nxt[c], nxt[c] = (short) i;
        }
        i = nx;
    }
    float sum = 0.f;
    for (int i = a; i >= 0; i = nxt[i]) sum += es[i];
    __syncthreads();
    sum = block_sum(sum, red);
    if (t == 0) sums[g] = sum;
}
// ------------------------------------------------------------------ SH's weights: query a (blockIdx.y) has the keys 0 .. n0 + a - 1, the entries behind them get weight 0. k_attn_T's sum: thread t takes
// keys t, t + 256, .. in turn. grid (QHC, T)
__global__ void __launch_bounds__(256) k_ats_e(int n0, float* __restrict__ scl, float* __restrict__ sums) {
    __shared__ float red[32];
    constexpr int U = ITOP / 256;
    const int g = blockIdx.y * QHC + blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, n = n0 + blockIdx.y;
    float* s = scl + (size_t) g * ITOP;
    float si[U], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < U; ++i) si[i] = s[i * 256 + t];
#pragma unroll
    for (int i = 0; i < U; ++i) {
        si[i] = i * 256 + t < n ? si[i] : -INFINITY;
        mx = fmaxf(mx, si[i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const float e = i * 256 + t < n ? expf(si[i] - mx) : 0.f;
        s[i * 256 + t] = e, sum += e;
    }
    sum = block_sum(sum, red);
    if (t == 0) sums[g] = sum;
}
// ------------------------------------------------------------------ k_attn_vx2 for T queries: 32 of the HD dims for HW of the heads a block. A warp of sums holds 4 heads (a thread two heads x two dims: four
// fmaf chains in the list's order, 6 clocks a row at best), its operands loaded three groups of 8 rows ahead; four warps bring the listed V rows and the weights through a ring of 4 tiles
// of 64 rows, four rows of a dim side by side. Tiles are handed over by counters, not barriers: those would wait for the loads under way. grid (HD / 32, QHC / HW, T), 32 (HW / 4 + 4) threads
// SH: the rows 0 .. n - 1 in place of a list's (those of the last tile past them are n - 1 again, with weight 0)
template <int HW, bool SH = false> __global__ void __launch_bounds__(HW == 4 ? 256 : 192) k_atw_v(const __half* __restrict__ V, const int* __restrict__ list, const float* __restrict__ es, const float* __restrict__ sums,
                                                                              float* __restrict__ out, int n = ITOP) {
    constexpr int R = 64, Q = R / 4, NS = 4, CW = HW / 4;   // rows a tile, tiles, quads a tile, tiles in the ring, warps of sums
    const int NT = SH ? (n + R - 1) / R : ITOP / R;
    __shared__ float4 vt[NS][Q][32];   // dim 8 o + j of quad q lies at 8 o + ((j + q) & 7): neither the writers (a dim of 8 quads at once) nor the readers (16 dims of a quad) meet in a bank
    __shared__ float4 et[NS][HW][Q];
    __shared__ __align__(8) int rdy[4], prog[4];   // tiles a loader warp has brought; tiles a warp of sums is done with for sure
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, d0 = blockIdx.x * 32, g0 = blockIdx.z * QHC + blockIdx.y * HW;
    list += (size_t) blockIdx.z * ITOP;
    if (threadIdx.x < 4) rdy[threadIdx.x] = 0, prog[threadIdx.x] = threadIdx.x < CW ? 0 : ITOP / R;
    __syncthreads();
    if (w < CW) {
        const int d = lane & 15, h = 4 * w + 2 * (lane >> 4);   // dims d and d + 16: neighbouring lanes read neighbouring words (no two of a bank)
        const float s0 = sums[g0 + h], s1 = sums[g0 + h + 1];
        float4 vv[4][2][2], ee[4][2][2];   // [group's names][quad][dim / head]
        float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
        const auto load = [&](int s, const float4* const* vb, const float4* eb, int g) {   // group g (8 rows) of a tile into names s
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) vv[s][j][i] = vb[(2 * g + j) & 7][(2 * g + j) * 32 + 16 * i], ee[s][j][i] = eb[i * Q + 2 * g + j];
        };
        const auto ready = [&]() {   // tiles in the ring so far
            const unsigned long long r = *reinterpret_cast<const volatile unsigned long long*>(rdy), q = *reinterpret_cast<const volatile unsigned long long*>(rdy + 2);
            const int a = min((int) r, (int) (r >> 32)), b = min((int) q, (int) (q >> 32));
            return a > b ? 2 * b + 1 : 2 * a;
        };
        const auto sum = [&](int s) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#define M5N_ST(c) acc[0][0] = fmaf(ee[s][j][0].c, vv[s][j][0].c, acc[0][0]), acc[0][1] = fmaf(ee[s][j][0].c, vv[s][j][1].c, acc[0][1]), \
                  acc[1][0] = fmaf(ee[s][j][1].c, vv[s][j][0].c, acc[1][0]), acc[1][1] = fmaf(ee[s][j][1].c, vv[s][j][1].c, acc[1][1])
                M5N_ST(x); M5N_ST(y); M5N_ST(z); M5N_ST(w);
#undef M5N_ST
            }
        };
        int have = 0;
        while (have < 1) have = ready();
        __threadfence_block();
        const float4 *vb[8], *eb = &et[0][h][0];
#pragma unroll
        for (int i = 0; i < 8; ++i) vb[i] = &vt[0][0][(d & 24) | ((d + i) & 7)];
        load(0, vb, eb, 0), load(1, vb, eb, 1), load(2, vb, eb, 2), load(3, vb, eb, 3);
#pragma unroll 1
        for (int k = 0; k < NT; ++k) {   // a tile a round, straight on: at a branch the loads under way would be waited for
            sum(0), load(0, vb, eb, 4);
            sum(1), load(1, vb, eb, 5);
            sum(2), load(2, vb, eb, 6);
            sum(3), load(3, vb, eb, 7);
            const int up = ((k + 1) & (NS - 1)) ? 1 : 1 - NS;
            eb += up * (int) (sizeof et[0] / 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) vb[i] += up * (int) (sizeof vt[0] / 16);
            if (have < k + 2 && k + 1 < NT) {
                do have = ready(); while (have < k + 2);
                __threadfence_block();   // (without it the compiler puts the loads below before the wait)
            }
            sum(0), load(0, vb, eb, 0);   // (past the end it reads what nobody uses)
            sum(1), load(1, vb, eb, 1);
            sum(2), load(2, vb, eb, 2);
            sum(3), load(3, vb, eb, 3);
            if (lane == 0) *const_cast<volatile int*>(&prog[w]) = k;   // tile k - 1 is used up: its loads lie before this round
        }
        out[(size_t) (g0 + h) * HD + d0 + d] = acc[0][0] / s0, out[(size_t) (g0 + h) * HD + d0 + d + 16] = acc[0][1] / s0;
        out[(size_t) (g0 + h + 1) * HD + d0 + d] = acc[1][0] / s1, out[(size_t) (g0 + h + 1) * HD + d0 + d + 16] = acc[1][1] / s1;
        return;
    }
    if (HW == 4 && !(w & 1)) return;   // an SM's two schedulers take the warps by turns: the loaders on the one without the sums
    const int lw = HW == 4 ? w >> 1 : w - CW, x = 32 * (lw & 1) + lane, qd = x >> 2, o = x & 3;   // a pair of warps a tile: a thread 4 rows x 8 dims, and the weights of 4 rows
    int k = lw >> 1;
    const auto names = [&](int t) {
        const int i = t * R + 4 * qd;
        return SH ? make_int4(min(i, n - 1), min(i + 1, n - 1), min(i + 2, n - 1), min(i + 3, n - 1)) : *reinterpret_cast<const int4*>(list + i);
    };
    int4 nm = names(k), n2 = names(k + 2);
    uint4 u[4], c[4];
    float4 e[CW], f[CW];
    const auto load = [&](int t) {
        const int r[4] = {nm.x, nm.y, nm.z, nm.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = *reinterpret_cast<const uint4*>(V + (size_t) r[i] * HD + d0 + 8 * o);
#pragma unroll
        for (int i = 0; i < CW; ++i) e[i] = *reinterpret_cast<const float4*>(es + (size_t) (g0 + 4 * i + (x >> 4)) * ITOP + t * R + 4 * (x & 15));
    };
    load(k);
#pragma unroll 1
    for (; k < NT; k += 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = u[i];
#pragma unroll
        for (int i = 0; i < CW; ++i) f[i] = e[i];
        nm = n2;
        if (k + 2 < NT) load(k + 2);
        if (k + 4 < NT) n2 = names(k + 4);
        for (;;) {   // the tile that was here before is used up
            const unsigned long long p = *reinterpret_cast<const volatile unsigned long long*>(prog);
            if (min((int) p, (int) (p >> 32)) + NS > k) break;
        }
        float v[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t z[4] = {c[i].x, c[i].y, c[i].z, c[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 t = __half22float2(*reinterpret_cast<const __half2*>(&z[j]));
                v[i][2 * j] = t.x, v[i][2 * j + 1] = t.y;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) vt[k & (NS - 1)][qd][8 * o + ((j + qd) & 7)] = make_float4(v[0][j], v[1][j], v[2][j], v[3][j]);
#pragma unroll
        for (int i = 0; i < CW; ++i) et[k & (NS - 1)][4 * i + (x >> 4)][x & 15] = f[i];
        __threadfence_block();
        if (lane == 0) *const_cast<volatile int*>(&rdy[lw]) = (k >> 1) + 1;
    }
}
// ------------------------------------------------------------------ k_samp, k_samp_cnt, k_samp_get, k_samp_pick (n > 16,384) for T queries: a row of the grid (k_samp, k_samp_pick: a block) a query,
// the scores of query q (n0 + inc * q of them) at score + q * ld, st one a query, cand SCAP a query
__global__ void __launch_bounds__(1024) k_samp_T(const float* __restrict__ score, size_t ld, int n0, int inc, SampSt* __restrict__ st) {
    const int n = n0 + inc * blockIdx.x;
    score += blockIdx.x * ld, st += blockIdx.x;
    constexpr int M = 4;
    __shared__ unsigned h[2048], ws[M][32], tot[M], sh[2];
    const int t = threadIdx.x;
    unsigned key[M], pr, kr;
#pragma unroll
    for (int i = 0; i < M; ++i) key[i] = fkey(score[(size_t) (i * 1024 + t) * n / (M * 1024)]);
    const float hits = (float) (M * 1024) * ITOP / n;
    kth_key<M>(key, (unsigned) (hits + 5.f * sqrtf(hits) + 3.f), h, ws, tot, sh, pr, kr);
    if (t == 0) st->low = pr;
}
__global__ void __launch_bounds__(256) k_samp_cnt_T(const float* __restrict__ score, size_t ld, int n0, int inc, int seg, SampSt* __restrict__ st) {
    const int n = n0 + inc * blockIdx.y;
    score += blockIdx.y * ld, st += blockIdx.y;
    __shared__ int wc[8];
    const unsigned L = st->low;
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x;
    int c = 0;
    for (int p = b0 + t; p < b1; p += 256) c += fkey(score[p]) >= L;
#pragma unroll
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((t & 31) == 0) wc[t >> 5] = c;
    __syncthreads();
    if (t == 0) {
        int a = wc[0];
        for (int i = 1; i < 8; ++i) a += wc[i];
        st->cnt[blockIdx.x] = a;
    }
}
__global__ void __launch_bounds__(256) k_samp_get_T(const float* __restrict__ score, size_t ld, int n0, int inc, int seg, const SampSt* __restrict__ st, uint2* __restrict__ out) {
    const int n = n0 + inc * blockIdx.y;
    score += blockIdx.y * ld, st += blockIdx.y, out += (size_t) blockIdx.y * SCAP;
    __shared__ int wc[8];
    const unsigned L = st->low;
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x, lane = t & 31, w = t >> 5;
    int off = 0;
    for (int i = 0; i < (int) blockIdx.x; ++i) off += st->cnt[i];
    if (st->cnt[blockIdx.x] == 0) return;
    for (int q0 = b0; q0 < b1; q0 += 256) {
        const int p = q0 + t;
        const unsigned key = p < b1 ? fkey(score[p]) : 0u;
        const bool in = p < b1 && key >= L;
        const unsigned m = __ballot_sync(0xffffffffu, in);
        if (lane == 0) wc[w] = __popc(m);
        __syncthreads();
        int before = off, all = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = wc[i];
            if (i < w) before += v;
            all += v;
        }
        before += __popc(m & ((1u << lane) - 1u));
        if (in && before < SCAP) out[before] = make_uint2(key, (unsigned) p);
        off += all;
        __syncthreads();
    }
}
__global__ void __launch_bounds__(1024) k_samp_pick_T(const float* __restrict__ score, size_t ld, int n0, int inc, int nseg, const SampSt* __restrict__ st, const uint2* __restrict__ cand,
                                                      int* __restrict__ list) {
    const int n = n0 + inc * blockIdx.x;
    score += blockIdx.x * ld, st += blockIdx.x, cand += (size_t) blockIdx.x * SCAP, list += (size_t) blockIdx.x * ITOP;
    constexpr int M = SCAP / 1024;
    __shared__ unsigned h[2048], ws[M][32], tot[M], sh[2];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int c = 0;
    for (int i = t; i < nseg; i += 1024) c += st->cnt[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) ws[0][w] = (unsigned) c;
    __syncthreads();
    c = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) c += (int) ws[0][i];   // (nseg <= 112)
    __syncthreads();
    if (c >= ITOP && c <= SCAP) {
        unsigned key[M], pos[M];
        int at[M];
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const int j = i * 1024 + t;
            const uint2 v = j < c ? cand[j] : make_uint2(0u, 0u);
            key[i] = v.x, pos[i] = v.y;
        }
        pick_keys<M>(key, ITOP, h, ws, tot, sh, at);
#pragma unroll
        for (int i = 0; i < M; ++i)
            if (at[i] >= 0) list[at[i]] = (int) pos[i];
        return;
    }
    unsigned pre = 0u;   // k_topk_flags's way
    for (int b = 31; b >= 0; --b) {
        const unsigned cd = pre | (1u << b);
        int k = 0;
        for (int p = t; p < n; p += 1024) k += fkey(score[p]) >= cd;
#pragma unroll
        for (int o = 16; o; o >>= 1) k += __shfl_xor_sync(0xffffffffu, k, o);
        if (lane == 0) ws[0][w] = (unsigned) k;
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        if (tot[0] >= (unsigned) ITOP) pre = cd;
        __syncthreads();
    }
    int k = 0;
    for (int p = t; p < n; p += 1024) k += fkey(score[p]) > pre;
#pragma unroll
    for (int o = 16; o; o >>= 1) k += __shfl_xor_sync(0xffffffffu, k, o);
    if (lane == 0) ws[0][w] = (unsigned) k;
    __syncthreads();
    warp_scan<1>(ws, tot);
    __syncthreads();
    int quota = ITOP - (int) tot[0], base = 0;
    __syncthreads();
    for (int q0 = 0; q0 < n && base < ITOP; q0 += 1024) {
        const int p = q0 + t;
        const unsigned key = p < n ? fkey(score[p]) : 0u;
        const unsigned e = __ballot_sync(0xffffffffu, p < n && key == pre);
        if (lane == 0) ws[0][w] = __popc(e);
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        const bool in = p < n && (key > pre || (key == pre && (int) (ws[0][w] + __popc(e & ((1u << lane) - 1u))) < quota));
        quota -= (int) tot[0];
        const unsigned g = __ballot_sync(0xffffffffu, in);
        __syncthreads();
        if (lane == 0) ws[0][w] = __popc(g);
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        if (in) list[base + (int) (ws[0][w] + __popc(g & ((1u << lane) - 1u)))] = p;
        base += (int) tot[0];
        __syncthreads();
    }
}
}   // namespace m5n
