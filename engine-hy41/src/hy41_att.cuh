// hy41_att.cuh (31 Dec 2026): scores, softmax and sums of a window's attention in one launch; k_mla_part and k_mla_comb (hy41_kern.cuh) were two.
// A row of the cache is key and value at once (MLA's latents), so a warp keeps four rows in its registers for both passes and does them for four heads of a
// token: a lane has 18 of a row's 576 numbers. The 16 scores of a round go to one lane each in 16 shuffles (not 80), the weights come back in 16. Rows come in
// fours that lie together: a group of the indexer's choice, or four positions from a multiple of 4 on (the ring's length is one too). The softmax runs on
// with a reference that only moves when a score is far above it. A head's ranges are put together in the same launch: every warp leaves its part and a word that it is
// there, then the first ones add up. All blocks have to be on the card together
#pragma once
#include "hy41_step.cuh"
#ifndef HY41_WAITS
#define HY41_WAITS (1u << 25)
#endif
constexpr int AQ = 4, AR = 4;           // heads a warp, rows a round
constexpr int AT_RANGES = 64;           // ranges a head at most
constexpr int AT_WARPS = 224;           // warps with rows (4 an SM)
struct Att2 {
    const float *qa, *qs;               // [T][H][KVL] q_nope . K_b, [T][H][HD] q (its last 64: the position's part, not turned yet)
    const __half* cache;
    const int* pos;
    const int *sel, *nsel;              // [T][TOPPOOL] the indexer's groups, [T] (< 0: all positions); 0: no choice at all
    const float* sink;
    float *part, *ms;                   // [T H / AQ][nr][AQ][KVL], [..][nr][AQ][2]: a range's sums, its reference and sum of weights
    unsigned *there, tag;               // [T H / AQ][nr]: this launch's number once the range's part can be read
    float* o;                           // [T][H][KVL]
    const float2* rope;                 // [T][ROT / 2] this kind of layer's table
    int H, ring, nr;                    // heads of this card; 1: the window layers' ring of rows; ranges a head
};
inline int att_ranges(int T, int H, int warps = AT_WARPS) { const int n = warps / (T * H / AQ); return n < 1 ? 1 : n > AT_RANGES ? AT_RANGES : n; }
__device__ __forceinline__ void halves(uint4 u, float* v) {
    const float2 a = __half22float2(as_h2(u.x)), b = __half22float2(as_h2(u.y)), c = __half22float2(as_h2(u.z)), d = __half22float2(as_h2(u.w));
    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y, v[4] = c.x, v[5] = c.y, v[6] = d.x, v[7] = d.y;
}
template <int WB> __global__ void __launch_bounds__(32 * WB) k_att2(const Att2 A, int T) {
    STAMP0(2);
    constexpr unsigned ALL = 0xffffffffu;
    constexpr float scale = 1.f / 16.f;   // 1 / sqrt(256)
    const int lane = threadIdx.x & 31, me = blockIdx.x * WB + (threadIdx.x >> 5), HQ = A.H / AQ, NQ = T * HQ, qd = me % NQ, r = me / NQ, nr = A.nr;
    if (r >= nr) return;
    const int t = qd / HQ, p = A.pos[t], h0 = qd * AQ;   // (heads counted through the tokens)
    const size_t mine = (size_t) qd * nr + r;
    {
        const bool list = A.nsel && A.nsel[t] >= 0;
        const int lo = A.ring ? max(0, p - SWA + 1) : 0, C = list ? TOPPOOL + 1 : (p >> 2) - (lo >> 2) + 1, c0 = r * C / nr, c1 = (r + 1) * C / nr;
        int g0 = 0, g1 = 0;   // the groups of this range, one a lane (at most 64: att_ranges)
        if (list) {
            const int* g = A.sel + (size_t) t * TOPPOOL;
            g0 = g[min(c0 + lane, TOPPOOL - 1)], g1 = g[min(c0 + 32 + lane, TOPPOOL - 1)];
        }
        float q[AQ][18];
        {
            const float2 cs = __ldg(A.rope + t * (ROT / 2) + lane);
            float4 x[AQ][4];
            float2 y[AQ];
#pragma unroll
            for (int h = 0; h < AQ; ++h) {
                const float4* a = (const float4*) (A.qa + (size_t) (h0 + h) * KVL) + 2 * lane;
                x[h][0] = a[0], x[h][1] = a[1], x[h][2] = a[64], x[h][3] = a[65];
                y[h] = *((const float2*) (A.qs + (size_t) (h0 + h) * HD + NOPE) + lane);
            }
#pragma unroll
            for (int h = 0; h < AQ; ++h) {
#pragma unroll
                for (int k = 0; k < 4; ++k) q[h][4 * k] = x[h][k].x * scale, q[h][4 * k + 1] = x[h][k].y * scale, q[h][4 * k + 2] = x[h][k].z * scale, q[h][4 * k + 3] = x[h][k].w * scale;
                q[h][16] = (y[h].x * cs.x - y[h].y * cs.y) * scale, q[h][17] = (y[h].x * cs.y + y[h].y * cs.x) * scale;
            }
        }
        float o[AQ][16], m = -INFINITY, es = 0.f;   // m, es: of head lane >> 3
#pragma unroll
        for (int h = 0; h < AQ; ++h)
#pragma unroll
            for (int k = 0; k < 16; ++k) o[h][k] = 0.f;
        uint4 ab[AR][2];
        uint32_t pe[AR];
        auto group = [&](int c) {
            if (!list) return (lo >> 2) + c;
            const int i = c - c0, a = __shfl_sync(ALL, i < 32 ? g0 : g1, i & 31);
            return c == TOPPOOL ? p >> 2 : a;
        };
        auto load = [&](int g, int i) {
            const int at = 4 * g + i;
            const __half* R = A.cache + (size_t) (A.ring ? at & (RING - 1) : at) * KROW;
            ab[i][0] = __ldg((const uint4*) R + lane), ab[i][1] = __ldg((const uint4*) R + 32 + lane), pe[i] = __ldg((const uint32_t*) (R + KVL) + lane);
        };
        int g = c0 < c1 ? group(c0) : 0;
#pragma unroll
        for (int i = 0; i < AR; ++i) load(g, i);
#pragma unroll 1
        for (int c = c0; c < c1; ++c) {
            float s[AQ * AR];
#pragma unroll
            for (int i = 0; i < AR; ++i) {
                float v[16];
                halves(ab[i][0], v), halves(ab[i][1], v + 8);
                const float2 e = __half22float2(as_h2(pe[i]));
#pragma unroll
                for (int h = 0; h < AQ; ++h) {
                    float a = q[h][0] * v[0], b = q[h][8] * v[8];
#pragma unroll
                    for (int k = 1; k < 8; ++k) a = fmaf(q[h][k], v[k], a), b = fmaf(q[h][8 + k], v[8 + k], b);
                    s[AR * h + i] = fmaf(q[h][17], e.y, fmaf(q[h][16], e.x, a)) + b;
                }
            }
            float sc = sums_to_lanes<AQ * AR>(s);   // lane l: head l >> 3, row (l >> 1) & 3
            const int at = 4 * g + ((lane >> 1) & 3);
            const bool ok = at >= lo && at <= p;
            if (!ok) sc = -INFINITY;
            float cm = fmaxf(sc, __shfl_xor_sync(ALL, sc, 2));
            cm = fmaxf(cm, __shfl_xor_sync(ALL, cm, 4));
            if (__any_sync(ALL, cm > m + 30.f)) {   // (the first round, and seldom after it)
                const float nm = fmaxf(m, cm), al = nm > m ? __expf(m - nm) : 1.f;
                es *= al, m = nm;
#pragma unroll
                for (int h = 0; h < AQ; ++h) {
                    const float f = __shfl_sync(ALL, al, 8 * h);
#pragma unroll
                    for (int k = 0; k < 16; ++k) o[h][k] *= f;
                }
            }
            const float e = ok ? __expf(sc - m) : 0.f;
            es += e;
            g = group(min(c + 1, c1 - 1));
#pragma unroll
            for (int i = 0; i < AR; ++i) {
                float v[16];
                halves(ab[i][0], v), halves(ab[i][1], v + 8);
                load(g, i);   // the next round's row
#pragma unroll
                for (int h = 0; h < AQ; ++h) {
                    const float w = __shfl_sync(ALL, e, 8 * h + 2 * i);
#pragma unroll
                    for (int k = 0; k < 16; ++k) o[h][k] = fmaf(w, v[k], o[h][k]);
                }
            }
        }
        es += __shfl_xor_sync(ALL, es, 2), es += __shfl_xor_sync(ALL, es, 4);
        float4* O = (float4*) (A.part + mine * AQ * KVL) + 2 * lane;
#pragma unroll
        for (int h = 0; h < AQ; ++h)
#pragma unroll
            for (int k = 0; k < 4; ++k) O[h * (KVL / 4) + (k >> 1) * 64 + (k & 1)] = make_float4(o[h][4 * k], o[h][4 * k + 1], o[h][4 * k + 2], o[h][4 * k + 3]);
        if ((lane & 7) == 0) *(float2*) (A.ms + (mine * AQ + (lane >> 3)) * 2) = make_float2(m, es);
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) *(volatile unsigned*) (A.there + mine) = A.tag;
    // task k of a head group: 128 of the 512 numbers of one head
    if (r >= 16) return;
#pragma unroll 1
    for (unsigned w = 0;; ++w) {
        const volatile unsigned* f = A.there + (size_t) qd * nr;
        const unsigned a = f[min(lane, nr - 1)], b = f[min(lane + 32, nr - 1)];
        if (__all_sync(ALL, a == A.tag && b == A.tag)) break;
        if (w > HY41_WAITS) __trap();
        breathe();
    }
#pragma unroll 1
    for (int k = r; k < 16; k += nr) {
        const int h = k >> 2;
        const float sink = A.sink[(h0 + h) % A.H];
        const float2* ms = (const float2*) A.ms + (size_t) qd * nr * AQ + h;
        float2 a = __ldcg(ms + (size_t) min(lane, nr - 1) * AQ), b = __ldcg(ms + (size_t) min(lane + 32, nr - 1) * AQ);
        if (lane >= nr) a = make_float2(-INFINITY, 0.f);
        if (lane + 32 >= nr) b = make_float2(-INFINITY, 0.f);
        float M = fmaxf(a.x, b.x);
#pragma unroll
        for (int j = 16; j; j >>= 1) M = fmaxf(M, __shfl_xor_sync(ALL, M, j));
        M = fmaxf(M, sink);
        const float fa = a.x > -INFINITY ? __expf(a.x - M) : 0.f, fb = b.x > -INFINITY ? __expf(b.x - M) : 0.f;
        const float den = __expf(sink - M) + warp_sum(fmaf(b.y, fb, a.y * fa));
        const float4* P = (const float4*) (A.part + ((size_t) qd * nr * AQ + h) * KVL + 128 * (k & 3)) + lane;
        constexpr int NB = 8;
        float4 v[NB], s = make_float4(0.f, 0.f, 0.f, 0.f);
        auto get = [&](int j0) {
#pragma unroll
            for (int j = 0; j < NB; ++j) v[j] = __ldcg(P + (size_t) min(j0 + j, nr - 1) * (AQ * KVL / 4));
        };
        get(0);
#pragma unroll 1
        for (int j0 = 0; j0 < nr; j0 += NB) {
            float4 u[NB];
#pragma unroll
            for (int j = 0; j < NB; ++j) u[j] = v[j];
            get(min(j0 + NB, nr - 1));
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const float f = __shfl_sync(ALL, j0 + j < 32 ? fa : fb, (j0 + j) & 31), x = j0 + j < nr ? f : 0.f;
                s.x = fmaf(x, u[j].x, s.x), s.y = fmaf(x, u[j].y, s.y), s.z = fmaf(x, u[j].z, s.z), s.w = fmaf(x, u[j].w, s.w);
            }
        }
        *((float4*) (A.o + (size_t) (h0 + h) * KVL + 128 * (k & 3)) + lane) = make_float4(s.x / den, s.y / den, s.z / den, s.w / den);
    }
}
