// hy41_sel.cuh (24 Dec 2026): the indexer's search deep in a long context in less time, the same lists. A written token scores every group of four
// positions before its own (25,000 at 100k) and keeps the TOPPOOL best: k_idx_topk went over all scores five times in one block (148 us, now 44).
//   k_idx_top     a threshold a little below the TOPPOOL-th largest from a sample of the scores (engine-m5n's k_samp), one pass that keeps the scores
//                 from it on, in order, then the best of those by a radix select (engine-m5n's pick_keys). A sample that misled: k_idx_topk's way
#pragma once
#include "hy41_kern.cuh"

namespace hy41 {
constexpr int SEL_CAP = 2048, SEL_M = SEL_CAP / 1024;
__device__ __forceinline__ constexpr int sel_shift(int j) { return j == 0 ? 21 : j == 1 ? 10 : 0; }
__device__ __forceinline__ constexpr unsigned sel_bins(int j) { return j == 2 ? 1024u : 2048u; }
// exclusive prefix sums over the 32 warps' words of M rows (row r by warp r) and the rows' sums; the caller syncs before and after
template <int M> __device__ __forceinline__ void warp_scan(unsigned (*ws)[32], unsigned* tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (w >= M) return;
    const unsigned v = ws[w][lane];
    unsigned s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned x = __shfl_up_sync(0xffffffffu, s, o);
        if (lane >= o) s += x;
    }
    ws[w][lane] = s - v;
    if (lane == 31) tot[w] = s;
}
// the k-th largest of the keys key(0) .. key(rows - 1) of each of the 1024 threads: pr; kr: how many of its ties are among the k largest. digits < 3: pr
// is a lower bound that shares the first 11 or 22 bits with it
template <class F> __device__ __forceinline__ void kth_key(const F& key, int rows, int digits, unsigned k, unsigned* h, unsigned (*ws)[32], unsigned* tot, unsigned* st, unsigned& pr,
                                                           unsigned& kr) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    pr = 0u, kr = k;
    for (int j = 0; j < digits; ++j) {
        const int s = sel_shift(j);
        const unsigned nb = sel_bins(j), hi = j == 0 ? 0u : 0xffffffffu << (s + (j == 1 ? 11 : 10));
        h[t] = 0u, h[t + 1024] = 0u;
        __syncthreads();
        for (int i = 0; i < rows; ++i) {
            const unsigned x = key(i);
            if ((x & hi) == pr) atomicAdd(&h[(x >> s) & (nb - 1)], 1u);
        }
        __syncthreads();
        const int per = (int) nb / 1024;   // the bins from the top, per a thread
        const unsigned top = nb - 1 - (unsigned) (per * t), c0 = h[top], c1 = per == 2 ? h[top - 1] : 0u, mine = c0 + c1;
        unsigned incl = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned x = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += x;
        }
        if (lane == 31) ws[0][w] = incl;
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        const unsigned run = ws[0][w] + incl - mine;
        if (run < kr && run + mine >= kr) {   // the k-th largest falls into this thread's bins
            const bool first = run + c0 >= kr;
            st[0] = pr | (first ? top : top - 1) << s;
            st[1] = first ? kr - run : kr - run - c0;
        }
        __syncthreads();
        pr = st[0], kr = st[1];
    }
}
// k_idx_topk's lists: grid T, 1024 threads. pos: the tokens' positions, nullptr: p0 + t
__global__ void __launch_bounds__(1024) k_idx_top(const float* __restrict__ acc, int ng, const int* __restrict__ pos, int p0, int* __restrict__ grp, int* __restrict__ nsel) {
    __shared__ unsigned h[2048], ck[SEL_CAP], ws[4][32], tot[4], st[2];
    __shared__ int cg[SEL_CAP];
    const int t = blockIdx.x, th = threadIdx.x, lane = th & 31, w = th >> 5, p = pos ? pos[t] : p0 + t, vis = p / KPOOL;
    const unsigned below = (1u << lane) - 1u;
    if (vis <= TOPPOOL) {
        if (th == 0) nsel[t] = -1;
        return;
    }
    const float* a = acc + (size_t) t * ng;
    int* out = grp + (size_t) t * TOPPOOL;
    if (th == 0) nsel[t] = TOPPOOL * KPOOL + p % KPOOL + 1;
    unsigned low = 0u, kr;
    if (vis > SEL_CAP) {
        const int rows = vis > 65536 ? 16 : vis > 4096 ? 4 : 1;   // 1024 samples each; at least 32 of the TOPPOOL best among them on average
        const float hits = (float) (rows * 1024) * TOPPOOL / vis;
        kth_key([&](int i) { return ix_key(a[(size_t) (i * 1024 + th) * vis / (rows * 1024)]); }, rows, 2, (unsigned) (hits + 5.f * sqrtf(hits) + 3.f), h, ws, tot, st, low, kr);
    }
    // the scores from it on, in the groups' order
    int n = 0;
    for (int g0 = 0; g0 < vis && n <= SEL_CAP; g0 += 4096) {
        unsigned k[4], m[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g = g0 + i * 1024 + th;
            k[i] = g < vis ? ix_key(a[g]) : 0u;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            m[i] = __ballot_sync(0xffffffffu, g0 + i * 1024 + th < vis && k[i] >= low);
            if (lane == 0) ws[i][w] = __popc(m[i]);
        }
        __syncthreads();
        warp_scan<4>(ws, tot);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = n + (int) (ws[i][w] + __popc(m[i] & below));
            if ((m[i] >> lane & 1u) && r < SEL_CAP) ck[r] = k[i], cg[r] = g0 + i * 1024 + th;
            n += (int) tot[i];
        }
        __syncthreads();
    }
    if (n >= TOPPOOL && n <= SEL_CAP) {   // the best of those, ties at the threshold to the earlier ones
        unsigned pr, m[SEL_M];
        bool in[SEL_M];
        kth_key([&](int i) { return i * 1024 + th < n ? ck[i * 1024 + th] : 0u; }, SEL_M, 3, TOPPOOL, h, ws, tot, st, pr, kr);
#pragma unroll
        for (int i = 0; i < SEL_M; ++i) {
            const int r = i * 1024 + th;
            m[i] = __ballot_sync(0xffffffffu, r < n && ck[r] == pr);
            if (lane == 0) ws[i][w] = __popc(m[i]);
        }
        __syncthreads();
        warp_scan<SEL_M>(ws, tot);
        __syncthreads();
        unsigned run = 0u;
#pragma unroll
        for (int i = 0; i < SEL_M; ++i) {
            const int r = i * 1024 + th;
            in[i] = r < n && (ck[r] > pr || (ck[r] == pr && run + ws[i][w] + __popc(m[i] & below) < kr));
            run += tot[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < SEL_M; ++i) {
            m[i] = __ballot_sync(0xffffffffu, in[i]);
            if (lane == 0) ws[i][w] = __popc(m[i]);
        }
        __syncthreads();
        warp_scan<SEL_M>(ws, tot);
        __syncthreads();
        run = 0u;
#pragma unroll
        for (int i = 0; i < SEL_M; ++i) {
            if (in[i]) out[run + ws[i][w] + __popc(m[i] & below)] = cg[i * 1024 + th];
            run += tot[i];
        }
        return;
    }
    // the sample misled: the exact threshold over all of them, a 1024 at a time
    unsigned pr;
    kth_key([&](int i) { const int g = i * 1024 + th; return g < vis ? ix_key(a[g]) : 0u; }, (vis + 1023) / 1024, 3, TOPPOOL, h, ws, tot, st, pr, kr);
    unsigned base = 0u, tb = 0u;
    for (int g0 = 0; g0 < vis; g0 += 1024) {
        const int g = g0 + th;
        const unsigned k = g < vis ? ix_key(a[g]) : 0u, e = __ballot_sync(0xffffffffu, g < vis && k == pr);
        if (lane == 0) ws[0][w] = __popc(e);
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        const bool take = g < vis && (k > pr || (k == pr && tb + ws[0][w] + __popc(e & below) < kr));
        tb += tot[0];
        const unsigned b = __ballot_sync(0xffffffffu, take);
        __syncthreads();
        if (lane == 0) ws[0][w] = __popc(b);
        __syncthreads();
        warp_scan<1>(ws, tot);
        __syncthreads();
        if (take) out[base + ws[0][w] + __popc(b & below)] = g;
        base += tot[0];
        __syncthreads();
    }
}
}   // namespace hy41
