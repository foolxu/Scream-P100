// m5n_att.cuh (23 Dec 2026, night): the attention of a written token past ITOP (2,048) positions in less time, the same bits: its search picked the
// ITOP best of up to 8,192 scores bit by bit (32 passes), its weights and its V sum ran on 8 of the card's 56 processors.
#pragma once
#include "m5n_pf.cuh"

namespace m5n {
// ------------------------------------------------------------------ the k largest of a block's keys
// exclusive prefix sums over the 32 warps' words of M rows (row r by warp r) and the rows' sums. The caller syncs before and after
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
// the k-th largest of a block's keys, M a thread, 1024 threads: its key pr; kr: how many of its ties are among the k largest. A radix select over the 3 digits
// of k_topk_hist. Shared: h[2048], ws[1][32], tot[1], st[2]
template <int M> __device__ __forceinline__ void kth_key(const unsigned* key, unsigned k, unsigned* h, unsigned (*ws)[32], unsigned* tot, unsigned* st, unsigned& pr,
                                                         unsigned& kr) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    pr = 0u, kr = k;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int s = tk_shift(j);
        const unsigned nb = tk_bins(j), hi = j == 0 ? 0u : (0xffffffffu << (s + (j == 1 ? 11 : 10)));
        h[t] = 0u, h[t + 1024] = 0u;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < M; ++i)
            if ((key[i] & hi) == pr) atomicAdd(&h[(key[i] >> s) & (nb - 1)], 1u);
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
// at[i] = the place of key[i] (its rank is i * 1024 + t) among the k largest in the order of the ranks, or -1; ties at the threshold to the earlier ranks.
// Shared: as kth_key's, ws[M][32], tot[M]
template <int M> __device__ __forceinline__ void pick_keys(const unsigned* key, unsigned k, unsigned* h, unsigned (*ws)[32], unsigned* tot, unsigned* st, int* at) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const unsigned below = (1u << lane) - 1u;
    unsigned pr, kr;
    kth_key<M>(key, k, h, ws, tot, st, pr, kr);
    unsigned m[M];
    bool in[M];
#pragma unroll
    for (int i = 0; i < M; ++i) {
        m[i] = __ballot_sync(0xffffffffu, key[i] == pr);
        if (lane == 0) ws[i][w] = __popc(m[i]);
    }
    __syncthreads();
    warp_scan<M>(ws, tot);
    __syncthreads();
    unsigned run = 0u;
#pragma unroll
    for (int i = 0; i < M; ++i) {   // kr of the ties go in, the earliest
        in[i] = key[i] > pr || (key[i] == pr && run + ws[i][w] + __popc(m[i] & below) < kr);
        run += tot[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < M; ++i) {
        m[i] = __ballot_sync(0xffffffffu, in[i]);
        if (lane == 0) ws[i][w] = __popc(m[i]);
    }
    __syncthreads();
    warp_scan<M>(ws, tot);
    __syncthreads();
    run = 0u;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        at[i] = in[i] ? (int) (run + ws[i][w] + __popc(m[i] & below)) : -1;
        run += tot[i];
    }
}
// k_topk_flags, k_flag_cnt and k_flag_list in one block: the positions of the ITOP largest of n <= M * 1024 scores, ascending
template <int M> __global__ void __launch_bounds__(1024) k_sel1(const float* __restrict__ score, int n, int* __restrict__ list) {
    __shared__ unsigned h[2048], ws[M][32], tot[M], st[2];
    const int t = threadIdx.x;
    unsigned key[M];
    int at[M];
#pragma unroll
    for (int i = 0; i < M; ++i) key[i] = i * 1024 + t < n ? fkey(score[i * 1024 + t]) : 0u;
    pick_keys<M>(key, ITOP, h, ws, tot, st, at);
#pragma unroll
    for (int i = 0; i < M; ++i)
        if (at[i] >= 0) list[at[i]] = i * 1024 + t;
}
// the same of many scores (n > 16,384; k_topk_hist's three passes, k_sel_cnt and k_sel_list before): k_samp: a threshold a little below the ITOP-th largest,
// from every (n / 4096)-th score (5 sigma of the hits in the sample); k_samp_cnt, k_samp_get: the 2,048 to 8,192 scores from it on, in order, over
// contiguous segments; k_samp_pick: the ITOP best of those. Where the sample misled (too few or too many) k_samp_pick goes over all the scores bit by bit
constexpr int SCAP = 8192;
struct SampSt {
    unsigned low;
    int cnt[112];
};
__global__ void __launch_bounds__(1024) k_samp(const float* __restrict__ score, int n, SampSt* __restrict__ st) {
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
__global__ void __launch_bounds__(256) k_samp_cnt(const float* __restrict__ score, int n, int seg, SampSt* __restrict__ st) {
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
__global__ void __launch_bounds__(256) k_samp_get(const float* __restrict__ score, int n, int seg, const SampSt* __restrict__ st, uint2* __restrict__ out) {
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
__global__ void __launch_bounds__(1024) k_samp_pick(const float* __restrict__ score, int n, int nseg, const SampSt* __restrict__ st, const uint2* __restrict__ cand,
                                                    int* __restrict__ list) {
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
// ------------------------------------------------------------------ the indexer's head weights of T tokens: k_mv_f32's sums over the IH rows of iproj, the
// rows read straight into registers. grid T, a warp a row
__global__ void __launch_bounds__(32 * IH) k_iw(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int U = 12, C = N / 4 / 32;   // float4s of a row a lane
    static_assert(C % U == 0 && N % 128 == 0, "k_iw");
    const int lane = threadIdx.x & 31, r = threadIdx.x >> 5;
    const float4 *w4 = reinterpret_cast<const float4*>(W + (size_t) r * N) + lane, *x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * N) + lane;
    float s = 0.f;
    for (int c = 0; c < C; c += U) {
        float4 a[U], b[U];
#pragma unroll
        for (int i = 0; i < U; ++i) a[i] = w4[(c + i) * 32], b[i] = x4[(c + i) * 32];
#pragma unroll
        for (int i = 0; i < U; ++i) {
            s = fmaf(a[i].x, b[i].x, s);
            s = fmaf(a[i].y, b[i].y, s);
            s = fmaf(a[i].z, b[i].z, s);
            s = fmaf(a[i].w, b[i].w, s);
        }
    }
    s = warp_sum(s);
    if (lane == 0) y[(size_t) blockIdx.x * IH + r] = s;
}
// ------------------------------------------------------------------ k_attn_el: thread t's sum over the listed positions p with p % 256 == t went over the whole
// list; here every entry hangs itself onto its thread's chain, and the thread puts its chain (8 entries on average) in ascending order. grid QHC
__global__ void __launch_bounds__(256) k_attn_el2(const int* __restrict__ list, float* __restrict__ scl, const float* __restrict__ pmax, int nb,
                                                  float* __restrict__ sums) {
    __shared__ float red[32];
    __shared__ int head[256];
    __shared__ short nxt[ITOP];
    __shared__ float es[ITOP];
    constexpr int U = ITOP / 256;
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float* s = scl + (size_t) h * ITOP;
    float si[U], mx = -INFINITY;
    int r[U];
#pragma unroll
    for (int i = 0; i < U; ++i) si[i] = s[i * 256 + t], r[i] = list[i * 256 + t] & 255;
    for (int i = t; i < nb; i += 256) mx = fmaxf(mx, pmax[(size_t) h * nb + i]);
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
    int a = -1;   // the ascending chain; the entries come mostly descending (the last one hung on is the first)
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
    if (t == 0) sums[h] = sum;
}
// k_attn_vx on 32 blocks: 32 of the HD dims for 2 of the QHC heads (a warp a head), the rows in tiles of VXR as floats in shared memory, the next tile's
// loads under way while a tile is summed, and the next 8 rows' while 8 are added. The same fmaf chain for each (head, dim): a zero weight adds nothing
// (only a tile that has one looks for it). grid (HD / 32, QHC / 2)
constexpr int VXR = 256;
__global__ void __launch_bounds__(64) k_attn_vx2(const __half* __restrict__ V, const int* __restrict__ list, const float* __restrict__ es,
                                                 const float* __restrict__ sums, float* __restrict__ out) {
    __shared__ __align__(16) float vt[VXR][32];
    __shared__ __align__(16) float et[2][VXR];
    constexpr int U = VXR * 4 / 64, E = 2 * VXR / 64;
    const int t = threadIdx.x, lane = t & 31, g = t >> 5, h0 = blockIdx.y * 2, d0 = blockIdx.x * 32;
    uint4 u[U];
    float e0[E];
    int row[U];
    const auto names = [&](int i0) {   // the rows of the tile after the next one, so that a tile waits for one trip to the memory, not for two
#pragma unroll
        for (int k = 0; k < U; ++k) row[k] = list[i0 + ((k * 64 + t) >> 2)];
    };
    const auto load = [&](int i0) {
#pragma unroll
        for (int k = 0; k < U; ++k) {   // row r's 32 dims = 4 x 16 bytes
            const int x = k * 64 + t;
            u[k] = *reinterpret_cast<const uint4*>(V + (size_t) row[k] * HD + d0 + 8 * (x & 3));
        }
        if (i0 + VXR < ITOP) names(i0 + VXR);
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const int x = k * 64 + t;
            e0[k] = es[(size_t) (h0 + x / VXR) * ITOP + i0 + x % VXR];
        }
    };
    names(0);
    load(0);
    float acc = 0.f;
    for (int i0 = 0; i0 < ITOP; i0 += VXR) {
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const int x = k * 64 + t;
            float* d = &vt[x >> 2][8 * (x & 3)];
            const uint32_t q[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
            float4 a, b;
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&q[0])), f1 = __half22float2(*reinterpret_cast<const __half2*>(&q[1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&q[2])), f3 = __half22float2(*reinterpret_cast<const __half2*>(&q[3]));
            a.x = f0.x, a.y = f0.y, a.z = f1.x, a.w = f1.y, b.x = f2.x, b.y = f2.y, b.z = f3.x, b.w = f3.y;
            *reinterpret_cast<float4*>(d) = a, *reinterpret_cast<float4*>(d + 4) = b;
        }
#pragma unroll
        for (int k = 0; k < E; ++k) {
            const int x = k * 64 + t;
            et[x / VXR][x % VXR] = e0[k];
        }
        bool zero = false;
#pragma unroll
        for (int k = 0; k < E; ++k) zero |= e0[k] == 0.f;
        if (i0 + VXR < ITOP) load(i0 + VXR);
        if (__syncthreads_or(zero)) {
            for (int r = 0; r < VXR; ++r) {
                const float e = et[g][r];
                if (e != 0.f) acc = fmaf(e, vt[r][lane], acc);
            }
        } else {
            float v[8];
            float4 a = *reinterpret_cast<const float4*>(&et[g][0]), b = *reinterpret_cast<const float4*>(&et[g][4]);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = vt[i][lane];
            for (int r = 8;; r += 8) {
                float n[8];
                float4 na, nb;
                if (r < VXR) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) n[i] = vt[r + i][lane];
                    na = *reinterpret_cast<const float4*>(&et[g][r]), nb = *reinterpret_cast<const float4*>(&et[g][r + 4]);
                }
                acc = fmaf(a.x, v[0], acc);
                acc = fmaf(a.y, v[1], acc);
                acc = fmaf(a.z, v[2], acc);
                acc = fmaf(a.w, v[3], acc);
                acc = fmaf(b.x, v[4], acc);
                acc = fmaf(b.y, v[5], acc);
                acc = fmaf(b.z, v[6], acc);
                acc = fmaf(b.w, v[7], acc);
                if (r >= VXR) break;
                a = na, b = nb;
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = n[i];
            }
        }
        __syncthreads();
    }
    out[(h0 + g) * HD + d0 + lane] = acc / sums[h0 + g];
}
}   // namespace m5n
