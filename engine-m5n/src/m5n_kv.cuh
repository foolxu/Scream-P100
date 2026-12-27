// m5n_kv.cuh (23 Dec 2026, night): writing deep in a long context. The attention of a written token uses ITOP (2,048) K/V rows of the
// conversation, but the rows of all positions lay in VRAM (8 KB a position on each card: 5.6 GB at 734k), in slots the experts then miss.
//   the rows in RAM (M5N_KVRAM): every block's K and V rows in page-locked RAM, on each card a ring cache of the rows used lately (first
//   in, first out; 300 written tokens at 224k name only 22,000-52,000 different positions a block). k_row_map: a list's positions as slots
//   of the ring, the missing ones listed; k_row_in: those rows over PCIe.
//   the search in two halves (M5N_IDXS): each card scores its half of the positions and takes its ITOP best (k_cand), the two lists meet
//   (k_top2): the ITOP best of both, ties to the earlier positions: the list both cards had made alone. The same bits throughout
#pragma once
#include "m5n_att.cuh"

namespace m5n {
// the ring of a block: tab[position] = its slot or -1, own[slot] = its position or -1 (an entry counts when both agree). The free slots from
// head on (at least a list's ITOP) hold nothing a list may use, so the rows that a list misses never land in a slot the same list reads
struct RowSt {
    int head, miss;
    long long used, missed;   // counts for the log
};
// the ring over the rows of positions 0 .. have that lie in its C slots already, at their own numbers; ITOP slots from the head on free
__global__ void k_ring_start(int* __restrict__ tab, int* __restrict__ own, int C, int have, RowSt* __restrict__ st) {
    const int head = have % C;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < C; s += gridDim.x * blockDim.x) {
        const int d = s >= head ? s - head : s - head + C;
        const bool in = s < have && d >= ITOP;
        own[s] = in ? s : -1;
        if (in) tab[s] = s;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) st->head = head, st->miss = 0, st->used = st->missed = 0;
}
// slots of positions from cap on forgotten (their entries in tab are given up)
__global__ void k_ring_trim(int* __restrict__ own, int C, int cap) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < C; s += gridDim.x * blockDim.x)
        if (own[s] >= cap) own[s] = -1;
}
// F slots from the head on made free
__global__ void k_ring_free(int* __restrict__ tab, int* __restrict__ own, int C, int F, const RowSt* __restrict__ st) {
    const int head = st->head;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < F; i += gridDim.x * blockDim.x) {
        const int e = head + i >= C ? head + i - C : head + i, o = own[e];
        if (o >= 0 && tab[o] == e) tab[o] = -1;
        own[e] = -1;
    }
}
// slot[i] (may be list itself): the slot of position list[i]; missl: (position, slot) of the rows to fetch, behind those of the lists before it
// unless `first`. F: the free slots kept from the head on, at least ITOP for every list until the rows are read; F + ITOP <= C. One block of 1024
__global__ void __launch_bounds__(1024) k_row_map(const int* list, int* __restrict__ tab, int* __restrict__ own, int C, int F, RowSt* __restrict__ st,
                                                  int* slot, int2* __restrict__ missl, bool first) {
    __shared__ int wc[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, head = st->head, at = first ? 0 : st->miss;
    int base = 0;
    for (int i0 = 0; i0 < ITOP; i0 += 1024) {
        const int p = list[i0 + t];
        int s = tab[p];
        const unsigned bal = __ballot_sync(0xffffffffu, s < 0);
        if (lane == 0) wc[w] = __popc(bal);
        __syncthreads();
        int before = base, tot = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = wc[i];
            if (i < w) before += v;
            tot += v;
        }
        if (s < 0) {
            const int r = before + __popc(bal & ((1u << lane) - 1u));
            s = head + r >= C ? head + r - C : head + r;
            tab[p] = s, own[s] = p, missl[at + r] = make_int2(p, s);
        }
        slot[i0 + t] = s;
        base += tot;
        __syncthreads();
    }
    for (int i = t; i < base; i += 1024) {   // as many slots as were taken, made free behind the free ones
        int e = head + F + i;
        if (e >= C) e -= C;
        const int o = own[e];
        if (o >= 0 && tab[o] == e) tab[o] = -1;
        own[e] = -1;
    }
    if (t == 0) {
        st->head = head + base >= C ? head + base - C : head + base;
        st->miss = at + base, st->used += ITOP, st->missed += base;
    }
}
// the missing rows from RAM (mapped) into their slots, 4 a block (a block without rows ends at once). grid lists * ITOP / 4
__global__ void __launch_bounds__(256) k_row_in(const int2* __restrict__ missl, const RowSt* __restrict__ st, const __half* __restrict__ hK, const __half* __restrict__ hV,
                                                __half* __restrict__ cK, __half* __restrict__ cV) {
    const int t = threadIdx.x, r = blockIdx.x * 4 + (t >> 6), x = ((t & 63) >> 1) << 3;   // half the threads of a row its K, half its V: 16 bytes each
    if (r >= st->miss) return;
    const int2 m = missl[r];
    const __half* s = t & 1 ? hV : hK;
    __half* d = t & 1 ? cV : cK;
    *reinterpret_cast<uint4*>(d + (size_t) m.y * HD + x) = *reinterpret_cast<const uint4*>(s + (size_t) m.x * HD + x);
}
// ------------------------------------------------------------------ k_topk_flag2, k_topk_ties, k_flag_cnt and k_flag_list in two passes over the scores:
// the positions of the ITOP largest of n keys (st: k_topk_sel's threshold), ties to the earlier ones, in ascending order. cnt: a block's keys above
// the threshold and equal to it. grid: contiguous segments of seg positions
__global__ void __launch_bounds__(256) k_sel_cnt(const float* __restrict__ score, int n, int seg, const TopkSt* __restrict__ st, int2* __restrict__ cnt) {
    __shared__ int2 wc[8];
    const unsigned T = st->pre;
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x;
    int c = 0, e = 0;
    for (int p = b0 + t; p < b1; p += 256) {
        const unsigned key = fkey(score[p]);
        c += key > T, e += key == T;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o), e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((t & 31) == 0) wc[t >> 5] = make_int2(c, e);
    __syncthreads();
    if (t == 0) {
        int2 a = wc[0];
        for (int i = 1; i < 8; ++i) a.x += wc[i].x, a.y += wc[i].y;
        cnt[blockIdx.x] = a;
    }
}
__global__ void __launch_bounds__(256) k_sel_list(const float* __restrict__ score, int n, int seg, const TopkSt* __restrict__ st, const int2* __restrict__ cnt,
                                                  int* __restrict__ list) {
    __shared__ int wc[8], we[8];
    const unsigned T = st->pre;
    const int krem = st->krem;   // how many of the ties go in
    const int b0 = blockIdx.x * seg, b1 = min(n, b0 + seg), t = threadIdx.x, lane = t & 31, w = t >> 5;
    int gt = 0, tie = 0;   // before this step
    for (int i = 0; i < (int) blockIdx.x; ++i) {
        const int2 c = cnt[i];
        gt += c.x, tie += c.y;
    }
    const int2 own = cnt[blockIdx.x];
    if (own.x == 0 && (own.y == 0 || tie >= krem)) return;
    int off = gt + min(tie, krem);
    for (int q0 = b0; q0 < b1; q0 += 256) {
        const int p = q0 + t;
        const unsigned key = p < b1 ? fkey(score[p]) : 0u;
        const bool g = p < b1 && key > T, e = p < b1 && key == T;
        const unsigned bg = __ballot_sync(0xffffffffu, g), be = __ballot_sync(0xffffffffu, e);
        if (lane == 0) wc[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int before = off, tot = 0, tb = tie, tt = 0;
        for (int i = 0; i < 8; ++i) {
            if (i < w) before += wc[i], tb += we[i];
            tot += wc[i], tt += we[i];
        }
        bool in = g;
        unsigned bal = bg;
        __syncthreads();
        if (tt) {   // ties in this step: the ones ranked below krem go in
            in = g || (e && tb + __popc(be & ((1u << lane) - 1u)) < krem);
            bal = __ballot_sync(0xffffffffu, in);
            if (lane == 0) wc[w] = __popc(bal);
            __syncthreads();
            before = off, tot = 0;
            for (int i = 0; i < 8; ++i) {
                if (i < w) before += wc[i];
                tot += wc[i];
            }
            __syncthreads();
        }
        if (in) list[before + __popc(bal & ((1u << lane) - 1u))] = p;
        off += tot, tie += tt;
    }
}
// ------------------------------------------------------------------ the two lists: 8-byte words, the score's order-preserving key over 12 bits of the
// exchange's number q and 20 bits of the position. The other card's memory (or mapped host memory) takes a copy, LX lists in turn
constexpr int LX = 4;
static_assert(LX >= TWMAX, "a window's lists are all on their way at once");
__global__ void k_cand(const int* __restrict__ list, const float* __restrict__ score, int p0, unsigned q, unsigned long long* __restrict__ mine,
                       unsigned long long* __restrict__ other) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ITOP) return;
    const unsigned long long v = (unsigned long long) fkey(score[list[i]]) << 32 | (q & 0xfffu) << 20 | (unsigned) (p0 + list[i]);
    mine[i] = v, other[i] = v;
}
// the ITOP largest keys of two lists of ITOP (a: the earlier positions, b: the later ones, each ascending), ties to the earlier positions; their
// positions in ascending order (pick_keys). One block of 1024; it waits for the list still on its way
__global__ void __launch_bounds__(1024) k_top2(const volatile unsigned long long* a, const volatile unsigned long long* b, unsigned q, int* __restrict__ list) {
    constexpr int M = 2 * ITOP / 1024;
    __shared__ unsigned h[2048], ws[M][32], tot[M], st[2];
    const int t = threadIdx.x;
    unsigned key[M], pos[M];
    int at[M];
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const volatile unsigned long long* p = i < M / 2 ? a + i * 1024 + t : b + (i - M / 2) * 1024 + t;
        unsigned long long v = *p;
        if ((((unsigned) v) >> 20) != (q & 0xfffu)) {
            const long long t0 = clock64();
            do {
                v = *p;
                if (clock64() - t0 > 30000000000LL) {
                    printf("m5n: list %u waits too long\n", q);
                    __trap();
                }
            } while ((((unsigned) v) >> 20) != (q & 0xfffu));
        }
        key[i] = (unsigned) (v >> 32), pos[i] = (unsigned) v & 0xfffffu;
    }
    pick_keys<M>(key, ITOP, h, ws, tot, st, at);
#pragma unroll
    for (int i = 0; i < M; ++i)
        if (at[i] >= 0) list[at[i]] = (int) pos[i];
}
}   // namespace m5n
