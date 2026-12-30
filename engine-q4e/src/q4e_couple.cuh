// q4e_couple.cuh (28 Dec 2026, 404 Engine; Q4E_ON=couple): the two heads with the reply's noise (q4e_noise.hpp) added where they pick.
//   k_w_head_n   k_w_head: the same logits; the winner is that of l + T G, G the noise of (this token's place, the word). Temperature 0: k_w_head's winner
//   k_d_head_n   k_d_head: the draft is the winner of l + T G with the SAME noise, and its probability that of the noisy logits (the gate asks how far the winner is ahead of the
//                others, and with one noise for both layers that is what decides whether they agree)
// The eight lanes of a row all hold its sums (the last shuffles add the same numbers), so lane t of the eight looks after token t: one noise a lane instead of T one after another
#pragma once
#include "q4e_chain.cuh"
#include "q4e_draft.cuh"
#include "q4e_noise.hpp"
namespace q4e {
template <int TT>
__device__ __forceinline__ float cp_mine(const float (&a)[TT], int tl) {   // a[tl]
    float v = a[0];
#pragma unroll
    for (int t = 1; t < TT; ++t) v = tl == t ? a[t] : v;
    return v;
}
__device__ __forceinline__ NoiseKey cp_key(const NoiseKey* nk) {
    const uint4 q = *(const uint4*) nk;
    NoiseKey k;
    k.temp = __uint_as_float(q.x), k.k0 = q.y, k.k1 = q.z, k.pad = 0;
    return k;
}
// k_w_head's arguments, then pos: the place of the window's first token, nk: the reply's noise
template <int TT, int WPB = 20, int DC = 2, bool ROLL = true>
__global__ void __launch_bounds__(WPB * 32) k_w_head_n(const uint8_t* W, const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int M, int base,
                                                       float* __restrict__ out, unsigned long long* best, unsigned* done, const int* pos, const NoiseKey* nk) {
    constexpr int KP = (N / 64) * 68, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    static_assert((size_t) (TT * KP + WPB * TT * 2 + 1) * 4 <= BLK_SM && TT <= 8, "k_w_head_n: more shared memory than a block may take (at most 5 tokens)");
    extern __shared__ __align__(16) float xs[];
    __shared__ float mv[WPB][TT];
    __shared__ int mi[WPB][TT];
    __shared__ bool last;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t0 = blockIdx.y * TT, tl = lane & 7;
    const NoiseKey key = cp_key(nk);
    const int p0 = *pos;
    X += (size_t) t0 * ldx, Y += (size_t) (t0 + tl) * ldy;
    {
        float4 v[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT;
            if (e < NX) v[j] = ((const float4*) (X + (size_t) (e >> 9) * ldx))[e & 511];
        }
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;   // k_w_head's order
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 68 * (4 * (c4 >> 6) + 2 * ((c4 >> 5) & 1) + ((c4 >> 3) & 1)) + 32 * ((c4 >> 4) & 1) + 4 * (c4 & 7)) = v[j];
        }
    }
    const NoiseRow z = noise_row(key, p0 + t0 + tl + 1);
    __syncthreads();
    float bv = -INFINITY;
    int bi = 0;
    head_rows<TT, DC, ROLL>(W, xs, M, blockIdx.x * WPB + w, gridDim.x * WPB, lane, [&](int r, const float (&a)[TT]) {
        float v = cp_mine(a, tl);
        if (tl < TT && r < M) {
            Y[r] = v;
            if (z.temp > 0.f) v += z.temp * gumbel(z, base + r);
            if (v > bv) bv = v, bi = r;   // (rows only grow: the first of equals)
        }
    });
#pragma unroll
    for (int f = 16; f >= 8; f >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, bv, f);
        const int i2 = __shfl_xor_sync(0xffffffffu, bi, f);
        if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
    }
    if (lane < TT) mv[w][lane] = bv, mi[w][lane] = bi;
    __syncthreads();
    if (tid < TT) {   // from here on k_w_head's
        float v = mv[0][tid];
        int ix = mi[0][tid];
        for (int k = 1; k < WPB; ++k)
            if (mv[k][tid] > v || (mv[k][tid] == v && mi[k][tid] < ix)) v = mv[k][tid], ix = mi[k][tid];
        const unsigned f = __float_as_uint(v + 0.f), kf = f >> 31 ? ~f : f | 0x80000000u;
        atomicMax(best + t0 + tid, ((unsigned long long) kf << 32) | (unsigned long long) (0xFFFFFFFFu - (unsigned) ix));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < TT * (int) gridDim.y) {
        const unsigned long long k = __ldcg(best + tid);
        const unsigned kf = (unsigned) (k >> 32), f = kf >> 31 ? kf & 0x7FFFFFFFu : ~kf;
        out[2 * tid] = __uint_as_float(f);
        out[2 * tid + 1] = __int_as_float(base + (int) (0xFFFFFFFFu - (unsigned) k));
        best[tid] = 0ull;
    }
    if (tid == 0) *done = 0u;
}
// k_d_head's arguments, then ids: the words of this card's rows of the draft list, pos and nk as above. A warp takes at most CP_TURNS x 4 rows (their words wait in two registers a lane)
constexpr int CP_TURNS = 16;
template <int TT, int WPB = 20, int DC = 2, bool ROLL = true>
__global__ void __launch_bounds__(WPB * 32) k_d_head_n(const uint8_t* W, const float* __restrict__ X, int ldx, int M, float* __restrict__ out, float* tab, unsigned* done,
                                                       const int* __restrict__ ids, const int* pos, const NoiseKey* nk) {
    constexpr int KP = (N / 64) * 68, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    static_assert((size_t) (TT * KP + 3 * WPB * TT + 1) * 4 <= BLK_SM, "k_d_head_n: more shared memory than a block may take (at most 5 tokens)");
    static_assert(TT <= WPB && WPB <= 32 && TT <= 8, "k_d_head_n: a warp a token joins the warps' results");
    extern __shared__ __align__(16) float xs[];
    __shared__ float mv[WPB][TT], ms[WPB][TT];
    __shared__ int mi[WPB][TT];
    __shared__ bool last;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t0 = blockIdx.y * TT, tl = lane & 7, rs = lane >> 3;
    const int g0 = blockIdx.x * WPB + w, step = gridDim.x * WPB;
    const NoiseKey key = cp_key(nk);
    const int p0 = *pos;
    int word[CP_TURNS / 8];   // lane (row rs, k): the words of the rows rs of the warp's turns k, 8 + k, ..
#pragma unroll
    for (int j = 0; j < CP_TURNS / 8; ++j) word[j] = ids[min(4 * (g0 + (tl + 8 * j) * step) + rs, M - 1)];
    X += (size_t) t0 * ldx;
    {
        float4 v[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT;
            if (e < NX) v[j] = ((const float4*) (X + (size_t) (e >> 9) * ldx))[e & 511];
        }
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = tid + j * NT, c4 = e & 511;   // k_w_head's order
            if (e < NX) *(float4*) (xs + (e >> 9) * KP + 68 * (4 * (c4 >> 6) + 2 * ((c4 >> 5) & 1) + ((c4 >> 3) & 1)) + 32 * ((c4 >> 4) & 1) + 4 * (c4 & 7)) = v[j];
        }
    }
    const NoiseRow z = noise_row(key, p0 + t0 + tl + 1);
    __syncthreads();
    float bv = DH_NONE, bs = 0.f;
    int bi = 0x7FFFFFFF, turn = 0;
    head_rows<TT, DC, ROLL>(W, xs, M, g0, step, lane, [&](int r, const float (&a)[TT]) {
        float v = cp_mine(a, tl);
        if (z.temp > 0.f) {   // (the shuffle for the whole warp: the condition is the launch's)
            const int id = __shfl_sync(0xffffffffu, turn & 8 ? word[1] : word[0], (lane & 24) | (turn & 7));
            v += z.temp * gumbel(z, id);
        }
        ++turn;
        if (tl < TT && r < M) {
            const float d = v - bv;
            if (d > 0.f) bs = bs * __expf(-d) + 1.f, bv = v, bi = r;   // (rows only grow: the first of equals)
            else bs += __expf(d);
        }
    });
#pragma unroll
    for (int f = 16; f >= 8; f >>= 1) dh_join(bv, bi, bs, __shfl_xor_sync(0xffffffffu, bv, f), __shfl_xor_sync(0xffffffffu, bi, f), __shfl_xor_sync(0xffffffffu, bs, f));
    if (lane < TT) mv[w][lane] = bv, mi[w][lane] = bi, ms[w][lane] = bs;
    __syncthreads();
    // from here on k_d_head's: token w by warp w: the block's warps, a lane each; the last block then all blocks', two a lane
    float* row = tab + ((size_t) (t0 + w) * DH_BLOCKS) * 4;
    if (w < TT) {
        float v = lane < WPB ? mv[lane][w] : DH_NONE, s = lane < WPB ? ms[lane][w] : 0.f;
        int ix = lane < WPB ? mi[lane][w] : 0x7FFFFFFF;
#pragma unroll 1
        for (int f = 16; f; f >>= 1) dh_join(v, ix, s, __shfl_xor_sync(0xffffffffu, v, f), __shfl_xor_sync(0xffffffffu, ix, f), __shfl_xor_sync(0xffffffffu, s, f));
        if (lane == 0) *(float4*) (row + 4 * blockIdx.x) = make_float4(v, __int_as_float(ix), s, 0.f);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
#pragma unroll 1
    for (int t = w; t < TT * (int) gridDim.y; t += WPB) {
        const float4* q = (const float4*) (tab + (size_t) t * DH_BLOCKS * 4);
        const int b0 = lane, b1 = lane + 32, nb = gridDim.x;
        float4 e = make_float4(DH_NONE, 0.f, 0.f, 0.f), g = e;
        if (b0 < nb) e = __ldcg(q + b0);
        if (b1 < nb) g = __ldcg(q + b1);
        float v = e.x, s = e.z;
        int ix = b0 < nb ? __float_as_int(e.y) : 0x7FFFFFFF;
        dh_join(v, ix, s, g.x, b1 < nb ? __float_as_int(g.y) : 0x7FFFFFFF, g.z);
#pragma unroll 1
        for (int f = 16; f; f >>= 1) dh_join(v, ix, s, __shfl_xor_sync(0xffffffffu, v, f), __shfl_xor_sync(0xffffffffu, ix, f), __shfl_xor_sync(0xffffffffu, s, f));
        if (lane == 0) out[3 * t] = v, out[3 * t + 1] = __int_as_float(ix), out[3 * t + 2] = s;
    }
    if (tid == 0) *done = 0u;
}
}  // namespace q4e
