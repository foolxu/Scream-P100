// q4e_draft.cuh (28 Dec 2026, 404 Engine): the draft layer's own ends, made for a P100. Drafts only: a reply's tokens never depend on what is in here.
//   k_d_head   the head over the draft list and k_w_argmax_p's three numbers a token in one launch: k_w_head's rows (a block an SM, x staged once), no logits stored.
//              The largest value, its row and so the draft are the stock kernels' (the same sums, equal values: the lower row); the sum of exp(l - largest) is
//              gathered while the rows go by (a new largest rescales it), so its last bits differ from the stock's: the draft's probability, a gate's input
#pragma once
#include "q4e_win.cuh"
#include "q4e_chain.cuh"
#include "q4e_moe_t.cuh"   // xp_dec, the decoder without PRMT and FADD pairs
namespace q4e {
constexpr int DH_BLOCKS = 56;        // at most this many blocks a launch (k_d_head's table of their results)
constexpr float DH_NONE = -1e30f;    // the largest of no logits (finite: DH_NONE - DH_NONE is 0)

// two lots of logits as (largest, its row, the sum of exp(l - largest)): one of both
__device__ __forceinline__ void dh_join(float& v, int& ix, float& s, float v2, int i2, float s2) {
    const bool take = v2 > v || (v2 == v && i2 < ix);
    const float m = take ? v2 : v;
    s = s * __expf(v - m) + s2 * __expf(v2 - m);   // (an empty lot: a sum of 0)
    v = m, ix = take ? i2 : ix;
}

// W: M rows of Q6_K (N columns), RBY apart; X [t][ldx]; out [t][3]: largest, row, sum. tab: DH_BLOCKS x 16 x 4 floats of the card's own; done: one count, 0 before and after.
// Blocks (row groups, token groups of TT <= 5)
// DC, ROLL: k_w_head's
template <int TT, int WPB = 20, int DC = 2, bool ROLL = true>
__global__ void __launch_bounds__(WPB * 32) k_d_head(const uint8_t* W, const float* __restrict__ X, int ldx, int M, float* __restrict__ out, float* tab, unsigned* done) {
    constexpr int KP = (N / 64) * 68, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT;
    static_assert((size_t) (TT * KP + 3 * WPB * TT + 1) * 4 <= BLK_SM, "k_d_head: more shared memory than a block may take (at most 5 tokens)");
    static_assert(TT <= WPB && WPB <= 32, "k_d_head: a warp a token joins the warps' results");
    extern __shared__ __align__(16) float xs[];
    __shared__ float mv[WPB][TT], ms[WPB][TT];
    __shared__ int mi[WPB][TT];
    __shared__ bool last;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, t0 = blockIdx.y * TT;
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
    __syncthreads();
    float bv[TT], bs[TT];
    int bi[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) bv[t] = DH_NONE, bi[t] = 0x7FFFFFFF, bs[t] = 0.f;
    head_rows<TT, DC, ROLL>(W, xs, M, blockIdx.x * WPB + w, gridDim.x * WPB, lane, [&](int r, const float (&a)[TT]) {
        if ((lane & 7) == 0 && r < M)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float d = a[t] - bv[t];
                if (d > 0.f) bs[t] = bs[t] * __expf(-d) + 1.f, bv[t] = a[t], bi[t] = r;   // (rows only grow: the first of equals)
                else bs[t] += __expf(d);
            }
    });
#pragma unroll
    for (int f = 16; f >= 8; f >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) dh_join(bv[t], bi[t], bs[t], __shfl_xor_sync(0xffffffffu, bv[t], f), __shfl_xor_sync(0xffffffffu, bi[t], f), __shfl_xor_sync(0xffffffffu, bs[t], f));
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < TT; ++t) mv[w][t] = bv[t], mi[w][t] = bi[t], ms[w][t] = bs[t];
    __syncthreads();
    // token w by warp w: the block's warps, a lane each; the last block then all blocks', two a lane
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
