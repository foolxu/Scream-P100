// q4e_eh.cuh (28 Dec 2026, 404 Engine): the draft layer's input matrix (eh_proj: 2048 rows of 4096 int8) times a window's inputs, a stream of a token each: k_bq8<4, 16, 4 T>'s bits. That took 182 us at
// 3 tokens (two waves of blocks, every chunk's weights and x asked for when it was their turn), as much as four of the model's layers' experts, for 8.9 MB.
//   - the left half of an input, the token's embedding, is the same for the token's four streams: four chunks with T inputs, then four with 4 T: 5 T instead of 8 T products a weight;
//   - 10 warps of four rows a block, all 2048 rows in one wave; a chunk's weights are asked for during the chunk before it, a unit's x (a chunk of up to 8 inputs) two units ahead.
#pragma once
#include "q4e_mix5.cuh"
namespace q4e {
template <int T>
struct EhT {
    static_assert(T >= 1 && T <= 4, "k_w_eh: 1 to 4 tokens");
    static constexpr int NG = T <= 2 ? 1 : 2, TN = 4 * T / NG, W = 10, TH = W * 32, KP = 576, PT = (TN * 128 + TH - 1) / TH, NU = 4 + 4 * NG;   // groups of inputs, inputs a group; float4 of a unit a thread stages
    static constexpr size_t SM = (size_t) 2 * TN * KP * 4;
};
constexpr int EH_NB = 56;
// X [4 T][4096]: token t's stream s in row 4 t + s; Y [4 T][2048]; zero: 0, which the compiler does not know
template <int T, int DC = 1>
__global__ void __launch_bounds__(EhT<T>::TH) k_w_eh(const int8_t* q, const __half* d, const float* X, float* Y, unsigned zero) {
    using E = EhT<T>;
    constexpr int NG = E::NG, TN = E::TN, KP = E::KP, PT = E::PT, NU = E::NU, K = 4096;
    extern __shared__ __align__(16) float xs[];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, item = w * EH_NB + blockIdx.x, r0 = 4 * min(item, 511);
    // unit u: a chunk of 512 columns for some inputs: 0 .. 3 the embeddings, then the streams' own halves
    int4 xn[PT];
    auto ask_x = [&](int u, uint32_t v) {
        const bool e = u < 4;
        const int c = e ? u : 4 + (u - 4) / NG, g = e ? 0 : (u - 4) % NG, n = (e ? T : TN) * 128;
        const float* const p = m2_after(X + (size_t) (g * TN) * K + 512 * c, v, zero);
#pragma unroll
        for (int k = 0; k < PT; ++k) {
            const int i = min(tid + k * E::TH, n - 1);
            xn[k] = m2_ld4<0>(p + (size_t) ((i >> 7) * (e ? 4 : 1)) * K + 4 * (i & 127));
        }
    };
    auto put_x = [&](int u) {
        const int n = (u < 4 ? T : TN) * 128;
        float* const p = xs + (u & 1) * TN * KP;
#pragma unroll
        for (int k = 0; k < PT; ++k) {
            const int i = tid + k * E::TH, l = 4 * (i & 127);
            if (i < n) *(int4*) (p + (i >> 7) * KP + l + 4 * (l >> 5)) = xn[k];
        }
    };
    int4 qn[4], qc[4];
    uint2 sd[4];   // a row's 128 scales, four a lane
    auto ask_w = [&](int c, uint32_t v) {
        const int8_t* const p = m2_after(q + (size_t) r0 * K + 512 * c + 16 * lane, v, zero);
        qn[0] = m2_ld4<0>(p), qn[1] = m2_ld4<K>(p), qn[2] = m2_ld4<2 * K>(p), qn[3] = m2_ld4<3 * K>(p);
    };
    ask_x(0, 0u);
    put_x(0);
    ask_x(1, (uint32_t) xn[PT - 1].x);
    {
        const __half* const p = d + (size_t) r0 * (K >> 5) + 4 * lane;
        sd[0] = m2_ld2<0>(p), sd[1] = m2_ld2<K / 16>(p), sd[2] = m2_ld2<K / 8>(p), sd[3] = m2_ld2<3 * K / 16>(p);
    }
    ask_w(0, 0u);
    __syncthreads();
    float a[4][4 * T];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int t = 0; t < 4 * T; ++t) a[i][t] = 0.f;
    const float* const xb = xs + 16 * lane + 4 * (lane >> 1);
    auto run = [&](auto kk, int u, int at) {   // unit u of kk inputs: sums at .. of a
        constexpr int KK = decltype(kk)::value;
        const uint32_t f0 = m5_here(xn[0].x | xn[PT - 1].x | qc[0].x | qc[3].x, zero);
        if (u + 1 < NU) put_x(u + 1);
        ask_x(min(u + 2, NU - 1), f0);
        const float* const x = xb + (u & 1) * TN * KP + (int) f0;
        float s[4][KK];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int t = 0; t < KK; ++t) s[i][t] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 f[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = s8x4d<DC>((uint32_t) (k == 0 ? qc[i].x : k == 1 ? qc[i].y : k == 2 ? qc[i].z : qc[i].w));
#pragma unroll
            for (int t = 0; t < KK; ++t) {
                const float4 x4 = *(const float4*) (x + t * KP + 4 * k);
#pragma unroll
                for (int i = 0; i < 4; ++i) fma4(s[i][t], f[i], x4);
            }
        }
        const int c = u < 4 ? u : 4 + (u - 4) / NG, from = 4 * c + (lane >> 3);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = __shfl_sync(0xffffffffu, sd[i].x, from), hi = __shfl_sync(0xffffffffu, sd[i].y, from);
            const float sc = h2f((lane & 4 ? hi : lo) >> ((lane & 2) << 3));
            if (u < 4) {
#pragma unroll
                for (int t = 0; t < KK; ++t) a[i][t] = fmaf(sc, s[i][t], a[i][t]);
            } else {
#pragma unroll
                for (int g = 0; g < NG; ++g)
                    if (g * TN == at)
#pragma unroll
                        for (int t = 0; t < KK; ++t) a[i][g * TN + t] = fmaf(sc, s[i][t], a[i][g * TN + t]);
            }
        }
        __syncthreads();
    };
    auto next_w = [&](int c) {   // chunk c's weights are the ones at hand from here on, chunk c + 1's are asked for
        const uint32_t v = m5_here(qn[0].x | qn[1].x | qn[2].x | qn[3].x | (int) (sd[0].x | sd[3].x), zero);
#pragma unroll
        for (int i = 0; i < 4; ++i) qc[i] = qn[i];
        ask_w(min(c + 1, 7), v);
    };
#pragma unroll 1
    for (int c = 0; c < 4; ++c) next_w(c), run(std::integral_constant<int, T>{}, c, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i)   // the embedding's sums for all four streams (from the last token on: they lie on top of each other)
#pragma unroll
        for (int t = T - 1; t >= 0; --t)
#pragma unroll
            for (int s = 3; s >= 0; --s) a[i][4 * t + s] = a[i][t];
#pragma unroll 1
    for (int c = 4; c < 8; ++c) {
        next_w(c);
        m2_each<NG>([&](auto gg) { run(std::integral_constant<int, TN>{}, 4 + (c - 4) * NG + decltype(gg)::value, decltype(gg)::value * TN); });
    }
    if (item < 512) {   // warp_sum's steps, the four rows' at once: 16 and 8 apart a lane keeps half of what it has
        const bool h16 = lane & 16, h8 = lane & 8;
#pragma unroll
        for (int t = 0; t < 4 * T; ++t) {
            const float b0 = (h16 ? a[2][t] : a[0][t]) + __shfl_xor_sync(0xffffffffu, h16 ? a[0][t] : a[2][t], 16), b1 = (h16 ? a[3][t] : a[1][t]) + __shfl_xor_sync(0xffffffffu, h16 ? a[1][t] : a[3][t], 16);
            float v = (h8 ? b1 : b0) + __shfl_xor_sync(0xffffffffu, h8 ? b0 : b1, 8);
#pragma unroll
            for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if ((lane & 7) == 0) Y[(size_t) t * N + r0 + (lane >> 3)] = 0.f + v;
        }
    }
}
}  // namespace q4e
