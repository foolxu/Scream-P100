// q4e_long.hpp (28 Dec 2026, 404 Engine): q4e_long.cuh's launches for q4e.cu, a translation unit of its own (q4e_long.cu). f16 arrays come as void*. False: no launch for this window
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace q4e {
constexpr int LONG_T = 5, LONG_NV = 16384;   // rows a window, blocks of 4 positions at most
// an attention layer behind more than 2,051 positions, one chat, one tier: iqk [t][640] the index's projection, qkv [t][4608] the attention's; its norms, turns and new K / V, the lists pl, pln and the
// blocks' parts, as k_w_attn_prep, k_idx_kpq, k_idx_score_p, k_idx_selq (k_sel_bound, k_sel_fin) and k_w_attn3p make them. rot: the turns of the places ppos[0] - 3 .. ppos[0] + T - 1 (k_l_rot)
struct LongCall {
    const float* iqk; float* qkv; const float *iqn, *ikn, *aqn, *akn; void *Kraw, *Kpool, *K, *V; const float2* rot; const int* ppos; float eps, scale; float* sc; int scs; int *pl, *pln; float* part;
};
bool long_att(int T, const LongCall& a, cudaStream_t st);
}  // namespace q4e
