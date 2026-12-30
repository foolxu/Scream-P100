// q4e_head.cu (28 Dec 2026, 404 Engine): q4e_head.hpp's launches, a translation unit of its own as q4e_leap.cu
#include "q4e_head.hpp"
#include <cuda_fp16.h>
#include "q4e_sm52.cuh"   // __hfma2 on Maxwell (sm_52 builds only)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#define q4e q4e_hd
#include "q4e_head.cuh"
#undef q4e
namespace q4e {
namespace hd = q4e_hd;
#define HDK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("q4e_head: ") + cudaGetErrorString(e_)); } while (0)
size_t head_copy_bytes(int M, bool draft) { return (size_t) (M + hd::QH_G - 1) / hd::QH_G * hd::QH_G * (draft ? 512 : 1024); }
HeadCopy head_copy(const uint8_t* W, int M, const int* ids, bool draft, cudaStream_t st) {
    HeadCopy c; c.M = M; HDK(cudaMalloc(&c.P, head_copy_bytes(M, draft))); HDK(cudaMalloc(&c.se, (size_t) M * 16));
    HDK(cudaMemsetAsync(c.P, 0, head_copy_bytes(M, draft), st));
    if (draft) hd::k_qh_pack<2><<<M, 64, 0, st>>>(W, M, c.P, c.se, ids, 0, -1); else hd::k_qh_pack<4><<<M, 64, 0, st>>>(W, M, c.P, c.se, ids, 0, -1);
    HDK(cudaGetLastError()); HDK(cudaStreamSynchronize(st)); return c;
}
void head_put(const HeadCopy& c, const uint8_t* W, int r, int word, bool draft, cudaStream_t st) {
    if (draft) hd::k_qh_pack<2><<<1, 64, 0, st>>>(W, c.M, c.P, c.se, nullptr, r, word); else hd::k_qh_pack<4><<<1, 64, 0, st>>>(W, c.M, c.P, c.se, nullptr, r, word);
    HDK(cudaGetLastError());
}
constexpr size_t HD_L = 2 * hd::QH_GR * hd::QH_T * hd::QH_NB, HD_X = HD_L + 2 * hd::QH_GR * hd::QH_T + 2;   // the words that are XNONE at first: lo, mine
void head_reset(unsigned* w) {
    const size_t n = HD_X; static_assert(HD_X + 64 + 16 == HEAD_WORDS, "HEAD_WORDS");
    HDK(cudaMemset(w, 0xFF, n * 4)); HDK(cudaMemset(w + n, 0, (HEAD_WORDS - n) * 4));
}
template <int T> static void go(const HeadCall& h, bool draft, cudaStream_t st) {
    unsigned* const e = h.words + HD_X; const hd::QhWords ws{h.words, e, e + 60, (float*) (e + 64), 0u, h.words + HD_L, h.peer + HD_L}; const auto* nk = (const hd::NoiseKey*) h.nk;
    if (draft) hd::k_q_head<T, true><<<hd::QH_NB, hd::QH_W * 32, hd::QhShape<T, true>::SM, st>>>(h.c.P, h.c.se, h.W, h.c.M, h.base, h.X, h.out, h.hx, ws, h.best, h.done, h.pos, nk);
    else hd::k_q_head<T, false><<<hd::QH_NB, hd::QH_W * 32, hd::QhShape<T, false>::SM, st>>>(h.c.P, h.c.se, h.W, h.c.M, h.base, h.X, h.out, h.hx, ws, h.best, h.done, h.pos, nk);
    HDK(cudaGetLastError());
}
bool head_go(int T, const HeadCall& h, bool draft, cudaStream_t st) {
    if (!h.c.P || h.c.M > hd::QH_NB * hd::QH_G * (draft ? hd::QH_W : 71)) return false;
    switch (T) {
        case 1: go<1>(h, draft, st); return true;
        case 2: go<2>(h, draft, st); return true;
        case 3: go<3>(h, draft, st); return true;
        case 4: go<4>(h, draft, st); return true;
        case 5: go<5>(h, draft, st); return true;
    }
    return false;
}
}  // namespace q4e
