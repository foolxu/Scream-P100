// q4e_long.cu (28 Dec 2026, 404 Engine): q4e_long.hpp's launches. The headers' kernels live in a namespace of their own here (q4e.cu has some of them too)
#include "q4e_long.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#define q4e q4e_lg
#include "q4e_long.cuh"
#undef q4e
namespace q4e {
namespace lg = q4e_lg;
static_assert(LONG_T == lg::LQ_T && LONG_NV == lg::LQ_NV, "q4e_long.hpp: the kernels' sizes");
namespace {
template <int T> bool go(const LongCall& a, cudaStream_t st) {
    const lg::LongBuf L{a.iqn, a.ikn, a.aqn, a.akn, (__half*) a.Kraw, (__half*) a.Kpool, (__half*) a.K, (__half*) a.V};
    lg::k_l_score<T><<<lg::LQ_NB, lg::LS_W * 32, 0, st>>>(a.iqk, a.qkv, L, a.rot, a.ppos, a.eps, a.sc, a.scs);
    lg::k_l_top<<<T, 1024, 0, st>>>(a.sc, a.scs, a.ppos, a.pl, a.pln);
    lg::k_l_att<T><<<dim3(lg::LQ_NB, lg::LA<T>::NG), lg::LA<T>::NT, 0, st>>>(a.qkv, L.K, L.V, a.ppos, a.pl, a.pln, a.scale, a.part);
    return true;
}
}  // namespace
bool long_att(int T, const LongCall& a, cudaStream_t st) {
    switch (T) {
    case 1: return go<1>(a, st);
    case 2: return go<2>(a, st);
    case 3: return go<3>(a, st);
    case 4: return go<4>(a, st);
    case 5: return go<5>(a, st);
    default: return false;
    }
}
}  // namespace q4e
