// hy41_top.cuh: a row's k highest logits (engine-m5n's k_top_keys): keys = the value's order in the high half, ~index in the low one
#pragma once
#include "hy41_kern.cuh"
namespace hy41 {
__device__ __forceinline__ uint32_t ord_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_top_keys(const float* __restrict__ x, const unsigned long long* __restrict__ kin, int n,
                                                   int base, int k, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[2048];
    const int b0 = blockIdx.x * 2048;
    for (int j = threadIdx.x; j < 2048; j += 1024) {
        const int i = b0 + j;
        unsigned long long key = 0ull;
        if (i < n) key = x ? ((unsigned long long) ord_key(x[i]) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : kin[i];
        s[j] = key;
    }
    __syncthreads();
    for (int size = 2; size <= 2048; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    for (int j = threadIdx.x; j < k; j += 1024) kout[(size_t) blockIdx.x * k + j] = s[j];
}
}   // namespace hy41
