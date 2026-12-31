// mb_exact.cu (30 Dec 2026): silu_q and inv_norm (m5n_fast.cuh) against the plain functions for every float
#include "../src/m5n_wr4.cuh"
#include "../src/m5n_fast.cuh"
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__global__ void k_all(unsigned base, unsigned long long* bad, unsigned* lo) {   // [0] silu where not odd, [1] the norm for s >= 1e-30 or 0, [2] checked
    unsigned b0 = 0, b1 = 0, n = 0;
#pragma unroll 1
    for (unsigned k = 0; k < 256; ++k) {
        const float x = __uint_as_float(base + (blockIdx.x * blockDim.x + threadIdx.x) * 256u + k);
        if (!silu_odd(x)) { ++n; if (__float_as_uint(silu(x)) != __float_as_uint(silu_q(x))) { ++b0; atomicMin(lo, __float_as_uint(x)); } }
        if ((x >= 1e-30f && x < 1e38f) || x == 0.f) if (__float_as_uint(1.f / fmaxf(sqrtf(x), 1e-6f)) != __float_as_uint(inv_norm(x))) { ++b1; atomicMin(lo + 1, __float_as_uint(x)); }
    }
    atomicAdd(bad, (unsigned long long) b0); atomicAdd(bad + 1, (unsigned long long) b1); atomicAdd(bad + 2, (unsigned long long) n);
}
int main() {
    unsigned long long* bad; unsigned* lo; CK(cudaMalloc(&bad, 24)); CK(cudaMemset(bad, 0, 24)); CK(cudaMalloc(&lo, 8)); CK(cudaMemset(lo, 0xff, 8));
    for (unsigned s = 0; s < 64; ++s) k_all<<<1024, 256>>>(s << 26, bad, lo);
    unsigned long long h[3]; unsigned l[2]; CK(cudaMemcpy(h, bad, 24, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(l, lo, 8, cudaMemcpyDeviceToHost));
    float f[2]; memcpy(f, l, 8);
    printf("silu: %llu of %llu differ (first %g), norm: %llu differ (first %g)\n", h[0], h[2], f[0], h[1], f[1]);
}
