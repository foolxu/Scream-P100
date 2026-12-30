// mb_regs.cu (28 Dec 2026, 404 Engine): how many warps of R registers a P100's SM really holds: what the driver allows, and whether a launch goes through.
//   Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -o mb_regs mb_regs.cu
#include <cuda_runtime.h>
#include <cstdio>
template <int R> __global__ void __maxnreg__(R) k(float* o, const float* in) {
    float v[R - 14];
#pragma unroll
    for (int i = 0; i < R - 14; ++i) v[i] = in[i * 7 + threadIdx.x];
    __syncthreads();
#pragma unroll 1
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < R - 14; ++i) v[i] = fmaf(v[i], v[(i + 1) % (R - 14)], v[(i + 5) % (R - 14)]);
    float s = 0;
#pragma unroll
    for (int i = 0; i < R - 14; ++i) s += v[i] * (i + 1);
    o[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
template <int R> static void t(float* o, float* in) {
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, k<R>); std::printf("%3d registers: the driver allows %4d threads a block;", a.numRegs, a.maxThreadsPerBlock);
    int best = 0; for (int w = 32; w >= 1; --w) { k<R><<<56, w * 32>>>(o, in); cudaError_t e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize(); if (e == cudaSuccess) { best = w; break; } cudaGetLastError(); }
    std::printf(" launches go through up to %d warps\n", best);
}
int main() { float *o, *in; cudaMalloc(&o, 1 << 20); cudaMalloc(&in, 1 << 20); cudaMemset(in, 0, 1 << 20); t<64>(o, in); t<72>(o, in); t<80>(o, in); t<88>(o, in); t<96>(o, in); t<100>(o, in); t<104>(o, in); t<112>(o, in); t<120>(o, in); t<128>(o, in); t<144>(o, in); t<168>(o, in); t<176>(o, in); t<200>(o, in); }
