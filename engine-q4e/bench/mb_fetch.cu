// mb_fetch.cu (28 Dec 2026, 404 Engine): what it costs to run code for the first time in a launch. K groups of 32 FFMAs that wait for nothing (32 registers in turn), run PASS times by W warps
// a block, a block an SM; clocks of the first, second and third pass from the block's first warp in to its last warp out. The launch is repeated, so the code is as warm as it gets between launches.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_fetch mb_fetch.cu
#include "mb_leap_fw.hpp"
__device__ __forceinline__ unsigned ck() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
template <int K> __global__ void __launch_bounds__(640) k_fetch(unsigned* out, float m, int PASS) {
    __shared__ unsigned a[8], z[8]; const int w = threadIdx.x >> 5; float f[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) f[i] = m * (threadIdx.x + i);
    if (threadIdx.x == 0) for (int i = 0; i < 8; ++i) a[i] = 0xFFFFFFFFu, z[i] = 0u;
    __syncthreads();
#pragma unroll 1
    for (int p = 0; p < PASS; ++p) {
        __syncthreads();
        const unsigned c0 = ck();
#pragma unroll
        for (int k = 0; k < K; ++k)
#pragma unroll
            for (int i = 0; i < 32; ++i) f[i] = fmaf(f[i], m, 0.25f + k);
        __syncwarp();
        const unsigned c1 = ck();
        if ((threadIdx.x & 31) == 0) { atomicMin(&a[p], c0 & 0x7FFFFFFFu); atomicMax(&z[p], c1 & 0x7FFFFFFFu); }
    }
    __syncthreads();
    if (threadIdx.x < 8 && blockIdx.x < 56) out[blockIdx.x * 8 + threadIdx.x] = z[threadIdx.x] - a[threadIdx.x];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) s += f[i];
    if (s == 1.2345f) out[0] = w;
}
template <int K> static void one(Bench& B, unsigned* o) {
    for (int W : {1, 4, 10, 20}) {
        B.graph([&] { k_fetch<K><<<56, W * 32, 40000, B.st>>>(o, 0.999f, 4); }, 8); CK(cudaStreamSynchronize(B.st)); const auto v = down(o, 56 * 8);
        std::printf("%5.1f KB, %2d warps: clocks an instruction in pass 1..4:", K * 32 * 32 / 3 / 1024., W); for (int p = 0; p < 4; ++p) { std::vector<unsigned> x; for (int b = 0; b < 56; ++b) x.push_back(v[b * 8 + p]); std::sort(x.begin(), x.end()); std::printf(" %6.2f", x[28] / (K * 32.)); } std::printf("\n");
    }
}
int main() { Bench B; B.init(); unsigned* o = dz<unsigned>(56 * 8); one<1>(B, o); one<3>(B, o); one<6>(B, o); one<9>(B, o); one<12>(B, o); one<18>(B, o); one<24>(B, o); one<36>(B, o); one<48>(B, o); one<72>(B, o); }
