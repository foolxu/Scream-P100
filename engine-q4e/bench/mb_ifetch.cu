// mb_ifetch.cu (28 Dec 2026, 404 Engine): how fast one warp (or several, one after another) runs straight code that goes round, by the code's size: what the levels of the instruction cache give
#include <cstdio>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
// N FFMAs, eight chains side by side (no waiting for each other but one clock's stall), 6 rounds; the warps together or (TURN) one after another
template <int N>
__global__ void k_if(float* out, float a, float b) {
    float v[8]; const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = a + i + threadIdx.x;
    unsigned t[7];
#pragma unroll 1
    for (int r = 0; r < 6; ++r) {
        const unsigned t0 = clk();
#pragma unroll
        for (int i = 0; i < N / 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = fmaf(v[j], a, b);
        t[r] = clk() - t0;
        if (lane == 0) out[r * 8 + w] = (float) t[r];
        __syncthreads();
    }
    float s = 0; for (int i = 0; i < 8; ++i) s += v[i];
    if (s == 1.2345f) out[127] = s;
}
template <int N> int one(float* d) {
    for (int w : {1, 4}) {
        k_if<N><<<56, 32 * w>>>(d, 0.5f, 0.25f); CK(cudaDeviceSynchronize()); float h[128]; CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
        std::printf("%6d instructions, %6.1f KB, %d warps: first round %7.0f, second %7.0f, last %7.0f clocks = %5.2f an instruction\n", N, N * 32 / 3 / 1024.f, w, h[0], h[8], h[40], h[40] / N);
    }
    return 0;
}
int main() { float* d; CK(cudaMalloc(&d, 4096)); one<64>(d), one<128>(d), one<256>(d), one<384>(d), one<512>(d), one<768>(d), one<1024>(d), one<1536>(d), one<2048>(d), one<4096>(d), one<8192>(d); return 0; }
