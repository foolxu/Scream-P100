// mb_lds.cu (28 Dec 2026, 404 Engine): what a load from shared memory costs when all 32 threads of a warp read the same address, by width; against threads side by side
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
template <int W> struct Ld;
template <> struct Ld<4> { __device__ __forceinline__ static unsigned at(unsigned a) { unsigned x; asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(x) : "r"(a)); return x; } };
template <> struct Ld<8> { __device__ __forceinline__ static unsigned at(unsigned a) { unsigned x, y; asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "r"(a)); return x ^ y; } };
template <> struct Ld<16> { __device__ __forceinline__ static unsigned at(unsigned a) { unsigned x, y, z, w; asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a)); return x ^ y ^ z ^ w; } };
// N loads a warp, all under way at once as far as the card lets them; KIND 0: every thread its own, side by side; 1: all the same; 2: threads in fours / eights the same
template <int W, int KIND>
__global__ void k_lds(unsigned* out) {
    extern __shared__ __align__(16) unsigned sm[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sm[i] = i;
    __syncthreads();
    const unsigned base = KIND == 0 ? (unsigned) (lane * W) : KIND == 1 ? 0u : (unsigned) ((lane >> 3) * W);
    unsigned s = 0;
    unsigned t0 = 0, t1 = 0;
#pragma unroll 1
    for (int r = 0; r < 3; ++r) {   // (the first two bring the code in)
        __syncthreads();
        t0 = clk();
#pragma unroll
        for (int i = 0; i < 32; ++i) s ^= Ld<W>::at(base + (unsigned) ((w * 512 + i * 512) & 8191));
        asm volatile("" :: "r"(s));
        if (s == 12345u) out[100] = s;
        t1 = clk();
    }
    if (lane == 0) out[w] = t1 - t0;
    if (s == 77u) out[101] = s;
}
template <int W, int KIND> int one(const char* n, unsigned* d) {
    for (int w : {1, 2, 4, 8}) {
        k_lds<W, KIND><<<1, 32 * w, 16384>>>(d); CK(cudaDeviceSynchronize()); unsigned h[128]; CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost)); unsigned m = 0; for (int i = 0; i < w; ++i) m = h[i] > m ? h[i] : m;
        std::printf("%2d bytes a thread, %-14s %d warps: %5u clocks for 32 loads a warp = %5.1f a load\n", W, n, w, m, (float) m / (32 * w));
    }
    return 0;
}
int main() {
    unsigned* d; CK(cudaMalloc(&d, 4096));
    one<4, 0>("side by side", d), one<4, 1>("all the same", d), one<8, 0>("side by side", d), one<8, 1>("all the same", d), one<16, 0>("side by side", d), one<16, 1>("all the same", d), one<16, 2>("eights the same", d);
    return 0;
}
