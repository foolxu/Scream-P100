// mb_hand.cu (28 Dec 2026, 404 Engine): two warps of a block hand a number a thread to and fro through shared memory: by looking for it, by a barrier of the two, by a barrier of the block
#include <cstdio>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
__device__ __forceinline__ void put2(unsigned a, float x, float y) { asm volatile("st.volatile.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
__device__ __forceinline__ void get2(unsigned a, float& x, float& y) { asm volatile("ld.volatile.shared.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "r"(a)); }
__device__ __forceinline__ void look2(unsigned a, float& x, float& y) {
    unsigned go;
#pragma unroll 1
    do {
        get2(a, x, y);
        asm volatile("{\n\t.reg .pred p, q;\n\t.reg .u32 m;\n\tmax.u32 m, %1, %2;\n\tsetp.eq.u32 p, m, 0xFFFFFFFF;\n\tvote.any.pred q, p;\n\tselp.u32 %0, 1, 0, q;\n\t}" : "=r"(go) : "r"(__float_as_uint(x)), "r"(__float_as_uint(y)));
    } while (go);
}
template <int ID> __device__ __forceinline__ void bar2() { asm volatile("bar.sync %0, 64;" :: "n"(ID) : "memory"); }
// two looks under way: the second goes out while the first comes back
__device__ __forceinline__ void look4(unsigned a, float& x, float& y) {
    float x2, y2; unsigned go, first;
#pragma unroll 1
    do {
        get2(a, x, y);
        float d = x;
        get2(a, x2, y2);
        asm volatile("{\n\t.reg .pred p, q;\n\t.reg .u32 m;\n\tmax.u32 m, %1, %2;\n\tsetp.eq.u32 p, m, 0xFFFFFFFF;\n\tvote.any.pred q, p;\n\tselp.u32 %0, 1, 0, q;\n\t}" : "=r"(first) : "r"(__float_as_uint(x)), "r"(__float_as_uint(y)));
        if (!first) return;
        x = x2, y = y2;
        asm volatile("{\n\t.reg .pred p, q;\n\t.reg .u32 m;\n\tmax.u32 m, %1, %2;\n\tsetp.eq.u32 p, m, 0xFFFFFFFF;\n\tvote.any.pred q, p;\n\tselp.u32 %0, 1, 0, q;\n\t}" : "=r"(go) : "r"(__float_as_uint(x)), "r"(__float_as_uint(y)));
    } while (go);
}
template <int HOW>
__global__ void k_hand(float* out, float g) {
    extern __shared__ __align__(16) float sm[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5; constexpr int R = 64;
    for (int i = threadIdx.x; i < 2 * R * 64; i += blockDim.x) sm[i] = __uint_as_float(~0u);
    __syncthreads();
    unsigned base = (unsigned) (lane * 8);
    float x = g + lane, y = g - lane;
    const unsigned t0 = clk();
    if (w == 0) put2(base, x, y);
#pragma unroll 1
    for (int r = 0; r < R; ++r) {   // a round: 1 takes 0's, puts its own, 0 takes that
        const unsigned a = base + (unsigned) r * 512u, b = a + 256u, c = a + 512u;
        if (w == 0) {
            if (HOW == 1) bar2<1>(), bar2<2>(), get2(b, x, y); else if (HOW == 2) __syncthreads(), __syncthreads(), get2(b, x, y); else if (HOW == 3) look4(b, x, y); else look2(b, x, y);
            x = fmaf(x, g, 1.f), y = fmaf(y, g, 1.f);
            if (r + 1 < R) put2(c, x, y);
        } else {
            if (HOW == 1) bar2<1>(), get2(a, x, y); else if (HOW == 2) __syncthreads(), get2(a, x, y); else if (HOW == 3) look4(a, x, y); else look2(a, x, y);
            x = fmaf(x, g, 1.f), y = fmaf(y, g, 1.f);
            put2(b, x, y);
            if (HOW == 1) bar2<2>(); else if (HOW == 2) __syncthreads();
        }
    }
    const unsigned t = clk() - t0;
    if (lane == 0) out[w] = (float) t / (2 * R);
    out[4 + threadIdx.x] = x + y;
}
template <int HOW> int one(const char* n, float* d) {
    for (int rep = 0; rep < 2; ++rep) { k_hand<HOW><<<56, 64, 40000>>>(d, 0.5f); CK(cudaDeviceSynchronize()); }
    float h[2]; CK(cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost)); std::printf("%-40s %6.1f clocks a hand-over\n", n, h[0]); return 0;
}
int main() { float* d; CK(cudaMalloc(&d, 4096)); one<0>("looking", d), one<3>("looking, two under way", d), one<1>("a barrier of the two warps", d), one<2>("a barrier of the block (two warps)", d); return 0; }
