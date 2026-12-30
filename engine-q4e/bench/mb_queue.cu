// mb_queue.cu (28 Dec 2026, 404 Engine): how many loads an SM takes before the next one has to wait at its issue (and with it everything behind it in its warp). W warps make 24 loads of 512 bytes
// (16 a lane) one after another without using them; the clock after each. A block an SM, 1 SM or all 56.
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
__device__ __forceinline__ unsigned ck() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
template <int BY> __global__ void __launch_bounds__(640) k_queue(const char* q, unsigned* out, size_t span, unsigned z) {
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, W = blockDim.x >> 5; __shared__ unsigned st[20][25]; const char* p = q + ((size_t) (blockIdx.x * W + w) * 24 * 512) % span + BY * ln; unsigned x = 0, c[25];
    __syncthreads(); c[0] = ck();
    float f[24]; m2_each<24>([&](auto k) { constexpr int n = decltype(k)::value; if (BY == 16) { const int4 v = m2_ld4<512 * (n % 24)>(p); f[n] = __int_as_float(v.w); } else f[n] = __int_as_float((int) m5_ld1<512 * n>(p)); c[n + 1] = ck(); });
    float s = __uint_as_float(c[24]);   // (used only now, one after another: nothing may wait before all are out)
#pragma unroll
    for (int i = 0; i < 24; ++i) s = fmaf(s, 1.0001f, f[i]);
    x = __float_as_uint(s);
    if (ln == 0) for (int i = 0; i < 25; ++i) st[w][i] = c[i] - c[0];
    __syncthreads(); if (threadIdx.x == 0) for (int i = 0; i < 25; ++i) out[blockIdx.x * 25 + i] = st[W - 1][i]; if (x == z) out[0] = 1;
}
int main() {
    Bench B; B.init(); unsigned* o = dz<unsigned>(56 * 25); const size_t span = (size_t) 64 << 20; char* q = dz<char>(span + (1 << 20));
    for (int by : {16, 4}) for (int blocks : {1, 56}) for (int W : {1, 2, 4, 10, 20}) {
        for (int r = 0; r < 4; ++r) if (by == 16) k_queue<16><<<blocks, W * 32, 0, B.st>>>(q + r * 512, o, span, 0x7u); else k_queue<4><<<blocks, W * 32, 0, B.st>>>(q + r * 512, o, span, 0x7u);
        CK(cudaStreamSynchronize(B.st)); const auto v = down(o, 56 * 25); std::printf("%2d bytes a lane, %2d SM, %2d warps: clocks after load 1..24:", by, blocks, W);
        for (int i = 1; i < 25; ++i) { std::vector<unsigned> a; for (int b = 0; b < blocks; ++b) a.push_back(v[b * 25 + i]); std::sort(a.begin(), a.end()); std::printf(" %u", a[a.size() / 2]); } std::printf("\n");
    }
}
