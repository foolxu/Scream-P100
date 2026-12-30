// mb_i2f.cu (28 Dec 2026, 404 Engine): does a byte conversion (I2F.F32.S8 with a byte selector) leave the FFMAs beside it at the full rate? One I2F and n FFMAs that use its
// value, 8 such groups on their way a thread, 16 warps a block, 4 blocks an SM. A half of an SM issues one warp's instruction a clock, so a group takes n + 1 clocks there if
// the converter only costs its issue slot, and never less than 4 (its rate). Beside it PRMT + FADD (s8x4's way: 3 slots) and LDS.128 beside FFMAs (4 clocks of the SM's
// load / store unit each).  Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_i2f mb_i2f.cu     Run: ./mb_i2f (seconds)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "q4e_kern.cuh"
#include "mb_cold.hpp"
using namespace q4e;
constexpr int IT = 2048;
template <int N_, int W> __global__ void __launch_bounds__(512) k_mix(float* out, uint32_t seed, float m) {   // W 0: I2F; 1: PRMT + FADD; 2: nothing (FFMA alone)
    uint32_t a[2]; float f[8][N_];
#pragma unroll
    for (int j = 0; j < 2; ++j) a[j] = seed * (threadIdx.x + 1) + j;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int k = 0; k < N_; ++k) f[j][k] = (float) (threadIdx.x + j + k);
    for (int i = 0; i < IT; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float4 v = make_float4(m, m, m, m); if (W == 0) v = s8x4d<1>(a[g]); if (W == 1) v = s8x4(a[g]);
            const float w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < N_; ++k) f[4 * g + j][k] = fmaf(f[4 * g + j][k], m, w[j]);
            a[g] = a[g] + 0x01030507u;
        }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int k = 0; k < N_; ++k) s += f[j][k];
    if (s == 1.2345f) out[0] = s;
}
template <int F> __global__ void __launch_bounds__(512) k_lds(float* out, float m) {   // one LDS.128 and F FFMAs with its values
    __shared__ __align__(16) float xs[4096]; float s[4] = {0.f, 1.f, 2.f, 3.f}; const int lane = threadIdx.x & 31;
    if (threadIdx.x < 512) xs[threadIdx.x] = threadIdx.x;
    __syncthreads();
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 x = *(const float4*) (xs + 16 * lane + 4 * (lane >> 1) + ((i & 3) * 576 + 4 * g)); const float w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < F; ++j) s[j & 3] = fmaf(w[j & 3], m, s[j & 3]);
            if (F < 4) s[3] += w[3] + w[2] + w[1];
        }
    if (s[0] + s[1] + s[2] + s[3] == 1.2345f) out[0] = s[0];
}
int main() {
    Bench B; B.init(); int nsm, khz; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0)); CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    float* o = B.sink; auto clk = [&](float us, int groups) { return us * 1e-3 * khz / (IT * groups * 32.); };   // a half: 4 blocks x 16 warps / 2 = 32 warps
    auto t = [&](auto n, auto w) { constexpr int NN = decltype(n)::value, W = decltype(w)::value; return clk(B.graph([&] { k_mix<NN, W><<<nsm * 4, 512, 0, B.st>>>(o, 5u, 0.999f); }, 8), 8); };
    auto row = [&](auto n) { std::printf("%d FFMA a value: alone %5.2f, with I2F.S8 %5.2f, with PRMT + FADD %5.2f clocks a value on half an SM\n", decltype(n)::value, t(n, std::integral_constant<int, 2>{}), t(n, std::integral_constant<int, 0>{}), t(n, std::integral_constant<int, 1>{})); std::fflush(stdout); };
    row(std::integral_constant<int, 1>{}); row(std::integral_constant<int, 2>{}); row(std::integral_constant<int, 3>{}); row(std::integral_constant<int, 4>{}); row(std::integral_constant<int, 5>{});
    auto l = [&](auto f) { const float us = B.graph([&] { k_lds<decltype(f)::value><<<nsm * 2, 512, 0, B.st>>>(o, 0.999f); }, 8); std::printf("LDS.128 and %d FFMA: %5.2f clocks a load on the whole SM\n", decltype(f)::value, us * 1e-3 * khz / (IT * 4 * 32.)); };
    l(std::integral_constant<int, 1>{}); l(std::integral_constant<int, 4>{}); l(std::integral_constant<int, 8>{}); l(std::integral_constant<int, 16>{});
}
