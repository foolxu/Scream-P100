// mb_l2.cu (28 Dec 2026, 404 Engine): is the P100's prefetch instruction worth anything (PTX prefetch.global.L2 = CCTL.PF2: no register, nobody waits for it), and what does a
// kernel gain when its weights are in the 4 MB L2 already? A window's kernels leave the card's memory idle about two thirds of the time (launches, code, inputs on their way,
// last blocks): a kernel that asks for the next one's weights on its way out would fill that.
//   1  reading R MB: from the card's memory (32 MB of other data read before) and again at once (from the L2)
//   2  the same after a kernel that prefetches them: by PF2 a 32-byte sector, a 64- or 128-byte line; by loads nobody waits for; and what those kernels cost
//   3  a chain of matrix products (k_w_dense, 2,048 x 2,048, 3 tokens, each its own matrix) with the next matrix prefetched by the kernel before: 0, 1, 2, 3, 4 MB of it
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -DQ4E_HCVT -I../src -I. -o mb_l2 mb_l2.cu     Run: ./mb_l2     (about 20 seconds, an estimate)
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "q4e_win.cuh"
#include "q4e_chain.cuh"
#include "mb_cold.hpp"
using namespace q4e;
constexpr int BL = 56, TH = 512;
// every thread reads its share of n bytes, 16 at a time, U loads on their way at once
__global__ void __launch_bounds__(TH) k_read(const char* p, size_t n, int* out) {
    constexpr int U = 8; int s = 0; const size_t st = (size_t) BL * TH * 16;
    for (size_t o = ((size_t) blockIdx.x * TH + threadIdx.x) * 16; o < n; o += st * U) {
        int4 v[U];
#pragma unroll
        for (int i = 0; i < U; ++i) { v[i] = make_int4(0, 0, 0, 0); if (o + i * st < n) v[i] = *(const int4*) (p + o + i * st); }
#pragma unroll
        for (int i = 0; i < U; ++i) s ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
    }
    if (s == 0x12345678) out[0] = s;
}
__device__ __forceinline__ void pf2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__device__ __forceinline__ void drop(const void* p) { asm volatile("{ .reg .b32 t; ld.volatile.global.b32 t, [%0]; }" :: "l"(p)); }   // a load whose value nobody uses
// STEP bytes apart. LD: by loads
template <int STEP, bool LD> __global__ void __launch_bounds__(TH) k_pf(const char* p, size_t n) {
    const size_t st = (size_t) BL * TH * STEP;
#pragma unroll 4
    for (size_t o = ((size_t) blockIdx.x * TH + threadIdx.x) * STEP; o < n; o += st) { if (LD) drop(p + o); else pf2(p + o); }
}
// k_w_dense's product, and behind its rows PF2 for the first pn bytes of the next matrix (a line of 128 bytes a lane)
template <int TT, int STEP> __global__ void __launch_bounds__(608) k_chain(const int8_t* q, const __half* d, const float* X, float* Y, int M, const char* nx, size_t pn) {
    constexpr int WPB = 19, RPW = 2, KP = N + N / 8, NT = WPB * 32, NX = TT * (N / 4), NI = (NX + NT - 1) / NT, DC = dc_of(TT);
    __shared__ __align__(16) float xs[TT * KP];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    float4 v[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) { const int e = tid + j * NT; if (e < NX) v[j] = ((const float4*) X)[e]; }
#pragma unroll
    for (int j = 0; j < NI; ++j) { const int e = tid + j * NT, c4 = e & 511; if (e < NX) *(float4*) (xs + (e >> 9) * KP + 4 * c4 + 4 * (c4 >> 3)) = v[j]; }
    __syncthreads();
    int4 wq[RPW][4]; float sc[RPW][4]; const int r0 = (blockIdx.x * WPB + w) * RPW;
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = min(r0 + i, M - 1); const int4* p = (const int4*) (q + (size_t) r * N) + lane; const __half* h = d + (size_t) r * (N >> 5) + (lane >> 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) wq[i][j] = p[32 * j], sc[i][j] = __half2float(h[16 * j]);
    }
    if (pn)   // behind this kernel's own loads in the queue
        for (size_t o = ((size_t) blockIdx.x * NT + tid) * STEP; o < pn; o += (size_t) gridDim.x * NT * STEP) pf2(nx + o);
    const float* xb = xs + 16 * lane + 4 * (lane >> 1); float a[RPW][TT];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc[RPW][TT];
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 f[RPW];
#pragma unroll
            for (int i = 0; i < RPW; ++i) f[i] = s8x4d<DC>((uint32_t) (k == 0 ? wq[i][j].x : k == 1 ? wq[i][j].y : k == 2 ? wq[i][j].z : wq[i][j].w));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 x4 = *(const float4*) (xb + 576 * j + t * KP + 4 * k);
#pragma unroll
                for (int i = 0; i < RPW; ++i) fma4(acc[i][t], f[i], x4);
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sc[i][j], acc[i][t], a[i][t]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] += __shfl_xor_sync(0xffffffffu, a[i][t], o);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (r0 + i < M)
#pragma unroll
                for (int t = 0; t < TT; ++t) Y[(size_t) t * M + r0 + i] = a[i][t] * 0.15f;
}
int main() {
    Bench B; B.init(); std::mt19937 rng(3);
    const size_t MB = 1 << 20; char* buf; CK(cudaMalloc((void**) &buf, 96 * MB)); { std::vector<unsigned> r(96 * MB / 4); for (auto& v : r) v = rng(); CK(cudaMemcpy(buf, r.data(), 96 * MB, cudaMemcpyHostToDevice)); }
    char* far = buf + 64 * MB; int* sink = (int*) B.sink; const cudaStream_t st = B.st; int k = 0;
    auto rd = [&](const char* p, size_t n) { k_read<<<BL, TH, 0, st>>>(p, n, sink); };
    auto at = [&](size_t n) { return buf + (size_t) (k++ % 7) * 8 * MB + 0 * n; };   // another region each time
    const float ev = B.graph([&] { rd(far, 32 * MB); }, 60); std::printf("32 MB read: %.1f us, %.0f GB/s\n", ev, 32 * MB / ev / 1e3);
    for (float r : {0.5f, 1.f, 2.f, 3.f, 3.5f, 4.f, 6.f}) {
        const size_t n = (size_t) (r * MB);
        const float cold = B.graph([&] { rd(far, 32 * MB); rd(at(n), n); }, 60) - ev, both = B.graph([&] { rd(far, 32 * MB); const char* p = at(n); rd(p, n), rd(p, n); }, 60) - ev;
        std::printf("R %.1f MB: from memory %6.2f us (%4.0f GB/s), again at once %6.2f us (%4.0f GB/s)\n", r, cold, n / cold / 1e3, both - cold, n / (both - cold) / 1e3);
        auto pre = [&](const char* nm, auto pf) {
            const float own = B.graph([&] { rd(far, 32 * MB); pf(at(n)); }, 60) - ev, then = B.graph([&] { rd(far, 32 * MB); const char* p = at(n); pf(p); rd(p, n); }, 60) - ev;
            std::printf("    %-34s the prefetch %6.2f us, the read behind it %6.2f us, together %6.2f\n", nm, own, then - own, then);
        };
        pre("PF2 every 32 bytes", [&](const char* p) { k_pf<32, false><<<BL, TH, 0, st>>>(p, n); }); pre("PF2 every 64 bytes", [&](const char* p) { k_pf<64, false><<<BL, TH, 0, st>>>(p, n); });
        pre("PF2 every 128 bytes", [&](const char* p) { k_pf<128, false><<<BL, TH, 0, st>>>(p, n); }); pre("loads nobody uses, every 32 bytes", [&](const char* p) { k_pf<32, true><<<BL, TH, 0, st>>>(p, n); });
        std::fflush(stdout);
    }
    constexpr int M = 2048; const int nm = 12; const size_t mq = (size_t) M * N, one = mq + (size_t) M * 128;   // 12 matrices of 4.25 MB
    char* w; CK(cudaMalloc((void**) &w, nm * one)); { std::vector<unsigned> r(nm * one / 4); for (auto& v : r) v = rng(); for (int m = 0; m < nm; ++m) { unsigned short* d = (unsigned short*) ((char*) r.data() + m * one + mq); for (int i = 0; i < M * 64; ++i) d[i] = (unsigned short) (0x1400 + (d[i] >> 6)); } CK(cudaMemcpy(w, r.data(), nm * one, cudaMemcpyHostToDevice)); }
    auto chain = [&](auto tt, auto stp) {
        constexpr int T = decltype(tt)::value, S = decltype(stp)::value;
        std::vector<float> x((size_t) (nm + 1) * T * N); for (auto& v : x) v = ((int) (rng() >> 8) - (1 << 23)) * 1e-7f;
        std::vector<float> ref; float t0 = 0.f;
        for (float r : {0.f, 1.f, 2.f, 3.f, 4.25f}) {
            const size_t pn = std::min((size_t) (r * MB), one); float* X = up(x);
            auto go = [&](int i) { const char *q = w + (size_t) (i % nm) * one, *nx = w + (size_t) ((i + 1) % nm) * one; k_chain<T, S><<<54, 608, 0, st>>>((const int8_t*) q, (const __half*) (q + mq), X + (size_t) (i % 2) * T * N, X + (size_t) ((i + 1) % 2) * T * N, M, nx, pn); };
            for (int i = 0; i < 6; ++i) go(i);
            CK(cudaStreamSynchronize(st)); const std::vector<float> y = down(X, (size_t) 2 * T * N); if (ref.empty()) ref = y;
            const bool same = std::memcmp(ref.data(), y.data(), y.size() * 4) == 0; int i = 0; const float us = B.graph([&] { go(i++); }, 240); if (r == 0.f) t0 = us;
            std::printf("chain, %d tokens, %d bytes a PF2: %.2f MB of the next matrix ahead: %6.2f us a launch (%+.2f), %s\n", T, S, r, us, us - t0, same ? "same bits" : "DIFFERENT"); std::fflush(stdout); CK(cudaFree(X));
        }
    };
    chain(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{}); chain(std::integral_constant<int, 3>{}, std::integral_constant<int, 32>{}); chain(std::integral_constant<int, 3>{}, std::integral_constant<int, 128>{});
}
