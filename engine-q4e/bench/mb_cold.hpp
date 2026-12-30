// mb_cold.hpp (27 Dec 2026, 404 Engine): a kernel's time in a CUDA graph as the windows run it. warm: the kernel alone, again and again (what the older
// benches time). cold: 96 KB of other code runs before every launch, as ~35 other kernels do in a window, so its code is fetched anew; the other code's own
// time is taken off. Clocks settle first (a launch loop of 0.3 s).
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#ifndef EV_KB   // (the cache holds 128 KB: with 96 a kernel of up to 32 KB loses little, with 160 everything)
#define EV_KB 96
#endif
template <int KB> __global__ void k_evict(float* out, float c, float d) {
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = threadIdx.x + j;
#pragma unroll
    for (int i = 0; i < 96 * KB; ++i) f[i & 7] = fmaf(f[i & 7], c, d);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += f[j];
    if (s == 1.2345f) out[0] = s;
}
// acc takes in what a launch left: a word that is wrong after any one of the launches shows in the end
__global__ void k_fold(unsigned* acc, const unsigned* v, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) acc[i] = acc[i] * 0x9E3779B1u + v[i]; }
struct Bench {
    cudaStream_t st; float* sink; float ev = 0;
    template <class F> float graph(F f, int reps) {
        cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < reps; ++i) f(); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); float best = 1e9f;
        for (int k = 0; k < 5; ++k) { CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms); }
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); return 1e3f * best / reps;
    }
    void evict() { k_evict<EV_KB><<<56, 32, 0, st>>>(sink, 0.999f, 1e-3f); }
    void init() { CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaMalloc(&sink, 4)); for (int i = 0; i < 40; ++i) graph([&] { evict(); }, 200); ev = graph([&] { evict(); }, 200); std::printf("(the other code: %.1f us a launch)\n", ev); }
    template <class F> void time(F f, float& warm, float& cold) { warm = graph(f, 200); cold = graph([&] { evict(); f(); }, 200) - ev; }
};
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
