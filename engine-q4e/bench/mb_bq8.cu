// mb_bq8.cu: q4e's microbenchmark of the window's Q8_0 matrix kernels (4 Dec 2026): k_bq8 against k_gq8 (q4e_win.cuh). Times each kernel alone, 200 launches in a
// CUDA graph, on card 0, for the matrix shapes of the model (rows x 2048 columns) and windows of T = 1..5 tokens; checks that
// every variant gives the same bits as k_bq8. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_bq8 mb_bq8.cu
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "q4e_win.cuh"

using namespace q4e;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// a plain read of the same bytes (the bandwidth's ceiling)
__global__ void k_read(const int4* __restrict__ p, size_t n, int* out) {
    int4 s = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int4 v = __ldg(p + i);
        s.x ^= v.x, s.y ^= v.y, s.z ^= v.z, s.w ^= v.w;
    }
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345678) out[0] = 1;
}

template <class F>
static float time_graph(cudaStream_t st, F launch, int reps = 200) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < reps; ++i) launch();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    return 1e3f * ms / reps;
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int K = 2048, MMAX = 6176;
    std::mt19937 rng(7);
    std::vector<int8_t> hq((size_t) MMAX * K);
    std::vector<__half> hd((size_t) MMAX * K / 32);
    std::vector<float> hx((size_t) TMAX * K);
    for (auto& v : hq) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : hd) v = __float2half((rng() % 1000) * 1e-5f);
    for (auto& v : hx) v = ((int) (rng() % 2001) - 1000) * 1e-3f;
    int8_t* q;
    __half* d;
    float *x, *y0, *y1;
    int *pT, *dummy;
    CK(cudaMalloc(&q, hq.size()));
    CK(cudaMalloc(&d, hd.size() * 2));
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMalloc(&y0, (size_t) TMAX * MMAX * 4));
    CK(cudaMalloc(&y1, (size_t) TMAX * MMAX * 4));
    CK(cudaMalloc(&pT, 4));
    CK(cudaMalloc(&dummy, 4));
    CK(cudaMemcpy(q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    int nsm;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    {
        const size_t n = (size_t) MMAX * K / 16;
        const float us = time_graph(st, [&] { k_read<<<nsm * 8, 256, 0, st>>>((const int4*) q, n, dummy); });
        std::printf("read %.1f MB: %.1f us, %.0f GB/s\n", MMAX * K / 1e6, us, MMAX * K / us / 1e3);
    }
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const size_t sm = (size_t) T * (K + K / 8) * 4;
        CK(cudaFuncSetAttribute(k_gq8<1, 2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        CK(cudaFuncSetAttribute(k_gq8<2, 2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        CK(cudaFuncSetAttribute(k_gq8<4, 2048, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
        for (int M : {6176, 4608, 2048, 512}) {
            int Tv = T;
            CK(cudaMemcpy(pT, &Tv, 4, cudaMemcpyHostToDevice));
            auto ref = [&] {
                if (M >= 2048) k_bq8<4, 16, TS><<<(M + 31) / 32, 256, 0, st>>>(q, d, K, x, K, y0, M, M, pT, 1.f, 0, nullptr, 0);
                else k_bq8<2, 16, TS><<<(M + 15) / 16, 256, 0, st>>>(q, d, K, x, K, y0, M, M, pT, 1.f, 0, nullptr, 0);
            };
            const float t0 = time_graph(st, ref);
            std::vector<float> r0((size_t) T * M), r1((size_t) T * M);
            CK(cudaMemcpy(r0.data(), y0, r0.size() * 4, cudaMemcpyDeviceToHost));
            std::printf("M %4d T %d: k_bq8 %6.1f us (%3.0f GB/s)", M, T, t0, M * K * 1.0625 / t0 / 1e3);
            auto cand = [&](const char* nm, auto kern, int rpw, bool persist) {
                int bps = 0;
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, 256, sm));
                const int full = (M + 8 * rpw - 1) / (8 * rpw);
                const int grid = persist ? std::min(full, nsm * bps) : full;
                CK(cudaMemset(y1, 0, (size_t) TMAX * MMAX * 4));
                const float t1 = time_graph(st, [&] { kern<<<grid, 256, sm, st>>>(q, d, x, K, y1, M, M, 1.f, 0, nullptr, 0, 0, 0); });
                CK(cudaMemcpy(r1.data(), y1, r1.size() * 4, cudaMemcpyDeviceToHost));
                const bool same = std::memcmp(r0.data(), r1.data(), r0.size() * 4) == 0;
                std::printf(" | %s %5.1f%s", nm, t1, same ? "" : " DIFF");
                if (!same && std::getenv("SHOW")) {
                    double mr = 0; long nd = 0; int f = -1;
                    for (size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) { ++nd; if (f < 0) f = (int) i; mr = std::max(mr, (double) std::fabs(r0[i] - r1[i]) / (std::fabs(r0[i]) + 1e-12)); }
                    std::printf(" [%ld of %zu differ, worst rel %.2g, first %d: %.9g / %.9g]", nd, r0.size(), mr, f, f < 0 ? 0.f : r0[f], f < 0 ? 0.f : r1[f]);
                }
                if (M == 6176 && !persist) std::printf("(%d/SM)", bps);
            };
            cand("g1", k_gq8<1, 2048, T>, 1, true);
            cand("g2", k_gq8<2, 2048, T>, 2, true);
            cand("g4", k_gq8<4, 2048, T>, 4, true);
            cand("g1x", k_gq8<1, 2048, T>, 1, false);
            cand("g2x", k_gq8<2, 2048, T>, 2, false);
            std::printf("\n");
        }
    };
    run(std::integral_constant<int, 1>{});
    run(std::integral_constant<int, 2>{});
    run(std::integral_constant<int, 3>{});
    run(std::integral_constant<int, 4>{});
    run(std::integral_constant<int, 5>{});
    return 0;
}
