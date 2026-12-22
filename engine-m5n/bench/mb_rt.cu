// mb_rt.cu (21 Dec 2026): writing's small kernels on one P100: the router's product (k_mv_bf16x4b against k_mv_bf16x4s, the same bits), its
// pick (k_router2), and launch + event overhead
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_rt bench/mb_rt.cu && ./mb_rt [REPS]
#include "../src/m5n_win.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 300;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w((size_t) NE * N);
    for (auto& v : w) { const float f = 0.05f * nd(rng); uint32_t u; memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    std::vector<float> x(N), a(NE), b(NE), bias(NE);
    for (auto& v : x) v = nd(rng);
    for (auto& v : bias) v = 0.01f * nd(rng);
    uint16_t* dw; float *dx, *y1, *y2, *db, *dws; int *dsel, *hsel;
    CK(cudaMalloc(&dw, w.size() * 2)); CK(cudaMalloc(&dx, N * 4)); CK(cudaMalloc(&y1, NE * 4)); CK(cudaMalloc(&y2, NE * 4));
    CK(cudaMalloc(&db, NE * 4)); CK(cudaMalloc(&dws, TK * 4)); CK(cudaMalloc(&dsel, TK * 4)); CK(cudaHostAlloc(&hsel, 4096, cudaHostAllocMapped));
    CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bias.data(), NE * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto us = [&](auto fn) {
        fn(); fn();
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.f * ms / reps;
    };
    const float t0 = us([&] { k_mv_bf16x4b<<<NE / 8, 256>>>(dw, N, NE, dx, y1); });
    CK(cudaMemcpy(a.data(), y1, NE * 4, cudaMemcpyDeviceToHost));
    printf("router product: k_mv_bf16x4b %.1f us (%.0f GB/s) |", t0, NE * N * 2 / 1e3 / t0);
#define V(R, B) { const float t = us([&] { k_mv_bf16x4s<R><<<(NE + (B) / 32 * R - 1) / ((B) / 32 * R), B, N * 4>>>(dw, N, NE, dx, y2); }); \
        CK(cudaMemcpy(b.data(), y2, NE * 4, cudaMemcpyDeviceToHost)); printf(" R%d/%d %.1f%s", R, B, t, memcmp(a.data(), b.data(), NE * 4) ? "!DIFF" : ""); }
    V(1, 256) V(1, 512) V(2, 256) V(2, 512) V(4, 128) V(4, 256) V(4, 512) V(1, 1024)
    void* hd; CK(cudaHostGetDevicePointer(&hd, hsel, 0));
    printf("\nk_router2 %.1f us\n", us([&] { k_router2<<<1, NE>>>(y1, db, 1.f, dsel, dws, (int*) hd); }));
    printf("k_cnt_inc (an empty launch) %.1f us\n", us([&] { k_cnt_inc<<<1, 1>>>((unsigned*) dws); }));
    return 0;
}
