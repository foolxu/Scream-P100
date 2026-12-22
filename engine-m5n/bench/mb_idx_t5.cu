// mb_idx_t5.cu (22 Dec 2026): the indexer's scores of a reading chunk deep in the context on one P100: k_idx_score_T3 (a thread a key),
// k_idx_score_H (half2) and k_idx_score_T5 (a tiled matrix product, the engine's), and k_topk_list_T2; ms a chunk of 2048 and the rms error.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_idx_t5 bench/mb_idx_t5.cu && ./mb_idx_t5 [P0=230000]
#include "../src/m5n_pf.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
int main(int argc, char** argv) {
    const int p0 = argc > 1 ? atoi(argv[1]) : 230000, T = 256, NQ = 32, ctx = (p0 + T + 67) / 4 * 4;
    const size_t nk = (size_t) p0 + T;
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hk(nk * ID); for (auto& x : hk) x = __float2half(nd(rng));
    std::vector<float> hq((size_t) T * IH * ID), hw((size_t) T * IH);
    for (auto& x : hq) x = 0.08f * nd(rng); for (auto& x : hw) x = nd(rng);
    __half* Ki; float *q, *w, *s[3]; int* list; unsigned* cand;
    CK(cudaMalloc(&Ki, nk * ID * 2)); CK(cudaMalloc(&q, hq.size() * 4)); CK(cudaMalloc(&w, hw.size() * 4)); CK(cudaMalloc(&list, (size_t) T * ITOP * 4)); CK(cudaMalloc(&cand, (size_t) NQ * 2 * TKC * 4));
    for (auto& x : s) { CK(cudaMalloc(&x, (size_t) NQ * ctx * 4)); CK(cudaMemset(x, 0, (size_t) NQ * ctx * 4)); }
    CK(cudaMemcpy(Ki, hk.data(), nk * ID * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    const float ws = 1.f / sqrtf((float) (IH * ID));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto run = [&](const char* name, auto fn, float* o, float* ref) {
        CK(cudaEventRecord(e0));
        for (int t0 = 0; t0 < T; t0 += NQ) fn(t0, p0 + t0 + NQ);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        double err = 0;
        if (o) {
            std::vector<float> x((size_t) NQ * ctx), y(x.size());
            CK(cudaMemcpy(x.data(), o, x.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), ref, y.size() * 4, cudaMemcpyDeviceToHost));
            double se = 0, sr = 0;
            for (int a = 0; a < NQ; ++a) for (int p = 0; p < p0 + T - NQ + a + 1; ++p) { const double d = x[(size_t) a * ctx + p] - y[(size_t) a * ctx + p]; se += d * d, sr += (double) y[(size_t) a * ctx + p] * y[(size_t) a * ctx + p]; }
            err = std::sqrt(se / sr);
        }
        printf("  %-18s %8.2f ms a chunk of 2048, rms error against T3 %.1e\n", name, ms * 2048 / T, err);
    };
    printf("p0 %d\n", p0);
    for (int r = 0; r < 2; ++r) {
    run("k_idx_score_T3", [&](int t0, int nm) { k_idx_score_T3<<<dim3((nm + IK3 - 1) / IK3, (NQ + IQ3 - 1) / IQ3), IK3>>>(q, w, ws, Ki, p0, t0, NQ, s[0], ctx); }, s[0], s[0]);
    run("k_idx_score_H", [&](int t0, int nm) { k_idx_score_H<<<dim3((nm + IK3 - 1) / IK3, (NQ + IQ3 - 1) / IQ3), IK3>>>(q, w, ws, Ki, p0, t0, NQ, s[1], ctx); }, s[1], s[0]);
    run("k_idx_score_T5", [&](int t0, int nm) { k_idx_score_T5<<<dim3((nm + IK5 - 1) / IK5, (NQ + IQ5 - 1) / IQ5), 256>>>(q, w, ws, Ki, p0, t0, NQ, s[2], ctx); }, s[2], s[0]);
    run("k_topk_list_T2", [&](int t0, int nm) { k_topk_list_T2<<<NQ, 1024>>>(s[0], ctx, p0, t0, list, cand); }, nullptr, nullptr);
    }
    return 0;
}
