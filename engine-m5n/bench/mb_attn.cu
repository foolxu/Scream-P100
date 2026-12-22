// mb_attn.cu (21 Dec 2026): a chunk's attention when reading (k_attn_T4<2>, the engine's default) against its variants on one
// P100 (21 Dec night: q in registers, scores side by side, K / V loads ahead were the same bits but 1.1-2x slower; the kernel is
// bound by its instructions a key: 8 two-byte K loads and a shuffle tree a head, a long V chain)
// T queries at positions p0 .. p0 + T over random K / V rows (fp16) and sorted random lists of ITOP positions (as the
// indexer's), bit for bit against k_attn_T4<2>, and timed.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_attn bench/mb_attn.cu && ./mb_attn [P0] [T] [REPS]
#include "../src/m5n_pf.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace m5n;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int p0 = argc > 1 ? atoi(argv[1]) : 30000, T = argc > 2 ? atoi(argv[2]) : 2048, reps = argc > 3 ? atoi(argv[3]) : 5;
    const int n = p0 + T;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hk((size_t) n * HD), hv((size_t) n * HD);
    for (auto& x : hk) x = __float2half(nd(rng));
    for (auto& x : hv) x = __float2half(nd(rng));
    std::vector<float> hay((size_t) T * AROWS_C);
    for (auto& x : hay) x = 0.2f * nd(rng);
    std::vector<int> hl((size_t) T * ITOP);
    std::vector<int> pool;
    for (int t = 0; t < T; ++t) {   // a sorted random ITOP of the positions 0 .. p0 + t (the indexer's list is in position order)
        const int np = p0 + t + 1;
        if (np <= ITOP) continue;
        std::vector<int> pick;
        std::uniform_int_distribution<int> ud(0, np - 1);
        std::vector<char> used((size_t) np, 0);
        while ((int) pick.size() < ITOP) {
            const int p = ud(rng);
            if (!used[(size_t) p]) used[(size_t) p] = 1, pick.push_back(p);
        }
        std::sort(pick.begin(), pick.end());
        std::copy(pick.begin(), pick.end(), hl.begin() + (size_t) t * ITOP);
    }
    __half *K, *V;
    float *ay, *o1, *o2;
    int* L;
    CK(cudaMalloc(&K, hk.size() * 2)); CK(cudaMalloc(&V, hv.size() * 2)); CK(cudaMalloc(&ay, hay.size() * 4));
    CK(cudaMalloc(&L, hl.size() * 4)); CK(cudaMalloc(&o1, (size_t) T * QHC * HD * 4)); CK(cudaMalloc(&o2, (size_t) T * QHC * HD * 4));
    CK(cudaMemcpy(K, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(V, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ay, hay.data(), hay.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(L, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> a((size_t) T * QHC * HD), b(a.size());
    auto run = [&](const char* name, auto fn) {
        fn(o2);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = memcmp(a.data(), b.data(), a.size() * 4) == 0;
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn(o2);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("%-28s %8.2f ms a chunk  %s\n", name, ms / reps, same ? "same bits" : "DIFFERENT");
    };
    k_attn_T4<2><<<dim3(QHC / 2, T), 256>>>(ay, K, V, L, p0, 1.f / 16.f, o1);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost));
    printf("p0 %d, T %d (%d queries past ITOP)\n", p0, T, std::max(0, n - std::max(ITOP, p0)));
    run("k_attn_T4<2>", [&](float* o) { k_attn_T4<2><<<dim3(QHC / 2, T), 256>>>(ay, K, V, L, p0, 1.f / 16.f, o); });
    run("k_attn_T4<4>", [&](float* o) { k_attn_T4<4><<<dim3(QHC / 4, T), 256>>>(ay, K, V, L, p0, 1.f / 16.f, o); });
    auto rms = [&] {
        double se = 0, sr = 0;
        for (size_t i = 0; i < a.size(); ++i) se += (double) (a[i] - b[i]) * (a[i] - b[i]), sr += (double) a[i] * a[i];
        printf("    rms error %.2e of the rms output\n", std::sqrt(se / sr));
    };
    run("k_attn_H (half2 pairs)", [&](float* o) { k_attn_H<<<T, 256>>>(ay, K, V, L, p0, 1.f / 16.f, o); });
    rms();
    return 0;
}
