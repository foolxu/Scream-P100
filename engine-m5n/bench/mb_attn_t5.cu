// mb_attn_t5.cu (22 Dec 2026): a reading chunk's attention on one P100 over random K / V rows and sorted lists of 2048 positions: k_attn_T4
// (the default until 22 Dec), k_attn_H (half2) and k_attn5_s + _e + _v (tiled matrix products, the default); ms, the rms error.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_attn_t5 bench/mb_attn_t5.cu && ./mb_attn_t5 [P0] [T] [REPS]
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
    std::vector<float> g((size_t) n); for (auto& x : g) x = nd(rng);
    std::vector<std::pair<float,int>> sc((size_t) n);
    const float sig = argc > 4 ? atof(argv[4]) : 0.8f;
    for (int t = 0; t < T; ++t) {   // a sorted random ITOP of the positions 0 .. p0 + t (the indexer's list is in position order)
        const int np = p0 + t + 1;
        if (np <= ITOP) continue;
        std::vector<int> pick;
        for (int p = 0; p < np; ++p) sc[(size_t) p] = {-(g[(size_t) p] + sig * nd(rng)), p};
        std::nth_element(sc.begin(), sc.begin() + ITOP, sc.begin() + np);
        for (int i = 0; i < ITOP; ++i) pick.push_back(sc[(size_t) i].second);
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
    {
        double u2 = 0, u64 = 0; int c2 = 0, c64 = 0; std::vector<int> st((size_t) n, -1); int stamp = 0;
        for (int t = std::max(0, ITOP - p0); t + 64 <= T; t += 64) {
            for (int G : {2, 64}) { int u = 0; for (int i = t * ITOP; i < (t + G) * ITOP; ++i) if (st[(size_t) hl[(size_t) i]] != stamp) st[(size_t) hl[(size_t) i]] = stamp, ++u; ++stamp;
                if (G == 2) u2 += u, ++c2; else u64 += u, ++c64; }
        }
        if (c2) printf("lists: 2 queries touch %.2f x 2048 keys, 64 %.2f x\n", u2 / c2 / ITOP, u64 / c64 / ITOP);
    }
    float *S, *sm;
    CK(cudaMalloc(&S, (size_t) T * QHC * ITOP * 4)); CK(cudaMalloc(&sm, (size_t) T * QHC * 4));
    run("k_attn5_s + _e + _v", [&](float* o) {
        k_attn5_s<<<dim3(ITOP / A5K, T), 128>>>(ay, K, L, p0, 1.f / 16.f, S);
        k_attn5_e<<<dim3(QHC, T), 256>>>(S, p0, sm);
        k_attn5_v<<<T, 128>>>(S, sm, V, L, p0, o); });
    CK(cudaGetLastError());
    rms();
    run("  k_attn5_s alone", [&](float* o) { k_attn5_s<<<dim3(ITOP / A5K, T), 128>>>(ay, K, L, p0, 1.f / 16.f, S); });
    run("  k_attn5_e alone", [&](float* o) { k_attn5_e<<<dim3(QHC, T), 256>>>(S, p0, sm); });
    run("  k_attn5_v alone", [&](float* o) { k_attn5_v<<<T, 128>>>(S, sm, V, L, p0, o); });
    return 0;
}
