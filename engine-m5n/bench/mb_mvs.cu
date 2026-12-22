// mb_mvs.cu (21 Dec 2026): the Q8_0 dense products with x staged in shared memory (k_mvTs) against k_mv3q (one vector) and k_mvTq (a
// window's T) on one P100, for the dense shapes a card holds: the same bits, and us a product by rows a warp and threads a block
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_mvs bench/mb_mvs.cu && ./mb_mvs [REPS]
#include "../src/m5n_win.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 100;
    struct Sh { const char* name; int rows, cols, n; };   // n: how many a card has (the token path)
    const Sh sh[] = {{"gw", GROWS_C, N, 32}, {"gwo", N, GZ_C, 32}, {"aw", AROWS_C, N, 8}, {"awo", N, QHC * HD, 8}, {"fu", FDC, N, 12}, {"fd", N, FDC, 12},
                     {"ldown", LAT, N, 28}, {"lup", N, LATC, 28}, {"su", FSC, N, 28}, {"sd", N, FSC, 28}, {"out", VH, N, 1}};
    std::mt19937 rng(1);
    std::vector<int8_t> q((size_t) VH * N);
    for (size_t i = 0; i < q.size(); i += 4) { uint32_t v = rng(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> sc((size_t) VH * N / 32);
    for (auto& v : sc) v = (uint16_t) (0x1400 + rng() % 0x0c00);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(4 * 8192);
    for (auto& v : x) v = nd(rng);
    int8_t* dq; uint16_t* ds; float *dx, *y1, *y2;
    CK(cudaMalloc(&dq, q.size())); CK(cudaMalloc(&ds, sc.size() * 2)); CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&y1, (size_t) 4 * VH * 4)); CK(cudaMalloc(&y2, (size_t) 4 * VH * 4));
    CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto us = [&](auto fn) {
        fn(); fn();
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.f * ms / reps;
    };
    std::vector<float> a((size_t) 4 * VH), b(a.size());
    double tot[4][12] = {};
    for (const Sh& s : sh) {
        const int M = s.rows, C = s.cols;
        auto check = [&](int T) {
            CK(cudaGetLastError());
            CK(cudaMemcpy(b.data(), y2, (size_t) T * M * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                if (M >= 1024) k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx + (size_t) t * C, y1, 0, 0);
                else k_mv3q<2, 1><<<(M + 15) / 16, 256>>>(dq, ds, C, M, dx + (size_t) t * C, y1, 0, 0);
                CK(cudaMemcpy(a.data(), y1, (size_t) M * 4, cudaMemcpyDeviceToHost));
                if (memcmp(a.data(), b.data() + (size_t) t * M, (size_t) M * 4)) return "!DIFF";
            }
            return "";
        };
        float t1 = M >= 1024 ? us([&] { k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx, y1, 0, 0); })
                             : us([&] { k_mv3q<2, 1><<<(M + 15) / 16, 256>>>(dq, ds, C, M, dx, y1, 0, 0); });
        const double gb = (double) M * C * 1.0625 / 1e3;
        printf("%-6s %6dx%-5d T1: k_mv3q %6.1f us (%3.0f GB/s) |", s.name, M, C, t1, gb / t1);
        tot[0][0] += t1 * s.n;
        int k = 1;
#define S1(R, B) { const float t = us([&] { k_mvTs<1, R><<<(M + (B) / 32 * R - 1) / ((B) / 32 * R), B, (size_t) 4 * C>>>(dq, ds, C, M, dx, C, y2, M, 0, 0); }); \
        printf(" R%d/%d %.1f%s", R, B, t, check(1)); tot[0][k++] += t * s.n; }
        S1(4, 256) S1(2, 256) S1(2, 512) S1(2, 1024) S1(1, 512) S1(1, 1024) S1(3, 512)
        printf("\n");
#define ST(T, R, B) { const float t = us([&] { k_mvTs<T, R><<<(M + (B) / 32 * R - 1) / ((B) / 32 * R), B, (size_t) 4 * T * C>>>(dq, ds, C, M, dx, C, y2, M, 0, 0); }); \
        printf(" R%d/%d %.1f (%.2f)%s", R, B, t, t / t1, check(T)); tot[T - 1][k++] += t * s.n; }
#define TT(T) { k = 0; const float t = us([&] { k_mvTq<T, 4><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx, C, y2, M, 0, 0); }); \
        printf("%21s T%d: k_mvTq %6.1f (%.2f) |", "", T, t, t / t1); tot[T - 1][k++] += t * s.n; \
        if ((size_t) 4 * T * C <= 49152) { ST(T, 4, 256) ST(T, 4, 512) ST(T, 2, 512) if (T < 4) ST(T, 1, 512) } printf("\n"); }
        TT(2) TT(3) TT(4)
    }
    printf("a token's dense products on a card, us: T1 k_mv3q %.0f | k_mvTs R4/256 %.0f, R2/256 %.0f, R2/512 %.0f, R2/1024 %.0f, R1/512 %.0f, R1/1024 %.0f, R3/512 %.0f\n",
           tot[0][0], tot[0][1], tot[0][2], tot[0][3], tot[0][4], tot[0][5], tot[0][6], tot[0][7]);
    for (int T = 2; T <= 4; ++T) printf("  T%d: k_mvTq %.0f | R4/256 %.0f, R4/512 %.0f, R2/512 %.0f, R1/512 %.0f\n", T, tot[T - 1][0], tot[T - 1][1], tot[T - 1][2], tot[T - 1][3], tot[T - 1][4]);
    return 0;
}
