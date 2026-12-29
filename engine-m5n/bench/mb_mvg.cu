// mb_mvg.cu (27 Dec 2026): the Q8_0 products of a token and of a verify window with a grid that stays (k_mvTg) against k_mvTs / k_mv3q as
// M5N_MVS=5 picks them: time and bits. mb_mvg [REPS] [SHAPES,]
#include "../src/m5n_win.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s: %s (%d)\n", #x, cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
struct Sh { const char* name; int rows, cols, n; };
static const Sh sh[] = {{"gw", GROWS_C, N, 32}, {"gwo", N, GZ_C, 32}, {"aw", AROWS_C, N, 8}, {"awo", N, QHC * HD, 8}, {"fu", FDC, N, 4}, {"fd", N, FDC, 4},
                        {"su", FSC, N, 28}, {"sd", N, FSC, 28}, {"ldown", LAT, N, 28}, {"lup", N, LATC, 28}, {"head", VH, N, 1}};
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 40;
    const std::string only = argc > 2 ? argv[2] : "";
    std::mt19937 rng(7);
    const size_t MX = (size_t) (only.find("head") != std::string::npos ? VH : 32768) * N;
    std::vector<int8_t> q(MX);
    for (size_t i = 0; i < q.size(); i += 4) { uint32_t v = rng(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> sc(MX / 32);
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
    auto us = [&](const std::function<void()>& fn) {
        fn(); fn();
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.f * ms / reps;
    };
    std::map<std::string, double> tot[5];
    int bad = 0;
    for (const Sh& s : sh) {
        if (only.empty() && s.rows == VH) continue;   // (the output head only when named: 420 MB)
        if (!only.empty() && ("," + only + ",").find("," + std::string(s.name) + ",") == std::string::npos) continue;
        const int M = s.rows, C = s.cols;
        const size_t s4 = (size_t) 4 * C;
        std::vector<float> a((size_t) 4 * M), b((size_t) 4 * M);
#define OLD(T, R, B) k_mvTs<T, R><<<(M + (B) / 32 * R - 1) / ((B) / 32 * R), B, s4 * T>>>(dq, ds, C, M, dx, C, y1, M, 0, 0)
#define NEW(T, R, B, K) put(T, "g" #R "/" #B "x" #K, us([&] { k_mvTg<T, R><<<56 * K, B, s4 * T>>>(dq, ds, C, M, dx, C, y2, M, 0, 0); }));
        float best;
        auto put = [&](int T, const char* nm, float t) {
            CK(cudaGetLastError());
            CK(cudaMemcpy(a.data(), y1, (size_t) T * M * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), y2, (size_t) T * M * 4, cudaMemcpyDeviceToHost));
            const bool d = memcmp(a.data(), b.data(), (size_t) T * M * 4) != 0;
            bad += d;
            printf(" %s %.1f%s", nm, t, d ? "!DIFF" : "");
            CK(cudaMemset(y2, 0, (size_t) 4 * M * 4));
            tot[T][nm] += t * s.n, best = std::min(best, t);
        };
#define TT(T) if (s4 * T <= 49152) { \
            const float o = M == VH ? (T == 1 ? us([&] { k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx, y1, 0, 0); }) : T == 2 ? us([&] { OLD(T, 4, 256); }) : us([&] { OLD(T, 4, 512); })) \
                : T > 1 ? (M < 1024 ? us([&] { OLD(T, 1, 512); }) : us([&] { OLD(T, 4, 512); })) \
                : C < 2048 || (M > 4096 && M < 8192) ? (M >= 1024 ? us([&] { k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(dq, ds, C, M, dx, y1, 0, 0); }) : us([&] { k_mv3q<2, 1><<<(M + 15) / 16, 256>>>(dq, ds, C, M, dx, y1, 0, 0); })) \
                : C == N ? us([&] { OLD(1, 1, 512); }) : us([&] { OLD(1, 2, 512); }); \
            tot[T]["now"] += o * s.n; best = 1e9f; printf("%-5s %5dx%-4d T%d now %6.1f |", T == 1 ? s.name : "", M, C, T, o); \
            NEW(T, 1, 512, 1) NEW(T, 1, 512, 2) NEW(T, 2, 512, 1) NEW(T, 2, 512, 2) NEW(T, 4, 512, 1) NEW(T, 4, 256, 2) \
            printf(" | best %.1f (%.3f)\n", best, best / o); tot[T]["best"] += std::min(best, o) * s.n; }
        TT(1) TT(2) TT(3) TT(4)
        fflush(stdout);
    }
    printf("a card's products, us a token or window :\n");
    for (int T = 1; T <= 4; ++T) { printf("  T%d:", T); for (const auto& k : tot[T]) printf(" %s %.0f |", k.first.c_str(), k.second); printf("\n"); }
    printf(bad ? "%d DIFFER\n" : "all the same bits\n", bad);
    return bad != 0;
}
