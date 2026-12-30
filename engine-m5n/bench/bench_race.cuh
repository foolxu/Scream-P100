// bench_race.cuh: what the writing kernels' benches share: a race of kernels with a check of their bits, synthetic experts and a window's picks
#pragma once
#include "../src/m5n_wr4.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
struct Out { void* p; size_t n; };
struct Run { std::string name; std::function<void()> f; };
// each run 40 x 50 launches behind each other, the median; the outputs against the first run's
static void race(const char* what, const std::vector<Run>& rs, const std::vector<Out>& outs) {
    printf("%s\n", what);
    std::vector<std::vector<uint8_t>> ref;
    for (size_t r = 0; r < rs.size(); ++r) {
        for (const Out& o : outs) CK(cudaMemset(o.p, 0x55, o.n));
        rs[r].f(); CK(cudaDeviceSynchronize());
        size_t bad = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            std::vector<uint8_t> h(outs[i].n); CK(cudaMemcpy(h.data(), outs[i].p, outs[i].n, cudaMemcpyDeviceToHost));
            if (r == 0) ref.push_back(h); else for (size_t k = 0; k < h.size(); k += 4) bad += memcmp(&h[k], &ref[i][k], 4) != 0;
        }
        std::vector<float> t;
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int k = 0; k < 40; ++k) {
            CK(cudaEventRecord(a)); for (int j = 0; j < 50; ++j) rs[r].f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms * 1000 / 50);
        }
        std::sort(t.begin(), t.end());
        printf("  %-28s %7.1f us  %s\n", rs[r].name.c_str(), t[t.size() / 2], r == 0 ? "reference" : bad ? (std::to_string(bad) + " words differ").c_str() : "the same bits");
        fflush(stdout);
    }
}
static std::vector<uint8_t> experts(std::mt19937& g, int n) {   // n halves of random weights with sensible scales
    std::vector<uint8_t> h(HALF_EXP * n);
    for (int e = 0; e < n; ++e) {
        uint8_t* b = h.data() + e * HALF_EXP; for (size_t i = 0; i + 4 <= HALF_EXP; i += 4) { const uint32_t v = g(); memcpy(b + i, &v, 4); }
        for (size_t i = 0; i < UP_SC; ++i) b[UP_QS + i] = (uint8_t) (118 + g() % 3);
        for (size_t i = 0; i < DN_SC; ++i) b[UP_QS + UP_SC + DN_QS + i] = (uint8_t) (118 + g() % 3);
    }
    return h;
}
struct Picks { std::vector<int> sel; int nu; };
static Picks picks(std::mt19937& g, int W, int n) {   // about a third of a token's picks are the token before's
    Picks k;
    for (int t = 0; t < W; ++t) {
        std::vector<int> p; for (int j = 0; j < 3 && t; ++j) p.push_back(k.sel[(size_t) (t - 1) * TK + g() % 3 + 3 * j]);
        while ((int) p.size() < TK) { const int e = g() % n; if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e); }
        k.sel.insert(k.sel.end(), p.begin(), p.end());
    }
    std::vector<int> d = k.sel; std::sort(d.begin(), d.end()); k.nu = (int) (std::unique(d.begin(), d.end()) - d.begin());
    return k;
}
