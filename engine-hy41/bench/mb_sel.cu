// mb_sel: the indexer's search at depth: k_idx_score + k_idx_topk against the reading path's k_ix_score + k_idx_top: time a launch and whether the lists agree
#include "../src/hy41_sel.cuh"
#include "../src/hy41_pf.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using namespace hy41;
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))), CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
// the window's table of turns, as k_start writes it; a block a token
__global__ void k_turns(const int* pos, float2* rope, float b0, float b1) {
    const int i = threadIdx.x;
    rope_row(rope, blockIdx.x, i / (ROT / 2), i % (ROT / 2), pos[blockIdx.x], i < ROT / 2 ? b0 : b1);
}
int main() {
    std::mt19937_64 r(3);
    std::normal_distribution<float> N01;
    const int G = 262144, TM = 8;
    std::vector<uint16_t> pv((size_t) G * IXD);
    for (auto& v : pv) v = (uint16_t) (0x3000 + r() % 0x0c00) | (r() & 1 ? 0x8000 : 0);
    std::vector<float> iq((size_t) TM * IXH * IXD), iw((size_t) TM * IXH);
    for (auto& v : iq) v = N01(r);
    for (auto& v : iw) v = std::fabs(N01(r));
    const __half* pooled = (const __half*) up(pv);
    const float *q = up(iq), *w = up(iw);
    float *a0 = up(std::vector<float>((size_t) TM * (G + 512))), *a1 = up(std::vector<float>((size_t) TM * (G + 512)));
    int *l0 = up(std::vector<int>(TM * TOPPOOL)), *l1 = up(std::vector<int>(TM * TOPPOOL)), *n0 = up(std::vector<int>(TM)), *n1 = up(std::vector<int>(TM));
    float2* rope = up(std::vector<float2>((size_t) RP_N * TW * (ROT / 2)));
    auto us = [&](const std::function<void()>& f) {
        for (int i = 0; i < 5; ++i) f();
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) f();
        CK(cudaDeviceSynchronize());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e4;
    };
    for (int g : {600, 2000, 2049, 4097, 8192, 25000, 32768, 65536, 70000, 131072, 262143}) for (int T : {1, 4, 8}) {
        if (g * 4 + 3 + T >= G * 4) continue;
        std::vector<int> ps(T);
        for (int t = 0; t < T; ++t) ps[t] = g * 4 + 2 + t;
        const int* pos = up(ps), groups = (ps[T - 1]) / KPOOL;
        k_turns<<<T, RP_N * ROT / 2>>>(pos, rope, 1e7f, 1e7f);
        const double s0 = us([&] { k_idx_score<<<dim3((groups + 7) / 8, T), 256>>>(q, w, pooled, pos, groups, rope + TW * (ROT / 2), a0); }), k0 = us([&] { k_idx_topk<<<T, 1024>>>(a0, groups, pos, 0, l0, n0); });
        const double k1 = us([&] { k_idx_top<<<T, 1024>>>(a0, groups, pos, 0, l1, n1); });
        int bad = 0, bad2 = 0;
        {
            const auto x = down(l0, T * TOPPOOL), y = down(l1, T * TOPPOOL), nx = down(n0, T), ny = down(n1, T);
            for (int i = 0; i < T * TOPPOOL; ++i) bad += x[i] != y[i];
            for (int i = 0; i < T; ++i) bad += nx[i] != ny[i];
        }
        const int ld = (groups + 255) / 256 * 256;
        float *q1 = up(iq), *qs = up(std::vector<float>(TM));
        __half* q16 = (__half*) up(std::vector<uint16_t>((size_t) TM * IXH * IXD));
        const double sp = us([&] { k_ix_rope<<<T, 512>>>(q1, ps[0], 1e7f); k_rows16<0, false><<<T, 256>>>(q1, nullptr, IXH * IXD, IXH * IXD, q16, IXH * IXD, qs); });
        CK(cudaMemcpy(q1, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
        k_ix_rope<<<T, 512>>>(q1, ps[0], 1e7f); k_rows16<0, false><<<T, 256>>>(q1, nullptr, IXH * IXD, IXH * IXD, q16, IXH * IXD, qs);
        const double s1 = us([&] { k_ix_score<<<dim3(ld / 256, T), 64>>>(q16, qs, w, pooled, ps[0], ld, a1); });
        k_idx_top<<<T, 1024>>>(a1, ld, pos, 0, l1, n1);
        double e = 0, m = 0;
        {
            const auto x = down(l0, T * TOPPOOL), y = down(l1, T * TOPPOOL);
            const auto u = down(a0, (size_t) T * groups), v = down(a1, (size_t) T * ld);
            for (int i = 0; i < T * TOPPOOL; ++i) bad2 += x[i] != y[i];
            for (int t = 0; t < T; ++t) for (int i = 0; i < ps[t] / KPOOL; ++i) e = std::max(e, (double) std::fabs(u[(size_t) t * groups + i] - v[(size_t) t * ld + i])), m = std::max(m, (double) std::fabs(u[(size_t) t * groups + i]));
        }
        std::printf("%6d groups, %d tokens: scores %6.1f -> %6.1f us (and %.1f before it; error %.1e), choice %6.1f -> %6.1f us, lists differ in %d, with the new scores %d\n", groups, T, s0, s1, sp, e / m, k0, k1, bad, bad2);
        std::fflush(stdout);
    }
    // a sample that misleads: the best ones all between the samples; and ties
    for (int kind = 0; kind < 3; ++kind) {
        const int g = 100000;
        std::vector<float> f(g);
        const long long S = 16384;
        for (auto& v : f) v = kind == 2 ? (float) (r() % 7) : (float) (r() % 1000) * 1e-3f;
        if (kind == 0) { for (int i = 0; i < 3000; ++i) f[(size_t) (r() % S) * g / S + 1] = 5.f + (r() % 100); }
        if (kind == 1) for (long long i = 0; i < S; ++i) f[i * g / S] = i % 16 ? 9.f : 1.f;
        const float* a = up(f);
        const int* pos = up(std::vector<int>(1, g * 4 + 1));
        k_idx_topk<<<1, 1024>>>(a, g, pos, 0, l0, n0);
        const double t1 = us([&] { k_idx_top<<<1, 1024>>>(a, g, pos, 0, l1, n1); });
        const auto x = down(l0, TOPPOOL), y = down(l1, TOPPOOL);
        int bad = 0;
        for (int i = 0; i < TOPPOOL; ++i) bad += x[i] != y[i];
        std::printf("hard case %d: %.1f us, lists differ in %d\n", kind, t1, bad);
    }
}
