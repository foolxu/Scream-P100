// mb_top: k_route_pf's picks (the TK best of 512) against a sort on the host, also with many ties; time of one block and of many
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include "../src/hy41_pf.cuh"
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
int main() {
    std::mt19937 g(3);
    std::normal_distribution<float> nd;
    const int T = 1024;
    std::vector<float> l((size_t) T * NE), b(NE);
    for (int t = 0; t < T; ++t) for (int i = 0; i < NE; ++i) l[(size_t) t * NE + i] = t % 4 == 1 ? (float) (g() % 7) : t % 4 == 2 ? (float) i * 1e-2f : t % 4 == 3 ? -(float) i * 1e-2f : nd(g);
    for (auto& v : b) v = (float) (g() % 3) * 0.01f;
    float *L, *B, *W;
    int* S;
    CK(cudaMalloc(&L, l.size() * 4)), CK(cudaMalloc(&B, NE * 4)), CK(cudaMalloc(&W, T * TK * 4)), CK(cudaMalloc(&S, T * TK * 4));
    CK(cudaMemcpy(L, l.data(), l.size() * 4, cudaMemcpyHostToDevice)), CK(cudaMemcpy(B, b.data(), NE * 4, cudaMemcpyHostToDevice));
    k_route_pf<<<T, 512>>>(L, B, S, W);
    std::vector<int> s(T * TK);
    CK(cudaMemcpy(s.data(), S, s.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    std::vector<float> sc(NE);   // the card's own sigmoid is not the host's: read the scores back through ties of the picks only
    for (int t = 0; t < T; ++t) {
        std::vector<int> o(NE);
        std::iota(o.begin(), o.end(), 0);
        for (int i = 0; i < NE; ++i) sc[i] = 1.f / (1.f + std::exp(-l[(size_t) t * NE + i])) + b[i];
        std::sort(o.begin(), o.end(), [&](int x, int y) { return sc[x] != sc[y] ? sc[x] > sc[y] : x < y; });
        for (int k = 0; k < TK; ++k) if (s[t * TK + k] != o[k] && std::fabs(sc[s[t * TK + k]] - sc[o[k]]) > 2e-7f) ++bad;
        std::vector<int> u(s.begin() + t * TK, s.begin() + (t + 1) * TK);
        std::sort(u.begin(), u.end());
        for (int k = 1; k < TK; ++k) bad += u[k] == u[k - 1];
    }
    std::printf("wrong picks: %d of %d\n", bad, T * TK);
    for (int n : {1, 4, T}) {
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) k_route_pf<<<n, 512>>>(L, B, S, W);
        CK(cudaDeviceSynchronize());
        std::printf("%d tokens: %.2f us a launch\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / 2000);
    }
    return bad != 0;
}
