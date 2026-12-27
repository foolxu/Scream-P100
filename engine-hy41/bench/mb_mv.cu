// mb_mv: the window path's dense products by shape: time a launch, GB/s of weights, and whether a window's rows have k_mv1's bits
#include <cmath>
#include "../src/hy41_kern.cuh"
#include "../src/hy41_mh.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <functional>
#include <random>
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))), CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
struct Sh { const char* n; int rows, cols, type, rg, xg; };
int main() {
    const Sh S[] = {{"gate", 8192, 3072, W_E4M3, 1 << 30, 0}, {"o", 3072, 8192, W_E4M3, 1 << 30, 0}, {"q_b", 8192, 1024, W_E4M3, 1 << 30, 0}, {"k_b", 16384, 192, W_F16, 512, 256}, {"v_b", 8192, 512, W_F16, 256, 512},
                    {"q_a", 1024, 3072, W_F16, 1 << 30, 0}, {"rdown", 1536, 3072, W_F16, 1 << 30, 0}, {"rup", 3072, 1536, W_F16, 1 << 30, 0}, {"sd", 3072, 768, W_F16, 1 << 30, 0}};
    std::mt19937_64 r(1);
    std::normal_distribution<float> N01;
    double tot[8][9] = {};
    for (const Sh& s : S) {
        const size_t nb = (size_t) s.rows * s.cols * (s.type == W_F16 ? 2 : 1);
        std::vector<uint64_t> w(nb / 8);
        for (auto& v : w) v = r() & (s.type == W_F16 ? 0xBBFFBBFFBBFFBBFFull : 0xBFBFBFBFBFBFBFBFull);
        std::vector<uint16_t> sc((size_t) (s.rows / 128 + 1) * (s.cols / 128 + 1), 0x3c00);
        for (auto& v : sc) v += r() % 200;
        std::vector<float> rs(s.rows, 0.25f), x((size_t) 8 * 8192, 0.f);
        const int ldx = 8192;
        for (auto& v : x) v = N01(r);
        MvD d{up(w), up(sc), up(rs), up(x), nullptr, s.rows, s.cols, ldx, s.rows, s.rg, s.xg, s.type, 0, nullptr, 0.25f};
        std::vector<float> z((size_t) 8 * s.rows, 0.f), a(z.size()), b(z.size());
        float* y = up(z);
        d.y = y;
        std::printf("%-6s %5d x %4d %5.1f MB:", s.n, s.rows, s.cols, nb / 1e6);
        auto run = [&](const char* n, int T, int per, int id, const std::function<void(MvG&, int)>& f) {
            MvG g{};
            g.d[0] = d, g.n = 1;
            const int nbk = (s.rows + per - 1) / per;
            g.end[0] = nbk;
            for (int i = 0; i < 5; ++i) f(g, nbk);
            CK(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) f(g, nbk);
            CK(cudaDeviceSynchronize());
            const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 200 * 1e6;
            if (T == 1) {   // reference: every vector alone
                if (id == 0) for (int t = 0; t < 8; ++t) {
                    MvG h = g;
                    h.d[0].x = d.x + (size_t) t * ldx, h.d[0].y = y + (size_t) t * s.rows;
                    f(h, nbk);
                }
                CK(cudaMemcpy(id ? b.data() : a.data(), y, z.size() * 4, cudaMemcpyDeviceToHost));
            } else CK(cudaMemcpy(b.data(), y, z.size() * 4, cudaMemcpyDeviceToHost));
            size_t bad = 0;
            double e = 0, q = 0;
            if (id || T > 1) for (size_t i = 0; i < (size_t) T * s.rows; ++i) bad += a[i] != b[i], e += (a[i] - b[i]) * (double) (a[i] - b[i]), q += a[i] * (double) a[i];
            std::printf(" %s %.0f us%s", n, us, bad ? (std::sqrt(e / q) < 1e-6 ? "~" : std::sqrt(e / q) < 1e-3 ? "" : "!!") : "");
            if (bad && std::sqrt(e / q) >= 1e-6 && T == 4) std::printf(" (%.1e)", std::sqrt(e / q));
            tot[id][T] += us;
        };
        run("1:", 1, mv1_per(s.type), 0, [&](MvG& g, int n) { k_mv1<<<n, 256>>>(g); });
        run("2:", 2, 16, 1, [&](MvG& g, int n) { k_mw<2, 2><<<n, 256>>>(g, 2); }), run("3:", 3, 16, 1, [&](MvG& g, int n) { k_mw<2, 3><<<n, 256>>>(g, 3); }), run("4:", 4, 16, 1, [&](MvG& g, int n) { k_mw<2, 4><<<n, 256>>>(g, 4); });
        run("6:", 6, 16, 1, [&](MvG& g, int n) { k_mw<2, 6><<<n, 256>>>(g, 6); }), run("8:", 8, 16, 1, [&](MvG& g, int n) { k_mw<2, 8><<<n, 256>>>(g, 8); });
        std::printf("\n");
        auto more = [&](const char* n, int per, int id, auto k2, auto k4, auto k8) {
            std::printf("    %-24s", n);
            run("2:", 2, per, id, [&](MvG& g, int n) { k2(g, n); }), run("4:", 4, per, id, [&](MvG& g, int n) { k4(g, n); }), run("8:", 8, per, id, [&](MvG& g, int n) { k8(g, n); });
            std::printf("\n"), std::fflush(stdout);
        };
#define VAR(K, RPW, NT, ID) more(#K " " #RPW " rows a warp, " #NT, NT / 32 * RPW, ID, [](MvG& g, int n) { K<RPW, 2, NT><<<n, NT>>>(g, 2); }, [](MvG& g, int n) { K<RPW, 4, NT><<<n, NT>>>(g, 4); }, [](MvG& g, int n) { K<RPW, 8, NT><<<n, NT>>>(g, 8); })
        VAR(k_mw, 2, 512, 2); VAR(k_mh, 2, 256, 3); VAR(k_mh, 2, 512, 4); VAR(k_mh, 4, 256, 5); VAR(k_mh, 4, 512, 6); VAR(k_mh, 4, 128, 7);
        std::printf("    k_mh, one token         "), run("1:", 1, 32, 1, [&](MvG& g, int n) { k_mh<4, 1, 256><<<n, 256>>>(g, 1); }), run("1:", 1, 32, 1, [&](MvG& g, int n) { k_mh<2, 1, 512><<<n, 512>>>(g, 1); }), std::printf("\n");
    }
    for (int i = 1; i < 8; ++i) std::printf("%d: 2: %.0f 4: %.0f 8: %.0f\n", i, tot[i][2], tot[i][4], tot[i][8]);
    std::printf("all shapes, us: 1: %.0f 2: %.0f 3: %.0f 4: %.0f 6: %.0f 8: %.0f\n", tot[0][1], tot[1][2], tot[1][3], tot[1][4], tot[1][6], tot[1][8]);
}
