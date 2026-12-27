// mb_p12: BF16 weights as FP16 rows against the same in 12 bits: time a launch by shape and window, a chunk's product, and whether the bits agree
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "../src/hy41_kern.cuh"
#include "../src/hy41_mh.cuh"
#include "../src/hy41_pf.cuh"
#include "../src/hy41_pf8.cuh"
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))), CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
struct Sh { const char* n; int rows, cols, rg, xg, e8; };
int main() {
    const Sh S[] = {{"gate", 8192, 3072, 1 << 30, 0, 1}, {"o", 3072, 8192, 1 << 30, 0, 1}, {"q_b", 8192, 1024, 1 << 30, 0, 1}, {"o (32)", 3072, 4096, 1 << 30, 0, 1}, {"q_b (32)", 4096, 1024, 1 << 30, 0, 1},
                    {"k_b", 16384, 192, 512, 256, 0}, {"v_b", 8192, 512, 256, 512, 0}, {"q_a", 1024, 3072, 1 << 30, 0, 0}, {"rdown", 1536, 3072, 1 << 30, 0, 0}, {"rup", 3072, 1536, 1 << 30, 0, 0},
                    {"sd", 3072, 768, 1 << 30, 0, 0}, {"mlp up", 4608, 3072, 1 << 30, 0, 1}, {"mlp down", 3072, 4608, 1 << 30, 0, 1}, {"head", 60416, 3072, 1 << 30, 0, 1}};
    std::mt19937_64 r(1);
    std::normal_distribution<float> N01;
    int wrong = 0;
    const int TT = 4096;
    for (const Sh& s : S) {
        const size_t n = (size_t) s.rows * s.cols;
        const int nq = s.cols / 16;
        std::vector<uint64_t> w(n / 4);
        for (auto& v : w) v = r() & (s.e8 ? 0xBFBFBFBFBFBFBFBFull : 0xBFF8BFF8BFF8BFF8ull);
        std::vector<uint16_t> sc((size_t) (s.rows / 128 + 1) * (s.cols / 128), 0x3c00);
        for (auto& v : sc) v += r() % 200;
        const uint16_t* SC = up(sc);
        std::vector<uint32_t> o((size_t) s.rows * nq * 6);
        const uint32_t* h = (const uint32_t*) w.data();
        for (int a = 0; a < s.rows; ++a) for (int q = 0; q < nq; ++q) {
            const int g = q & ~31, l = q & 31, m = std::min(32, nq - g);
            uint32_t* p = &o[((size_t) a * nq + g) * 6];
            for (int i = 0; i < 2; ++i) {
                const uint32_t *u = h + ((size_t) a * nq + q) * 8 + 4 * i, x = u[3];
                p[4 * l + 2 * i] = u[0] | (x >> 3 & 0x00070007u) | (x >> 1 & 0x40004000u);
                p[4 * l + 2 * i + 1] = u[1] | (x >> 6 & 0x00070007u) | (x << 1 & 0x40004000u);
                p[4 * m + 2 * l + i] = u[2] | (x >> 9 & 0x00070007u) | (x << 2 & 0x40004000u);
            }
        }
        std::vector<float> rs(s.rows, 0.25f), x((size_t) 8 * 8192);
        for (auto& v : x) v = N01(r);
        const void* W[2] = {up(w), up(o)};
        float *RS = up(rs), *X = up(x), *Y[2] = {up(std::vector<float>((size_t) 8 * s.rows)), up(std::vector<float>((size_t) 8 * s.rows))};
        std::printf("%-6s %4d x %4d %5.1f MB:", s.n, s.rows, s.cols, n * 2 / 1e6);
        std::vector<float> ref;
        auto run = [&](const char* name, int T, int per, int k, const std::function<void(MvG&, int)>& f) {
            std::vector<float> y((size_t) T * s.rows);
            const int nb = (s.rows + per - 1) / per;
            MvG g{};
            g.n = 1, g.end[0] = nb, g.d[0] = MvD{W[s.e8 ? 0 : k], SC, RS, X, Y[k], s.rows, s.cols, 8192, s.rows, s.rg, s.xg, s.e8 ? W_E4M3 : k ? W_P12 : W_F16, 0, nullptr, s.e8 ? 0.25f : 1.f};
            for (int i = 0; i < 20; ++i) f(g, nb);
            CK(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 300; ++i) f(g, nb);
            CK(cudaDeviceSynchronize());
            const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 300 * 1e6;
            CK(cudaMemcpy(y.data(), Y[k], y.size() * 4, cudaMemcpyDeviceToHost));
            if (ref.empty()) {   // every token alone, FP32 sums
                ref.resize((size_t) 8 * s.rows);
                for (int t = 0; t < 8; ++t) {
                    MvG h = g;
                    h.d[0].x = X + (size_t) t * 8192;
                    f(h, nb);
                    CK(cudaMemcpy(&ref[(size_t) t * s.rows], Y[k], (size_t) s.rows * 4, cudaMemcpyDeviceToHost));
                }
            }
            double e = 0, q = 0;
            for (size_t i = 0; i < y.size(); ++i) e += (y[i] - ref[i]) * (double) (y[i] - ref[i]), q += ref[i] * (double) ref[i];
            const double d = std::sqrt(e / q);
            wrong += !(d < 1e-3);
            std::printf(" %s %.1f%s", name, us, d < 1e-3 ? "" : " (WRONG)");
            if (T == 4) std::printf(" (%.0e)", d);
        };
        run("1:", 1, s.e8 ? 32 : 16, 0, [&](MvG& g, int n) { k_mv1<<<n, 256>>>(g); });
        run("->", 1, 32, 1, [&](MvG& g, int n) { k_mv1p<4><<<n, 256>>>(g); });
        run("2 x 256", 1, 16, 1, [&](MvG& g, int n) { k_mv1p<2><<<n, 256>>>(g); });
        run("4 x 128", 1, 16, 1, [&](MvG& g, int n) { k_mv1p<4, 128><<<n, 128>>>(g); });
        run("8 x 128", 1, 32, 1, [&](MvG& g, int n) { k_mv1p<8, 128><<<n, 128>>>(g); });
        run("k_mp 4 x 128", 1, 16, 1, [&](MvG& g, int n) { k_mp<4, 1, 128><<<n, 128>>>(g, 1); });
        std::printf("\n");
        continue;
#define VAR(NAME, T) std::printf("\n    " NAME), run("", T, 32, 0, [&](MvG& g, int n) { k_mh<T <= 4 ? 4 : 2, T, T <= 4 ? 256 : 512><<<n, T <= 4 ? 256 : 512>>>(g, T); }), \
        run("-> 2 x 256", T, 16, 1, [&](MvG& g, int n) { k_mp<2, T, 256><<<n, 256>>>(g, T); }), \
        run("4 x 256", T, 32, 1, [&](MvG& g, int n) { k_mp<4, T, 256><<<n, 256>>>(g, T); }), \
        run("4 x 512", T, 64, 1, [&](MvG& g, int n) { k_mp<4, T, 512><<<n, 512>>>(g, T); });
        VAR("2 tokens:", 2) VAR("3 tokens:", 3) VAR("4 tokens:", 4) VAR("6 tokens:", 6) VAR("8 tokens:", 8)
        std::printf("\n");
        if (0) {   // a chunk
            const int ldx = s.xg ? 8192 : s.cols;
            std::vector<uint64_t> hx((size_t) TT * ldx / 4);
            for (auto& v : hx) v = r() & 0xB3FFB3FFB3FFB3FFull;
            const __half* HX = (const __half*) up(hx);
            float *XS = up(std::vector<float>(TT, 1.f)), *O[2];
            double ms[2];
            std::vector<float> y[2];
            for (int k = 0; k < 2; ++k) {
                O[k] = up(std::vector<float>((size_t) TT * s.rows));
                const Gm g{W[k], nullptr, RS, HX, XS, O[k], s.rows, s.cols, ldx, s.rows, s.rg, s.xg, TT, 0, 1.f};
                const dim3 d(TT / 128, (s.rows + 63) / 64);
                auto go = [&] { if (k) k_gm8<W_P12, 128, 32, 256, 3><<<d, 128>>>(g, 0); else k_gm8<W_F16, 128, 32, 256, 3><<<d, 128>>>(g, 0); };
                go(), CK(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) go();
                CK(cudaDeviceSynchronize());
                ms[k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20 * 1e3;
                y[k].resize((size_t) TT * s.rows);
                CK(cudaMemcpy(y[k].data(), O[k], y[k].size() * 4, cudaMemcpyDeviceToHost));
            }
            const bool bad = std::memcmp(y[0].data(), y[1].data(), y[0].size() * 4);
            wrong += bad;
            std::printf("\n    %d tokens: %.2f -> %.2f ms%s\n", TT, ms[0], ms[1], bad ? " NOT THE SAME BITS" : ""), std::fflush(stdout);
            CK(cudaFree((void*) HX)), CK(cudaFree(XS)), CK(cudaFree(O[0])), CK(cudaFree(O[1]));
        }
        for (const void* p : W) CK(cudaFree((void*) p));
        CK(cudaFree(RS)), CK(cudaFree(X)), CK(cudaFree(Y[0])), CK(cudaFree(Y[1]));
    }
    std::printf("%d wrong\n", wrong);
    return wrong != 0;
}
