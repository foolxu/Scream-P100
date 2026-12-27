// cpu_exp: hy41_cpu's experts against plain FP32 arithmetic, and their speed (one processor; run it on each node). cpu_exp [threads] [first cpu] [gap] [experts]
#include "../src/hy41_cpu.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
static float bf(const uint8_t* p) { uint16_t u; std::memcpy(&u, p, 2); const uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }
static float at(const uint8_t* W, const uint8_t* S, int G, int r, int c) {
    const uint8_t b = W[((size_t) (r / 16) * G + c / 128) * 1024 + (c % 128 / 8) * 64 + (r % 16) * 4 + c % 8 / 2];
    return ((c & 1 ? b >> 4 : b & 15) - 8) * bf(S + ((size_t) (r / 16) * G + c / 128) * 32 + (r % 16) * 2);
}
// the clock right now: a chain of 100,000 additions
static double ghz() {
    const auto t0 = std::chrono::steady_clock::now();
    long a = 1, n = 25000;
    __asm__ volatile("1: add $1, %0\n add $1, %0\n add $1, %0\n add $1, %0\n dec %1\n jnz 1b" : "+r"(a), "+r"(n));
    return 1e5 / (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e9);
}
int main(int argc, char** argv) {
    const int P = argc > 1 ? atoi(argv[1]) : 7, c0 = argc > 2 ? atoi(argv[2]) : 0, gap = argc > 3 ? atoi(argv[3]) : 0, NEX = argc > 4 ? atoi(argv[4]) : 400;   // us between two runs; experts to choose from (few: they are in the caches)
    if (!CpuExperts::supported()) return std::puts("no AVX-512"), 1;
    std::vector<int> cp;
    for (int i = 0; i < P; ++i) cp.push_back(c0 + (i < 4 ? i : i + 4));   // a node: 4 cores, a gap of 4, 4 more (2x Xeon Bronze 3106)
    pin_to({c0});
    uint8_t* H = (uint8_t*) std::aligned_alloc(2 << 20, std::max(NEX, 12) * HALF_EXP / (2 << 20) * (2 << 20) + (2 << 20));
    std::mt19937_64 r(3);
    std::normal_distribution<float> N01;
    for (size_t i = 0; i < std::max(NEX, 12) * HALF_EXP / 8; ++i) ((uint64_t*) H)[i] = r();
    for (int e = 0; e < std::max(NEX, 12); ++e)
        for (size_t i = OFF_GS; i < HALF_EXP; i += 2) { const float f = 0.004f + 0.0000002f * (float) (r() % 10000); uint32_t v; std::memcpy(&v, &f, 4); const uint16_t u = (uint16_t) (v >> 16); std::memcpy(H + e * HALF_EXP + i, &u, 2); }
    std::vector<float> lat(TW * LAT), out(TW * LAT);
    for (auto& v : lat) v = N01(r);
    CpuExperts E(cp, P);
    {   // three experts, tokens 0 .. 6 spread over them, against doubles
        CpuJob J[3] = {{H, 5, {0, 1, 2, 4, 6}, {.1f, .2f, .3f, .4f, .5f}}, {H + 7 * HALF_EXP, 1, {1}, {.7f}}, {H + 9 * HALF_EXP, 2, {6, 0}, {.25f, .5f}}};
        E.run(J, 3, lat.data(), 7, out.data());
        std::vector<double> ref(7 * LAT);
        for (auto& j : J)
            for (int i = 0; i < j.n; ++i) {
                const float* x = &lat[(size_t) j.t[i] * LAT];
                std::vector<double> h(FEC);
                for (int f = 0; f < FEC; ++f) {
                    double g = 0, u = 0;
                    for (int c = 0; c < LAT; ++c) g += at(j.half + OFF_G, j.half + OFF_GS, 12, f, c) * (double) x[c], u += at(j.half + OFF_U, j.half + OFF_US, 12, f, c) * (double) x[c];
                    g = std::min(g, 10.), u = std::max(-10., std::min(u, 10.)), h[f] = g / (1 + std::exp(-g)) * u;
                }
                for (int o = 0; o < LAT; ++o) { double d = 0; for (int f = 0; f < FEC; ++f) d += at(j.half + OFF_D, j.half + OFF_DS, 6, o, f) * h[f]; ref[(size_t) j.t[i] * LAT + o] += j.w[i] * d; }
            }
        double a = 0, b = 0;
        for (size_t i = 0; i < ref.size(); ++i) a += (out[i] - ref[i]) * (out[i] - ref[i]), b += ref[i] * ref[i];
        std::printf("relative error %.2e\n", std::sqrt(a / b));
        if (!(std::sqrt(a / b) < 2e-2)) return 1;
    }
    // read ahead into the caches for so long before they are asked for: 4 or 12 experts, a token or four, all of the list or half of it right
    for (int m : {1, 2, 4, 12}) for (int T : {1, 2, 4}) for (int us : {0, 200, 400}) {
        std::vector<double> all;
        double got = 0;
        for (int rep = 0; rep < 80; ++rep) {
            std::vector<CpuJob> J(m);
            const uint8_t* w[CpuExperts::WARM];
            for (int j = 0; j < m; ++j) { J[j].half = H + (r() % NEX) * HALF_EXP, J[j].n = T, w[j] = J[j].half; for (int i = 0; i < T; ++i) J[j].t[i] = i, J[j].w[i] = .1f; }
            const auto t1 = std::chrono::steady_clock::now();
            auto up = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() >= us * 1e-6; };
            int k = 0;
            if (us) E.warm(w, std::min(m, 9)), k = E.warm_own(up);
            while (!up()) __builtin_ia32_pause();
            const auto t0 = std::chrono::steady_clock::now();
            E.run(J.data(), m, lat.data(), T, out.data());
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (rep > 5) all.push_back(s), got += k / 74.;
        }
        std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
        std::printf("%2d experts x %d tokens, %3d us before: %.1f read by thread 0; median %.1f us, %.1f us an expert half\n", m, T, us, got, all[all.size() / 2] * 1e6, all[all.size() / 2] * 1e6 / m);
    }
    for (int m : {1, 4, 16}) for (int T : {1, 2, 4, 8}) {
        std::vector<CpuJob> J(m);
        double best = 1e9, f = 0;
        std::vector<double> all;
        for (int rep = 0; rep < 60; ++rep) {
            for (int j = 0; j < m; ++j) { J[j].half = H + (r() % NEX) * HALF_EXP, J[j].n = T; for (int i = 0; i < T; ++i) J[j].t[i] = i, J[j].w[i] = .1f; }
            const auto t0 = std::chrono::steady_clock::now();
            E.run(J.data(), m, lat.data(), T, out.data());
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double hz = ghz();
            f += hz / 60;
            if (rep > 5) best = std::min(best, s), all.push_back(s);
            if (gap) { const auto t1 = std::chrono::steady_clock::now(); while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < gap * 1e-6) __builtin_ia32_pause(); }
        }
        std::printf("%2d experts x %d tokens: %7.1f us, %5.1f us an expert half (%.0f GB/s); median %.1f us, %.2f GHz\n", m, T, best * 1e6, best * 1e6 / m, m * HALF_EXP / best / 1e9, (std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end()), all[all.size() / 2]) * 1e6, f);
    }
}
