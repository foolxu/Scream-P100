// cpu_batch.cpp : the CPU's batch of experts (ds4_cpub.cpp) on made-up weights: checks one against plain FP32 products, then its speed.
//   g++ -O3 -std=c++17 <ds4's CPUFLAGS> bench/cpu_batch.cpp src/ds4_cpub.cpp -o cpu_batch -lpthread ; ./cpu_batch THREADS PICKS EXPERTS TYPE(2|3)
#include "../src/ds4_cpub.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace ds4;
int main(int argc, char** argv) {
    const int nth = argc > 1 ? std::atoi(argv[1]) : 10, n = argc > 2 ? std::atoi(argv[2]) : 192, ne = argc > 3 ? std::atoi(argv[3]) : 40;
    const uint32_t ty = argc > 4 && std::atoi(argv[4]) == 3 ? q4e::G_IQ3_XXS : q4e::G_IQ2_XS;
    const int T = 4096;
    HalfFmt f;
    f.gate.place(ty, 1024, 4096, 0), f.up.place(ty, 1024, 4096, (f.gate.end + 255) & ~(size_t) 255), f.down.place(q4e::G_IQ3_XXS, 4096, 1024, (f.up.end + 255) & ~(size_t) 255);
    f.bytes = (f.down.end + 255) & ~(size_t) 255;
    std::mt19937_64 r(1);
    std::vector<uint8_t> w(f.bytes * 2 * (size_t) ne + 64);
    for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t v = r(); std::memcpy(w.data() + i, &v, 8); }
    uint8_t* W = (uint8_t*) (((uintptr_t) w.data() + 63) & ~(uintptr_t) 63);
    for (int i = 0; i < 2 * ne; ++i)
        for (const MatFmt* m : {&f.gate, &f.up, &f.down})
            for (int k = 0; k < m->rows * m->sb; ++k) ((uint16_t*) (W + f.bytes * i + m->d))[k] = f2h(4e-4f * (1.f + (float) (r() % 1000) / 1000.f));
    std::vector<uint8_t> xv((size_t) T * 4096 + 64);
    uint8_t* x = (uint8_t*) (((uintptr_t) xv.data() + 63) & ~(uintptr_t) 63);
    std::normal_distribution<float> nd;
    for (int i = 0; i < 65536; ++i) x[i] = (uint8_t) std::max(1.f, std::min(255.f, 128.f + 30.f * nd(r)));
    for (size_t i = 65536; i < (size_t) T * 4096; ++i) x[i] = x[(i * 7919) & 65535];
    std::vector<float> xs((size_t) T * 8, 0.01f), wt((size_t) T * 6, 0.2f);
    std::vector<uint16_t> yv((size_t) T * 4096 + 32);
    uint16_t* y = (uint16_t*) (((uintptr_t) yv.data() + 63) & ~(uintptr_t) 63);
    std::vector<int> row((size_t) T), pick((size_t) n * ne);
    for (int t = 0; t < T; ++t) row[(size_t) t] = t;
    for (int e = 0; e < ne; ++e) for (int j = 0; j < n; ++j) pick[(size_t) e * n + j] = (int) ((long) j * T / n) * 6 + e % 6;
    CpuBatch B(nth);
    auto job = [&](int k) {
        BatchJob j;
        for (int e = 0; e < k; ++e) j.e.push_back({&f, {W + f.bytes * 2 * e, W + f.bytes * (2 * e + 1)}, pick.data() + (size_t) e * n, n});
        j.x = x, j.xs = xs.data(), j.w = wt.data(), j.row = row.data(), j.nrow = T, j.y = y;
        return j;
    };
    B.wait(B.submit(job(1)));
    {   // token 0 of expert 0
        std::vector<float> a(4096), h(2048), o(4096, 0.f);
        double e2 = 0, s2 = 0;
        for (int u = 0; u < 2048; ++u) {
            double g = 0, v = 0;
            unpack_row(f.gate, W + f.bytes * (u / 1024), u % 1024, a.data());
            for (int i = 0; i < 4096; ++i) g += a[(size_t) i] * 0.01 * (x[i] - 128);
            unpack_row(f.up, W + f.bytes * (u / 1024), u % 1024, a.data());
            for (int i = 0; i < 4096; ++i) v += a[(size_t) i] * 0.01 * (x[i] - 128);
            g = std::min(g, 10.), h[(size_t) u] = (float) (g / (1 + std::exp(-g)) * std::max(-10., std::min(v, 10.)));
        }
        for (int q = 0; q < 4096; ++q) {
            for (int c = 0; c < 2; ++c) {
                unpack_row(f.down, W + f.bytes * c, q, a.data());
                for (int i = 0; i < 1024; ++i) o[(size_t) q] += 0.2f * a[(size_t) i] * h[(size_t) (c * 1024 + i)];
            }
            e2 += (o[(size_t) q] - h2f(y[q])) * (o[(size_t) q] - h2f(y[q])), s2 += o[(size_t) q] * o[(size_t) q];
        }
        std::printf("error against FP32: %.2e (|y| %.3g)\n", std::sqrt(e2 / s2), std::sqrt(s2 / 4096));
    }
    for (int k = 0; k < 2; ++k) {
        const double b0 = B.busy_ms(), m0 = B.macs();
        const auto t0 = std::chrono::steady_clock::now();
        long id = 0;
        for (int i = 0; i < 12; ++i) id = B.submit(job(ne));
        B.wait(id);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%d threads, %d experts of %d picks: %.1f ms a job, %.2f T products/s, %.0f %% busy\n", nth, ne, n, ms / 12, (B.macs() - m0) / ms * 1e-9, 100 * (B.busy_ms() - b0) / ms / nth);
    }
}
