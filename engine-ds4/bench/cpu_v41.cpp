// cpu_v41.cpp : V4.1's experts on the CPU, one at a time (ds4_cpu.cpp) and in batches (ds4_cpub.cpp), on made-up weights of every format: against plain
// FP64 products, then the speed.
//   g++ -O3 -std=c++17 -DDS41 <CPUFLAGS> bench/cpu_v41.cpp src/ds4_cpu.cpp src/ds4_cpub.cpp -o cpu_v41 -lpthread ; ./cpu_v41 THREADS PICKS EXPERTS
#include "../src/ds4_cpu.hpp"
#include "../src/ds4_cpub.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace ds4;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int nth = argc > 1 ? std::atoi(argv[1]) : 10, n = argc > 2 ? std::atoi(argv[2]) : 192, ne = argc > 3 ? std::atoi(argv[3]) : 40, T = 4096;
    const std::pair<const char*, uint32_t> ty[5] = {{"IQ1_S", q4e::G_IQ1_S}, {"IQ1_M", q4e::G_IQ1_M}, {"IQ2_XXS", q4e::G_IQ2_XXS}, {"IQ2_XS", q4e::G_IQ2_XS}, {"IQ2_S", q4e::G_IQ2_S}};
    CpuExperts C(nth - 1);
    CpuBatch B(nth);
    for (int k = 0; k < 5; ++k) {
        const uint32_t tg = ty[k].second, td = ty[(k + 2) % 5].second;
        HalfFmt f[2];
        auto up = [](size_t x) { return (x + 255) / 256 * 256; };
        for (int c = 0; c < 2; ++c)
            f[c].gate.place(tg, EH, EN, 0), f[c].up.place(tg, EH, EN, up(f[c].gate.end)), f[c].down.place(td, EN, EH, up(f[c].up.end), EH * c), f[c].bytes = up(f[c].down.end);
        const size_t hb = f[0].bytes;
        std::mt19937_64 r(1);
        std::vector<uint8_t> w(hb * 2 * (size_t) ne + 64);
        for (size_t i = 0; i + 8 <= w.size(); i += 8) { const uint64_t v = r(); std::memcpy(w.data() + i, &v, 8); }
        uint8_t* W = (uint8_t*) (((uintptr_t) w.data() + 63) & ~(uintptr_t) 63);
        auto half = [&](int e, int c) { return W + hb * (size_t) (2 * e + c); };
        for (int i = 0; i < 2 * ne; ++i)
            for (const MatFmt* m : {&f[i & 1].gate, &f[i & 1].up, &f[i & 1].down})
                for (int j = 0; j < m->rows * m->dn; ++j) ((uint16_t*) (W + hb * i + m->d))[j] = f2h((m->type == q4e::G_IQ1_S || m->type == q4e::G_IQ1_M ? 3e-3f : 6e-4f) * (1.f + (float) (r() % 1000) / 1000.f));
        std::vector<uint8_t> xv((size_t) T * EN + 64);
        uint8_t* x = (uint8_t*) (((uintptr_t) xv.data() + 63) & ~(uintptr_t) 63);
        std::normal_distribution<float> nd;
        for (int i = 0; i < 65536; ++i) x[i] = (uint8_t) std::max(1.f, std::min(255.f, 128.f + 30.f * nd(r)));
        for (size_t i = 65536; i < (size_t) T * EN; ++i) x[i] = x[(i * 7919) & 65535];
        std::vector<float> xs((size_t) T * (EN / 512), 0.01f), wt((size_t) T * 6, 0.2f);
        std::vector<uint16_t> yv((size_t) T * EN + 32);
        uint16_t* y = (uint16_t*) (((uintptr_t) yv.data() + 63) & ~(uintptr_t) 63);
        std::vector<int> row((size_t) T), pick((size_t) n * ne);
        for (int t = 0; t < T; ++t) row[(size_t) t] = t;
        for (int e = 0; e < ne; ++e) for (int j = 0; j < n; ++j) pick[(size_t) e * n + j] = (int) ((long) j * T / n) * 6 + e % 6;
        auto job = [&](int m) {
            BatchJob j;
            for (int e = 0; e < m; ++e) j.e.push_back({{&f[0], &f[1]}, {half(e, 0), half(e, 1)}, pick.data() + (size_t) e * n, n});
            j.x = x, j.xs = xs.data(), j.w = wt.data(), j.row = row.data(), j.nrow = T, j.y = y;
            return j;
        };
        B.wait(B.submit(job(1)));
        std::vector<float> xf((size_t) EN), y1((size_t) EN), a((size_t) EN), h((size_t) 2 * EH);
        for (int i = 0; i < EN; ++i) xf[(size_t) i] = 0.01f * (float) (x[i] - 128);
        const CpuExpert one{{&f[0], &f[1]}, {half(0, 0), half(0, 1)}, xf.data(), 0.2f, 0};
        C.start(&one, 1, 1, y1.data()), C.wait();
        for (int u = 0; u < 2 * EH; ++u) {
            double g = 0, v = 0;
            unpack_row(f[u / EH].gate, half(0, u / EH), u % EH, a.data());
            for (int i = 0; i < EN; ++i) g += (double) a[(size_t) i] * xf[(size_t) i];
            unpack_row(f[u / EH].up, half(0, u / EH), u % EH, a.data());
            for (int i = 0; i < EN; ++i) v += (double) a[(size_t) i] * xf[(size_t) i];
            g = std::min(g, 10.), h[(size_t) u] = (float) (g / (1 + std::exp(-g)) * std::max(-10., std::min(v, 10.)));
        }
        double eb = 0, e1 = 0, s2 = 0;
        for (int q = 0; q < EN; ++q) {
            double o = 0;
            for (int c = 0; c < 2; ++c) {
                unpack_row(f[c].down, half(0, c), q, a.data());
                for (int i = 0; i < EH; ++i) o += 0.2 * a[(size_t) i] * h[(size_t) (c * EH + i)];
            }
            eb += (o - h2f(y[q])) * (o - h2f(y[q])), e1 += (o - y1[(size_t) q]) * (o - y1[(size_t) q]), s2 += o * o;
        }
        std::printf("%-7s down %-7s: error of one %.1e, of a batch %.1e (|y| %.3g)", ty[k].first, ty[(k + 2) % 5].first, std::sqrt(e1 / s2), std::sqrt(eb / s2), std::sqrt(s2 / EN));
        double t1 = now();
        for (int i = 0; i < 300; ++i) {
            const int e = i * 5 % ne;
            const CpuExpert j{{&f[0], &f[1]}, {half(e, 0), half(e, 1)}, xf.data(), 0.2f, 0};
            C.start(&j, 1, 1, y1.data()), C.wait();
        }
        t1 = (now() - t1) / 300;
        const double m0 = B.macs(), t0 = now();
        long id = 0;
        for (int i = 0; i < 6; ++i) id = B.submit(job(ne));
        B.wait(id);
        const double ms = now() - t0;
        std::printf("; %d threads: one %.3f ms (%.1f MB), a batch %.2f T products/s\n", nth, t1, (double) hb * 2e-6, (B.macs() - m0) / ms * 1e-9);
    }
}
