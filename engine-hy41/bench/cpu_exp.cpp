// cpu_exp: hy41_cpu's experts against plain FP32 arithmetic, and their speed (one processor; run it on each node). cpu_exp [threads] [first cpu] [gap] [experts]; DIGEST=1: only a number to compare two builds by
#include "../src/hy41_cpu.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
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
    if (std::getenv("IDLE")) cp.push_back(c0 + (P < 4 ? P : P + 4));
    CpuExperts E(cp, P, std::getenv("IDLE") != nullptr);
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
    if (std::getenv("DIGEST")) {   // 3,000 random lists of 1 to 9 experts and 1 to 8 tokens: a build for AVX-512 and one for AVX2 must print the same number
        uint64_t d = 1469598103934665603ull;
        for (int rep = 0; rep < 3000; ++rep) {
            const int m = 1 + (int) (r() % 9), T = 1 + (int) (r() % TW);
            std::vector<CpuJob> J(m);
            for (auto& j : J) { j.half = H + (r() % std::max(NEX, 12)) * HALF_EXP, j.n = 0; for (int t = 0; t < T; ++t) if (r() % 3 || (!j.n && t == T - 1)) j.t[j.n] = t, j.w[j.n++] = .01f * (float) (r() % 100); }
            E.run(J.data(), m, lat.data(), T, out.data());
            for (size_t i = 0; i < (size_t) T * LAT; ++i) { uint32_t u; std::memcpy(&u, &out[i], 4); d = (d ^ u) * 1099511628211ull; }
        }
        std::printf("digest of 3000 lists %016llx\n", (unsigned long long) d);
        return 0;
    }
    // the first w of m experts read ahead (300 us), then all of them asked for
    if (std::getenv("MIX")) {
        std::atomic<bool> stop{false};
        std::vector<std::thread> gu;
        const int G = atoi(std::getenv("MIX"));   // so many guests on the cores behind the threads of its own (and the idle thread's)
        std::atomic<bool> calm{false};
        std::vector<std::thread> noise;           // NOISE=N: so many threads that work for 0.2 .. 3 ms now and then, anywhere on this processor: as Linux's other programs
        for (int i = 0; i < (std::getenv("NOISE") ? atoi(std::getenv("NOISE")) : 0); ++i) noise.emplace_back([&, i] {
            std::vector<int> any;
            for (int k = 0; k < 8; ++k) any.push_back(c0 + (k < 4 ? k : k + 4));
            pin_to(any);
            std::mt19937_64 q(i + 77);
            while (!calm) {
                std::this_thread::sleep_for(std::chrono::microseconds(500 + q() % 8000));
                const auto t = std::chrono::steady_clock::now();
                const auto d = std::chrono::microseconds(200 + q() % 2800);
                while (std::chrono::steady_clock::now() - t < d) __builtin_ia32_pause();
            }
        });
        const uint8_t* H0 = H;
        int NX = NEX;
        if (const char* h = std::getenv("HELD")) {   // an engine's experts as they lie in RAM (hold.py)
            const int f = open(h, O_RDONLY);
            NX = (int) (lseek(f, 0, SEEK_END) / HALF_EXP) - 1;
            H0 = (const uint8_t*) mmap(nullptr, (size_t) NX * HALF_EXP, PROT_READ, MAP_SHARED | MAP_POPULATE, f, 0);
            if (H0 == MAP_FAILED) return perror(h), 1;
        }
        for (int i = 0; i < G; ++i) gu.emplace_back([&, i] { const int k = 7 - i; pin_to({c0 + (k < 4 ? k : k + 4)}); E.help(7, [&] { return stop.load(); }); });
        {   // guests that come and go: the numbers of one thread alone
            CpuExperts one({c0}, 1);
            std::vector<float> o2(TW * LAT);
            std::atomic<bool> off{false};
            std::thread fly([&] { pin_to({c0 + (P < 4 ? P : P + 4)}); while (!off) { const auto t = std::chrono::steady_clock::now(); E.help(7, [&] { return off.load() || std::chrono::steady_clock::now() - t > std::chrono::microseconds(130); }); std::this_thread::sleep_for(std::chrono::microseconds(50)); } });
            int bad = 0;
            for (int rep = 0; rep < 3000; ++rep) {
                const int m = 1 + (int) (r() % 9), T = 1 + (int) (r() % 4);
                std::vector<CpuJob> J(m);
                const uint8_t* h[CpuExperts::WARM];
                for (auto& j : J) { j.half = H + (r() % NEX) * HALF_EXP, j.n = 0, h[&j - &J[0]] = j.half; for (int t = 0; t < T; ++t) if (r() % 3 || (!j.n && t == T - 1)) j.t[j.n] = t, j.w[j.n++] = .01f * (float) (r() % 100); }
                if (rep & 1) E.warm(h, m);
                E.run(J.data(), m, lat.data(), T, out.data()), one.run(J.data(), m, lat.data(), T, o2.data());
                bad += std::memcmp(out.data(), o2.data(), (size_t) T * LAT * 4) != 0;
            }
            off = true, fly.join();
            std::printf("3000 lists with guests that come and go: %d with other numbers than one thread's\n", bad);
            if (bad) return 1;
        }
        for (int T : {1, 2, 4}) for (int m : {1, 2, 4, 6, 9, 14}) {
            std::printf("%2d x %d tokens:", m, T);
            for (int w = 0; w <= std::min(m, 9); w += m > 4 ? 3 : m > 1 ? m / 2 : 1) {
                std::printf("  %d warm", w);
                {
                    std::vector<double> all;
                    for (int rep = 0; rep < 66; ++rep) {
                        std::vector<CpuJob> J(m);
                        const uint8_t* h[CpuExperts::WARM];
                        for (int j = 0; j < m; ++j) { J[j].half = H0 + (r() % NX) * HALF_EXP, J[j].n = T, J[j].warm = j < w; if (j < w) h[j] = J[j].half; for (int i = 0; i < T; ++i) J[j].t[i] = i, J[j].w[i] = .1f; }
                        const auto t1 = std::chrono::steady_clock::now();
                        auto up = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() >= 300e-6; };
                        if (w) E.warm(h, w), E.warm_own(up);
                        while (!up()) __builtin_ia32_pause();
                        const auto t0 = std::chrono::steady_clock::now();
                        E.run(J.data(), m, lat.data(), T, out.data());
                        if (rep > 5) all.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    }
                    std::sort(all.begin(), all.end());
                    double sum = 0;
                    for (double x : all) sum += x;
                    std::printf(" %.0f (%.0f, %.0f)", all[all.size() / 2] * 1e6, sum / (double) all.size() * 1e6, all.back() * 1e6);
                }
            }
            std::printf(" us\n");
        }
        std::printf("(median, in brackets mean and worst; %ld tasks computed again)\n", CpuExperts::again.load());
        stop = true, calm = true;
        for (auto& t : gu) t.join();
        for (auto& t : noise) t.join();
        return 0;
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
