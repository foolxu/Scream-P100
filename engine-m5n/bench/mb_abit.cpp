// mb_abit.cpp (31 Dec 2026): what the pages' "accessed" marks cost the processor. Linux clears them when RAM is short, also those of page-locked memory, and a core writes each one back at its next read of
// that page. Here clear_refs clears them: batches of 1, 2 and 3 expert halves with the marks there, with the marks gone before every batch, and after a pass that touches every page. No card.
//   g++-13 -O2 -std=c++17 -o mb_abit bench/mb_abit.cpp src/m5n_cpu.cpp -lpthread && numactl -N 0 -m 0 ./mb_abit CPU,CPU,.. WORKERS [KEEP [N]]
#include "../src/m5n_cpu.hpp"
#include <sched.h>
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <immintrin.h>
#include <atomic>
#include <thread>
#include <unistd.h>
#include <pthread.h>
using namespace m5n;
constexpr size_t HALF = 1671168;
using ck = std::chrono::steady_clock;
static double us() { return std::chrono::duration<double, std::micro>(ck::now().time_since_epoch()).count(); }
int main(int, char** v) {
    std::vector<int> cpus;
    for (char* t = strtok(strdup(v[1]), ","); t; t = strtok(nullptr, ",")) cpus.push_back(atoi(t));
    const int nt = atoi(v[2]) + 1, NX = 600;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0], &s); sched_setaffinity(0, sizeof s, &s);
    std::vector<float> tab(CX_TAB);
    for (size_t i = 0; i < CX_TAB; i += 64) { uint32_t b = CX_T0 + (uint32_t) i; float x; std::memcpy(&x, &b, 4); const float t = 16.f * tanhf(x / 16); for (size_t j = i; j < std::min(i + 64, CX_TAB); ++j) tab[j] = t; }
    uint8_t* M = (uint8_t*) mmap(nullptr, NX * HALF, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(M, NX * HALF, MADV_NOHUGEPAGE);
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> base(768);
    alignas(64) static float lat[4 * 768];
    for (auto& x : base) x = nd(g);
    for (int t = 0; t < 4; ++t) for (int i = 0; i < 768; ++i) lat[t * 768 + i] = base[i] + .4f * nd(g);
    for (int e = 0; e < NX; ++e) {   // ~14 % of the units end above 0
        uint8_t* H = M + e * HALF;
        if (e >= 8) { std::memcpy(H, M + (e % 8) * HALF, HALF); continue; }
        for (int r = 0; r < 2048; ++r) {
            const bool neg = g() % 100 < 74;
            for (int b = 0; b < 24; ++b) {
                for (int j = 0; j < 16; ++j) {
                    unsigned q = g(), lo = q & 15, hi = (q >> 4) & 15;
                    if (neg && (q >> 8) % 4 == 0) lo = (lo & 7) | (base[32 * b + j] > 0 ? 8 : 0), hi = (hi & 7) | (base[32 * b + j + 16] > 0 ? 8 : 0);
                    H[(r * 24 + b) * 16 + j] = (uint8_t) (lo | hi << 4);
                }
                H[786432 + r * 24 + b] = (uint8_t) (119 + g() % 4);
            }
        }
        for (size_t i = 0; i < 786432; i += 4) { const uint32_t x = g(); std::memcpy(H + 835584 + i, &x, 4); }
        for (int i = 0; i < 49152; ++i) H[835584 + 786432 + i] = (uint8_t) (112 + g() % 6);
    }
    if (v[3]) CpuExperts::warm_every = atoi(v[3]);
    if (v[3] && v[4]) CpuExperts::warm_n = atoi(v[4]);
    constexpr int RG = CX_RING, FL = CX_FLAGS;
    CpuExperts X(cpus, nt, tab.data());
    alignas(64) static float out[40 * RG][768];
    alignas(64) static volatile uint32_t flag[FL * RG];
    static std::atomic<bool> stop{false};
    std::vector<std::thread> dist;   // DIST threads that take a core from a worker now and then: ~2.5 ms every ~20
    for (int i = 0; i < (getenv("DIST") ? atoi(getenv("DIST")) : 0); ++i)
        dist.emplace_back([&, i] {
            cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpus[(size_t) (1 + i)], &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c);
            std::mt19937 h((unsigned) i);
            while (!stop) { usleep(10000 + h() % 20000); const double w = us(); while (us() - w < 2500) {} }
        });
    uint32_t ticket = 0;
    const auto q = [](std::vector<double>& d, double p) { std::sort(d.begin(), d.end()); return d[(size_t) (p * (d.size() - 1))]; };
    printf("%d workers, one pick a half; us from the hand-out to the last row: middle, mean, 90 %%, max\n   gap us |   1 half                |   2 halves              |   3 halves\n", nt - 1);
    const auto clear = [] { FILE* f = fopen("/proc/self/clear_refs", "w"); if (!f || fputs("1", f) < 0 || fclose(f)) { perror("clear_refs"); exit(1); } };
    const auto touch = [&] { const double t0 = us(); std::vector<std::thread> th; std::atomic<size_t> at{0}; for (int i = 1; i < nt; ++i) th.emplace_back([&, i] { cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpus[(size_t) i], &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); for (size_t a; (a = at.fetch_add(1 << 22)) < NX * HALF;) for (size_t b = a; b < std::min<size_t>(a + (1 << 22), NX * HALF); b += 4096) (void) *(volatile uint8_t*) (M + b); }); for (auto& t : th) t.join(); return us() - t0; };
    const char* what[5] = {"as it is", "marks cleared before every batch", "as it is", "cleared once, then touched", "touched again"};
    for (int round = 0; round < 5; ++round) { const int gap = 300;
        if (round >= 3) { if (round == 3) clear(); const double t = touch(); printf("   (touching %zu pages: %.1f ms, %.0f ns a page and thread)\n", NX * HALF / 4096, t / 1000, t * 1000 * (nt - 1) / (double) (NX * HALF / 4096)); }
        printf("   %-34s |", what[round]);
        for (int k = 1; k <= 3; ++k) {
            std::vector<double> d;
            const int n = 100;
            for (int i = 0; i < n; ++i) {
                if (round == 1) clear();
                CpuJob jb[4];
                for (int j = 0; j < k; ++j) jb[j].half = M + (size_t) (g() % NX) * HALF, jb[j].n = 1, jb[j].t[0] = j % 3, jb[j].row[0] = j;
                const double t0 = us();
                const int r = X.start(jb, k, lat, 3, out[0], flag, ++ticket);
                for (int j = 0; j < k; ++j) while (flag[r * FL + j] != ticket) _mm_pause();
                const double t1 = us();
                X.finish();
                if (i >= n / 10) d.push_back(t1 - t0);
                const double w = us(); while (us() - w < gap) _mm_pause();
            }
            double m = 0; for (double x : d) m += x / (double) d.size();
            const double md = q(d, .5);
            printf(" %5.0f %5.0f %5.0f %5.0f |", md, m, q(d, .9), q(d, 1.));
        }
        printf("\n"); fflush(stdout);
    }
    stop = true;
    for (auto& t : dist) t.join();
    printf("tasks done twice: %zu\n", X.again.load());
}
