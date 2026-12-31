// mb_both.cpp (30 Dec 2026): a window's missing halves: the bus alone (UP parts, one copy after the other), the processor alone (whole halves), both at once. Runs on one node (numactl), its card
//   mb_both CPU,CPU,.. THREADS
#include "../src/m5n_cpu.hpp"
#include <cuda_runtime.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace m5n;
constexpr size_t HALF = 1671168, UPN = 835584;
#define CK(x) do { const cudaError_t e_ = (x); if (e_) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using ck = std::chrono::steady_clock;
static double us() { return std::chrono::duration<double, std::micro>(ck::now().time_since_epoch()).count(); }
int main(int, char** v) {
    std::vector<int> cpus;
    for (char* t = strtok(strdup(v[1]), ","); t; t = strtok(nullptr, ",")) cpus.push_back(atoi(t));
    const int nt = atoi(v[2]), NX = 40;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0], &s); sched_setaffinity(0, sizeof s, &s);
    std::vector<float> tab(CX_TAB);
    for (size_t i = 0; i < CX_TAB; i += 64) { uint32_t b = CX_T0 + (uint32_t) i; float x; std::memcpy(&x, &b, 4); const float t = 16.f * tanhf(x / 16); for (size_t j = i; j < std::min(i + 64, CX_TAB); ++j) tab[j] = t * t; }
    uint8_t *M, *D;
    CK(cudaHostAlloc((void**) &M, NX * HALF, cudaHostAllocMapped));
    CK(cudaMalloc((void**) &D, 8 * HALF));
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> base(768), lat(4 * 768);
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
    CpuExperts X(cpus, nt, tab.data());
    alignas(64) static float out[40][768];
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    int e = 0;
    const auto med = [](std::vector<double>& d) { std::sort(d.begin(), d.end()); return d[d.size() / 2]; };
    printf("%d threads\n  m halves over the bus (their UP parts), k on the processor (whole, one pick each): the bus alone / with the processor | the processor alone / with the bus, us\n", nt);
    for (int m = 1; m <= 4; ++m) for (int k = 1; k <= 3; ++k) {
        if (k > m || m - k > 1 + (m > 3)) continue;
        std::vector<double> b0, b1, c0, c1;
        for (int i = 0; i < 150; ++i) for (int mode = 0; mode < 3; ++mode) {   // 0 the bus, 1 the processor, 2 both
            CpuJob jb[4];
            const double t0 = us();
            double tb = 0, tc = 0;
            const auto job = [&] { for (int j = 0; j < k; ++j) { jb[j].half = M + (size_t) e * HALF, e = (e + 1) % NX, jb[j].n = 1, jb[j].t[0] = j % 3, jb[j].row[0] = j; } X.start(jb, k, lat.data(), 3, out[0]); };
            if (mode >= 1) job();
            if (mode != 1) {
                for (int j = 0; j < m; ++j) { CK(cudaMemcpyAsync(D + (size_t) j * HALF, M + (size_t) e * HALF, UPN, cudaMemcpyHostToDevice, st)); e = (e + 1) % NX; }
                CK(cudaEventRecord(ev, st));
            }
            if (mode >= 1) X.finish(), tc = us() - t0;   // (the caller works too; if the copies end first their end is seen late: then the bus's time below is an upper bound)
            if (mode != 1) { while (cudaEventQuery(ev) == cudaErrorNotReady) {} tb = us() - t0; }
            if (mode == 0) b0.push_back(tb); if (mode == 1) c0.push_back(tc); if (mode == 2) b1.push_back(tb), c1.push_back(tc);
            const double w = us(); while (us() - w < 150) {}
        }
        printf("  m %d k %d: bus %6.1f / %6.1f   processor %6.1f / %6.1f   both done %6.1f; the bus alone for all %d: ~%.0f\n", m, k, med(b0), med(b1), med(c0), med(c1), std::max(med(b1), med(c1)), m + k, b0[b0.size() / 2] / m * (m + k));
    }
}
