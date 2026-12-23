// random sets of experts on the CPU against the same experts one at a time: cpu_mix MODEL.gguf LAYER EXPERTS THREADS SETS
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "ds4_cpu.hpp"
#include "gguf_min.hpp"
using namespace ds4;
int main(int argc, char** argv) {
    q4e::GgufMin g(argv[1]);
    const int il = std::atoi(argv[2]), ne = std::atoi(argv[3]), nt = std::atoi(argv[4]), sets = std::atoi(argv[5]);
    auto name = [&](const char* s) { return "blk." + std::to_string(il) + "." + s + ".weight"; };
    const GTensor &tg = g.t(name("ffn_gate_exps")), &tu = g.t(name("ffn_up_exps")), &td = g.t(name("ffn_down_exps"));
    HalfFmt f;
    f.gate.place(tg.type, 1024, 4096, 0), f.up.place(tu.type, 1024, 4096, (f.gate.end + 255) / 256 * 256);
    f.down.place(td.type, 4096, 1024, (f.up.end + 255) / 256 * 256), f.bytes = (f.down.end + 255) / 256 * 256;
    std::vector<uint8_t> mem((size_t) ne * 2 * f.bytes + 64);
    uint8_t* m = (uint8_t*) (((uintptr_t) mem.data() + 63) & ~(uintptr_t) 63);
    for (int e = 0; e < ne; ++e)
        for (int k = 0; k < 2; ++k) {
            uint8_t* h = m + ((size_t) e * 2 + k) * f.bytes;
            pack_mat(f.gate, tg.data + (size_t) e * 2048 * tg.row_bytes(), 4096, 1024 * k, 0, h);
            pack_mat(f.up, tu.data + (size_t) e * 2048 * tu.row_bytes(), 4096, 1024 * k, 0, h);
            pack_mat(f.down, td.data + (size_t) e * 4096 * td.row_bytes(), 2048, 0, 1024 * k, h);
        }
    std::mt19937 r(7);
    std::normal_distribution<float> nd;
    std::vector<float> x(4 * 4096), y(4 * 4096), z(4096), one((size_t) ne * 4 * 4096);
    for (auto& v : x) v = nd(r) * 0.3f;
    CpuExperts P(nt);
    auto job = [&](int e, int t, float w) { return CpuExpert{&f, {m + (size_t) e * 2 * f.bytes, m + ((size_t) e * 2 + 1) * f.bytes}, x.data() + (size_t) t * 4096, w, t}; };
    long bad = 0;
    double worst = 0;
    for (int s = 0; s < sets; ++s) {
        const int T = 1 + (int) (r() % 4), n = 1 + (int) (r() % (2 * T));
        std::vector<CpuExpert> j;
        for (int i = 0; i < n; ++i) j.push_back(job((int) (r() % ne), (int) (r() % T), 0.1f + 0.1f * (float) (r() % 5)));
        std::stable_sort(j.begin(), j.end(), [](const CpuExpert& a, const CpuExpert& b) { return a.t < b.t; });
        std::fill(y.begin(), y.end(), 0.f);
        P.start(j.data(), n, T, y.data()), P.wait();
        std::vector<float> sum((size_t) T * 4096, 0.f);
        for (auto e : j) {
            const int t = e.t;
            e.t = 0, P.start(&e, 1, 1, z.data()), P.wait();
            for (int i = 0; i < 4096; ++i) sum[(size_t) t * 4096 + i] += z[i];
        }
        double d = 0, q = 0;
        for (int i = 0; i < T * 4096; ++i) d += (y[i] - sum[i]) * (double) (y[i] - sum[i]), q += (double) sum[i] * sum[i];
        const double e = std::sqrt(d / q);
        worst = std::max(worst, e);
        if (e > 1e-5 && bad++ < 8) {
            std::printf("set %d: T %d, off by %.1e:", s, T, e);
            for (auto& i : j) std::printf("  t%d", i.t);
            std::printf("\n");
        }
    }
    std::printf("%d sets, %ld wrong, worst %.1e\n", sets, bad, worst);
}
