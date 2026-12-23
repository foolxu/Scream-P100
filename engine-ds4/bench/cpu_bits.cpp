// cpu_bits.cpp (22 Dec 2026): an expert on the CPU with activations of 16 and of 8 bits.   cpu_bits MODEL.gguf (its first file with block 10)
#include "ds4_cpu.hpp"
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <cmath>
#include <random>
using namespace ds4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double ghz() { const double t = now(); uint64_t a = 1; for (long i = 0; i < 20000000; ++i) asm volatile("add $1,%0" : "+r"(a)); return 20000000 / (now() - t) / 1e9; }
int main(int argc, char** argv) {
    q4e::GgufMin g(argv[1]);
    const int ne = 48; const std::string b = "blk.10.ffn_";
    const GTensor &tg = g.t(b + "gate_exps.weight"), &tu = g.t(b + "up_exps.weight"), &td = g.t(b + "down_exps.weight");
    HalfFmt f;
    f.gate.place(tg.type, 1024, 4096, 0), f.up.place(tu.type, 1024, 4096, (f.gate.end + 255) / 256 * 256);
    f.down.place(td.type, 4096, 1024, (f.up.end + 255) / 256 * 256), f.bytes = (f.down.end + 255) / 256 * 256;
    const size_t mb = ((size_t) ne * 2 * f.bytes + (4u << 20)) >> 21 << 21;
    uint8_t* m = (uint8_t*) std::aligned_alloc(2u << 20, mb); madvise(m, mb, MADV_HUGEPAGE);
    std::vector<std::thread> th;
    for (int w = 0; w < 8; ++w) th.emplace_back([&, w] { for (int e = w; e < ne; e += 8) for (int c = 0; c < 2; ++c) { uint8_t* h = m + ((size_t) e * 2 + c) * f.bytes;
        pack_mat(f.gate, tg.data + (size_t) e * 2048 * tg.row_bytes(), 4096, 1024 * c, 0, h); pack_mat(f.up, tu.data + (size_t) e * 2048 * tu.row_bytes(), 4096, 1024 * c, 0, h); pack_mat(f.down, td.data + (size_t) e * 4096 * td.row_bytes(), 2048, 0, 1024 * c, h); } });
    for (auto& t : th) t.join();
    std::vector<float> x(4096), y(4096), y16(4096);
    { std::mt19937 r(1); std::normal_distribution<float> nd; for (auto& v : x) v = nd(r) * 0.3f; }
    std::printf("one core, scalar: %.2f GHz; gate type %u, down %u\n", ghz(), f.gate.type, f.down.type);
    for (int nt : {9, 10}) { CpuExperts P(nt - 1);
        for (int bits : {16, 8, 16, 8}) {
            P.bits8 = bits == 8;
            double sum = 0, best = 1e9; int n = 0;
            for (int i = 0; i < 600; ++i) { const int e = i * 5 % ne; CpuExpert j{&f, {m + (size_t) e * 2 * f.bytes, m + ((size_t) e * 2 + 1) * f.bytes}, x.data(), 1.f, 0};
                const double t0 = now(); P.start(&j, 1, 1, y.data()), P.wait(); const double t = now() - t0; sum += t, best = std::min(best, t), ++n; }
            if (bits == 16) y16 = y;
            double a = 0, b2 = 0; for (int i = 0; i < 4096; ++i) a += (y[i] - y16[i]) * (y[i] - y16[i]), b2 += y16[i] * y16[i];
            std::printf("  %d threads, %2d bits: %.3f ms (best %.3f); against 16 bits: %.2e\n", nt, bits, sum / n * 1e3, best * 1e3, std::sqrt(a / b2));
        } }
}
