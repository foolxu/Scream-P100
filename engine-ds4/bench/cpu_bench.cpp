// cpu_bench.cpp (22 Dec 2026): ds4_cpu's experts from the real file: right (against the plain decoder), and how many a second.
//   cpu_bench MODEL.gguf [layer 10] [experts 48] [threads 9]
#include "../src/ds4_cpu.hpp"
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace ds4;
int main(int argc, char** argv) {
    if (!CpuExperts::supported()) return std::printf("no AVX-512\n"), 1;
    q4e::GgufMin g(argv[1]);
    const int il = argc > 2 ? std::atoi(argv[2]) : 10, ne = argc > 3 ? std::atoi(argv[3]) : 48;
    const std::string b = "blk." + std::to_string(il) + ".ffn_";
    const GTensor &tg = g.t(b + "gate_exps.weight"), &tu = g.t(b + "up_exps.weight"), &td = g.t(b + "down_exps.weight");
    HalfFmt f;
    f.gate.place(tg.type, 1024, 4096, 0), f.up.place(tu.type, 1024, 4096, (f.gate.end + 255) / 256 * 256);
    f.down.place(td.type, 4096, 1024, (f.up.end + 255) / 256 * 256), f.bytes = (f.down.end + 255) / 256 * 256;
    const size_t mb = ((size_t) ne * 2 * f.bytes + (4u << 20)) >> 21 << 21;   // huge pages where the system gives them
    uint8_t* m = (uint8_t*) std::aligned_alloc(2u << 20, mb);
    if (!std::getenv("SMALL")) madvise(m, mb, MADV_HUGEPAGE);
    std::vector<std::thread> th;
    for (int w = 0; w < 8; ++w) th.emplace_back([&, w] {
        for (int e = w; e < ne; e += 8) for (int c = 0; c < 2; ++c) {
            uint8_t* h = m + ((size_t) e * 2 + c) * f.bytes;
            pack_mat(f.gate, tg.data + (size_t) e * 2048 * tg.row_bytes(), 4096, 1024 * c, 0, h);
            pack_mat(f.up, tu.data + (size_t) e * 2048 * tu.row_bytes(), 4096, 1024 * c, 0, h);
            pack_mat(f.down, td.data + (size_t) e * 4096 * td.row_bytes(), 2048, 0, 1024 * c, h);
        }
    });
    for (auto& t : th) t.join();
    std::mt19937 rn(1);
    std::normal_distribution<float> nd;
    std::vector<float> x(4096), y(4096), z(4096, 0.f), h(2048), row(4096);
    for (auto& v : x) v = nd(rn) * 0.3f;
    CpuExpert two[2] = {{&f, {m, m + f.bytes}, x.data(), 0.7f, 0}, {&f, {m + 2 * f.bytes, m + 3 * f.bytes}, x.data(), 0.4f, 0}};
    for (auto& e : two) {
        for (int r = 0; r < 2048; ++r) {
            double a = 0, u = 0;
            unpack_row(f.gate, e.half[r / 1024], r % 1024, row.data());
            for (int i = 0; i < 4096; ++i) a += (double) row[i] * x[i];
            unpack_row(f.up, e.half[r / 1024], r % 1024, row.data());
            for (int i = 0; i < 4096; ++i) u += (double) row[i] * x[i];
            a = std::min(a, 10.0), u = std::max(-10.0, std::min(u, 10.0));
            h[r] = (float) (a / (1 + std::exp(-a)) * u);
        }
        for (int r = 0; r < 4096; ++r) {
            double a = 0;
            for (int c = 0; c < 2; ++c) { unpack_row(f.down, e.half[c], r, row.data()); for (int i = 0; i < 1024; ++i) a += (double) row[i] * h[1024 * c + i]; }
            z[r] += (float) (a * e.w);
        }
    }
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::vector<int> tn;
    for (int i = 4; i < argc; ++i) tn.push_back(std::atoi(argv[i]));
    if (tn.empty()) tn = {9};
    for (int nt : tn) {
        CpuExperts P(nt - 1);
        P.start(two, 2, 1, y.data()), P.wait();
        double d = 0, q = 0;
        for (int r = 0; r < 4096; ++r) d += (y[r] - z[r]) * (double) (y[r] - z[r]), q += (double) z[r] * z[r];
        std::printf("layer %d types %u/%u, half %.2f MB, %2d threads: error %.1e;", il, tg.type, td.type, f.bytes / 1e6, nt, std::sqrt(d / q));
        for (int k : {1, 2, 3, 6}) {   // k experts a layer, all of them cold (ne * 8 MB > L3)
            double best = 1e9, sum = 0;
            int n = 0;
            for (int rep = 0; rep < 6; ++rep) for (int e = 0; e + k <= ne; e += k) {
                CpuExpert j[8];
                for (int i = 0; i < k; ++i) j[i] = {&f, {m + (size_t) (e + i) * 2 * f.bytes, m + ((size_t) (e + i) * 2 + 1) * f.bytes}, x.data(), 1.f, 0};
                const double t0 = now();
                P.start(j, k, 1, y.data()), P.wait();
                const double t = now() - t0;
                best = std::min(best, t), sum += t, ++n;
            }
            std::printf("  %d: %.3f ms (best %.3f)", k, sum / n * 1e3, best * 1e3);
        }
        std::printf("\n");
    }
}
