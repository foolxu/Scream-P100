// d2_bench.cu (21 Dec 2026): the DFlash 2 drafter alone on two cards (q4e_d2.cu): a prompt's rows and two windows' kept rows into the
// rings, then blocks as graphs with random draft logits: ms a block, and a dump for engine-q35/d2_ref.py (the block and the rings in
// numpy) and bench/d2_check.py (fc's sums, the top 16, the selector).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o d2_bench d2_bench.cu ../src/q4e_d2.cu ../src/gguf_min.cpp
// Run: ./d2_bench DRAFTER.gguf DUMP_DIR [host]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

#include "q4e_d2.hpp"
using namespace q4e;
#define CK(x)                                                                                            \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)), std::exit(1); \
    } while (0)
int main(int argc, char** argv) {
    const std::string dir = argv[2];
    const bool host = argc > 3 && (std::string(argv[3]) == "host" || std::string(argv[3]) == "one");
    const bool one = argc > 3 && std::string(argv[3]) == "one";   // both halves on card 0 (a check on a single card)
    int dev[2] = {0, one ? 0 : 1};
    cudaStream_t st[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        CK(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking));
        if (!host) CK(cudaDeviceEnablePeerAccess(1 - c, 0));
    }
    D2Drafter d(argv[1], dev, st, !host, 248320);
    std::printf("drafter: %.1f MB a card\n", d.bytes / 1e6);
    std::mt19937_64 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    auto put = [&](float* Dst(D2Card&), const std::vector<float>& v) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(dev[c]));
            CK(cudaMemcpy(Dst(d.card(c)), v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());   // (a pageable copy's last part may still be on its way, and the drafter's stream does not wait for it)
        }
    };
    auto sync = [&] {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(dev[c]));
            CK(cudaStreamSynchronize(st[c]));
        }
    };
    auto save = [&](const char* name, const void* p, size_t b, bool devp) {
        std::vector<char> h(b);
        if (devp) {
            CK(cudaSetDevice(0));
            CK(cudaMemcpy(h.data(), p, b, cudaMemcpyDeviceToHost));
        } else std::memcpy(h.data(), p, b);
        std::FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
        std::fwrite(h.data(), 1, b, f), std::fclose(f);
    };
    std::vector<int> hist;
    for (int i = 0; i < 3000; ++i) hist.push_back((int) (rng() % 240000));
    put([](D2Card& k) { return k.pcx; }, rnd((size_t) D2WIN * D2N));
    d.prompt(3000 - D2WIN, hist);
    std::vector<float> all;   // the kept taps, [5][n][N] a window
    int kept = 0;
    std::vector<std::vector<float>> tp;
    for (int w = 0; w < 3; ++w) {   // windows of 4 rows from row 1 on, 2 or 3 kept
        const auto t = rnd((size_t) D2TAPS * D2T * D2N);
        put([](D2Card& k) { return k.taps; }, t);
        const int n = 2 + w % 2;
        for (int j = 0; j < n; ++j) hist.push_back((int) (rng() % 240000));
        d.keep(1, n, hist);
        sync();
        tp.push_back(t), kept += n;
    }
    std::printf("context %d of %zu, rings [%d, %d)\n", d.ctx(hist), hist.size(), d.lo(), d.hi());
    const int P = (int) hist.size(), nv = 32965;
    const auto e = rnd((size_t) 2 * D2N);
    std::memcpy(d.h_emb(), e.data(), e.size() * 4);
    float* lg[2];
    const auto lv = rnd((size_t) 2 * D2DR * nv);
    cudaGraphExec_t ge[2];
    d.inputs(P);
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        CK(cudaMalloc((void**) &lg[c], (size_t) D2DR * nv * 4));
        CK(cudaMemcpy(lg[c], lv.data() + (size_t) c * D2DR * nv, (size_t) D2DR * nv * 4, cudaMemcpyHostToDevice));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeRelaxed));
        d.enqueue_body(c, st[c]);
        d.enqueue_tail(c, st[c], lg[c], nv);
        CK(cudaStreamEndCapture(st[c], &g));
        CK(cudaGraphInstantiate(&ge[c], g, 0));
    }
    auto block = [&] {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(dev[c]));
            CK(cudaGraphLaunch(ge[c], st[c]));
        }
        for (int c = 0; c < 2; ++c) d.results(c);
        sync();
    };
    for (int i = 0; i < 20; ++i) block();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) block();
    std::printf("block without the head: %.3f ms (%s)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200, host ? "through host memory" : "card to card");
    D2Card& k = d.card(0);
    save("emb.bin", e.data(), e.size() * 4, false);
    save("kc.bin", k.kc, (size_t) D2L * D2RING * D2KVD * 2, true), save("vc.bin", k.vc, (size_t) D2L * D2RING * D2KVD * 2, true);
    save("x.bin", k.x, (size_t) D2BLK * D2N * 4, true), save("hid.bin", k.hid, (size_t) D2DR * D2N * 4, true), save("cx.bin", k.cx, (size_t) D2PEND * D2N * 4, true);
    save("gate.bin", k.gout, (size_t) D2DR * D2RANK * 4, true), save("logits.bin", lv.data(), lv.size() * 4, false);
    std::vector<float> tk((size_t) D2TAPS * kept * D2N);
    for (int t = 0; t < D2TAPS; ++t)
        for (int w = 0, at = 0; w < 3; ++w)
            for (int j = 0; j < 2 + w % 2; ++j, ++at)
                std::memcpy(&tk[((size_t) t * kept + at) * D2N], &tp[(size_t) w][((size_t) t * D2T + 1 + j) * D2N], D2N * 4);
    save("tapk.bin", tk.data(), tk.size() * 4, false);
    std::vector<int> ids[2];
    for (int i = 0; i < 2 * nv; ++i) ids[i / nv].push_back((int) (((long long) i * 7919) % 248320));
    const std::vector<int>* ip[2] = {&ids[0], &ids[1]};
    std::FILE* f = std::fopen((dir + "/rows.txt").c_str(), "w");
    std::vector<std::pair<float, int>> c;
    for (int e2 = 0; e2 < D2DR; ++e2) {
        const int prev = 1000 * e2 + 17;
        d.row(e2, prev, ip, c);
        std::fprintf(f, "%d %d", e2, prev);
        for (auto& x : c) std::fprintf(f, " %d:%.5f", x.second, x.first);
        std::fputc('\n', f);
    }
    std::fclose(f);
    f = std::fopen((dir + "/meta.txt").c_str(), "w");
    std::fprintf(f, "P %d\nlo %d\nwin_pos %d\nwin_T %d\nnv %d\n", P, d.lo(), P - kept, kept, nv);
    std::fclose(f);
    // the inputs and the rings the same on both cards?
    auto same = [&](const char* name, const void* p0, const void* p1, size_t b) {
        std::vector<unsigned short> a(b / 2), c2(b / 2);
        CK(cudaSetDevice(dev[0]));
        CK(cudaMemcpy(a.data(), p0, b, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(dev[1]));
        CK(cudaMemcpy(c2.data(), p1, b, cudaMemcpyDeviceToHost));
        size_t k2 = 0, f = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != c2[i]) f = k2++ ? f : i;
        std::printf("  %s: %zu of %zu halfwords differ, first %zu\n", name, k2, a.size(), f);
    };
    {
        D2Card &x = d.card(0), &y = d.card(1);
        same("kc", x.kc, y.kc, (size_t) D2L * D2RING * D2KVD * 2), same("vc", x.vc, y.vc, (size_t) D2L * D2RING * D2KVD * 2);
        same("emb", x.emb, y.emb, (size_t) 2 * D2N * 4), same("ctl", x.ctl, y.ctl, 8), same("cx", x.cx, y.cx, (size_t) D2PEND * D2N * 4);
        same("pcx", x.pcx, y.pcx, (size_t) D2WIN * D2N * 4), same("pend", x.pend, y.pend, (size_t) D2TAPS * D2PEND * D2N * 4);
        for (int il = 0; il < D2L; ++il) {
            const std::string l = "L" + std::to_string(il) + " ";
            auto m = [&](const char* n, const D2Mat& a, const D2Mat& b) { same((l + n).c_str(), a.q, b.q, (size_t) a.rows * a.cols), same((l + n + " d").c_str(), a.d, b.d, (size_t) a.rows * a.cols / 16); };
            m("qkv", x.qkv[il], y.qkv[il]), m("wo", x.wo[il], y.wo[il]), m("aproj", x.aproj[il], y.aproj[il]), m("mproj", x.mproj[il], y.mproj[il]);
            same((l + "abase").c_str(), x.abase[il], y.abase[il], (size_t) 4 * D2N * 4), same((l + "mbase").c_str(), x.mbase[il], y.mbase[il], (size_t) 4 * D2N * 4);
            same((l + "norms").c_str(), x.anorm[il], y.anorm[il], (size_t) D2N * 4), same((l + "fnorm").c_str(), x.fnorm[il], y.fnorm[il], (size_t) D2N * 4), same((l + "qn").c_str(), x.qn[il], y.qn[il], D2HD * 4);
        }
        same("kn", x.kn_all, y.kn_all, (size_t) D2L * D2HD * 4);
    }
    // a layer at a time, eagerly: the buffers that must be the same on both cards
    for (int nl = 1; nl <= D2L; ++nl) {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(dev[c]));
            d.enqueue_layers(c, st[c], nl);
        }
        sync();
        auto cmp = [&](const char* name, float* D2Card::*m, size_t n) {
            std::vector<float> a(n), b(n);
            CK(cudaSetDevice(dev[0]));
            CK(cudaMemcpy(a.data(), d.card(0).*m, n * 4, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(dev[1]));
            CK(cudaMemcpy(b.data(), d.card(1).*m, n * 4, cudaMemcpyDeviceToHost));
            size_t k = 0, f = n;
            for (size_t i = 0; i < n; ++i)
                if (std::memcmp(&a[i], &b[i], 4)) ++k, f = std::min(f, i);
            if (k) std::printf("  layers %d: %s differs in %zu of %zu, first %zu: %g %g\n", nl, name, k, n, f, a[f], b[f]);
        };
        cmp("qkvb", &D2Card::qkvb, (size_t) D2BLK * D2QKV), cmp("part", &D2Card::part, (size_t) D2BLK * D2H * D2NP * (D2HD + 2)), cmp("ao", &D2Card::ao, (size_t) D2BLK * D2Q);
        cmp("dyn", &D2Card::dyn, (size_t) D2BLK * D2DYN), cmp("cv", &D2Card::cv, (size_t) D2BLK * D2N), cmp("o", &D2Card::o, (size_t) D2BLK * D2N);
        cmp("x", &D2Card::x, (size_t) D2BLK * D2N);
        if (nl == 1) save("x1.bin", d.card(0).x, (size_t) D2BLK * D2N * 4, true);
    }
    // both cards the same block?
    std::vector<float> a((size_t) D2BLK * D2N), b(a.size());
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(a.data(), d.card(0).x, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(dev[1]));
    CK(cudaMemcpy(b.data(), d.card(1).x, b.size() * 4, cudaMemcpyDeviceToHost));
    std::printf("the cards' residuals %s\n", std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFER" : "are the same bits");
    return 0;
}
