// mb_gdnstate.cu (27 Dec 2026, 404 Engine): the windows' GDN recurrence, k_w_gdn<T, 96> (now) against k_w_gdn_s<T, LOG, ORD> (q4e_gdnstate.cuh), on card 0.
//   bits: three windows, the second cold, one after another from the same start (random, and all zero as a new conversation has it), with and without a draft: the outputs,
//   the state, the convolution state and every snapshot compared bit for bit; with the log: every state k_gdn_replay makes against k_w_gdn's snapshot of it;
//   time, warm and cold (mb_cold.hpp): over the states of 30 layers in turn, as a window goes (a state then comes from the card's memory and the snapshots go
//   there), and over one state again and again (all of it stays in the L2, as in mb_gdn.cu);
//   the commit of a rejected draft, 30 layers: k_commit's copies against k_gdn_replay.
// Every size the patch switches on, 1 .. 16 rows, with the log as the engine runs it; the two variants (snapshots, state all at once) at 1 .. 5 and 8 rows.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I engine-q4e/bench -o mb_gdnstate engine-q4e/bench/mb_gdnstate.cu
//   -DT_ONLY=3: that size alone (4 kernels to compile, not 44)
#include <algorithm>
#include <string>
#include <type_traits>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_gdnstate.cuh"
#include "mb_cold.hpp"
using namespace q4e;
struct Lay { float *S, *cst, *snap, *csnap, *cw, *dt, *sa, *nw; };
int main() {
    Bench B; B.init(); int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (sms < GS_BLOCKS) { std::printf("k_w_gdn_s needs %d SMs, this card has %d\n", GS_BLOCKS, sms); return 1; }
    const int TM = TMAX, NL = 30, NVH = 16, LDQ = 6176, CS = 3 * 4096; const size_t NS = GS_NS;
    std::mt19937 rng(5); std::normal_distribution<float> nd; auto vec = [&](size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = a * nd(rng); return v; };
    const std::vector<float> h0 = vec(NS, 0.1f), hc = vec(CS, 1.f), z0(NS, 0.f), zc(CS, 0.f);
    std::vector<Lay> L(NL);
    for (auto& l : L) {
        std::vector<float> a = vec(NVH, 0.01f); for (auto& x : a) x = -std::fabs(x);
        l.S = up(h0), l.cst = up(hc), l.cw = up(vec(4 * 4096, 0.7f)), l.dt = up(vec(NVH, 1.f)), l.sa = up(a), l.nw = up(vec(128, 1.f));
        CK(cudaMalloc(&l.snap, (TM - 1) * NS * 4)); CK(cudaMalloc(&l.csnap, (size_t) (TM - 1) * CS * 4)); CK(cudaMemset(l.snap, 0, (TM - 1) * NS * 4)); CK(cudaMemset(l.csnap, 0, (size_t) (TM - 1) * CS * 4));
    }
    const float* qk[3] = {up(vec((size_t) TM * LDQ, 2.f)), up(vec((size_t) TM * LDQ, 2.f)), up(vec((size_t) TM * LDQ, 0.3f))};
    float *o, *rS; CK(cudaMalloc(&o, TM * 2048 * 4)); CK(cudaMalloc(&rS, NS * 4)); int *on = up(std::vector<int>{1}), *no = up(std::vector<int>{0});
    unsigned long long* xw = up(std::vector<unsigned long long>(GS_XW, 0ull)); unsigned* xn = up(std::vector<unsigned>(GS_BLOCKS, 0u));
    std::vector<SnapCopy> t1(1), tn; t1[0].snap = L[0].snap, t1[0].dst = rS, t1[0].n = GS_NS; for (auto& l : L) { SnapCopy c; c.snap = l.snap, c.dst = l.S, c.n = GS_NS; tn.push_back(c); }
    const SnapCopy *tab1 = up(t1), *tabn = up(tn);
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value; std::vector<std::vector<unsigned>> ref[4];
        auto bits = [&](auto f, bool zero, const int* sn, bool log) {   // everything three windows leave
            std::vector<std::vector<unsigned>> r; const Lay& l = L[0]; auto get = [&](const float* p, size_t n) { if (n) r.push_back(down((const unsigned*) p, n)); };
            CK(cudaMemcpy(l.S, (zero ? z0 : h0).data(), NS * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(l.cst, (zero ? zc : hc).data(), (size_t) CS * 4, cudaMemcpyHostToDevice));
            for (int w = 0; w < 3; ++w) {
                CK(cudaMemset(o, 0, TM * 2048 * 4)); CK(cudaMemset(l.snap, 0, (TM - 1) * NS * 4)); CK(cudaMemset(l.csnap, 0, (size_t) (TM - 1) * CS * 4));
                CK(cudaDeviceSynchronize());   // the copies and the memsets go through the null stream, and B.st (non-blocking) does not wait for it: a memset still under way would wipe what f writes
                if (w == 1) B.evict();   // the second window cold, right behind the other code
                f(l, qk[w], sn); CK(cudaStreamSynchronize(B.st)); get(o, (size_t) TM * 2048), get(l.S, NS), get(l.cst, CS), get(l.csnap, (size_t) (T - 1) * CS);
                if (sn == on)
                    for (int k = 0; k < T - 1; ++k) {
                        if (log) { k_gdn_replay<<<16, 256, 0, B.st>>>(tab1, k); CK(cudaStreamSynchronize(B.st)); get(rS, NS); }
                        else get(l.snap + k * NS, NS);
                    }
            }
            return r;
        };
        auto row = [&](const char* nm, bool log, auto kern, auto f) {
            int bad = 0, all = 0; for (int c = 0; c < 4; ++c) { auto r = bits(f, c & 1, c & 2 ? no : on, log); if (ref[c].empty()) ref[c] = r; bad += r.size() != ref[c].size(); for (size_t i = 0; i < std::min(r.size(), ref[c].size()); ++i) bad += r[i] != ref[c][i], ++all; }
            float w[3], c[3]; for (int k = 0; k < 3; ++k) { int i = 0; B.time([&] { const Lay& l = L[k == 2 ? 0 : i++ % NL]; f(l, qk[0], k == 1 ? no : on); }, w[k], c[k]); }
            cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, kern));
            std::printf("T %d %-34s 30 layers: draft warm %6.2f cold %6.2f us, no draft %6.2f %6.2f | one state in the L2 %6.2f %6.2f | %3d registers, %5.1f KB shared, %d B spilled | %s (%d arrays)\n", T, nm, w[0], c[0], w[1], c[1], w[2], c[2], a.numRegs, a.sharedSizeBytes / 1024.0, (int) a.localSizeBytes, bad ? "DIFFERENT" : "same bits", all);
        };
        row("k_w_gdn (now)", false, k_w_gdn<T, 96>, [&](const Lay& l, const float* x, const int* sn) { k_w_gdn<T, 96><<<16, 128, 0, B.st>>>(x, LDQ, l.cw, l.cst, l.csnap, l.S, l.dt, l.sa, l.nw, o, NVH, 1e-6f, l.snap, sn); });
        auto cand = [&](const char* nm, auto lg, auto od) {
            row(nm, decltype(lg)::value, k_w_gdn_s<T, decltype(lg)::value, decltype(od)::value>, [&](const Lay& l, const float* x, const int* sn) {
                k_w_gdn_s<T, decltype(lg)::value, decltype(od)::value><<<GS_BLOCKS, GS_THREADS, 0, B.st>>>(x, l.cw, l.cst, l.csnap, l.S, l.dt, l.sa, l.nw, o, 1e-6f, l.snap, sn, xw, xn); });
        };
        cand("32 SMs, log", std::true_type{}, std::true_type{});
        if constexpr (T <= 5 || T == 8) { cand("32 SMs, snapshots", std::false_type{}, std::true_type{}); cand("32 SMs, log, state all at once", std::true_type{}, std::false_type{}); }
    };
#ifdef T_ONLY
    run(std::integral_constant<int, T_ONLY>{});
#else
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 4>{});
    run(std::integral_constant<int, 5>{}); run(std::integral_constant<int, 6>{}); run(std::integral_constant<int, 7>{}); run(std::integral_constant<int, 8>{});
    run(std::integral_constant<int, 9>{}); run(std::integral_constant<int, 10>{}); run(std::integral_constant<int, 11>{}); run(std::integral_constant<int, 12>{});
    run(std::integral_constant<int, 13>{}); run(std::integral_constant<int, 14>{}); run(std::integral_constant<int, 15>{}); run(std::integral_constant<int, 16>{});
#endif
    for (int keep : {0, 1, 3}) {
        float a, b, c, d; B.time([&] { k_commit<<<dim3(32, NL), 256, 0, B.st>>>(tabn, keep); }, a, b); B.time([&] { k_gdn_replay<<<dim3(16, NL), 256, 0, B.st>>>(tabn, keep); }, c, d);
        std::printf("commit to token %d, 30 layers' states: k_commit %.1f us, k_gdn_replay %.1f us\n", keep, a, c);
    }
}
