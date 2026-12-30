// mb_chain_fw.hpp (28 Dec 2026, 404 Engine): what mb_chain.cu and mb_leap.cu share: random inputs, the comparison bit for bit, a card's side of the exchange with its mixer, the
// engine's own launches for a window of T tokens
#pragma once
#include <algorithm>
#include <string>
#include <thread>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_chain.cuh"
#include "mb_cold.hpp"
using namespace q4e;
constexpr float EP = 1e-6f;            // q4e.cu's EPS
constexpr int MD = LR + HC, MH = 124160;   // di's rows; the head's rows a card (VOCAB / 2)
static int NSM = 56;
template <class K> static int fit(K kern, int threads, size_t sm) { int b = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, sm)); return std::max(b, 1); }
// what a kernel came out as, and whether a block of it can run at all (48 KB of shared memory a block, 96 registers a thread at 19 or 20 warps)
template <class K> static bool show(const char* nm, int T, K kern, int threads, size_t sm) {
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, kern)); int b = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, sm));
    std::printf("%-10s of %d tokens, %d threads: %3d registers, %zu bytes a thread in local memory (spills), %5zu bytes shared, %d block(s) an SM%s\n", nm, T, threads, a.numRegs, a.localSizeBytes, a.sharedSizeBytes + sm, b, b ? "" : "   DOES NOT FIT"); return b > 0;
}
static std::mt19937 rng(11);
static std::vector<float> vec(size_t n, float a) { std::normal_distribution<float> nd; std::vector<float> v(n); for (auto& x : v) x = a * nd(rng); return v; }
static std::vector<int8_t> i8s(size_t n) { std::vector<int8_t> v(n); for (auto& x : v) x = (int8_t) ((int) (rng() % 255) - 127); return v; }
static std::vector<uint16_t> f16s(size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = (uint16_t) (0x1000 + rng() % 0x400); return v; }   // 4.9e-4 .. 9.8e-4
static std::vector<uint16_t> bf16s(size_t n, float a) { std::normal_distribution<float> nd; std::vector<uint16_t> v(n); for (auto& x : v) { const float f = a * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); } return v; }
template <class T> static T* dz(size_t n, int byte = 0) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, byte, n * sizeof(T))); return p; }
template <class T> static void cp(T* to, const T* from, size_t n) { CK(cudaMemcpy(to, from, n * sizeof(T), cudaMemcpyDeviceToDevice)); }
static void put_bits(std::vector<unsigned>& o, const void* p, size_t words) { const auto v = down((const unsigned*) p, words); o.insert(o.end(), v.begin(), v.end()); }
static size_t differ(const std::vector<unsigned>& a, const std::vector<unsigned>& b) { if (a.size() != b.size()) return a.size() + b.size(); size_t n = 0; for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i]; return n; }
// the first candidate (the stock launches) is the reference of the others
struct Cmp {
#ifdef Q4E_STAMP
    // the launch's time line on one clock for the whole card (Q4E_ST_SYNC): for every place the first, the median, the 90 % and the last warp of all, in us since the launch's first warp;
    // behind the bar the median since its own block's first stamp
    template <class F> void lines(F f) {
        static unsigned v[56][20][24]; constexpr int K = 22; std::vector<float> all[K], own[K], byw[K][20], bym[K][56]; const int md = std::getenv("ST_M") ? std::atoi(std::getenv("ST_M")) : 0; unsigned step = 0u; const bool per = std::getenv("ST_W") != nullptr;
        CK(cudaDeviceSynchronize()); std::memset(v, 0, sizeof v); CK(cudaMemcpyToSymbol(g_st, v, sizeof v));
        for (int r = 0; r < 9; ++r) {
            if (std::getenv("ST_COLD")) B.graph([&] { B.evict(); f(); }, 12); else B.graph(f, 12);   // ST_COLD=1: other code before every launch
            CK(cudaStreamSynchronize(B.st)); CK(cudaMemcpyFromSymbol(v, g_st, sizeof v)); if (!v[0][0][23]) { std::printf("      (no Q4E_ST_SYNC in this kernel)\n"); return; }
            const unsigned t0 = v[0][0][22]; float z = 1e9f, st[56]; for (int b = 0; b < 56; ++b) if (v[b][0][22] != t0) step = std::max(step, std::min(v[b][0][22] - t0, t0 - v[b][0][22]));
            auto at = [&](int b, int w, int i) { return (float) (int) (v[b][0][22] - t0) * 1e-3f + (float) (int) (v[b][w][i] - v[b][0][23]) / 1328.f; };   // us since block 0's step of the timer
            for (int b = 0; b < 56; ++b) { st[b] = 1e9f; for (int w = 0; w < 20; ++w) if (v[b][w][0]) st[b] = std::min(st[b], at(b, w, 0)); z = std::min(z, st[b]); }
            for (int b = 0; b < 56; ++b) for (int w = 0; w < 20; ++w) for (int i = 0; i < K; ++i) if (v[b][w][i]) all[i].push_back(at(b, w, i) - z), own[i].push_back(at(b, w, i) - st[b]), byw[i][w].push_back(at(b, w, i) - z), bym[i][md ? b % md : 0].push_back(at(b, w, i) - z);
        }
        if (all[0].empty()) return; auto q = [](std::vector<float>& a, float p) { std::sort(a.begin(), a.end()); return a[(size_t) (p * (a.size() - 1))]; };
        std::printf("      place    first   median     90 %%     last |  own block's clock   (the timer's steps differ by %u ns)\n", step); for (int i = 0; i < K; ++i) if (!all[i].empty()) std::printf("      %2d    %8.2f %8.2f %8.2f %8.2f | %8.2f   (%zu)\n", i, q(all[i], 0.f), q(all[i], .5f), q(all[i], .9f), q(all[i], 1.f), q(own[i], .5f), all[i].size() / 9);
        if (md) for (int i = 0; i < K; ++i) if (!all[i].empty()) { std::printf("      b %2d ", i); for (int m = 0; m < md; ++m) if (!bym[i][m].empty()) std::printf(" %5.1f (%5.1f)", q(bym[i][m], .5f), q(bym[i][m], 1.f)); std::printf("\n"); }   // ST_M=3: the median (the last) of the blocks b with the same b % 3
        if (per) for (int i = 0; i < K; ++i) if (!all[i].empty()) { std::printf("      w %2d ", i); for (int w = 0; w < 20; ++w) if (byw[i][w].empty()) std::printf("     ."); else std::printf(" %5.1f", q(byw[i][w], .5f)); std::printf("\n"); }   // ST_W=1: the median of each warp
        if (std::getenv("ST_H")) {   // ST_H=32: the warps' medians in the blocks before number 32 and in the others
            const int nh = std::atoi(std::getenv("ST_H")); std::vector<float> part[2][K][20];
            for (int r = 0; r < 9; ++r) {
                B.graph(f, 12); CK(cudaStreamSynchronize(B.st)); CK(cudaMemcpyFromSymbol(v, g_st, sizeof v)); const unsigned t0 = v[0][0][22]; float z = 1e9f;
                auto at = [&](int b, int w, int i) { return (float) (int) (v[b][0][22] - t0) * 1e-3f + (float) (int) (v[b][w][i] - v[b][0][23]) / 1328.f; };
                for (int b = 0; b < 56; ++b) for (int w = 0; w < 20; ++w) if (v[b][w][0]) z = std::min(z, at(b, w, 0));
                for (int b = 0; b < 56; ++b) for (int w = 0; w < 20; ++w) for (int i = 0; i < K; ++i) if (v[b][w][i]) part[b >= nh][i][w].push_back(at(b, w, i) - z);
            }
            for (int c = 0; c < 2; ++c) for (int i = 0; i < K; ++i) { bool any = false; for (int w = 0; w < 20; ++w) any = any || !part[c][i][w].empty(); if (!any) continue; std::printf("      %c %2d ", c ? 'F' : 'H', i); for (int w = 0; w < 14; ++w) if (part[c][i][w].empty()) std::printf("     ."); else std::printf(" %5.1f", q(part[c][i][w], .5f)); std::printf("\n"); }
        }
        std::fflush(stdout);
    }
#endif
    Bench& B; int T; std::vector<unsigned> ref; bool timed = true; std::vector<unsigned> end;
    std::vector<std::pair<const void*, size_t>> watch; int folds = 300; std::vector<unsigned> sum;   // watch: words that each of `folds` further launches must leave right
    // a launch that takes a word before it has come does so once in many: every launch's outputs count, not the last one's alone
    template <class F> size_t fold(F f) {
        size_t n = 0; for (auto& w : watch) n += w.second; static unsigned* acc = nullptr; static size_t cap = 0; if (cap < n) { if (acc) CK(cudaFree(acc)); CK(cudaMalloc(&acc, (cap = n) * 4)); } CK(cudaMemsetAsync(acc, 0, n * 4, B.st));
        for (int i = 0; i < folds; ++i) { f(); size_t at = 0; for (auto& w : watch) { k_fold<<<(int) std::min<size_t>(56, (w.second + 255) / 256), 256, 0, B.st>>>(acc + at, (const unsigned*) w.first, (int) w.second); at += w.second; } }
        CK(cudaStreamSynchronize(B.st)); const auto r = down(acc, n); if (sum.empty()) sum = r; return differ(r, sum);
    }
    // n > 1: a chain whose launches go on from each other's state: compared after n of them, and again after the timed graphs (the same number of launches for every candidate)
    template <class R, class F, class O> void one(const char* nm, R reset, F f, O outs, int n = 1) {
        reset(); CK(cudaDeviceSynchronize());   // (the copies and the memsets go through the default stream, and B.st does not wait for it)
        for (int i = 0; i < n; ++i) f(); CK(cudaStreamSynchronize(B.st)); std::vector<unsigned> r = outs(); if (ref.empty()) ref = r; size_t bad = differ(r, ref); if (!watch.empty()) bad += fold(f);
        float a = 0.f, c = 0.f; if (timed) B.time(f, a, c);
        if (timed && n > 1) { CK(cudaStreamSynchronize(B.st)); r = outs(); if (end.empty()) end = r; bad += differ(r, end); }
        std::printf("T %d %-52s warm %7.2f cold %7.2f us  %s", T, nm, a, c, bad ? "DIFFERENT" : "same bits"); if (bad) std::printf(" (%zu of %zu)", bad, r.size()); std::printf("\n"); std::fflush(stdout);
#ifdef Q4E_STAMP
        lines(f);
#endif
    }
};

// ---------------------------------------------------------------- the exchange, the combine and the mixer
struct Chain {
    int dev = 0, c = 0; cudaStream_t st = nullptr; int* pT = nullptr; unsigned *cnt = nullptr, *fl = nullptr, *jb = nullptr, *own = nullptr, *flip = nullptr, *frsm = nullptr; unsigned long long* s8 = nullptr; float* s4 = nullptr;
    unsigned long long* x8 = nullptr; float *x4 = nullptr, *xfw = nullptr; unsigned* xfl = nullptr;   // where this card's words go: its own slots when it is alone
    float *res, *res0, *li, *li0, *part, *part0, *go, *sqp, *lip, *mixed, *full, *nw; int8_t *di, *upq, *q; __half *did, *upd, *qd;
    static constexpr int NV = 5;   // kinds of partial sums (and of the product's input): launch i takes kind i % NV into slot i % XR, so a word left over from any launch before is a wrong one
    const float* pt(int i) const { return part0 + (size_t) (i % NV) * TMAX * N; }
    const float* gt(int i) const { return go + (size_t) (i % NV) * TMAX * N; }
    // the weights and the residual are the same on both cards (one seed), the partial sums are not. own: each slot on a 64 KiB boundary (q4e_chain.cuh)
    void init(int d, int card, cudaStream_t s) {
        dev = d, c = card, st = s; CK(cudaSetDevice(d)); rng.seed(11);
        res0 = up(vec((size_t) TMAX * D, 1.f)); nw = up(vec(D, 1.f)); li0 = up(vec((size_t) TMAX * MD, 0.7f)); go = up(vec((size_t) NV * TMAX * N, 1.f));
        di = up(i8s((size_t) MD * D)); did = (__half*) up(f16s((size_t) MD * D / 32)); upq = up(i8s((size_t) D * LR)); upd = (__half*) up(f16s((size_t) D * LR / 32));
        q = up(i8s((size_t) N * N)); qd = (__half*) up(f16s((size_t) N * N / 32)); rng.seed(100 + card); part0 = up(vec((size_t) NV * TMAX * N, 0.5f));
        res = dz<float>((size_t) TMAX * D); li = dz<float>((size_t) TMAX * MD); part = dz<float>((size_t) TMAX * N); sqp = dz<float>(TMAX * 32); lip = dz<float>((size_t) HC * TMAX * MD);
        mixed = dz<float>((size_t) TMAX * N); full = dz<float>((size_t) TMAX * N); pT = dz<int>(1); cnt = dz<unsigned>(1); fl = dz<unsigned>(32); jb = dz<unsigned>(128); flip = dz<unsigned>((size_t) HC * TMAX * MD, 0xFF); frsm = dz<unsigned>(TMAX * HC, 0xFF);
        s8 = dz<unsigned long long>((size_t) XR * TMAX * N); s4 = dz<float>((size_t) XR * TMAX * N); own = (unsigned*) (((uintptr_t) dz<unsigned>((size_t) XR * TMAX * N + 16384, 0xFF) + 0xFFFF) & ~(uintptr_t) 0xFFFF); x8 = s8, x4 = s4, xfl = fl, xfw = (float*) own;
    }
    void reset(int T) {
        CK(cudaSetDevice(dev)); CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice)); cp(res, res0, (size_t) TMAX * D); cp(li, li0, (size_t) TMAX * MD); cp(part, part0, (size_t) TMAX * N);
        CK(cudaMemset(sqp, 0, TMAX * 32 * 4)); CK(cudaMemset(lip, 0, (size_t) HC * TMAX * MD * 4)); CK(cudaMemset(mixed, 0, (size_t) TMAX * N * 4)); CK(cudaMemset(full, 0, (size_t) TMAX * N * 4));
        CK(cudaDeviceSynchronize());   // (the launches' stream does not wait for the default one)
    }
    // what later launches read (the norms' and li's parts are a mixer's own business: q4e_flow.cuh keeps them elsewhere and clears them)
    std::vector<unsigned> outs_x(int T) {
        CK(cudaSetDevice(dev)); std::vector<unsigned> o; put_bits(o, res, (size_t) T * D); put_bits(o, li, (size_t) TMAX * MD); put_bits(o, mixed, (size_t) T * N); put_bits(o, part, (size_t) T * N); return o;
    }
    std::vector<unsigned> outs(int T) {
        CK(cudaSetDevice(dev)); std::vector<unsigned> o; put_bits(o, res, (size_t) T * D); put_bits(o, sqp, (size_t) T * 32); put_bits(o, lip, (size_t) HC * TMAX * MD); put_bits(o, li, (size_t) TMAX * MD);
        put_bits(o, mixed, (size_t) T * N); put_bits(o, part, (size_t) T * N); return o;
    }
    size_t unread() { CK(cudaSetDevice(dev)); size_t n = 0; for (unsigned v : down(own, (size_t) XR * TMAX * N)) n += v != XNONE; return n; }   // words the joint launch did not put back
};
// q4e.cu's launches (w_exchange_combine, then w_hc_mix) for a window of T; part: this card's partial sums
template <int T> static void stock_chain(Chain& b, const float* part) {
    const cudaStream_t st = b.st;
    if constexpr (T == 1) k_w_xchg8c<1><<<1, 1024, 0, st>>>(part, b.x8, b.s8, b.cnt, b.c, b.res, b.li, b.sqp);
    else {
        if constexpr (T <= 3) k_w_xchg8<<<1, 1024, 0, st>>>(part, b.x8, b.s8, b.cnt, b.full, b.c, b.pT, nullptr);
        else k_w_xchg<<<1, 1024, 0, st>>>(part, b.x4, b.xfl, b.s4, b.fl, b.cnt, b.full, b.c, b.pT);
        k_w_combine<<<dim3(D / 256, TMAX), 256, 0, st>>>(b.res, b.full, b.li, b.sqp, b.pT);
    }
    if constexpr (T <= TG) {
        const size_t sm = (size_t) T * (N + N / 8) * 4;
        if constexpr (T == 1) k_hcA<1, 1><<<dim3((MD + 7) / 8, HC), 256, sm, st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip);
        else k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip);
        k_hcB<T, 16><<<N / 16, 128, 0, st>>>(b.res, b.nw, b.sqp, EP, b.lip, b.li, b.upq, b.upd, b.mixed);
    } else if constexpr (T == 7) {   // two passes in a launch (hcp)
        const size_t sm = (size_t) HcParts<T>::PM * (N + N / 8) * 4;
        k_hcAP<T><<<dim3((MD + 31) / 32, HC), 1024, sm, st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip);
        k_hcBP<T><<<N / 16, 128, 0, st>>>(b.res, b.nw, b.sqp, EP, b.lip, b.li, b.upq, b.upd, b.mixed);
    } else {   // two groups (hcz)
        static_assert(T % 2 == 0 && T / 2 <= TG, "stock_chain: 1 to 8 or 10 tokens"); constexpr int TN = T / 2; const size_t sm = (size_t) TN * (N + N / 8) * 4;
        k_hcA<1, TN, false, 32, true><<<dim3((MD + 31) / 32, HC, 2), 1024, sm, st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip);
        k_hcB<TN, 16, false, true><<<dim3(N / 16, 1, 2), 128, 0, st>>>(b.res, b.nw, b.sqp, EP, b.lip, b.li, b.upq, b.upd, b.mixed);
    }
}
// i: the launch's place in the chain (its slot)
template <int T, int LA, int LB, bool SENT> static void joint(Chain& b, int i, const float* part) {
    const size_t o = (size_t) (i % XR) * TMAX * N, sm = JointT<T>::SM; const dim3 g(JRG, HC);
    k_w_joint<T, LA, LB, SENT><<<g, JW * 32, sm, b.st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip, b.li, b.upq, b.upd, b.mixed, part, b.xfw + o, b.own + o, b.c, b.jb);
}
// words of q4e_flow.cuh's own buffers that a launch has left behind (each must be XNONE again)
static size_t flow_left(Chain& b) { CK(cudaSetDevice(b.dev)); size_t n = 0; for (unsigned v : down(b.flip, (size_t) HC * TMAX * MD)) n += v != XNONE; for (unsigned v : down(b.frsm, TMAX * HC)) n += v != XNONE; return n; }
// 6 and 7 tokens: the default settings only (a kernel takes ptxas half a minute)
template <int T> constexpr bool all_settings = T <= TG || T == 8;
// q4e.cu's gq8 / gq8z (gq8w on, as by default)
template <int T> static void stock_dense(cudaStream_t st, const int8_t* q, const __half* d, const float* X, float* Y, int ldy, int M) {
    if constexpr (T == 7) { stock_dense<4>(st, q, d, X, Y, ldy, M); stock_dense<3>(st, q, d, X + 4 * N, Y + (size_t) 4 * ldy, ldy, M); } else {   // (HcParts<7>: 4 and 3)
    constexpr int NG = T <= TG ? 1 : 2, TN = T / NG, R = TN == 5 ? 2 : 1, W = TN >= 3 ? 16 : 8; const size_t sm = (size_t) TN * (2048 + 256) * 4; static_assert(TN * NG == T, "stock_dense: 1 to 8 or 10 tokens");
    static const int bps = fit(k_gq8<R, 2048, TN, (NG > 1), W>, W * 32, sm); const dim3 g(std::min((M + W * R - 1) / (W * R), std::max(1, NSM * bps / NG)), 1, NG);
    k_gq8<R, 2048, TN, (NG > 1), W><<<g, W * 32, sm, st>>>(q, d, X, N, Y, ldy, M, 1.f, 0, nullptr, 0);
    }
}
template <int T, int WPB, int RPW, bool PUT> static void dense(cudaStream_t st, const int8_t* q, const __half* d, const float* X, float* Y, int ldy, int M, float* xout) {
    constexpr int NG = T <= TG ? 1 : 2, TN = T / NG; const size_t sm = (size_t) TN * (N + N / 8) * 4; const dim3 g(std::min((M + WPB * RPW - 1) / (WPB * RPW), NSM / NG), NG);
    k_w_dense<TN, WPB, RPW, PUT><<<g, WPB * 32, sm, st>>>(q, d, X, N, Y, ldy, M, xout);
}
