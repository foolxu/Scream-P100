// mb_router_w.cu (27 Dec 2026, 404 Engine): the router, its picks and the shared expert's gate | up + swiglu for windows of 1 to 8 tokens, as
// q4e.cu:3217-3289 launches them now against k_router_w (q4e_exchange.cuh), warm and cold (mb_cold.hpp), on card 0:
//   1..3  k_router_sh (and k_router_t, q4e_turbo.cuh)      4, 5  k_router beside k_gq8 + k_w_swiglu on a second stream      6..8  k_routerP beside them
//   (7: k_gq8 on 4 and on 3 tokens, HcParts<7>)
// Compared bit for bit: the picks, their weights, the shared expert's gate logit, its rows, and logits 0 .. 251 (k_router_w launched without its last router
// block: nobody takes the logits then), over random logits and over logits with many equal values (the picks' tie rule); and what the last timed launch, a cold
// one, left.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_router_w mb_router_w.cu
#include <algorithm>
#include <string>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_exchange.cuh"
#include "mb_cold.hpp"
using namespace q4e;

constexpr int FH = 256, M = 257, NR = 2;   // the shared expert's rows, the router's, the kinds of router weights
static Bench B;
static cudaStream_t st2;
static cudaEvent_t evf, evj;
static uint16_t* W[NR];
static float *W32[NR], *X, *Y, *ws, *h, *gu;
static int *sel, *dT;
static int8_t* q;
static __half* d;
static unsigned *cnt, *lg;
static int kind = 0;   // which weights

template <class K> static int fit(K k, int threads, size_t sm) {
    int b = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, threads, sm));
    return std::max(b, 1);
}
template <int TT, int NG> static void gu_rows(int t0) {   // the shared expert's gate | up rows of NG groups of TT tokens from t0 on, on the second stream
    constexpr int RPW = TT == 5 ? 2 : 1, WPB = TT >= 3 ? 16 : 8, RB = WPB * RPW;
    constexpr size_t sm = (size_t) TT * (2048 + 256) * 4;
    static const int bps = fit(k_gq8<RPW, 2048, TT, (NG > 1), WPB>, WPB * 32, sm);
    const int grid = std::min(2 * FH / RB, std::max(1, 56 * bps / NG));
    k_gq8<RPW, 2048, TT, (NG > 1), WPB><<<dim3(grid, 1, NG), WPB * 32, sm, st2>>>(q, d, X + (size_t) t0 * N, N, gu + (size_t) t0 * 2 * FH, 2 * FH, 2 * FH, 1.f, 0,
                                                                                  nullptr, 0);
}
template <int T> static void now() {
    if constexpr (T <= 3) {
        k_router_sh<T, 8, true><<<33 + FH / 8, 256, (size_t) T * (2048 + 256) * 4, B.st>>>((const float*) W[kind], X, N, Y, M, M, cnt, sel, ws, 33, q, d, FH, h);
    } else {
        CK(cudaEventRecord(evf, B.st));
        CK(cudaStreamWaitEvent(st2, evf, 0));
        if constexpr (T <= 5) {
            gu_rows<T, 1>(0);
        } else if constexpr (T == 7) {
            gu_rows<4, 1>(0);
            gu_rows<3, 1>(4);
        } else {
            gu_rows<T / 2, 2>(0);
        }
        k_w_swiglu<<<dim3(1, TMAX), FH, 0, st2>>>(gu, h, FH, 2 * FH, dT);
        CK(cudaEventRecord(evj, st2));
        if constexpr (T <= 5) k_router<T, 8, true><<<(M + 7) / 8, 256, 0, B.st>>>((const float*) W[kind], X, N, Y, M, M, cnt, sel, ws);
        else k_routerP<T><<<(M + 7) / 8, 256, 0, B.st>>>(W32[kind], X, N, Y, M, M, cnt, sel, ws);
        CK(cudaStreamWaitEvent(B.st, evj, 0));
    }
}
template <int T, bool REH> static void neu(int blocks = RW_BLOCKS) {
    k_router_w<T, REH><<<blocks, 256, RwX<T>::SM, B.st>>>(W[kind], X, Y + 256, M, lg, sel, ws, q, d, h);
}
typedef std::vector<std::vector<unsigned>> Bits;
static void outputs(int T, Bits& r) {   // the gate's logits, the picks, their weights, the shared expert's rows
    CK(cudaStreamSynchronize(B.st));
    CK(cudaGetLastError());
    std::vector<unsigned> g(T);
    const auto y = down((unsigned*) Y, (size_t) T * M);
    for (int t = 0; t < T; ++t) g[t] = y[t * M + 256];
    r.push_back(g);
    r.push_back(down((unsigned*) sel, T * 8));
    r.push_back(down((unsigned*) ws, T * 8));
    r.push_back(down((unsigned*) h, (size_t) T * FH));
}
template <class F> static Bits take(int T, F f) {
    Bits r;
    for (kind = 0; kind < NR; ++kind) {
        CK(cudaMemset(Y, 0, 8 * M * 4));
        CK(cudaMemset(ws, 0, 64 * 4));
        CK(cudaMemset(sel, 0, 64 * 4));
        CK(cudaMemset(h, 0, 8 * FH * 4));
        CK(cudaDeviceSynchronize());   // (the launches' stream does not wait for the default one)
        f();
        outputs(T, r);
    }
    kind = 0;
    return r;
}
template <int T> static void run() {
    const int tt = T;
    CK(cudaMemcpy(dT, &tt, 4, cudaMemcpyHostToDevice));
    Bits ref;
    float w0 = 0, c0 = 0;
    auto add = [&](const char* nm, auto f) {
        const Bits r = take(T, f);
        if (ref.empty()) ref = r;
        std::string bad;
        static const char* what[4] = {"gate", "picks", "weights", "shared rows"};
        for (size_t i = 0; i < r.size(); ++i)
            if (r[i] != ref[i]) bad += std::string(" ") + what[i % 4] + (i < 4 ? "" : " (ties)");
        float w, c;
        B.time(f, w, c);
        Bits a;
        outputs(T, a);   // of the last cold launch (kind 0, as r[0..3])
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != ref[i]) bad += std::string(" ") + what[i] + " (cold)";
        if (w0 == 0) w0 = w, c0 = c;
        std::printf("T %d %-44s warm %6.2f (%+6.2f) cold %6.2f (%+6.2f) us  %s%s\n", T, nm, w, w - w0, c, c - c0, bad.empty() ? "same bits" : "DIFFERENT:", bad.c_str());
        std::fflush(stdout);
    };
    add(T <= 3 ? "now: k_router_sh" : T <= 5 ? "now: k_router | k_gq8, k_w_swiglu" : "now: k_routerP | k_gq8, k_w_swiglu", [] { now<T>(); });
    if constexpr (T <= 3)
        add("k_router_t, picks in a loop, 1 chunk a turn", [] { k_router_t<T, true, true, 1><<<33 + FH / 8, 256, (size_t) T * (2048 + 256) * 4, B.st>>>(W[kind], X, Y, cnt, sel, ws, q, d, h); });
    add("k_router_w, no rehearsal", [] { neu<T, false>(); });
    add("k_router_w", [] { neu<T, true>(); });
    // the logits themselves, and nothing left behind
    size_t left = 0, dif = 0;
    for (unsigned u : down(lg, 8 * 256)) left += u != XNIL;
    for (kind = 0; kind < NR; ++kind) {
        now<T>();
        CK(cudaStreamSynchronize(B.st));
        const auto y = down((unsigned*) Y, (size_t) T * M);
        neu<T, true>(RW_RB - 1);
        CK(cudaStreamSynchronize(B.st));
        const auto l = down(lg, 8 * 256);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < 2 * RW_WARPS * (RW_RB - 1); ++r) dif += l[t * 256 + r] != y[t * M + r];
        CK(cudaMemset(lg, 0xff, 8 * 256 * 4));
    }
    kind = 0;
    std::printf("T %d logits 0..%d: %s, words left: %zu\n", T, 2 * RW_WARPS * (RW_RB - 1) - 1, dif ? "DIFFERENT" : "same bits", left);
}
int main() {
    B.init();
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaEventCreate(&evf));
    CK(cudaEventCreate(&evj));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    std::vector<uint16_t> hb((size_t) M * N);
    for (auto& x : hb) {
        const float f = 0.02f * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    std::vector<uint16_t> hz = hb;
    for (int r = 64; r < 256; ++r) std::memcpy(&hz[(size_t) r * N], &hz[(size_t) (r % 64) * N], 2 * N);   // rows repeated: equal logits
    for (int k = 0; k < NR; ++k) {
        const std::vector<uint16_t>& v = k ? hz : hb;
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t u = (uint32_t) v[i] << 16;
            std::memcpy(&f[i], &u, 4);
        }
        W[k] = up(v), W32[k] = up(f);
    }
    std::vector<float> hx((size_t) 8 * N);
    for (auto& x : hx) x = nd(rng);
    std::vector<int8_t> hq((size_t) 2 * FH * N);
    for (auto& x : hq) x = (int8_t) ((int) (rng() % 255) - 127);
    std::vector<uint16_t> hd((size_t) 2 * FH * (N / 32));
    for (auto& x : hd) x = (uint16_t) (0x1400 + rng() % 0x400);
    X = up(hx), q = up(hq), d = (__half*) up(hd), cnt = up(std::vector<unsigned>{0}), lg = up(std::vector<unsigned>(8 * 256, XNIL)), dT = up(std::vector<int>{1});
    CK(cudaMalloc(&Y, 8 * M * 4));
    CK(cudaMalloc(&ws, 64 * 4));
    CK(cudaMalloc(&sel, 64 * 4));
    CK(cudaMalloc(&h, 8 * FH * 4));
    CK(cudaMalloc(&gu, TMAX * 2 * FH * 4));
    run<1>(); run<2>(); run<3>(); run<4>(); run<5>(); run<6>(); run<7>(); run<8>();
}
