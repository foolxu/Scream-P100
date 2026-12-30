// mb_mix5.cu (28 Dec 2026, 404 Engine): q4e_mix5.cuh's launch against the engine's own launches and q4e_flow.cuh's, windows of 1 to 5 tokens, on card 0: bits, warm and cold times, with
// -DQ4E_STAMP its time line. One card: the exchange writes its own slots, so no PCIe in the time.
//   in: the mixer, then an input matrix (6176 or 4608 rows)      route: the mixer, then the router
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_mix5 mb_mix5.cu [-DT_ONLY=3]
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
static Mix5Buf new_buf() {
    Mix5Buf f{}; f.p = dz<unsigned>((size_t) M2_T * M5_PW, 0xFF); f.w = dz<unsigned>((size_t) 2 * M2_T * M5_TW, 0xFF); f.mf = dz<unsigned>(M5_NB); f.rt = dz<float>((size_t) M2_T * D); f.lt = dz<float>(M2_T * HC); return f;
}
// what a launch must leave: everything XNONE but what the last one wrote (its tokens' words of its half, all of them)
static size_t left(const Mix5Buf& f) {
    size_t n = 0; const auto m = down(f.mf, M5_NB); for (unsigned v : m) n += v != m[0]; const unsigned last = (m[0] >> 4) - 1u, t = m[0] & 15u; const auto w = down(f.w, (size_t) 2 * M2_T * M5_TW);
    for (size_t i = 0; i < w.size(); ++i) { const unsigned h = i / ((size_t) M2_T * M5_TW), k = i % ((size_t) M2_T * M5_TW) / M5_TW; if (!(h == (last & 1u) && k < t)) n += w[i] != XNONE; }
    for (unsigned v : down(f.p, (size_t) M2_T * M5_PW)) n += v != XNONE;
    return n;
}
template <int T, int KN, bool SENT = false> static void mix5_x(Chain& b, const Mix5Buf& f, int i, const float* part, const Mix5Next& a) {
    const size_t o = (size_t) (i % XR) * TMAX * N;
    k_w_mix5<T, SENT, KN><<<M5_NB, M5_W * 32, (size_t) T * (N + N / 8) * 4, b.st>>>(b.res, b.nw, EP, b.di, b.did, MD, b.li, b.upq, b.upd, b.mixed, part, b.xfw + o, b.own + o, f, a);
}
constexpr int R = 20;
#ifndef KNS
#define KNS 1121
#endif
template <int... KN, class F> static void each_kn_(std::integer_sequence<int, KN...>, F f) { (f(std::integral_constant<int, KN>{}), ...); }
template <class F> static void each_kn(F f) { each_kn_(std::integer_sequence<int, KNS>{}, f); }   // -DKNS=1121,1100: q4e_mix5.cuh's KN
template <int T> static void sec_in(Bench& B, Chain& b, const Mix5Buf& f, const int8_t* q, const __half* d, float* Y) {
    for (int M : {6176, 4608}) {
        Cmp C{B, T, {}}; auto reset = [&] { b.reset(T); CK(cudaMemset(Y, 0, (size_t) TMAX * 6176 * 4)); };
        auto outs = [&] { auto o = b.outs_x(T); put_bits(o, Y, (size_t) T * M); return o; };
        C.watch = {{Y, (size_t) T * M}}; auto nm = [&](const char* s) { return std::to_string(M) + ": " + s; }; const NextDenseArgs a{q, d, Y, M, M};
        C.one(nm("exchange, combine, mixer, k_gq8 (now)").c_str(), reset, [&b, i = 0, q, d, Y, M]() mutable { stock_chain<T>(b, b.pt(i)); stock_dense<T>(b.st, q, d, b.mixed, Y, M, M); ++i; }, outs, R);
        C.one(nm("k_w_flow 2 4").c_str(), reset, [&b, i = 0, a]() mutable { flow_x<T, NextDense<T, 2, 4>>(b, i, b.pt(i), a); ++i; }, outs, R);
        Mix5Next a3{{q, d, Y, M, M, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr}, m5_warps(M)}; if (const char* v = std::getenv("MX_W")) a3.wn = std::atoi(v);
        each_kn([&](auto kn) {
            constexpr int KN = decltype(kn)::value;
            C.one(nm(("k_w_mix5 " + std::to_string(KN)).c_str()).c_str(), reset, [&b, &f, i = 0, a3]() mutable { mix5_x<T, KN>(b, f, i, b.pt(i), a3); ++i; }, outs, R);
            if (const size_t l = left(f) + b.unread()) std::printf("T %d WRONG: %zu words were not cleared\n", T, l);
        });
    }
}
template <int T> static void sec_route(Bench& B, Chain& b, const Mix5Buf& f, const Rt& r) {
    const int tt = T; CK(cudaMemcpy(r.dT, &tt, 4, cudaMemcpyHostToDevice)); Cmp C{B, T, {}};
    auto reset = [&] { b.reset(T); CK(cudaMemset(r.Y, 0, 8 * RW_ROWS * 4)); CK(cudaMemset(r.ws, 0, 64 * 4)); CK(cudaMemset(r.sel, 0, 64 * 4)); CK(cudaMemset(r.h, 0, 8 * RW_FH * 4)); };
    auto outs = [&] { auto o = b.outs_x(T); const auto y = down((unsigned*) r.Y, (size_t) T * RW_ROWS); for (int t = 0; t < T; ++t) o.push_back(y[t * RW_ROWS + 256]); put_bits(o, r.sel, T * 8); put_bits(o, r.ws, T * 8); put_bits(o, r.h, (size_t) T * RW_FH); return o; };
    C.watch = {{r.sel, (size_t) T * 8}, {r.ws, (size_t) T * 8}, {r.h, (size_t) T * RW_FH}, {b.mixed, (size_t) T * N}}; for (int t = 0; t < T; ++t) C.watch.push_back({r.Y + t * RW_ROWS + 256, 1});
    const NextRouteArgs a{r.W, r.q, r.d, r.Y + 256, RW_ROWS, r.lg, r.sel, r.ws, r.h};
    C.one("exchange, combine, mixer, router (now)", reset, [&b, i = 0, &r]() mutable { stock_chain<T>(b, b.pt(i)); stock_route<T>(b.st, r, b.mixed); ++i; }, outs, R);
    C.one("k_w_flow 2 4", reset, [&b, i = 0, a]() mutable { flow_x<T, NextRoute<T, 2, 4>>(b, i, b.pt(i), a); ++i; }, outs, R);
    const Mix5Next a3{{r.q, r.d, nullptr, 0, 0, r.W, r.Y + 256, RW_ROWS, r.lg, r.sel, r.ws, r.h}, 0};
    each_kn([&](auto kn) {
        constexpr int KN = decltype(kn)::value;
        C.one(("k_w_mix5 " + std::to_string(KN)).c_str(), reset, [&b, &f, i = 0, a3]() mutable { mix5_x<T, KN>(b, f, i, b.pt(i), a3); ++i; }, outs, R);
        if (const size_t l = left(f) + b.unread()) std::printf("T %d WRONG: %zu words were not cleared\n", T, l);
    });
    size_t n = 0; for (unsigned v : down(r.lg, 8 * 256)) n += v != XNIL; if (n) std::printf("T %d WRONG: %zu logits were not taken\n", T, n);
}
int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : ""; auto want = [&](const char* s) { return what.empty() || what == s; };
    Bench B; B.init(); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0)); if (NSM < 56) { std::fprintf(stderr, "56 SMs needed, this card has %d\n", NSM); return 1; }
    auto all = [&](auto f) {
#ifdef T_ONLY
        f(std::integral_constant<int, T_ONLY>{});
#else
        f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{}); f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{});
#endif
    };
    std::printf("warps with rows: 6176: %d, 4608: %d\n", m5_warps(6176), m5_warps(4608)); bool fits = true;
    all([&](auto t) {
        constexpr int T = decltype(t)::value; const size_t sm = (size_t) T * (N + N / 8) * 4;
        each_kn([&](auto kn) { fits &= show(("mix5 " + std::to_string(decltype(kn)::value)).c_str(), T, k_w_mix5<T, false, decltype(kn)::value>, M5_W * 32, sm); });
    });
    if (!fits) { std::fprintf(stderr, "a block does not fit: nothing timed\n"); return 1; }
    Chain b; b.init(0, 0, B.st); const Mix5Buf f = new_buf();
    if (want("in")) { rng.seed(5); int8_t* q = up(i8s((size_t) 6176 * N)); __half* d = (__half*) up(f16s((size_t) 6176 * N / 32)); float* Y = dz<float>((size_t) TMAX * 6176); all([&](auto t) { sec_in<decltype(t)::value>(B, b, f, q, d, Y); }); }
    if (want("route")) { const Rt r = route_data(8); all([&](auto t) { sec_route<decltype(t)::value>(B, b, f, r); }); }
}
