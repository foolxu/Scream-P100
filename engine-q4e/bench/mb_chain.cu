// mb_chain.cu (27 Dec 2026, 404 Engine, design/launches): q4e_chain.cuh's kernels against the launches they stand for, warm and cold (mb_cold.hpp), windows of 1, 2, 3, 4, 5 and
// 8 tokens (the joint launch: 1 to 8). Every output is compared bit for bit with the stock launches', the inputs put back before each check. Compiled, NOT RUN on a card.
//   joint   exchange + combine + mixer (one card: it writes its own slots, so no PCIe in the time), then the same with the product before it (k_gq8 / k_w_dense / its rows
//           straight into the slots). Each launch of a chain brings other partial sums than the one before (5 kinds in 4 slots); compared after 20 launches and after the timed graphs
//   dense   k_gq8 against k_w_dense: 2048 rows (GDN out, attention out) and 6176 (GDN in)
//   head    k_bk + k_w_argmax against k_w_head, on random rows and on rows that repeat (equal logits: the lowest index must win)
//   ple     PLE's 8 launches against 3
//   two     the joint launch between two cards (they must reach each other's memory), the bits of both cards against the stock launches' and against each other: after each of 20
//           launches, after the timed graphs (100 launches, warm and cold), and after 3 windows queued one behind the other with the joint and the stock launches mixed as the engine
//           mixes them, one card or the other held up for 30 us every now and then
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I$Q4E/src -I$Q4E/bench -o mb_chain mb_chain.cu -lpthread     (Q4E = Scream/engine-q4e; add -DQ4E_HCVT when the engine is built with it)
// Run:   ./mb_chain [joint|dense|head|ple|two]     (none: all; an estimate: two minutes, most of it the head)
#include "mb_two.hpp"
template <int T> static void sec_joint(Bench& B, Chain& b) {
    constexpr int R = 20;   // launches before the first comparison: every kind of partial sums in every slot
    auto reset = [&] { b.reset(T); }; auto outs = [&] { return b.outs(T); };
    {
        Cmp C{B, T, {}}; auto jt = [&](const char* nm, auto la, auto lb) { C.one(nm, reset, [&b, i = 0]() mutable { joint<T, decltype(la)::value, decltype(lb)::value, false>(b, i, b.pt(i)); ++i; }, outs, R); };
        constexpr std::integral_constant<int, 0> n0{}; constexpr std::integral_constant<int, 1> n1{}; constexpr std::integral_constant<int, 2> n2{}; constexpr std::integral_constant<int, 3> n3{};
        C.one("exchange, combine, mixer (now)", reset, [&b, i = 0]() mutable { stock_chain<T>(b, b.pt(i)); ++i; }, outs, R);
        jt("k_w_joint: di before, up with x (LA 0, LB 3)", n0, n3);
        if constexpr (all_settings<T>) { jt("  di after the exchange (LA 1, LB 3)", n1, n3); jt("  up after the first meeting (LA 0, LB 1)", n0, n1); jt("  up after the second meeting (LA 0, LB 2)", n0, n2); jt("  both before the exchange (LA 0, LB 0)", n0, n0); }
    }
    if constexpr (T <= TG) {   // the product that makes the partial sums, then the chain
        Cmp C{B, T, {}}; C.one("product + chain (now)", reset, [&b, i = 0]() mutable { stock_dense<T>(b.st, b.q, b.qd, b.gt(i), b.part, N, N); stock_chain<T>(b, b.part); ++i; }, outs, R);
        C.one("k_w_dense, k_w_joint", reset, [&b, i = 0]() mutable { dense<T, 19, 2, false>(b.st, b.q, b.qd, b.gt(i), b.part, N, N, nullptr); joint<T, 0, 3, false>(b, i, b.part); ++i; }, outs, R);
        if (NSM >= JRG * HC) C.one("k_w_dense<PUT>, k_w_joint<SENT>", reset, [&b, i = 0]() mutable { dense<T, 19, 2, true>(b.st, b.q, b.qd, b.gt(i), b.part, N, N, b.xfw + (size_t) (i % XR) * TMAX * N); joint<T, 0, 3, true>(b, i, b.part); ++i; }, outs, R);
    }
    const size_t u = b.unread(); if (u) std::printf("T %d WRONG: %zu words of the slots were not put back\n", T, u);
}

// ---------------------------------------------------------------- the dense products
template <int T> static void sec_dense(Bench& B, const int8_t* q, const __half* d, const float* X, float* Y) {
    for (int M : {2048, 6176}) {
        Cmp C{B, T, {}}; auto reset = [&] { CK(cudaMemset(Y, 0, (size_t) TMAX * 6176 * 4)); }; auto outs = [&] { std::vector<unsigned> o; put_bits(o, Y, (size_t) T * M); return o; };
        auto nm = [&](const char* s) { return std::to_string(M) + " rows: " + s; };
        C.one(nm("k_gq8 (now)").c_str(), reset, [&] { stock_dense<T>(B.st, q, d, X, Y, M, M); }, outs); C.one(nm("k_w_dense, 19 warps of 2 rows").c_str(), reset, [&] { dense<T, 19, 2, false>(B.st, q, d, X, Y, M, M, nullptr); }, outs);
        C.one(nm("k_w_dense, 10 warps of 4 rows").c_str(), reset, [&] { dense<T, 10, 4, false>(B.st, q, d, X, Y, M, M, nullptr); }, outs); C.one(nm("k_w_dense, 19 warps of 1 row").c_str(), reset, [&] { dense<T, 19, 1, false>(B.st, q, d, X, Y, M, M, nullptr); }, outs);
    }
}

// ---------------------------------------------------------------- the head and its argmax
struct Head { uint8_t* W; float *X, *Y, *am; int* pT; unsigned long long* best; unsigned* done; };
template <int T> static void stock_head(cudaStream_t st, const Head& h) {
    constexpr int TT = T <= 2 ? 8 : T; k_bk<T_Q6_K, 4, TT><<<(MH + 127) / 128, 256, 0, st>>>(h.W, (size_t) 8 * Q6K_SB, N, h.X, N, h.Y, MH, MH, h.pT);
    k_w_argmax<<<TMAX, 1024, 0, st>>>(h.Y, MH, MH, 0, h.am, h.pT);
}
template <int T, int WPB> static void new_head(cudaStream_t st, const Head& h) {
    constexpr int NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG; const size_t sm = (size_t) TN * (N / 64) * 68 * 4; const dim3 g(NSM / NG, NG);
    k_w_head<TN, WPB><<<g, WPB * 32, sm, st>>>(h.W, h.X, N, h.Y, MH, MH, 0, h.am, h.best, h.done);
}
template <int T> static void sec_head(Bench& B, const Head& h, bool timed) {
    const int n = T; CK(cudaMemcpy(h.pT, &n, 4, cudaMemcpyHostToDevice)); Cmp C{B, T, {}, timed}; auto reset = [&] { CK(cudaMemset(h.Y, 0, (size_t) TMAX * MH * 4)); CK(cudaMemset(h.am, 0, 2 * TMAX * 4)); };
    auto outs = [&] { std::vector<unsigned> o; put_bits(o, h.Y, (size_t) T * MH); put_bits(o, h.am, 2 * T); return o; };
    C.one("k_bk, k_w_argmax (now)", reset, [&] { stock_head<T>(B.st, h); }, outs); C.one("k_w_head, 20 warps", reset, [&] { new_head<T, 20>(B.st, h); }, outs); C.one("k_w_head, 16 warps", reset, [&] { new_head<T, 16>(B.st, h); }, outs);
    const auto a = down(h.am, 2 * T); std::printf("     picks"); for (int t = 0; t < T; ++t) { int ix; std::memcpy(&ix, &a[2 * t + 1], 4); std::printf(" %d", ix); } std::printf("\n");
}

// ---------------------------------------------------------------- PLE
struct Ple { uint16_t *wk, *wv; float *x, *pk, *pkn, *pqn, *pv, *pg, *pgn, *res, *res0, *sqp, *nk, *nq, *nc, *conv, *hist, *hist0, *snap; int *pT, *sn; };
template <int T> static void stock_ple(cudaStream_t st, const Ple& p) {
    k_bbf16<4, T><<<(D + 31) / 32, 256, 0, st>>>(p.wk, N, p.x, N, p.pk, D, D, p.pT); k_bbf16<4, T><<<(N + 31) / 32, 256, 0, st>>>(p.wv, N, p.x, N, p.pv, N, N, p.pT); const dim3 g(HC, TMAX);
    k_w_rms<<<g, 256, 0, st>>>(p.pk, p.nk, p.pkn, EP, p.pT); k_w_rms<<<g, 256, 0, st>>>(p.res, p.nq, p.pqn, EP, p.pT); k_w_ple_gate<<<g, 256, 0, st>>>(p.pkn, p.pqn, p.pv, p.pg, p.pT);
    k_w_rms<<<g, 256, 0, st>>>(p.pg, p.nc, p.pgn, EP, p.pT); k_w_ple_conv<false><<<D / 256, 256, 0, st>>>(p.pgn, p.conv, p.hist, p.pg, p.res, p.pT, p.snap, p.sn);
    k_w_part<<<dim3(D / 256, TMAX), 256, 0, st>>>(p.res, p.sqp, p.pT);
}
template <int T> static void ple_prod(cudaStream_t st, const Ple& p) {
    constexpr int NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG; const size_t sm = (size_t) TN * (N + N / 8) * 4; const dim3 g(NSM / NG, NG);
    k_w_ple_p<TN><<<g, 19 * 32, sm, st>>>(p.wk, p.wv, p.x, p.pk, D, p.pv, N);
}
template <int T> static void new_ple(cudaStream_t st, const Ple& p) {
    ple_prod<T>(st, p); const dim3 g(HC, T); k_w_ple_n<<<g, 256, 0, st>>>(p.pk, p.res, p.pv, p.nk, p.nq, p.nc, p.pg, p.pgn, EP);
    k_w_ple_c<T><<<D / 256, 256, 0, st>>>(p.pgn, p.conv, p.hist, p.pg, p.res, p.sqp, p.snap, p.sn);
}
template <int T> static void sec_ple(Bench& B, const Ple& p) {
    const int n = T; CK(cudaMemcpy(p.pT, &n, 4, cudaMemcpyHostToDevice)); Cmp C{B, T, {}};
    auto reset = [&] { cp(p.res, p.res0, (size_t) TMAX * D); cp(p.hist, p.hist0, (size_t) 9 * D); CK(cudaMemset(p.snap, 0, (size_t) TMAX * 9 * D * 4)); CK(cudaMemset(p.sqp, 0, TMAX * 32 * 4)); for (float* q : {p.pk, p.pg, p.pgn}) CK(cudaMemset(q, 0, (size_t) TMAX * D * 4)); CK(cudaMemset(p.pv, 0, (size_t) TMAX * N * 4)); };
    auto outs = [&] { std::vector<unsigned> o; for (const float* q : {p.pk, p.pg, p.pgn, p.res}) put_bits(o, q, (size_t) T * D); put_bits(o, p.pv, (size_t) T * N); put_bits(o, p.hist, (size_t) 9 * D); put_bits(o, p.snap, (size_t) TMAX * 9 * D); put_bits(o, p.sqp, TMAX * 32); return o; };
    C.one("PLE's 8 launches (now)", reset, [&] { stock_ple<T>(B.st, p); }, outs); C.one("k_w_ple_p, _n, _c", reset, [&] { new_ple<T>(B.st, p); }, outs);
    { float a, c, a2, c2; B.time([&] { k_bbf16<4, T><<<(D + 31) / 32, 256, 0, B.st>>>(p.wk, N, p.x, N, p.pk, D, D, p.pT); k_bbf16<4, T><<<(N + 31) / 32, 256, 0, B.st>>>(p.wv, N, p.x, N, p.pv, N, N, p.pT); }, a, c); B.time([&] { ple_prod<T>(B.st, p); }, a2, c2);
      std::printf("T %d   the products alone: now warm %.2f cold %.2f, k_w_ple_p warm %.2f cold %.2f us\n", T, a, c, a2, c2); }
}

// ---------------------------------------------------------------- two cards
template <int T> static void sec_two(Chain* b, float** sink, float ev) {
    Two W{b, sink, ev, T, [&](int c) { b[c].reset(T); }, [&](int c) { auto r = b[c].outs(T); r.resize(r.size() - (size_t) T * N); return r; }};   // (part is each card's own)
    auto st = [&](int c, int, const float* p) { stock_chain<T>(b[c], p); }; W.one("exchange, combine, mixer (now)", st, st);
    auto jt = [&](const char* nm, auto la, auto lb) {
        auto f = [&](int c, int i, const float* p) { joint<T, decltype(la)::value, decltype(lb)::value, false>(b[c], i, p); };
        W.one(nm, f, [&](int c, int i, const float* p) { if (joint_at(i)) f(c, slot_at(i), p); else stock_chain<T>(b[c], p); });
    };
    constexpr std::integral_constant<int, 0> n0{}; constexpr std::integral_constant<int, 1> n1{}; constexpr std::integral_constant<int, 3> n3{};
    jt("k_w_joint (LA 0, LB 3)", n0, n3); { constexpr std::integral_constant<int, 2> n2{}; jt("k_w_joint (LA 0, LB 2)", n0, n2); } if constexpr (all_settings<T>) { jt("k_w_joint (LA 1, LB 3)", n1, n3); jt("k_w_joint (LA 0, LB 1)", n0, n1); jt("k_w_joint (LA 0, LB 0)", n0, n0); }
    for (int c = 0; c < 2; ++c) { const size_t u = b[c].unread(); if (u) std::printf("T %d WRONG: card %d: %zu words of the slots were not put back\n", T, c, u); }
    CK(cudaSetDevice(b[0].dev));
}
// f<T>() for the windows' sizes; ALL: 6 and 7 too (Q4E_ON=joint serves 1 to 8)
template <bool ALL = false, class F> static void sizes(F f) {
    f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{}); f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{});
    if constexpr (ALL) { f(std::integral_constant<int, 6>{}); f(std::integral_constant<int, 7>{}); }
    f(std::integral_constant<int, 8>{});
}
static int occ_joint() { int o = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k_w_joint<4>, JW * 32, JointT<4>::SM)); return o; }
int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : ""; auto want = [&](const char* s) { return what.empty() || what == s; };
    Bench B; B.init(); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0)); if (NSM * occ_joint() < JRG * HC) { std::fprintf(stderr, "k_w_joint needs %d SMs, this card has %d\n", JRG * HC, NSM); return 1; }
    int most = 0; bool fits = true; CK(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlock, 0)); std::printf("this card: %d SMs, a block may take %d bytes of shared memory\n", NSM, most);
    sizes<true>([&](auto t) {
        constexpr int T = decltype(t)::value; fits &= show("k_w_joint", T, k_w_joint<T>, JW * 32, JointT<T>::SM);
        if constexpr (T <= TG) {
            const size_t sx = (size_t) T * (N + N / 8) * 4; fits &= show("k_w_dense", T, k_w_dense<T>, 608, sx); fits &= show("k_w_head", T, k_w_head<T>, 640, (size_t) T * (N / 64) * 68 * 4); fits &= show("k_w_ple_p", T, k_w_ple_p<T>, 608, sx);
        }
    });
    if (!fits) { std::fprintf(stderr, "a block does not fit: nothing timed\n"); return 1; }
    if (want("joint")) { Chain b; b.init(0, 0, B.st); sizes<true>([&](auto t) { sec_joint<decltype(t)::value>(B, b); }); }
    if (want("dense")) {
        rng.seed(5); int8_t* q = up(i8s((size_t) 6176 * N)); __half* d = (__half*) up(f16s((size_t) 6176 * N / 32)); float *X = up(vec((size_t) TMAX * N, 1.f)), *Y = dz<float>((size_t) TMAX * 6176);
        sizes([&](auto t) { sec_dense<decltype(t)::value>(B, q, d, X, Y); }); CK(cudaFree(q)); CK(cudaFree(d)); CK(cudaFree(X)); CK(cudaFree(Y));
    }
    if (want("head")) {
        rng.seed(6); const size_t rb = (size_t) 8 * Q6K_SB; std::vector<uint8_t> w((size_t) MH * rb); for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t v = (uint32_t) rng(); std::memcpy(&w[i], &v, 4); }
        for (size_t i = 0; i < w.size(); i += Q6K_SB) { const uint16_t h = (uint16_t) (0x1000 + rng() % 0x400); std::memcpy(&w[i + 208], &h, 2); }
        Head h; h.X = up(vec((size_t) TMAX * N, 1.f)); h.Y = dz<float>((size_t) TMAX * MH); h.am = dz<float>(2 * TMAX); h.pT = dz<int>(1); h.best = dz<unsigned long long>(TMAX); h.done = dz<unsigned>(1);
        for (int k = 0; k < 2; ++k) {   // k 1: the first 1000 rows again and again
            if (k) for (int r = 1000; r < MH; ++r) std::memcpy(&w[(size_t) r * rb], &w[(size_t) (r % 1000) * rb], rb);
            std::printf(k ? "rows that repeat after 1000 (every pick must be below 1000)\n" : "random rows\n"); h.W = up(w); sizes([&](auto t) { sec_head<decltype(t)::value>(B, h, k == 0); }); CK(cudaFree(h.W));
        }
    }
    if (want("ple")) {
        rng.seed(7); Ple p; p.wk = up(bf16s((size_t) D * N, 0.02f)); p.wv = up(bf16s((size_t) N * N, 0.02f)); p.x = up(vec((size_t) TMAX * N, 1.f)); p.res0 = up(vec((size_t) TMAX * D, 1.f)); p.hist0 = up(vec((size_t) 9 * D, 0.5f));
        p.nk = up(vec(D, 1.f)); p.nq = up(vec(D, 1.f)); p.nc = up(vec(D, 1.f)); p.conv = up(vec((size_t) 4 * D, 0.5f)); for (float** q : {&p.pk, &p.pkn, &p.pqn, &p.pg, &p.pgn, &p.res}) *q = dz<float>((size_t) TMAX * D);
        p.pv = dz<float>((size_t) TMAX * N); p.sqp = dz<float>(TMAX * 32); p.hist = dz<float>((size_t) 9 * D); p.snap = dz<float>((size_t) TMAX * 9 * D); p.pT = dz<int>(1); p.sn = up(std::vector<int>{1});   // (a draft window: with snapshots)
        sizes([&](auto t) { sec_ple<decltype(t)::value>(B, p); });
    }
    if (want("two")) {
        int n = 0, can = 0, can2 = 0; CK(cudaGetDeviceCount(&n)); if (n > 1) { CK(cudaDeviceCanAccessPeer(&can, 0, 1)); CK(cudaDeviceCanAccessPeer(&can2, 1, 0)); }
        if (!can || !can2) { std::printf("two cards: no second card, or they cannot reach each other's memory: skipped\n"); return 0; }
        CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0)); cudaStream_t s1; CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); float* sink[2] = {B.sink, nullptr}; CK(cudaMalloc(&sink[1], 4));
        CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0)); Chain b[2]; b[0].init(0, 0, B.st); b[1].init(1, 1, s1);
        for (int c = 0; c < 2; ++c) { Chain& o = b[1 - c]; b[c].x8 = o.s8, b[c].x4 = o.s4, b[c].xfl = o.fl, b[c].xfw = (float*) o.own; }
        CK(cudaSetDevice(0)); sizes<true>([&](auto t) { sec_two<decltype(t)::value>(b, sink, B.ev); });
    }
}
