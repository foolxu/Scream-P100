// mb_leap.cu (28 Dec 2026, 404 Engine): q4e_leap.cuh's launches (the next step's weights in registers before its input is ready) against the launches they stand for, warm and
// cold (mb_cold.hpp), windows of 1 to 8 tokens, on card 0. The bits of everything they leave compared with the engine's own launches', and the outputs of each of
// 300 launches in a row (a sum over them).
//   in      exchange, combine, mixer, then the GDN's input matrix (6176 rows) or the attention's (4608)
//   route   the same mixer, then the router, the shared expert's gate | up and the picks
//   out     the recurrence, then its output matrix (2048 rows)
//   att     the attention's parts added up, then its output matrix
// "a b": where the two halves of the next step's first rows are asked for (q4e_leap.cuh: 0 with up's, 1 before the second meeting, 2 behind the mixer's loads, 3 before the third, 4 when x has come)
// One card: the exchange writes its own slots, so no PCIe in the time. Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_leap mb_leap.cu [-DT_ONLY=3]
// Run: ./mb_leap [in|route|out|att]     The same without the MEMBAR.CTA behind every barrier: bench/nomembar.py mb_leap mb_leap_nm
#include "mb_leap_fw.hpp"
template <int T, int WPB, bool BH> static void denseb(cudaStream_t st, const int8_t* q, const __half* d, const float* X, float* Y, int ldy, int M) {
    constexpr int NG = T <= TG ? 1 : 2, TN = T / NG; const size_t sm = (size_t) TN * (N + N / 8) * 4; const dim3 g(std::min((M + WPB * 2 - 1) / (WPB * 2), NSM / NG), NG);
    k_w_dense<TN, WPB, 2, false, dc_of(TN), BH><<<g, WPB * 32, sm, st>>>(q, d, X, N, Y, ldy, M, nullptr);
}
template <class... I> struct Arms {};
template <int A, int B, bool R = true> struct Arm { static constexpr int a0 = A, a1 = B; static constexpr bool roll = R; };
template <class F, class... A> static void each(Arms<A...>, F f) { (f(A{}), ...); }
#ifdef Q4E_STAMP
template <int T> using InArms = Arms<>;
template <int T> using RtArms = Arms<>;
template <int T> using FlArms = Arms<Arm<2, 4>, Arm<4, 4>>;
#else
template <int T> using InArms = std::conditional_t<T <= TG, Arms<Arm<2, 2>, Arm<1, 1>, Arm<0, 0>, Arm<2, 3>, Arm<3, 3>, Arm<2, 2, false>>, Arms<Arm<4, 4>, Arm<3, 3>, Arm<4, 4, false>>>;
template <int T> using RtArms = std::conditional_t<T <= TG, Arms<Arm<2, 2>, Arm<1, 1>, Arm<3, 3>, Arm<2, 2, false>>, Arms<Arm<4, 4>, Arm<3, 3>, Arm<4, 4, false>>>;   // (false: the pairs' rows beside the router's)
template <int T> using FlArms = std::conditional_t<T <= TG, Arms<Arm<2, 2>, Arm<2, 3>, Arm<2, 4>, Arm<3, 3>, Arm<4, 4>>, Arms<Arm<4, 4>, Arm<3, 3>>>;   // (places 2 to 4)
#endif
static std::string arm_name(const char* s, int a, int b, bool roll) { return s + std::string(", ") + std::to_string(a) + " " + std::to_string(b) + (roll ? "" : ", second way"); }
constexpr int R = 20;   // launches before the first comparison
template <int T> static void sec_in(Bench& B, Chain& b, const int8_t* q, const __half* d, float* Y) {
    for (int M : {6176, 4608}) {
        Cmp C{B, T, {}}; auto reset = [&] { b.reset(T); CK(cudaMemset(Y, 0, (size_t) TMAX * 6176 * 4)); }; auto outs = [&] { auto o = b.outs_x(T); put_bits(o, Y, (size_t) T * M); return o; };
        C.watch = {{Y, (size_t) T * M}}; auto nm = [&](const char* s) { return std::to_string(M) + ": " + s; };
        C.one(nm("exchange, combine, mixer, k_gq8 (now)").c_str(), reset, [&b, i = 0, q, d, Y, M]() mutable { stock_chain<T>(b, b.pt(i)); stock_dense<T>(b.st, q, d, b.mixed, Y, M, M); ++i; }, outs, R);
        if constexpr (T != 7) C.one(nm("k_w_joint, k_w_dense (28 warps)").c_str(), reset, [&b, i = 0, q, d, Y, M]() mutable { joint<T, 0, 3, false>(b, i, b.pt(i)); denseb<T, 28, true>(b.st, q, d, b.mixed, Y, M, M); ++i; }, outs, R);
        const NextDenseArgs a{q, d, Y, M, M};
        each(InArms<T>{}, [&](auto v) {
            using V = decltype(v);
            C.one(nm(arm_name("one launch, 3 meetings", V::a0, V::a1, V::roll).c_str()).c_str(), reset, [&b, i = 0, a]() mutable { joint_x<T, NextDense<T, V::a0, V::a1, V::roll>>(b, i, b.pt(i), a); ++i; }, outs, R);
        });
        each(FlArms<T>{}, [&](auto v) {
            using V = decltype(v);
            C.one(nm(arm_name("one launch, no meeting", V::a0, V::a1, true).c_str()).c_str(), reset, [&b, i = 0, a]() mutable { flow_x<T, NextDense<T, V::a0, V::a1>>(b, i, b.pt(i), a); ++i; }, outs, R);
        });
        C.one(nm("one launch, no meeting, the sums sent before").c_str(), reset, [&b, i = 0, a]() mutable { put_part(b, i, b.pt(i), T); flow_x<T, NextDense<T>, true>(b, i, b.pt(i), a); ++i; }, outs, R);
        if (const size_t l = flow_left(b) + b.unread()) std::printf("T %d WRONG: %zu words were not cleared\n", T, l);
    }
}
template <int T> static void sec_route(Bench& B, Chain& b, const Rt& r) {
    const int tt = T; CK(cudaMemcpy(r.dT, &tt, 4, cudaMemcpyHostToDevice)); Cmp C{B, T, {}};
    auto reset = [&] { b.reset(T); CK(cudaMemset(r.Y, 0, 8 * RW_ROWS * 4)); CK(cudaMemset(r.ws, 0, 64 * 4)); CK(cudaMemset(r.sel, 0, 64 * 4)); CK(cudaMemset(r.h, 0, 8 * RW_FH * 4)); };
    auto outs = [&] { auto o = b.outs_x(T); const auto y = down((unsigned*) r.Y, (size_t) T * RW_ROWS); for (int t = 0; t < T; ++t) o.push_back(y[t * RW_ROWS + 256]); put_bits(o, r.sel, T * 8); put_bits(o, r.ws, T * 8); put_bits(o, r.h, (size_t) T * RW_FH); return o; };
    C.watch = {{r.sel, (size_t) T * 8}, {r.ws, (size_t) T * 8}, {r.h, (size_t) T * RW_FH}}; for (int t = 0; t < T; ++t) C.watch.push_back({r.Y + t * RW_ROWS + 256, 1});
    C.one("exchange, combine, mixer, router (now)", reset, [&b, i = 0, &r]() mutable { stock_chain<T>(b, b.pt(i)); stock_route<T>(b.st, r, b.mixed); ++i; }, outs, R);
    C.one("k_w_joint, k_router_w", reset, [&b, i = 0, &r]() mutable { joint<T, 0, 3, false>(b, i, b.pt(i)); k_router_w<T><<<RW_BLOCKS, 256, RwX<T>::SM, b.st>>>(r.W, b.mixed, r.Y + 256, RW_ROWS, r.lg, r.sel, r.ws, r.q, r.d, r.h); ++i; }, outs, R);
    const NextRouteArgs a{r.W, r.q, r.d, r.Y + 256, RW_ROWS, r.lg, r.sel, r.ws, r.h};
    each(RtArms<T>{}, [&](auto v) {
        using V = decltype(v);
        C.one(arm_name("one launch, 3 meetings", V::a0, V::a1, V::roll).c_str(), reset, [&b, i = 0, a]() mutable { joint_x<T, NextRoute<T, V::a0, V::a1, dc_of(T), V::roll>>(b, i, b.pt(i), a); ++i; }, outs, R);
    });
    each(FlArms<T>{}, [&](auto v) {
        using V = decltype(v);
        C.one(arm_name("one launch, no meeting", V::a0, V::a1, true).c_str(), reset, [&b, i = 0, a]() mutable { flow_x<T, NextRoute<T, V::a0, V::a1>>(b, i, b.pt(i), a); ++i; }, outs, R);
    });
    C.one("one launch, no meeting, the sums sent before", reset, [&b, i = 0, a]() mutable { put_part(b, i, b.pt(i), T); flow_x<T, NextRoute<T>, true>(b, i, b.pt(i), a); ++i; }, outs, R);
    if (const size_t l = flow_left(b) + b.unread()) std::printf("T %d WRONG: %zu words were not cleared\n", T, l);
    size_t n = 0; for (unsigned v : down(r.lg, 8 * 256)) n += v != XNIL; if (n) std::printf("T %d WRONG: %zu logits were not taken\n", T, n);
}
struct Gd { SnapCopy* tab; float* rS; float *S, *S0, *cst, *cst0, *snap, *csnap, *cw, *dt, *sa, *nw, *qk, *o, *Y; int8_t* q; __half* d; int* on; unsigned long long* xw; unsigned *xn, *gb, *gf, *slot; float* ox; };
template <int T> static void sec_out(Bench& B, Gd& g) {
    constexpr size_t NS = GS_NS, CS = 3 * 4096; Cmp C{B, T, {}};
    auto reset = [&] { cp(g.S, g.S0, NS); cp(g.cst, g.cst0, CS); CK(cudaMemset(g.csnap, 0, (TMAX - 1) * CS * 4)); CK(cudaMemset(g.o, 0, TMAX * N * 4)); CK(cudaMemset(g.Y, 0, TMAX * N * 4)); };
    auto outs = [&] { std::vector<unsigned> o; put_bits(o, g.S, NS); put_bits(o, g.cst, CS); put_bits(o, g.csnap, (size_t) (T - 1) * CS + 1); put_bits(o, g.o, (size_t) T * N); put_bits(o, g.Y, (size_t) T * N); return o; };
    // every state that the window has passed through: as the snapshots have it, or made again from the log (q4e.cu does so when a draft was wrong)
    std::vector<unsigned> snaps; auto log = [&](const char* nm, auto f, bool has_log) {
        reset(); CK(cudaDeviceSynchronize()); f(); std::vector<unsigned> r; for (int k = 0; k < T - 1; ++k) { if (has_log) k_gdn_replay<<<16, 256, 0, B.st>>>(g.tab, k); CK(cudaStreamSynchronize(B.st)); put_bits(r, has_log ? g.rS : g.snap + (size_t) k * NS, NS); }
        if (!has_log) snaps = r; else if (const size_t bad = differ(r, snaps)) std::printf("T %d WRONG: %s: %zu words of the states made from its log\n", T, nm, bad);
    };
    auto stock = [&] { k_w_gdn<T, 96><<<16, 128, 0, B.st>>>(g.qk, 6176, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.o, 16, EP, g.snap, g.on); }; log("k_w_gdn", stock, false); C.watch = {{g.Y, (size_t) T * N}};
    C.one("k_w_gdn, k_gq8 (now)", reset, [&] { k_w_gdn<T, 96><<<16, 128, 0, B.st>>>(g.qk, 6176, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.o, 16, EP, g.snap, g.on); stock_dense<T>(B.st, g.q, g.d, g.o, g.Y, N, N); }, outs, 3);
    C.one("k_w_gdn_s with the log, k_w_dense", reset, [&] {
        k_w_gdn_s<T, true><<<GS_BLOCKS, GS_THREADS, 0, B.st>>>(g.qk, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.o, EP, g.snap, g.on, g.xw, g.xn); if constexpr (T == 7) stock_dense<T>(B.st, g.q, g.d, g.o, g.Y, N, N); else denseb<T, 19, true>(B.st, g.q, g.d, g.o, g.Y, N, N); }, outs, 3);
    C.one("one launch, a meeting", reset, [&] { k_w_gdn_out<T, true, false, false><<<GO_BLOCKS, GS_THREADS, GoT<T, false>::SM, B.st>>>(g.qk, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.o, EP, g.snap, g.on, g.xw, g.xn, g.q, g.d, g.Y, N, nullptr, g.gb); }, outs, 3);
    auto outf = [&] { cp(g.o, g.ox + (size_t) (down(g.gf, 1)[0] & 1) * TMAX * N, TMAX * N); return outs(); };   // (the half that the last launch wrote)
    C.one("one launch, no meeting", reset, [&] { k_w_gdn_out<T, true, false, true><<<GO_BLOCKS, GS_THREADS, GoT<T, false>::SM, B.st>>>(g.qk, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.ox, EP, g.snap, g.on, g.xw, g.xn, g.q, g.d, g.Y, N, nullptr, g.gf); }, outf, 3);
    auto sent = [&] { k_w_gdn_out<T, true, true, true><<<GO_BLOCKS, GS_THREADS, GoT<T, true>::SM, B.st>>>(g.qk, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.ox, EP, g.snap, g.on, g.xw, g.xn, g.q, g.d, g.Y, N, (float*) g.slot, g.gf); };
    C.one("one launch, no meeting, its rows sent on", reset, sent, outf, 3); log("one launch, no meeting, its rows sent on", sent, true);
    const auto a = down(g.slot, (size_t) T * N), y = down((unsigned*) g.Y, (size_t) T * N); const size_t bad = differ(a, y); if (bad) std::printf("T %d WRONG: %zu words of the rows sent on differ\n", T, bad);
}
// the attention's 56 parts a token added up, then wo (2048 rows)
struct At { float *part, *qkv, *att, *ax, *Y; int8_t* q; __half* d; int *pos, *pl, *pln, *dT; unsigned *gf, *slot; };
template <int T> static void sec_att(Bench& B, const At& a) {
    const int tt = T; CK(cudaMemcpy(a.dT, &tt, 4, cudaMemcpyHostToDevice));
    for (int where : {3, 700, 1786, 9000}) {   // the window's first position: 1, 22 or 23, 56 blocks count; past the dense range: the lists' lengths
        Cmp C{B, T, {}}; C.timed = where == 1786; CK(cudaMemcpy(a.pos, &where, 4, cudaMemcpyHostToDevice)); const bool sel = where == 9000; int *pl = sel ? a.pl : nullptr, *pln = sel ? a.pln : nullptr;
        auto reset = [&] { CK(cudaMemset(a.Y, 0, TMAX * N * 4)); }; auto outs = [&] { std::vector<unsigned> o; put_bits(o, a.Y, (size_t) T * N); return o; }; C.watch = {{a.Y, (size_t) T * N}};
        C.one(("k_w_attn3c, k_gq8 (now), position " + std::to_string(where)).c_str(), reset, [&] { k_w_attn3c<><<<dim3(8, T), 256, 0, B.st>>>(a.part, ATT_G, a.pos, pl, pln, a.qkv, a.att, a.dT); stock_dense<T>(B.st, a.q, a.d, a.att, a.Y, N, N); }, outs, 3);
        C.one("one launch, no meeting", reset, [&] { k_w_att_out<T, false><<<GO_BLOCKS, GS_THREADS, GoT<T, false>::SM, B.st>>>(a.part, a.pos, pl, pln, a.qkv, a.ax, a.q, a.d, a.Y, N, nullptr, a.gf); }, outs, 3);
        C.one("one launch, no meeting, its rows sent on", reset, [&] { k_w_att_out<T, true><<<GO_BLOCKS, GS_THREADS, GoT<T, true>::SM, B.st>>>(a.part, a.pos, pl, pln, a.qkv, a.ax, a.q, a.d, a.Y, N, (float*) a.slot, a.gf); }, outs, 3);
        const size_t bad = differ(down(a.slot, (size_t) T * N), down((unsigned*) a.Y, (size_t) T * N)); if (bad) std::printf("T %d WRONG: %zu words of the rows sent on differ\n", T, bad);
    }
}
int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : ""; auto want = [&](const char* s) { return what.empty() || what == s; };
    Bench B; B.init(); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0)); if (NSM < 56) { std::fprintf(stderr, "56 SMs needed, this card has %d\n", NSM); return 1; }
    auto all = [&](auto f) {
#ifdef T_ONLY
        f(std::integral_constant<int, T_ONLY>{});
#else
        f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{}); f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{});
        f(std::integral_constant<int, 6>{}); f(std::integral_constant<int, 7>{}); f(std::integral_constant<int, 8>{});
#endif
    };
    bool fits = true;
    all([&](auto t) {
        constexpr int T = decltype(t)::value; fits &= show("mixer + in", T, k_w_joint_x<T, NextDense<T>>, JW * 32, JointT<T>::SM); fits &= show("mixer + rt", T, k_w_joint_x<T, NextRoute<T>>, JW * 32, JointT<T>::SM);
        fits &= show("flow + in", T, k_w_flow<T, NextDense<T>>, JW * 32, FlowT<T>::SM); fits &= show("flow + rt", T, k_w_flow<T, NextRoute<T>>, JW * 32, FlowT<T>::SM);
        fits &= show("gdn + out", T, k_w_gdn_out<T, true>, GS_THREADS, GoT<T, false>::SM); fits &= show("att + wo", T, k_w_att_out<T, true>, GS_THREADS, GoT<T, true>::SM);
    });
    if (!fits) { std::fprintf(stderr, "a block does not fit: nothing timed\n"); return 1; }
    if (want("in") || want("route")) {
        Chain b; b.init(0, 0, B.st);
        if (want("in")) { rng.seed(5); int8_t* q = up(i8s((size_t) 6176 * N)); __half* d = (__half*) up(f16s((size_t) 6176 * N / 32)); float* Y = dz<float>((size_t) TMAX * 6176); all([&](auto t) { sec_in<decltype(t)::value>(B, b, q, d, Y); }); }
        if (want("route")) {
            const Rt r = route_data(8); all([&](auto t) { sec_route<decltype(t)::value>(B, b, r); });
        }
    }
    if (want("out")) {
        rng.seed(9); Gd g; constexpr size_t NS = GS_NS, CS = 3 * 4096; auto sa = vec(16, 0.01f); for (auto& x : sa) x = -std::fabs(x);
        g.S0 = up(vec(NS, 0.1f)); g.cst0 = up(vec(CS, 1.f)); g.S = dz<float>(NS); g.cst = dz<float>(CS); g.snap = dz<float>((size_t) (TMAX - 1) * NS); g.csnap = dz<float>((TMAX - 1) * CS); g.cw = up(vec(4 * 4096, 0.7f)); g.dt = up(vec(16, 1.f));
        g.sa = up(sa); g.nw = up(vec(128, 1.f)); g.qk = up(vec((size_t) TMAX * 6176, 2.f)); g.o = dz<float>(TMAX * N); g.Y = dz<float>(TMAX * N); g.q = up(i8s((size_t) N * N)); g.d = (__half*) up(f16s((size_t) N * N / 32)); g.on = up(std::vector<int>{1});
        g.xw = dz<unsigned long long>(GS_XW); g.xn = dz<unsigned>(GS_BLOCKS); g.gb = dz<unsigned>(64); g.gf = dz<unsigned>(64); g.rS = dz<float>(NS); { SnapCopy c; c.snap = g.snap, c.dst = g.rS, c.n = GS_NS; g.tab = up(std::vector<SnapCopy>{c}); } g.ox = (float*) dz<unsigned>((size_t) 2 * TMAX * N, 0xFF); g.slot = dz<unsigned>(TMAX * N);
        all([&](auto t) { sec_out<decltype(t)::value>(B, g); });
    }
    if (want("att")) {
        rng.seed(12); At a; auto part = vec((size_t) TMAX * ATT_G * 8 * 258, 1.f); for (size_t i = 0; i < part.size(); i += 258) part[i] *= 4.f, part[i + 1] = std::fabs(part[i + 1]) + 0.1f;   // the largest exponent, the sum of the weights
        a.part = up(part); a.qkv = up(vec((size_t) TMAX * 4608, 1.f)); a.att = dz<float>(TMAX * N); a.Y = dz<float>(TMAX * N); a.ax = (float*) dz<unsigned>((size_t) 2 * TMAX * N, 0xFF); a.q = up(i8s((size_t) N * N)); a.d = (__half*) up(f16s((size_t) N * N / 32));
        a.pos = dz<int>(1); a.dT = dz<int>(1); a.pl = dz<int>(1); a.pln = up(std::vector<int>{1792, 1500, 33, 0, 1792, 64, 1, 900, 5, 5, 5, 5, 5, 5, 5, 5}); a.gf = dz<unsigned>(64); a.slot = dz<unsigned>(TMAX * N);
        all([&](auto t) { sec_att<decltype(t)::value>(B, a); });
    }
}
