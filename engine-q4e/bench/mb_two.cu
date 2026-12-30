// mb_two.cu (28 Dec 2026, 404 Engine): the launches without meetings (q4e_flow.cuh) between two cards: exchange, combine, mixer, then the GDN's input matrix (6176 rows) or the router with
// its shared expert, in turn, as a window's layers have them; the partial sums sent by the launch itself, or by the one before it (PUT; here k_put). Windows of 1 to 8 tokens. Both cards'
// bits against the engine's own launches' and against each other: after each of 20 launches, after the timed graphs (100 launches, warm and cold), and after 3 windows queued one behind the
// other with the engine's own launches in the places where it keeps them (joint_at), one card or the other held up for 30 us every now and then (mb_two.hpp).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_two mb_two.cu -lpthread [-DT_ONLY=3]     Run: ./mb_two
#include "mb_two.hpp"
#include "mb_leap_fw.hpp"
constexpr int MI = 6176;
struct Card { const int8_t* q; const __half* d; float* Y; Rt r; };
template <int T> static void run(Chain* b, Card* k, float** sink, float ev) {
    const int tt = T; for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); CK(cudaMemcpy(k[c].r.dT, &tt, 4, cudaMemcpyHostToDevice)); }
    auto reset = [&](int c) { const Rt& r = k[c].r; b[c].reset(T); CK(cudaMemset(k[c].Y, 0, (size_t) TMAX * MI * 4)); CK(cudaMemset(r.Y, 0, 8 * RW_ROWS * 4)); CK(cudaMemset(r.ws, 0, 64 * 4)); CK(cudaMemset(r.sel, 0, 64 * 4)); CK(cudaMemset(r.h, 0, 8 * RW_FH * 4)); };
    auto outs = [&](int c) {
        const Rt& r = k[c].r; auto o = b[c].outs_x(T); o.resize(o.size() - (size_t) T * N);   // (part is each card's own)
        put_bits(o, k[c].Y, (size_t) T * MI); const auto y = down((unsigned*) r.Y, (size_t) T * RW_ROWS); for (int t = 0; t < T; ++t) o.push_back(y[t * RW_ROWS + 256]); put_bits(o, r.sel, T * 8); put_bits(o, r.ws, T * 8); put_bits(o, r.h, (size_t) T * RW_FH); return o;
    };
    Two W{b, sink, ev, T, reset, outs};
    auto st = [&](int c, int i, const float* p) { stock_chain<T>(b[c], p); if (i % 2) stock_route<T>(b[c].st, k[c].r, b[c].mixed); else stock_dense<T>(b[c].st, k[c].q, k[c].d, b[c].mixed, k[c].Y, MI, MI); };
    W.one("exchange, combine, mixer, next step (now)", st, st);
    auto fl = [&](const char* nm, auto sent) {
        constexpr bool SENT = decltype(sent)::value;
        auto f = [&](int c, int i, int slot, const float* p) {
            if (SENT) put_part(b[c], slot, p, T);
            if (i % 2) { const Rt& r = k[c].r; flow_x<T, NextRoute<T>, SENT>(b[c], slot, p, NextRouteArgs{r.W, r.q, r.d, r.Y + 256, RW_ROWS, r.lg, r.sel, r.ws, r.h}); } else flow_x<T, NextDense<T>, SENT>(b[c], slot, p, NextDenseArgs{k[c].q, k[c].d, k[c].Y, MI, MI});
        };
        W.one(nm, [&](int c, int i, const float* p) { f(c, i, i, p); }, [&](int c, int i, const float* p) { if (joint_at(i)) f(c, i, slot_at(i), p); else st(c, i, p); });
        for (int c = 0; c < 2; ++c) { size_t n = b[c].unread() + flow_left(b[c]); for (unsigned v : down(k[c].r.lg, 8 * 256)) n += v != XNIL; if (n) std::printf("T %d WRONG: card %d: %zu words were not cleared\n", T, c, n); }
    };
    fl("one launch, no meeting", std::false_type{}); fl("one launch, no meeting, sums sent before", std::true_type{}); CK(cudaSetDevice(b[0].dev));
}
int main() {
    Bench B; B.init(); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0)); int n = 0, can = 0, can2 = 0; CK(cudaGetDeviceCount(&n)); if (n > 1) { CK(cudaDeviceCanAccessPeer(&can, 0, 1)); CK(cudaDeviceCanAccessPeer(&can2, 1, 0)); }
    if (!can || !can2) { std::printf("no second card, or they cannot reach each other's memory\n"); return 1; }
    CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0)); cudaStream_t s1; CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); float* sink[2] = {B.sink, nullptr}; CK(cudaMalloc(&sink[1], 4));
    CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0)); Chain b[2]; b[0].init(0, 0, B.st); b[1].init(1, 1, s1); Card k[2];
    for (int c = 0; c < 2; ++c) {
        Chain& o = b[1 - c]; b[c].x8 = o.s8, b[c].x4 = o.s4, b[c].xfl = o.fl, b[c].xfw = (float*) o.own;
        CK(cudaSetDevice(b[c].dev)); rng.seed(5); k[c].q = up(i8s((size_t) MI * N)); k[c].d = (const __half*) up(f16s((size_t) MI * N / 32)); k[c].Y = dz<float>((size_t) TMAX * MI); k[c].r = route_data(8);
    }
    CK(cudaSetDevice(0));
    auto all = [&](auto t) { run<decltype(t)::value>(b, k, sink, B.ev); };
#ifdef T_ONLY
    all(std::integral_constant<int, T_ONLY>{});
#else
    all(std::integral_constant<int, 1>{}); all(std::integral_constant<int, 2>{}); all(std::integral_constant<int, 3>{}); all(std::integral_constant<int, 4>{});
    all(std::integral_constant<int, 5>{}); all(std::integral_constant<int, 6>{}); all(std::integral_constant<int, 7>{}); all(std::integral_constant<int, 8>{});
#endif
}
