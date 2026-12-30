// mb_exchange.cu (27 Dec 2026, 404 Engine): a step "last product, exchange between the cards, combine" as q4e.cu launches it now against q4e_exchange.cuh's, on
// BOTH cards at once (each card's launches in a CUDA graph, the graphs back to back), warm and cold (mb_cold.hpp: 96 KB of other code before every step).
//   A  the exchange and the combine alone, the rows ready: k_w_xchg8c / k_w_xchg8 / k_w_xchg + k_w_combine | k_w_xc (12 and 16 rows: two launches, a page of
//      the other card each)
//   B1 after the mixers' 2048 x 2048 Q8_0 product: k_gq8 + the same | k_gq8 + k_w_xc | k_gq8x (one launch; 7 rows: two on one slot, 4 and 3 tokens)
//   B2 after the experts' down: k_w_moe_down3 + the same | k_w_moe_down3 + k_w_xc | k_w_moe_down3x (one launch)
// Every step takes the next of 5 inputs (the inboxes have 4 slots: a stale word would show). The residual (all 16 rows: those past the window must stay) and its
// sums of squares are compared bit for bit with the stock kernels', and card with card, three times: after 10 steps as they come, after 10 in which the cards come
// late in turn, and after the timed graphs (600 steps warm, 600 cold). Each time the inboxes must hold nothing but XNIL.
// Last: k_w_xc with its rows across two 64 KiB pages of the other card (the one-page rule).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_exchange mb_exchange.cu        Run: ./mb_exchange (needs two cards that reach each other's memory)
#include <algorithm>
#include <set>
#include <string>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_exchange.cuh"
#include "mb_cold.hpp"
using namespace q4e;

// two Benches, a graph on each card; f(c, i): card c's launches of step i
struct Duo {
    Bench b[2];
    float ev = 0;
    static void sync(const Bench* b) {
        for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(b[c].st)); }
    }
    template <class F> float graph(F f, int reps) {   // us a step: the card launched last waits for nothing at the start, both end together
        cudaGraphExec_t ge[2];
        cudaEvent_t e0[2], e1[2];
        for (int c = 0; c < 2; ++c) {
            cudaGraph_t g;
            CK(cudaSetDevice(c));
            CK(cudaStreamBeginCapture(b[c].st, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < reps; ++i) f(c, i);
            CK(cudaStreamEndCapture(b[c].st, &g));
            CK(cudaGraphInstantiate(&ge[c], g, 0));
            CK(cudaGraphDestroy(g));
            CK(cudaEventCreate(&e0[c]));
            CK(cudaEventCreate(&e1[c]));
        }
        float best = 1e9f;
        for (int k = 0; k < 6; ++k) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaEventRecord(e0[c], b[c].st));
                CK(cudaGraphLaunch(ge[c], b[c].st));
                CK(cudaEventRecord(e1[c], b[c].st));
            }
            sync(b);
            float ms[2];
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaEventElapsedTime(&ms[c], e0[c], e1[c])); }
            if (k) best = std::min(best, std::min(ms[0], ms[1]));   // the first launch uploads the graphs
        }
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaEventDestroy(e0[c]));
            CK(cudaEventDestroy(e1[c]));
            CK(cudaGraphExecDestroy(ge[c]));
        }
        return 1e3f * best / reps;
    }
    void init() {
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamCreateWithFlags(&b[c].st, cudaStreamNonBlocking));
            CK(cudaMalloc(&b[c].sink, 4));
        }
        for (int i = 0; i < 40; ++i) graph([&](int c, int) { b[c].evict(); }, 200);   // the clocks settle
        ev = graph([&](int c, int) { b[c].evict(); }, 200);
        std::printf("(the other code: %.1f us a launch)\n", ev);
    }
    // (100 steps: at most 500 launches a graph. The cards wait for each other, so card 0's graph must be under way without card 1's; the engine's have ~690)
    template <class F> void time(F f, float& warm, float& cold) {
        warm = graph(f, 100);
        cold = graph([&](int c, int i) { b[c].evict(); f(c, i); }, 100) - ev;
    }
};

constexpr int NI = 5, NEX = 64, TM = TMAX, STEPS = 10;   // inputs a card, experts, the biggest window here, steps before the bits are compared
struct Side {
    float *res0, *res, *li, *sqp, *full, *y, *part[NI], *x[NI], *h[NI], *wsel, *shh, *gs;
    int *dT, *sel;
    unsigned long long *x8, *r8;   // k_w_xchg8's slots: where its words go, where the other card's land
    float *xs, *rs;                // k_w_xchg's
    unsigned *xf, *rf, *cnt;
    unsigned *own, *in, *peer;     // q4e_exchange.cuh's
    int8_t *q, *shq;
    __half *d, *shd;
    uint8_t *Dw5, *Dw6;
};
static Duo B;
static Side S[2];
static int NSM = 56;
template <class K> static int fit(K k, int threads, size_t sm) {
    int b = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, threads, sm));
    return std::max(b, 1);
}

// ---- the launches as q4e.cu has them (2652-2703, 2468-2507, 3369-3379)
template <int T> static void stock_x(int c, const float* part) {
    Side& s = S[c];
    cudaStream_t st = B.b[c].st;
    if constexpr (T == 1) {
        k_w_xchg8c<1><<<1, 1024, 0, st>>>(part, s.x8, s.r8, s.cnt, c, s.res, s.li, s.sqp);
    } else {
        if (T <= 3) k_w_xchg8<<<1, 1024, 0, st>>>(part, s.x8, s.r8, s.cnt, s.full, c, s.dT, nullptr);
        else k_w_xchg<<<1, 1024, 0, st>>>(part, s.xs, s.xf, s.rs, s.rf, s.cnt, s.full, c, s.dT);
        k_w_combine<<<dim3(D / 256, TMAX), 256, 0, st>>>(s.res, s.full, s.li, s.sqp, s.dT);
    }
}
template <int TT, int W = 0> struct Dn {   // a product's launch for tokens in groups of TT; W: warps a block (0: as q4e.cu)
    static constexpr int RPW = TT == 5 ? 2 : 1, WPB = W ? W : TT >= 3 ? 16 : 8, NT = WPB * 32, RB = WPB * RPW;
    static constexpr size_t SM = (size_t) TT * (2048 + 256) * 4;
};
template <int TT, int NG> static void stock_gq8(int c, int k, int t0) {   // NG groups of TT tokens from t0 on
    using P = Dn<TT>;
    Side& s = S[c];
    const size_t rt = (size_t) t0 * N;
    static const int bps = fit(k_gq8<P::RPW, 2048, TT, (NG > 1), P::WPB>, P::NT, P::SM);
    const int grid = std::min(N / P::RB, std::max(1, NSM * bps / NG));
    k_gq8<P::RPW, 2048, TT, (NG > 1), P::WPB><<<dim3(grid, 1, NG), P::NT, P::SM, B.b[c].st>>>(s.q, s.d, s.x[k] + rt, N, s.y + rt, N, N, 1.f, 0, nullptr, 0);
}
template <int T> static void stock_dense(int c, int k) {   // 1..8 rows (7: q4e.cu's parts, HcParts<7>: 4 and 3)
    if constexpr (T <= 5) {
        stock_gq8<T, 1>(c, k, 0);
    } else if constexpr (T == 7) {
        stock_gq8<4, 1>(c, k, 0);
        stock_gq8<3, 1>(c, k, 4);
    } else {
        stock_gq8<T / 2, 2>(c, k, 0);
    }
}
template <int TY, int T> static void stock_down(int c, int k) {
    Side& s = S[c];
    cudaStream_t st = B.b[c].st;
    static const int bps = fit(k_w_moe_down3<TY, 2, true>, 256, 0);
    const int gy = T < 7 ? N / 16 : std::min(N / 16, (NSM * bps + T - 1) / T);
    const size_t rb = TY == T_Q6_KX ? Q6X_SB : 176, eb = TY == T_Q6_KX ? (size_t) N * 210 : rb * N;
    k_w_moe_down3<TY, 2, true><<<dim3(T, gy), 256, 0, st>>>(TY == T_Q6_KX ? s.Dw6 : s.Dw5, rb, eb, s.sel, s.wsel, s.h[k], s.y, s.shq, s.shd, s.shh, s.gs + 256, 257);
}
// ---- and as q4e_exchange.patch has them
template <int T> static void new_x(int c, const float* part, int i, size_t shift = 0) {
    Side& s = S[c];
    const size_t o = (size_t) (i % XR) * TMAX * N + shift;
    for (int t = 0; t < T; t += XPAGE_T) {   // a page of the other card a launch
        const size_t rt = (size_t) t * N;
        k_w_xc<<<dim3(N / 256, std::min(XPAGE_T, T - t)), 256, 0, B.b[c].st>>>(part + rt, s.peer + o + rt, s.in + o + rt, s.res + (size_t) t * D,
                                                                               s.li + (size_t) t * (LR + HC), s.sqp + t * 32);
    }
}
template <int TT, int NG, int W> static void new_gq8x(int c, int k, int i, int t0) {
    using P = Dn<TT, W>;
    Side& s = S[c];
    const size_t o = (size_t) (i % XR) * TMAX * N, rt = (size_t) t0 * N;
    static const int bps = fit(k_gq8x<P::RPW, TT, NG, P::WPB>, P::NT, P::SM);
    const int gy = std::min(N / P::RB, std::max(TT * N / P::NT, NSM * bps / NG)), np = N / (gy * P::RB), rl = gq8x_rl(N - np * gy * P::RB, gy);
    k_gq8x<P::RPW, TT, NG, P::WPB><<<dim3(NG, gy), P::NT, P::SM, B.b[c].st>>>(s.q, s.d, s.x[k] + rt, np, rl, s.own + rt, s.peer + o + rt, s.in + o + rt,
                                                                             s.res + (size_t) t0 * D, s.li + (size_t) t0 * (LR + HC), s.sqp + t0 * 32);
}
template <int T, int W = 0> static void new_dense(int c, int k, int i) {   // x_dense's launches; 7 rows: two on one slot
    if constexpr (T <= 5) {
        new_gq8x<T, 1, W>(c, k, i, 0);
    } else if constexpr (T == 7) {
        new_gq8x<4, 1, W>(c, k, i, 0);
        new_gq8x<3, 1, W>(c, k, i, 4);
    } else {
        new_gq8x<T / 2, 2, W>(c, k, i, 0);
    }
}
template <int TY, int T> static void new_down(int c, int k, int i) {
    Side& s = S[c];
    const size_t o = (size_t) (i % XR) * TMAX * N;
    static const int bps = fit(k_w_moe_down3x<TY, 2>, 256, 0);
    const int gy = T < 7 ? N / 16 : std::min(N / 16, (NSM * bps + T - 1) / T);
    const size_t rb = TY == T_Q6_KX ? Q6X_SB : 176, eb = TY == T_Q6_KX ? (size_t) N * 210 : rb * N;
    k_w_moe_down3x<TY, 2><<<dim3(T, gy), 256, 0, B.b[c].st>>>(TY == T_Q6_KX ? s.Dw6 : s.Dw5, rb, eb, s.sel, s.wsel, s.h[k], s.shq, s.shd, s.shh, s.gs + 256, 257,
                                                              s.own, s.peer + o, s.in + o, s.res, s.li, s.sqp);
}

typedef std::vector<std::vector<unsigned>> Bits;
// both cards' residual and sums of squares as they are, all TM rows
static Bits bits() {
    Duo::sync(B.b);
    Bits r;
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaGetLastError());
        r.push_back(down((unsigned*) S[c].res, (size_t) TM * D));
        r.push_back(down((unsigned*) S[c].sqp, (size_t) TM * 32));
    }
    return r;
}
// STEPS steps from the same start. late: other code runs first on card 0, then on card 1, .. (one launch, longer than a step), so the other card waits
template <class F> static void steps(F f, bool late) {
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpy(S[c].res, S[c].res0, (size_t) TM * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(S[c].sqp, 0, TM * 32 * 4));
        CK(cudaDeviceSynchronize());   // (the launches' stream does not wait for the default one)
    }
    for (int i = 0; i < STEPS; ++i)
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            if (late && (i & 1) == c) B.b[c].evict();
            f(c, i);
        }
}
static bool clean() {   // nothing but XNIL left in the inboxes and in the cards' own words
    size_t bad = 0;
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        for (unsigned u : down(S[c].in, (size_t) XR * TMAX * N)) bad += u != XNIL;
        for (unsigned u : down(S[c].own, (size_t) TMAX * N)) bad += u != XNIL;
    }
    return bad == 0;
}
struct Line {   // the variants of one kind of step: the first is the reference
    int T;
    Bits ref[2];   // after STEPS steps; after the timed graphs, which go on from there
    float w0 = 0, c0 = 0;
    template <class F> void add(const char* nm, F f) {
        size_t bad = 0, dif = 0;
        bool ok = true;
        float w = 0, c = 0;
        for (int p = 0; p < 3; ++p) {   // the steps as they come; the cards late in turn; the timed graphs, warm then cold
            if (p < 2) steps(f, p == 1);
            else B.time(f, w, c);
            const Bits r = bits();
            Bits& o = ref[p == 2];
            if (o.empty()) o = r;
            for (size_t i = 0; i < r.size(); ++i)
                for (size_t j = 0; j < r[i].size(); ++j) bad += r[i][j] != o[i][j];
            for (int k = 0; k < 2; ++k) dif += r[k] != r[k + 2];
            ok = clean() && ok;
        }
        if (w0 == 0) w0 = w, c0 = c;
        std::printf("T %d %-46s warm %7.2f (%+6.2f) cold %7.2f (%+6.2f) us  %s", T, nm, w, w - w0, c, c - c0, bad ? "DIFFERENT" : "same bits");
        if (bad) std::printf(" (%zu values)", bad);
        std::printf("%s%s\n", dif ? ", THE CARDS DIFFER" : "", ok ? "" : ", WORDS LEFT IN AN INBOX");
        std::fflush(stdout);
    }
};

template <int T> static void run_b() {   // the products with the exchange: up to XPAGE_T rows (more: the stock product, then k_w_xc)
    {
        Line l{T};
        l.add("B1 now: k_gq8, exchange, combine", [](int c, int i) { stock_dense<T>(c, i % NI); stock_x<T>(c, S[c].y); });
        l.add("B1 k_gq8, k_w_xc", [](int c, int i) { stock_dense<T>(c, i % NI); new_x<T>(c, S[c].y, i); });
        l.add("B1 k_gq8x", [](int c, int i) { new_dense<T>(c, i % NI, i); });
        if constexpr (T <= 2) l.add("B1 k_gq8x, blocks of 16 warps", [](int c, int i) { new_dense<T, 16>(c, i % NI, i); });   // half the packets
        float w, c;
        B.time([](int cc, int i) { stock_dense<T>(cc, i % NI); }, w, c);
        std::printf("T %d    (k_gq8 alone: warm %.2f cold %.2f)\n", T, w, c);
    }
    {
        Line l{T};
        l.add("B2 now: k_w_moe_down3 Q6_KX, exchange, combine", [](int c, int i) { stock_down<T_Q6_KX, T>(c, i % NI); stock_x<T>(c, S[c].y); });
        l.add("B2 k_w_moe_down3, k_w_xc", [](int c, int i) { stock_down<T_Q6_KX, T>(c, i % NI); new_x<T>(c, S[c].y, i); });
        l.add("B2 k_w_moe_down3x", [](int c, int i) { new_down<T_Q6_KX, T>(c, i % NI, i); });
        float w, c;
        B.time([](int cc, int i) { stock_down<T_Q6_KX, T>(cc, i % NI); }, w, c);
        std::printf("T %d    (k_w_moe_down3 alone: warm %.2f cold %.2f)\n", T, w, c);
    }
    {
        Line l{T};
        l.add("B2 now: k_w_moe_down3 Q5_K, exchange, combine", [](int c, int i) { stock_down<T_Q5_K, T>(c, i % NI); stock_x<T>(c, S[c].y); });
        l.add("B2 k_w_moe_down3x Q5_K", [](int c, int i) { new_down<T_Q5_K, T>(c, i % NI, i); });
    }
}
template <int T> static void run() {
    const int tt = T;
    for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaMemcpy(S[c].dT, &tt, 4, cudaMemcpyHostToDevice)); }
    {
        Line l{T};
        l.add("A  now: exchange, combine", [](int c, int i) { stock_x<T>(c, S[c].part[i % NI]); });
        l.add("A  k_w_xc", [](int c, int i) { new_x<T>(c, S[c].part[i % NI], i); });
        if (T > 1 && T <= XPAGE_T)
            l.add("A  k_w_xc, rows across two pages", [](int c, int i) { new_x<T>(c, S[c].part[i % NI], i, (size_t) (XPAGE_T - T / 2) * N); });
    }
    if constexpr (T <= XPAGE_T) run_b<T>();
}

int main() {
    int n = 0, p01 = 0, p10 = 0;
    CK(cudaGetDeviceCount(&n));
    if (n < 2) { std::fprintf(stderr, "mb_exchange: two cards needed\n"); return 1; }
    CK(cudaDeviceCanAccessPeer(&p01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&p10, 1, 0));
    if (!p01 || !p10) { std::fprintf(stderr, "mb_exchange: the cards cannot reach each other's memory\n"); return 1; }
    CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0));
    std::mt19937 rng(17);
    std::normal_distribution<float> nd;
    auto vec = [&](size_t m, float a) { std::vector<float> v(m); for (auto& x : v) x = a * nd(rng); return v; };
    // the residual, the injects and the routing are the same on both cards, as in the engine; weights and partial sums are each card's own
    const std::vector<float> res0 = vec((size_t) TM * D, 1.f), li = vec((size_t) TMAX * (LR + HC), 1.f), gs = vec(TM * 257, 1.f);
    std::vector<int> sel(TM * 8);
    std::vector<float> wsel(TM * 8);
    for (int t = 0; t < TM; ++t) {
        std::set<int> used;
        float a = 0.f;
        for (int k = 0; k < 8; ++k) {
            int e;
            do e = (int) (rng() % NEX); while (used.count(e));
            used.insert(e), sel[t * 8 + k] = e;
            a += wsel[t * 8 + k] = 0.05f + (float) (rng() % 1000) * 1e-3f;
        }
        for (int k = 0; k < 8; ++k) wsel[t * 8 + k] /= a;
    }
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaDeviceEnablePeerAccess(1 - c, 0));
        Side& s = S[c];
        s.res0 = up(res0), s.res = up(res0), s.li = up(li), s.gs = up(gs), s.sel = up(sel), s.wsel = up(wsel);
        s.sqp = up(std::vector<float>(TMAX * 32, 0.f)), s.full = up(std::vector<float>(TMAX * N, 0.f)), s.y = up(std::vector<float>(TMAX * N, 0.f));
        for (int k = 0; k < NI; ++k) s.part[k] = up(vec((size_t) TM * N, 0.1f)), s.x[k] = up(vec((size_t) TM * N, 1.f)), s.h[k] = up(vec((size_t) TM * 8 * 256, 1.f));
        s.shh = up(vec(TM * 256, 1.f)), s.dT = up(std::vector<int>{1}), s.cnt = up(std::vector<unsigned>{0});
        {   // Q8_0 rows: 2048 x 2048 and the shared down's 2048 x 256
            std::vector<int8_t> q((size_t) N * N), sq((size_t) N * 256);
            for (auto& x : q) x = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& x : sq) x = (int8_t) ((int) (rng() % 255) - 127);
            std::vector<uint16_t> d((size_t) N * (N / 32)), sd((size_t) N * 8);
            for (auto& x : d) x = (uint16_t) (0x0800 + rng() % 0x400);
            for (auto& x : sd) x = (uint16_t) (0x1000 + rng() % 0x400);
            s.q = up(q), s.shq = up(sq), s.d = (__half*) up(d), s.shd = (__half*) up(sd);
        }
        {   // random experts with sane scales: Q5_K superblocks (d, dmin first), Q6_KX (an expert's rows of 208 bytes, then their d)
            const uint16_t hd = 0x1419, hm = 0x1019;   // about 1e-3 and 5e-4 as halves
            std::vector<uint8_t> v((size_t) NEX * N * 176), u((size_t) NEX * N * 210);
            for (auto& x : v) x = (uint8_t) rng();
            for (auto& x : u) x = (uint8_t) rng();
            for (size_t o = 0; o < v.size(); o += 176) std::memcpy(&v[o], &hd, 2), std::memcpy(&v[o + 2], &hm, 2);
            for (size_t e = 0; e < NEX; ++e)
                for (size_t r = 0; r < N; ++r) std::memcpy(&u[e * N * 210 + (size_t) N * 208 + 2 * r], &hd, 2);
            s.Dw5 = up(v), s.Dw6 = up(u);
        }
        // the stock exchange's slots, flags (q4e.cu:2135-2151) and this one's inbox: 64 KiB pages, two a slot
        s.r8 = up(std::vector<unsigned long long>((size_t) XR * TMAX * N, 0ull));
        s.rs = up(std::vector<float>((size_t) XR * TMAX * N, 0.f));
        s.rf = up(std::vector<unsigned>(32, 0u));
        s.own = up(std::vector<unsigned>((size_t) TMAX * N, XNIL));
        unsigned* raw = up(std::vector<unsigned>((size_t) XR * TMAX * N + 16384, XNIL));
        s.in = (unsigned*) (((uintptr_t) raw + 0xffff) & ~(uintptr_t) 0xffff);
    }
    for (int c = 0; c < 2; ++c) S[c].x8 = S[1 - c].r8, S[c].xs = S[1 - c].rs, S[c].xf = S[1 - c].rf, S[c].peer = S[1 - c].in;
    B.init();
    run<1>(); run<2>(); run<3>(); run<4>(); run<5>(); run<6>(); run<7>(); run<8>(); run<12>(); run<16>();
}
