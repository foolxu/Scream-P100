// mb_mixer1.cu (27 Dec 2026, 404 Engine): a window's hyper-connection mixer as the windows launch it now (k_hcA then k_hcB: w_hc_mix in q4e.cu) against k_hcM (one launch,
// q4e_mixer1.cuh), on card 0, for windows of 1, 2, 3, 4, 5 and 8 tokens, and k_hcM alone for all the others up to 16. warm / cold is about the code (mb_cold.hpp); the weights come
// from the card's memory in both, as in a window (8 equal copies in turn). The cold column is the one to judge by.
// Proof: every bit of mixed, of li's inject and of the four partials against the pair's own result for 16 tokens (a token's record must be the same in every window size), before the
// timing and again after it (about 2,400 launches a line, the last one behind other code), and the blocks' counter back at 0. Rows of 260 (a layer) and 256 (the heads' mixers).
// WRITTEN, NOT COMPILED, NOT RUN.
// Build, from this directory (nv: nvcc 12.9 with the flags this box needs, and -I engine-q4e/src):
//   ../../bench/nv -I. -I../../Scream/engine-q4e/bench -o mb_mixer1 mb_mixer1.cu              the defaults, bytes by I2F, the other rows a warp, each half alone
//   ../../bench/nv -DSWEEP -I. -I../../Scream/engine-q4e/bench -o mb_mixer1_sweep mb_mixer1.cu      also the loads ahead and the loops, one change at a time
//   -DROWS=3: windows of 3 tokens only (few kernels to build): the first look. The pair should read about 28-30 us cold there (28.7 in a window: the trace less the profiler's 0.35
//   a kernel). If it reads much less, this bench is not the window, and the differences it shows are not the window's either.
#include <algorithm>
#include <string>
#include <type_traits>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_mixer1.cuh"
#include "mb_cold.hpp"
using namespace q4e;

template <int V> using I = std::integral_constant<int, V>;
constexpr int MD = LR + HC, TR = TS;   // di's rows in a layer (the heads': LR); the reference window: 16 tokens, 4 groups of 4 as the engine launches them
constexpr int groups(int t) { return t % 2 == 0 && t / 2 <= TG ? 2 : t % 3 == 0 && t / 3 <= TG ? 3 : t % 4 == 0 && t / 4 <= TG ? 4 : 0; }   // q4e.cu's GqZ<T>::NG

int main() {
    Bench B;
    B.init();
    // the data of mb_hc.cu: weights and scales over their whole range, sqp the real sums of squares
    std::mt19937 rng(11);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    std::vector<int8_t> hdq((size_t) MD * D), huq((size_t) D * LR);
    std::vector<__half> hdd((size_t) MD * D / 32), hud((size_t) D * LR / 32);
    std::vector<float> hres((size_t) TMAX * D), hw(D), hsqp(TMAX * 32);
    for (auto& v : hdq) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : huq) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : hdd) v = __float2half(rf(2e-3f));
    for (auto& v : hud) v = __float2half(rf(4e-3f));
    for (auto& v : hres) v = rf(3.f);
    for (auto& v : hw) v = rf(1.5f);
    for (int t = 0; t < TMAX; ++t)
        for (int b = 0; b < 32; ++b) {
            float s = 0.f;
            for (int i = 0; i < 256; ++i) s += hres[(size_t) t * D + b * 256 + i] * hres[(size_t) t * D + b * 256 + i];
            hsqp[t * 32 + b] = s;
        }
    // The weights, their scales and the norm weights in NCOPY equal copies, a mixer's launches the next one each time: in a window every mixer has its own (81 of 4.5 MB), so they
    // come from the card's memory. One copy used again and again would not: di (2.26 MB) or up (2.23 MB) alone fits the 4 MB of L2, so a half timed alone read it from there, and the
    // pair (4.49 MB) partly. 8 copies: 18 MB between two uses of the same di or up. The residual, its sums of squares and the partials stay one copy: in a window they were just written.
    constexpr int NCOPY = 8;
    int8_t *dqs[NCOPY], *uqs[NCOPY];
    __half *dds[NCOPY], *uds[NCOPY];
    float* ws[NCOPY];
    for (int c = 0; c < NCOPY; ++c) dqs[c] = up(hdq), uqs[c] = up(huq), dds[c] = up(hdd), uds[c] = up(hud), ws[c] = up(hw);
    int turn = 0;   // (a graph keeps the pointers its 200 launches were recorded with: 25 rounds of the 8 copies)
    float *res = up(hres), *sqp = up(hsqp), *lip, *li, *mx;
    unsigned* cnt = up(std::vector<unsigned>{0});
    CK(cudaMalloc(&lip, (size_t) HC * TMAX * MD * 4));
    CK(cudaMalloc(&li, (size_t) TMAX * MD * 4));
    CK(cudaMalloc(&mx, (size_t) TMAX * N * 4));
    const float eps = 1e-6f;

    // the pair as w_hc_mix launches it: 1 token blocks of 256, 2 .. 5 blocks of 1024, longer ones 2 to 4 equal groups at once (8: two of 4). what: 1 k_hcA, 2 k_hcB, 3 both;
    // 4: k_hcA in blocks of 20 warps instead (Q4E_ON=hca20; 13 a stream: 52 SMs with 20 rows each, not 32 SMs with 32: the same kernel, only its launch), 6 that and k_hcB
    auto stock = [&](auto tt, int M, int what) {
        constexpr int T = decltype(tt)::value, NG = T > TG ? groups(T) : 1, TN = T / NG;
        const size_t sm = (size_t) TN * (N + N / 8) * 4;
        const int c = turn++ % NCOPY;
        const int8_t *dq = dqs[c], *uq = uqs[c];
        const __half *dd = dds[c], *ud = uds[c];
        const float* w = ws[c];
        if (what & 1) {
            if constexpr (T == 1) k_hcA<1, 1><<<dim3((M + 7) / 8, HC), 256, sm, B.st>>>(res, w, sqp, eps, dq, dd, M, lip);
            else if constexpr (T <= TG) k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, B.st>>>(res, w, sqp, eps, dq, dd, M, lip);
            else k_hcA<1, TN, false, 32, true><<<dim3((M + 31) / 32, HC, NG), 1024, sm, B.st>>>(res, w, sqp, eps, dq, dd, M, lip);
        }
        if (what & 4) {
            if constexpr (T <= TG) k_hcA<1, T, false, 20><<<dim3((M + 19) / 20, HC), 640, sm, B.st>>>(res, w, sqp, eps, dq, dd, M, lip);
            else k_hcA<1, TN, false, 20, true><<<dim3((M + 19) / 20, HC, NG), 640, sm, B.st>>>(res, w, sqp, eps, dq, dd, M, lip);
        }
        if (what & 2) {
            if constexpr (T <= TG) k_hcB<T, 16><<<N / 16, 128, 0, B.st>>>(res, w, sqp, eps, lip, li, uq, ud, mx);
            else k_hcB<TN, 16, false, true><<<dim3(N / 16, 1, NG), 128, 0, B.st>>>(res, w, sqp, eps, lip, li, uq, ud, mx);
        }
    };
    auto one_launch = [&](auto kern, int threads, int M) {
        const int c = turn++ % NCOPY;
        kern<<<dim3(13, HC), threads, 0, B.st>>>(res, ws[c], sqp, eps, dqs[c], dds[c], M, uqs[c], uds[c], lip, li, mx, cnt);
    };

    auto zero = [&] {
        CK(cudaStreamSynchronize(B.st));
        CK(cudaMemset(mx, 0, (size_t) TMAX * N * 4));
        CK(cudaMemset(li, 0, (size_t) TMAX * MD * 4));
        CK(cudaMemset(lip, 0, (size_t) HC * TMAX * MD * 4));
        CK(cudaDeviceSynchronize());   // (memsets, and the last part of an upload, run in the null stream, and B.st is a non-blocking one: a late memset could wipe a kernel's result)
    };
    auto grab = [&](int T, int M) {   // a record a token: its mixed row, its 4 inject sums (260 rows only), its 4 x M partials
        CK(cudaStreamSynchronize(B.st));
        const std::vector<unsigned> m = down((unsigned*) mx, (size_t) TMAX * N), a = down((unsigned*) li, (size_t) TMAX * MD), p = down((unsigned*) lip, (size_t) HC * TMAX * MD);
        std::vector<unsigned> r;
        for (int t = 0; t < T; ++t) {
            r.insert(r.end(), m.begin() + (size_t) t * N, m.begin() + (size_t) (t + 1) * N);
            for (int s = 0; s < HC && M == MD; ++s) r.push_back(a[(size_t) t * MD + LR + s]);
            for (int s = 0; s < HC; ++s)
                for (int k = 0; k < M; ++k) r.push_back(p[((size_t) s * TMAX + t) * MD + k]);
        }
        return r;
    };
    std::vector<unsigned> ref;   // the pair's records of tokens 0 .. 15
    auto wrong = [&](const std::vector<unsigned>& r, size_t& first) {
        size_t bad = 0;
        first = 0;
        for (size_t i = 0; i < r.size(); ++i)
            if (r[i] != ref[i]) {
                if (!bad) first = i;
                ++bad;
            }
        return bad;
    };
    struct Us {
        float warm, cold;
        bool same;   // every bit as the reference's, before and after the timing
    };
    // whole: launches that make every record (for the comparison); timed: what is timed
    auto one = [&](int T, int M, const char* name, auto whole, auto timed) {
        size_t f0 = 0, f1 = 0;
        zero();
        whole();
        const size_t b0 = wrong(grab(T, M), f0);
        Us u;
        B.time(timed, u.warm, u.cold);
        const size_t b1 = wrong(grab(T, M), f1);
        u.same = !b0 && !b1;
        const unsigned left = down(cnt, 1)[0];
        std::printf("T %d  %-44s warm %6.2f  cold %6.2f us  %s", T, name, u.warm, u.cold, b0 || b1 ? "DIFFERENT" : "same bits");
        if (b0 || b1) {
            const int rec = N + (M == MD ? HC : 0) + HC * M;
            const size_t f = b0 ? f0 : f1;
            std::printf(" (%zu / %zu values; the first: token %zu, value %zu of its %d: %08x, not %08x)", b0, b1, f / rec, f % rec, rec, grab(T, M)[f], ref[f]);
        }
        if (left) std::printf("  COUNTER LEFT AT %u", left);
        std::printf("\n");
        return u;
    };

    std::string sum;
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value, R = HcM<T>::RW;
        auto pair = [&] { stock(tt, MD, 3); };
        const Us now = one(T, MD, "k_hcA + k_hcB (now)", pair, pair);
        one(T, MD, "  k_hcA alone", pair, [&] { stock(tt, MD, 1); });
        one(T, MD, "  k_hcB alone", pair, [&] { stock(tt, MD, 2); });
        auto pair20 = [&] { stock(tt, MD, 6); };
        const Us bal = one(T, MD, "k_hcA in blocks of 20 warps + k_hcB", pair20, pair20);
        one(T, MD, "  that k_hcA alone", pair20, [&] { stock(tt, MD, 4); });
        Us best{1e9f, 1e9f, false};   // k_hcM's best setting with the same bits, by the cold time
        const char* bname = "";
        auto cand = [&](const char* name, auto kern, int rw) {
            auto f = [&] { one_launch(kern, 640 / rw, MD); };
            const Us u = one(T, MD, name, f, f);
            if (u.same && u.cold < best.cold) best = u, bname = name;
            return u;
        };
        // k_hcM<TT, RW, UA, UB, PD, PA, PB, PH, DC>: the defaults are <T, R, 2, 1, 2, 1, 0, 3, 0>
        const Us neu = cand("k_hcM (one launch)", k_hcM<T>, R);
        // the settings tools/sim likes better than the defaults: more of up asked for before the partials are read, and up to 4 rows no loops (their moves wait for the chunks still
        // to come, and at 640 threads the arithmetic hides the fetching of straight code: E5). Its 3 rows: 14.6 and 15.7 us, the defaults 16.7; its 5 rows: 21.1, 18.8, 20.3
        cand("  straight (UA 4, UB 2, PA 2, PB 1)", k_hcM<T, R, 4, 2, 2, 2, 1>, R);
        cand("  2 behind di, 1 while waiting (PA 2, PB 1)", k_hcM<T, R, 2, 1, 2, 2, 1>, R);
        cand("  bytes to floats by PRMT (DC 0)", k_hcM<T, R, 2, 1, 2, 1, 0, 3, 0>, R);
        if constexpr (T <= TG) cand(R == 1 ? "  2 rows a warp (RW 2)" : "  1 row a warp (RW 1)", k_hcM<T, 3 - R>, 3 - R);
        {
            auto h1 = [&] { one_launch(k_hcM<T, R, 2, 1, 2, 0, 0, 1>, 640 / R, MD); };
            auto h2 = [&] { one_launch(k_hcM<T, R, 2, 1, 2, 0, 0, 2>, 640 / R, MD); };
            one(T, MD, "  its first half alone", [&] { h1(); stock(tt, MD, 2); }, h1);
            one(T, MD, "  its second half alone", [&] { stock(tt, MD, 1); h2(); }, h2);
        }
#ifdef SWEEP
        cand("  no loads ahead (PD 0, PA 0)", k_hcM<T, R, 2, 1, 0, 0, 0>, R);
        cand("  1 chunk of di before x (PD 1, PA 0)", k_hcM<T, R, 2, 1, 1, 0, 0>, R);
        cand("  2 chunks (PD 2, PA 0)", k_hcM<T, R, 2, 1, 2, 0, 0>, R);
        cand("  all of di before x (PD 4, PA 0)", k_hcM<T, R, 2, 1, 4, 0, 0>, R);
        cand("  2 quarters of up behind di (PA 2)", k_hcM<T, R, 2, 1, 2, 2, 0>, R);
        cand("  1 quarter while waiting (PA 0, PB 1)", k_hcM<T, R, 2, 1, 2, 0, 1>, R);
        cand("  1 behind di, 1 while waiting (PA 1, PB 1)", k_hcM<T, R, 2, 1, 2, 1, 1>, R);
        cand("  2 behind di, 2 while waiting (PA 2, PB 2)", k_hcM<T, R, 2, 1, 2, 2, 2>, R);
        cand("  all of up behind di (PA 4)", k_hcM<T, R, 2, 1, 2, 4, 0>, R);
        cand("  all of di before x, 1 of up (PD 4, PA 1)", k_hcM<T, R, 2, 1, 4, 1, 0>, R);
        cand("  1 chunk a turn (UA 1, UB 1)", k_hcM<T, R, 1, 1>, R);
        cand("  straight (UA 4, UB 2)", k_hcM<T, R, 4, 2>, R);
        cand("  straight, 2 of up behind di (.., PA 2)", k_hcM<T, R, 4, 2, 2, 2, 0>, R);
#endif
        char b[320];
        std::snprintf(b, sizeof b, "T %d, us warm / cold: now %.2f / %.2f; k_hcA in 20 warps %.2f / %.2f (%.2f ms a window of 81 less, cold); k_hcM %.2f / %.2f (%.2f ms less), its best %.2f / %.2f (%.2f ms less: %s)\n",
                      T, now.warm, now.cold, bal.warm, bal.cold, (now.cold - bal.cold) * 81e-3f, neu.warm, neu.cold, (now.cold - neu.cold) * 81e-3f, best.warm, best.cold,
                      (now.cold - best.cold) * 81e-3f, bname + std::strspn(bname, " "));
        sum += b;
    };
    zero();
    stock(I<TR>{}, MD, 3);
    ref = grab(TR, MD);
#ifdef ROWS
    run(I<ROWS>{});
#else
    run(I<1>{});
    run(I<2>{});
    run(I<3>{});
    run(I<4>{});
    run(I<5>{});
    run(I<8>{});

    // the other window sizes: the engine would launch k_hcM for them too (copied text drafts up to 15 tokens). The pair beside it where its groups are equal (not 7, 11, 13, 14)
    auto other = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        if constexpr (groups(T) > 0) {
            auto pair = [&] { stock(tt, MD, 3); };
            one(T, MD, "k_hcA + k_hcB (now)", pair, pair);
        }
        auto f = [&] { one_launch(k_hcM<T>, HcM<T>::TH, MD); };
        one(T, MD, "k_hcM (one launch)", f, f);
    };
    other(I<6>{});
    other(I<7>{});
    other(I<9>{});
    other(I<10>{});
    other(I<11>{});
    other(I<12>{});
    other(I<13>{});
    other(I<14>{});
    other(I<15>{});
    other(I<16>{});

    std::printf("the heads' mixers (256 rows of di, no inject)\n");
    zero();
    stock(I<TR>{}, LR, 3);
    ref = grab(TR, LR);
    auto head = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        auto pair = [&] { stock(tt, LR, 3); };
        auto f = [&] { one_launch(k_hcM<T>, HcM<T>::TH, LR); };
        auto pair20 = [&] { stock(tt, LR, 6); };
        one(T, LR, "k_hcA + k_hcB (now)", pair, pair);
        one(T, LR, "k_hcA in blocks of 20 warps + k_hcB", pair20, pair20);
        one(T, LR, "k_hcM (one launch)", f, f);
    };
    head(I<1>{});
    head(I<3>{});
    head(I<8>{});
#endif
    std::printf("%s", sum.c_str());
    return 0;
}
