// mb_experts.cu (27 Dec 2026, 404 Engine): the window's experts, k_w_moe_gu3 / k_w_moe_down3 launched as q4e.cu launches them, against k_moe_gu_t / k_moe_down_t
// (q4e_moe_t.cuh), warm and cold (mb_cold.hpp), on card 0, for windows of 1 to 8 tokens. Every output value is compared bit for bit with the stock kernel's in
// the same window and with the stock kernel's 8-token window (a token's values may not depend on the window). Exit code 1 if one bit differs.
// Weights: 256 experts laid out as the engine's, every bit random but the f16 scales. Picks: "random" (8 different ones a token), "shared" (4 of a token's 8 are the
// token before's), "near" (8 neighbouring experts a token: few memory pages). 16 sets of picks are launched in turn: one set again and again would sit in the L2 (4 MB).
// Also timed: the stock kernels with their row groups capped to what fits on the card, rounded DOWN (q4e.cu's gy and dgy round up: 2 and 3 blocks too many at 3 and 5 tokens).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I engine-q4e/bench -o mb_experts engine-q4e/bench/mb_experts.cu
// (-DQ4E_HCVT: the stock kernels with E2's decoder; the new ones do not use it). Usage: mb_experts [random|shared|near ...], about a minute (estimate)
#include <algorithm>
#include <set>
#include <string>
#include <type_traits>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "mb_cold.hpp"
#include "q4e_moe_t.cuh"
#include "q4e_leap.cuh"   // k_moe_x
using namespace q4e;

constexpr int TOKS = 8, NEX = 256, FH = 256, NROWS = 8 * FH, SETS = 16;   // tokens, experts, an expert's hidden rows, a token's gate rows, sets of picks
static size_t n_bad = 0;

template <class T>
static void to_card(T* d, const std::vector<T>& v) {
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());   // (B.st does not wait for the default stream)
}
static uint16_t rnd_half(std::mt19937& g) { return (uint16_t) (((g() & 1) << 15) | ((3 + g() % 5) << 10) | (g() & 1023)); }   // 2^-12 .. 2^-7, both signs
// NEX experts: superblocks of sb bytes with d and dmin in front (Q4_K, Q5_K), or Q6_KX's down experts: N rows of 208 bytes, then their N d
static uint8_t* experts(int type, size_t rows, size_t row_bytes, std::mt19937& g) {
    const size_t sb = type == T_Q4_K ? 144 : 176, eb = type == T_Q6_KX ? (size_t) N * 210 : rows * row_bytes;
    std::vector<uint8_t> v(eb * NEX);
    for (size_t i = 0; i + 4 <= v.size(); i += 4) {
        const uint32_t u = (uint32_t) g();
        std::memcpy(&v[i], &u, 4);
    }
    if (type == T_Q6_KX) {
        for (size_t e = 0; e < (size_t) NEX; ++e)
            for (size_t r = 0; r < (size_t) N; ++r) {
                const uint16_t d = rnd_half(g);
                std::memcpy(&v[e * eb + (size_t) N * Q6X_SB + 2 * r], &d, 2);
            }
    } else {
        for (size_t o = 0; o < v.size(); o += sb) {
            const uint16_t d[2] = {rnd_half(g), rnd_half(g)};
            std::memcpy(&v[o], d, 4);
        }
    }
    return up(v);
}
struct Data {
    uint8_t *G, *U, *D;
    int8_t* shq;
    __half* shd;
    float *x, *wsel, *shh, *rlog, *h, *hn, *y;
    int* sel;
    unsigned* cnt;   // the new kernels' row counters: zero once, never reset
    unsigned* mb;    // k_moe_x's
    float* hx;       // without a meeting: gate | up's values in two buffers, a launch uses one and clears the other
    unsigned* mf;
};
template <class K>
static void info(const std::string& nm, K kern, int threads) {
    cudaFuncAttributes a;
    int bps = 0;
    CK(cudaFuncGetAttributes(&a, kern));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, threads, 0));
    std::printf("%-32s %3d registers, %5zu bytes of shared memory, %zu of local, %d blocks of %d threads an SM\n", nm.c_str(), a.numRegs, a.sharedSizeBytes,
                a.localSizeBytes, bps, threads);
}
// the stock grids' row groups a token: all of them under 7 tokens, from 7 on what fits at once, rounded up (q4e.cu's gy and dgy); fit: what fits, rounded down
template <class K>
static int groups(K kern, int full, int T, int nsm, bool fit) {
    int bps = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, 256, 0));
    bps = std::max(bps, 1);
    if (fit) return std::min(full, std::max(1, nsm * bps / T));
    return T < 7 ? full : std::min(full, std::max(1, (nsm * bps + T - 1) / T));
}
template <int TG_, int TD>
static void run(Bench& B, const Data& m, const std::vector<int>& picks, const char* pat, bool timed_all, int nsm) {
    constexpr int RPW = TG_ == T_Q5_K ? 1 : 2;   // as q4e.cu launches them
    const size_t grb = 8 * KSB<TG_>::B, geb = grb * FH, drb = KSB<TD>::B, deb = TD == T_Q6_KX ? (size_t) N * 210 : drb * N;
    const int gfull = (NROWS + 8 * RPW - 1) / (8 * RPW), dfull = N / 16;
    const std::string a = std::string("gate|up ") + (TG_ == T_Q4_K ? "Q4_K " : "Q5_K "), b = std::string("down ") + (TD == T_Q6_KX ? "Q6_KX " : "Q5_K ");
    if (timed_all) {
        info(a + "k_w_moe_gu3", k_w_moe_gu3<TG_, RPW>, 256);
        info(a + "k_moe_gu_t", k_moe_gu_t<TG_, true, false, true>, 512);
        info(a + "k_moe_gu_t, no roll", k_moe_gu_t<TG_, true, false, false>, 512);
        info(a + "k_moe_gu_t, I2F", k_moe_gu_t<TG_, true, true, true>, 512);
        info(b + "k_w_moe_down3", k_w_moe_down3<TD, 2, true>, 256);
        info(b + "k_moe_down_t", k_moe_down_t<TD, true, true, false, true>, 512);
        info(b + "k_moe_down_t, no roll", k_moe_down_t<TD, true, true, false, false>, 512);
        info(b + "k_moe_down_t, I2F", k_moe_down_t<TD, true, true, true, true>, 512);
        info(a + "+ " + b + "k_moe_x", k_moe_x<TG_, TD, true, true>, 512);
        info(a + "+ " + b + "k_moe_x, a meeting", k_moe_x<TG_, TD, true, false>, 512);
        info(a + "+ " + b + "k_moe_m", k_moe_m<TG_, TD>, 512);
    }
    to_card(m.sel, picks);
    int turn = 0;
    auto sel = [&] { return (const int*) m.sel + 64 * (turn++ % SETS); };   // the next launch's picks
    auto gu = [&](int T, int g) { k_w_moe_gu3<TG_, RPW><<<dim3(T, g), 256, 0, B.st>>>(m.G, m.U, grb, geb, sel(), m.x, m.h, FH); };
    auto dn = [&](int T, int g) {
        k_w_moe_down3<TD, 2, true><<<dim3(T, g), 256, 0, B.st>>>(m.D, drb, deb, sel(), m.wsel, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1);
    };
    auto dn0 = [&](int T) {
        k_w_moe_down3<TD, 2, false><<<dim3(T, dfull), 256, 0, B.st>>>(m.D, drb, deb, sel(), m.wsel, m.h, m.y, nullptr, nullptr, nullptr, nullptr, 0);
    };
    auto take = [&](float* out, int T, auto f) {   // one launch with the first set of picks: T tokens' values
        CK(cudaMemsetAsync(out, 0xFF, (size_t) TOKS * N * 4, B.st));
        turn = 0;
        f();
        CK(cudaStreamSynchronize(B.st));
        return down((const unsigned*) out, (size_t) T * N);
    };
    static unsigned* acc = up(std::vector<unsigned>((size_t) TOKS * N));
    auto many = [&](float* out, int T, auto f) {   // 20 launches with each set of picks, every launch's values folded into one sum a value (a row taken too early comes once in many launches)
        CK(cudaMemsetAsync(acc, 0, (size_t) T * N * 4, B.st));
        turn = 0;
        for (int i = 0; i < 20 * SETS; ++i) {
            f();
            k_fold<<<56, 256, 0, B.st>>>(acc, (const unsigned*) out, T * N);
        }
        CK(cudaStreamSynchronize(B.st));
        return down(acc, (size_t) T * N);
    };
    const int g8 = groups(k_w_moe_gu3<TG_, RPW>, gfull, TOKS, nsm, false), d8 = groups(k_w_moe_down3<TD, 2, true>, dfull, TOKS, nsm, false);
    const std::vector<unsigned> h8 = take(m.h, TOKS, [&] { gu(TOKS, g8); });        // the stock kernels' values for 8 tokens
    const std::vector<float> hkeep = down((const float*) m.h, (size_t) TOKS * N);   // the down kernels' input
    const std::vector<unsigned> y8 = take(m.y, TOKS, [&] { dn(TOKS, d8); }), z8 = take(m.y, TOKS, [&] { dn0(TOKS); });
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const int gnow = groups(k_w_moe_gu3<TG_, RPW>, gfull, T, nsm, false), gfit = groups(k_w_moe_gu3<TG_, RPW>, gfull, T, nsm, true);
        const int dnow = groups(k_w_moe_down3<TD, 2, true>, dfull, T, nsm, false), dfit = groups(k_w_moe_down3<TD, 2, true>, dfull, T, nsm, true);
        const bool timed = timed_all || T == 3 || T == 5;
        double uq = 0.;   // different experts a window, on average
        for (int s = 0; s < SETS; ++s) uq += (double) std::set<int>(picks.begin() + 64 * s, picks.begin() + 64 * s + 8 * T).size() / SETS;
        const double gmb = 2. * geb * uq * 1e-6, dmb = (deb * uq + (double) N * (FH + 16)) * 1e-6;   // MB of weights a launch
        using Y = std::true_type;
        using X = std::false_type;
        std::vector<unsigned> ref, refm;
        auto one = [&](const std::string& nm, float* out, const std::vector<unsigned>& all, double mb, auto f) {   // mb 0: the bits only
            const std::vector<unsigned> r = take(out, T, f), rm = many(out, T, f);
            if (ref.empty()) ref = r, refm = rm;
            size_t bad = 0, first = 0, badw = 0, badm = 0;
            for (size_t i = 0; i < r.size(); ++i) {
                if (r[i] != ref[i] && !bad++) first = i;
                badw += r[i] != all[i];
                badm += rm[i] != refm[i];
            }
            std::printf("%-6s T %d %-42s", pat, T, nm.c_str());
            if (timed && mb > 0.) {
                float w = 0.f, c = 0.f;
                B.time(f, w, c);
                std::printf(" warm %6.2f cold %6.2f us %4.0f GB/s", w, c, mb * 1e3 / w);
            }
            if (bad) std::printf("  DIFFERENT: %zu of %zu values, the first at token %zu row %zu", bad, r.size(), first / N, first % N);
            else std::printf("  same bits");
            if (badw) std::printf(", %zu values not the 8-token window's", badw);
            if (badm) std::printf(", %zu values WRONG in one of %d launches", badm, 20 * SETS);
            std::printf("\n");
            n_bad += bad + badw + badm;
        };
        one(a + "k_w_moe_gu3 (now)", m.h, h8, gmb, [&] { gu(T, gnow); });
        one(a + "k_w_moe_gu3, what fits", m.h, h8, gmb, [&] { gu(T, gfit); });
        auto gt = [&](auto roll, auto i2) {
            k_moe_gu_t<TG_, true, decltype(i2)::value, decltype(roll)::value><<<nsm, 512, 0, B.st>>>(m.G, m.U, sel(), m.x, m.hn, T, xp_inv(T), m.cnt);
        };
        one(a + "k_moe_gu_t", m.hn, h8, gmb, [&] { gt(Y{}, X{}); });
        one(a + "k_moe_gu_t, next row behind the dots", m.hn, h8, gmb, [&] { gt(X{}, X{}); });
        one(a + "k_moe_gu_t, low nibbles by I2F", m.hn, h8, gmb, [&] { gt(Y{}, Y{}); });
        to_card(m.h, hkeep);
        ref.clear();
        one(b + "k_w_moe_down3 (now)", m.y, y8, dmb, [&] { dn(T, dnow); });
        one(b + "k_w_moe_down3, what fits", m.y, y8, dmb, [&] { dn(T, dfit); });
        auto dt = [&](auto roll, auto i2) {
            k_moe_down_t<TD, true, true, decltype(i2)::value, decltype(roll)::value><<<nsm, 512, 0, B.st>>>(m.D, sel(), m.wsel, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + NEX,
                                                                                                     NEX + 1, T, xp_inv(T), m.cnt);
        };
        one(b + "k_moe_down_t", m.y, y8, dmb, [&] { dt(Y{}, X{}); });
        one(b + "k_moe_down_t, next pair behind the dots", m.y, y8, dmb, [&] { dt(X{}, X{}); });
        one(b + "k_moe_down_t, low nibbles by I2F", m.y, y8, dmb, [&] { dt(Y{}, Y{}); });
        ref.clear();   // without the shared expert (q4e.cu's path with Q4E_OFF=shdown)
        one(b + "k_w_moe_down3, experts alone", m.y, z8, 0., [&] { dn0(T); });
        one(b + "k_moe_down_t, experts alone", m.y, z8, 0.,
            [&] { k_moe_down_t<TD, false><<<nsm, 512, 0, B.st>>>(m.D, sel(), m.wsel, m.h, m.y, nullptr, nullptr, nullptr, nullptr, 0, T, xp_inv(T), m.cnt); });
        ref.clear();   // both steps, the second on what the first one made
        const std::string ab = a + "+ " + b;
        one(ab + "now", m.y, y8, gmb + dmb, [&] {
            const int* s = sel();
            k_w_moe_gu3<TG_, RPW><<<dim3(T, gnow), 256, 0, B.st>>>(m.G, m.U, grb, geb, s, m.x, m.h, FH);
            k_w_moe_down3<TD, 2, true><<<dim3(T, dnow), 256, 0, B.st>>>(m.D, drb, deb, s, m.wsel, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1);
        });
        one(ab + "gu_t, down_t", m.y, y8, gmb + dmb, [&] {
            const int* s = sel();
            k_moe_gu_t<TG_, true, false, false><<<nsm, 512, 0, B.st>>>(m.G, m.U, s, m.x, m.h, T, xp_inv(T), m.cnt);
            k_moe_down_t<TD, true, true, false, false><<<nsm, 512, 0, B.st>>>(m.D, s, m.wsel, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1, T, xp_inv(T), m.cnt);
        });
        one(ab + "k_moe_x, a meeting", m.y, y8, gmb + dmb, [&] {
            k_moe_x<TG_, TD, true, false><<<nsm, 512, 0, B.st>>>(m.G, m.U, m.D, sel(), m.wsel, m.x, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1, T, xp_inv(T), m.cnt, m.mb);
        });
        one(ab + "k_moe_x, no meeting, rolled", m.y, y8, gmb + dmb, [&] {
            k_moe_x<TG_, TD, true, true, true><<<nsm, 512, 0, B.st>>>(m.G, m.U, m.D, sel(), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1, T, xp_inv(T), m.cnt, m.mf);
        });
        one(ab + "k_moe_x, no meeting", m.y, y8, gmb + dmb, [&] {
            k_moe_x<TG_, TD, true, true><<<nsm, 512, 0, B.st>>>(m.G, m.U, m.D, sel(), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1, T, xp_inv(T), m.cnt, m.mf);
        });
        one(ab + "k_moe_m, shared experts read once", m.y, y8, gmb + dmb, [&] {
            k_moe_m<TG_, TD><<<nsm, 512, moem_sm(T), B.st>>>(m.G, m.U, m.D, sel(), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + NEX, NEX + 1, T, xp_inv(T), moem_n0(T), moem_nb0(T, nsm),
                                                            m.cnt, m.mf);
        });
    }
}
int main(int argc, char** argv) {
    Bench B;
    B.init();
    int nsm = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
#ifdef Q4E_HCVT
    std::printf("(stock kernels with E2's decoder)\n");
#else
    std::printf("(stock kernels with the authors' decoder)\n");
#endif
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> hx((size_t) TOKS * N), hw((size_t) TOKS * 8), hs((size_t) TOKS * FH), hr((size_t) TOKS * (NEX + 1));
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = i % 97 == 0 ? (i % 2 ? -0.f : 0.f) : nd(rng) * (i % 31 == 0 ? 40.f : 0.7f);   // some large values, some zeros
    for (int t = 0; t < TOKS; ++t) {
        float s = 0.f;
        for (int k = 0; k < 8; ++k) hw[t * 8 + k] = std::exp(nd(rng)), s += hw[t * 8 + k];
        for (int k = 0; k < 8; ++k) hw[t * 8 + k] /= s;
    }
    for (auto& v : hs) v = nd(rng) * 0.3f;
    for (auto& v : hr) v = nd(rng);
    std::vector<int8_t> hq((size_t) N * FH);
    for (auto& v : hq) v = (int8_t) ((int) (rng() % 256) - 128);
    std::vector<uint16_t> hd((size_t) N * 8);
    for (auto& v : hd) v = rnd_half(rng);
    const std::vector<float> zero((size_t) TOKS * N);
    Data m;
    m.G = m.U = m.D = nullptr;
    m.x = up(hx), m.wsel = up(hw), m.shh = up(hs), m.rlog = up(hr), m.shq = up(hq), m.shd = (__half*) up(hd);
    m.h = up(zero), m.hn = up(zero), m.y = up(zero), m.sel = up(std::vector<int>((size_t) SETS * 64)), m.cnt = up(std::vector<unsigned>(32)), m.mb = up(std::vector<unsigned>(64));
    m.mf = up(std::vector<unsigned>(64)), m.hx = (float*) up(std::vector<unsigned>((size_t) 2 * LEAP_T * N, XNONE));
    const char* nm[3] = {"random", "shared", "near"};
    std::vector<int> pk[3];
    for (int p = 0; p < 3; ++p)
        for (int s = 0; s < SETS; ++s)
            for (int t = 0; t < TOKS; ++t) {
                std::vector<int>& v = pk[p];
                const size_t o = v.size();   // the token's first pick
                for (int k = 0; k < 8; ++k) {
                    int e = (int) (rng() % NEX);
                    if (p == 1 && t && k % 2) e = v[o - 8 + (k + 3) % 8];
                    if (p == 2) e = (8 * (8 * s + t) + (5 * k + 3 * t) % 8) % NEX;
                    while (std::find(v.begin() + o, v.end(), e) != v.end()) e = (int) (rng() % NEX);
                    v.push_back(e);
                }
            }
    auto both = [&](auto gt, auto dt) {
        constexpr int TG_ = decltype(gt)::value, TD = decltype(dt)::value;
        m.G = experts(TG_, FH, (size_t) 8 * KSB<TG_>::B, rng);
        m.U = experts(TG_, FH, (size_t) 8 * KSB<TG_>::B, rng);
        m.D = experts(TD, N, KSB<TD>::B, rng);
        for (int p = 0; p < 3; ++p) {
            bool want = argc < 2;
            for (int i = 1; i < argc; ++i) want |= std::string(argv[i]) == nm[p];
            if (want) run<TG_, TD>(B, m, pk[p], nm[p], p == 0 || argc > 1, nsm);
        }
        CK(cudaFree(m.G));
        CK(cudaFree(m.U));
        CK(cudaFree(m.D));
    };
    both(std::integral_constant<int, T_Q4_K>{}, std::integral_constant<int, T_Q6_KX>{});
    both(std::integral_constant<int, T_Q5_K>{}, std::integral_constant<int, T_Q5_K>{});
    if (n_bad) std::printf("BITS DIFFER: %zu values\n", n_bad);
    else std::printf("ALL BITS THE SAME\n");
    return n_bad ? 1 : 0;
}
