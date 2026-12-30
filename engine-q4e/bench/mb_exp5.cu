// mb_exp5.cu (28 Dec 2026, 404 Engine): the experts' launch: the stock pair, k_moe_x, and what is tried in its place; -DQ4E_STAMP: their time lines (gate | up: 0 entry, 1 first row asked for,
// 2 x staged, 3 first row done, 4 no row left; down: 5 first pair asked for, 6 h has come, 7 h staged, 8 first pair done, 9 end). Picks: 16 sets in turn. T_ONLY: one window size
#include "mb_chain_fw.hpp"
#include "q4e_moe_z.cuh"
#include "mb_exp_data.hpp"
template <int TG_, int TD, int T> static void run(Bench& B, const Exp& m) {
    show("k_moe_x", T, k_moe_x<TG_, TD, true, true>, 512, 0); show("k_moe_y", T, k_moe_y<TG_, TD>, 512, 0);
    const MoezPlan pn = moez_plan(T, 56); constexpr int ONE = T <= 4 ? T : (T + 1) / 2; show("k_moe_z", T, k_moe_z<TG_, TD, ONE>, 17 * 32, moez_sm(pn)); show("k_moe_z 19", T, k_moe_z<TG_, TD, ONE, 19>, 20 * 32, moez_sm(pn));
    Cmp C{B, T, {}}; const size_t grb = 8 * KSB<TG_>::B, geb = grb * 256, drb = KSB<TD>::B, deb = TD == T_Q6_KX ? (size_t) N * 210 : drb * N; constexpr int RPW = TG_ == T_Q5_K ? 1 : 2;
    const std::string nm = TG_ == T_Q4_K ? "Q4_K Q6_KX " : "Q5_K Q5_K "; auto reset = [&] { CK(cudaMemset(m.y, 0, (size_t) 8 * N * 4)); };
    auto outs = [&] { std::vector<unsigned> o; put_bits(o, m.y, (size_t) T * N); return o; }; C.watch = {{m.y, (size_t) T * N}}; const int full = (2048 + 8 * RPW - 1) / (8 * RPW);
    auto groups = [&](auto k, int f) { const int b = fit(k, 256, 0); return T < 7 ? f : std::min(f, std::max(1, (56 * b + T - 1) / T)); };
    const int g = groups(k_w_moe_gu3<TG_, RPW>, full), d = groups(k_w_moe_down3<TD, 2, true>, N / 16);
    C.one((nm + "stock").c_str(), reset, [&, i = 0]() mutable { const int* s = m.sel + 64 * (i++ % 16); k_w_moe_gu3<TG_, RPW><<<dim3(T, g), 256, 0, B.st>>>(m.G, m.U, grb, geb, s, m.x, m.h, 256);
        k_w_moe_down3<TD, 2, true><<<dim3(T, d), 256, 0, B.st>>>(m.D, drb, deb, s, m.wsel, m.h, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257); }, outs, 16);
    C.one((nm + "k_moe_x").c_str(), reset, [&, i = 0]() mutable { k_moe_x<TG_, TD, true, true><<<56, 512, 0, B.st>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, xp_inv(T), m.cnt, m.mf); }, outs, 16);
    C.one((nm + "k_moe_y").c_str(), reset, [&, i = 0]() mutable { k_moe_y<TG_, TD><<<56, 512, 0, B.st>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, xp_inv(T), 0u, m.mf); }, outs, 16);
    C.one((nm + "k_moe_z").c_str(), reset, [&, i = 0]() mutable { k_moe_z<TG_, TD, ONE><<<56, 17 * 32, moez_sm(pn), B.st>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, pn, 0u, m.mf); }, outs, 16);
    auto more = [&](auto rw) { constexpr int RW = decltype(rw)::value; C.one((nm + "k_moe_z " + std::to_string(RW)).c_str(), reset, [&, i = 0]() mutable { k_moe_z<TG_, TD, ONE, RW><<<56, (RW + 1) * 32, moez_sm(pn), B.st>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, pn, 0u, m.mf); }, outs, 16); };
    more(std::integral_constant<int, 18>{}); more(std::integral_constant<int, 19>{});
}
int main() {
    Bench B; B.init(); Exp m = exp_data();
    auto all = [&](auto f) {
#ifdef T_ONLY
        f(std::integral_constant<int, T_ONLY>{});
#else
        f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{}); f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{}); f(std::integral_constant<int, 6>{}); f(std::integral_constant<int, 8>{});
#endif
    };
    m.weights<T_Q4_K, T_Q6_KX>(); all([&](auto t) { run<T_Q4_K, T_Q6_KX, decltype(t)::value>(B, m); });
    m.weights<T_Q5_K, T_Q5_K>(); all([&](auto t) { run<T_Q5_K, T_Q5_K, decltype(t)::value>(B, m); });
}
