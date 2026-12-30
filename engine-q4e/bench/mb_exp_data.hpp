// mb_exp_data.hpp (28 Dec 2026, 404 Engine): random experts, picks and inputs for the benches of the experts' launch (mb_experts.cu's, without its patterns)
#pragma once
#include "mb_picks.hpp"
static uint16_t rnd_half(std::mt19937& g) { return (uint16_t) (((g() & 1) << 15) | ((3 + g() % 5) << 10) | (g() & 1023)); }   // 2^-12 .. 2^-7, both signs
static uint8_t* experts(int type, size_t rows, size_t row_bytes, std::mt19937& g) {   // 256 experts: superblocks with d and dmin in front (Q4_K, Q5_K), or Q6_KX's down experts: N rows of 208 bytes, then their N d
    const size_t sb = type == T_Q4_K ? 144 : 176, eb = type == T_Q6_KX ? (size_t) N * 210 : rows * row_bytes; std::vector<uint8_t> v(eb * 256);
    for (size_t i = 0; i + 4 <= v.size(); i += 4) { const uint32_t u = (uint32_t) g(); std::memcpy(&v[i], &u, 4); }
    if (type == T_Q6_KX) { for (size_t e = 0; e < 256; ++e) for (size_t r = 0; r < (size_t) N; ++r) { const uint16_t d = rnd_half(g); std::memcpy(&v[e * eb + (size_t) N * Q6X_SB + 2 * r], &d, 2); } }
    else for (size_t o = 0; o < v.size(); o += sb) { const uint16_t d[2] = {rnd_half(g), rnd_half(g)}; std::memcpy(&v[o], d, 4); }
    return up(v);
}
struct Exp {
    uint8_t *G = nullptr, *U = nullptr, *D = nullptr; int8_t* shq; __half* shd; float *x, *wsel, *shh, *rlog, *h, *y, *hx; int* sel; unsigned *cnt, *mf; std::mt19937 g{5};
    template <int TG_, int TD> void weights() { if (G) { CK(cudaFree(G)); CK(cudaFree(U)); CK(cudaFree(D)); } G = experts(TG_, 256, (size_t) 8 * KSB<TG_>::B, g), U = experts(TG_, 256, (size_t) 8 * KSB<TG_>::B, g), D = experts(TD, N, KSB<TD>::B, g); }
};
static Exp exp_data() {
    Exp m; std::normal_distribution<float> nd; auto& g = m.g; std::vector<float> hx((size_t) 8 * N), hw(64), hs(8 * 256), hr(8 * 257);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = i % 97 == 0 ? (i % 2 ? -0.f : 0.f) : nd(g) * (i % 31 == 0 ? 40.f : 0.7f);
    for (int t = 0; t < 8; ++t) { float s = 0.f; for (int k = 0; k < 8; ++k) hw[t * 8 + k] = std::exp(nd(g)), s += hw[t * 8 + k]; for (int k = 0; k < 8; ++k) hw[t * 8 + k] /= s; }
    for (auto& v : hs) v = nd(g) * 0.3f; for (auto& v : hr) v = nd(g); std::vector<int8_t> hq((size_t) N * 256); for (auto& v : hq) v = (int8_t) ((int) (g() % 256) - 128); std::vector<uint16_t> hd((size_t) N * 8); for (auto& v : hd) v = rnd_half(g);
    std::vector<int> pk; for (int s = 0; s < 16; ++s) for (int t = 0; t < 8; ++t) { const size_t o = pk.size(); for (int k = 0; k < 8; ++k) { int e = (int) (g() % 256); while (std::find(pk.begin() + o, pk.end(), e) != pk.end()) e = (int) (g() % 256); pk.push_back(e); } }
    m.x = up(hx), m.wsel = up(hw), m.shh = up(hs), m.rlog = up(hr), m.shq = up(hq), m.shd = (__half*) up(hd); m.h = dz<float>((size_t) 8 * N), m.y = dz<float>((size_t) 8 * N), m.sel = up(std::getenv("RANDOM_PICKS") ? pk : std::vector<int>(real_picks, real_picks + 16 * 64)), m.cnt = dz<unsigned>(32), m.mf = dz<unsigned>(64), m.hx = dz<float>((size_t) 2 * LEAP_T * N, 0xFF);
    return m;
}
