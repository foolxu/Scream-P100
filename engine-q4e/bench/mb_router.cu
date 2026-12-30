// mb_router.cu (27 Dec 2026, 404 Engine): k_router_sh<T, 8, BF16> (windows of 1 to 3 tokens) against k_router_t's variants, warm and cold, on card 0; logits, picks,
// weights and the shared expert's rows compared bit for bit, over random logits and over logits with many equal values (the picks' tie rule).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_router mb_router.cu
#include <algorithm>
#include <string>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "mb_cold.hpp"
using namespace q4e;
int main() {
    Bench B; B.init(); std::mt19937 rng(7); const int NW = 257 * 2048, FH = 256;
    std::normal_distribution<float> nd; std::vector<uint16_t> hb((size_t) NW); for (auto& x : hb) { const float f = 0.02f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    std::vector<uint16_t> hz = hb; for (int r = 64; r < 257; ++r) std::memcpy(&hz[(size_t) r * 2048], &hz[(size_t) (r % 64) * 2048], 4096);   // rows repeated: equal logits
    std::vector<float> hx(8 * 2048); for (auto& x : hx) x = nd(rng); std::vector<int8_t> hq((size_t) 2 * FH * 2048); for (auto& x : hq) x = (int8_t) (rng() % 255 - 127);
    std::vector<uint16_t> hd((size_t) 2 * FH * 64); for (auto& x : hd) x = 0x1400 + rng() % 0x400;
    uint16_t *W[2] = {up(hb), up(hz)}; float* X = up(hx); int8_t* q = up(hq); __half* d = (__half*) up(hd); unsigned* cnt = up(std::vector<unsigned>{0});
    float *Y, *ws, *h; int* sel; CK(cudaMalloc(&Y, 8 * 257 * 4)); CK(cudaMalloc(&ws, 64 * 4)); CK(cudaMalloc(&sel, 64 * 4)); CK(cudaMalloc(&h, 8 * FH * 4));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value; const size_t sm = (size_t) T * (2048 + 256) * 4; const uint16_t* w = W[0]; std::vector<std::vector<unsigned>> ref;
        auto take = [&](auto f) { std::vector<std::vector<unsigned>> r; for (int k = 0; k < 2; ++k) { w = W[k]; CK(cudaMemset(Y, 0, 8 * 257 * 4)); CK(cudaMemset(ws, 0, 256)); CK(cudaMemset(sel, 0, 256)); CK(cudaMemset(h, 0, 8 * FH * 4)); f(); CK(cudaStreamSynchronize(B.st)); r.push_back(down((unsigned*) Y, T * 257)); r.push_back(down((unsigned*) ws, T * 8)); r.push_back(down((unsigned*) sel, T * 8)); r.push_back(down((unsigned*) h, T * FH)); } w = W[0]; return r; };
        auto one = [&](const char* nm, auto f) { auto r = take(f); if (ref.empty()) ref = r; int bad = 0; for (size_t i = 0; i < r.size(); ++i) bad += r[i] != ref[i]; float a, c; B.time(f, a, c); std::printf("T %d %-34s warm %6.2f cold %6.2f us  %s\n", T, nm, a, c, bad ? "DIFFERENT" : "same bits"); };
        one("k_router_sh (now)", [&] { k_router_sh<T, 8, true><<<33 + FH / 8, 256, sm, B.st>>>((const float*) w, X, 2048, Y, 257, 257, cnt, sel, ws, 33, q, d, FH, h); });
        auto cand = [&](const char* nm, auto pick, auto uj) { one(nm, [&] { k_router_t<T, true, decltype(pick)::value, decltype(uj)::value><<<33 + FH / 8, 256, sm, B.st>>>(w, X, Y, cnt, sel, ws, q, d, h); }); };
        using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>; using I4 = std::integral_constant<int, 4>;
        cand("constant strides", std::false_type{}, I4{}); cand("+ picks in a loop", std::true_type{}, I4{}); cand("+ shared rows 2 chunks a turn", std::true_type{}, I2{}); cand("+ shared rows 1 chunk a turn", std::true_type{}, I1{});
        { auto s = down(sel, T * 8); std::printf("     picks"); for (int i = 0; i < 8; ++i) std::printf(" %d", s[i]); std::printf("\n"); }
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{});
}
