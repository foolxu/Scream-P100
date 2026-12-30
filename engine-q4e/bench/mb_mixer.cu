// mb_mixer.cu (27 Dec 2026, 404 Engine): k_hcB<T, 16> (the second half of a hyper-connection mixer) against k_hcB_t's variants, warm and cold (mb_cold.hpp), on
// card 0; the mixed input and li's inject compared bit for bit. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_mixer mb_mixer.cu
#include <algorithm>
#include <string>
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "mb_cold.hpp"
using namespace q4e;
int main() {
    Bench B; B.init(); std::mt19937 rng(11); std::normal_distribution<float> nd; auto vec = [&](size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = a * nd(rng); return v; };
    float *res = up(vec((size_t) 8 * D, 1.f)), *w = up(vec(D, 1.f)), *lip = up(vec((size_t) 4 * TMAX * (LR + HC), 0.7f)); auto hs = vec(8 * 32, 30.f); for (auto& x : hs) x = 200.f + x * x; float* sqp = up(hs);
    std::vector<int8_t> hq((size_t) D * LR); for (auto& x : hq) x = (int8_t) (rng() % 255 - 127); std::vector<uint16_t> hd((size_t) D * LR / 32); for (auto& x : hd) x = 0x1000 + rng() % 0x400;
    int8_t* q = up(hq); __half* d = (__half*) up(hd); float *li, *mx; CK(cudaMalloc(&li, TMAX * (LR + HC) * 4)); CK(cudaMalloc(&mx, 8 * N * 4));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value; std::vector<unsigned> ref;
        auto one = [&](const char* nm, auto f) {
            CK(cudaMemset(li, 0, TMAX * (LR + HC) * 4)); CK(cudaMemset(mx, 0, 8 * N * 4)); f(); CK(cudaStreamSynchronize(B.st)); auto r = down((unsigned*) mx, T * N), r2 = down((unsigned*) li, TMAX * (LR + HC)); r.insert(r.end(), r2.begin(), r2.end());
            if (ref.empty()) ref = r; size_t bad = 0; for (size_t i = 0; i < r.size(); ++i) bad += r[i] != ref[i]; float a, c; B.time(f, a, c); std::printf("T %d %-26s warm %6.2f cold %6.2f us  %s", T, nm, a, c, bad ? "DIFFERENT" : "same bits"); if (bad) std::printf(" (%zu of %zu)", bad, r.size()); std::printf("\n"); };
        one("k_hcB (now)", [&] { k_hcB<T, 16><<<N / 16, 128, 0, B.st>>>(res, w, sqp, 1e-6f, lip, li, q, d, mx); });
        auto cand = [&](const char* nm, auto uj) { one(nm, [&] { k_hcB_t<T, decltype(uj)::value><<<N / 16, 128, 0, B.st>>>(res, w, sqp, 1e-6f, lip, li, q, d, mx); }); };
        cand("new, 4 streams straight", std::integral_constant<int, 4>{}); cand("new, 2 a turn", std::integral_constant<int, 2>{}); cand("new, 1 a turn", std::integral_constant<int, 1>{});
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 4>{}); run(std::integral_constant<int, 5>{});
}
