// mb_up.cu (21 Dec 2026): a written token's routed experts (UP + DOWN of 10 picks) on one card: the nibble decodes (DEC 1: two shifts a
// nibble; DEC 2: about one) and the rows a warp; checked bit for bit against DEC 1
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_up bench/mb_up.cu && ./mb_up [REPS]
#include "../src/m5n_kern.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200, NEX = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> he((size_t) NEX * HALF_EXP);
    for (size_t i = 0; i + 4 <= he.size(); i += 4) { uint32_t v = rng(); memcpy(&he[i], &v, 4); }
    for (int x = 0; x < NEX; ++x) {   // the blocks' exponents near 127
        uint8_t* b = &he[(size_t) x * HALF_EXP];
        for (size_t i = 0; i < UP_SC; ++i) b[UP_QS + i] = 118 + b[UP_QS + i] % 6;
        for (size_t i = UP_QS + UP_SC + DN_QS; i < HALF_EXP; ++i) b[i] = 118 + b[i] % 6;
    }
    uint8_t* pool; float *lat, *h, *w, *y, *hr;
    CK(cudaMalloc(&pool, he.size())); CK(cudaMemcpy(pool, he.data(), he.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&lat, LAT * 4)); CK(cudaMalloc(&h, TK * FEC * 4)); CK(cudaMalloc(&hr, TK * FEC * 4)); CK(cudaMalloc(&w, TK * 4)); CK(cudaMalloc(&y, TK * LAT * 4));
    std::vector<float> v(LAT); for (auto& a : v) a = 0.1f * nd(rng); CK(cudaMemcpy(lat, v.data(), LAT * 4, cudaMemcpyHostToDevice));
    std::vector<float> wv(TK, 0.3f); CK(cudaMemcpy(w, wv.data(), TK * 4, cudaMemcpyHostToDevice));
    ExpSet P{};
    P.km = 0;
    for (int k = 0; k < TK; ++k) P.p[k] = pool + (size_t) ((k * 37 + 5) % NEX) * HALF_EXP, P.km |= (unsigned long long) k << (4 * k);
    std::vector<float> ru(TK * FEC), rd(TK * LAT), gu(TK * FEC), gd(TK * LAT);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    auto med = [&](auto f) {
        std::vector<double> t;
        for (int i = 0; i < reps + 5; ++i) {
            CK(cudaStreamSynchronize(s)); const double a = now(); f(); f(); f(); f(); CK(cudaStreamSynchronize(s)); if (i >= 5) t.push_back((now() - a) / 4);
        }
        std::sort(t.begin(), t.end()); return t[t.size() / 2];
    };
    double b0 = 0, b1 = 0;
#define UP(D, R, B) { const double t = med([&] { k_exp_up2<D, R><<<dim3(FEC / (B / 32 * R), TK), B, 0, s>>>(P, lat, h); }); \
        CK(cudaMemcpy(gu.data(), h, gu.size() * 4, cudaMemcpyDeviceToHost)); if (b0 == 0) { b0 = t, ru = gu; CK(cudaMemcpy(hr, h, gu.size() * 4, cudaMemcpyDeviceToDevice)); } \
        printf("up   DEC %d RPW %2d block %3d: %6.1f us (%.2fx) %s\n", D, R, B, t, b0 / t, memcmp(gu.data(), ru.data(), gu.size() * 4) ? "DIFFERENT" : "same bits"); }
#define DN(D, R, B) { const double t = med([&] { k_exp_down2<D, R><<<dim3(LAT / (B / 32 * R), TK), B, 0, s>>>(P, hr, w, y); }); \
        CK(cudaMemcpy(gd.data(), y, gd.size() * 4, cudaMemcpyDeviceToHost)); if (b1 == 0) b1 = t, rd = gd; \
        printf("down DEC %d RPW %2d block %3d: %6.1f us (%.2fx) %s\n", D, R, B, t, b1 / t, memcmp(gd.data(), rd.data(), gd.size() * 4) ? "DIFFERENT" : "same bits"); }
    UP(1, 8, 256) UP(1, 4, 256) UP(2, 8, 256) UP(2, 4, 256) UP(2, 8, 128) UP(2, 4, 128) UP(1, 8, 256)
    DN(1, 8, 256) DN(1, 4, 256) DN(2, 8, 256) DN(2, 4, 256) DN(2, 4, 128) DN(2, 8, 128) DN(2, 2, 256) DN(1, 8, 256)
    return 0;
}
