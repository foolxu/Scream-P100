// mb_dnc.cu (22 Dec 2026): a written token's DOWN products of its 10 experts from weights stored by columns (m5n_kern.cuh: k_exp_dnc):
// only the ~14 % of hidden units that relu^2 leaves above 0 are fetched and multiplied. Checked bit for bit against k_exp_down2 on the
// rows, for several shares of nonzero units, and with the weights in page-locked RAM instead of VRAM (M5N_DN_DIRECT)
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_dnc bench/mb_dnc.cu && ./mb_dnc [REPS]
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
// the column layout of a DOWN half (the same bytes): [2048 columns][768 rows] nibbles (row r: byte r / 2, low nibble even rows),
// then [64 blocks][768 rows] E8M0 bytes
static void to_cols(const uint8_t* qs, const uint8_t* sc, uint8_t* cq, uint8_t* cs) {
    memset(cq, 0, DN_QS);
    for (int r = 0; r < LAT; ++r)
        for (int b = 0; b < DNB; ++b) {
            cs[b * LAT + r] = sc[r * DNB + b];
            const uint8_t* q = qs + ((size_t) r * DNB + b) * 16;
            for (int j = 0; j < 32; ++j) {
                const int n = j < 16 ? q[j] & 15 : q[j - 16] >> 4;
                cq[(size_t) (32 * b + j) * (LAT / 2) + r / 2] |= n << (4 * (r & 1));
            }
        }
}
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200, NEX = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<uint8_t> he((size_t) NEX * HALF_EXP), hc;
    for (size_t i = 0; i + 4 <= he.size(); i += 4) { uint32_t v = rng(); memcpy(&he[i], &v, 4); }
    for (int x = 0; x < NEX; ++x) {
        uint8_t* b = &he[(size_t) x * HALF_EXP];
        for (size_t i = 0; i < UP_SC; ++i) b[UP_QS + i] = 118 + b[UP_QS + i] % 6;
        for (size_t i = UP_QS + UP_SC + DN_QS; i < HALF_EXP; ++i) b[i] = 118 + b[i] % 6;
    }
    hc = he;
    for (int x = 0; x < NEX; ++x) {
        const size_t o = (size_t) x * HALF_EXP + UP_QS + UP_SC;
        to_cols(&he[o], &he[o + DN_QS], &hc[o], &hc[o + DN_QS]);
    }
    uint8_t *hostc, *hostd; CK(cudaHostAlloc(&hostc, hc.size(), cudaHostAllocDefault)); memcpy(hostc, hc.data(), hc.size());
    CK(cudaHostGetDevicePointer((void**) &hostd, hostc, 0));
    uint8_t *pool, *poolc; float *h, *w, *y;
    CK(cudaMalloc(&pool, he.size())); CK(cudaMemcpy(pool, he.data(), he.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&poolc, hc.size())); CK(cudaMemcpy(poolc, hc.data(), hc.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&h, TK * FEC * 4)); CK(cudaMalloc(&w, TK * 4)); CK(cudaMalloc(&y, TK * LAT * 4));
    std::vector<float> v(TK * FEC);
    std::vector<float> wv(TK, 0.3f); CK(cudaMemcpy(w, wv.data(), TK * 4, cudaMemcpyHostToDevice));
    ExpSet P{}, C{}, H{};
    for (int k = 0; k < TK; ++k) {
        P.p[k] = pool + (size_t) ((k * 37 + 5) % NEX) * HALF_EXP, P.km |= (unsigned long long) k << (4 * k);
        C.p[k] = poolc + (size_t) ((k * 37 + 5) % NEX) * HALF_EXP, C.km = P.km;
        H.p[k] = hostd + (size_t) ((k * 37 + 5) % NEX) * HALF_EXP, H.km = P.km;
    }
    std::vector<float> rd(TK * LAT), gd(TK * LAT);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    auto med = [&](auto f) {
        std::vector<double> t;
        for (int i = 0; i < reps + 5; ++i) {
            CK(cudaStreamSynchronize(s)); const double a = now(); f(); f(); f(); f(); CK(cudaStreamSynchronize(s)); if (i >= 5) t.push_back((now() - a) / 4);
        }
        std::sort(t.begin(), t.end()); return t[t.size() / 2];
    };
    double b1 = 0;
    auto rep = [&](const char* n, double t) {
        CK(cudaMemcpy(gd.data(), y, gd.size() * 4, cudaMemcpyDeviceToHost)); if (b1 == 0) b1 = t, rd = gd;
        int bad = 0; for (size_t i = 0; i < gd.size(); ++i) bad += memcmp(&gd[i], &rd[i], 4) != 0;
        printf("%-34s %6.1f us (%.2fx) %s %d\n", n, t, b1 / t, bad ? "DIFFERENT" : "same bits", bad);
        CK(cudaMemset(y, 0, TK * LAT * 4));
    };
    for (const float dens : {0.14f, 0.20f, 0.30f}) {
        for (auto& a : v) { const float z = nd(rng); a = ud(rng) < dens ? z * z * 0.1f : 0.f; }
        CK(cudaMemcpy(h, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        b1 = 0;
        printf("%.0f %% of the hidden units above 0\n", dens * 100);
        rep("  rows, k_exp_down2<2, 4>", med([&] { k_exp_down2<2, 4><<<dim3(LAT / 32, TK), 256, 0, s>>>(P, h, w, y); }));
        rep("  columns, k_exp_dnc", med([&] { k_exp_dnc<<<dim3(LAT / 128, TK), 256, 0, s>>>(C, h, w, y); }));
        ExpSet X = C;
        X.p[3] = H.p[3];
        rep("  columns, one expert in RAM", med([&] { k_exp_dnc<<<dim3(LAT / 128, TK), 256, 0, s>>>(X, h, w, y); }));
    }
    return 0;
}
