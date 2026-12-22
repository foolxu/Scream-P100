// mb_dn0.cu (22 Dec 2026): the reading chunk's DOWN experts on one P100 with relu^2's zeros as often as the model has them (14 % of the hidden
// units on): k_moe_dn0 (FP32) and k_moe_dnh0 (half2) leave them out; ms against the full products and whether the bits are the same.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_dn0 bench/mb_dn0.cu && ./mb_dn0 [PICKS=40] [NU=512]
#include "../src/m5n_pf.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int PK = argc > 1 ? atoi(argv[1]) : 40, NU = argc > 2 ? atoi(argv[2]) : 512, reps = 6;
    const size_t half = (size_t) UP_QS + UP_SC + DN_QS + DN_SC;
    const int np = NU * PK, T = (np + TK - 1) / TK, NH = 16;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> h(half * NH);
    for (int e = 0; e < NH; ++e) {
        uint8_t* b = h.data() + e * half;
        for (size_t i = 0; i < half; ++i) b[i] = (uint8_t) rng();
        for (int i = 0; i < UP_SC; ++i) b[UP_QS + i] = (uint8_t) (128 - 9 + (int) (rng() % 2));
        for (int i = 0; i < DN_SC; ++i) b[UP_QS + UP_SC + DN_QS + i] = (uint8_t) (128 - 9 + (int) (rng() % 2));
    }
    std::vector<float> lat((size_t) T * LAT), w((size_t) T * TK);
    for (auto& v : lat) v = nd(rng);
    for (auto& v : w) v = 0.1f + 0.02f * nd(rng);
    const size_t ntp = (size_t) T * TK;
    std::vector<int> rows((size_t) np);
    for (int i = 0; i < np; ++i) rows[(size_t) i] = i;
    std::shuffle(rows.begin(), rows.end(), rng);
    // hidden rows: unit k of expert u is on with probability ~ Beta(0.213, 1.287): 14 % on, 30 % where any of 4 picks is
    std::vector<float> hh(ntp * FEC, 0.f);
    std::vector<__half> hh16(ntp * FEC, __float2half(0.f));
    std::gamma_distribution<float> ga(0.213f, 1.f), gb(1.287f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    size_t on = 0, any = 0, na = 0;
    for (int u = 0; u < NU; ++u)
        for (int k = 0; k < FEC; ++k) {
            const float x = ga(rng), p = x / (x + gb(rng) + 1e-30f);
            for (int i = 0; i < PK; i += 4) {
                bool a = false;
                for (int j = i; j < std::min(PK, i + 4); ++j)
                    if (ud(rng) < p) {
                        const float v = nd(rng), y = __half2float(__float2half(v * v + 1e-4f));
                        hh[(size_t) rows[(size_t) (u * PK + j)] * FEC + k] = y, hh16[(size_t) rows[(size_t) (u * PK + j)] * FEC + k] = __float2half(y), ++on, a = true;
                    }
                any += a, ++na;
            }
        }
    printf("picks %d x %d experts: hidden units on %.3f, any of 4 %.3f\n", PK, NU, (double) on / ((double) np * FEC), (double) any / na);
    uint8_t* dh;
    float *dlat, *dw, *eh, *ehu, *ey1, *ey2;
    __half *lat16, *eh16, *eu1, *eu2;
    int* drows;
    CK(cudaMalloc(&dh, h.size())); CK(cudaMalloc(&dlat, lat.size() * 4)); CK(cudaMalloc(&dw, w.size() * 4)); CK(cudaMalloc(&drows, rows.size() * 4));
    CK(cudaMalloc(&eh, ntp * FEC * 4)); CK(cudaMalloc(&ehu, ntp * FEC * 4)); CK(cudaMalloc(&ey1, ntp * LAT * 4)); CK(cudaMalloc(&ey2, ntp * LAT * 4));
    CK(cudaMalloc(&lat16, lat.size() * 2)); CK(cudaMalloc(&eh16, ntp * FEC * 2)); CK(cudaMalloc(&eu1, ntp * FEC * 2)); CK(cudaMalloc(&eu2, ntp * FEC * 2));
    std::vector<const uint8_t*> base((size_t) NU);
    std::vector<PfTile> tiles;
    for (int u = 0; u < NU; ++u) {
        base[(size_t) u] = dh + (size_t) (u % NH) * half;
        for (int o = 0; o < PK; o += G2M) tiles.push_back({u, u * PK + o, std::min(G2M, PK - o), 0});
    }
    const uint8_t** dbase;
    PfTile* dt;
    CK(cudaMalloc(&dbase, base.size() * 8)); CK(cudaMalloc(&dt, tiles.size() * sizeof(PfTile)));
    auto up = [](void* d, const auto& v) { CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice)); };
    up(dh, h), up(dlat, lat), up(dw, w), up(drows, rows), up(dbase, base), up(dt, tiles), up(eh, hh), up(eh16, hh16);
    PfExp E{dbase, nullptr, drows};
    const int nt = (int) tiles.size();
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto fn) {
        fn();
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) fn();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    auto same = [&](const void* a, const void* b, size_t n) {
        std::vector<uint8_t> x(n), y(n);
        CK(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
        return memcmp(x.data(), y.data(), n) == 0 ? "same bits" : "DIFFERENT";
    };
    CK(cudaMemset(ey1, 0, ntp * LAT * 4)); CK(cudaMemset(ey2, 0, ntp * LAT * 4));
    const float u1 = timeit([&] { k_moe_gemm2<true><<<dim3(nt, FEC / G2N), 256>>>(E, dt, 0, dlat, nullptr, ehu); });
    const float d1 = timeit([&] { k_moe_gemm2<false><<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh, dw, ey1); });
    printf("%d tiles; f32: UP %.2f ms, DOWN %.2f ms\n", nt, u1, d1);
    float d = timeit([&] { k_moe_dn0<<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh, dw, ey2); });
    printf("  DOWN without the zeros %.2f ms (%.2fx) %s\n", d, d1 / d, same(ey1, ey2, ntp * LAT * 4));
    k_rows_f16<<<1024, 256>>>(dlat, LAT, LAT, T, lat16);
    const float u2 = timeit([&] { k_moe_half2<true><<<dim3(nt, FEC / G2N), 128>>>(E, dt, 0, lat16, nullptr, eu1); });
    const float d2 = timeit([&] { k_moe_half2<false><<<dim3(nt, LAT / G2N), 128>>>(E, dt, 0, eh16, dw, ey1); });
    printf("f16 pairs: UP %.2f ms, DOWN %.2f ms\n", u2, d2);
    d = timeit([&] { k_moe_dnh0<<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh16, dw, ey2); });
    printf("  DOWN without the zeros %.2f ms (%.2fx) %s\n", d, d2 / d, same(ey1, ey2, ntp * LAT * 4));
    return 0;
}
