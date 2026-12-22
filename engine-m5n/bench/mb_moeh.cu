// mb_moeh.cu (21 Dec 2026): the reading chunk's experts on one P100, k_moe_gemm2 (f32) against k_moe_half (f16 pairs): UP and DOWN
// over NU experts of PICKS picks each with random MXFP4 halves; ms, TFLOPS and how far the outputs are apart
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_moeh bench/mb_moeh.cu && ./mb_moeh [PICKS=40] [NU=512]
#include "../src/m5n_pf.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int PK = argc > 1 ? atoi(argv[1]) : 40, NU = argc > 2 ? atoi(argv[2]) : 512, reps = 8;
    const size_t half = (size_t) UP_QS + UP_SC + DN_QS + DN_SC;
    const int np = NU * PK, T = (np + TK - 1) / TK, NH = 16;   // NH different halves, shared by the experts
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
    std::vector<int> rows((size_t) np), ofs((size_t) NU + 1);
    for (int i = 0; i < np; ++i) rows[(size_t) i] = i;
    std::shuffle(rows.begin(), rows.end(), rng);
    uint8_t* dh;
    float *dlat, *dw, *eh, *ey1, *ey2;
    __half *lat16, *eh16;
    int* drows;
    CK(cudaMalloc(&dh, h.size())); CK(cudaMalloc(&dlat, lat.size() * 4)); CK(cudaMalloc(&dw, w.size() * 4)); CK(cudaMalloc(&drows, rows.size() * 4));
    const size_t ntp = (size_t) T * TK;
    CK(cudaMalloc(&eh, ntp * FEC * 4)); CK(cudaMalloc(&ey1, ntp * LAT * 4)); CK(cudaMalloc(&ey2, ntp * LAT * 4));
    CK(cudaMalloc(&lat16, lat.size() * 2)); CK(cudaMalloc(&eh16, ntp * FEC * 2));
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
    up(dh, h), up(dlat, lat), up(dw, w), up(drows, rows), up(dbase, base), up(dt, tiles);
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
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    CK(cudaMemset(ey1, 0, ntp * LAT * 4)); CK(cudaMemset(ey2, 0, ntp * LAT * 4));
    const double gf = 2.0 * np * LAT * FEC / 1e9;   // each of UP and DOWN
    const float u1 = timeit([&] { k_moe_gemm2<true><<<dim3(nt, FEC / G2N), 256>>>(E, dt, 0, dlat, nullptr, eh); });
    const float d1 = timeit([&] { k_moe_gemm2<false><<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh, dw, ey1); });
    k_rows_f16<<<1024, 256>>>(dlat, LAT, LAT, T, lat16);
    std::vector<float> a(ntp * LAT), b(ntp * LAT);
    CK(cudaMemcpy(a.data(), ey1, a.size() * 4, cudaMemcpyDeviceToHost));
    printf("picks %d x %d experts, %d tiles: f32 UP %.2f ms (%.2f TFLOPS), DOWN %.2f ms (%.2f)\n", PK, NU, nt, u1, gf / u1, d1, gf / d1);
    auto half_run = [&](auto fl) {
        constexpr int FL = decltype(fl)::value;
        const float u2 = timeit([&] { k_moe_half<true, FL><<<dim3(nt, FEC / G2N), 256>>>(E, dt, 0, lat16, nullptr, eh16); });
        const float d2 = timeit([&] { k_moe_half<false, FL><<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh16, dw, ey2); });
        CK(cudaGetLastError());
        CK(cudaMemcpy(b.data(), ey2, b.size() * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0;
        for (size_t i = 0; i < a.size(); ++i) se += (double) (a[i] - b[i]) * (a[i] - b[i]), sr += (double) a[i] * a[i];
        printf("  half2, f32 every %2d blocks: UP %.2f ms (%.2f TFLOPS), DOWN %.2f ms (%.2f); both %.2fx; rms error %.2e of the rms output\n", FL, u2, gf / u2, d2,
               gf / d2, (u1 + d1) / (u2 + d2), std::sqrt(se / sr));
    };
    auto half2_run = [&](auto fl) {
        constexpr int FL = decltype(fl)::value;
        const float u2 = timeit([&] { k_moe_half2<true, FL><<<dim3(nt, FEC / G2N), 128>>>(E, dt, 0, lat16, nullptr, eh16); });
        const float d2 = timeit([&] { k_moe_half2<false, FL><<<dim3(nt, LAT / G2N), 128>>>(E, dt, 0, eh16, dw, ey2); });
        CK(cudaGetLastError());
        CK(cudaMemcpy(b.data(), ey2, b.size() * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0;
        for (size_t i = 0; i < a.size(); ++i) se += (double) (a[i] - b[i]) * (a[i] - b[i]), sr += (double) a[i] * a[i];
        printf("  half2 128 thr, f32 every %2d: UP %.2f ms (%.2f TFLOPS), DOWN %.2f ms (%.2f); both %.2fx; rms error %.2e of the rms output\n", FL, u2, gf / u2, d2,
               gf / d2, (u1 + d1) / (u2 + d2), std::sqrt(se / sr));
    };
    half2_run(std::integral_constant<int, 0>{});
    half2_run(std::integral_constant<int, 16>{});
    half2_run(std::integral_constant<int, 24>{});
    half_run(std::integral_constant<int, 8>{});
    half_run(std::integral_constant<int, 64>{});
    return 0;
}
