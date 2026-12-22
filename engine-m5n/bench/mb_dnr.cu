// mb_dnr.cu (22 Dec 2026): the fast read's experts: UP in tiles of 32 and 64 picks (k_moe_half2, k_moe_up64: the same bits), DOWN by column pairs
// (k_moe_dnh0c) and row pairs (k_moe_dnr), 14.2 % of the hidden units on as in a real prompt; time and error against f32
//   nvcc -O3 -arch=sm_60 -std=c++17 -diag-suppress 177 -o mb_dnr bench/mb_dnr.cu && ./mb_dnr [PICKS EXPERTS]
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
    {   // 14.2 % of the units on, as measured on a real prompt
        std::vector<float> m(ntp * FEC);
        CK(cudaMemcpy(m.data(), eh, m.size() * 4, cudaMemcpyDeviceToHost));
        std::uniform_int_distribution<int> ud(0, 999);
        for (auto& v : m) if (v > 0 && ud(rng) >= 284) v = 0;
        CK(cudaMemcpy(eh, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
        size_t on = 0; for (float v : m) on += v != 0;
        printf("units on: %.1f %%\n", 100.0 * on / m.size());
    }
    const float d1 = timeit([&] { k_moe_gemm2<false><<<dim3(nt, LAT / G2N), 256>>>(E, dt, 0, eh, dw, ey1); });
    k_rows_f16<<<1024, 256>>>(dlat, LAT, LAT, T, lat16);
    std::vector<float> a(ntp * LAT), b(ntp * LAT);
    CK(cudaMemcpy(a.data(), ey1, a.size() * 4, cudaMemcpyDeviceToHost));
    printf("picks %d x %d experts, %d tiles: f32 UP %.2f ms (%.2f TFLOPS), DOWN %.2f ms (%.2f)\n", PK, NU, nt, u1, gf / u1, d1, gf / d1);
    // the same halves with DOWN by columns (M5N_DNCOL): byte c * 384 + r / 2, the low nibble the even row; scales [block][row]
    std::vector<uint8_t> hc = h;
    for (int e = 0; e < NH; ++e) {
        const uint8_t* q = h.data() + e * half + UP_QS + UP_SC;
        uint8_t* o = hc.data() + e * half + UP_QS + UP_SC;
        memset(o, 0, DN_QS + DN_SC);
        for (int r = 0; r < LAT; ++r)
            for (int c = 0; c < FEC; ++c) {
                const int k = c % 32, bl = c / 32;
                const int n = (q[(size_t) r * (FEC / 2) + bl * 16 + k % 16] >> (k < 16 ? 0 : 4)) & 15;
                o[(size_t) c * (LAT / 2) + r / 2] |= (uint8_t) (n << (4 * (r & 1)));
                if (k == 0) o[DN_QS + bl * LAT + r] = q[DN_QS + r * (FEC / 32) + bl];
            }
    }
    uint8_t* dhc;
    CK(cudaMalloc(&dhc, hc.size()));
    CK(cudaMemcpy(dhc, hc.data(), hc.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> bc((size_t) NU);
    for (int u = 0; u < NU; ++u) bc[(size_t) u] = dhc + (size_t) (u % NH) * half;
    const uint8_t** dbc;
    CK(cudaMalloc(&dbc, bc.size() * 8));
    CK(cudaMemcpy(dbc, bc.data(), bc.size() * 8, cudaMemcpyHostToDevice));
    PfExp C{dbc, nullptr, drows};
    std::vector<float> ea(ntp * FEC);
    std::vector<__half> eb(ntp * FEC);
    CK(cudaMemcpy(ea.data(), eh, ea.size() * 4, cudaMemcpyDeviceToHost));
    auto err = [](const std::vector<float>& x, auto get) {
        double se = 0, sr = 0;
        for (size_t i = 0; i < x.size(); ++i) { const double d = (double) x[i] - get(i); se += d * d, sr += (double) x[i] * x[i]; }
        return 100 * std::sqrt(se / sr);
    };
    std::vector<PfTile> wide;
    for (int u = 0; u < NU; ++u)
        for (int o = 0; o < PK; o += G2W) wide.push_back({u, u * PK + o, std::min(G2W, PK - o), 0});
    PfTile* dtw;
    CK(cudaMalloc(&dtw, wide.size() * sizeof(PfTile)));
    CK(cudaMemcpy(dtw, wide.data(), wide.size() * sizeof(PfTile), cudaMemcpyHostToDevice));
    std::vector<__half> ec(ntp * FEC);
    const float n2 = timeit([&] { k_moe_half2<true><<<dim3(nt, FEC / G2N), 128>>>(E, dt, 0, lat16, nullptr, eh16); });
    CK(cudaMemcpy(eb.data(), eh16, eb.size() * 2, cudaMemcpyDeviceToHost));
    const float w2 = timeit([&] { k_moe_up64<<<dim3((unsigned) wide.size(), FEC / G2N), 256>>>(E, dtw, 0, lat16, eh16); });
    CK(cudaMemcpy(ec.data(), eh16, ec.size() * 2, cudaMemcpyDeviceToHost));
    printf("  UP tiles of 32 picks %.2f ms, of 64 %.2f ms, bits %s\n", n2, w2, memcmp(eb.data(), ec.data(), eb.size() * 2) ? "DIFFERENT" : "the same");
#define DNK(L) [&] { k_moe_dnh0c<L><<<dim3(nt, LAT / G2N), 256>>>(C, dt, 0, eh16, dw, ey2); }
    k_rows_f16<<<4096, 256>>>(eh, FEC, FEC, (int) ntp, eh16);
    auto dn = [&](const char* n, auto fd) {
        const float d2 = timeit(fd);
        CK(cudaGetLastError());
        CK(cudaMemcpy(b.data(), ey2, b.size() * 4, cudaMemcpyDeviceToHost));
        printf("  DOWN %-34s %6.2f ms, error %.4f %%\n", n, d2, err(a, [&](size_t i) { return (double) b[i]; }));
        fflush(stdout);
    };
#define DNR(L) [&] { k_moe_dnr<L><<<dim3(nt, LAT / G2N), 256>>>(C, dt, 0, eh16, dw, ey2); }
    dn("column pairs, one chain", DNK(0));
    dn("column pairs, 256 columns", DNK(8));
    dn("row pairs, one chain", DNR(0));
    dn("row pairs, 256 columns", DNR(8));
    dn("row pairs, 512 columns", DNR(16));
    dn("column pairs, one chain", DNK(0));
    return 0;
}
