// mb_moe8.cu (23 Dec 2026): a chunk's expert products on one P100, k_moe's tiles against k_moe8's (small blocks, 8 x 8 sums a lane). PK picks of each of NU
// experts, gate alone (4096 columns) and down (1024). FMT 17 IQ2_XS, 18 IQ3_XXS.
//   nvcc -O3 -std=c++17 -arch=sm_60 -DFMT=17 -Isrc -o mb_moe8 bench/mb_moe8.cu && ./mb_moe8 [PICKS=128] [EXPERTS=96]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
#ifndef FMT
#define FMT (PART ? 18 : 17)
#endif
int main(int argc, char** argv) {
    const int PK = argc > 1 ? atoi(argv[1]) : 128, NU = argc > 2 ? atoi(argv[2]) : 96;
    std::mt19937 rng(5);
    ExpMat M, D;   // gate: 1024 rows of 4096; down: 4096 rows of 1024, the same bytes
    M.sb = N / 256, D.sb = FEC / 256;
    const size_t sbs = (size_t) FEC * M.sb, cw = sbs * 64, aw = sbs * (FMT == 18 ? 32 : 8), hb = (cw + aw + sbs * 2 + 255) / 256 * 256;
    M.code = 0, M.aux = cw, M.d = cw + aw, D.code = 0, D.aux = cw, D.d = cw + aw;
    std::vector<uint8_t> h(hb * NU);
    for (size_t i = 0; i < h.size(); i += 4) *(uint32_t*) &h[i] = rng();
    for (int u = 0; u < NU; ++u) for (size_t i = 0; i < sbs; ++i) *(uint16_t*) &h[u * hb + M.d + 2 * i] = 0x1400 + (rng() & 1023);
    auto up = [&](const void* p, size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice)); return d; };
    const uint8_t* dh = (const uint8_t*) up(h.data(), h.size());
    std::vector<const uint8_t*> bp(NU);
    for (int u = 0; u < NU; ++u) bp[u] = dh + u * hb;
    const uint8_t* const* db = (const uint8_t* const*) up(bp.data(), NU * 8);
    std::vector<uint16_t> tb(8 * 512);
    for (auto& v : tb) v = 0x3c00 + (rng() & 1023);
    std::vector<uint32_t> sn(512, 0u);
    ExpTab X;
    X.iq2 = (decltype(X.iq2)) up(tb.data(), 8192), X.iq3 = (decltype(X.iq3)) up(tb.data(), 2048), X.mx = (decltype(X.mx)) up(tb.data(), 1024), X.sgn = (decltype(X.sgn)) up(sn.data(), 2048);
    const size_t np = (size_t) PK * NU;
    std::vector<uint16_t> x(np * N);
    for (auto& v : x) v = (rng() & 0x83ff) | 0x3000;
    const __half* dx = (const __half*) up(x.data(), x.size() * 2);
    std::vector<float> one(np, 1.f);
    std::vector<int> r(np);
    for (size_t i = 0; i < np; ++i) r[i] = (int) (i * TK);
    const float* fac = (const float*) up(one.data(), np * 4);
    (void) fac;
    const int* rw = (const int*) up(r.data(), np * 4);
    std::vector<float> onek(np * TK, 1.f);
    const float* fk = (const float*) up(onek.data(), np * TK * 4);
    __half *gv, *uv;
    float* dn;
    MoeTile* dt;
    CK(cudaMalloc(&gv, np * FEC * 2)), CK(cudaMalloc(&uv, np * FEC * 2)), CK(cudaMalloc(&dn, np * N * 4)), CK(cudaMalloc(&dt, (np + 1) * sizeof(MoeTile)));
    const double gf = 2.0 * np * N * FEC / 1e9;
    printf("type %d: %d picks x %d experts, %.0f GFLOP\n", FMT, PK, NU, gf);
    std::vector<float> ref[2];
    std::vector<uint16_t> g0(np * FEC);   // down's input
    auto run = [&](const char* name, int down, int tp, int rows, auto fn) {
        std::vector<MoeTile> t;
        for (int u = 0; u < NU; ++u) for (int o = 0; o < PK; o += tp) t.push_back({u, u * PK + o, std::min(tp, PK - o), 0});
        CK(cudaMemcpy(dt, t.data(), t.size() * sizeof(MoeTile), cudaMemcpyHostToDevice));
        if (down) CK(cudaMemcpy(gv, g0.data(), g0.size() * 2, cudaMemcpyHostToDevice));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)), CK(cudaEventCreate(&b));
        float best = 1e9f;
        for (int q = 0; q < 4; ++q) {
            if (down) CK(cudaMemset(dn, 0, np * N * 4)); else CK(cudaMemset(gv, 0, np * FEC * 2));   // (a stale answer must not pass)
            CK(cudaEventRecord(a)), fn(dim3((unsigned) t.size(), (down ? N : FEC) / rows, 1)), CK(cudaEventRecord(b)), CK(cudaEventSynchronize(b)), CK(cudaGetLastError());
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b)), best = std::min(best, ms);
        }
        std::vector<float> g;
        if (down) { g.resize(np * N); CK(cudaMemcpy(g.data(), dn, g.size() * 4, cudaMemcpyDeviceToHost)); }
        else {
            std::vector<uint16_t> v(np * FEC);
            CK(cudaMemcpy(v.data(), gv, v.size() * 2, cudaMemcpyDeviceToHost)), g.resize(v.size());
            for (size_t i = 0; i < v.size(); ++i) { const int e = v[i] >> 10 & 31; const float m = v[i] & 1023; g[i] = (v[i] >> 15 ? -1.f : 1.f) * (e ? std::ldexp(1024.f + m, e - 25) : std::ldexp(m, -24)); }
        }
        if (ref[down].empty()) ref[down] = g;
        double d = 0, m = 0;
        for (size_t i = 0; i < g.size(); ++i) d += (double) (g[i] - ref[down][i]) * (g[i] - ref[down][i]), m += (double) ref[down][i] * ref[down][i];
        printf("%-5s %-48s %8.3f ms %6.2f TFLOPS   diff %.1e\n", down ? "down" : "gate", name, best, gf / best, std::sqrt(d / m)), fflush(stdout);
    };
    std::vector<uint16_t> uu(np * FEC, 0x3c00);
    for (auto& v : g0) v = (rng() & 0x83ff) | 0x3000;
    CK(cudaMemcpy(uv, uu.data(), uu.size() * 2, cudaMemcpyHostToDevice));
#define OLD(MP) \
    run("k_moe, " #MP " picks x 128", 0, MP, 128, [&](dim3 g) { k_moe<FMT, 0, MP><<<g, 4 * MP>>>(dt, 0, db, rw, M, M, X, dx, fk, gv, uv, dn); }); \
    run("k_moe, " #MP " picks x 128", 1, MP, 128, [&](dim3 g) { k_moe<FMT, 1, MP><<<g, 4 * MP>>>(dt, 0, db, rw, D, D, X, dx, fk, gv, uv, dn); });
#define NEW(BT, CS, MB) \
    run("k_moe8, " #BT " picks x 64, step " #CS ", " #MB " blocks an SM", 0, BT, 64, [&](dim3 g) { k_moe8<FMT, 0, BT, CS, MB><<<dim3(g.y, g.x), BT>>>(dt, 0, db, rw, M, M, X, dx, fk, gv, uv, dn); }); \
    run("k_moe8, " #BT " picks x 64, step " #CS ", " #MB " blocks an SM", 1, BT, 64, [&](dim3 g) { k_moe8<FMT, 1, BT, CS, MB><<<dim3(g.y, g.x), BT>>>(dt, 0, db, rw, D, D, X, dx, fk, gv, uv, dn); });
    OLD(64)
    NEW(128, 32, 1)
    NEW(128, 32, 3)
    NEW(128, 32, 4)
    NEW(64, 16, 1)
    NEW(64, 16, 6)
    NEW(64, 16, 8)
    NEW(64, 32, 6)
    NEW(32, 16, 12)
    NEW(32, 16, 8)
}
