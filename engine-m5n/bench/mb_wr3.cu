// mb_wr3.cu (23 Dec 2026): the writing kernels of m5n_wr3.cuh against those whose bits they keep: the GDP core of a token and of windows of
// 2 and 4 tokens, a window's experts (k_exp_up_M / k_exp_dnc_M against k_exp_up_W / k_exp_dnc_W on host-made tiles). us a launch, bits
//   bash bench/build_bench.sh bench/mb_wr3.cu mb_wr3 && ./mb_wr3
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include "../src/m5n_win.cuh"
#include "../src/m5n_wr3.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
struct Out { void* p; size_t n; };
struct Run { std::string name; std::function<void()> f; };
static void race(const char* what, const std::vector<Run>& rs, const std::vector<Out>& outs, const std::function<void()>& reset) {
    printf("%s\n", what);
    std::vector<std::vector<uint8_t>> ref;
    for (size_t r = 0; r < rs.size(); ++r) {
        for (const Out& o : outs) CK(cudaMemset(o.p, 0x55, o.n));
        reset(); rs[r].f(); CK(cudaDeviceSynchronize());
        size_t bad = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            std::vector<uint8_t> h(outs[i].n); CK(cudaMemcpy(h.data(), outs[i].p, outs[i].n, cudaMemcpyDeviceToHost));
            if (r == 0) ref.push_back(h); else for (size_t k = 0; k < h.size(); k += 4) bad += memcmp(&h[k], &ref[i][k], 4) != 0;
        }
        std::vector<float> t;
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int k = 0; k < 60; ++k) {
            CK(cudaEventRecord(a)); for (int j = 0; j < 50; ++j) rs[r].f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms * 1000 / 50);
        }
        std::sort(t.begin(), t.end());
        printf("  %-28s %7.1f us  %s\n", rs[r].name.c_str(), t[t.size() / 2], r == 0 ? "reference" : bad ? (std::to_string(bad) + " words differ").c_str() : "the same bits");
    }
    fflush(stdout);
}
int main() {
    std::mt19937 g(3); std::normal_distribution<float> nd(0.f, 1.f);
    const int T = 4;
    std::vector<float> gc((size_t) T * GCH_C), gy((size_t) T * GROWS_C), dtb(GHC), A(GHC), S0((size_t) GHC * GV * GK);
    for (auto& v : gc) v = nd(g) / 11.3f; for (auto& v : gy) v = nd(g); for (auto& v : dtb) v = -2.f + nd(g); for (auto& v : A) v = -fabsf(nd(g)) * 0.1f - 0.01f;
    for (auto& v : S0) v = nd(g) * 0.1f;
    float *dc = put(gc), *dy = put(gy), *dt = put(dtb), *dA = put(A), *s0 = put(S0), *S = put(S0); const size_t ns = S0.size() * 4;
    float *o, *sv; CK(cudaMalloc(&o, (size_t) T * GZ_C * 4)); CK(cudaMalloc(&sv, T * ns));
    auto reset = [&] { CK(cudaMemcpy(S, s0, ns, cudaMemcpyDeviceToDevice)); };
    const float* ba = dy + GCH_C + GZ_C;
    race("GDP core, a token", {{"k_gdp_core", [=] { k_gdp_core<<<dim3(GHC, 4), 64>>>(S, dc, ba, dt, dA, o); }},
                               {"k_gdp_core4<64>", [=] { k_gdp_core4<64><<<dim3(GHC, 4), 64>>>(S, dc, ba, dt, dA, o); }},
                               {"k_gdp_core4<32>", [=] { k_gdp_core4<32><<<dim3(GHC, 8), 32>>>(S, dc, ba, dt, dA, o); }}}, {{S, ns}, {o, (size_t) GZ_C * 4}}, reset);
    for (const int W : {2, 4}) {
        char w[64]; snprintf(w, sizeof w, "GDP core, a window of %d", W);
        race(w, {{"k_gdp_core_T", [=] { k_gdp_core_T<<<dim3(GHC, 4), 64>>>(S, dc, dy, dt, dA, o, W, sv); }},
                 {"k_gdp_core_T4<64>", [=] { k_gdp_core_T4<64><<<dim3(GHC, 4), 64>>>(S, dc, dy, dt, dA, o, W, sv); }},
                 {"k_gdp_core_T4<32>", [=] { k_gdp_core_T4<32><<<dim3(GHC, 8), 32>>>(S, dc, dy, dt, dA, o, W, sv); }}}, {{S, ns}, {o, (size_t) W * GZ_C * 4}, {sv, W * ns}}, reset);
    }
    {
        std::vector<uint16_t> wr((size_t) NE * N); for (auto& v : wr) { const float x = nd(g) * 0.02f; uint32_t u; memcpy(&u, &x, 4); v = (uint16_t) (u >> 16); }
        std::vector<float> xr((size_t) 4 * N); for (auto& v : xr) v = nd(g);
        uint16_t* dw = put(wr); float *dx = put(xr), *y; CK(cudaMalloc(&y, 4 * NE * 4));
        race("the router's product, a window of 2", {{"k_mv_bf16x4T<2>", [=] { k_mv_bf16x4T<2><<<NE / 8, 256>>>(dw, N, NE, dx, y); }}, {"k_mv_bf16x4sT<2>, 512", [=] { k_mv_bf16x4sT<2><<<NE / 16, 512, 2 * N * 4>>>(dw, N, NE, dx, y); }},
                                                     {"k_mv_bf16x4sT<2>, 256", [=] { k_mv_bf16x4sT<2><<<NE / 8, 256, 2 * N * 4>>>(dw, N, NE, dx, y); }}}, {{y, 2 * NE * 4}}, [] {});
        race("the router's product, a window of 4", {{"k_mv_bf16x4T<4>", [=] { k_mv_bf16x4T<4><<<NE / 8, 256>>>(dw, N, NE, dx, y); }}, {"k_mv_bf16x4sT<4>, 512", [=] { k_mv_bf16x4sT<4><<<NE / 16, 512, 4 * N * 4>>>(dw, N, NE, dx, y); }}}, {{y, 4 * NE * 4}}, [] {});
        race("the router's product, a token", {{"k_mv_bf16x4s<1>", [=] { k_mv_bf16x4s<1><<<NE / 16, 512, N * 4>>>(dw, N, NE, dx, y); }}, {"k_mv_bf16x4sT<1>, 512", [=] { k_mv_bf16x4sT<1><<<NE / 16, 512, N * 4>>>(dw, N, NE, dx, y); }},
                                               {"k_mv_bf16x4sT<1>, 256", [=] { k_mv_bf16x4sT<1><<<NE / 8, 256, N * 4>>>(dw, N, NE, dx, y); }}}, {{y, NE * 4}}, [] {});
    }
    // the experts: 64 halves; hidden units ~14 % on (relu2c of the latent products decides here: the scales are random, so ~half)
    const int NH = 64; std::vector<uint8_t> h(HALF_EXP * NH);
    for (int e = 0; e < NH; ++e) {
        uint8_t* b = h.data() + e * HALF_EXP; for (size_t i = 0; i < HALF_EXP; ++i) b[i] = (uint8_t) g();
        for (size_t i = 0; i < UP_SC; ++i) b[UP_QS + i] = (uint8_t) (118 + g() % 3); for (size_t i = 0; i < DN_SC; ++i) b[UP_QS + UP_SC + DN_QS + i] = (uint8_t) (118 + g() % 3);
    }
    uint8_t* pool = put(h);
    for (const int W : {1, 2, 4}) {
        const int np = W * TK; std::vector<int> sel, slot, miss((size_t) np, 0), perm(NH); for (int i = 0; i < NH; ++i) perm[i] = i;
        for (int t = 0; t < W; ++t) {   // about a third of a token's picks are the token before's
            std::vector<int> p; for (int k = 0; k < 3 && t; ++k) p.push_back(sel[(size_t) (t - 1) * TK + g() % 3 + 3 * k]);
            while ((int) p.size() < TK) { const int e = g() % NH; if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e); }
            sel.insert(sel.end(), p.begin(), p.end());
        }
        for (int s : sel) slot.push_back(s);
        std::vector<float> lat((size_t) W * LAT), ws((size_t) np), eh0((size_t) np * FEC);
        for (auto& v : lat) v = nd(g); for (auto& v : ws) v = 0.3f; for (auto& v : eh0) v = g() % 7 == 0 ? fabsf(nd(g)) : 0.f;
        std::vector<int> ue, rows; std::vector<PfTile> t1, t2; std::vector<const uint8_t*> base;
        for (int i = 0; i < np; ++i) if (std::find(ue.begin(), ue.end(), sel[i]) == ue.end()) ue.push_back(sel[i]);
        for (size_t u = 0; u < ue.size(); ++u) {
            std::vector<int> r; for (int i = 0; i < np; ++i) if (sel[i] == ue[u]) r.push_back(i);
            const int o0 = (int) rows.size(); rows.insert(rows.end(), r.begin(), r.end()); base.push_back(pool + (size_t) ue[u] * HALF_EXP);
            for (int f = 0; f < (int) r.size(); f += 2) if ((int) r.size() - f >= 2) t2.push_back({(int) u, o0 + f, 2, 0}); else t1.push_back({(int) u, o0 + f, 1, 0});
        }
        if (t2.empty()) t2.push_back({0, 0, 0, 0});
        const int n1 = (int) t1.size(), n2 = t2[0].n ? (int) t2.size() : 0;
        int *ds = put(sel), *dl = put(slot), *dm = put(miss), *dr = put(rows); const uint8_t** db = put(base); PfTile *d1 = put(t1), *d2 = put(t2);
        float *la = put(lat), *w = put(ws), *e0 = put(eh0), *eh, *ey; CK(cudaMalloc(&eh, eh0.size() * 4)); CK(cudaMalloc(&ey, (size_t) np * LAT * 4));
        const PfExp E{db, nullptr, dr}; char s[96]; snprintf(s, sizeof s, "UP, a window of %d: %d experts alone, %d pairs", W, n1, n2);
        std::vector<Run> up{{"k_exp_up_W<1>, <2>", [=] { k_exp_up_W<1, 8><<<dim3(n1, FEC / 64), 256>>>(E, d1, la, eh); if (n2) k_exp_up_W<2, 8><<<dim3(n2, FEC / 64), 256>>>(E, d2, la, eh); }},
                            {"k_exp_up_M<8>", [=] { k_exp_up_M<8><<<dim3(FEC / 64, np), 256>>>(ds, dl, dm, np, pool, la, eh); }}, {"k_exp_up_M<4>", [=] { k_exp_up_M<4><<<dim3(FEC / 32, np), 256>>>(ds, dl, dm, np, pool, la, eh); }}};
        race(s, up, {{eh, eh0.size() * 4}}, [] {});
        std::vector<Run> dn{{"k_exp_dnc_W<1>, <2>", [=] { k_exp_dnc_W<1><<<dim3(n1, LAT / 128), 256>>>(E, d1, e0, w, ey); if (n2) k_exp_dnc_W<2><<<dim3(n2, LAT / 128), 256>>>(E, d2, e0, w, ey); }},
                            {"k_exp_dnc_M", [=] { k_exp_dnc_M<<<dim3(LAT / 128, np), 256>>>(ds, dl, dm, np, pool, e0, w, ey); }}};
        race("DOWN, the same picks", dn, {{ey, (size_t) np * LAT * 4}}, [] {});
        for (void* p : {(void*) ds, (void*) dl, (void*) dm, (void*) dr, (void*) db, (void*) d1, (void*) d2, (void*) la, (void*) w, (void*) e0, (void*) eh, (void*) ey}) cudaFree(p);
    }
    return 0;
}
