// mb_hc.cu (22 Dec 2026): the small kernels between two sublayers (the cards' join, the streams' 24 mixes, their reading) are one block
// each and wait for memory; the same work as one kernel over many blocks that add up their parts through the card's memory.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_hc bench/mb_hc.cu && ./mb_hc
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
int main() {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    const int TT = 4, M = HC * N;
    std::vector<float> W((size_t) NMIX * M), Wt(W.size()), st((size_t) TT * M), p0((size_t) TT * N), p1(p0.size()), hw(TT * 20, 0.25f), base(NMIX, 0.1f), sc(3, 1.f), nw(N), rs(TT, 0.02f);
    for (auto& v : W) v = nd(rng) * 0.01f;
    for (int r = 0; r < NMIX; ++r) for (int c = 0; c < M; ++c) Wt[(size_t) (c >> 5) * 768 + (r >> 2) * 128 + (c & 31) * 4 + (r & 3)] = W[(size_t) r * M + c];
    for (auto& v : st) v = nd(rng);
    for (auto& v : p0) v = nd(rng);
    for (auto& v : p1) v = nd(rng);
    for (auto& v : nw) v = 1.f + 0.1f * nd(rng);
    auto up = [&](const std::vector<float>& h) { float* p; CK(cudaMalloc(&p, h.size() * 4)); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
    float *dW = up(W), *dWt = up(Wt), *dst = up(st), *d0 = up(p0), *d1 = up(p1), *dhw = up(hw), *db = up(base), *ds = up(sc), *dn = up(nw), *drs = up(rs);
    std::vector<float> zero((size_t) TT * M);
    float *mix = up(zero), *x = up(zero), *xs = up(zero);
    __half* xh = (__half*) up(zero);
    unsigned long long* g;
    CK(cudaMalloc(&g, (size_t) HcG * 8 * TT)), CK(cudaMemset(g, 0, (size_t) HcG * 8 * TT));
    unsigned tag = 0;
    const float eps = 1e-6f, heps = 1e-4f;
    std::vector<std::vector<float>> want(3);
    auto run = [&](const char* n, int T, auto f, int mode) {
        CK(cudaMemcpy(dst, st.data(), st.size() * 4, cudaMemcpyHostToDevice)), CK(cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice));
        f();
        std::vector<float> a((size_t) T * M), b((size_t) T * N), c((size_t) T * NMIX);
        CK(cudaMemcpy(a.data(), dst, a.size() * 4, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(b.data(), x, b.size() * 4, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(c.data(), mix, c.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaGetLastError());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)), CK(cudaEventCreate(&e1));
        float best = 1e9f;
        for (int k = 0; k < 5; ++k) {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 100; ++i) f();
            CK(cudaEventRecord(e1)), CK(cudaEventSynchronize(e1)), CK(cudaGetLastError());
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1)), best = std::min(best, ms);
        }
        if (!mode) want = {a, b, c};
        double d[3] = {};
        if (mode == 1) for (int k = 0; k < 3; ++k) { const auto& v = k == 0 ? a : k == 1 ? b : c; double q = 0; for (size_t i = 0; i < v.size(); ++i) d[k] += pow(v[i] - want[k][i], 2), q += pow(want[k][i], 2); d[k] = sqrt(d[k] / q); }
        printf("T %d  %-44s %6.1f us", T, n, best * 10);
        if (mode == 1) printf("   off by: streams %.1e, x %.1e, mixes %.1e", d[0], d[1], d[2]);
        printf("\n");
    };
    for (int T = 1; T <= 4; ++T) {
        const cudaStream_t s = nullptr;
        run("join", T, [&] { k_join<<<T, 1024, 0, s>>>(d0, d1, dst, dhw, drs, eps); }, 2);
        run("mixes", T, [&] { k_mvf<1024><<<dim3(NMIX, T), 1024, 0, s>>>(dW, M, dst, M, mix, NMIX); }, 2);
        run("read", T, [&] { k_hc_read<<<T, 1024, 0, s>>>(dst, mix, drs, db, ds, dn, x, xh, xs, dhw, eps, heps, 0); }, 2);
        run("join, mixes, read: three kernels", T, [&] {
            k_join<<<T, 1024, 0, s>>>(d0, d1, dst, dhw, drs, eps);
            k_mvf<1024><<<dim3(NMIX, T), 1024, 0, s>>>(dW, M, dst, M, mix, NMIX);
            k_hc_read<<<T, 1024, 0, s>>>(dst, mix, drs, db, ds, dn, x, xh, xs, dhw, eps, heps, 0); }, 0);
        auto step = [&](auto pb, auto nt, const char* n, int join) {
            constexpr int PB = decltype(pb)::value, NT = decltype(nt)::value;
            run(n, T, [&] { ++tag; k_hc_step<PB, NT><<<dim3(PB, T), NT, 0, s>>>(HcIn{join ? d0 : nullptr, d1, nullptr, 0, 0}, dst, dhw, drs, dWt, db, ds, dn, mix, x, xh, xs, eps, heps, g, tag, nullptr, 0); }, join ? 1 : 2);
        };
        using std::integral_constant;
        step(integral_constant<int, 32>(), integral_constant<int, 256>(), "one kernel, 32 blocks of 256", 1);
        step(integral_constant<int, 32>(), integral_constant<int, 512>(), "one kernel, 32 blocks of 512", 1);
        step(integral_constant<int, 16>(), integral_constant<int, 256>(), "one kernel, 16 blocks of 256", 1);
        step(integral_constant<int, 16>(), integral_constant<int, 512>(), "one kernel, 16 blocks of 512", 1);
        step(integral_constant<int, 16>(), integral_constant<int, 1024>(), "one kernel, 16 blocks of 1024", 1);
        step(integral_constant<int, 8>(), integral_constant<int, 512>(), "one kernel, 8 blocks of 512", 1);
        step(integral_constant<int, 8>(), integral_constant<int, 1024>(), "one kernel, 8 blocks of 1024", 1);
        step(integral_constant<int, 4>(), integral_constant<int, 1024>(), "one kernel, 4 blocks of 1024", 1);
    }
}
