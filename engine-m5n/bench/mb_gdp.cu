// mb_gdp.cu (21 Dec 2026): a chunk's GDP core on one P100: k_gdp_core_T2 (the exact reader's) against k_gdp_core_T3 (fast reading: the
// same f32 sums in another order); ms a chunk of T tokens and how far the outputs and the state are apart
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_gdp bench/mb_gdp.cu && ./mb_gdp [T=2048]
#include "../src/m5n_pf.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 2048, reps = 5;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> gc((size_t) T * GCH_C), gy((size_t) T * GROWS_C), dtb(GHC), A(GHC);
    for (auto& v : gc) v = nd(rng) / 11.3f;   // rows of 128 with norm ~1
    for (auto& v : gy) v = nd(rng);
    for (auto& v : dtb) v = -2.f + nd(rng);
    for (auto& v : A) v = -std::fabs(nd(rng)) * 0.1f - 0.01f;
    float *dgc, *dgy, *ddt, *dA, *S1, *S2, *o1, *o2;
    const size_t ns = (size_t) GHC * GV * GK, no = (size_t) T * GZ_C;
    CK(cudaMalloc(&dgc, gc.size() * 4)); CK(cudaMalloc(&dgy, gy.size() * 4)); CK(cudaMalloc(&ddt, GHC * 4)); CK(cudaMalloc(&dA, GHC * 4));
    CK(cudaMalloc(&S1, ns * 4)); CK(cudaMalloc(&S2, ns * 4)); CK(cudaMalloc(&o1, no * 4)); CK(cudaMalloc(&o2, no * 4));
    CK(cudaMemcpy(dgc, gc.data(), gc.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dgy, gy.data(), gy.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddt, dtb.data(), GHC * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dA, A.data(), GHC * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto fn) {
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    CK(cudaMemset(S1, 0, ns * 4)); CK(cudaMemset(S2, 0, ns * 4));
    const float a = timeit([&] { k_gdp_core_T2<<<dim3(GHC, 4), 64>>>(S1, dgc, dgy, ddt, dA, o1, T); });
    const float b = timeit([&] { k_gdp_core_T3<<<dim3(GHC, 4), 128>>>(S2, dgc, dgy, ddt, dA, o2, T); });
    CK(cudaGetLastError());
    std::vector<float> x(no), y(no), u(ns), v(ns);
    CK(cudaMemcpy(x.data(), o1, no * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), o2, no * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(u.data(), S1, ns * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), S2, ns * 4, cudaMemcpyDeviceToHost));
    auto rel = [](const std::vector<float>& p, const std::vector<float>& q) {
        double se = 0, sr = 0;
        for (size_t i = 0; i < p.size(); ++i) se += (double) (p[i] - q[i]) * (p[i] - q[i]), sr += (double) p[i] * p[i];
        return std::sqrt(se / sr);
    };
    printf("T %d: k_gdp_core_T2 %.2f ms, T3 %.2f ms a chunk; rms error outputs %.1e, state %.1e\n", T, a, b, rel(x, y), rel(u, v));
    return 0;
}
