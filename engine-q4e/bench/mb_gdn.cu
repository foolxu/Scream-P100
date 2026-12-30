// mb_gdn.cu (27 Dec 2026, 404 Engine): the windows' GDN kernel (k_w_gdn, q4e_win.cuh) alone, 200 launches in a CUDA graph on card 0, T = 1..5,
// with and without the draft snapshots, 96 / 128 / 64 rows of the state in registers. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_gdn mb_gdn.cu
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>
#include "q4e_win.cuh"
#if __has_include("q4e_turbo.cuh")
#include "q4e_turbo.cuh"
#define TURBO 1
#endif
using namespace q4e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
template <class F> static float time_graph(cudaStream_t st, F launch, int reps = 200) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < reps; ++i) launch();
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); return 1e3f * ms / reps;
}
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main() {
    CK(cudaSetDevice(0)); cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(5); auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; }; auto vec = [&](size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = rf(a); return v; };
    const int NVH = 16, LDQ = 6176, TM = 5; const size_t NS = (size_t) NVH * 128 * 128;
    const auto hS = vec(NS, 0.1f), hc = vec(3 * 4096, 1.f); float *qk = up(vec((size_t) TM * LDQ, 2.f)), *cw = up(vec(4 * 4096, 0.7f)), *dt = up(vec(NVH, 1.f)), *nw = up(vec(128, 1.f)), *S = up(hS), *cst = up(hc);
    std::vector<float> ha(NVH); for (auto& x : ha) x = -std::fabs(rf(0.01f)); float* sa = up(ha);
    float *snap, *csnap, *o; CK(cudaMalloc(&snap, TM * NS * 4)); CK(cudaMalloc(&csnap, TM * 3 * 4096 * 4)); CK(cudaMalloc(&o, TM * 2048 * 4)); int *on = up(std::vector<int>{1}), *no = up(std::vector<int>{0});
    auto once = [&](auto launch, int T, std::vector<float>& r) {   // outputs, state, conv state and snapshots after one launch from the start state
        CK(cudaMemcpy(S, hS.data(), NS * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(cst, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(snap, 0, TM * NS * 4)); CK(cudaMemset(csnap, 0, TM * 3 * 4096 * 4)); CK(cudaMemset(o, 0, TM * 2048 * 4));
        launch(); CK(cudaStreamSynchronize(st)); r.assign((size_t) TM * 2048 + NS + 3 * 4096 + (size_t) (T - 1) * (NS + 3 * 4096), 0.f); size_t p = 0;
        auto get = [&](const float* d, size_t n) { if (n) CK(cudaMemcpy(r.data() + p, d, n * 4, cudaMemcpyDeviceToHost)); p += n; }; get(o, (size_t) TM * 2048), get(S, NS), get(cst, 3 * 4096), get(snap, (T - 1) * NS), get(csnap, (size_t) (T - 1) * 3 * 4096);
    };
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value; std::vector<float> ref, r;
        auto L = [&](auto rr, int* sn) { constexpr int RR = decltype(rr)::value; k_w_gdn<T, RR><<<16, 128, 0, st>>>(qk, LDQ, cw, cst, csnap, S, dt, sa, nw, o, NVH, 1e-6f, snap, sn); };
        using R96 = std::integral_constant<int, 96>; using R128 = std::integral_constant<int, 128>; using R64 = std::integral_constant<int, 64>;
        once([&] { L(R96{}, on); }, T, ref);
        std::printf("T %d: now (96) %5.1f us, no snapshots %5.1f | 128 in registers %5.1f | 64 %5.1f", T, time_graph(st, [&] { L(R96{}, on); }), time_graph(st, [&] { L(R96{}, no); }), time_graph(st, [&] { L(R128{}, on); }), time_graph(st, [&] { L(R64{}, on); }));
#ifdef TURBO
        auto cand = [&](const char* nm, auto f) { once(f, T, r); double w = 0; for (size_t i = 0; i < r.size(); ++i) w = std::max(w, (double) std::fabs(r[i] - ref[i]) / (std::fabs(ref[i]) + 1e-3)); const bool same = !std::memcmp(r.data(), ref.data(), r.size() * 4); std::printf(" | %s %5.1f %s", nm, time_graph(st, f), same ? "same bits" : ""); if (!same) std::printf("(rel %.1e)", w); };
        turbo_gdn_cands<T>(st, cand, qk, LDQ, cw, cst, csnap, S, dt, sa, nw, o, NVH, 1e-6f, snap, on);
#endif
        std::printf("\n");
    };
    run(std::integral_constant<int, 1>{}); run(std::integral_constant<int, 2>{}); run(std::integral_constant<int, 3>{}); run(std::integral_constant<int, 4>{}); run(std::integral_constant<int, 5>{});
}
