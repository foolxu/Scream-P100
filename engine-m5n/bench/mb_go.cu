// mb_go.cu (30 Dec 2026): a GDP block's recurrence with its output product: two launches (k_gdp_step, k_gwo_n) against one (k_gdp_go), 24 blocks' weights and states one behind the other
// in a graph, as in a window; the outputs, the states and the saved states bit by bit. mb_go [T]
#include "../src/m5n_wr4.cuh"
#include "../src/m5n_chain.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
static cudaStream_t S0;
constexpr int NBK = 24;
constexpr size_t NS = (size_t) GHC * GV * GK, NCV = (size_t) GCH_C * 3, NQ = (size_t) N * GZ_C;
struct D { float *S, *cst, *go, *gow, *cs, *ss, *cn, *y, *S0, *cst0; const int8_t* Q; const uint16_t* Qs; const float *gy, *w, *dtb, *A, *nw; } d;
static const float eps = 1e-5f;
static std::vector<float> back(const float* p, size_t n) { std::vector<float> v(n); if (n) CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
template <int T> static void two(int i) {
    k_gdp_step<T, true><<<dim3(GHC, 4), 256, 0, S0>>>(d.S + i * NS, d.gy + 4 * GROWS_C * i, d.w + 4 * GCH_C * i, d.cst + i * NCV, d.cn, d.dtb, d.A, d.go, d.cs + i * 3 * NCV, d.ss + i * 3 * NS);
    k_gwo_n<T, 2><<<56, 448, 0, S0>>>(d.Q + i * NQ, d.Qs + i * NQ / 32, N, d.go, d.gy + 4 * GROWS_C * i, d.nw, eps, d.y + i * 4 * N, N, d.cst + i * NCV, d.cn);
}
template <int T> static void one(int i) {
    float* const a = d.gow + (i & 1) * TWMAX * GZ_C; float* const c = d.gow + (~i & 1) * TWMAX * GZ_C;
    k_gdp_go<T><<<GO_NB, GO_NW * 32, 0, S0>>>(d.S + i * NS, d.gy + 4 * GROWS_C * i, d.w + 4 * GCH_C * i, d.cst + i * NCV, d.dtb, d.A, a, c, d.cs + i * 3 * NCV, d.ss + i * 3 * NS, d.Q + i * NQ, d.Qs + i * NQ / 32, d.nw, eps,
                                              d.y + i * 4 * N, N);
}
static void reset() { CK(cudaMemcpy(d.S, d.S0, NBK * NS * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(d.cst, d.cst0, NBK * NCV * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemset(d.y, 0x55, NBK * 16 * N)); }
template <int T> static double run(const std::function<void(int)>& f, std::vector<std::vector<float>>& out) {
    cudaGraph_t g; cudaGraphExec_t e; reset();
    CK(cudaStreamBeginCapture(S0, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < NBK; ++i) f(i); CK(cudaStreamEndCapture(S0, &g)); CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
    for (int k = 0; k < 2; ++k) CK(cudaGraphLaunch(e, S0)); CK(cudaStreamSynchronize(S0));
    out = {back(d.S, NBK * NS), back(d.cst, NBK * NCV), back(d.y, NBK * 4 * N), back(d.ss, T > 1 ? NBK * 3 * NS : 0), back(d.cs, T > 1 ? NBK * 3 * NCV : 0)};
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> t;
    for (int k = 0; k < 25; ++k) { usleep(1500); CK(cudaEventRecord(a, S0)); CK(cudaGraphLaunch(e, S0)); CK(cudaEventRecord(b, S0)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(m * 1000 / NBK); }
    std::sort(t.begin(), t.end()); return t[12];
}
template <int T> static void go() {
    std::vector<std::vector<float>> A, B; const double a = run<T>(two<T>, A), b = run<T>(one<T>, B); std::string bad; const char* const what[] = {"S", "conv", "out", "Ssave", "convsave"};
    for (size_t i = 0; i < A.size(); ++i) if (!A[i].empty() && memcmp(A[i].data(), B[i].data(), A[i].size() * 4)) { size_t n = 0; for (size_t k = 0; k < A[i].size(); ++k) n += memcmp(&A[i][k], &B[i][k], 4) != 0; bad += std::string(" ") + what[i] + " " + std::to_string(n); }
    printf("T%d: two launches %.1f us, one %.1f us  %s\n", T, a, b, bad.empty() ? "the same bits" : ("DIFFERS:" + bad).c_str()); fflush(stdout);
#ifdef CH_STAMP
    static const char* const wh[] = {"start", "conv", "barrier", "steps|x", "x whole", "dots", "end", "asked", "1st barr", "rows ask", "tok0", "tok1", "tok2"}; st_print(16, 13, wh);
#endif
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1234"; CK(cudaStreamCreate(&S0));
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f);
    const auto rnd = [&](size_t n, float s) { std::vector<float> v(n); std::vector<float> p(65521); for (auto& x : p) x = nd(g) * s; for (size_t i = 0; i < n; ++i) v[i] = p[(i * 7 + i / 65521) % 65521]; return put(v); };
    const auto room = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    std::vector<float> a(GHC); for (auto& x : a) x = -0.02f - 0.01f * (float) (g() % 8);
    std::vector<int8_t> q(NBK * NQ); for (size_t i = 0; i < q.size(); i += 4) { const uint32_t v = g(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> qs(q.size() / 32); for (auto& v : qs) v = (uint16_t) (0x1400 + g() % 0x0c00);
    d.S0 = rnd(NBK * NS, 0.3f), d.cst0 = rnd(NBK * NCV, 1.f), d.S = room(NBK * NS), d.cst = room(NBK * NCV), d.go = room(4 * GZ_C), d.gow = put(std::vector<float>(8 * GZ_C, [] { float f; const unsigned u = X4_NONE; memcpy(&f, &u, 4); return f; }()));
    d.cs = room(NBK * 3 * NCV), d.ss = room(NBK * 3 * NS), d.cn = room(NCV), d.y = room(NBK * 4 * N), d.Q = put(q), d.Qs = put(qs), d.gy = rnd((size_t) NBK * 4 * GROWS_C, 1.f), d.w = rnd((size_t) NBK * 4 * GCH_C, 0.5f), d.dtb = rnd(GHC, 1.f), d.A = put(a), d.nw = rnd(GZ_C, 1.f);
    if (ts.find('1') != std::string::npos) go<1>();
    if (ts.find('2') != std::string::npos) go<2>();
    if (ts.find('3') != std::string::npos) go<3>();
    if (ts.find('4') != std::string::npos) go<4>();
}
