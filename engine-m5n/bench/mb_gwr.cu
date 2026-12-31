// mb_gwr.cu (30 Dec 2026): k_gwr against the four launches it replaces (one behind the other). mb_gwr [T] [rows]
#include "../src/m5n_wr4.cuh"
#include "../src/m5n_gwr.cuh"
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
constexpr int NBK = 4;
static cudaStream_t S0;
static int ROWS = 9264;
static int8_t *Q, *Ql; static uint16_t *Qs, *Qls, *Rw; static float *xa, *xr, *y, *lat, *rl0, *bias, *wsel; static unsigned *rl, *ctr; static int *sel, *slot, *miss, *hsel, *htab, *dtab; static volatile int* hs;
static std::vector<float> back(const void* p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
static size_t qb() { return (size_t) ROWS * N; }
template <int T> static void four(int i, int what) {
    if (what & 1) k_mvTp<T, 1, N><<<56, 640, 0, S0>>>(Ql, Qls, LAT, xr, N, lat, LAT, 0, 0);
    if (what & 2) k_mv_bf16x4sT<T><<<NE / 16, 512, T * N * 4, S0>>>(Rw, N, NE, xr, rl0);
    if (what & 4) k_router4_T<<<T, NE, 0, S0>>>(rl0, bias, 1.5f, sel, wsel, hsel, dtab, slot, miss);
    if (what & 8) k_mvTp<T, 1, N><<<56, 640, 0, S0>>>(Q + i * qb(), Qs + i * qb() / 32, ROWS, xa, N, y, ROWS, 0, 0);
    { const cudaError_t e = cudaPeekAtLastError(); if (e != cudaSuccess) { fprintf(stderr, "four<%d>: %s\n", T, cudaGetErrorString(e)); exit(1); } }
}
template <int T> static void one(int i, int) {
    k_gwr<T><<<GW_NB, GW_NW * 32, 0, S0>>>(GwIn{Q + i * qb(), Qs + i * qb() / 32, ROWS, xa, Rw, Ql, Qls, xr}, GwOut{y, ROWS, lat, rl, ctr + i, ctr + (i + NBK - 1) % NBK}, GwPick{bias, 1.5f, sel, wsel, hsel, dtab, slot, miss});
    { const cudaError_t e = cudaPeekAtLastError(); if (e != cudaSuccess) { fprintf(stderr, "one<%d>: %s\n", T, cudaGetErrorString(e)); exit(1); } }
}
static double run(int T, const std::function<void(int)>& f, std::vector<std::vector<float>>& out, double* early) {
    CK(cudaMemset(y, 0x55, (size_t) T * ROWS * 4)); CK(cudaMemset(lat, 0x55, T * LAT * 4)); for (int* p : {sel, slot, miss, (int*) wsel}) CK(cudaMemset(p, 0x55, T * TK * 4));
    cudaGraph_t g; cudaGraphExec_t e; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaStreamBeginCapture(S0, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < NBK; ++i) f(i); CK(cudaStreamEndCapture(S0, &g)); CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
    for (int k = 0; k < 2; ++k) CK(cudaGraphLaunch(e, S0)); CK(cudaStreamSynchronize(S0));
    out = {back(y, (size_t) T * ROWS), back(lat, T * LAT), back(sel, T * TK), back(slot, T * TK), back(miss, T * TK), back(wsel, T * TK)}; std::vector<float> h(T * TK); memcpy(h.data(), hsel, T * TK * 4); out.push_back(h);
    std::vector<float> t;
    for (int k = 0; k < 21; ++k) { usleep(1200); CK(cudaEventRecord(a, S0)); CK(cudaGraphLaunch(e, S0)); CK(cudaEventRecord(b, S0)); CK(cudaEventSynchronize(b)); float x; CK(cudaEventElapsedTime(&x, a, b)); t.push_back(x * 1000 / NBK); }
    std::sort(t.begin(), t.end()); (void) early; return t[10];
}
template <int T> static void go() {
    std::vector<std::vector<float>> A, B, C; const double a = run(T, [](int i) { four<T>(i, 15); }, A, nullptr), gw = run(T, [](int i) { four<T>(i, 8); }, C, nullptr), b = run(T, [](int i) { one<T>(i, 0); }, B, nullptr);
    std::string bad; const char* const what[] = {"y", "latents", "sel", "slot", "miss", "weights", "host"};
    for (size_t i = 0; i < A.size(); ++i) if (memcmp(A[i].data(), B[i].data(), A[i].size() * 4)) { size_t n = 0; for (size_t k = 0; k < A[i].size(); ++k) n += memcmp(&A[i][k], &B[i][k], 4) != 0; bad += std::string(" ") + what[i] + " " + std::to_string(n) + "/" + std::to_string(A[i].size()); }
    printf("T%d, %d rows: four launches %.1f us (the product alone %.1f), one %.1f us  %s\n", T, ROWS, a, gw, b, bad.empty() ? "the same bits" : ("DIFFERS:" + bad).c_str());
#ifdef CH_STAMP
    static const char* const wh[] = {"start", "asked", "x staged", "item 0", "xa staged", "picks", "item 1", "item 2", "item 3", "item 4", "item 5", "item 6", "end"}; st_print(GW_NW, 13, wh);
#endif
    fflush(stdout);
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1234"; if (argc > 2) ROWS = atoi(argv[2]);
    CK(cudaStreamCreate(&S0)); std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f);
    const auto rnd = [&](size_t n, float k = 1.f) { std::vector<float> v(n), p(65521); for (auto& x : p) x = nd(g) * k; for (size_t i = 0; i < n; ++i) v[i] = p[(i * 7 + i / 65521) % 65521]; return v; };
    const auto q8 = [&](size_t n, int8_t*& q, uint16_t*& s) { std::vector<int8_t> qq(n); std::vector<uint16_t> qs(n / 32); for (size_t i = 0; i < n; i += 4) { const uint32_t v = g(); memcpy(&qq[i], &v, 4); } for (auto& v : qs) v = (uint16_t) (0x1400 + g() % 0x0c00); q = put(qq), s = put(qs); };
    q8(NBK * qb(), Q, Qs), q8((size_t) LAT * N, Ql, Qls);
    { std::vector<uint16_t> r((size_t) NE * N); const std::vector<float> f = rnd(r.size(), 0.02f); for (size_t i = 0; i < r.size(); ++i) { uint32_t u; memcpy(&u, &f[i], 4); r[i] = (uint16_t) (u >> 16); } Rw = put(r); }
    const auto room = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    xa = put(rnd((size_t) TWMAX * N)), xr = put(rnd((size_t) TWMAX * N)), bias = put(rnd(NE, 0.1f)), y = room((size_t) TWMAX * ROWS), lat = room(TWMAX * LAT), rl0 = room(TWMAX * NE), wsel = room(TWMAX * TK), sel = (int*) room(TWMAX * TK), slot = (int*) room(TWMAX * TK), miss = (int*) room(TWMAX * TK);
    ctr = (unsigned*) room(NBK);
    rl = put(std::vector<unsigned>(TWMAX * NE, X4_NONE));
    CK(cudaHostAlloc((void**) &hsel, 4096, cudaHostAllocMapped)); CK(cudaHostAlloc((void**) &htab, NE * 4, cudaHostAllocMapped)); for (int i = 0; i < NE; ++i) htab[i] = g() % 9 ? (int) (g() % 3000) : -1; CK(cudaHostGetDevicePointer((void**) &dtab, htab, 0));
#ifndef ONLY3
    if (ts.find('1') != std::string::npos) go<1>();
    if (ts.find('2') != std::string::npos) go<2>();
    if (ts.find('4') != std::string::npos) go<4>();
#endif
    if (ts.find('3') != std::string::npos) go<3>();
}
