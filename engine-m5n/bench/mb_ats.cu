// mb_ats.cu (31 Dec 2026): a window's attention in a conversation of up to ITOP positions: production's k_attn_T (a block a head and token) against m5n_atw.cuh's three launches (the steps of the long
// conversations' attention, SH = true): the output bit by bit, each step's time, warm and behind 180 KB of other code. mb_ats [T's] [positions ...]
#include "../src/m5n_wr4.cuh"
#include "../src/m5n_atw.cuh"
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
#ifndef VH4
#define VH4 3
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static T* room(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static std::vector<T> back(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
#define FL4(k) x = x * y + (float) (k), x = x * y - (float) (k + 1), x = x * y + (float) (k + 2), x = x * y - (float) (k + 3);
#define FL16(k) FL4(k) FL4(k + 4) FL4(k + 8) FL4(k + 12)
#define FL64(k) FL16(k) FL16(k + 16) FL16(k + 32) FL16(k + 48)
#define FL256(k) FL64(k) FL64(k + 64) FL64(k + 128) FL64(k + 192)
#define FL1K(k) FL256(k) FL256(k + 256) FL256(k + 512) FL256(k + 768)
#define FL4K(k) FL1K(k) FL1K(k + 1024) FL1K(k + 2048) FL1K(k + 3072)
__global__ void k_flush(float* o, float y) {   // one warp on every SM (the shared memory of a block leaves no room for a second one)
    __shared__ float big[12000]; float x = (float) threadIdx.x; big[(int) y] = x;
    FL4K(0) FL4K(5000) FL4K(10000) FL4K(15000)
    if (x == 0.123f) o[0] = x + big[(int) y + 1];
}
static cudaStream_t S0;
static float *ay, *scl, *asum, *ao, *fl; static __half *K, *V;
using Step = std::pair<std::string, std::function<void()>>;
template <int T> static std::vector<Step> oldw(int p0) {
    std::vector<Step> v; v.push_back({"attention", [=] { k_attn_T<<<dim3(QHC, T), 256, 0, S0>>>(ay, K, V, nullptr, p0, 1.f / 16.f, ao); }}); return v;
}
template <int T> static std::vector<Step> neww(int p0) {
    std::vector<Step> v; const int n = p0 + T;
    v.push_back({"scores", [=] { k_atw_s<T, true><<<56, 256, 0, S0>>>(ay, AROWS_C, K, nullptr, scl, 1.f / 16.f, n); }});
    v.push_back({"weights", [=] { k_ats_e<<<dim3(QHC, T), 256, 0, S0>>>(p0 + 1, scl, asum); }});
    v.push_back({"V sum", [=] { if (T <= VH4) k_atw_v<4, true><<<dim3(HD / 32, QHC / 4, T), 256, 0, S0>>>(V, nullptr, scl, asum, ao, n); else k_atw_v<8, true><<<dim3(HD / 32, 1, T), 192, 0, S0>>>(V, nullptr, scl, asum, ao, n); }});
    return v;
}
static double tm(const std::vector<Step>& s, int a, int b, bool cold) {   // steps a .. b - 1, those before them unmeasured
    cudaEvent_t x, y; CK(cudaEventCreate(&x)); CK(cudaEventCreate(&y)); std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(300); for (int i = 0; i < a; ++i) s[i].second(); if (cold) k_flush<<<56, 32, 0, S0>>>(fl, 0.7f); CK(cudaEventRecord(x, S0)); for (int i = a; i < b; ++i) s[i].second(); CK(cudaEventRecord(y, S0)); CK(cudaEventSynchronize(y)); float m; CK(cudaEventElapsedTime(&m, x, y)); t.push_back(m * 1000); }
    std::sort(t.begin(), t.end()); return t[7];
}
template <int T> static void go(int n0) {
    const size_t no = (size_t) T * QHC * HD; const auto A = oldw<T>(n0), B = neww<T>(n0);
    CK(cudaMemset(ao, 0x55, no * 4)); for (auto& s : A) s.second(); const auto oa = back(ao, no);
    CK(cudaMemset(ao, 0x55, no * 4)); CK(cudaMemset(scl, 0x7f, (size_t) 4 * QHC * ITOP * 4)); for (auto& s : B) s.second(); const auto ob = back(ao, no);
    size_t dl = 0, nl = 0, dout = 0; for (size_t i = 0; i < no; ++i) dout += memcmp(&oa[i], &ob[i], 4) != 0;
    printf("T%d n %d: old %.1f us (cold %.1f), new %.1f us (cold %.1f)  %s", T, n0, tm(A, 0, (int) A.size(), false), tm(A, 0, (int) A.size(), true), tm(B, 0, (int) B.size(), false), tm(B, 0, (int) B.size(), true), dl || dout ? "DIFFERS" : "the same bits");
    if (dl || dout) printf(" (%zu of %zu list entries, %zu of %zu outputs)", dl, nl, dout, no);
    printf("\n   old:"); for (size_t i = 0; i < A.size(); ++i) printf(" %s %.1f", A[i].first.c_str(), tm(A, (int) i, (int) i + 1, false));
    printf("\n   new:"); for (size_t i = 0; i < B.size(); ++i) printf(" %s %.1f (%.1f)", B[i].first.c_str(), tm(B, (int) i, (int) i + 1, false), tm(B, (int) i, (int) i + 1, true));
    printf("\n"); fflush(stdout);
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1234"; std::vector<int> ns; for (int i = 2; i < argc; ++i) ns.push_back(atoi(argv[i])); if (ns.empty()) ns = {3, 60, 300, 700, 1500, 2044};
    CK(cudaStreamCreate(&S0)); const int nx = *std::max_element(ns.begin(), ns.end()) + 1024;
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> pool(65521); for (auto& x : pool) x = nd(g);
    const auto rf = [&](size_t n, float s) { std::vector<float> v(n); size_t o = g() % 60000; for (size_t i = 0; i < n; ++i) v[i] = pool[(i * 7 + i / 65521 + o) % 65521] * s; return put(v); };
    const auto rh = [&](size_t n, float s) { std::vector<__half> v(n); size_t o = g() % 60000; for (size_t i = 0; i < n; ++i) v[i] = __float2half(pool[(i * 7 + i / 65521 + o) % 65521] * s); return put(v); };
    ay = rf((size_t) 4 * AROWS_C, 1.f), K = rh((size_t) nx * HD, 1.f), V = rh((size_t) nx * HD, 1.f);
    scl = room<float>((size_t) 4 * QHC * ITOP), asum = room<float>(4 * QHC), ao = room<float>((size_t) 4 * QHC * HD), fl = room<float>(16);
    for (int n : ns) { if (ts.find('1') != std::string::npos) go<1>(n); if (ts.find('2') != std::string::npos) go<2>(n); if (ts.find('3') != std::string::npos) go<3>(n); if (ts.find('4') != std::string::npos) go<4>(n); }
}
