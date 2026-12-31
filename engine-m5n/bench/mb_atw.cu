// mb_atw.cu (30 Dec 2026): a window's attention past ITOP positions: production's launches a token (its top-k, scores, weights, V sum) against m5n_atw.cuh's for all T tokens at once: the lists and the
// output bit by bit, each step's time, warm and behind 180 KB of other code. mb_atw [T's] [positions ...]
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
static float *iq, *iw, *ay, *sc, *scl, *pmax, *asum, *ao, *fl; static __half *Ki, *K, *V; static int* list; static SampSt* samp; static uint2* cand;
using Step = std::pair<std::string, std::function<void()>>;
static void topk1(int n, const float* s, int* l) {   // topk_list
    if (n <= 4096) { k_sel1<4><<<1, 1024, 0, S0>>>(s, n, l); return; }
    if (n <= 8192) { k_sel1<8><<<1, 1024, 0, S0>>>(s, n, l); return; }
    if (n <= 16384) { k_sel1<16><<<1, 1024, 0, S0>>>(s, n, l); return; }
    const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
    k_samp<<<1, 1024, 0, S0>>>(s, n, samp);
    k_samp_cnt<<<nbs, 256, 0, S0>>>(s, n, seg, samp);
    k_samp_get<<<nbs, 256, 0, S0>>>(s, n, seg, samp, cand);
    k_samp_pick<<<1, 1024, 0, S0>>>(s, n, nbs, samp, cand, l);
}
template <int T> static std::vector<Step> oldw(int n0) {
    const size_t ld = (size_t) (n0 + T + 255) / 256 * 256; std::vector<Step> v;
    v.push_back({"index scores", [=] { k_idx_score_T3<<<dim3((n0 + T - 1 + IK3 - 1) / IK3, 1), IK3, 0, S0>>>(iq, iw, 1.f / sqrtf((float) (IH * ID)), Ki, n0 - 1, 0, T, sc, (int) ld); }});
    v.push_back({"top-k", [=] { for (int t = 0; t < T; ++t) topk1(n0 + t, sc + t * ld, list + t * ITOP); }});
    v.push_back({"attention", [=] { for (int t = 0; t < T; ++t) {
        const float* q = ay + (size_t) t * AROWS_C; const int* l = list + t * ITOP;
        k_attn_scl<<<ITOP / AKL, 256, 0, S0>>>(q, K, l, scl, 1.f / 16.f, pmax);
        k_attn_el2<<<QHC, 256, 0, S0>>>(l, scl, pmax, ITOP / AKL, asum);
        k_attn_vx2<<<dim3(HD / 32, QHC / 2), 64, 0, S0>>>(V, l, scl, asum, ao + (size_t) t * QHC * HD); } }});
    return v;
}
template <int T> static std::vector<Step> neww(int n0) {
    const size_t ld = (size_t) (n0 + T + 255) / 256 * 256; const int n1 = n0 + T - 1; std::vector<Step> v; v.push_back(oldw<T>(n0)[0]);
    v.push_back({"top-k", [=] {
        if (n1 <= 4096) k_sel1_T<4><<<T, 1024, 0, S0>>>(sc, ld, n0, 1, list);
        else if (n1 <= 8192) k_sel1_T<8><<<T, 1024, 0, S0>>>(sc, ld, n0, 1, list);
        else if (n1 <= 16384) k_sel1_T<16><<<T, 1024, 0, S0>>>(sc, ld, n0, 1, list);
        }});
    if (n1 > 16384) {
        v.pop_back();
        const int nbk = std::min((n1 + 255) / 256, 112), seg = ((n1 + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n1 + seg - 1) / seg;
        v.push_back({"low", [=] { k_samp_T<<<T, 1024, 0, S0>>>(sc, ld, n0, 1, samp); }});
        v.push_back({"cnt", [=] { k_samp_cnt_T<<<dim3(nbs, T), 256, 0, S0>>>(sc, ld, n0, 1, seg, samp); }});
        v.push_back({"get", [=] { k_samp_get_T<<<dim3(nbs, T), 256, 0, S0>>>(sc, ld, n0, 1, seg, samp, cand); }});
        v.push_back({"pick", [=] { k_samp_pick_T<<<T, 1024, 0, S0>>>(sc, ld, n0, 1, nbs, samp, cand, list); }});
    }
    v.push_back({"scores", [=] { k_atw_s<T><<<56, 256, 0, S0>>>(ay, AROWS_C, K, list, scl, 1.f / 16.f); }});
    v.push_back({"weights", [=] { k_atw_e<<<dim3(QHC, T), 256, 0, S0>>>(list, scl, asum); }});
    v.push_back({"V sum", [=] { if (T <= VH4) k_atw_v<4><<<dim3(HD / 32, QHC / 4, T), 256, 0, S0>>>(V, list, scl, asum, ao); else k_atw_v<8><<<dim3(HD / 32, 1, T), 192, 0, S0>>>(V, list, scl, asum, ao); }});
    return v;
}
static double tm(const std::vector<Step>& s, int a, int b, bool cold) {   // steps a .. b - 1, those before them unmeasured
    cudaEvent_t x, y; CK(cudaEventCreate(&x)); CK(cudaEventCreate(&y)); std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(300); for (int i = 0; i < a; ++i) s[i].second(); if (cold) k_flush<<<56, 32, 0, S0>>>(fl, 0.7f); CK(cudaEventRecord(x, S0)); for (int i = a; i < b; ++i) s[i].second(); CK(cudaEventRecord(y, S0)); CK(cudaEventSynchronize(y)); float m; CK(cudaEventElapsedTime(&m, x, y)); t.push_back(m * 1000); }
    std::sort(t.begin(), t.end()); return t[7];
}
template <int T> static void go(int n0) {
    const size_t no = (size_t) T * QHC * HD, nl = (size_t) T * ITOP; const auto A = oldw<T>(n0), B = neww<T>(n0);
    CK(cudaMemset(ao, 0x55, no * 4)); for (auto& s : A) s.second(); const auto oa = back(ao, no); const auto la = back(list, nl);
    CK(cudaMemset(ao, 0x55, no * 4)); CK(cudaMemset(list, 0x55, nl * 4)); for (auto& s : B) s.second(); const auto ob = back(ao, no); const auto lb = back(list, nl);
    size_t dl = 0, dout = 0; for (size_t i = 0; i < nl; ++i) dl += la[i] != lb[i]; for (size_t i = 0; i < no; ++i) dout += memcmp(&oa[i], &ob[i], 4) != 0;
    printf("T%d n %d: old %.1f us (cold %.1f), new %.1f us (cold %.1f)  %s", T, n0, tm(A, 0, (int) A.size(), false), tm(A, 0, (int) A.size(), true), tm(B, 0, (int) B.size(), false), tm(B, 0, (int) B.size(), true), dl || dout ? "DIFFERS" : "the same bits");
    if (dl || dout) printf(" (%zu of %zu list entries, %zu of %zu outputs)", dl, nl, dout, no);
    printf("\n   old:"); for (size_t i = 0; i < A.size(); ++i) printf(" %s %.1f", A[i].first.c_str(), tm(A, (int) i, (int) i + 1, false));
    printf("\n   new:"); for (size_t i = 0; i < B.size(); ++i) printf(" %s %.1f (%.1f)", B[i].first.c_str(), tm(B, (int) i, (int) i + 1, false), tm(B, (int) i, (int) i + 1, true));
    printf("\n"); fflush(stdout);
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1234"; std::vector<int> ns; for (int i = 2; i < argc; ++i) ns.push_back(atoi(argv[i])); if (ns.empty()) ns = {6300};
    CK(cudaStreamCreate(&S0)); const int nx = *std::max_element(ns.begin(), ns.end()) + 1024;
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> pool(65521); for (auto& x : pool) x = nd(g);
    const auto rf = [&](size_t n, float s) { std::vector<float> v(n); size_t o = g() % 60000; for (size_t i = 0; i < n; ++i) v[i] = pool[(i * 7 + i / 65521 + o) % 65521] * s; return put(v); };
    const auto rh = [&](size_t n, float s) { std::vector<__half> v(n); size_t o = g() % 60000; for (size_t i = 0; i < n; ++i) v[i] = __float2half(pool[(i * 7 + i / 65521 + o) % 65521] * s); return put(v); };
    iq = rf(4 * IH * ID, 1.f), iw = rf(4 * IH, 1.f), ay = rf((size_t) 4 * AROWS_C, 1.f), Ki = rh((size_t) nx * ID, 1.f), K = rh((size_t) nx * HD, 1.f), V = rh((size_t) nx * HD, 1.f);
    sc = room<float>((size_t) 4 * (nx + 1024)), scl = room<float>((size_t) 4 * QHC * ITOP), pmax = room<float>((size_t) QHC * ITOP), asum = room<float>(4 * QHC), ao = room<float>((size_t) 4 * QHC * HD), fl = room<float>(16), list = room<int>((size_t) 4 * ITOP), samp = room<SampSt>(4), cand = room<uint2>((size_t) 4 * SCAP);
    for (int n : ns) { if (ts.find('1') != std::string::npos) go<1>(n); if (ts.find('2') != std::string::npos) go<2>(n); if (ts.find('3') != std::string::npos) go<3>(n); if (ts.find('4') != std::string::npos) go<4>(n); }
}
