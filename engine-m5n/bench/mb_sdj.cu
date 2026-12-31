// mb_sdj.cu (30 Dec 2026): the end of a window's MoE block: three launches (k_mvTp for sd and lup, k_join2) against one (k_sd_go), 16 blocks' weights one behind the other in a graph.
// The other card's words are in the inbox before the run, what this card sends goes into its own memory. mb_sdj [T]
#include "../src/m5n_wr4.cuh"
#include "../src/m5n_sdj.cuh"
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
constexpr int NBK = 16;
constexpr size_t NQ = (size_t) N * FSC, NL = (size_t) N * LATC, NST = (size_t) TWMAX * 3 * N, NIN = (size_t) XR8 * XS;
static float *part, *part2, *st, *st0, *nw, *xa, *xr, *sh, *latn, *inb0; static unsigned *inb, *sent, *cnt, *own; static unsigned long long* red; static int8_t *Q, *QL; static uint16_t *Qs, *QLs; static JoinC q; static const float eps = 1e-5f;
static std::vector<float> back(const void* p, size_t n) { std::vector<float> v(n); if (n) CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
static Xch xch(int i) { Xch X{}; X.send4 = sent + i * NIN, X.recv4 = inb + i * NIN, X.cnt = cnt + 2 * i; return X; }
template <int T> static void three(int i) {
    k_mvTp<T, 1, FSC><<<56, 640, 0, S0>>>(Q + i * NQ, Qs + i * NQ / 32, N, sh, FSC, part, N, 0, 0);
    k_mvTp<T, 1, LATC><<<56, 640, 0, S0>>>(QL + i * NL, QLs + i * NL / 32, N, latn, LAT, part2, N, 0, 0);
    k_join2<1><<<T, 1024, 0, S0>>>(part, xch(i), 0, st + i * NST, q, nw, xa + (size_t) i * XS, nw, xr + (size_t) i * XS, eps, part2);
}
template <int T> static void one(int i) {
    k_sd_go<T><<<SJ_NB, SJ_NW * 32, 0, S0>>>(SjIn{Q + i * NQ, QL + i * NL, Qs + i * NQ / 32, QLs + i * NL / 32, sh, latn}, SjOut{st + i * NST, nw, nw, xa + (size_t) i * XS, xr + (size_t) i * XS, own, red + i * 64 * TWMAX}, xch(i), 0, q, eps);
}
static void fill() { for (int i = 0; i < NBK; ++i) CK(cudaMemcpyAsync(inb + i * NIN, inb0, NIN * 4, cudaMemcpyDeviceToDevice, S0)); CK(cudaStreamSynchronize(S0)); }
template <int T> static double run(const std::function<void(int)>& f, std::vector<std::vector<float>>& out) {
    cudaGraph_t g; cudaGraphExec_t e;
    CK(cudaMemset(cnt, 0, NBK * 8)); for (int i = 0; i < NBK; ++i) CK(cudaMemcpy(st + i * NST, st0, NST * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemset(xa, 0x55, NBK * XS * 4)); CK(cudaMemset(xr, 0x55, NBK * XS * 4)); CK(cudaMemset(sent, 0x55, NBK * NIN * 4));
    CK(cudaStreamBeginCapture(S0, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < NBK; ++i) f(i); CK(cudaStreamEndCapture(S0, &g)); CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
    for (int k = 0; k < 2; ++k) { fill(); CK(cudaGraphLaunch(e, S0)); CK(cudaStreamSynchronize(S0)); }
    out = {back(st, NBK * NST), back(xa, (size_t) NBK * XS), back(xr, (size_t) NBK * XS), back(sent, NBK * NIN), back(inb, NBK * NIN), back(cnt, 2 * NBK)};
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> t;
    for (int k = 0; k < 21; ++k) { usleep(1500); fill(); CK(cudaEventRecord(a, S0)); CK(cudaGraphLaunch(e, S0)); CK(cudaEventRecord(b, S0)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(m * 1000 / NBK); }
    std::sort(t.begin(), t.end()); return t[10];
}
template <int T> static void go() {
    std::vector<std::vector<float>> A, B; const double a = run<T>(three<T>, A), b = run<T>(one<T>, B); std::string bad; const char* const what[] = {"streams", "xa", "xr", "sent", "inbox", "count"};
    for (size_t i = 0; i < A.size(); ++i) if (memcmp(A[i].data(), B[i].data(), A[i].size() * 4)) { size_t n = 0; for (size_t k = 0; k < A[i].size(); ++k) n += memcmp(&A[i][k], &B[i][k], 4) != 0; bad += std::string(" ") + what[i] + " " + std::to_string(n); }
    printf("T%d: three launches %.1f us, one %.1f us  %s\n", T, a, b, bad.empty() ? "the same bits" : ("DIFFERS:" + bad).c_str());
#ifdef CH_STAMP
    static const char* const wh[] = {"start", "all there", "x staged", "chunk 1", "chunk 2", "sent 1", "sent 2", "end", "queued", "round asked", "x here", "r0", "r1", "r2", "r3", "r4", "r0'", "r1'", "r2'", "r3'", "r4'"}; st_print(SJ_NW, 21, wh);
#endif
    fflush(stdout);
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1234"; CK(cudaStreamCreate(&S0));
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f);
    const auto rnd = [&](size_t n, float s) { std::vector<float> v(n), p(65521); for (auto& x : p) x = nd(g) * s; for (size_t i = 0; i < n; ++i) v[i] = p[(i * 7 + i / 65521) % 65521]; return put(v); };
    const auto room = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    const auto q8 = [&](size_t n, int8_t*& w, uint16_t*& s) { std::vector<int8_t> qq(n); for (size_t i = 0; i < n; i += 4) { const uint32_t v = g(); memcpy(&qq[i], &v, 4); } std::vector<uint16_t> qs(n / 32); for (auto& v : qs) v = (uint16_t) (0x1400 + g() % 0x0c00); w = put(qq), s = put(qs); };
    q8(NBK * NQ, Q, Qs), q8(NBK * NL, QL, QLs);
    part = room(XS), part2 = room(XS), st0 = rnd(NST, 1.f), st = room(NBK * NST), nw = rnd(N, 1.f), xa = room((size_t) NBK * XS), xr = room((size_t) NBK * XS), sh = rnd((size_t) TWMAX * FSC, 1.f), latn = rnd((size_t) TWMAX * LAT, 1.f), inb0 = rnd(NIN, 1.f);
    inb = (unsigned*) room(NBK * NIN), sent = (unsigned*) room(NBK * NIN), cnt = (unsigned*) room(NBK * 2), own = put(std::vector<unsigned>(XS, X4_NONE)), red = put(std::vector<unsigned long long>(64 * TWMAX * NBK, 0));
    for (int i = 0; i < 9; ++i) q.m[i] = i % 4 ? 0.1f : 0.8f; for (int i = 0; i < 3; ++i) q.h[i] = 0.3f + 0.1f * i, q.w1[i] = 0.5f - 0.1f * i, q.w2[i] = 0.2f;
#ifndef ONLY3
    if (ts.find('1') != std::string::npos) go<1>();
    if (ts.find('2') != std::string::npos) go<2>();
    if (ts.find('4') != std::string::npos) go<4>();
#endif
    if (ts.find('3') != std::string::npos) go<3>();
}
