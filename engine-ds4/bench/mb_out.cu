// mb_out.cu (23 Dec 2026): the output matrix (64,640 x 4096 a card) for windows of 1 to 4 tokens in its own Q4_K (k_mvk: 5 bits a weight with
// f16 steps) against the same in 8 bits (k_mvs), us a launch, and the result against the host's
#include "../src/ds4_kern.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
static cudaEvent_t e0, e1;
template <class F> static float us(F f) {
    float best = 1e9;
    for (int r = 0; r < 4; ++r) {
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < 12; ++i) f();
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
        float t; CK(cudaEventElapsedTime(&t, e0, e1));
        best = std::min(best, t / 12 * 1e3f);
    }
    return best;
}
constexpr int V = 64640;   // (N = 4096: the engine's)
static uint4* Q; static uint32_t* S; static int8_t* Q8; static uint16_t* S8; static float *x, *y;
static std::vector<uint32_t> hq, hs; static std::vector<float> hx;
template <int T, int R, int P> static void one(int nt) {
    const size_t sh = (size_t) N * T * 4 / P;
    if (sh > 49152) return;
    const int g = R * nt / 32;
    const float t = us([&] { k_mvk<T, R, P><<<(V + g - 1) / g, nt, sh, st>>>(Q, S, N, V, x, N, y, V); });
    std::vector<float> o((size_t) T * V);
    CK(cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0, big = 0;
    for (int k = 0; k < T; ++k)
        for (int r : {0, 1, 7, 100, 33333, V - 2, V - 1}) {
            double s = 0;
            for (int b = 0; b < N / 32; ++b) {
                const uint32_t h = hs[(size_t) r * (N / 32) + b];
                auto f16 = [](uint32_t u) { const int e = (u >> 10) & 31; return std::ldexp((double) ((u & 1023) + (e ? 1024 : 0)), (e ? e : 1) - 25) * (u & 0x8000 ? -1 : 1); };
                double a = 0, X = 0;
                for (int i = 0; i < 32; ++i) { const double v = hx[(size_t) k * N + b * 32 + i]; a += v * ((hq[((size_t) r * N + b * 32) / 8 + i / 8] >> (8 * (i & 3) + (i & 4))) & 15), X += v; }
                s += f16(h & 0xffff) * a - f16(h >> 16) * X;
            }
            worst = std::max(worst, std::fabs(s - o[(size_t) k * V + r])), big = std::max(big, std::fabs(s));
        }
    std::printf(" %dr/%d/P%d %.0f (%.0e)", R, nt, P, t, worst / big), std::fflush(stdout);
}
template <int T, int R, int P> static void old(int nt) {
    const int g = R * nt / 32;
    std::printf("%d tokens: 8 bits %.0f |", T, us([&] { k_mvs<T, R, false, P><<<(V + g - 1) / g, nt, (size_t) N * T * 4 / P, st>>>(Q8, S8, N, V, x, N, 0, y, V, 0, Comb{}, 0); }));
}
int main() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::mt19937 rng(1);
    const size_t W = (size_t) V * N;
    hq.resize(W / 8), hs.resize(W / 32), hx.resize(4 * N);
    for (auto& v : hq) v = rng();
    for (auto& v : hs) v = (0x2000u + rng() % 1024) | (0x3000u + rng() % 1024) << 16;
    { std::normal_distribution<float> d; for (auto& v : hx) v = d(rng); }
    CK(cudaMalloc(&Q, W / 2)); CK(cudaMalloc(&S, W / 8)); CK(cudaMalloc(&Q8, W)); CK(cudaMalloc(&S8, W / 16)); CK(cudaMalloc(&x, 16 * N)); CK(cudaMalloc(&y, 16 * (size_t) V));
    CK(cudaMemset(Q8, 5, W)); CK(cudaMemset(S8, 0x20, W / 16));
    CK(cudaMemcpy(Q, hq.data(), W / 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(S, hs.data(), W / 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(x, hx.data(), 16 * N, cudaMemcpyHostToDevice));
    old<1, 1, 1>(512), one<1, 2, 1>(256), one<1, 4, 1>(256), one<1, 4, 1>(512), one<1, 4, 2>(256), std::printf("\n");
    old<2, 2, 1>(512), one<2, 4, 1>(256), one<2, 4, 1>(512), one<2, 4, 2>(256), one<2, 4, 4>(256), one<2, 8, 1>(256), one<2, 8, 2>(256), std::printf("\n");
    old<3, 4, 1>(512), one<3, 4, 1>(256), one<3, 4, 2>(256), one<3, 4, 4>(256), one<3, 2, 2>(512), one<3, 8, 2>(256), std::printf("\n");
    old<4, 4, 2>(256), one<4, 2, 2>(256), one<4, 4, 2>(256), one<4, 4, 4>(256), one<4, 2, 4>(256), one<4, 2, 2>(512), one<4, 4, 2>(128), one<4, 4, 4>(128), std::printf("\n");
}
