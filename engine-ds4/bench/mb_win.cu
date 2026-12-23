// mb_win.cu (22 Dec 2026): the dense products of windows of 1 to 4 tokens, us a launch in a chain: shapes of k_mvs (x in shared memory, its
// columns in P parts), against k_mvq.   mb_win [rows of the table to run: 4096 16384 2048 64640]
#include "../src/ds4_kern.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
static cudaEvent_t e0, e1;
template <class F> static float us(F f, int k) {
    float best = 1e9;
    f();
    for (int r = 0; r < 3; ++r) {
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < k; ++i) f();
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float t; CK(cudaEventElapsedTime(&t, e0, e1)); CK(cudaGetLastError());
        best = std::min(best, t / k * 1e3f);
    }
    return best;
}
struct D { int rows, cols, gr; };
static int8_t* Q; static uint16_t* SC; static float *x, *ya, *yb;
constexpr size_t QB = (size_t) 64640 * 4096;
static size_t at = 0;
static const int8_t* next(const D& d) { const size_t n = (size_t) d.rows * d.cols; at = at + 2 * n > QB ? 0 : at + n; return Q + at; }
template <int T> static bool same(const D& d) {
    std::vector<float> a((size_t) T * d.rows), b(a);
    CK(cudaMemcpy(a.data(), ya, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), yb, a.size() * 4, cudaMemcpyDeviceToHost));
    double w = 0, m = 0; for (size_t i = 0; i < a.size(); ++i) w = std::max(w, (double) std::fabs(a[i] - b[i])), m = std::max(m, (double) std::fabs(a[i]));
    return w < 1e-5 * m;
}
template <int T, int R, int P> static void one(const D& d, int nt, int k) {
    const size_t sh = (size_t) d.cols * T * 4 / P;
    if (sh > 49152) return;
    const int g = R * nt / 32;
    const float t = us([&] { k_mvs<T, R, false, P><<<(d.rows + g - 1) / g, nt, sh, st>>>(next(d), SC, d.cols, d.rows, x, d.cols, d.gr, yb, d.rows, 0, Comb{}, 0); }, k);
    k_mvq<T, 2><<<(d.rows + 15) / 16, 256, 0, st>>>(Q, SC, d.cols, d.rows, x, d.cols, d.gr, ya, d.rows, 0);
    k_mvs<T, R, false, P><<<(d.rows + g - 1) / g, nt, sh, st>>>(Q, SC, d.cols, d.rows, x, d.cols, d.gr, yb, d.rows, 0, Comb{}, 0);
    CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
    std::printf(" %dr/%d/P%d %.1f%s", R, nt, P, t, same<T>(d) ? "" : " WRONG");
}
template <int T> static void row(const D& d) {
    const int k = d.rows > 20000 ? 12 : 60;
    std::printf("%5d x %4d%s, %d tokens: k_mvq %.1f |", d.rows, d.cols, d.gr ? " in groups" : "", T, T <= 2 ? us([&] { k_mvq<T, 4><<<(d.rows + 31) / 32, 256, 0, st>>>(next(d), SC, d.cols, d.rows, x, d.cols, d.gr, ya, d.rows, 0); }, k)
                                                                             : us([&] { k_mvq<T, 2><<<(d.rows + 15) / 16, 256, 0, st>>>(next(d), SC, d.cols, d.rows, x, d.cols, d.gr, ya, d.rows, 0); }, k));
    for (int nt : {256, 512}) {
        one<T, 1, 1>(d, nt, k), one<T, 2, 1>(d, nt, k), one<T, 4, 1>(d, nt, k), one<T, 1, 2>(d, nt, k), one<T, 2, 2>(d, nt, k), one<T, 4, 2>(d, nt, k);
        if (T > 2) one<T, 1, 4>(d, nt, k), one<T, 2, 4>(d, nt, k);
    }
    std::printf("\n"), std::fflush(stdout);
}
int main() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::mt19937 rng(1);
    CK(cudaMalloc(&Q, QB)); CK(cudaMalloc(&SC, QB / 16));
    { std::vector<uint32_t> h(QB / 4); for (auto& v : h) v = rng(); CK(cudaMemcpy(Q, h.data(), QB, cudaMemcpyHostToDevice));
      std::vector<uint16_t> c(QB / 32); for (auto& v : c) v = (uint16_t) (0x1400 + rng() % 0x0c00); CK(cudaMemcpy(SC, c.data(), QB / 16, cudaMemcpyHostToDevice)); }
    { std::normal_distribution<float> n; std::vector<float> h(4 * 16384); for (auto& v : h) v = n(rng); CK(cudaMalloc(&x, h.size() * 4)); CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
    CK(cudaMalloc(&ya, 4 * 64640 * 4)); CK(cudaMalloc(&yb, 4 * 64640 * 4));
    for (const D& d : {D{4096, 4096, 0}, D{4096, 4096, 1024}, D{2048, 4096, 0}, D{16384, 1024, 0}, D{4096, 1024, 0}, D{64640, 4096, 0}}) row<1>(d), row<2>(d), row<3>(d), row<4>(d);
}
