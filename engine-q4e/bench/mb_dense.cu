// mb_dense.cu (28 Dec 2026, 404 Engine): one matrix product of a window (int8 rows of 2,048 columns, 1 to 5 tokens): today's kernel (k_gq8) against the same with its bytes
// turned into floats by I2F (Q4E_ON=i2f) and against k_w_dense's shapes. The matrices of the model: 2,048 rows (the recurrence's and the attention's output), 4,608 (the
// attention's input), 6,176 (the recurrence's input). Every launch takes another of several matrices, 27 MB in all, so none is still in the 4 MB L2 when its turn comes
// again; warm / cold: mb_cold.hpp (the kernel's own code). Every output is compared bit for bit with today's.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -DQ4E_HCVT -I../src -I. -o mb_dense mb_dense.cu     Run: ./mb_dense [T]     (all: about a minute, an estimate)
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "q4e_win.cuh"
#include "q4e_chain.cuh"
#include "mb_cold.hpp"
using namespace q4e;
struct Set {
    int M, n; std::vector<int8_t*> q; std::vector<__half*> d; float *X, *Y;
};
template <class K> static int occupancy(K kern, int threads, size_t sm) { int b = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, sm)); return std::max(b, 1); }
template <int T, int DC> static void now(cudaStream_t st, const Set& s, int i) {   // q4e.cu's gq8 (gq8w on, as by default)
    constexpr int R = T == 5 ? 2 : 1, W = T >= 3 ? 16 : 8; const size_t sm = (size_t) T * (2048 + 256) * 4;
    static int bps = 0;
    if (!bps) { int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0)); bps = nsm * occupancy(k_gq8<R, 2048, T, false, W, DC>, W * 32, sm); }
    k_gq8<R, 2048, T, false, W, DC><<<std::min((s.M + W * R - 1) / (W * R), bps), W * 32, sm, st>>>(s.q[i], s.d[i], s.X, N, s.Y + (size_t) i * T * s.M, s.M, s.M, 1.f, 0, nullptr, 0);
}
template <int T, int W, int R, int DC, bool BH> static void neu(cudaStream_t st, const Set& s, int i) {
    const size_t sm = (size_t) T * (N + N / 8) * 4;
    k_w_dense<T, W, R, false, DC, BH><<<dim3(std::min((s.M + W * R - 1) / (W * R), 56), 1), W * 32, sm, st>>>(s.q[i], s.d[i], s.X, N, s.Y + (size_t) i * T * s.M, s.M, s.M, nullptr);
}
template <int T> static void size(Bench& B, const Set& s) {
    using F = void (*)(cudaStream_t, const Set&, int); constexpr int C = dc_of(T);
    const std::pair<const char*, F> C_[] = {{"k_gq8 (now)", now<T, 0>}, {"k_gq8, I2F", now<T, C>}, {"19 warps x 2 rows, PRMT", neu<T, 19, 2, 0, false>}, {"19 x 2, I2F", neu<T, 19, 2, C, false>},
        {"19 x 2, I2F, rows behind x", neu<T, 19, 2, C, true>}, {"10 x 4, I2F, rows behind x", neu<T, 10, 4, C, true>}, {"14 x 4, I2F, rows behind x", neu<T, 14, 4, C, true>},
        {"21 x 2, I2F, rows behind x", neu<T, 21, 2, C, true>}, {"28 x 2, I2F, rows behind x", neu<T, 28, 2, C, true>}};   // (whole turns: 19 x 2 for 2,048 rows, 21 x 2 for 4,608, 28 x 2 or 14 x 4 for 6,176)
    std::vector<unsigned> ref; float base = 0.f; const size_t nw = (size_t) s.n * T * s.M;
    for (const auto& c : C_) {
        CK(cudaMemset(s.Y, 0xFF, nw * 4)); CK(cudaDeviceSynchronize()); for (int i = 0; i < s.n; ++i) c.second(B.st, s, i);
        CK(cudaStreamSynchronize(B.st)); const std::vector<float> y = down(s.Y, nw); std::vector<unsigned> u(nw); std::memcpy(u.data(), y.data(), nw * 4);
        if (ref.empty()) ref = u;
        size_t bad = 0; for (size_t i = 0; i < nw; ++i) bad += u[i] != ref[i];
        int k = 0; const float w = B.graph([&] { c.second(B.st, s, k++ % s.n); }, 200); k = 0; const float cold = B.graph([&] { B.evict(); c.second(B.st, s, k++ % s.n); }, 200) - B.ev;
        if (base == 0.f) base = cold;
        std::printf("T %d rows %4d  %-28s warm %6.2f  cold %6.2f us  %+6.2f  %5.0f GB/s  %s\n", T, s.M, c.first, w, cold, cold - base, s.M * 2176e-3 / cold, bad ? "DIFFERENT" : "same bits"); std::fflush(stdout);
    }
}
int main(int argc, char** argv) {
    const int only = argc > 1 ? std::atoi(argv[1]) : 0; Bench B; B.init(); std::mt19937 rng(7);
    for (int M : {2048, 4608, 6176}) {
        Set s; s.M = M, s.n = std::max(3, (int) (27e6 / (M * 2176.)));
        for (int i = 0; i < s.n; ++i) {
            std::vector<int8_t> q((size_t) M * 2048); for (auto& v : q) v = (int8_t) (rng() >> 24);
            std::vector<unsigned short> d((size_t) M * 64); for (auto& v : d) v = (unsigned short) (0x1400 + (rng() >> 22));   // 0.001 .. 0.004
            s.q.push_back(up(q)), s.d.push_back((__half*) up(d));
        }
        std::vector<float> x((size_t) 5 * N); for (auto& v : x) v = ((int) (rng() >> 8) - (1 << 23)) * 1e-7f;
        s.X = up(x); CK(cudaMalloc(&s.Y, (size_t) s.n * 5 * M * 4));
        if (!only || only == 1) size<1>(B, s);
        if (!only || only == 2) size<2>(B, s);
        if (!only || only == 3) size<3>(B, s);
        if (!only || only == 4) size<4>(B, s);
        if (!only || only == 5) size<5>(B, s);
        for (auto* p : s.q) CK(cudaFree(p));
        for (auto* p : s.d) CK(cudaFree(p));
        CK(cudaFree(s.X)); CK(cudaFree(s.Y));
    }
}
