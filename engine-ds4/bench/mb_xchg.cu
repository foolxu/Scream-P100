// mb_xchg.cu (22 Dec 2026): what a window's exchange between the two cards costs, us an exchange in a chain where every step needs the other
// card's words of the step before: a float a word (tag 32 bits), two floats of 24 bits a word (tag 16), three floats in 16 bytes.
// mb_xchg
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
typedef unsigned long long u64;
constexpr int N = 4096;
#ifndef ROW
#define ROW 1   // 2: the rows of two values a word one behind the other
#endif
template <int D> __device__ __forceinline__ u64 wait8(const volatile u64* p, unsigned tag, int sh) {
    u64 w = *p; const long long t0 = clock64();
    while ((unsigned) (w >> sh) != tag) { if (D) { const long long t1 = clock64(); while (clock64() - t1 < D); } w = *p; if (clock64() - t0 > 4000000000LL) __trap(); }
    return w;
}
__device__ __forceinline__ unsigned f24(float v) { const unsigned u = __float_as_uint(v); return (u >> 8) + ((u >> 7) & 1); }
// send: y -> the other card; blocks of B threads
template <int MODE> __global__ void k_send(const float* __restrict__ y, u64* __restrict__ to, unsigned tag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; const size_t t = blockIdx.y;
    if (MODE == 0) to[t * N + i] = (u64) tag << 32 | __float_as_uint(y[t * N + i]);
    if (MODE == 1) { if (i < N / 2) to[t * N / ROW + i] = (u64) (tag & 0xffff) << 48 | (u64) f24(y[t * N + 2 * i + 1]) << 24 | f24(y[t * N + 2 * i]); }
    if (MODE == 2) { if (3 * i < N) { const float* p = y + t * N + 3 * i; ((uint4*) (to + t * N))[i] = make_uint4(__float_as_uint(p[0]), 3 * i + 1 < N ? __float_as_uint(p[1]) : 0, 3 * i + 2 < N ? __float_as_uint(p[2]) : 0, tag); } }
}
template <int MODE, int D> __global__ void __launch_bounds__(1024) k_recv(const float* __restrict__ mine, u64* __restrict__ in, unsigned tag, float* __restrict__ out) {
    const size_t t = blockIdx.x; const int id = threadIdx.x;
    if (MODE == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int i = id + 1024 * j; out[t * N + i] = (mine[t * N + i] + __uint_as_float((unsigned) wait8<D>(in + t * N + i, tag, 32))) * 0.5f; }
    }
    if (MODE == 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { const int i = id + 1024 * j; const u64 w = wait8<D>(in + t * N / ROW + i, tag & 0xffff, 48);
            out[t * N + 2 * i] = (mine[t * N + 2 * i] + __uint_as_float((unsigned) w << 8)) * 0.5f, out[t * N + 2 * i + 1] = (mine[t * N + 2 * i + 1] + __uint_as_float((unsigned) (w >> 24) << 8)) * 0.5f; }
    }
    if (MODE == 2) {
        for (int i = id; 3 * i < N; i += 1024) { const volatile u64* p = in + t * N + 2 * i; const u64 hi = wait8<D>(p + 1, tag, 32), lo = p[0]; const float v[3] = {__uint_as_float((unsigned) lo), __uint_as_float((unsigned) (lo >> 32)), __uint_as_float((unsigned) hi)};
#pragma unroll
            for (int k = 0; k < 3; ++k) if (3 * i + k < N) out[t * N + 3 * i + k] = (mine[t * N + 3 * i + k] + v[k]) * 0.5f; }
    }
}
static float* A[2][2]; static u64* in[2]; static cudaStream_t s[2]; static unsigned tag = 1, ring_n = 4;
template <int MODE, int D> static float run(int T, int B, int steps) {
    float best = 1e9;
    for (int r = 0; r < 4; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; ++i, ++tag) for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            const size_t ring = (size_t) (tag % ring_n) * 4 * N;
            k_send<MODE><<<dim3(N / B, T), B, 0, s[c]>>>(A[c][i & 1], in[1 - c] + ring, tag);
            k_recv<MODE, D><<<T, 1024, 0, s[c]>>>(A[c][i & 1], in[c] + ring, tag, A[c][1 - (i & 1)]);
        }
        for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(s[c])); CK(cudaGetLastError()); }
        best = std::min(best, std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t0).count() / steps);
    }
    return best;
}
int main() {
    if (std::getenv("RING")) ring_n = (unsigned) std::atoi(std::getenv("RING"));
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c)); CK(cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking)); CK(cudaDeviceEnablePeerAccess(1 - c, 0));
        for (int k = 0; k < 2; ++k) CK(cudaMalloc(&A[c][k], 4 * N * 4));
        const size_t big = std::max<size_t>(4 * 4 * N * 8, (size_t) (std::getenv("IN_MIB") ? std::atoi(std::getenv("IN_MIB")) : 0) << 20); CK(cudaMalloc(&in[c], big)); CK(cudaMemset(in[c], 0, big));
        std::vector<float> h(4 * N); for (int i = 0; i < 4 * N; ++i) h[i] = (float) (i % 97) * 0.01f + (float) c;
        CK(cudaMemcpy(A[c][0], h.data(), 4 * N * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(A[c][1], 0, 4 * N * 4));
    }
    std::printf("us an exchange (send + receive), a float a word | two of 24 bits a word; rows %d apart; cycles between polls: 0 50 200 500 1000 2000\n", N / ROW);
    for (int T = 1; T <= 4; ++T) {
        const int B = 256, n = 500;
        std::printf("%d tokens   %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f", T, run<0, 0>(T, B, n), run<0, 50>(T, B, n), run<0, 200>(T, B, n), run<0, 500>(T, B, n), run<0, 1000>(T, B, n), run<0, 2000>(T, B, n));
        std::printf(" | %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n", run<1, 0>(T, B, n), run<1, 50>(T, B, n), run<1, 200>(T, B, n), run<1, 500>(T, B, n), run<1, 1000>(T, B, n), run<1, 2000>(T, B, n));
    }
    std::vector<float> x(N), y(N); CK(cudaSetDevice(0)); CK(cudaMemcpy(x.data(), A[0][0], N * 4, cudaMemcpyDeviceToHost)); CK(cudaSetDevice(1)); CK(cudaMemcpy(y.data(), A[1][0], N * 4, cudaMemcpyDeviceToHost));
    double w = 0; for (int i = 0; i < N; ++i) w = std::max(w, (double) std::abs(x[i] - y[i]) / std::abs(x[i])); std::printf("the cards agree to %.1e (relative)\n", w);
}
