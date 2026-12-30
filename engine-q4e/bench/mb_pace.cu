// mb_pace.cu (28 Dec 2026, 404 Engine): rows of 2 KB streamed from the card's memory by warps that keep F loads of 512 bytes under way each (the next one is asked for when the F-th before
// it has come), and what one word from the L2 costs another warp meanwhile. 56 blocks of W such warps and one that asks for words. ROT: the warps take a row's four quarters in different
// orders (0: all begin with the first: at any moment most loads under way go to the same quarter of the 2 KB: are they spread over the memory's channels?)
//   Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_pace mb_pace.cu
#include "mb_cold.hpp"
#include "q4e_mix2.cuh"
using namespace q4e;
constexpr int ROWS = 6160;   // 12.3 MB
template <int F, int ROT>
__global__ void k_pace(const int8_t* q, unsigned* hot, unsigned* out, uint32_t z, int W, int probe) {
    __shared__ int left;
    __shared__ unsigned sum, cnt, mx;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x;
    if (tid == 0) left = W, sum = 0, cnt = 0, mx = 0;
    __syncthreads();
    if (w < W) {
        int4 a[8];
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = make_int4(0, 0, 0, 0);
#pragma unroll 1
        for (int i = w * 56 + b; i < ROWS / 2; i += W * 56) {
            const int rot = ROT ? (i / 56 + b) & 3 : 0;
            const int8_t* p[2] = {q + (size_t) 2 * i * 2048 + 16 * lane, q + (size_t) (2 * i + 1) * 2048 + 16 * lane};
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int m = (n - F) & 7;
                s ^= a[n].x ^ a[n].y ^ a[n].z ^ a[n].w;   // (what it held is used up)
                const int8_t* x = p[n & 1] + 512 * (((n >> 1) + rot) & 3);
                if (F < 8) x = m2_after(x, (uint32_t) a[m].x, z);
                a[n] = m2_ld4<0>(x);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) s ^= a[k].x ^ a[k].y ^ a[k].z ^ a[k].w;
        if (s == 0x7654321) out[0] = 1;
        if (lane == 0) atomicAdd(&left, -1);
    } else if (probe) {
        unsigned n = 0, t = 0, m = 0;
#pragma unroll 1
        while (*(volatile int*) &left > 0) {
            const unsigned t0 = m2_clock();
            const unsigned v = m2_cv(hot + b * 32 + lane);
            if (__any_sync(0xffffffffu, v == 0x7654321u)) break;   // its first use: the warp waits here
            const unsigned d = m2_clock() - t0;
            t += d, ++n, m = m > d ? m : d;
            m2_pause(200u);
        }
        if (lane == 0) out[4 * b + 1] = t, out[4 * b + 2] = n, out[4 * b + 3] = m;
    }
}
template <int F, int ROT> static void run(Bench& B, const int8_t* q, unsigned* hot, unsigned* out, int W) {
    CK(cudaMemset(out, 0, 56 * 16)); const float us = B.graph([&] { k_pace<F, ROT><<<56, (W + 1) * 32, 0, B.st>>>(q, hot, out, 0u, W, 0); }, 50), up = B.graph([&] { k_pace<F, ROT><<<56, (W + 1) * 32, 0, B.st>>>(q, hot, out, 0u, W, 1); }, 50);
    const auto v = down(out, 56 * 4); double t = 0, n = 0; unsigned m = 0; for (int b = 0; b < 56; ++b) t += v[4 * b + 1], n += v[4 * b + 2], m = std::max(m, v[4 * b + 3]);
    const float gb = ROWS * 2048.f / (us - 1.6f) * 1e-3f;
    std::printf("W %2d F %d %s: %6.2f us (%3.0f GB/s; a load %5.0f clocks on average)   with a warp that asks for words: %6.2f us, a word %5.0f clocks, at most %u\n", W, F, ROT ? "turned" : "in step", us, gb, (us - 1.6f) * 1328.f / (ROWS * 4.f / 56 / W / F), up, n ? t / n : 0., m); std::fflush(stdout);
}
int main() {
    Bench B; B.init(); std::vector<int8_t> r((size_t) ROWS * 2048); for (auto& x : r) x = (int8_t) rand(); const int8_t* q = up(r); unsigned *hot, *out; CK(cudaMalloc(&hot, 56 * 128)); CK(cudaMemset(hot, 0, 56 * 128)); CK(cudaMalloc(&out, 56 * 16));
    for (int W : {10, 18}) {
        run<1, 0>(B, q, hot, out, W); run<1, 1>(B, q, hot, out, W); run<2, 0>(B, q, hot, out, W); run<2, 1>(B, q, hot, out, W); run<3, 0>(B, q, hot, out, W); run<3, 1>(B, q, hot, out, W);
        run<4, 0>(B, q, hot, out, W); run<4, 1>(B, q, hot, out, W); run<8, 0>(B, q, hot, out, W); run<8, 1>(B, q, hot, out, W);
    }
    run<1, 0>(B, q, hot, out, 5); run<1, 1>(B, q, hot, out, 5); run<8, 1>(B, q, hot, out, 5); run<1, 0>(B, q, hot, out, 1); run<1, 1>(B, q, hot, out, 1); run<8, 1>(B, q, hot, out, 1);
}
