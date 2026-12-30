// mb_icap.cu (28 Dec 2026, 404 Engine): how much code can go round in a window before every launch fetches it anew. K kernels of 16 KB of straight code each (their own code), launched one
// after another in a graph, round and round: the time a launch, by K. 56 blocks (an SM each) of 1, 8 and 16 warps. Then the same with 32 KB of loop-free code cut in 4 pieces of which a launch
// runs only the first (what lies unused in a kernel costs nothing?).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -o mb_icap mb_icap.cu
#include "mb_cold.hpp"
#include <utility>
template <int ID> __global__ void k_code(float* out, float c, float d, int stop) {
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = threadIdx.x + j + ID;
#pragma unroll
    for (int i = 0; i < 1500; ++i) f[i & 7] = fmaf(f[i & 7], c, d);
    if (stop) {
#pragma unroll
        for (int i = 0; i < 1500; ++i) f[i & 7] = fmaf(f[(i + 1) & 7], c, d);
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += f[j];
    if (s == 1.2345f + ID) out[0] = s;
}
template <int... I> static void launch(int k, int warps, cudaStream_t st, float* out, int stop, std::integer_sequence<int, I...>) { ((I == k ? (void) (k_code<I><<<56, warps * 32, 0, st>>>(out, 0.999f, 1e-3f, stop)) : (void) 0), ...); }
int main() {
    Bench B; B.init(); constexpr int KM = 20;
    for (int stop = 0; stop < 2; ++stop)
        for (int warps : {1, 8, 16}) {
            std::printf("%s, %2d warps a block:", stop ? "32 KB a launch" : "16 KB a launch (16 KB behind it not run)", warps);
            for (int K : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20}) {
                const float us = B.graph([&, i = 0]() mutable { launch(i++ % K, warps, B.st, B.sink, stop, std::make_integer_sequence<int, KM>{}); }, 20 * K);
                std::printf("  %d: %.2f", K, us);
            }
            std::printf(" us\n"); std::fflush(stdout);
        }
}
