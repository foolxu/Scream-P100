// mb_dots.cu (28 Dec 2026, 404 Engine): what the products of a pair of rows with T tokens cost when nothing has to be fetched: weights in registers, x in shared memory, a block of 20 warps an SM.
// 64 weights a lane (2 rows x 32 columns, k_w_mix4's di: 2 KB a warp), clocks a warp's portion on the whole SM. Bounds an SM: I2F 64 x 4 / 2 = 128, FFMA 64 T / 2 (and 8 for the weights' change), LDS.128 8 T x 4.
//   V 0: as in the kernels      1: the conversions left out (the word itself as a float)      2: x from registers       3: both
//   C: copies of the code in the loop (1: it stays in the first instruction cache; 8: ~30 KB of straight code)
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_dots mb_dots.cu
#include "mb_leap_fw.hpp"
#include "q4e_mix4.cuh"
template <int T, int V, int C, int DC, int WP> __global__ void __launch_bounds__(WP * 32) k_dots(float* out, uint32_t seed, int IT) {
    extern __shared__ __align__(16) float xs[]; const int tid = threadIdx.x, lane = tid & 31, ds = lane >> 3, dh = (lane >> 2) & 1, di4 = lane & 3;
    for (int i = tid; i < T * 1088; i += WP * 32) xs[i] = 1e-3f * i;
    __syncthreads();
    int4 dq[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) dq[i >> 1][i & 1] = make_int4(seed * (tid + 1), seed + tid * 77 + i, seed ^ (tid << 7), seed * 3 + i);
    float s[2][T], xr[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t) s[0][t] = s[1][t] = 0.f, xr[t][0] = seed * 1e-9f + t, xr[t][1] = seed * 2e-9f, xr[t][2] = 3e-9f * seed, xr[t][3] = tid;
    for (int it = 0; it < IT; ++it) {
        const float* const xb = xs + (4 * ds + 2 * dh) * 68 + 16 * di4 + 4 * (di4 >> 1);
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 f[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int4 q = dq[i][j]; const uint32_t u = (uint32_t) (k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w);
                        if (V & 1) f[i] = make_float4(__uint_as_float(u), __uint_as_float(u), __uint_as_float(u), __uint_as_float(u)); else f[i] = s8x4d<DC>(u);
                    }
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        float4 x4; if (V & 2) x4 = make_float4(xr[t][0], xr[t][1], xr[t][2], xr[t][3]); else x4 = *(const float4*) (xb + t * 1088 + j * 68 + 4 * k);
#pragma unroll
                        for (int i = 0; i < 2; ++i) fma4(s[i][t], f[i], x4);
                    }
                }
#pragma unroll
            for (int i = 0; i < 4; ++i) { int4& q = dq[i >> 1][i & 1]; q.x ^= it, q.y ^= it, q.z ^= it, q.w ^= it; }   // (new weights every turn, or ptxas converts them once: 16 issue slots)
        }
    }
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < T; ++t) a += s[0][t] + s[1][t];
    if (a == 1.2345f) out[0] = a;
}
template <int T, int V, int C, int DC, int WP> static void one(Bench& B, const char* nm) {
    const int IT = 512 / C; const float us = B.graph([&] { k_dots<T, V, C, DC, WP><<<56, WP * 32, (size_t) T * 1088 * 4, B.st>>>(B.sink, 5u, IT); }, 4);
    std::printf("T %d %-44s %2d warps, code x%d: %6.1f clocks a warp's 64 weights a lane (bounds: I2F 128, FFMA %d, LDS %d)\n", T, nm, WP, C, us * 1328. / (IT * C * WP), 32 * T, 32 * T);
}
template <int T> static void all(Bench& B) {
    one<T, 0, 1, 1, 20>(B, "I2F, x from shared memory"); one<T, 0, 8, 1, 20>(B, "I2F, x from shared memory"); one<T, 0, 1, 2, 20>(B, "DC 2, x from shared memory"); one<T, 0, 1, 0, 20>(B, "PRMT + FADD, x from shared memory");
    one<T, 1, 1, 1, 20>(B, "no conversion, x from shared memory"); one<T, 2, 1, 1, 20>(B, "I2F, x in registers"); one<T, 3, 1, 1, 20>(B, "FFMA alone"); one<T, 0, 1, 1, 10>(B, "I2F, x from shared memory"); one<T, 0, 8, 1, 10>(B, "I2F, x from shared memory");
}
int main() { Bench B; B.init(); all<1>(B); all<2>(B); all<3>(B); all<5>(B); }
