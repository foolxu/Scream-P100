// mb_fma: what a P100 gives at its power limit: FP16 pair products from registers alone, then with the shared-memory reads of an 8 x 8 tile. Lasting load
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)
__device__ __forceinline__ __half2 h2(uint32_t v) { __half2 r; *(uint32_t*) &r = v; return r; }
template <int NT, int MODE> __global__ void __launch_bounds__(NT) k(uint32_t* out, uint32_t seed, int n) {   // MODE 0: registers; 1: operands from shared memory; 2: these and two barriers with a write each 32
    __shared__ __align__(16) uint32_t w[32][68], x[32][68];
    const int t = threadIdx.x;
    if (MODE) for (int i = t; i < 32 * 68; i += NT) w[i / 68][i % 68] = seed + i * 77, x[i / 68][i % 68] = seed + i * 33;
    __syncthreads();
    __half2 a[8][8];
    uint4 p0 = make_uint4(seed + t, seed ^ t, seed * 3 + t, seed + 5 * t), p1 = p0, q0 = p0, q1 = p0;
    p1.x ^= 0x01230123u, p1.w += 0x00110011u, q0.y ^= 0x03210321u, q0.z += 7, q1.x += 0x100, q1.w ^= 0x222u;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) a[i][j] = h2(0u);
    const int tg = (t >> 3 & 7) * 8, rg = (t & 7) * 8;
    for (int s = 0; s < n; ++s) {
        if (MODE == 2) {
            __syncthreads();
            for (int i = 0; i < 4; ++i) w[(i * 8 + s) & 31][t & 63] = p0.x + i, x[(i * 8 + s) & 31][t & 63] = q0.y;
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            if (MODE) p0 = *(const uint4*) &w[c][rg], p1 = *(const uint4*) &w[c][rg + 4], q0 = *(const uint4*) &x[c][tg], q1 = *(const uint4*) &x[c][tg + 4];
            const uint32_t u[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) a[i][j] = __hfma2(h2(u[i]), h2(v[j]), a[i][j]);
        }
    }
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) r ^= *(uint32_t*) &a[i][j];
    out[(blockIdx.x * NT + t) & 65535] = r;
}
template <int NT, int MODE> void run(const char* n, uint32_t* o) {
    const int G = 56 * 1024 / NT * (NT == 128 ? 1 : 1), N = 2000;
    const double fl = (double) G * NT * N * 32 * 64 * 4;
    auto t0 = std::chrono::steady_clock::now();
    double el = 0, last = 0;
    int c = 0, c1 = 0;
    while (el < 6) {
        k<NT, MODE><<<G, NT>>>(o, 0x38003800u, N);
        CK(cudaDeviceSynchronize());
        ++c, el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 3 && !c1) c1 = c, last = el;
    }
    std::printf("%s, blocks of %d: %.2f TFLOPS in the last 3 s\n", n, NT, fl * (c - c1) / (el - last) * 1e-12);
    std::fflush(stdout);
}
int main() {
    uint32_t* o;
    CK(cudaMalloc(&o, 65536 * 4));
    run<128, 0>("registers only", o), run<256, 0>("registers only", o);
    run<128, 1>("operands from shared memory", o), run<64, 1>("operands from shared memory", o), run<256, 1>("operands from shared memory", o);
    run<128, 2>("and barriers with writes", o), run<64, 2>("and barriers with writes", o);
}
