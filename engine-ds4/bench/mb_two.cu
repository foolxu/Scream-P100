// mb_two.cu (23 Dec 2026): do independent products on two or three streams fill each other's tails? A launch's last blocks leave the SMs half empty, and on one stream
// the next launch waits for them. 24 products of T tokens x 4096 rows x 4096 columns, dealt to S streams. Prints TFLOPS.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_two bench/mb_two.cu && ./mb_two
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
int main() {
    const int R = 4096, C = 4096, L = 24;
    int8_t* q = dev<int8_t>((size_t) R * C);
    uint16_t* s = dev<uint16_t>((size_t) R * C / 32);
    __half* x = dev<__half>((size_t) 4096 * C);
    float *xs = dev<float>(4096), *y[3];
    for (float*& v : y) v = dev<float>((size_t) 4096 * R);
    cudaStream_t st[3];
    for (auto& v : st) CK(cudaStreamCreateWithFlags(&v, cudaStreamNonBlocking));
    for (int T : {256, 512, 1024, 2048, 4096}) {
        printf("T %4d:", T);
        for (int S : {1, 2, 3}) {
            double best = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                CK(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < L; ++i) k_gemm8<128, 32, 3><<<dim3(T / 128, R / BR8, 1), 128, 0, st[i % S]>>>(q, s, C, R, x, xs, 0, T, y[i % S], R, 0);
                CK(cudaDeviceSynchronize());
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            CK(cudaGetLastError());
            printf("  %d streams %5.2f", S, 2e-12 * T * R * C * L / best);
        }
        // the engine's groups: 128 tokens x 1024 rows, many launches a pass
        printf("\n");
    }
}
