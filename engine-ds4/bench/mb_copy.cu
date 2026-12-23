// mb_copy.cu (22 Dec 2026): a dense product (4096 x 4096, Q8_0) alone, beside copies of 4 MB halves to the card, and beside another small kernel
#include "../src/ds4_kern.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sys/mman.h>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const int R = 4096, C = 4096, NM = 24;   // several matrices: nothing stays in the L2
    int8_t* q; uint16_t* s; float *x, *y; uint8_t* pool;
    CK(cudaMalloc(&q, (size_t) NM * R * C)); CK(cudaMalloc(&s, (size_t) NM * R * C / 16)); CK(cudaMalloc(&x, C * 4)); CK(cudaMalloc(&y, R * 4));
    const size_t HB = 4080000, NP = 256;
    CK(cudaMalloc(&pool, HB * NP));
    CK(cudaMemset(q, 1, (size_t) NM * R * C)); CK(cudaMemset(s, 0, (size_t) NM * R * C / 16)); CK(cudaMemset(x, 0, C * 4));
    uint8_t *h0, *h1;
    CK(cudaHostAlloc((void**) &h0, HB * NP, 0));
    h1 = (uint8_t*) aligned_alloc(2 << 20, (HB * NP / (2 << 20) + 1) * (2 << 20));
    madvise(h1, HB * NP, MADV_HUGEPAGE); memset(h1, 1, HB * NP); memset(h0, 1, HB * NP);
    CK(cudaHostRegister(h1, HB * NP, 0));
    cudaStream_t a, b;
    CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto mv = [&](int n) {
        CK(cudaEventRecord(e0, a));
        for (int i = 0; i < n; ++i) k_mvq<1, 4><<<(R + 31) / 32, 256, 0, a>>>(q + (size_t) (i % NM) * R * C, s + (size_t) (i % NM) * R * C / 32, C, R, x, C, 0, y, R, 0);
        CK(cudaEventRecord(e1, a));
    };
    auto ms = [&] { CK(cudaEventSynchronize(e1)); float t; CK(cudaEventElapsedTime(&t, e0, e1)); return t; };
    for (int rep = 0; rep < 2; ++rep) {
        mv(400); const float t0 = ms();
        std::printf("alone: %.1f us\n", t0 / 400 * 1e3);
        for (int big = 0; big < 2; ++big)
            for (size_t part : {HB, HB / 4, HB / 16}) {
                const double w0 = now();
                const int nc = 80;
                cudaEvent_t c1; CK(cudaEventCreate(&c1));
                for (int i = 0; i < nc; ++i) for (size_t o = 0; o < HB; o += part) CK(cudaMemcpyAsync(pool + (size_t) i * HB + o, (big ? h1 : h0) + (size_t) i * HB + o, std::min(part, HB - o), cudaMemcpyHostToDevice, b));
                CK(cudaEventRecord(c1, b));
                mv(400);
                CK(cudaEventSynchronize(c1)); const double w1 = now();
                const float t = ms();
                std::printf("beside copies of %4zu KB (%s pages): %.1f us; a half in %.0f us\n", part >> 10, big ? "2 MiB" : "4 KiB", t / 400 * 1e3, (w1 - w0) / nc * 1e6);
                CK(cudaDeviceSynchronize());
            }
    }
}
