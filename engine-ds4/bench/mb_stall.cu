// mb_stall.cu (22 Dec 2026): does setting out a copy hold back the kernels of another stream? 6 dense products a round, a copy set out while they run
#include "../src/ds4_kern.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sys/mman.h>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
int main() {
    const int R = 4096, C = 4096, NM = 24;
    int8_t* q; uint16_t* s; float *x, *y; uint8_t* pool;
    CK(cudaMalloc(&q, (size_t) NM * R * C)); CK(cudaMalloc(&s, (size_t) NM * R * C / 16)); CK(cudaMalloc(&x, C * 4)); CK(cudaMalloc(&y, R * 4));
    const size_t HB = 4080000, NP = 256;
    CK(cudaMalloc(&pool, HB * NP)); CK(cudaMemset(q, 1, (size_t) NM * R * C)); CK(cudaMemset(s, 0, (size_t) NM * R * C / 16)); CK(cudaMemset(x, 0, C * 4));
    const size_t L = (HB * NP / (2 << 20) + 1) * (2 << 20);
    uint8_t* h = (uint8_t*) aligned_alloc(2 << 20, L);
    madvise(h, L, MADV_HUGEPAGE); std::memset(h, 1, L); CK(cudaHostRegister(h, L, 0));
    cudaStream_t a, b; CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    cudaEvent_t ev[8], cw, ce; for (auto& e : ev) CK(cudaEventCreate(&e)); CK(cudaEventCreateWithFlags(&cw, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ce, cudaEventDisableTiming));
    int m = 0;
    const char* names[] = {"no copy", "a copy set out before the products", "a copy set out during the first", "the same behind an event of the products' stream", "the same, with an event behind it", "the copy in 4 parts", "a copy to the host"};
    auto prod = [&](int shape) {
        const int8_t* qq = q + (size_t) (m % NM) * R * C; const uint16_t* ss = s + (size_t) (m % NM) * R * C / 32; ++m;
        switch (shape) {
            case 0: k_mvs<1, 4><<<128, 256, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            case 1: k_mvq<1, 4><<<128, 256, 0, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            case 2: k_mvs<1, 1><<<256, 512, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            case 3: k_mvs<1, 2><<<128, 512, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            case 4: k_mvs<1, 2><<<256, 256, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            case 5: k_mvs<1, 1><<<512, 256, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
            default: k_mvs<1, 4><<<64, 512, C * 4, a>>>(qq, ss, C, R, x, C, 0, y, R, 0); break;
        }
    };
    const char* shapes[] = {"x shared, 4 rows, 256", "4 rows, 256", "x shared, 1 row, 512", "x shared, 2 rows, 512", "x shared, 2 rows, 256", "x shared, 1 row, 256", "x shared, 4 rows, 512"};
    for (int shape = 0; shape < 7; ++shape)
        for (int mode : {0, 2, 6}) {
            double t[7] = {};
            const int n = 200;
            for (int i = 0; i < n; ++i) {
                uint8_t *d = pool + (size_t) (i % NP) * HB, *f = h + (size_t) (i * 7 % NP) * HB;
                if (mode == 1) CK(cudaMemcpyAsync(d, f, HB, cudaMemcpyHostToDevice, b));
                for (int k = 0; k < 7; ++k) {
                    CK(cudaEventRecord(ev[k], a));
                    if (k < 6) prod(shape);
                }
                if (mode == 6) { while (cudaEventQuery(ev[0]) == cudaErrorNotReady) __builtin_ia32_pause(); CK(cudaMemcpyAsync(f, d, HB, cudaMemcpyDeviceToHost, b)); }
                else if (mode >= 2) {
                    while (cudaEventQuery(ev[0]) == cudaErrorNotReady) __builtin_ia32_pause();
                    if (mode >= 3) { CK(cudaEventRecord(cw, a)); if (mode == 3) CK(cudaStreamWaitEvent(b, ev[0], 0)); else CK(cudaStreamWaitEvent(b, ev[0], 0)); }
                    if (mode < 5) CK(cudaMemcpyAsync(d, f, HB, cudaMemcpyHostToDevice, b));
                    else for (int p = 0; p < 4; ++p) CK(cudaMemcpyAsync(d + p * HB / 4, f + p * HB / 4, HB / 4, cudaMemcpyHostToDevice, b));
                    if (mode >= 4) CK(cudaEventRecord(ce, b));
                }
                CK(cudaStreamSynchronize(a)); CK(cudaStreamSynchronize(b));
                for (int k = 0; k < 6; ++k) { float e; CK(cudaEventElapsedTime(&e, ev[k], ev[k + 1])); t[k] += e; }
            }
            std::printf("%-24s %-32s", shapes[shape], names[mode]); double sum = 0;
            for (int k = 0; k < 6; ++k) std::printf(" %5.1f", t[k] / n * 1e3), sum += t[k] / n * 1e3;
            std::printf("  sum %.1f us\n", sum);
        }
}
