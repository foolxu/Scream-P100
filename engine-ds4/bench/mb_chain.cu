// mb_chain.cu (22 Dec 2026): what a copy to the card adds to a chain of launches: kernels of two lengths, with and without events between them
#include "../src/ds4_kern.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/mman.h>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
__global__ void k_nop(const float* a, float* b, int n) { if (n < 0) b[threadIdx.x] = a[threadIdx.x]; }
__global__ void k_spin(int us) { const long long t = clock64(); while (clock64() - t < us * 1328ll) {} }
// a copy by the card's own threads: at most blocks x threads x 16 U bytes on their way over PCIe at a time
template <int U>
__global__ void k_pull(const uint4* __restrict__ src, uint4* __restrict__ dst, int n) {
    const int step = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += U * step) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * step < n) v[u] = src[i + u * step];
#pragma unroll
        for (int u = 0; u < U; ++u) if (i + u * step < n) dst[i + u * step] = v[u];
    }
}
int main() {
    const size_t HB = 4080000, NP = 128, L = (HB * NP / (2 << 20) + 1) * (2 << 20);
    uint8_t *pool; float* x; CK(cudaMalloc(&pool, HB * NP)); CK(cudaMalloc(&x, 4096));
    uint8_t* h = (uint8_t*) aligned_alloc(2 << 20, L);
    madvise(h, L, MADV_HUGEPAGE); std::memset(h, 1, L); CK(cudaHostRegister(h, L, cudaHostRegisterMapped)); uint8_t* hd; CK(cudaHostGetDevicePointer((void**) &hd, h, 0));
    cudaStream_t a, b, c; CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking));
    cudaEvent_t e0, e1, en, ex; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreateWithFlags(&en, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ex, cudaEventDisableTiming));
    const char* modes[] = {"no copy", "one copy in flight", "a copy in 1/16ths, one a time (memcpys)", "1 block of 512, 16 B a thread", "1 block of 1024, 16 B", "1 block of 512, 32 B", "1 block of 1024, 32 B", "2 blocks of 1024, 32 B", "4 blocks of 1024, 32 B"};
    auto pull = [&](int m, const uint8_t* f, uint8_t* d) {
        const uint4* s4 = (const uint4*) (hd + (f - h)); uint4* d4 = (uint4*) d; const int n = (int) (HB / 16);
        switch (m) {
            case 3: k_pull<1><<<1, 512, 0, b>>>(s4, d4, n); break; case 4: k_pull<1><<<1, 1024, 0, b>>>(s4, d4, n); break;
            case 5: k_pull<2><<<1, 512, 0, b>>>(s4, d4, n); break; case 6: k_pull<2><<<1, 1024, 0, b>>>(s4, d4, n); break;
            case 7: k_pull<2><<<2, 1024, 0, b>>>(s4, d4, n); break; default: k_pull<2><<<4, 1024, 0, b>>>(s4, d4, n);
        }
    };
    for (int m = 1; m < 9; ++m) {   // how long a half takes
        if (m == 2) continue;
        cudaEvent_t c0, c1; CK(cudaEventCreate(&c0)); CK(cudaEventCreate(&c1)); CK(cudaEventRecord(c0, b));
        for (int i = 0; i < 100; ++i) { uint8_t *d = pool + (size_t) (i % NP) * HB, *f = h + (size_t) (i * 7 % NP) * HB; if (m == 1) CK(cudaMemcpyAsync(d, f, HB, cudaMemcpyHostToDevice, b)); else pull(m, f, d); }
        CK(cudaEventRecord(c1, b)); CK(cudaEventSynchronize(c1)); float e; CK(cudaEventElapsedTime(&e, c0, c1));
        std::printf("%-44s %.0f us a half, %.1f GB/s\n", modes[m], e * 10, HB / (e * 1e4) / 1e3 * 1.0);
    }
    const char* kinds[] = {"24 empty kernels", "24 empty kernels, an event after each", "24 empty kernels, a wait for another stream each 4", "24 kernels of 5 us", "24 kernels of 5 us, a timing event after each", "24 kernels of 5 us, a wait for another stream each 4"};
    static cudaEvent_t tev[24]; for (auto& e : tev) CK(cudaEventCreate(&e));
    for (int kind = 0; kind < 6; ++kind) {
        std::printf("%-54s", kinds[kind]);
        for (int mode = 0; mode < 9; ++mode) {
            double t = 0; const int n = 150;
            for (int i = 0; i < n; ++i) {
                CK(cudaEventRecord(e0, a)); k_spin<<<1, 32, 0, a>>>(60);   // so everything below is queued before the first runs
                uint8_t *d = pool + (size_t) (i % NP) * HB, *f = h + (size_t) (i * 7 % NP) * HB;
                if (mode == 1) CK(cudaMemcpyAsync(d, f, HB, cudaMemcpyHostToDevice, b));
                if (mode == 2) for (int p = 0; p < 16; ++p) CK(cudaMemcpyAsync(d + p * HB / 16, f + p * HB / 16, HB / 16, cudaMemcpyHostToDevice, b));
                if (mode > 2) pull(mode, f, d);
                for (int k = 0; k < 24; ++k) {
                    if (kind < 3) k_nop<<<1, 32, 0, a>>>(x, x, k); else k_spin<<<1, 32, 0, a>>>(5);
                    if (kind == 1) CK(cudaEventRecord(en, a));
                    if (kind == 4) CK(cudaEventRecord(tev[k], a));
                    if ((kind == 2 || kind == 5) && k % 4 == 3) { CK(cudaEventRecord(en, a)); CK(cudaStreamWaitEvent(c, en, 0)); k_nop<<<1, 32, 0, c>>>(x, x, k); CK(cudaEventRecord(ex, c)); CK(cudaStreamWaitEvent(a, ex, 0)); }
                }
                CK(cudaEventRecord(e1, a)); CK(cudaStreamSynchronize(a)); CK(cudaStreamSynchronize(b));
                float e; CK(cudaEventElapsedTime(&e, e0, e1)); t += e;
            }
            std::printf(" %7.1f", t / n * 1e3 - 60);
        }
        std::printf(" us\n");
    }
    for (int i = 0; i < 9; ++i) std::printf("column %d: %s\n", i + 1, modes[i]);
}
