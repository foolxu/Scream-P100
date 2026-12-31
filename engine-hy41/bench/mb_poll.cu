// mb_poll.cu: what slows a copy from RAM into the card: kernels that ask the RAM for a flag again and again, kernels that ask a word in VRAM, writes of the other card into this one's
// memory, kernels that read VRAM; each alone and together. mb_poll [DEV]
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s (%d)\n", #x, cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t H = 1824768;
__global__ void k_host(const volatile unsigned* f, unsigned* out) { while (*f == 0) {} if (threadIdx.x == 99999) *out = 1; }   // every thread asks the RAM
__global__ void k_card(unsigned* f, const volatile unsigned* stop, int every) {   // one lane a warp asks the VRAM
    for (long long i = 1;; ++i) {
        const unsigned v = __shfl_sync(0xffffffffu, (threadIdx.x & 31) == 0 ? atomicOr(f, 0u) : 0u, 0);
        if (v) break;
        if (i % every == 0 && *stop) break;
    }
}
__global__ void k_read(const uint4* p, size_t n16, const volatile unsigned* stop, unsigned* out) {
    const size_t i0 = (size_t) blockIdx.x * 256 + threadIdx.x, st = (size_t) gridDim.x * 256;
    unsigned s = 0;
    for (int r = 0; r < 100000; ++r) {
        for (size_t i = i0; i < n16; i += 4 * st) {
            uint4 v[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = i + k * st < n16 ? p[i + k * st] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int k = 0; k < 4; ++k) s += v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
        }
        if (*stop) break;
    }
    if (s == 0x12345678) *out = s;
}
__global__ void k_send(float* peer, int words, const volatile unsigned* stop, int pause) {   // this card's kernel writes into the other's memory
    for (int r = 0; r < 100000000; ++r) {
        for (int i = threadIdx.x; i < words; i += blockDim.x) peer[i] = r;
        const long long t = clock64();
        while (clock64() - t < pause) {}
        if (*stop) break;
    }
}
int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, node = dev;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(node ? 4 : 0, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    unsigned long mask = 1ul << node;
    syscall(SYS_set_mempolicy, 1, &mask, 64);
    unsigned* stop; CK(cudaHostAlloc(&stop, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaSetDevice(dev));
    const size_t big = 256ull << 20;
    uint4* p; CK(cudaMalloc(&p, big)); CK(cudaMemset(p, 1, big));
    uint8_t* d; CK(cudaMalloc(&d, 8 * H));
    unsigned* w; CK(cudaMalloc(&w, 4096)); CK(cudaMemset(w, 0, 4096));
    float* in; CK(cudaMalloc(&in, 1 << 20));
    uint8_t* h; CK(cudaMallocHost(&h, 64 * H)); std::memset(h, 1, 64 * H);
    unsigned *ht, *tick; CK(cudaMallocHost(&ht, 1024)); CK(cudaMalloc(&tick, 4));
    cudaStream_t s[4], c; for (auto& x : s) CK(cudaStreamCreate(&x)); CK(cudaStreamCreate(&c));
    int can = 0; cudaDeviceCanAccessPeer(&can, 1 - dev, dev);
    cudaStream_t o = nullptr;
    if (can) { CK(cudaSetDevice(1 - dev)); CK(cudaDeviceEnablePeerAccess(dev, 0)); CK(cudaStreamCreate(&o)); CK(cudaSetDevice(dev)); }
    struct T { const char* what; int host, card, read, peer, pause; };
    for (const T& t : {T{"nothing beside", 0, 0, 0, 0, 0}, T{"1 block asks the RAM", 1, 0, 0, 0, 0}, T{"4 blocks ask the RAM", 4, 0, 0, 0, 0}, T{"16 blocks ask the RAM", 16, 0, 0, 0, 0}, T{"1 block asks the VRAM", 0, 1, 0, 0, 0}, T{"50 blocks ask the VRAM", 0, 50, 0, 0, 0},
                       T{"200 blocks read VRAM", 0, 0, 200, 0, 0}, T{"1 asks the RAM, 200 read VRAM", 1, 0, 200, 0, 0}, T{"the other card sends 12 KB now and then", 0, 0, 0, 3072, 100000}, T{"the other card sends all the time", 0, 0, 0, 3072, 0},
                       T{"1 asks the RAM, 200 read VRAM, the other sends now and then", 1, 0, 200, 3072, 100000}}) {
        if (t.peer && !can) continue;
        *(volatile unsigned*) stop = 0;
        CK(cudaMemset(w, 0, 4));
        if (t.host) k_host<<<t.host, 32, 0, s[0]>>>(stop, tick);
        if (t.card) k_card<<<t.card, 256, 0, s[1]>>>(w, stop, 64);
        if (t.read) k_read<<<t.read, 256, 0, s[2]>>>(p, big / 16, stop, tick);
        for (auto& x : s) cudaStreamQuery(x);
        if (t.peer) { CK(cudaSetDevice(1 - dev)); k_send<<<1, 1024, 0, o>>>(in, t.peer, stop, t.pause); cudaStreamQuery(o); CK(cudaSetDevice(dev)); }
        usleep(3000);
        const int R = 100;
        const double t0 = now();
        for (int i = 0; i < R; ++i) {
            CK(cudaMemcpyAsync(d + i % 8 * H, h + i % 64 * H, H, cudaMemcpyHostToDevice, c));
            CK(cudaMemcpyAsync(tick, ht, 4, cudaMemcpyHostToDevice, c));
        }
        CK(cudaStreamSynchronize(c));
        const double us = (now() - t0) / R * 1e6;
        *(volatile unsigned*) stop = 1;
        for (auto& x : s) CK(cudaStreamSynchronize(x));
        if (t.peer) CK(cudaStreamSynchronize(o));
        std::printf("  %-62s %6.1f us a copy\n", t.what, us);
    }
}
