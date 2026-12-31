// mb_busy.cu: a copy of an expert half from RAM into the card while the card's kernels read their weights at full speed: the copy engine, a kernel that reads the RAM itself (blocks B),
// and what each costs the kernels. mb_busy [DEV] [NODE]
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s (%d)\n", #x, cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t H = 1824768;
// reads n bytes of p in fours of words, a lane every 16 bytes; much: rounds of arithmetic between two reads
__global__ void k_read(const uint4* p, size_t n16, int much, unsigned* out) {
    const size_t i0 = (size_t) blockIdx.x * 256 + threadIdx.x, st = (size_t) gridDim.x * 256;
    unsigned s = 0;
    for (size_t i = i0; i < n16; i += 4 * st) {
        uint4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = i + k * st < n16 ? p[i + k * st] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 4; ++k) s += v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
        float f = s;
        for (int k = 0; k < much; ++k) f = f * 1.0001f + 0.5f;
        s += f > 1e30f;
    }
    if (s == 0x12345678) *out = s;
}
__global__ void k_pull(uint4* d, const uint4* h, size_t n16) {   // the card reads the RAM itself
    const size_t i0 = (size_t) blockIdx.x * 256 + threadIdx.x, st = (size_t) gridDim.x * 256;
    for (size_t i = i0; i < n16; i += 2 * st) {
        const uint4 a = h[i], b = i + st < n16 ? h[i + st] : make_uint4(0, 0, 0, 0);
        d[i] = a;
        if (i + st < n16) d[i + st] = b;
    }
}
int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, node = argc > 2 ? atoi(argv[2]) : dev;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(node ? 4 : 0, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    CK(cudaSetDevice(dev));
    unsigned long mask = 1ul << node;
    syscall(SYS_set_mempolicy, 1, &mask, 64);
    const size_t big = 512ull << 20;
    uint4* p; CK(cudaMalloc(&p, big)); CK(cudaMemset(p, 1, big));
    uint8_t* d; CK(cudaMalloc(&d, 8 * H));
    unsigned* out; CK(cudaMalloc(&out, 4));
    uint8_t* h; CK(cudaMallocHost(&h, 64 * H)); std::memset(h, 1, 64 * H);
    cudaStream_t s, c; CK(cudaStreamCreate(&s)); CK(cudaStreamCreate(&c));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto load = [&](int blocks, int much, int n) { for (int i = 0; i < n; ++i) k_read<<<blocks, 256, 0, s>>>(p, big / 16, much, out); };
    // the kernels alone
    struct L { const char* what; int blocks, much; };
    for (const L& l : {L{"no kernel", 0, 0}, L{"reading at full speed", 448, 0}, L{"as many blocks, 16 rounds of arithmetic a read", 448, 16}, L{"112 blocks at full speed", 112, 0}, L{"56 blocks", 56, 0}, L{"arithmetic only, almost", 448, 400}}) {
        double alone = 0;
        if (l.blocks) {
            load(l.blocks, l.much, 2); CK(cudaStreamSynchronize(s));
            const double t0 = now(); load(l.blocks, l.much, 8); CK(cudaStreamSynchronize(s)); alone = (now() - t0) / 8;
            std::printf("%-48s alone %.0f GB/s\n", l.what, big / alone / 1e9);
        } else std::printf("%s\n", l.what);
        for (int kind : {0, 1, 2, 3, 4}) {   // the copy engine; a kernel of 4, 8, 16, 28 blocks
            const int bl[] = {0, 4, 8, 16, 28};
            const int reps = l.blocks ? std::max(4, (int) (0.05 / alone)) : 0;
            if (l.blocks) { CK(cudaEventRecord(e0, s)); load(l.blocks, l.much, reps); CK(cudaEventRecord(e1, s)); cudaStreamQuery(s); }
            usleep(500);
            int n = 0;
            const double t0 = now();
            double t = 0;
            for (; n < (l.blocks ? 400 : 100); n += 2) {
                for (int q = 0; q < 2; ++q) {
                    if (kind == 0) CK(cudaMemcpyAsync(d + (n + q) % 8 * H, h + (n + q) % 64 * H, H, cudaMemcpyHostToDevice, c));
                    else k_pull<<<bl[kind], 256, 0, c>>>((uint4*) (d + (n + q) % 8 * H), (const uint4*) (h + (n + q) % 64 * H), H / 16);
                }
                CK(cudaStreamSynchronize(c));
                t = now() - t0;
                if (l.blocks && cudaEventQuery(e1) == cudaSuccess) break;
            }
            CK(cudaStreamSynchronize(s));
            float ms = 0;
            if (l.blocks) CK(cudaEventElapsedTime(&ms, e0, e1));
            char w[64]; std::snprintf(w, sizeof w, kind ? "a kernel of %d blocks" : "the copy engine", bl[kind]);
            std::printf("    %-24s %6.1f us a copy (%5.2f GB/s, %d)", w, t / (n ? n : 1) * 1e6, n * H / t / 1e9, n);
            if (l.blocks) std::printf(", the kernels %.0f GB/s (%+.1f %% time)", big / (ms / reps * 1e-3) / 1e9, (ms / reps * 1e-3 / alone - 1) * 100);
            std::printf("\n");
        }
    }
}
