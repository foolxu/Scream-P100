// mb_reg.cu GB (30 Dec 2026): the experts' RAM as cudaHostAlloc's shared pages (Linux takes them out of the page table when RAM is short, although they are locked) or as private pages of our own that are
// registered (a private page that is locked is left where it is): how long each takes, a card's copies of halves out of it, a kernel that reads columns straight out of it
#include <cuda_runtime.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t H = 1671168;
__global__ void k_cols(const unsigned* p, unsigned* o) {   // 288 columns of 384 bytes, a thread 4 bytes of 3 of them
    const int t = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned s = 0;
    for (int c = 0; c < 3; ++c) s += p[((blockIdx.x * 3 + c) * 21 % 2048) * 96 + threadIdx.x];
    o[t] = s;
}
int main(int, char** v) {
    const size_t n = (size_t) (atof(v[1]) * 1024) * 1048576 / H * H; const int card = 0;
    CK(cudaSetDevice(card)); char bus[32]; CK(cudaDeviceGetPCIBusId(bus, 32, card)); for (char* q = bus; *q; ++q) *q = (char) tolower(*q);
    int node = 0; { char f[128]; snprintf(f, sizeof f, "/sys/bus/pci/devices/0000:%s/numa_node", strchr(bus, ':') + 1); if (FILE* h = fopen(f, "r")) { if (fscanf(h, "%d", &node) != 1) node = 0; fclose(h); } }
    uint8_t* d = nullptr; unsigned* o = nullptr; CK(cudaMalloc(&d, H * 4)); CK(cudaMalloc(&o, 65536 * 4)); cudaStream_t st; CK(cudaStreamCreate(&st));
    const unsigned long mask = 1ul << node; syscall(SYS_set_mempolicy, MPOL_BIND, &mask, 64ul);
    for (int k = 0; k < 6; ++k) {
        const int way = k % 3; uint8_t* p = nullptr; double t0 = ms(), ta = 0, tw = 0, tr = 0;
        if (way == 0) { CK(cudaHostAlloc((void**) &p, n, cudaHostAllocPortable)); ta = ms() - t0; }
        else { p = (uint8_t*) mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) return 1; madvise(p, n, way == 1 ? MADV_NOHUGEPAGE : MADV_HUGEPAGE); madvise(p, n, MADV_RANDOM); syscall(SYS_mbind, p, n, MPOL_BIND, &mask, 64ul, 0u); }
        t0 = ms(); { std::vector<std::thread> th; for (int i = 0; i < 6; ++i) th.emplace_back([&, i] { memset(p + n / 6 * i, i + 1, n / 6); }); for (auto& t : th) t.join(); } tw = ms() - t0;
        if (way) { t0 = ms(); CK(cudaHostRegister(p, n, cudaHostRegisterPortable)); tr = ms() - t0; }
        std::mt19937 g(5); const size_t m = n / H; double c1 = 1e9, k1 = 1e9;
        for (int r = 0; r < 5; ++r) { t0 = ms(); for (int i = 0; i < 200; ++i) CK(cudaMemcpyAsync(d + (i & 3) * H, p + (g() % m) * H, H, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); c1 = std::min(c1, ms() - t0); }
        unsigned* q = nullptr; CK(cudaHostGetDevicePointer((void**) &q, p, 0));
        for (int r = 0; r < 5; ++r) { t0 = ms(); for (int i = 0; i < 200; ++i) k_cols<<<96, 96, 0, st>>>((const unsigned*) ((uint8_t*) q + (g() % m) * H), o); CK(cudaStreamSynchronize(st)); k1 = std::min(k1, ms() - t0); }
        long rss = 0, hp = 0; { FILE* f = fopen("/proc/self/smaps", "r"); char l[512]; bool in = false; while (fgets(l, sizeof l, f)) { unsigned long long a, b; long x; if (sscanf(l, "%llx-%llx ", &a, &b) == 2 && strchr(l, '-') < l + 20) in = a <= (unsigned long long) p && (unsigned long long) p < b; else if (in && sscanf(l, "Rss: %ld", &x) == 1) rss = x; else if (in && sscanf(l, "AnonHugePages: %ld", &x) == 1) hp = x; } fclose(f); }
        printf("%-34s %.1f GiB: allocated %6.0f ms, written %6.0f, registered %6.0f | a half over the bus %.2f GB/s | columns by a kernel %.1f us | mapped %ld MB, in 2 MB pages %ld\n", way == 0 ? "cudaHostAlloc" : way == 1 ? "own pages, 4 KB" : "own pages, 2 MB where there are any", n / 1073741824., ta, tw, tr, 200. * H / c1 / 1e6, k1 * 5, rss / 1024, hp / 1024); fflush(stdout);
        t0 = ms(); if (way == 0) CK(cudaFreeHost(p)); else { CK(cudaHostUnregister(p)); munmap(p, n); } if (k < 3) printf("   given back in %.0f ms\n", ms() - t0);
    }
}
