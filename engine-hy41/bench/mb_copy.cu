// mb_copy.cu: how long a copy of an expert half from RAM into the card takes: from which kind of memory, with the tickets behind each, with the processor reading beside.
// mb_copy [DEV] [NODE] [GB] [HELD]: cores 8 of the node read their own memory for the last lines; HELD: a memory file (bench/hold.py) to copy from as well
#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <emmintrin.h>
#define CK(x) do { cudaError_t e = (x); if (e) { std::printf("%s: %s (%d)\n", #x, cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t H = 1824768;
static volatile int sink[8];
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, node = argc > 2 ? atoi(argv[2]) : dev;
    const size_t n = (size_t) ((argc > 3 ? atof(argv[3]) : 1.0) * 1e9 / H);
    const int cores[2][8] = {{0, 1, 2, 3, 8, 9, 10, 11}, {4, 5, 6, 7, 12, 13, 14, 15}};
    pin(cores[node][0]);
    CK(cudaSetDevice(dev));
    unsigned long mask = 1ul << node;
    syscall(SYS_set_mempolicy, 1 /*preferred*/, &mask, 64);
    uint8_t* d; CK(cudaMalloc(&d, 4 * H));
    unsigned* tick; CK(cudaMalloc(&tick, 4));
    unsigned* ht; CK(cudaMallocHost(&ht, 1024));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    std::vector<std::pair<const char*, uint8_t*>> kinds;
    uint8_t* a; CK(cudaMallocHost(&a, n * H)); std::memset(a, 1, n * H); kinds.push_back({"the driver's pages", a});
    const size_t len = (n * H + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    uint8_t* b = (uint8_t*) mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(b, len, MADV_NOHUGEPAGE); std::memset(b, 1, len); CK(cudaHostRegister(b, len, 0)); kinds.push_back({"own pages of 4 KB", b});
    uint8_t* h = (uint8_t*) aligned_alloc(2 << 20, len);
    madvise(h, len, MADV_HUGEPAGE); std::memset(h, 1, len); CK(cudaHostRegister(h, len, 0)); kinds.push_back({"own huge pages", h});
    const int fd = memfd_create("mb", 0);
    if (ftruncate(fd, len)) return 1;
    uint8_t* m = (uint8_t*) mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    std::memset(m, 1, len); CK(cudaHostRegister(m, len, 0)); kinds.push_back({"a memory file", m});
    size_t held = 0;
    if (argc > 4) {   // all of it registered, copies from anywhere in it
        const int hf = open(argv[4], O_RDWR);
        if (hf < 0) { std::perror(argv[4]); return 1; }
        const size_t all = lseek(hf, 0, SEEK_END) / (2 << 20) * (2 << 20);
        uint8_t* q = (uint8_t*) mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_SHARED, hf, 0);
        const double t0 = now();
        const size_t part = argc > 5 ? (size_t) (atof(argv[5]) * 1e9) / (2 << 20) * (2 << 20) : all;   // registered in pieces of so many GB
        for (size_t o = 0; o < all; o += part) CK(cudaHostRegister(q + o, std::min(part, all - o), 0));
        std::printf("held: %.1f GB registered in %.1f s\n", all / 1e9, now() - t0);
        held = all / H - 1, kinds.clear(), kinds.push_back({"the held file, all", q});
    }
    std::mt19937 rnd(1);
    std::atomic<int> on{0}, quit{0};
    std::atomic<long> bytes{0};
    std::vector<std::thread> th;
    for (int i = 1; i < 7; ++i) th.emplace_back([&, i] {   // six cores read random halves: 1 all the time, 2 in bursts
        pin(cores[node][i]);
        std::mt19937 r(i);
        while (!quit) {
            if (!on) { _mm_pause(); continue; }
            const uint8_t* p = b + (r() % n) * H;
            __m128i x = _mm_setzero_si128();
            for (size_t o = (i - 1) * (H / 6) / 64 * 64, e = o + H / 6; o + 64 <= e; o += 64) x = _mm_xor_si128(x, _mm_loadu_si128((const __m128i*) (p + o)));
            sink[i] = _mm_cvtsi128_si32(x), bytes += H / 6;
        }
    });
    auto run = [&](const char* what, uint8_t* src, bool ticket, int load) {
        const int R = 300;
        std::vector<int> o(R);
        for (int& x : o) x = rnd() % (held ? held : n);
        on = load; if (load) usleep(2000);
        CK(cudaStreamSynchronize(s));
        bytes = 0;
        const double t0 = now();
        for (int i = 0; i < R; ++i) {
            CK(cudaMemcpyAsync(d + (i & 3) * H, src + (size_t) o[i] * H, H, cudaMemcpyHostToDevice, s));
            if (ticket) CK(cudaMemcpyAsync(tick, ht + (i & 255), 4, cudaMemcpyHostToDevice, s));
        }
        const double t1 = now();
        CK(cudaStreamSynchronize(s));
        const double t = now() - t0;
        std::printf("  %-22s%s%s: %.1f us a copy (%.2f GB/s), the calls %.1f us", what, ticket ? ", tickets" : "", load ? ", six cores read beside" : "", t / R * 1e6, R * H / t / 1e9, (t1 - t0) / R * 1e6);
        if (load) std::printf(", they %.1f GB/s", bytes / t / 1e9);
        std::printf("\n");
        on = 0;
        // one at a time
        if (!load) {
            double sum = 0;
            for (int i = 0; i < 50; ++i) { const double q = now(); CK(cudaMemcpyAsync(d, src + (size_t) o[i] * H, H, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); sum += now() - q; }
            std::printf("  %-22s one at a time: %.1f us\n", what, sum / 50 * 1e6);
        }
    };
    std::printf("card %d, node %d, %zu halves\n", dev, node, n);
    for (auto& k : kinds) run(k.first, k.second, false, 0), run(k.first, k.second, true, 0), run(k.first, k.second, true, 1);
    on = 1; usleep(1000); bytes = 0; const double q = now(); usleep(20000); std::printf("  six cores alone: %.1f GB/s\n", bytes / (now() - q) / 1e9); on = 0;
    quit = 1; for (auto& t : th) t.join();
}
