// mem_map: how fast a processor reads each piece of the experts' memory (DIMMs of different sizes: the end of a node's memory may lie on one channel alone)
// mem_map FILE FIRST_CPU OFFSET_GB SIZE_GB [PIECE_MB] [threads]
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    if (c < 5) return 1;
    const int c0 = atoi(v[2]), nt = c > 6 ? atoi(v[6]) : 6;
    const size_t off = (size_t) (atof(v[3]) * 1e9) / 4096 * 4096, n = (size_t) (atof(v[4]) * 1e9) / 4096 * 4096, piece = (size_t) (c > 5 ? atoi(v[5]) : 256) << 20;
    const int f = open(v[1], O_RDONLY);
    if (f < 0) return perror(v[1]), 1;
    const uint8_t* p = (const uint8_t*) mmap(nullptr, n, PROT_READ, MAP_SHARED | MAP_POPULATE, f, (off_t) off);
    if (p == MAP_FAILED) return perror("mmap"), 1;
    std::atomic<size_t> at{0};
    std::atomic<int> go{0}, done{0};
    std::vector<std::thread> th;
    const int np = (int) (n / piece);
    for (int i = 0; i < nt; ++i) th.emplace_back([&, i] {
        pin(c0 + (i < 4 ? i : i + 4));
        for (int k = 1; k <= np; ++k) {
            while (go.load(std::memory_order_acquire) < k) _mm_pause();
            const uint8_t* q = p + (size_t) (k - 1) * piece;
            for (size_t a; (a = at.fetch_add(1 << 18)) < piece;) {
                __m256i s = _mm256_setzero_si256();
                for (size_t o = a; o < a + (1 << 18); o += 64) { _mm_prefetch((const char*) q + o + 1536, _MM_HINT_T0); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i*) (q + o))); }
                volatile int sink = _mm256_extract_epi32(s, 0);
                (void) sink;
            }
            done.fetch_add(1);
        }
    });
    double sum = 0;
    for (int k = 1; k <= np; ++k) {
        done = 0, at = 0;
        const double t = now();
        go.store(k, std::memory_order_release);
        while (done.load() < nt) _mm_pause();
        const double d = now() - t;
        sum += d;
        std::printf("%4.0f%s", piece / d * 1e-9, k % 24 ? "" : "\n");
    }
    std::printf("\n%.1f GB/s in all\n", (double) np * piece / sum * 1e-9);
    for (auto& t : th) t.join();
}
