// ram_bw [first cpu]: how fast a processor reads its RAM with 1 .. 7 threads (each its own part of 4 GB; run it under numactl --membind)
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/mman.h>
int main(int c, char** v) {
    const int c0 = c > 1 ? atoi(v[1]) : 0;
    const size_t N = 4ull << 30;
    char* p = (char*) mmap(nullptr, N + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    p = (char*) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1));
    madvise(p, N, MADV_HUGEPAGE), memset(p, 1, N);
    for (int pf : {0, 1024, 2048}) for (int n : {1, 2, 4, 6, 7, 8}) {
        std::atomic<int> go{0};
        std::vector<std::thread> t;
        std::atomic<long> sink{0};
        auto f = [&](int i) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(c0 + (i < 4 ? i : i + 4), &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            const char *a = p + N / n * i, *e = a + N / n / 64 * 64;
            a = (const char*) ((uintptr_t) a & ~63ull);
            for (volatile int k = 0; k < 100000000; ++k);
            ++go; while (go < n);
            __m256i x = _mm256_setzero_si256();
            for (; a < e; a += 64) { if (pf) _mm_prefetch(a + pf, _MM_HINT_T0); x = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_load_si256((const __m256i*) a), _mm256_load_si256((const __m256i*) (a + 32)))); }
            sink += _mm256_extract_epi32(x, 0);
        };
        for (int i = 1; i < n; ++i) t.emplace_back(f, i);
        std::chrono::steady_clock::time_point t0;
        std::thread w([&] { while (go < n) _mm_pause(); t0 = std::chrono::steady_clock::now(); });
        f(0);
        for (auto& x : t) x.join();
        const auto t1 = std::chrono::steady_clock::now();
        w.join();
        std::printf("prefetch %d, %d threads: %.1f GB/s\n", pf, n, N / std::chrono::duration<double>(t1 - t0).count() / 1e9);
    }
}
