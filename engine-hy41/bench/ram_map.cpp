// ram_map GB [first cpu]: how fast each 256 MB of a processor's RAM is read by 6 threads (run it under numactl --membind; root: with physical addresses)
#include <immintrin.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>
#include <vector>
int main(int c, char** v) {
    const size_t CH = 256ull << 20, N = (size_t) (c > 1 ? atoi(v[1]) : 8) * 4;
    const int c0 = c > 2 ? atoi(v[2]) : 0, T = 6;
    char* p = (char*) mmap(nullptr, (N + 1) * CH, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    p = (char*) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1));
    madvise(p, N * CH, MADV_HUGEPAGE);
    std::vector<double> gb(N);
    std::atomic<int> at{0}, left{0};
    std::atomic<size_t> cur{0};
    std::atomic<long> sink{0};
    std::vector<std::thread> t;
    auto pin = [&](int i) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c0 + (i < 4 ? i : i + 4), &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); };
    { std::vector<std::thread> f; for (int i = 0; i < T; ++i) f.emplace_back([&, i] { pin(i); for (size_t k = i; k < N; k += T) memset(p + k * CH, 1, CH); }); for (auto& x : f) x.join(); }
    auto part = [&](int i, size_t k) {
        const char *a = p + k * CH + CH / 6 / 4096 * 4096 * i, *e = a + CH / 6 / 4096 * 4096;
        __m256i x = _mm256_setzero_si256();
        for (; a < e; a += 64) { _mm_prefetch(a + 1024, _MM_HINT_T0); x = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_load_si256((const __m256i*) a), _mm256_load_si256((const __m256i*) (a + 32)))); }
        sink += _mm256_extract_epi32(x, 0);
    };
    for (int i = 1; i < T; ++i) t.emplace_back([&, i] { pin(i); for (size_t k = 0; k < N; ++k) { while (at.load() <= (int) k) _mm_pause(); part(i, k), --left; } });
    pin(0);
    for (size_t k = 0; k < N; ++k) {
        left = T - 1;
        const auto t0 = std::chrono::steady_clock::now();
        at = (int) k + 1, part(0, k);
        while (left) _mm_pause();
        gb[k] = CH / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 1e9;
    }
    for (auto& x : t) x.join();
    const int pm = open("/proc/self/pagemap", O_RDONLY);
    std::map<long, std::pair<double, int>> by;   // a GB of physical addresses: the mean
    std::map<int, int> hist;
    for (size_t k = 0; k < N; ++k) {
        ++hist[(int) (gb[k] / 4) * 4];
        uint64_t e = 0;
        if (pm >= 0 && pread(pm, &e, 8, (uintptr_t) (p + k * CH) / 4096 * 8) == 8 && (e & ((1ull << 55) - 1))) { auto& b = by[(long) ((e & ((1ull << 55) - 1)) >> 18)]; b.first += gb[k], ++b.second; }
    }
    for (auto& h : hist) std::printf("%2d-%2d GB/s: %d x 256 MB\n", h.first, h.first + 4, h.second);
    for (auto& b : by) std::printf("%ld:%.0f ", b.first, b.second.first / b.second.second);
    std::printf("\n");
}
