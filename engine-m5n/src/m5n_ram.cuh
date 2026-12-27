// m5n_ram.cuh (24 Dec 2026): RAM for the conversations that wait (plain) and for the picture encoder's weights (page-locked)
#pragma once
#include "m5n_kern.cuh"
#include <atomic>
#include <cstdio>
#include <functional>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace m5n {

inline size_t mem_available() {
    size_t kb = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char l[128];
        while (std::fgets(l, sizeof l, f))
            if (std::sscanf(l, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb * 1024;
}
// f(0) .. f(n - 1) on up to nt threads
inline void on_threads(size_t n, int nt, const std::function<void(size_t)>& f) {
    std::atomic<size_t> at{0};
    const auto run = [&] {
        for (size_t i; (i = at++) < n;) f(i);
    };
    std::vector<std::thread> th;
    for (int i = 1; i < nt && (size_t) i < n; ++i) th.emplace_back(run);
    run();
    for (auto& t : th) t.join();
}
// n bytes of plain RAM, there at once: written by fill, or touched by 8 threads (6 ms for 40 MB). nullptr: no memory. Not 2 MB pages: they come faster in free
// RAM, but with the page cache full of a model file the kernel moves memory about to make them (1.8 GB took 40 s)
inline uint8_t* ram_new(size_t n, const std::function<void(uint8_t*)>& fill = nullptr) {
    uint8_t* const p = (uint8_t*) mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == (uint8_t*) MAP_FAILED) return nullptr;
    madvise(p, n, MADV_NOHUGEPAGE);
    if (fill) fill(p);
    else on_threads((n + (1 << 20) - 1) >> 20, 8, [&](size_t i) {
        for (size_t o = i << 20; o < std::min(n, (i + 1) << 20); o += 4096) ((volatile uint8_t*) p)[o] = 0;
    });
    return p;
}
// the same page-locked: both cards copy from and to it by themselves. Slow in a process that has the experts page-locked: ~80 ms for 40 MB
inline uint8_t* ram_locked(size_t n, const std::function<void(uint8_t*)>& fill = nullptr) {
    uint8_t* const p = ram_new(n, fill);
    if (!p || cudaHostRegister(p, n, cudaHostRegisterPortable) == cudaSuccess) return p;
    cudaGetLastError();
    munmap(p, n);
    return nullptr;
}

}   // namespace m5n
