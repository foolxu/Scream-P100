// ds4_ram.hpp (23 Dec 2026): RAM by its speed. With DIMMs of different sizes only a part of a machine's RAM lies on all of its memory channels:
// of the 137 GB of the machine this was written on 55 GB read at 58 GB/s, 33 GB at 31 and 20 GB at 16. The experts take 93 GB, and what a
// token misses is bound by exactly this. So: take more pages than needed, time each, keep the fastest, the most used experts first.
#pragma once
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#ifndef MREMAP_MAYMOVE
#define MREMAP_MAYMOVE 1
#define MREMAP_FIXED 2
extern "C" void* mremap(void*, size_t, size_t, int, ...) noexcept;
#endif

namespace ds4 {
class RamBySpeed {
public:
    static constexpr size_t PG = (size_t) 2 << 20;
    uint8_t* base = nullptr;            // n pages, the fastest first
    size_t n = 0;
    std::vector<float> gbs;             // [n] what each was read at
    // stop: polled, true gives up. false: nothing is held
    bool make(size_t pages, size_t most, int nt, const std::function<bool()>& stop) {
        const size_t tot = std::max(pages, most);
        uint8_t* m = (uint8_t*) mmap(nullptr, (tot + 1) * PG, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) return false;
        uint8_t* p = up(m);
        madvise(p, tot * PG, MADV_HUGEPAGE);
        std::vector<float> sec(tot, 1e9f);
        bool ok = true;
        {
            std::atomic<size_t> at{0};
            std::vector<std::thread> t;
            for (int i = 0; i < nt; ++i) t.emplace_back([&] {
                for (size_t k; (k = at.fetch_add(16)) < tot && !stop();)
                    for (size_t q = k * PG; q < std::min(tot, k + 16) * PG; q += 4096) p[q] = 0;
            });
            for (auto& x : t) x.join();
        }
        if (!stop()) probe(p, tot, nt, sec, stop);
        if (stop()) ok = false;
        uint8_t* r = ok ? (uint8_t*) mmap(nullptr, (pages + 1) * PG, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0) : (uint8_t*) MAP_FAILED;
        if (r != MAP_FAILED) {
            const float best = quantile(sec, 0.05f);
            auto cls = [&](size_t k) { const float v = best / sec[k]; return v > 0.8f ? 0 : v > 0.65f ? 1 : v > 0.42f ? 2 : v > 0.32f ? 3 : 4; };
            std::vector<uint32_t> o;
            o.reserve(tot);
            for (int c = 0; c < 5; ++c) for (size_t k = 0; k < tot; ++k) if (cls(k) == c) o.push_back((uint32_t) k);
            uint8_t* b = up(r);
            gbs.resize(pages);
            for (size_t i = 0; i < pages && ok;) {   // whole runs at a time: every one is a mapping of its own
                size_t e = i + 1;
                while (e < pages && o[e] == o[e - 1] + 1) ++e;
                ok = mremap(p + (size_t) o[i] * PG, (e - i) * PG, (e - i) * PG, MREMAP_MAYMOVE | MREMAP_FIXED, b + i * PG) != MAP_FAILED;
                for (; i < e; ++i) gbs[i] = (float) (PG / 2) / sec[o[i]] * 1e-9f;
            }
            if (ok) base = b, n = pages;
            else munmap(r, (pages + 1) * PG);
        } else ok = false;
        munmap(m, (tot + 1) * PG);   // (what was not taken)
        return ok;
    }
private:
    static uint8_t* up(uint8_t* m) { return (uint8_t*) (((uintptr_t) m + PG - 1) & ~(uintptr_t) (PG - 1)); }
    static float quantile(std::vector<float> v, float q) {
        const size_t k = (size_t) (q * (float) (v.size() - 1));
        std::nth_element(v.begin(), v.begin() + (long) k, v.end());
        return v[k];
    }
    // the first half of every page read by nt threads together, the best of three rounds (between them everything else goes through the caches)
    static void probe(uint8_t* p, size_t tot, int nt, std::vector<float>& sec, const std::function<bool()>& stop) {
        alignas(64) std::atomic<long> job{0};
        alignas(64) std::atomic<int> done{0};
        alignas(64) std::atomic<bool> quit{false};
        std::atomic<long> sink{0};
        const size_t L = PG / 2, part = L / (size_t) nt / 64 * 64;
        auto read = [&](size_t k, int i) {
            const uint8_t* q = p + k * PG;
            uint64_t s = 0;
            for (size_t z = part * (size_t) i; z < (i == nt - 1 ? L : part * (size_t) (i + 1)); z += 64) s ^= *(const uint64_t*) (q + z);   // (a word a line)
            sink.fetch_add((long) s, std::memory_order_relaxed);
        };
        std::vector<std::thread> t;
        for (int i = 1; i < nt; ++i) t.emplace_back([&, i] {
            for (long seen = 0;;) {
                long j;
                while ((j = job.load(std::memory_order_acquire)) == seen) { if (quit.load(std::memory_order_relaxed)) return; __builtin_ia32_pause(); }
                seen = j, read((size_t) (j - 1) % tot, i), done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        for (int r = 0; r < 3; ++r)
            for (size_t k = 0; k < tot && ((k & 1023) || !stop()); ++k) {
                done.store(0, std::memory_order_relaxed);
                const double a = now();
                job.store((long) ((size_t) r * tot + k + 1), std::memory_order_release);
                read(k, 0);
                while (done.load(std::memory_order_acquire) < nt - 1) __builtin_ia32_pause();
                sec[k] = std::min(sec[k], (float) (now() - a));
            }
        quit = true;
        for (auto& x : t) x.join();
    }
};
}  // namespace ds4
