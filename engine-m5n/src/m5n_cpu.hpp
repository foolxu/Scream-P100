// m5n_cpu.hpp (29 Dec 2026): a written window's experts that are not in VRAM, computed by the processor next to the card that owns their half,
// straight from the RAM they wait in: the card's own bits (the same FMA chains, the same tree of sums, the same tanh), so nobody can tell where an
// expert ran. Before, their weights went over PCIe first: ~120 us an expert, and a window of three tokens waited a quarter of its time for them.
// AVX-512 (F, BW, DQ, VL), in 256-bit steps: a Xeon Bronze 3106 falls to 0.8 GHz under 512-bit products and holds 1.3 GHz under 256-bit ones
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace m5n {
constexpr int CX_LAT = 768, CX_FEC = 2048, CX_MAXT = 4, CX_MAXJ = 40;   // latents, a half's hidden units, a window's tokens, its picks
// relu(16 tanh(x / 16))^2 for x from 9.6 (below, it is a polynomial) to 144.17 (above, it is 256), a value for every float in between: there the card's tanh comes from its own
// tables (ex2.approx, rcp.approx), so the card fills this
constexpr uint32_t CX_T0 = 0x4119999Au, CX_T1 = 0x43102CB4u;
constexpr size_t CX_TAB = CX_T1 - CX_T0;

struct CpuJob {            // an expert's half and who picked it: lat[t[i]] -> out[row[i]]
    const uint8_t* half;
    int n, t[CX_MAXT], row[CX_MAXT];
};
constexpr int CX_RING = 6, CX_FLAGS = 64;   // batches a late thread may still be in, each with its rows and flags
class CpuExperts {
public:
    CpuExperts(std::vector<int> cpus, int threads, const float* tab);   // the caller is one of the threads (cpus[0]: its place, not touched here)
    ~CpuExperts();
    // the next batch's place r in the ring: its rows are out[r][CX_MAXJ][768], its flags flag[r][CX_FLAGS]
    int slot();
    // the other threads begin; back: the batch's place. out[r][row][768]: each pick's DOWN sums, not yet times its router weight. flag[r][row] becomes ticket when the row is there (the card waits
    // for it). The halves, out and flag stay for good: a thread that lost its core may still be at work when finish() is back
    int start(const CpuJob* jobs, int n, const float* lat, int T, float* out, volatile uint32_t* flag = nullptr, uint32_t ticket = 0);
    void finish();   // the caller helps with what is left, back when every row is out; nothing to do: at once
    void run(const CpuJob* jobs, int n, const float* lat, int T, float* out) { start(jobs, n, lat, T, out), finish(); }
    static bool supported();
    static void none(float* p, size_t n, uint32_t word);         // p[0 .. n) = word (n a multiple of 8)
    static bool wait(const float* p, size_t n, uint32_t word);   // until none of p[0 .. n) is word any more; false: not within ~2 s
    double busy_us = 0;      // start() to the last row, summed over the batches finish() has seen
    size_t batches = 0;
    double last_us = 0;      // the last batch alone
    std::atomic<size_t> again{0};   // tasks done a second time, their thread had lost its core
    // Linux keeps an "accessed" mark a 4 KB page in the page table. When RAM is short it takes the marks away from everything that is not used, page-locked or not, to see what is; the processor has to
    // write one back at its next read of the page, ~1.6 us each and ~400 pages a half: an expert's first use then took 200 us instead of 70 (bench/mb_abit.cpp), whatever the clock or the RAM.
    // touch(): the workers' cores read a byte of every page of p[0 .. n), beside whatever else runs; back at once. 22 GB: ~2 s if the marks are gone, 0.1 - 0.2 s if they are there
    void touch(const uint8_t* p, size_t n);
    bool touching() const { return tn_.load(std::memory_order_acquire) > 0; }
    double touch_ms() const { return tms_.load(); }   // the last whole pass
    void* work(size_t* bytes) const;   // its working memory, whole pages: to be locked by who can (an idle server's gets swapped out)
    static void warm();
    static inline int warm_every = 1000, warm_n = 32;   // pauses (~0.1 us each) between two bursts of 8 warm_n FMAs; 0: none
private:
    struct Work;
    Work* w_;
    std::vector<std::thread> th_, tt_;
    std::atomic<int> tn_{0};
    std::atomic<size_t> tat_{0};
    std::atomic<double> tms_{0};
    double tt0_ = 0;
    std::vector<int> cpus_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> quit_{false};
    std::atomic<int> asleep_{0};
    uint64_t next_ = 0;   // (these three: the caller only)
    int slot_ = -1;
    bool busy_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    int nt_;
    const float* tab_;
    void loop(int i);
    void part(Work& W, int me);
};
}   // namespace m5n
