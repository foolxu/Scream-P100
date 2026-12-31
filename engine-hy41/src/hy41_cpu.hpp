// hy41_cpu.hpp (24 Dec 2026): a processor computes the experts its card does not hold (hy41_shapes.h's halves, straight from RAM). AVX-512
// (F, BW, DQ, VL) or AVX2 (with FMA, F16C, BMI2). Inputs as 13-bit integers a token, the sums of 128 columns exact in int32, scaled and added in FP32
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "hy41_shapes.h"

#ifndef HY41_GS
#define HY41_GS 6          // strips of 16 rows a task: 6 for eight threads (8 was best for six)
#endif
struct CpuJob {            // one expert for the tokens that picked it
    const uint8_t* half;
    int n, t[TW];
    float w[TW];
    bool warm = false;     // its weights were on their way into the caches already (this and the rest: the caller's)
    int slot = -1;         // a copy is on its way to the card, into this slot, there in so many us and with this ticket
    float due = 0;
    unsigned ticket = 0;
};
class CpuExperts {
public:
    // The caller is one of the threads. idle: one more on the core behind theirs, which works only while nobody else wants that core (and so draws whatever
    // else Linux has to run away from the others')
    CpuExperts(std::vector<int> cpus, int threads, bool idle = false);
    ~CpuExperts();
    // A window's list: out[t][LAT] = sum over the jobs of w * expert(lat[t]) for t < T <= TW (0 where no job names t)
    void run(const CpuJob* jobs, int n, const float* lat, int T, float* out) { start(jobs, n, lat, T, out), finish(); }
    void start(const CpuJob* jobs, int n, const float* lat, int T, float* out);   // the other threads begin
    void finish();                                                                // and the caller joins them
    // The caches: each thread always takes the same rows of every expert first. warm: the threads begin to read the rows of experts that will probably be
    // asked for soon (the likeliest first), until start or the next warm; the caller reads its own until stop() is true. Returns how many it got through
    void warm(const uint8_t* const* halves, int n);
    template <class F> int warm_own(F&& stop) {
        const unsigned g = gen_.load(std::memory_order_relaxed);
        int e = 0;
        for (; e < nw_; ++e)
            for (int k = 0; k < WARM_STEPS; ++k) { if (stop() || gen_.load(std::memory_order_relaxed) != g) return e; touch(wl_[e].load(std::memory_order_relaxed), 0, k); }
        return e;
    }
    static constexpr int WARM = 16;
    // Somebody who has nothing else to do until stop() is true: number i, behind the threads of its own (a launcher whose launches are out)
    template <class F> void help(int i, F&& stop) {
        for (unsigned seen = 0, g;;) {
            while ((g = gen_.load(std::memory_order_acquire)) == seen) { if (stop()) return; __builtin_ia32_pause(); }
            seen = g;
            if ((g & 3) == AHEAD) {
                for (int e = 0; e < nw_; ++e) for (int k = 0; k < WARM_STEPS && gen_.load(std::memory_order_relaxed) == g; ++k) touch(wl_[e].load(std::memory_order_relaxed), i, k);
            } else if ((g & 3) == WINDOW) window(i, g);
        }
    }
    // a chunk's tokens (up to MOST): begin takes their inputs as the card's FP16 rows (k_rows16's order 1, times ls) and clears out, more adds experts
    static constexpr int MOST = 2048;
    void begin(const uint16_t* lat16, const float* ls, int T, float* out);
    void more(const CpuJob* jobs, int n);
    static bool supported();
    static inline int helpers = 1;                // (tests) 0: the threads of its own alone
    static inline std::atomic<long> again{0};    // tasks computed once more because Linux had put their thread aside
private:
    struct Work;
    Work* w_;
    std::vector<std::thread> th_;
    std::vector<int> cpus_;
    static constexpr int WARM_STEPS = 9 * HY41_GS;   // a thread's rows of an expert half, 4 KB each
    std::atomic<const uint8_t*> wl_[WARM] = {};
    std::atomic<int> nw_{0};
    enum { CHUNK, AHEAD, WINDOW };
    std::atomic<unsigned> gen_{0};       // 4 x number + what it is: a chunk's list, something to read ahead, a window's list
    std::atomic<int> done_{0};
    std::atomic<unsigned> open_{0};      // the window's list that is being worked at (0: none)
    static constexpr int MOST_THREADS = 16;
    struct alignas(64) Flag { std::atomic<int> v{0}; } puts_[MOST_THREADS];   // who is putting a result where it belongs
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    int nt_;
    void loop(int i, bool idle);
    void part(int me);
    void window(int me, unsigned g);
    void touch(const uint8_t* half, int me, int step) const;
    void next(int what);
    void go(const CpuJob* jobs, int n);
};
void pin_to(const std::vector<int>& cpus);
// For threads that help for a while: the cards' cores but the launchers' (empty: any). A new thread may run where the one that makes it may, and for the
// main thread that is card 0's launcher's core alone
extern std::vector<int> helper_cpus;
int least(const float* v, int n);   // where the smallest of v is (n a multiple of 16; -1: n = 0)
constexpr int NOT_YET = 0x7fc0dead;   // a number (a NaN) no card stores
// the k (up to 32) largest of sigmoid(logit) + bias, the largest first; the n logits (a multiple of 8, on a cache line) go back to NOT_YET. false: some are
// still NOT_YET, nothing is done
bool likely(float* logit, const float* bias, int n, int k, int* out);
