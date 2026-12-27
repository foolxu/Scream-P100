// ds4_cpu.hpp (22 Dec 2026): the experts a written token misses, computed by the CPU from the halves in page-locked RAM while the cards
// compute theirs. An expert's 12.5 MB cross a PCIe x16 link as two 4 MB halves in ~0.34 ms; an AVX-512 desktop CPU reads and computes
// it whole in a third of that. Activations have 16 bits (a common step a token), more than the cards' FP16 pairs keep.
#pragma once
#include "ds4_quant.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace ds4 {

struct CpuExpert {
    const HalfFmt* f[2];      // the halves' formats
    const uint8_t* half[2];   // card 0's and card 1's half
    const float* x;           // the token's FFN input [EN]
    float w;                  // its weight
    int t;                    // its token's place in the window
};
// a token's input as the card writes it, tag << 16 | f16 bits, times scale -> f32; waits until every word has the tag
void take_x(const uint32_t* w, uint32_t tag, float scale, float* out);
extern const bool CPU_VNNI;   // the CPU's files were compiled for AVX-512 VNNI
class CpuExperts {
public:
    explicit CpuExperts(int threads);
    ~CpuExperts();
    static bool supported();   // compiled for AVX-512 F / BW / DQ / VL / VNNI, and the processor has them (else only with DS4_CPU_PLAIN=1)
    // y[t][EN] = the sum of token t's experts in their order here (sorted by t), for t < T; tokens without experts get zeros.
    // start() returns at once, wait() helps and returns when all is done
    void start(const CpuExpert* e, int n, int T, float* y);
    void wait();
    int threads() const { return (int) th_.size(); }
    std::atomic<int> spin_ms{60};   // a thread sleeps after this long without work
    bool bits8 = false;             // activations of 8 bits (a step each 256 values) instead of 16 (a step a token)
private:
    void loop(int id);
    void work();
    template <bool B8> void gu(int c);
    template <bool B8> void down(int c);
    void split(const float* x, int n, int i);
    std::vector<std::thread> th_;
    std::vector<CpuExpert> e_;
    std::vector<int> first_;          // [T + 1] the tokens' first experts
    std::vector<float> h_, st_;       // [expert][2 EH]; the steps of the split vectors: tokens, then experts
    std::vector<uint8_t> x_;          // their bytes: [vector][EN hi | EN lo]
    uint8_t* xb_ = nullptr;           // x_ from a cache line's start: a 64-byte load across two lines costs twice (an expert 0.45 ms instead of 0.29)
    int8_t* xhi(int i) { return (int8_t*) xb_ + (size_t) i * 2 * EN; }
    uint8_t* xlo(int i) { return xb_ + (size_t) i * 2 * EN + EN; }
    float* xst(int i) { return (float*) xlo(i); }   // (8 bits: the steps in the low bytes' place)
    std::vector<std::atomic<int>> left_;   // gate / up chunks an expert still has
    float* y_ = nullptr;
    int n_ = 0, T_ = 0, ngu_ = 0, ntot_ = 0;
    // a cache line each: whoever counts here must not take away the lines every thread reads
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> busy_{0};
    alignas(64) std::atomic<long> job_{0};
    alignas(64) char gap_[64];
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<int> asleep_{0};
};
}  // namespace ds4
