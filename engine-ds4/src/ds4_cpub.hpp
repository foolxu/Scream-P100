// ds4_cpub.hpp (23 Dec 2026): the CPU as a third device while a long text is read: whole experts for all their tokens at once. The experts'
// weights are unpacked from the page-locked RAM 32 rows x 512 columns at a time into the L1 cache (requantized to int8 with a step for every row's 512
// columns) and multiplied there by the tokens' 8-bit activations (a step each 512 values): AVX-512 VNNI, 32 rows x 12 tokens in registers.
#pragma once
#include "ds4_quant.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ds4 {

struct BatchExpert {
    const HalfFmt* f[NCARD];      // the shares' formats
    const uint8_t* half[NCARD];   // each card's share
    const int* pick;          // its picks: token * 6 + place, rising
    int n;
};
struct BatchJob {
    std::vector<BatchExpert> e;
    // the tokens' FFN inputs [t][EN] as step * (byte - 128), the steps [t][EN / 512], the picks' weights [t * 6 + place]
    const uint8_t* x = nullptr;
    const float *xs = nullptr, *w = nullptr;
    // the sums, f16: y[row[t]][EN] for the tokens t with row[t] >= 0
    const int* row = nullptr;
    int nrow = 0;
    uint16_t* y = nullptr;
};
class CpuBatch {
public:
    explicit CpuBatch(int threads);
    ~CpuBatch();
    static bool supported();   // (as CpuExperts)
    // jobs run in the order they come, several under way at once; submit returns the job's number
    long submit(BatchJob&& j);
    bool done(long id) const;
    void wait(long id) const;
    double busy_ms() const { return (double) busy_ns_.load() * 1e-6; }   // the threads' time in tasks, all together
    double macs() const { return (double) macs_.load(); }
    double experts() const { return (double) experts_.load(); }
    void use(int n) { use_ = std::max(1, std::min(n, (int) th_.size())); }   // so many threads take tasks
    int threads() const { return use_; }
private:
    static constexpr int RING = 8, GU = EN == 4096 ? 4 : (2304 / ((EH % 384 == 0) ? 384 : 192)), DN = EN / 256;   // tasks of 512 (V4.1: 384) hidden units (gate and up) and of 256 rows (down)
    struct Slot {
        BatchJob j;
        std::vector<uint8_t> h8_;                     // the hidden units as bytes [pick][NCARD EH], then their steps [pick][GU]
        uint8_t* h8 = nullptr;
        float* hs = nullptr;
        std::vector<size_t> at;                       // [expert] its first pick
        std::unique_ptr<std::atomic<int>[]> left;     // gate / up tasks an expert still has
        size_t nleft = 0;
        std::vector<int> task;                        // expert * 32 + task (gate / up, then down)
        std::vector<uint8_t> seen;                    // [row][DN]: written before
        std::atomic<int> lock[DN];
        alignas(64) std::atomic<int> next{0};
        alignas(64) std::atomic<int> left_all{0};
    } s_[RING];
    struct alignas(64) Pos { std::atomic<long> at{0}; };
    struct Work;
    void loop(int id);
    void gu(Slot& s, int e, int part, Work& w);
    void down(Slot& s, int e, int part, Work& w);
    std::vector<std::thread> th_;
    std::unique_ptr<Pos[]> pos_;
    alignas(64) std::atomic<long> n_{0};              // jobs submitted
    alignas(64) std::atomic<long> busy_ns_{0};
    std::atomic<long> macs_{0}, experts_{0};
    std::atomic<int> use_{0};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};
}  // namespace ds4
