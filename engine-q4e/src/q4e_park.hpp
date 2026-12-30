// q4e_park.hpp (29 Dec 2026): the parked conversations' memory in pieces, and the copies between plain memory by several threads.
// Until now a parked conversation was one run of bytes in a pool of 12 GB a card: whenever no gap took the next one, the whole pool was moved together (0.4 to 3.5 s before a reply; on our
// server 1,371 of 3,639 parkings), one thread copied both cards' parts one after the other (3.5 GB/s: 1 s for 123k tokens), and every turn copied the whole conversation again. Now:
//   - a conversation is a list of pieces of PARK_POS positions (each layer's K, V, raw and pooled keys of those positions) and a few pieces with its recurrent states. Any free piece will do;
//   - a conversation that goes on from a parked one shares its pieces and adds only the new positions; so do a branch and an older form of it (a piece goes back when the last one lets it go);
//   - each card's copies run on several threads of the processor beside it (Q4E_PARK_THREADS a card; 8, or half of the machine's)
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sched.h>   // sched_setaffinity: the copy threads on a card's NUMA node (POSIX only; Windows has no /sys)
#endif
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>   // (nvcc 12.4 does not read all of immintrin.h of GCC 13)
#endif
namespace q4e {

constexpr int PARK_POS = 512;   // positions a piece (a multiple of 4: the pooled keys are a block of 4 positions each)

// the pools' pieces: piece i of card c lies at its pool + i * bytes
struct ParkPool {
    struct Ref {   // back on the free list when the last conversation lets go
        int id, top = 0;   // top: the position its rows go up to (the next one may be written behind it by one conversation only: the first that goes on)
        ParkPool* pool;
        Ref(int i, ParkPool* p) : id(i), pool(p) {}
        Ref(const Ref&) = delete;
        Ref& operator=(const Ref&) = delete;
        ~Ref() { pool->spare.push_back(id); }
    };
    using Piece = std::shared_ptr<Ref>;
    size_t bytes = 0;         // a piece's, a card
    int total = 0;
    std::vector<int> spare;   // the free ones
    void setup(size_t cap, size_t piece) {
        bytes = piece, total = (int) (cap / piece);
        spare.clear(), spare.reserve((size_t) total);
        for (int i = total - 1; i >= 0; --i) spare.push_back(i);
    }
    Piece take() {   // nullptr: none is free
        if (spare.empty()) return nullptr;
        const int id = spare.back();
        spare.pop_back();
        return std::make_shared<Ref>(id, this);
    }
    size_t used() const { return (size_t) (total - (int) spare.size()) * bytes; }
};

// n bytes past the caches: a conversation's rows are read next by the cards or not at all
inline void park_stream(uint8_t* d, const uint8_t* s, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (n >= 4096) {
        const size_t h = (size_t) (0 - (uintptr_t) d) & 63;
        if (h) std::memcpy(d, s, h), d += h, s += h, n -= h;
        for (; n >= 64; d += 64, s += 64, n -= 64) {
            _mm_prefetch((const char*) s + 768, _MM_HINT_NTA);
            const __m128i a = _mm_loadu_si128((const __m128i*) s), b = _mm_loadu_si128((const __m128i*) (s + 16));
            const __m128i c = _mm_loadu_si128((const __m128i*) (s + 32)), e = _mm_loadu_si128((const __m128i*) (s + 48));
            _mm_stream_si128((__m128i*) d, a), _mm_stream_si128((__m128i*) (d + 16), b);
            _mm_stream_si128((__m128i*) (d + 32), c), _mm_stream_si128((__m128i*) (d + 48), e);
        }
        _mm_sfence();
    }
#endif
    if (n) std::memcpy(d, s, n);
}

// copies between plain memory, card c's by the threads of its own processor (which then help with the other card's)
class ParkCopy {
  public:
    ~ParkCopy() {
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    void place(int c, int node) { nodes[c] = node; }   // (the NUMA node of card c's memory; -1: any core)
    void add(int c, void* d, const void* s, size_t n) {
        for (size_t o = 0; o < n; o += PART) jobs[c].push_back({(uint8_t*) d + o, (const uint8_t*) s + o, std::min(PART, n - o)});
        sum += n;
    }
    // all of them, on their way when this comes back; wait() ends them (nothing is added in between)
    void start() {
        if (!sum) return;
        if (sum < ((size_t) 1 << 20) || !threads()) {
            for (auto& L : jobs)
                for (const Job& j : L) park_stream(j.d, j.s, j.n);
        } else {
            if (th.empty())
                for (int i = 0; i < 2 * threads(); ++i) th.emplace_back([this, i] { loop(i & 1); });
            {
                std::lock_guard<std::mutex> g(mu);
                next[0] = next[1] = 0, left = (int) th.size(), ++gen;
            }
            cv.notify_all();
        }
    }
    void wait() {
        {
            std::unique_lock<std::mutex> g(mu);
            done.wait(g, [&] { return left == 0; });
        }
        jobs[0].clear(), jobs[1].clear(), sum = 0;
    }

  private:
    struct Job {
        uint8_t* d;
        const uint8_t* s;
        size_t n;
    };
    static constexpr size_t PART = (size_t) 256 << 10;
    static int threads() {   // a card
        static const int v = [] {
            const char* e = std::getenv("Q4E_PARK_THREADS");
            const int hw = (int) std::thread::hardware_concurrency();
            return e ? std::max(0, std::atoi(e)) : std::max(1, std::min(8, hw / 2));
        }();
        return v;
    }
    static void bind(int node) {
#ifdef _WIN32
        (void) node;   // no sched_setaffinity on Windows: the copy threads run on any core
#else
        if (node < 0) return;
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
        std::string part;
        cpu_set_t s;
        CPU_ZERO(&s);
        int n = 0;
        while (std::getline(f, part, ',')) {
            int a = -1, b = -1;
            const int k = std::sscanf(part.c_str(), "%d-%d", &a, &b);
            if (k < 1) continue;
            for (int i = a; i <= (k == 2 ? b : a); ++i)
                if (i >= 0 && i < CPU_SETSIZE) CPU_SET(i, &s), ++n;
        }
        if (n) sched_setaffinity(0, sizeof s, &s);
#endif
    }
    void loop(int c) {
        bind(nodes[c]);
        unsigned seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (int o = 0; o < 2; ++o) {
                const std::vector<Job>& L = jobs[o ? 1 - c : c];
                std::atomic<size_t>& at = next[o ? 1 - c : c];
                for (size_t i; (i = at.fetch_add(1)) < L.size();) park_stream(L[i].d, L[i].s, L[i].n);
            }
            {
                std::lock_guard<std::mutex> g(mu);
                if (--left) continue;
            }
            done.notify_one();
        }
    }
    std::vector<Job> jobs[2];
    size_t sum = 0;
    int nodes[2] = {-1, -1};
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, done;
    std::atomic<size_t> next[2] = {};
    unsigned gen = 0;
    int left = 0;
    bool quit = false;
};

}  // namespace q4e
