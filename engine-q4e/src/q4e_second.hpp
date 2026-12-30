// q4e_second.hpp (28 Dec 2026, 404 Engine; Q4E_ON=twohost): the second card's launches from a thread of their own.
// A window's graph is some 200 to 600 launches, and the thread that submits it is busy until the last one is in the card's queue. One thread for both cards: card 1 gets its first
// launch when card 0 has its last, and card 0 stands in its first exchange until then (the trace of 27 Dec: 0.68 - 0.74 ms of every window under the profiler). With a second
// thread both cards start together. The helper spins between two jobs that follow each other closely (SPIN_MS), so a job starts at once, and sleeps otherwise
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <intrin.h>   // _mm_pause on MSVC   // (_mm_pause; nvcc 12.4 does not read all of immintrin.h of GCC 13)
#endif
namespace q4e {
class Second {
  public:
    ~Second() {
        if (!th.joinable()) return;
        quit = true;
        raise();
        th.join();
    }
    // both(f): f(0) here and f(1) on the helper at the same time; back when both are done. What one of them throws is thrown here (f(0)'s first), after both have ended
    template <class F>
    void both(F&& f) {
        if (!th.joinable()) th = std::thread([this] { loop(); });
        struct Call {
            F& f;
            static void run(void* p) { ((Call*) p)->f(1); }
        } c{f};
        fn = &Call::run, arg = &c, err = nullptr;
        raise();
        {
            struct Wait {   // the job refers to this frame: never leave it before the job has ended
                Second& s;
                ~Wait() {
                    while (s.done.load(std::memory_order_acquire) != s.want.load(std::memory_order_relaxed)) relax();
                }
            } w{*this};
            f(0);
        }
        if (err) {
            std::exception_ptr e = err;
            err = nullptr;
            std::rethrow_exception(e);
        }
    }

  private:
    static void relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    void raise() {
        want.fetch_add(1);          // (sequentially consistent, as the helper's: either it sees the job before it sleeps or this thread sees it asleep)
        if (!asleep.load()) return;
        { std::lock_guard<std::mutex> g(mu); }
        cv.notify_one();
    }
    void loop() {
        static const int spin_ms = [] { const char* e = std::getenv("Q4E_TWOHOST_SPIN"); return e ? std::atoi(e) : 25; }();
        unsigned seen = 0;
        for (;;) {
            auto t0 = std::chrono::steady_clock::now();
            for (unsigned n = 1; want.load(std::memory_order_acquire) == seen; ++n) {
                relax();
                if (n % 1024 || std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(spin_ms)) continue;
                std::unique_lock<std::mutex> g(mu);
                asleep = true;
                cv.wait(g, [&] { return want.load() != seen; });
                asleep = false;
            }
            ++seen;
            if (quit) return;
            try {
                fn(arg);
            } catch (...) {
                err = std::current_exception();
            }
            done.store(seen, std::memory_order_release);
        }
    }
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<unsigned> want{0}, done{0};
    std::atomic<bool> asleep{false}, quit{false};
    void (*fn)(void*) = nullptr;
    void* arg = nullptr;
    std::exception_ptr err;
};
}  // namespace q4e
