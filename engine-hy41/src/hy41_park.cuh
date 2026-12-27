// hy41_park.cuh (24 Dec 2026): conversations kept in RAM (engine-m5n's m5n_park.cuh). The engine holds one conversation; when a prompt of another
// one comes, the first is parked: its tokens, the sparse layers' rows and the indexer's groups (14.6 KB a token) and a few of its copies of the
// window layers' last rows (17.8 MB each) go to RAM and come back with its next turn, byte for byte.
//   HY41_PARK_MIB   the pool's budget (--conversation-cache-mib N the same; default 4096; 0: no parking)
//   HY41_PARK_FREE  MiB of the machine's RAM that parking leaves free (6144: the Engram table lives in the page cache)
//   HY41_PARK_MIN   a prompt shorter than this is not worth keeping (1024 tokens)
// Pieces of 4,096 positions: a turn that went on from a parked conversation adds only its new rows, and a branch shares the pieces before the fork
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <sys/mman.h>
#include <thread>

namespace hy41 {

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
    for (int i = 1; i < nt && (size_t) i < n; ++i) th.emplace_back([&] { pin_to(helper_cpus), run(); });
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
constexpr int PARK_POS = 4096;   // positions a piece: a sparse layer's K/V rows and its groups' keys, layer after layer
constexpr size_t PARK_KB = (size_t) PARK_POS * KROW * 2, PARK_BB = PARK_KB + (size_t) PARK_POS / KPOOL * IXD * 2;

struct Park {
    struct Mem {   // back on the pool's free list when the last user lets go
        uint8_t* p;
        int kind;   // 0 a piece of rows, 1 a copy of the window layers' last rows
        Park* pool;
        ~Mem() { pool->spare[kind].push_back(p); }
    };
    using Ram = std::shared_ptr<Mem>;
    struct Snap {
        int pos;
        Ram r;
    };
    struct Conv {
        std::vector<int> toks;
        int pend = 0;   // where its last prompt ended
        std::vector<Ram> rows;
        std::vector<Snap> snaps;   // ascending; the last one is its end
        long used = 0;
    };
    std::vector<uint8_t*> spare[2];   // (before conv: the conversations' memory comes back here)
    std::vector<std::shared_ptr<Conv>> conv;
    size_t bytes[2] = {}, held = 0, budget = 0, keep_free = 0;
    int min_len = 1024, min_gain = 512;
    long tick = 0;

    bool on() const { return budget > 0; }
    static int common(const std::vector<int>& a, const int* ids, int n) {
        const int m = std::min((int) a.size(), n);
        return (int) (std::mismatch(a.begin(), a.begin() + m, ids).first - a.begin());
    }
    // where a prompt that shares s tokens with it can go on
    static int resume(const Conv& e, int s) {
        int k = 0;
        for (const Snap& x : e.snaps)
            if (x.pos <= s) k = std::max(k, x.pos);
        return k;
    }
    // memory of a kind: a spare one, a new one inside the budget, the other kind's spares given up for it; none: the caller makes room
    Ram take(int kind) {
        if (spare[kind].empty()) {
            const auto fits = [&] { return held + bytes[kind] <= budget && mem_available() >= keep_free + bytes[kind]; };
            while (!fits() && !spare[1 - kind].empty()) {
                munmap(spare[1 - kind].back(), bytes[1 - kind]);
                spare[1 - kind].pop_back(), held -= bytes[1 - kind];
            }
            if (!fits()) return nullptr;
            uint8_t* const p = ram_new(bytes[kind]);
            if (!p) return nullptr;
            held += bytes[kind];
            spare[kind].push_back(p);
        }
        Ram r(new Mem{spare[kind].back(), kind, this});
        spare[kind].pop_back();
        return r;
    }
    // room for the conversation now being parked: first an older form of it goes (one that shares 90 % of itself with it), then the one not used
    // for the longest time; never a or b
    bool drop_one(const std::vector<int>& now, const Conv* a, const Conv* b) {
        int best = -1;
        bool fam = false;
        for (size_t i = 0; i < conv.size(); ++i) {
            const Conv& e = *conv[i];
            if (&e == a || &e == b) continue;
            const bool f = common(e.toks, now.data(), (int) now.size()) >= 0.9 * e.toks.size();
            if (best < 0 || (f && !fam) || (f == fam && e.used < conv[(size_t) best]->used)) best = (int) i, fam = f;
        }
        if (best < 0) return false;
        std::fprintf(stderr, "hy41 serve: a parked conversation of %zu tokens goes (%s)\n", conv[(size_t) best]->toks.size(), fam ? "an older form of this one" : "the oldest");
        conv.erase(conv.begin() + best);
        return true;
    }
};

// copies between plain memory, in 1 MB parts by up to 8 threads
struct RamCopy {
    std::vector<std::pair<std::pair<uint8_t*, const uint8_t*>, size_t>> jobs;
    void add(uint8_t* to, const uint8_t* from, size_t n) {
        for (size_t o = 0; o < n; o += (size_t) 1 << 20) jobs.push_back({{to + o, from + o}, std::min(n - o, (size_t) 1 << 20)});
    }
    void run() {
        on_threads(jobs.size(), 8, [&](size_t i) { std::memcpy(jobs[i].first.first, jobs[i].first.second, jobs[i].second); });
        jobs.clear();
    }
};

// between the cards and the pool, which is plain RAM (page-locking it took ~80 ms for 40 MB, 4.7 s for a conversation of 224k tokens): two page-locked
// buffers, one filled while the other is emptied
struct Stage {
    struct Copy {
        int c;          // card c's memory d and the bytes o .. o + n - 1 of the piece
        uint8_t* d;
        size_t o, n;
    };
    struct Part {
        uint8_t* p;   // a piece of the pool
        std::vector<Copy> copy;
    };
    uint8_t* b[2]{};
    cudaEvent_t ev[2][2]{};
    void setup(size_t n) {
        for (int i = 0; i < 2; ++i) CK(cudaHostAlloc((void**) &b[i], n, cudaHostAllocPortable));
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            for (int i = 0; i < 2; ++i) CK(cudaEventCreateWithFlags(&ev[i][c], cudaEventDisableTiming));
        }
    }
    // save: from the cards into the pieces; else back (bytes that both cards take pass through RAM once). st: the cards' streams; the caller waits for them
    void run(const std::vector<Part>& parts, bool save, const std::function<cudaStream_t(int)>& st) {
        RamCopy rc;
        const auto cards = [&](size_t i) {
            for (const Copy& x : parts[i].copy) {
                CK(cudaSetDevice(x.c));
                uint8_t* const h = b[i & 1] + x.o;
                CK(cudaMemcpyAsync(save ? h : x.d, save ? x.d : h, x.n, save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, st(x.c)));
            }
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaEventRecord(ev[i & 1][c], st(c)));
            }
        };
        const auto through = [&](size_t i) {
            for (int c = 0; c < NC; ++c) CK(cudaEventSynchronize(ev[i & 1][c]));
        };
        const auto ram = [&](size_t i) {
            const auto& L = parts[i].copy;
            for (size_t j = 0; j < L.size(); ++j) {
                if (j && L[j - 1].o == L[j].o) continue;   // (the other card's copy of the same bytes)
                uint8_t *h = b[i & 1] + L[j].o, *p = parts[i].p + L[j].o;
                rc.add(save ? p : h, save ? h : p, L[j].n);
            }
            rc.run();
        };
        for (size_t i = 0; i < parts.size() + save; ++i) {
            if (save) {
                if (i < parts.size()) cards(i);
                if (i) through(i - 1), ram(i - 1);
            } else {
                if (i > 1) through(i - 2);
                ram(i), cards(i);
            }
        }
    }
};

}   // namespace hy41
