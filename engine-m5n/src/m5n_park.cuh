// m5n_park.cuh (24 Dec 2026): conversations kept in RAM. The engine holds one conversation; when a prompt of another one came, the first was read
// again from the start on its next turn (224k tokens: 163 s). Now it is parked first: its tokens, its K/V rows and indexer keys (10 KB a token),
// its recurrent states at the end and a few of its snapshots (32 MB each) go to RAM and come back with its next turn, byte for byte.
//   M5N_PARK_MIB   the pool's budget (--conversation-cache-mib N the same; default 8192; 0: no parking, as before)
//   M5N_PARK_FREE  MiB of the machine's RAM that parking leaves free (6144)
//   M5N_PARK_MIN   a prompt shorter than this is not worth keeping (1024 tokens)
// Pieces of 4,096 positions: a turn that went on from a parked conversation adds only its new rows, and a branch shares the pieces before the fork
#pragma once
#include "m5n_ram.cuh"

namespace m5n {

constexpr int PARK_POS = 4096;   // positions a piece: a block's K rows, V rows and indexer keys, block after block
constexpr size_t PARK_KB = (size_t) PARK_POS * HD * 2, PARK_IB = (size_t) PARK_POS * ID * 2, PARK_BB = 2 * PARK_KB + PARK_IB;

struct Park {
    struct Mem {   // back on the pool's free list when the last user lets go
        uint8_t* p;
        int kind;   // 0 a piece of rows, 1 a snapshot (both cards' states, one after the other)
        Park* pool;
        ~Mem() { pool->spare[kind].push_back(p); }
    };
    using Ram = std::shared_ptr<Mem>;
    struct Snap {
        int pos;
        Ram r;
        int kind = 0, hits = 0;   // (M5nServe's)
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
        std::fprintf(stderr, "m5n serve: a parked conversation of %zu tokens goes (%s)\n", conv[(size_t) best]->toks.size(), fam ? "an older form of this one" : "the oldest");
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

}   // namespace m5n
