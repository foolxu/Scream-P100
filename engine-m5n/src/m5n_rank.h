// m5n_rank.h (27 Dec 2026, M5N_RANK, on): which expert halves stay in VRAM: one ranking over all MoE blocks by how often a half is used, instead of an
// equal share for every block. The first MoE blocks spread their picks over most of their 512 experts, the later ones lean on a few: with equal shares
// a next turn of 100 tokens missed ~105 halves in the first blocks and ~25 in the others. Here p = the half's decayed use count / the block's decayed
// tokens (half-life M5N_RANK_SET=tokens,ahead: 1024), over reading and writing. In the recorded picks of a real conversation (13,704 tokens, turns of
// 100 tokens + 18 written): 1,133 -> 777 missed halves a turn, and the writing right behind a read finds 96.4 % of its picks (94.0). Where a half is
// read from, not what: the same bits. No CUDA in here: both cards' host threads keep one each and come to the same decisions from the same picks
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

struct Rank {
    int nb = 0, ne = 0, tk = 0;   // MoE blocks, experts a block, picks a token
    double g = 1.;                // a token weighs g times the one before it: 2^(1 / half-life)
    float ahead = 2.5f;           // what a half of a block still to come in this read counts for more: taking its slot means to miss it right away
    long seen = 0;                // block 0's tokens so far
    std::vector<float> S, inv;    // [nb][ne] use counts in units that grow with every token (its weight w), [nb] 1 / the block's sum of weights
    std::vector<double> w, W;
    void init(int blocks, int experts, int picks) {
        nb = blocks, ne = experts, tk = picks, seen = 0;
        S.assign((size_t) nb * ne, 0.f), inv.assign((size_t) nb, 0.f), w.assign((size_t) nb, 1.), W.assign((size_t) nb, 0.);
        if (g <= 1.) half(1024.);
    }
    void half(double tokens) { g = std::exp2(1. / std::max(1., tokens)); }
    bool ready(int chunks) const { return seen >= (chunks > 1 ? 2048 : 256); }   // (before that: equal shares)
    void use(int b, const int* picks, int T) {   // T tokens' picks of block b
        float* const s = S.data() + (size_t) b * ne;
        double x = w[(size_t) b], X = W[(size_t) b];
        for (int t = 0; t < T; ++t, picks += tk) {
            x *= g, X += x;
            const float f = (float) x;
            for (int k = 0; k < tk; ++k) s[picks[k]] += f;
            if (x > 1e12) {   // (every ~40 half-lives) the units back to 1
                const float z = (float) (1. / x);
                for (int e = 0; e < ne; ++e) s[e] = s[e] > x * 1e-24 ? s[e] * z : 0.f;   // (no denormals)
                X /= x, x = 1.;
            }
        }
        w[(size_t) b] = x, W[(size_t) b] = X, inv[(size_t) b] = (float) (1. / X);
        if (b == 0) seen += T;
    }
    struct Later {   // use() at the end of a scope: behind the launches that the card waits for
        Rank& r;
        int b;
        const int* picks;
        int T;
        ~Later() { r.use(b, picks, T); }
    };
    float p(int key) const { return S[(size_t) key] * inv[(size_t) (key / ne)]; }

    // a chunk alone in its group: begin() before its first block, seats() for every block, open = false at its end (or when the Lru's slots change).
    // at[key]: the half's slot or -1; eff[slot]: its half's p (a block still to come: times ahead), -1 empty, BUSY not to be taken
    static constexpr float BUSY = 1e30f;
    bool open = false;
    std::vector<int> at;
    std::vector<float> eff;
    template <class LRU>
    void begin(const LRU& L, int slots) {
        at.assign(S.size(), -1), eff.assign((size_t) slots, BUSY);
        for (const int s : L.lru) {
            const int k = L.owner[(size_t) s];
            if (k < 0) eff[(size_t) s] = -1.f;
            else at[(size_t) k] = s, eff[(size_t) s] = p(k) * ahead;
        }
        open = true;
    }
    // used: block b's experts used in this chunk; mine[u]: its slot or -1. out: (u, slot): a missing half takes the slot of the half with the lowest p, an
    // empty one first, as long as its own p is higher; the others get none (they run from the staging). The caller gives the slots their new owners
    template <class LRU>
    void seats(const LRU& L, int b, const std::vector<int>& used, std::vector<int>& mine, std::vector<std::pair<int, int>>& out) {
        static thread_local std::vector<std::pair<float, int>> miss, v;
        miss.clear(), v.clear(), out.clear();
        const float iv = inv[(size_t) b], *const s = S.data() + (size_t) b * ne;
        int* const a = at.data() + (size_t) b * ne;
        const int nu = (int) used.size();
        mine.assign((size_t) nu, -1);
        for (int e = 0; e < ne; ++e)
            if (a[e] >= 0) eff[(size_t) a[e]] = s[e] * iv;
        for (int u = 0; u < nu; ++u) {
            const int e = used[(size_t) u], q = a[e];
            mine[(size_t) u] = q;
            if (q >= 0) eff[(size_t) q] = BUSY;
            else miss.push_back({-s[e], u});
        }
        if (!miss.empty()) {
            std::sort(miss.begin(), miss.end());
            const float top = -miss[0].first * iv, *const f = eff.data();
            const int slots = (int) eff.size();
            for (int q = 0; q < slots; ++q)
                if (f[q] < top) v.push_back({f[q], q});
            const size_t n = std::min(miss.size(), v.size());
            std::partial_sort(v.begin(), v.begin() + (long) n, v.end());
            for (size_t i = 0; i < n; ++i) {
                const int u = miss[i].second, q = v[i].second, e = used[(size_t) u];
                if (v[i].first >= -miss[i].first * iv) break;
                if (const int k = L.owner[(size_t) q]; k >= 0) at[(size_t) k] = -1;
                a[e] = q, eff[(size_t) q] = s[e] * iv;
                out.push_back({u, q});
            }
        }
        for (int u = 0; u < nu; ++u)
            if (const int q = mine[(size_t) u]; q >= 0) eff[(size_t) q] = s[used[(size_t) u]] * iv;
    }

    // a group of chunks (a long read): its halves pass through the coldest slots, so each block may keep only so many. plan: before the group, the p of the last
    // half among the `keep` best of all blocks and how many of those each block has; quota: block b's share, asked once behind its last chunk's use()
    float th = 0.f;
    double left = 0.;
    std::vector<int> want;
    void plan(int keep, int blocks) {
        std::vector<float> v;
        for (int k = 0; k < blocks * ne; ++k)
            if (S[(size_t) k] > 0.f) v.push_back(p(k));
        th = 0.f;
        if ((int) v.size() > keep && keep > 0) std::nth_element(v.begin(), v.begin() + (keep - 1), v.end(), std::greater<float>()), th = v[(size_t) keep - 1];
        want.assign((size_t) blocks, 0);
        for (int k = 0; k < blocks * ne; ++k) want[(size_t) (k / ne)] += S[(size_t) k] > 0.f && p(k) >= th;
        left = keep;
    }
    int quota(int b) {
        int n = 0;
        for (int e = 0; e < ne; ++e) n += S[(size_t) b * ne + e] > 0.f && p(b * ne + e) >= th;
        double rest = 0.;
        for (size_t i = (size_t) b + 1; i < want.size(); ++i) rest += want[i];
        const int q = std::min(ne, std::max(tk, (int) (n * left / std::max(1., n + rest))));
        left = std::max(0., left - q);
        return q;
    }

    // behind a read: the Lru in the order of p, the least used the coldest (empty slots before them)
    template <class LRU>
    void order(LRU& L) const {
        static thread_local std::vector<std::pair<float, int>> v;
        v.clear();
        for (const int s : L.lru) v.push_back({L.owner[(size_t) s] >= 0 ? p(L.owner[(size_t) s]) : -1.f, s});
        std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        for (const auto& [x, s] : v) L.lru.splice(L.lru.end(), L.lru, L.it[(size_t) s]);
    }
};

// 29 Dec 2026 (M5N_COLD): which half goes when a WRITTEN token or window needs one that is not in VRAM. The longest unused one went until now. A half used often, but not lately, comes back sooner than
// one used once a moment ago: p = the uses decayed with a half-life of 64 tokens / the block's such tokens + the same with 1,024. Recorded picks of five texts, 7,400 slots, windows of 3: code
// and manuals 31 - 37 missing halves a window -> 25 - 29 (Belady's bound, which knows the future: 13), an encyclopedia 19 - 24 -> 17 - 23; longer half-lives lose where the subject changes. front(): the M halves with the lowest p go to the front of the Lru's list, where every taker starts;
// once a token or window, while the cards compute its first blocks. Where a half is read from, not what: the same bits
struct Cold {
    static constexpr int M = 128, S = 4;
    int nb = 0, ne = 0, tk = 0, mode = 1;
    double g[S] = {std::exp2(1. / 16.), std::exp2(1. / 64.), std::exp2(1. / 256.), std::exp2(1. / 1024.)};   // use counts with half-lives of 16, 64, 256 and 1,024 tokens
    // their weights: M5N_COLD=1 (29 Dec) and 2 (30 Dec: fitted on the picks of 20 replies, checked on the ones after them: 9 % fewer missing halves)
    static constexpr float MIX[2][S] = {{0.f, 1.f, 0.f, 1.f}, {.6f, 1.f, 2.f, 0.f}};
    std::vector<float> f, inv;       // [key][S] use counts in units that grow with every token, [block][S] 1 / the sum of the tokens' weights
    std::vector<double> w, W;        // [block][S]
    float th = 0.f;                  // a bit above the M-th lowest p of the last time
    std::vector<float> q;            // [key] p
    std::vector<std::pair<float, int>> v;
    void init(int blocks, int experts, int picks) {
        nb = blocks, ne = experts, tk = picks, th = 0.f;
        f.assign((size_t) nb * ne * S, 0.f), q.assign((size_t) nb * ne, 0.f), inv.assign((size_t) nb * S, 0.f), w.assign((size_t) nb * S, 1.), W.assign((size_t) nb * S, 0.);
    }
    void use(int b, const int* picks, int T) {
        float* const s = f.data() + (size_t) b * ne * S;
        double* const x = w.data() + S * b, *const X = W.data() + S * b;
        for (int t = 0; t < T; ++t, picks += tk) {
            float a[S];
            for (int j = 0; j < S; ++j) x[j] *= g[j], X[j] += x[j], a[j] = (float) x[j];
            for (int k = 0; k < tk; ++k)
                for (int j = 0; j < S; ++j) s[S * picks[k] + j] += a[j];
            for (int j = 0; j < S; ++j)
                if (x[j] > 1e12) {   // the units back to 1
                    const float z = (float) (1. / x[j]);
                    for (int e = 0; e < ne; ++e) s[S * e + j] = s[S * e + j] > x[j] * 1e-24 ? s[S * e + j] * z : 0.f;
                    X[j] /= x[j], x[j] = 1.;
                }
        }
        for (int j = 0; j < S; ++j) inv[(size_t) (S * b + j)] = (float) (1. / X[j]);
    }
    struct Later {   // Rank::Later
        Cold& r;
        int b;
        const int* picks;
        int T;
        ~Later() { r.use(b, picks, T); }
    };
    template <class LRU, class OFF>
    void front(LRU& L, const OFF& off, int slots, int under_way) {   // under_way: slots without an owner whose copy runs; more of them than that are empty: nothing has to go
        for (int b = 0; b < nb; ++b) {
            const float *const s = f.data() + (size_t) b * ne * S, *const i = inv.data() + (size_t) b * S, *const m = MIX[mode ? 1 : 0];
            const float a = i[0] * m[0], c = i[1] * m[1], h = i[2] * m[2], l = i[3] * m[3];
            float* const d = q.data() + (size_t) b * ne;
            for (int e = 0; e < ne; ++e) d[e] = s[S * e] * a + s[S * e + 1] * c + s[S * e + 2] * h + s[S * e + 3] * l;
        }
        const int* const own = L.owner.data();
        const char* const no = off.empty() ? nullptr : off.data();
        for (int turn = 0; turn < 2; ++turn) {
            v.clear();
            int empty = 0;
            const float lim = turn || th <= 0.f ? 1e30f : th;
            for (int s = 0; s < slots; ++s) {
                if (no && no[s]) continue;
                const int k = own[s];
                if (k < 0) { ++empty; continue; }
                const float p = q[(size_t) k];
                if (p < lim) v.push_back({p, s});
            }
            if (empty > under_way) return;
            if ((int) v.size() >= M || lim >= 1e30f) break;
        }
        const size_t n = std::min<size_t>((size_t) M, v.size());
        if (!n) return;
        std::partial_sort(v.begin(), v.begin() + (long) n, v.end());   // (equal p: by the slot, the same on both cards)
        th = v[n - 1].first * 1.5f + 1e-12f;
        for (size_t i = n; i-- > 0;) L.lru.splice(L.lru.begin(), L.lru, L.it[(size_t) v[i].second]);
    }
};
