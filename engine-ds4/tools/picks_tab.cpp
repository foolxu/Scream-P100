// picks_tab.cpp (22 Dec 2026): do a token's own past picks foretell the ones it makes now? A table token x layer -> experts with counts, learnt
// from chunks read (DS4_TRACE_CHUNK) and from the windows as they go (DS4_TRACE); at a window's start the experts it promises and the cards
// lack are fetched for all layers. Against plain LRU: misses and copies a token.
//   picks_tab CHUNK.trc WIN.trc SLOTS [-]TOKENS.bin ...     (the chunk trace's texts in order; -: not learnt)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>
struct Cell { uint8_t e[8] = {}, c[8] = {}; uint16_t n = 0; };
struct Tok { Cell l[43]; };
using Tab = std::unordered_map<int, Tok>;
static void learn(Cell& c, const uint8_t* p) {
    if (c.n >= 60) { c.n /= 2; for (auto& x : c.c) x /= 2; }
    ++c.n;
    for (int k = 0; k < 6; ++k) {
        int j = 0, lo = 0;
        for (; j < 8 && !(c.c[j] && c.e[j] == p[k]); ++j) if (c.c[j] < c.c[lo]) lo = j;
        if (j < 8) ++c.c[j]; else c.e[lo] = p[k], c.c[lo] = 1;
    }
}
struct Lru {
    int S; std::list<int> q; std::vector<std::list<int>::iterator> at; std::vector<char> in;
    explicit Lru(int s) : S(s), at(43 * 256), in(43 * 256, 0) {}
    void use(int e) { if (in[e]) q.erase(at[e]); else { if ((int) q.size() >= S) in[q.front()] = 0, q.pop_front(); in[e] = 1; } q.push_back(e), at[e] = std::prev(q.end()); }
};
int main(int argc, char** argv) {
    Tab tab;
    FILE* f = std::fopen(argv[1], "rb");
    const int S = std::atoi(argv[3]);
    int fi = 3, h[3];
    std::vector<int> ids;
    bool skip = false;
    long seen = 0;
    std::vector<uint8_t> b;
    while (std::fread(h, 4, 3, f) == 3) {
        if (h[0] == 0 && h[2] == 0) {
            if (++fi >= argc) break;
            const char* n = argv[fi];
            skip = *n == '-';
            FILE* g = std::fopen(n + skip, "rb");
            ids.resize(1 << 20), ids.resize(std::fread(ids.data(), 4, 1 << 20, g)), std::fclose(g);
        }
        b.resize((size_t) h[1] * 6);
        if (std::fread(b.data(), 1, b.size(), f) != b.size()) break;
        if (!skip) for (int t = 0; t < h[1]; ++t) learn(tab[ids[(size_t) h[2] + t]].l[h[0]], &b[(size_t) t * 6]), seen += h[0] == 0;
    }
    std::printf("learnt from %ld tokens, %zu different\n", seen, tab.size());
    struct Step { int id; uint8_t p[43][6]; };
    std::vector<Step> w;
    f = std::fopen(argv[2], "rb");
    int16_t r[13];
    std::vector<int> cur; std::vector<Step> now; int row = 0, last = -1;
    while (std::fread(r, 2, 13, f) == 13) {
        if (r[0] < 0) { if (last >= 0) { w.insert(w.end(), now.begin(), now.end()); now.clear(); } last = -1; now.push_back({r[1] | r[2] << 15, {}}); continue; }
        if (r[0] >= 43) continue;
        if (r[0] != last) row = 0, last = r[0];
        for (int k = 0; k < 6; ++k) now[(size_t) row].p[r[0]][k] = (uint8_t) r[1 + k];
        ++row;
    }
    w.insert(w.end(), now.begin(), now.end());
    std::printf("%zu tokens in windows; %d slots\n", w.size(), S);
    // how well the table foretells: by confidence, all picks
    {
        Tab t = tab; long a[11] = {}, g[11] = {}, unk = 0;
        for (auto& s : w) { auto it = t.find(s.id); if (it == t.end()) ++unk; else for (int l = 3; l < 43; ++l) { Cell& c = it->second.l[l]; if (c.n) for (int j = 0; j < 8; ++j) if (c.c[j]) { const int q = std::min(10, 10 * c.c[j] / c.n); ++a[q]; for (int k = 0; k < 6; ++k) g[q] += s.p[l][k] == c.e[j]; } }
            for (int l = 0; l < 43; ++l) learn(t[s.id].l[l], s.p[l]); }
        std::printf("unknown tokens %ld; a promise stands, by the share of its past: ", unk);
        for (int q = 0; q <= 10; ++q) std::printf("%d%%:%.0f%%(%.1f/tok) ", q * 10, 100.0 * g[q] / std::max(1L, a[q]), (double) a[q] / w.size());
        std::printf("\n");
    }
    for (double th : {2.0, 0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2}) for (int most : {16, 48}) {
        if (th > 1 && most > 16) continue;
        Tab t = tab; Lru L(S);
        long miss = 0, cop = 0, good = 0, n = 0;
        std::vector<long> seg;
        for (size_t i = 0; i < w.size(); ++i) {
            auto& s = w[i];
            const bool count = i > 2300;
            std::vector<char> fetched(43 * 256, 0);
            auto it = t.find(s.id);
            if (th <= 1 && it != t.end()) {
                std::vector<std::pair<float, int>> want;
                for (int l = 3; l < 43; ++l) { Cell& c = it->second.l[l]; if (c.n) for (int j = 0; j < 8; ++j) if (c.c[j]) { const float q = (c.c[j] + 0.3f) / (c.n + 1.f); if (q >= th * 0.99) { const int e = l * 256 + c.e[j]; if (L.in[e]) L.use(e); else want.push_back({-q, e}); } } }
                std::sort(want.begin(), want.end());
                if ((int) want.size() > most) want.resize((size_t) most);
                for (auto& x : want) L.use(x.second), fetched[x.second] = 1, cop += count;
            }
            for (int l = 0; l < 43; ++l) for (int k = 0; k < 6; ++k) { const int e = l * 256 + s.p[l][k]; if (l >= 3 && count) miss += !L.in[e], good += fetched[e]; L.use(e); }
            for (int l = 0; l < 43; ++l) learn(t[s.id].l[l], s.p[l]);
            n += count;
        }
        std::printf("promise >= %.2f, at most %2d: %5.2f misses a token, %5.2f copies ahead (%.0f %% used)\n", th, most, (double) miss / n, (double) cop / n, 100.0 * good / std::max(1L, cop));
    }
}
