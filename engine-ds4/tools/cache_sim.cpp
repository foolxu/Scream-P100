// cache_sim.cpp (22 Dec 2026): which expert to throw out: a trace of picks (DS4_TRACE: int16 lines layer, 6 picks, 6 guessed) against slots
// under several rules, and how good the guesses are by rank.   g++ -O2 -std=c++17 cache_sim.cpp -o cache_sim && ./cache_sim TRACE SLOTS
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Rec { int16_t l, p[6], g[6]; };
int main(int argc, char** argv) {
    std::vector<Rec> r;
    FILE* f = std::fopen(argv[1], "rb");
    for (Rec x; std::fread(&x, sizeof x, 1, f) == 1;) if (x.l >= 0 && x.l < 43) r.push_back(x);
    const int S = std::atoi(argv[2]), E = 43 * 256;
    size_t warm = r.size() / 5;
    // the next use of every pick (Belady's bound)
    std::vector<std::vector<uint32_t>> uses(E);
    for (size_t i = 0; i < r.size(); ++i) for (int k = 0; k < 6; ++k) uses[r[i].l * 256 + r[i].p[k]].push_back((uint32_t) i);
    std::printf("%zu layer steps, %zu tokens; %d slots\n", r.size(), r.size() / 43, S);
    auto sim = [&](const char* name, auto score, bool belady) {   // the slot with the lowest score goes
        std::vector<char> in(E, 0);
        std::vector<double> heat(E, 0), last(E, -1e9), gap(E, 1e9);
        std::vector<size_t> at(E, 0);
        std::vector<int> held;
        long hit = 0, all = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            const double t = (double) i / 43;
            for (int k = 0; k < 6; ++k) {
                const int e = r[i].l * 256 + r[i].p[k];
                if (i >= warm) ++all, hit += in[e];
                if (!in[e]) {
                    if ((int) held.size() >= S) {
                        size_t b = 0;
                        double bs = 1e300;
                        for (size_t j = 0; j < held.size(); ++j) {
                            const int h = held[j];
                            double s;
                            if (belady) {
                                auto& u = uses[h];
                                while (at[h] < u.size() && u[at[h]] <= i) ++at[h];
                                s = at[h] < u.size() ? -(double) u[at[h]] : -1e18;
                            } else {
                                // the layers ahead come first: how long until this layer is computed again
                                const int dl = ((h >> 8) - r[i].l + 43) % 43;
                                s = score(heat[h], last[h], t, dl);
                            }
                            if (s < bs) bs = s, b = j;
                        }
                        in[held[b]] = 0, held[b] = e;
                    } else held.push_back(e);
                    in[e] = 1;
                }
                heat[e] = heat[e] * std::exp2(-(t - last[e]) / 1.0 * 0) , last[e] = t;
                heat[e] += 1;
            }
        }
        std::printf("%-44s %.2f %%\n", name, 100.0 * hit / all);
    };
    sim("LRU", [](double, double l, double, int) { return l; }, false);
    sim("the best there is (knows the future)", [](double, double, double, int) { return 0.0; }, true);
    // frequency with decay: heat kept as sum 2^(-(now - t_use) / H): computed here by its own simulation
    for (double H : {16., 32., 64., 128., 256., 512.}) {
        std::vector<char> in(E, 0);
        std::vector<double> h(E, 0);   // log2 of the decayed count, times shifted by the use's time: comparable without the present
        std::vector<int> held;
        std::fill(h.begin(), h.end(), -1e9);
        long hit = 0, all = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            const double t = (double) i / 43 / H;
            for (int k = 0; k < 6; ++k) {
                const int e = r[i].l * 256 + r[i].p[k];
                if (i >= warm) ++all, hit += in[e];
                h[e] = h[e] < t - 60 ? t : t + std::log2(1 + std::exp2(h[e] - t));
                if (!in[e]) {
                    if ((int) held.size() >= S) {
                        size_t b = 0;
                        for (size_t j = 1; j < held.size(); ++j) if (h[held[j]] < h[held[b]]) b = j;
                        in[held[b]] = 0, held[b] = e;
                    } else held.push_back(e);
                    in[e] = 1;
                }
            }
        }
        std::printf("decayed frequency, half life %4.0f tokens     %.2f %%\n", H, 100.0 * hit / all);
    }
    long ok[6] = {}, n = 0;
    for (auto& x : r) if (x.g[0] >= 0) { ++n; for (int k = 0; k < 6; ++k) for (int j = 0; j < 6; ++j) ok[k] += x.g[k] == x.p[j]; }
    if (n) { std::printf("guesses by rank:"); for (long o : ok) std::printf(" %.1f %%", 100.0 * o / n); std::printf("\n"); }
}
