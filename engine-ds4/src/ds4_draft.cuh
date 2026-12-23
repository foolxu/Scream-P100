// ds4_draft.cuh (22 Dec 2026): which drafts the next window carries. Two sources: the conversation itself (what followed the longest
// earlier match of its end) and the model's own draft head (DS4_MTP). A window of T tokens costs c[T] ms, a pass of the head cm ms (both
// measured as the reply runs); a draft stands with a chance learnt from the ones before it (by the match's length, by the probability
// the head gives it). The window that brings the most tokens a ms is taken.
#pragma once
#include "q4e_serve.hpp"

namespace ds4 {
struct Drafts {
    Engine& E;
    int nmtp, lookup;   // the most drafts from the head, from the conversation
    float gate = 0;     // tests: > 0: the head's drafts of at least this probability, no costs weighed
    static constexpr int PB = 10;
    double c[5] = {0, 26, 40, 55, 70}, cm = 1.6;
    double hit[17], all[17], ph[PB], pa[PB];
    long n_lk = 0, a_lk = 0, n_mt = 0, a_mt = 0, rounds = 0, wn[5] = {}, tried[PB] = {}, stood[PB] = {};
    Drafts(Engine& e, int m, int l) : E(e), nmtp(e.mtp ? std::min(m, TW - 1) : 0), lookup(l) {
#ifdef DS41
        e.block = std::max({1, nmtp, env_i("DS4_BLOCK", 0)});
        c[2] = 42, c[3] = 60, cm = 5;
#endif
        for (int i = 0; i < 17; ++i) all[i] = 8, hit[i] = 8 * (i < 3 ? 0.25 : i < 5 ? 0.45 : i < 8 ? 0.65 : i < 12 ? 0.8 : 0.92);
        for (int i = 0; i < PB; ++i) pa[i] = 8, ph[i] = 8 * (i + 0.5) / PB;
    }
    void start() { T = 0, n_lk = a_lk = n_mt = a_mt = rounds = 0, std::fill(wn, wn + TW + 1, 0L); }
    std::vector<int> next(const std::vector<int>& ctx, int room) {
        settle(ctx);
        ++rounds, last.clear(), bucket.clear(), head = false;
        int mm = 0, best = 0;
        std::vector<int> d = std::min(lookup, room) > 0 ? q4e::lookup_drafts(ctx, std::min(lookup, room), 2, 16, &mm) : std::vector<int>{};
        double r = 1 / c[1], e = 1, ch = 1;
        for (int k = 1; k <= (int) d.size() && k < TW; ++k) {
            const int b = std::min(mm + k - 1, 16);
            ch *= hit[b] / all[b], e += ch;
            if (e / c[k + 1] > r) r = e / c[k + 1], best = k;
        }
        d.resize((size_t) best);
        for (int k = 0; k < best; ++k) bucket.push_back(std::min(mm + k, 16));
        // the head, unless a long match already promises more than its first draft could
        if (nmtp > 0 && room > 0 && r < 1.97 / (c[2] + cm)) {
            const Engine::Hold hold(E);
            float p = 0;
            const double t = now_s();
            int id = E.mtp_rows(ctx.back(), &p), n = id >= 0;
            std::vector<int> h, hb;
            double e2 = 1, ch2 = 1, r2 = 1 / c[1];
            size_t keep = 0;
            const int most = std::min(nmtp, room);
            for (int k = 1; id >= 0; ++k) {
                const int b = std::min(PB - 1, (int) (p * PB));
                h.push_back(id), hb.push_back(b);
                ch2 *= gate > 0 ? (p >= gate ? 1 : 0) : ph[b] / pa[b], e2 += ch2;
                if (gate > 0 ? ch2 > 0 : e2 / c[k + 1] > r2) r2 = e2 / c[k + 1], keep = (size_t) k;
                // one more, if it could still pay with a sure one
                if (k == most || (gate > 0 ? ch2 == 0 : (e2 + ch2 * 0.9) / (c[k + 2] + cm) <= r2)) break;
                id = E.mtp_more(id, (int) ctx.size() + k - 2, &p), ++n;
            }
            if (n) cm += 0.05 * ((now_s() - t) * 1e3 / n - cm);
            if (r2 >= r || gate > 0) d.assign(h.begin(), h.begin() + (long) keep), bucket.assign(hb.begin(), hb.begin() + (long) keep), head = true;
        }
        last = d, at = ctx.size(), T = 1 + (int) d.size(), ++wn[T], t0 = now_s() * 1e3;
        return d;
    }
    void print() {
        settle({});
        std::fprintf(stderr, "ds4: drafts: head %ld of %ld stood, lookup %ld of %ld; windows of 1-4: %ld %ld %ld %ld at %.1f %.1f %.1f %.1f ms; a pass of the head %.2f ms; by its probability:",
                     a_mt, n_mt, a_lk, n_lk, wn[1], wn[2], wn[3], wn[4], c[1], c[2], c[3], c[4], cm);
        for (int i = 0; i < PB; ++i) std::fprintf(stderr, " %ld/%ld", stood[i], tried[i]);
        std::fprintf(stderr, "\n");
    }
private:
    std::vector<int> last, bucket;
    size_t at = 0;
    int T = 0;
    bool head = false;
    double t0 = 0;
    void settle(const std::vector<int>& ctx) {   // the window before this one: its time, its drafts
        if (!(T > 0 && ctx.size() > at && ctx.size() <= at + last.size() + 1)) return;
        const double dt = now_s() * 1e3 - t0;
        if (dt > 0.2 * c[T] && dt < 5 * c[T]) c[T] += 0.05 * (dt - c[T]);
        const int a = (int) (ctx.size() - at) - 1;
        for (int i = 0; i < (int) last.size() && i <= a; ++i) {
            const int b = bucket[(size_t) i];
            double &al = head ? pa[b] : all[b], &hi = head ? ph[b] : hit[b];
            al = al * 0.98 + 1, hi = hi * 0.98 + (i < a ? 1 : 0);
            if (head) ++tried[b], stood[b] += i < a;
        }
        (head ? n_mt : n_lk) += (long) last.size(), (head ? a_mt : a_lk) += a;
    }
};
}  // namespace ds4
