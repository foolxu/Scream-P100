// q4e_draft_rate.hpp (27 Dec 2026, 404 Engine; Q4E_DRAFT_RATE=1): how many of the MTP chain's drafts a one-chat window takes, by tokens
// a ms. The one-chat rule before it takes each draft of 0.6 or more, at most --spec of them (2). Here a draft's row pays while
//     the chance that every draft up to it stands  >  (tokens a ms so far) x (the ms its row adds to the window),
// and the chain asks for a further draft while that chance would pay for the chain step too. The layer's own probability is taken over
// a short vocabulary and says too much ("0.85" stood 0.59 of the time over 3.7k drafts, results/night-1227), so it is mended first:
// logit q = A logit p + B, fitted on that log, B learning on as the reply goes (Q4E_DRAFT_RATE_LEARN, 0.02: another kind of text, a
// sampled reply). The window's ms a row count are measured as they come. Which drafts are checked never changes a token of the reply.
// Simulated on the log, each prompt with constants fitted on the others: code 190 -> 213 tok/s, reasoning 185 -> 204, prose 146 -> 149.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace q4e {

struct DraftRate {
    static constexpr int ROWS = 16;
    static bool on() {
        const char* e = std::getenv("Q4E_DRAFT_RATE");
        return e && std::atoi(e) != 0;
    }
    DraftRate() {
        static const double w0[9] = {0., 5.95, 6.95, 8.0, 9.35, 10.8, 15.4, 17.5, 19.6};   // 175 W, the layer behind the window (28 Dec, E47; the stock's: 9.1 11.2 13.6 16.4 19.2 21.3 23.3 25.3)
        for (int t = 0; t <= ROWS + 1; ++t) w[t] = t < 9 ? w0[t] : w0[8] + 2.35 * (t - 8);
        const char* e = std::getenv("Q4E_DRAFT_RATE_LEARN");
        if (e) learn = std::atof(e);
        reply();
    }
    void reply() { tok = 22., ms = 140., B = B0, n = 0, rows_ok = false; }   // a new reply: ten rounds' worth of a middling rate
    double q(double p) const {
        p = std::min(std::max(p, 1e-4), 0.9999);
        return 1. / (1. + std::exp(-(A * std::log(p / (1. - p)) + B)));
    }
    double rate() const { return tok / ms; }
    double cost(int T) const { return T >= ROWS ? 1e9 : std::max(0.5, w[T + 1] - w[T]); }   // a row after T rows
    // ---- a round: start() with the first draft's probability (made behind the last window), then while more(): a chain step, take()
    bool start(double p) {
        n = 0, cp = q(p);
        ps[0] = p;
        rows_ok = cp > rate() * cost(1);
        if (rows_ok) n = 1;
        return rows_ok;
    }
    bool more() const { return n > 0 && n < ROWS - 1 && cp > rate() * (cost(n + 1) + step); }
    bool take(double p) {   // the next draft: worth its row?
        const double c = cp * q(p);
        if (!(c > rate() * cost(n + 1))) return false;
        cp = c, ps[n++] = p;
        return true;
    }
    void none() { n = 0; }   // this round's drafts are not the chain's (prompt lookup, a block, none)
    // the round is over: T rows checked, a drafts stood; win_ms: the window and its commit, all_ms: with the chain and the host's part;
    // chain: the layer ran behind the window as after every round that drafts with it (only those teach w); copied: the drafts were
    // prompt lookup's, whose rate says nothing about what a row of the chain must bring
    void done(int T, int a, double win_ms, double all_ms, bool chain, bool copied = false) {
        if (T < 1 || T > ROWS || !(win_ms > 0.) || !(all_ms > 0.)) return;
        all_ms = std::min(all_ms, 3. * w[T] + 20.);   // (a client that reads slowly is not the engine's rate)
        if (chain) {   // what they have in common (the chat's length, the clock) moves all row counts, else one that is not tried any more keeps an old price for good; its own part a little
            const double e = std::min(win_ms, 2. * w[T]) - w[T];
            for (int t = 1; t <= ROWS + 1; ++t) w[t] += 0.1 * e;
            w[T] += 0.03 * e;
        }
        if (!copied) tok = 0.97 * tok + a + 1, ms = 0.97 * ms + all_ms;
        for (int j = 0; j < n && j <= a; ++j) B += learn * ((a > j ? 1. : 0.) - q(ps[j]));   // the drafts whose turn came
        B = std::min(std::max(B, B0 - 1.5), B0 + 1.5);
        n = 0;
    }
    double w[ROWS + 2], tok, ms, B, cp = 0.;
    static constexpr double A = 0.559, B0 = -0.837;
    double step = 0.48, learn = 0.02;   // a chain step's ms
    double ps[ROWS + 1] = {};
    int n = 0;
    bool rows_ok = false;
};

}  // namespace q4e
