// hy41_serve.cuh (24 Dec 2026): serving. q4e's line protocol (q4e_serve.cpp, as engine-m5n has it) with this engine underneath: one conversation,
// prompts in chunks, drafts of the DFly drafter and of the conversation itself checked in windows of up to TW tokens.
// Going back: the sparse layers' rows lie flat, a position each, so nothing is lost there; an indexer's group is read again from its first token.
// The window layers keep the last RING rows in a ring: up to SELF positions back they are still there, further back they come from a copy in
// host memory (the last SWA rows of each, 18 MB), one every 2,048 positions of a prompt and one at its end. Both cards have the same rows, so card 0's copy serves both.
#pragma once
#include "q4e_serve.hpp"
#include "hy41_top.cuh"
#include "hy41_park.cuh"
#include "hy41_vit.cuh"
#include <fstream>

namespace hy41 {
// Which drafts are worth a wider window (engine-m5n's and engine-ds4's policy with a drafter that gives a whole block at once): a window of k
// tokens costs c[k] ms, the block cd ms; a draft of the drafter stands as often as those it was as sure of have stood, one of the conversation as
// often as those after as long a match. Taken is what gives the most tokens a ms. A drafter that does not pay rests, and is tried again later.
// c[k] = pace x shape[k]: what slows one window (another program, the table being filled) slows all of them, so mostly the pace learns from it. With a
// time of its own for each length, one slow half minute left the long windows dear for good: no longer taken, they were never timed again
struct Drafts {
    Engine& E;
    int nd, lookup;
    static constexpr int PB = 10;
    double c[TW + 1], shape[TW + 1], pace = 1, cd = 7;
    double usual(int k) const {   // ms, two P100 at 125 W and two Xeon Bronze 3106. Windows of more than FT tokens take the older launches: a step of 20 ms
        static constexpr double now[8] = {23, 31, 40, 47, 67, 76, 86, 95};
        return E.fresh && !HY41_P5000 ? now[std::min(std::max(k, 1), 8) - 1] : 25 + 9.0 * (k - 1);
    }
    int widest() const {   // the longest window worth taking even when every draft stands: longer blocks are not asked for (0.4 ms a draft), and a length that is only as good is left alone
        int w = 1;
        for (int k = 2; k <= TW; ++k) if (k / c[k] > 1.03 * w / c[w]) w = k;
        return w;
    }
    double hit[17], all[17], ph[PB], pa[PB];
    double gain = 1;   // what the drafter's rounds gave against windows of one token, lately
    size_t rest = 0;   // it rests until the conversation is so long
    int nap = 32;
    FILE* trace = std::getenv("HY41_DRAFT_TRACE") ? std::fopen(std::getenv("HY41_DRAFT_TRACE"), "w") : nullptr;   // windows of one token, every block of drafts written down (bench/policy.py)
    long n_lk = 0, a_lk = 0, n_dr = 0, a_dr = 0, rounds = 0, wn[TW + 1] = {}, tried[PB] = {}, stood[PB] = {};
    Drafts(Engine& e, int n, int l) : E(e), nd(e.drafts ? std::min(n, DK) : 0), lookup(l) {
        for (int i = 0; i <= TW; ++i) c[i] = shape[i] = usual(i);
        for (int i = 0; i < 17; ++i) all[i] = 8, hit[i] = 8 * (i < 3 ? 0.25 : i < 5 ? 0.45 : i < 8 ? 0.65 : i < 12 ? 0.8 : 0.92);
        for (int i = 0; i < PB; ++i) pa[i] = 8, ph[i] = 8 * (i + 0.5) / PB;
    }
    void start() { T = 0, n_lk = a_lk = n_dr = a_dr = rounds = 0, std::fill(wn, wn + TW + 1, 0L), rest = 0, nap = 32, gain = 1; }
    // ctx: the conversation, its last token not read yet; row: where the last read token's streams lie
    std::vector<int> next(const std::vector<int>& ctx, int room, int row) {
        settle(ctx);
        ++rounds, last.clear(), bucket.clear(), head = false;
        room = std::min(room, TW - 1);
        int mm = 0, best = 0;
        std::vector<int> d = std::min(lookup, room) > 0 ? q4e::lookup_drafts(ctx, std::min(lookup, room), 2, 16, &mm) : std::vector<int>{};
        const double r1 = 1 / c[1];
        double r = r1, e = 1, ch = 1;
        for (int k = 1; k <= (int) d.size() && k < TW; ++k) {
            const int b = std::min(mm + k - 1, 16);
            ch *= hit[b] / all[b], e += ch;
            if (e / c[k + 1] > r) r = e / c[k + 1], best = k;
        }
        if (trace) best = 0;
        d.resize((size_t) best);
        for (int k = 0; k < best; ++k) bucket.push_back(std::min(mm + k, 16));
        if (nd > 0 && room > 0 && (trace || (ctx.size() >= rest && r < 0.8 * TW / (c[TW] + cd)))) {   // unless a long match promises almost as much as the drafter can
            const double t = now_s();
            int h[DK];
            float su[DK];
            const int n = E.draft(ctx.back(), (int) ctx.size() - 1, row, std::min(trace ? rounds % 8 ? nd : 3 : std::min(E.block_len(nd), std::max(1, widest() - 1)), room), h, su);
            cd += 0.05 * ((now_s() - t) * 1e3 - cd);
            std::vector<int> hb;
            double e2 = 1, ch2 = 1, r2 = 1 / c[1];   // (the block is paid for already)
            int keep = 0;
            for (int k = 1; k <= n; ++k) {
                const int b = std::min(PB - 1, (int) (su[k - 1] * PB));
                hb.push_back(b), ch2 *= ph[b] / pa[b], e2 += ch2;
                if (e2 / c[k + 1] > r2) r2 = e2 / c[k + 1], keep = k;
            }
            if (trace) {
                std::fprintf(trace, "%zu %d %.2f", ctx.size(), ctx.back(), (now_s() - t) * 1e3);
                for (int k = 0; k < n; ++k) std::fprintf(trace, " %d:%.3f", h[k], su[k]);
                std::fprintf(trace, "\n"), std::fflush(trace), keep = 0;
            }
            E.block_took(keep, n);
            const double paid = keep ? (r2 * c[keep + 1]) / (c[keep + 1] + cd) : 1 / (c[1] + cd);
            gain += 0.1 * (paid / r1 - gain);
            if (gain < 0.98) rest = ctx.size() + (size_t) nap, nap = std::min(2 * nap, 512), gain = 1.02;
            else if (gain > 1.1) nap = 32;
            if (r2 >= r) d.assign(h, h + keep), bucket.assign(hb.begin(), hb.begin() + keep), head = true;
        }
        last = d, at = ctx.size(), T = 1 + (int) d.size(), ++wn[T], t0 = now_s() * 1e3;
        return d;
    }
    void print() {
        settle({});
        if (!rounds) return;
        std::fprintf(stderr, "hy41 serve: the last reply: drafts of the drafter %ld of %ld stood, of the conversation %ld of %ld; windows of 1-%d tokens:", a_dr, n_dr, a_lk, n_lk, TW);
        for (int i = 1; i <= TW; ++i) std::fprintf(stderr, " %ld at %.0f ms,", wn[i], c[i]);
        std::fprintf(stderr, " a block of drafts %.1f ms; stood by how sure the drafter was:", cd);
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
        if (dt > 0.2 * c[T] && dt < 5 * c[T]) {
            pace *= 1 + 0.05 * (dt / c[T] - 1);
            shape[T] *= 1 + 0.02 * (dt / (pace * shape[T]) - 1);
            for (int i = 1; i <= TW; ++i) if (i != T) shape[i] += 0.001 * (usual(i) - shape[i]);   // (a length that is not taken is forgotten slowly, and so tried again)
            for (int i = T + 1; i <= TW; ++i) shape[i] = std::max(shape[i], shape[i - 1]);   // (a wider window never costs less)
            for (int i = T - 1; i > 0; --i) shape[i] = std::min(shape[i], shape[i + 1]);
            for (int i = 1; i <= TW; ++i) c[i] = pace * shape[i];
        }
        const int a = (int) (ctx.size() - at) - 1;
        for (int i = 0; i < (int) last.size() && i <= a; ++i) {
            const int b = bucket[(size_t) i];
            double &al = head ? pa[b] : all[b], &hi = head ? ph[b] : hit[b];
            al = al * 0.98 + 1, hi = hi * 0.98 + (i < a ? 1 : 0);
            if (head) ++tried[b], stood[b] += i < a;
        }
        (head ? n_dr : n_lk) += (long) last.size(), (head ? a_dr : a_lk) += a;
    }
};

struct Eyes {   // the picture encoder on the cards
    Engine& E;
    std::unique_ptr<vit::Vit> vis;
    std::mutex mu;
    void ready() {   // its weights into RAM before the first picture (Engine::then)
        std::lock_guard<std::mutex> g(mu);
        if (!E.chunk_max || E.a.virt || cudaSetDevice(E.K[0].dev) != cudaSuccess) return;
        try {
            if (!vis) vis.reset(new vit::Vit(E.M));
            if (E.meminfo("MemAvailable:") - E.meminfo("CmaFree:") > vis->ram_n / 1e9 + 2) vis->load();
        } catch (const std::exception&) { vis.reset(); }   // (the first picture says why)
    }
    // VIS PIXELS<tab>OUT (paths): PIXELS is int32 'SVP1', gx, gy patches, 16; then gy * 16 rows of gx * 16 pixels, 3 normalized floats each. The rows go
    // to OUT as the record GENI reads (nx = gx / 2 + 1: each row of the grid ends in a newline). The answer: VIS <rows> <ms>, or ERR <why> with nothing changed
    std::string command(const std::string& line) {
        if (line.compare(0, 4, "VIS ") != 0) return "";
        const double t0 = now_s();
        const std::lock_guard<std::mutex> g(mu);
        std::vector<float> pix, rows;
        std::string out;
        int gx = 0, gy = 0, nx = 0, ny = 0;
        try {
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("expected PIXELS<tab>OUT");
            if (!E.chunk_max || E.a.virt) throw std::runtime_error("pictures need both cards and the reading path");
            out = line.substr(tab + 1);
            std::ifstream f(line.substr(4, tab - 4), std::ios::binary);
            int32_t h[4] = {};
            if (!f.read((char*) h, 16) || h[0] != 0x31505653 || h[3] != vit::PS) throw std::runtime_error("cannot read the pixels");
            gx = h[1], gy = h[2];
            if (const char* why = vit::Vit::bad_grid(gx, gy)) throw std::runtime_error(why);
            pix.resize((size_t) gx * gy * vit::PIX);
            if (!f.read((char*) pix.data(), (std::streamsize) (pix.size() * 4))) throw std::runtime_error("short pixels");
            nx = gx / vit::MG + 1, ny = gy / vit::MG, rows.resize((size_t) nx * ny * vit::OUT);
            if (!vis) vis.reset(new vit::Vit(E.M));
            if (!vis->ram && E.meminfo("MemAvailable:") < vis->ram_n / 1e9 + 2) throw std::runtime_error("too little free RAM for the encoder's weights");
            vis->load();
        } catch (const std::exception& ex) { return std::string("ERR VIS: ") + ex.what(); }
        const Engine::Working busy(E);
        E.lend(E.chunk_max);   // expert slots for the work
        const size_t need = vis->room((ny + 1) / 2 * vit::MG * gx, gx * gy);
        std::string bad;
        if (need > std::min(E.lent_bytes(E.K[0]), E.lent_bytes(E.K[1]))) bad = "the picture is too large for the lent VRAM";
        const int dev[2] = {E.K[0].dev, E.K[1].dev};
        if (bad.empty()) E.crew([&](int c) {
            if (c > 1) return;
            Card& C = E.K[c];
            vis->setup(c, C.s, C.cp);
            vis->run(c, dev, pix.data(), gx, gy, rows.data(), E.lent_mem(C), [&] { E.bar.wait(); });
        });
        E.give_back(true);
        if (!bad.empty()) return "ERR VIS: " + bad;
        const int32_t h[5] = {0x31455653, nx * ny, nx, ny, vit::OUT};
        std::ofstream f(out, std::ios::binary);
        f.write((const char*) h, sizeof h), f.write((const char*) rows.data(), (std::streamsize) (rows.size() * 4)), f.close();
        if (!f) return "ERR VIS: cannot write the rows";
        char b[64];
        std::snprintf(b, sizeof b, "VIS %d %.0f", nx * ny, 1000 * (now_s() - t0));
        return b;
    }
};
struct Serve : q4e::ServeEngine {
    static constexpr int SELF = RING - SWA - 2 * TW;   // positions back that a ring still has all rows for
    Engine& E;
    int wmax = TW, win_n = 0, win_tok[TW] = {}, nx_[TW] = {};
    int last_row = 0;                                  // the last read token's row in the cards' R, xn and logits
    int chunk_min = std::max(1, env_i("HY41_CHUNK_MIN", 48));   // fewer tokens go through windows
    int snap_every = std::max(1024, env_i("HY41_SNAP_EVERY", 2048));   // copies inside the chunks
    std::vector<int> toks;
    std::vector<int> all = {-1, -1};                   // two that are not there, then toks
    struct Snap { int pos; uint8_t* h; Park::Ram ram{}; };   // ram: its copy in the pool, when it has one
    std::vector<Snap> snaps;
    std::vector<uint8_t*> spare;
    std::vector<int> wl;                               // the window layers
    static constexpr size_t RB = KROW * 2;             // bytes a row
    static constexpr int SR = Engine::KEEP_SR;
    std::vector<float> row;
    Drafts dp;
    Serve(Engine& e, int spec, int lookup) : E(e), row((size_t) NV), dp(e, spec, lookup) {
        for (int il = 0; il < E.lim; ++il) if (!sparse_layer(il)) wl.push_back(il);
        CK(cudaSetDevice(E.K[0].dev));
        for (int i = 0, n = std::max(1, env_i("HY41_SNAPS", 24)); i < n; ++i) {
            uint8_t* h;
            CK(cudaHostAlloc((void**) &h, std::max<size_t>(1, wl.size()) * SR * RB, cudaHostAllocPortable));
            spare.push_back(h);
        }
        for (Card& C : E.K) {
            CK(cudaSetDevice(C.dev));
            for (int i = 0; i < 2; ++i) CK(cudaMalloc((void**) &tk_d[C.c][i], (size_t) (NVC / 2048 + 1) * TK_MAX * 8));
            CK(cudaHostAlloc((void**) &tk_h[C.c], (size_t) TK_MAX * 8, cudaHostAllocPortable));
        }
        CK(cudaSetDevice(E.K[0].dev));
        for (int il = 0; il < E.lim; ++il) if (sparse_layer(il)) spl.push_back(il);
        pk.bytes[0] = spl.size() * PARK_BB, pk.bytes[1] = std::max<size_t>(1, wl.size()) * SR * RB;
    }
    // ---- conversations kept in RAM (hy41_park.cuh)
    std::vector<int> spl;               // the sparse layers
    Park pk;
    Stage stage;                        // the rows' way there
    std::shared_ptr<Park::Conv> link;   // the parked conversation that this one came from, or went into last
    int low = 0, pend = 0;              // the rows below `low` are still the ones `link` has; where the last prompt ended
    static constexpr int PARK_SNAPS = 5;
    void park_setup(long mib) {   // --conversation-cache-mib (0 or less: not given); HY41_PARK_MIB wins
        if (mib <= 0) mib = 4096;
        mib = std::max(0, env_i("HY41_PARK_MIB", (int) mib));
        pk.budget = (size_t) mib << 20, pk.keep_free = (size_t) std::max(0, env_i("HY41_PARK_FREE", 6144)) << 20, pk.min_len = std::max(1, env_i("HY41_PARK_MIN", 1024));
        if (!pk.on() || E.a.virt || spare.size() < PARK_SNAPS + 1) { pk.budget = 0; return; }
        stage.setup(pk.bytes[0]);
        CK(cudaSetDevice(E.K[0].dev));
        std::fprintf(stderr, "hy41 serve: other conversations wait in up to %ld MiB of RAM (HY41_PARK_MIB)\n", mib);
    }
    long conversation_cache_mib() const override { return (long) (pk.budget >> 20); }
    // the rows of positions a .. b - 1 and e's pieces. Both cards have all rows: saved, one card's are enough (the groups' keys from card 1)
    void park_rows(const Park::Conv& e, int a, int b, bool save) {
        std::vector<Stage::Part> parts;
        for (int i = a / PARK_POS; i * PARK_POS < b; ++i) {
            const int lo = std::max(a, i * PARK_POS), hi = std::min(b, (i + 1) * PARK_POS);
            parts.push_back({e.rows[(size_t) i]->p, {}});
            for (size_t m = 0; m < spl.size(); ++m)
                for (int j = 0; j < 2; ++j) {
                    const size_t row = (size_t) (j ? IXD : KROW) * 2, r0 = (size_t) (j ? lo / KPOOL : lo), r1 = (size_t) (j ? (hi + KPOOL - 1) / KPOOL : hi);
                    const size_t o = m * PARK_BB + (size_t) j * PARK_KB + (r0 - (size_t) i * PARK_POS / (j ? KPOOL : 1)) * row;
                    for (int c = 0; c < NC; ++c) {
                        if (save && c != j) continue;
                        const Layer& l = E.K[c].L[(size_t) spl[m]];
                        parts.back().copy.push_back({c, (uint8_t*) (j ? l.pooled : l.cache) + r0 * row, o, (r1 - r0) * row});
                    }
                }
        }
        stage.run(parts, save, [&](int c) { return E.K[c].s; });
        for (Card& C : E.K) CK(cudaSetDevice(C.dev)), CK(cudaStreamSynchronize(C.s));
        CK(cudaSetDevice(E.K[0].dev));
    }
    // the engine's own conversation into the pool: into the one it came from when it only went on from its last prompt's end, else as a new one
    // (with that one's pieces below the fork). `need` is about to come back: it stays as it is. Both cards idle
    bool park(const Park::Conv* need) {
        const double t0 = now_s();
        const int len = (int) toks.size() / KPOOL * KPOOL;   // the rows kept (a group of the indexer that is not whole is read again)
        snapshot();   // its end
        const bool same = link && link.get() != need && low >= link->pend;
        std::vector<Park::Ram> rows;
        int have = 0;
        if (link) {
            have = std::min(low, (int) link->toks.size());
            rows.assign(link->rows.begin(), link->rows.begin() + (have + PARK_POS - 1) / PARK_POS);
            if (have % PARK_POS && (!same || rows.back().use_count() > 2)) rows.pop_back(), have -= have % PARK_POS;   // (no one else's piece is written)
        }
        std::sort(snaps.begin(), snaps.end(), [](const Snap& a, const Snap& b) { return a.pos < b.pos; });
        std::vector<Snap*> keep;   // the first copy and the last ones
        for (size_t i = 0; i < snaps.size(); ++i) if (i == 0 || i + PARK_SNAPS - 1 >= snaps.size()) keep.push_back(&snaps[i]);
        const size_t np = (size_t) (len + PARK_POS - 1) / PARK_POS;
        if (np * pk.bytes[0] + keep.size() * pk.bytes[1] > pk.budget) {
            std::fprintf(stderr, "hy41 serve: a conversation of %d tokens is too long for HY41_PARK_MIB: not kept\n", len);
            return false;
        }
        const auto get = [&](int kind) {
            Park::Ram r;
            while (!(r = pk.take(kind)) && pk.drop_one(toks, same ? link.get() : nullptr, need))
                if (link && !same && std::find(pk.conv.begin(), pk.conv.end(), link) == pk.conv.end()) link.reset();
            return r;
        };
        const int at = have;
        while (rows.size() < np) {
            rows.push_back(get(0));
            if (!rows.back()) break;
        }
        std::vector<Park::Ram> st;
        for (size_t i = 0; i < keep.size() && rows.size() == np && rows.back(); ++i) {
            st.push_back(keep[i]->ram ? keep[i]->ram : get(1));
            if (!st.back()) break;
        }
        if (st.size() != keep.size() || !st.back()) {
            std::fprintf(stderr, "hy41 serve: no room in RAM for a conversation of %d tokens: not kept\n", len);
            return false;
        }
        std::shared_ptr<Park::Conv> e = same ? link : std::make_shared<Park::Conv>();
        e->rows = std::move(rows), e->toks = toks, e->pend = std::min(pend, len);
        std::vector<Park::Snap> sn;
        RamCopy rc;
        for (size_t i = 0; i < st.size(); ++i) {
            if (!keep[i]->ram) rc.add(st[i]->p, keep[i]->h, pk.bytes[1]), keep[i]->ram = st[i];
            sn.push_back({keep[i]->pos, st[i]});
        }
        rc.run();
        e->snaps = std::move(sn);
        park_rows(*e, at, len, true);
        if (!same) pk.conv.push_back(e);
        e->used = ++pk.tick, link = e, low = len;
        std::fprintf(stderr, "hy41 serve: a conversation of %d tokens kept in RAM (%d of them new) in %.0f ms; %zu there, %.1f GB\n", len, len - at, (now_s() - t0) * 1e3,
                     pk.conv.size(), (pk.held - pk.spare[0].size() * pk.bytes[0] - pk.spare[1].size() * pk.bytes[1]) / 1e9);
        return true;
    }
    // e back on the cards up to position k (one of its copies) for a prompt of n tokens
    void unpark(const std::shared_ptr<Park::Conv>& e, int k, int n) {
        const double t0 = now_s();
        E.kv_fit(std::max(n, k));
        cut(0), put(e->toks.data(), k / KPOOL * KPOOL);
        for (const Snap& s : snaps) spare.push_back(s.h);
        snaps.clear();
        RamCopy rc;
        for (const Park::Snap& x : e->snaps)
            if (x.pos <= k) {
                snaps.push_back(Snap{x.pos, spare.back(), x.r}), spare.pop_back();
                rc.add(snaps.back().h, x.r->p, pk.bytes[1]);
            }
        rc.run();
        park_rows(*e, 0, (int) toks.size(), false);
        for (Card& C : E.K) rings(C, snaps.back().pos, snaps.back().h, false);
        win_n = 0, link = e, low = pend = (int) toks.size(), e->used = ++pk.tick;
        std::fprintf(stderr, "hy41 serve: a parked conversation is back at %zu of its %zu tokens in %.0f ms\n", toks.size(), e->toks.size(), (now_s() - t0) * 1e3);
    }
    // before a request reads: a parked conversation that holds more of its prompt comes back; the engine's own one is kept when the prompt leaves it
    // before its last prompt's end (a next turn goes on from there, so nothing moves)
    void batch_adopt(const int* ids, int n) override {
        if (!pk.on() || n < 2) return;
        const int s = Park::common(toks, ids, n - 1), own = kept_at(s);
        int k = 0;
        std::shared_ptr<Park::Conv> e;
        for (const auto& x : pk.conv)
            if (const int r = Park::resume(*x, Park::common(x->toks, ids, n - 1)); r > k || (e && r == k && x->used > e->used)) e = x, k = r;
        const bool back = e && k >= own + pk.min_gain;
        if (pend - (back ? 0 : own) >= pk.min_len && (int) toks.size() >= pk.min_len) park(back ? e.get() : nullptr);
        if (back) unpark(e, k, n);
    }
    int kept_at(int p) const {   // where a prompt that shares p tokens with this conversation goes on
        const int n = (int) toks.size();
        if (p >= n) return n;
        int kept = p / KPOOL * KPOOL;
        if (n - kept > SELF) {
            kept = 0;
            for (const Snap& s : snaps) if (s.pos <= p) kept = std::max(kept, s.pos / KPOOL * KPOOL);
        }
        return kept;
    }
    // ---- pictures (hy41_vit.cuh)
    int image_pad() const override { return PIC_ID; }
    int image_width() const override { return N; }
    void set_images(const std::vector<q4e::Image>& images) override { E.set_images(images); }
    Eyes eyes{E};
    std::string own_command(const std::string& line) override { return eyes.command(line); }
    int vocab() const override { return NV; }
    int max_context() const override { return E.a.ctx; }
    std::vector<int> eos;
    bool is_eos(int t) const override { return std::find(eos.begin(), eos.end(), t) != eos.end(); }
    int max_window() const override { return wmax; }
    const std::vector<int>& tokens() const override { return toks; }
    std::string info() const override { return "model=hy4.1-flash engine_build=hy41"; }
    void put(const int* ids, int n) { toks.insert(toks.end(), ids, ids + n), all.insert(all.end(), ids, ids + n); }
    void cut(int n) { toks.resize((size_t) n), all.resize((size_t) n + 2); }

    // the rows of positions pos - SR .. pos - 1 of every window layer between card C and h
    void rings(Card& C, int pos, uint8_t* h, bool save) {
        const int a = std::max(0, pos - SR), n = pos - a;
        CK(cudaSetDevice(C.dev));
        for (size_t j = 0; j < wl.size(); ++j) {
            uint8_t *r = (uint8_t*) C.L[(size_t) wl[j]].cache, *m = h + j * SR * RB;
            for (int k = 0; k < n;) {
                const int s = (a + k) % RING, q = std::min(n - k, RING - s);
                if (save) CK(cudaMemcpyAsync(m + (size_t) k * RB, r + (size_t) s * RB, (size_t) q * RB, cudaMemcpyDeviceToHost, C.s));
                else CK(cudaMemcpyAsync(r + (size_t) s * RB, m + (size_t) k * RB, (size_t) q * RB, cudaMemcpyHostToDevice, C.s));
                k += q;
            }
        }
        CK(cudaStreamSynchronize(C.s)), CK(cudaSetDevice(E.K[0].dev));   // (this thread launches card 0's work)
    }
    uint8_t* take(int pos) {   // room for a copy at pos (nullptr: there is one)
        for (const Snap& s : snaps) if (s.pos == pos) return nullptr;
        if (spare.empty()) {   // all taken: the one whose neighbours are nearest goes (never the first, never the last)
            size_t lo = 0;
            int gap = 1 << 30;
            std::sort(snaps.begin(), snaps.end(), [](const Snap& a, const Snap& b) { return a.pos < b.pos; });
            for (size_t i = 1; i + 1 < snaps.size(); ++i) if (const int g = snaps[i + 1].pos - snaps[i - 1].pos; g < gap) gap = g, lo = i;
            spare.push_back(snaps[lo].h), snaps.erase(snaps.begin() + (long) lo);
        }
        uint8_t* h = spare.back();
        spare.pop_back();
        snaps.push_back({pos, h});
        return h;
    }
    void snapshot() { if (uint8_t* h = take((int) toks.size())) rings(E.K[0], (int) toks.size(), h, true); }
    void check_snaps() {   // tests: the copies against what the rings still have
        std::vector<uint8_t> t(wl.size() * SR * RB);
        uint8_t* h;
        CK(cudaHostAlloc((void**) &h, t.size(), cudaHostAllocPortable));
        for (const Snap& s : snaps) if ((int) toks.size() - s.pos <= SELF)
            for (Card& C : E.K) {
                rings(C, s.pos, h, true);
                size_t bad = 0, first = t.size();
                for (size_t i = 0; i < std::min((size_t) s.pos, (size_t) SR) * RB; ++i) if (h[i] != s.h[i]) ++bad, first = std::min(first, i);
                size_t all_bad = 0;
                for (size_t j = 0; j < wl.size(); ++j) all_bad += std::memcmp(h + j * SR * RB, s.h + j * SR * RB, std::min(s.pos, SR) * RB) != 0;
                std::fprintf(stderr, "hy41 serve: the copy at %d of %zu against card %d: %zu of %zu layers differ (%zu bytes of the first, from row %zu)\n", s.pos, toks.size(), C.c, all_bad, wl.size(), bad, first / RB);
            }
        CK(cudaFreeHost(h));
    }
    int rewind(int p) override {
        win_n = 0;
        const int n = (int) toks.size();
        if (p >= n) return n;
        int kept = p / KPOOL * KPOOL;   // (the indexer's group of the first new token is read from its start)
        if (n - kept > SELF) {
            int b = -1;
            for (int i = 0; i < (int) snaps.size(); ++i) if (snaps[(size_t) i].pos <= p && (b < 0 || snaps[(size_t) i].pos > snaps[(size_t) b].pos)) b = i;
            kept = b < 0 ? 0 : snaps[(size_t) b].pos / KPOOL * KPOOL;
            if (b >= 0) for (Card& C : E.K) rings(C, snaps[(size_t) b].pos, snaps[(size_t) b].h, false);
        }
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos > kept) spare.push_back(snaps[i].h), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        cut(kept), low = std::min(low, kept);
        return kept;
    }
    void windows(const int* ids, int n) {
        put(ids, n);
        const int p0 = (int) toks.size() - n;
        for (int i = 0; i < n; i += TW) {
            const int T = std::min(TW, n - i), p = p0 + i;
            E.window(&all[(size_t) p + 2], T, p, &all[(size_t) p], nx_);
            last_row = T - 1;
        }
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        win_n = 0;
        dp.print(), stats(), dp.start();
        if ((int) toks.size() + n > E.a.ctx) throw std::runtime_error("the prompt is longer than the context");
        E.kv_fit((int) toks.size() + n);
        const ReadPower::Hold more(n);   // HY41_READ_POWER: the higher limit while a long read runs
        int next = -1;
        bool big = false;
        for (int i = 0; i < n;) {
            const int left = n - i;
            // a chunk ends where a group of the indexer does, so that the next turn goes on from its copy without reading a token twice
            int T = std::min(left, E.a.chunk ? E.chunk_max : TW);
            if (E.a.chunk && T >= chunk_min) {
                put(ids + i, T);
                const int p = (int) toks.size() - T;
                for (int b = (p / snap_every + 1) * snap_every; b < p + T; b += snap_every) if (b - p >= KPOOL && b >= SR) take(b);
                E.keep_rows.clear();
                for (const Snap& s : snaps) if (s.pos > p && s.pos < p + T) E.keep_rows.push_back({s.pos, s.h});
                next = E.chunk(&all[(size_t) p + 2], T, p, ids + i + T, left - T), last_row = 0, big = big || T >= 256;
                i += T;
                snapshot();
            } else {
                T = std::min(left, 64);
                windows(ids + i, T), next = nx_[last_row], i += T;
            }
            if (!chunk_done(i)) { E.give_back(true); return -1; }
        }
        snapshot(), pend = (int) toks.size();
        if (env_i("HY41_CHECK_SNAPS", 0)) check_snaps();
        if (E.lent) E.give_back(true);   // the experts of this text into VRAM
        else if (big && E.lim > 1) E.crew([&](int i) { if (i < 2) E.settle(E.K[i]); });
        h0 = E.K[0].hits, m0 = E.K[0].miss;
        return next;
    }
    long h0 = 0, m0 = 0;
    void stats() {
        if (!dp.rounds) return;
        const long h = E.K[0].hits - h0, m = E.K[0].miss - m0;
        std::fprintf(stderr, "hy41 serve: experts: %.1f %% of the picks in VRAM\n", 100.0 * h / std::max(1l, h + m));
    }
    void verify(const int* w, int n, int* next) override {
        if (n < 1 || n > wmax) throw std::runtime_error("hy41: a window of " + std::to_string(n) + " tokens");
        const int p = (int) toks.size();
        if (p + n > E.a.ctx) throw std::runtime_error("the context is full");
        all.insert(all.end(), w, w + n);
        E.window(&all[(size_t) p + 2], n, p, &all[(size_t) p], next);
        all.resize((size_t) p + 2);
        std::copy(w, w + n, win_tok), win_n = n;
    }
    void commit(int a) override {   // the rows past a are written again by the next window
        if (a < 0 || a >= win_n) throw std::runtime_error("hy41: commit past its window");
        put(win_tok, a + 1);
        win_n = 0, last_row = a;
    }
    // ---- logits: row r of the last window (after a prompt: its last token's, wherever the read left it)
    const float* lrow(int c, int r) const { return E.K[c].lg + (size_t) (win_n ? r : last_row) * NVC; }
    const float* logits(int r) override {
        for (Card& C : E.K) CK(cudaSetDevice(C.dev)), CK(cudaMemcpy(row.data() + (size_t) NVC * C.c, lrow(C.c, r), (size_t) NVC * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(E.K[0].dev));
        return row.data();
    }
    static constexpr int TK_MAX = 1024;
    unsigned long long *tk_d[NC][2] = {}, *tk_h[NC] = {};
    int top_logits(int r, int k, float* vals, int* ids) override {
        if (k < 1 || k > TK_MAX || k > NVC) return -1;
        for (Card& C : E.K) {
            const int c = C.c;
            CK(cudaSetDevice(C.dev));
            int n = NVC, blocks = (n + 2047) / 2048, cur = 0;
            k_top_keys<<<blocks, 1024, 0, C.s>>>(lrow(c, r), nullptr, n, NVC * c, k, tk_d[c][cur]);
            while (blocks > 1) {
                n = blocks * k, blocks = (n + 2047) / 2048;
                k_top_keys<<<blocks, 1024, 0, C.s>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                cur = 1 - cur;
            }
            CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, C.s));
        }
        for (Card& C : E.K) CK(cudaSetDevice(C.dev)), CK(cudaStreamSynchronize(C.s));
        CK(cudaSetDevice(E.K[0].dev));
        int a = 0, b = 0;
        for (int i = 0; i < k; ++i) {
            const unsigned long long key = (b >= k || (a < k && tk_h[0][a] > tk_h[1][b])) ? tk_h[0][a++] : tk_h[1][b++];
            const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
            std::memcpy(&vals[i], &u, 4);
            ids[i] = (int) ~(uint32_t) key;
        }
        return k;
    }
    std::function<std::vector<int>(const std::vector<int>&, int)> own_drafts(int lookup) override {
        dp.lookup = lookup;
        if (!dp.nd && lookup < 1) return nullptr;
        return [this](const std::vector<int>& ctx, int room) { return dp.next(ctx, room, last_row); };
    }
};
}   // namespace hy41
