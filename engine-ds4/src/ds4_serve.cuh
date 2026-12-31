// ds4_serve.cuh (22 Dec 2026): serving. q4e's line protocol (q4e_serve.cpp, as engine-m5n has it) with this engine underneath: one
// conversation, prompts in chunks, drafts from the model's draft head (DS4_MTP) and the conversation itself checked in windows of up to TW
// tokens.
// Going back: the compressed rows only grow at their end, so an earlier position needs just the rings (the last raw rows and the
// compressors' last rows). Those of the compressors at ratio 4 hold 8 positions back (a window's turned-down drafts take up to 3 of them); further back
// the rings come from a copy in host memory, one after every chunk of a prompt. Both cards have the same rings, so card 0's copy serves both.
// V4.1: a chunk that the text goes on behind leaves the last layers out (Engine::plan_layers): a copy made there serves texts with enough tokens to come.
// Another conversation's prompt parks the one the cards hold in RAM (ds4_park.cuh); DS4_PARK_DIR: on disk too, for the next start (ds4_park_disk.cuh).
#pragma once
#include "ds4_park.cuh"
#include "ds4_park_disk.cuh"
#include "q4e_serve.hpp"

namespace ds4 {
struct Serve : q4e::ServeEngine {
    static constexpr int BACK = 8, SELF = BACK - (TW - 1);   // positions back from a copy, from the rings as they are
    Engine& E;
    int wmax = 1, win_n = 0, win_tok[TW] = {};
    int chunk_min = std::max(1, env_i("DS4_CHUNK_MIN", 32));
    struct Snap { int pos; uint8_t* h; int lack, back = BACK; Park::Ram ram{}; };   // back: how far before pos it serves; ram: its copy in the pool, when it has one
    std::vector<Snap> snaps;
    std::vector<uint8_t*> spare;
    size_t snap_b = 0;
    std::vector<float> row;
    Drafts dp;   // which drafts are worth a wider window
    explicit Serve(Engine& e, int spec) : E(e), row((size_t) e.V), dp(e, spec, 0) {
        E.drafting = dp.nmtp > 0;
        for (const Layer& L : E.cards[0].L) rings(L, [&](void*, size_t n) { snap_b += n; });
        CK(cudaSetDevice(E.cards[0].dev));
        const int n = std::max(0, env_i("DS4_SNAPS", 24));
        for (int i = 0; i < n; ++i) {
            uint8_t* h;
            CK(cudaHostAlloc((void**) &h, snap_b, cudaHostAllocPortable));
            spare.push_back(h);
        }
        for (Card& K : E.cards) {
            CK(cudaSetDevice(K.dev));
            for (int i = 0; i < 2; ++i) CK(cudaMalloc((void**) &tk_d[K.c][i], (size_t) (E.VH / 2048 + 1) * TK_MAX * 8));
            CK(cudaHostAlloc((void**) &tk_h[K.c], (size_t) TK_MAX * 8, cudaHostAllocPortable));
        }
        for (const Layer& L : E.cards[0].L) if (L.cr) pk.bytes[0] += (size_t) (PARK_POS / L.cr) * (HD + (L.icomp ? ID : 0)) * 2;
        pk.bytes[1] = snap_b;
    }
    template <class F> static void rings(const Layer& L, F f) {
        f(L.raw, (size_t) 2 * WIN * HD * 2);
        if (!L.cr) return;
        const size_t rr = (size_t) L.crows;
        f(L.ck, rr * L.cw * 4), f(L.cs, rr * L.cw * 4);
        if (L.ratio == R4) f(L.ik, rr * 2 * ID * 4), f(L.is, rr * 2 * ID * 4);
    }
    int vocab() const override { return E.V; }
    int max_context() const override { return E.ctx; }
    bool is_eos(int t) const override { return t == eos; }
    int eos = 1;
    int max_window() const override { return wmax; }
    const std::vector<int>& tokens() const override { return E.toks; }
    std::string info() const override { return std::string(V41 ? "model=deepseek-v4.1-flash" : "model=deepseek-v4-flash") + " engine_build=ds4"; }

    void snapshot(int back = BACK) {
        const int pos = (int) E.toks.size();
        for (size_t i = 0; i < snaps.size(); ++i)
            if (snaps[i].pos == pos) {
                if (snaps[i].lack <= E.lack) return;
                spare.push_back(snaps[i].h), snaps.erase(snaps.begin() + (long) i);   // (this one is good for more texts)
                break;
            }
        if (spare.empty()) {
            if (snaps.empty()) return;
            size_t lo = 0;   // all taken: the earliest position's goes
            for (size_t i = 1; i < snaps.size(); ++i) if (snaps[i].pos < snaps[lo].pos) lo = i;
            spare.push_back(snaps[lo].h), snaps.erase(snaps.begin() + (long) lo);
        }
        uint8_t* h = spare.back();
        spare.pop_back();
        snaps.push_back({pos, h, E.lack, back});
        Card& K = E.cards[0];
        CK(cudaSetDevice(K.dev));
        for (const Layer& L : K.L) rings(L, [&](void* p, size_t n) { CK(cudaMemcpyAsync(h, p, n, cudaMemcpyDeviceToHost, K.s)), h += n; });
        CK(cudaStreamSynchronize(K.s));
    }
    // the copy that a text of total tokens goes on from when it shares the first p with these copies' text (-1: none)
    template <class S> static int pick(const std::vector<S>& v, int p, int total) {
        int b = -1;
        auto to = [&](int i) { return std::min(p, v[(size_t) i].pos); };
        for (int i = 0; i < (int) v.size(); ++i)
            if (v[(size_t) i].pos - p <= v[(size_t) i].back && (!v[(size_t) i].lack || total - to(i) >= v[(size_t) i].lack + BACK) && (b < 0 || to(i) > to(b) || (to(i) == to(b) && v[(size_t) i].pos < v[(size_t) b].pos))) b = i;
        return b;
    }
    void load(const uint8_t* from) {   // a copy's rings to both cards
        for (Card& K : E.cards) {
            const uint8_t* h = from;
            CK(cudaSetDevice(K.dev));
            for (const Layer& L : K.L) rings(L, [&](void* q, size_t m) { CK(cudaMemcpyAsync(q, h, m, cudaMemcpyHostToDevice, K.s)), h += m; });
            CK(cudaStreamSynchronize(K.s));
        }
    }
    int rewind(int p, int total) override {   // total: the new text's tokens
        win_n = 0;
        const int n = (int) E.toks.size();
        const bool whole = E.lack == 0 || total - n >= E.lack;   // (a read broken off, or gone on with by another text)
        if (p >= n && whole) return n;
        p = std::min(p, n);
        int kept = p;
        if ((n - p > SELF || !whole) && p > 0) {
            const int b = pick(snaps, p, total);
            kept = b < 0 ? 0 : std::min(p, snaps[(size_t) b].pos);
            E.lack = b < 0 ? 0 : snaps[(size_t) b].lack;
            if (V41) E.mtp_fed = 0;   // (the drafter's rings too are the copy's: it reads its last 127 positions again)
            if (b >= 0) load(snaps[(size_t) b].h);
        }
        // copies past the new end describe another text (one up to BACK past it goes too: its last rows would)
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos > kept) spare.push_back(snaps[i].h), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        E.toks.resize((size_t) kept);
        E.mtp_back(kept);
        low = std::min(low, kept);
        return kept;
    }
    int kept_at(int p, int total) const {   // what rewind(p, total) would answer
        const int n = (int) E.toks.size();
        const bool whole = E.lack == 0 || total - n >= E.lack;
        p = std::min(p, n);
        if (whole && n - p <= SELF) return p;
        const int b = pick(snaps, p, total);
        return b < 0 ? 0 : std::min(p, snaps[(size_t) b].pos);
    }
    // ---- conversations kept in RAM (ds4_park.cuh)
    Park pk;
    Stage stage;                        // the rows' way there
    std::shared_ptr<Park::Conv> link;   // the parked conversation that this one came from, or went into last
    int low = 0, pend = 0;              // the rows of the positions below `low` are still the ones `link` has; where the last prompt ended
    static constexpr int PARK_SNAPS = 6;
    void park_setup(long mib) {   // --conversation-cache-mib (0 or less: not given); DS4_PARK_MIB wins
        mib = std::max(0, env_i("DS4_PARK_MIB", mib > 0 ? (int) mib : 4096));
        pk.budget = (size_t) mib << 20, pk.keep_free = (size_t) std::max(0, env_i("DS4_PARK_FREE", 6144)) << 20;
        pk.min_len = std::max(1, env_i("DS4_PARK_MIN", 512)), pk.min_gain = (pk.min_len + 1) / 2;
        if (!pk.on() || spare.size() < PARK_SNAPS + 1) {
            pk.budget = 0;
            if (const char* d = std::getenv("DS4_PARK_DIR"); d && *d) std::fprintf(stderr, "ds4 serve: no parking in RAM, so none in DS4_PARK_DIR either: conversations go there through RAM\n");
            return;
        }
        stage.setup(pk.bytes[0], E.cards);
        std::fprintf(stderr, "ds4 serve: other conversations wait in up to %ld MiB of RAM (DS4_PARK_MIB), %.1f KB a token and %.0f MB a copy of the rings\n", mib,
                     pk.bytes[0] / 1024. / PARK_POS, snap_b / 1e6);
        pd.setup(E.g.files, std::string(V41 ? "v4.1" : "v4") + " layers " + std::to_string(E.cards[0].L.size()) + " cards " + std::to_string(NC) + (DS4_P5000 ? " p5000" : ""), pk.bytes, pk.min_gain);
        if (pd.on()) pk.leaves = [this](const Park::Conv& e) { pd.save(e); };
    }
    // ---- and on disk (ds4_park_disk.cuh)
    ParkDisk pd;
    std::shared_ptr<Park::Conv> from_disk(const std::string& path) {
        const auto e = pd.load(path, [&](int kind, const std::vector<int>& toks) {
            Park::Ram r;
            while (!(r = pk.take(kind)) && pk.drop_one(toks, nullptr, nullptr))
                if (link && std::find(pk.conv.begin(), pk.conv.end(), link) == pk.conv.end()) {   // the one just parked had to go too: its memory is free once nothing here holds it
                    link.reset();
                    for (Snap& s : snaps) s.ram.reset();
                }
            return r;
        });
        if (e) pk.conv.push_back(e);
        return e;
    }
    // the engine ends: its own conversation and the ones in RAM that no later one goes on from, the last used last
    void save_all() {
        if (!pd.on()) return;
        if ((int) E.toks.size() >= pd.min_len) park(nullptr);
        std::sort(pk.conv.begin(), pk.conv.end(), [](const auto& a, const auto& b) { return a->used < b->used; });
        for (size_t i = 0; i < pk.conv.size(); ++i) {
            bool old = false;
            for (size_t j = i + 1; j < pk.conv.size(); ++j) old = old || pd.older(pk.conv[i]->toks, pk.conv[i]->pend, pk.conv[j]->toks);
            if (!old) pd.save(*pk.conv[i]);
        }
    }
    long conversation_cache_mib() const override { return (long) (pk.budget >> 20); }
    // the compressed rows of positions a .. b - 1 and e's pieces. Both cards have all of them: card 0's are saved
    void park_rows(const Park::Conv& e, int a, int b, bool save) {
        std::vector<Stage::Part> parts;
        for (int i = a / PARK_POS; i * PARK_POS < b; ++i) {
            const int lo = std::max(a, i * PARK_POS), hi = std::min(b, (i + 1) * PARK_POS);
            parts.push_back({e.rows[(size_t) i]->p, {}});
            size_t o = 0;
            for (size_t il = 0; il < E.cards[0].L.size(); ++il) {
                const int cr = E.cards[0].L[il].cr;
                if (!cr) continue;
                for (int j = 0; j < (E.cards[0].L[il].icomp ? 2 : 1); ++j) {
                    // (a block that a or b cuts is not a whole row yet: the compressors' rings make it again)
                    const size_t row = (size_t) (j ? ID : HD) * 2, r = (size_t) (i * (PARK_POS / cr)), r0 = (size_t) (lo / cr), r1 = (size_t) (hi / cr);
                    for (const Card& K : E.cards)
                        if (r1 > r0 && !(save && K.c)) parts.back().copy.push_back({K.c, (uint8_t*) (j ? K.L[il].icomp : K.L[il].comp) + r0 * row, o + (r0 - r) * row, (r1 - r0) * row});
                    o += (size_t) (PARK_POS / cr) * row;
                }
            }
        }
        stage.run(parts, save, [&](int c) { return E.cards[(size_t) c].s; });
        for (Card& K : E.cards) CK(cudaSetDevice(K.dev)), CK(cudaStreamSynchronize(K.s));
    }
    // the engine's own conversation into the pool: into the one it came from when it left (almost) nothing of that one's last prompt behind, else as a new
    // one (with that one's pieces below the fork). `need` is about to come back: it stays as it is. Both cards idle
    bool park(const Park::Conv* need) {
        const double t0 = now_s();
        const int len = (int) E.toks.size();
        snapshot(SELF);   // its end (a window's turned-down drafts may have written behind it)
        const bool same = link && link.get() != need && low + pk.min_gain > link->pend;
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
            std::fprintf(stderr, "ds4 serve: a conversation of %d tokens is too long for DS4_PARK_MIB: not kept\n", len);
            return false;
        }
        const auto get = [&](int kind) {
            Park::Ram r;
            while (!(r = pk.take(kind)) && pk.drop_one(E.toks, same ? link.get() : nullptr, need))
                if (link && !same && std::find(pk.conv.begin(), pk.conv.end(), link) == pk.conv.end()) link.reset();
            return r;
        };
        std::vector<Park::Ram> st;
        while (rows.size() < np) {
            rows.push_back(get(0));
            if (!rows.back()) break;
        }
        for (size_t i = 0; i < keep.size() && rows.back(); ++i) {
            st.push_back(keep[i]->ram ? keep[i]->ram : get(1));
            if (!st.back()) break;
        }
        if (st.size() != keep.size() || !st.back()) {
            std::fprintf(stderr, "ds4 serve: no room in RAM for a conversation of %d tokens: not kept\n", len);
            return false;
        }
        const std::shared_ptr<Park::Conv> e = same ? link : std::make_shared<Park::Conv>();
        e->rows = std::move(rows), e->toks = E.toks, e->pend = pend, e->snaps.clear();
        RamCopy rc;
        for (size_t i = 0; i < st.size(); ++i) {
            if (!keep[i]->ram) rc.add(st[i]->p, keep[i]->h, pk.bytes[1]), keep[i]->ram = st[i];
            e->snaps.push_back({keep[i]->pos, keep[i]->lack, keep[i]->back, st[i]});
        }
        rc.run();
        park_rows(*e, have, len, true);
        if (!same) pk.conv.push_back(e);
        e->used = ++pk.tick, link = e, low = len;
        std::fprintf(stderr, "ds4 serve: a conversation of %d tokens kept in RAM (%d of them new) in %.0f ms; %zu there, %.2f GB\n", len, len - have, (now_s() - t0) * 1e3,
                     pk.conv.size(), (pk.held - pk.spare[0].size() * pk.bytes[0] - pk.spare[1].size() * pk.bytes[1]) / 1e9);
        return true;
    }
    // e back on the cards, up to its copy i
    void unpark(const std::shared_ptr<Park::Conv>& e, int i) {
        const double t0 = now_s();
        const int k = e->snaps[(size_t) i].pos;
        for (const Snap& s : snaps) spare.push_back(s.h);
        snaps.clear();
        RamCopy rc;
        for (const Park::Snap& x : e->snaps)
            if (x.pos <= k) {
                snaps.push_back({x.pos, spare.back(), x.lack, x.back, x.r}), spare.pop_back();
                rc.add(snaps.back().h, x.r->p, pk.bytes[1]);
            }
        rc.run();
        E.toks.assign(e->toks.begin(), e->toks.begin() + k);
        park_rows(*e, 0, k, false);
        load(snaps.back().h);
        E.lack = snaps.back().lack, E.other_text(k);
        win_n = 0, link = e, low = pend = k, e->used = ++pk.tick;
        std::fprintf(stderr, "ds4 serve: a parked conversation is back at %d of its %zu tokens in %.0f ms\n", k, e->toks.size(), (now_s() - t0) * 1e3);
    }
    // before a request reads: a parked conversation that holds more of its prompt comes back; the engine's own one is kept when the prompt leaves it
    // well before its last prompt's end (a next turn goes on from about there, so nothing moves)
    void batch_adopt(const int* ids, int n) override {
        if (!pk.on() || n < 2) return;
        const int own = kept_at(Park::common(E.toks, ids, n - 1), n);
        int k = 0, at = -1;
        std::shared_ptr<Park::Conv> e;
        for (const auto& x : pk.conv) {
            const int s = Park::common(x->toks, ids, n - 1), i = pick(x->snaps, s, n), r = i < 0 ? 0 : std::min(s, x->snaps[(size_t) i].pos);
            if (r > k || (e && r == k && x->used > e->used)) e = x, k = r, at = i;
        }
        std::string file;   // one on disk that holds well more of it
        int kd = std::max(own, k) + pk.min_gain - 1;
        for (ParkDisk::File& f : pd.files) {
            if (f.rows.size() * pk.bytes[0] + f.snaps.size() * pk.bytes[1] > pk.budget) continue;   // (written with a larger DS4_PARK_MIB: it would only throw the others out)
            const int s = Park::common(f.toks, ids, n - 1), i = pick(f.snaps, s, n), r = i < 0 ? 0 : std::min(s, f.snaps[(size_t) i].pos);
            if (r > kd) file = f.path, kd = r, at = i, f.used = ParkDisk::wall();
        }
        if (!file.empty()) e.reset(), k = kd;
        const bool back = (e || !file.empty()) && k >= own + pk.min_gain;
        if (pend - (back ? 0 : own) >= pk.min_len) park(back ? e.get() : nullptr);
        if (!file.empty()) e = from_disk(file);   // (nullptr: the prompt is read as if it had not been there)
        if (back && e) unpark(e, at);
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        win_n = 0;
        if (dp.rounds)
            std::fprintf(stderr, "ds4 serve: the last reply: %ld windows (%ld %ld %ld %ld of 1-4 tokens at %.1f %.1f %.1f %.1f ms); drafts: %ld of %ld of the head stood, %ld of %ld of "
                                 "the text; expert picks: %.1f %% in VRAM, %.1f %% on the CPU\n", dp.rounds, dp.wn[1], dp.wn[2], dp.wn[3], dp.wn[4], dp.c[1], dp.c[2], dp.c[3], dp.c[4],
                         dp.a_mt, dp.n_mt, dp.a_lk, dp.n_lk,
                         100.0 * (E.cache.hits - h0) / std::max(1L, E.cache.hits - h0 + E.cache.misses - m0), 100.0 * (E.cache.cpu - c0) / std::max(1L, E.cache.hits - h0 + E.cache.misses - m0));
        dp.start();
        int next = -1, nx[TW];
        const int TC = E.cards[0].pf.TC;
        if ((int) E.toks.size() + n > E.ctx) throw std::runtime_error("the prompt is longer than the context");
        ReadPower::Hold more(TC && n >= chunk_min ? n : 0);
        for (int i = 0; i < n;) {
            const int left = n - i, T = TC && left >= chunk_min ? std::min(left, TC) : std::min(left, wmax);
            if (T > wmax) {
                next = E.run_chunk(ids + i, T, left - T);
            } else {
                E.run(ids + i, T, nx);
                next = nx[T - 1];
            }
            i += T, pend = (int) E.toks.size();
            if (T > wmax) snapshot();
            if (!chunk_done(i)) return -1;
        }
        snapshot();
        h0 = E.cache.hits, m0 = E.cache.misses, c0 = E.cache.cpu;
        return next;
    }
    long h0 = 0, m0 = 0, c0 = 0;
    void verify(const int* w, int n, int* next) override {
        if (n < 1 || n > wmax) throw std::runtime_error("ds4: a window of " + std::to_string(n) + " tokens");
        if ((int) E.toks.size() + n > E.ctx) throw std::runtime_error("the context is full");
        E.win(w, n, next);
        std::copy(w, w + n, win_tok), win_n = n;
    }
    void commit(int a) override {   // the rows past a are written again by the next window
        if (a < 0 || a >= win_n) throw std::runtime_error("ds4: commit past its window");
        E.toks.insert(E.toks.end(), win_tok, win_tok + a + 1);
        win_n = 0;
    }
    // ---- logits: row r of the last window (after a prompt: its last row, wherever the read left it)
    const float* lrow(int c, int r) const { return E.cards[c].lg + (size_t) (win_n ? r : E.last_row) * E.VH; }
    const float* logits(int r) override {
        for (Card& K : E.cards) {
            CK(cudaSetDevice(K.dev));
            CK(cudaMemcpy(row.data() + (size_t) E.v0(K.c), lrow(K.c, r), (size_t) E.vr(K.c) * 4, cudaMemcpyDeviceToHost));
        }
        return row.data();
    }
    static constexpr int TK_MAX = 1024;
    unsigned long long *tk_d[NC][2] = {}, *tk_h[NC] = {};
    int top_logits(int r, int k, float* vals, int* ids) override {
        if (k < 1 || k > TK_MAX || k > E.vr(NC - 1)) return -1;
        for (Card& K : E.cards) {
            const int c = K.c;
            CK(cudaSetDevice(K.dev));
            int n = E.vr(c), blocks = (n + 2047) / 2048, cur = 0;
            k_top_keys<<<blocks, 1024, 0, K.s>>>(lrow(c, r), nullptr, n, E.v0(c), k, tk_d[c][cur]);
            while (blocks > 1) {
                n = blocks * k, blocks = (n + 2047) / 2048;
                k_top_keys<<<blocks, 1024, 0, K.s>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                cur = 1 - cur;
            }
            CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, K.s));
        }
        for (Card& K : E.cards) CK(cudaSetDevice(K.dev)), CK(cudaStreamSynchronize(K.s));
        int idx[NC] = {};
        for (int i = 0; i < k; ++i) {
            int best = -1;
            unsigned long long key = 0;
            for (int c = 0; c < NC; ++c)
                if (idx[c] < k && (best < 0 || tk_h[c][idx[c]] > key)) best = c, key = tk_h[c][idx[c]];
            ++idx[best];
            const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
            std::memcpy(&vals[i], &u, 4);
            ids[i] = (int) ~(uint32_t) key;
        }
        return k;
    }
    std::function<std::vector<int>(const std::vector<int>&, int)> own_drafts(int lookup) override {
        const int policy = env_i("DS4_LOOKUP_POLICY", 1);
        if (wmax < 2 || policy == 0) return nullptr;
        if (policy == 2)   // a test of the windows: the reply before this one as drafts, some of them wrong (the reply must stay the same)
            return [this](const std::vector<int>& ctx, int room) {
                static std::map<int, int> old;
                const int p = (int) ctx.size();
                old[p - 1] = ctx.back();
                std::vector<int> d;
                for (int k = 0; k < std::min(room, wmax - 1) && old.count(p + k); ++k) d.push_back((p + k) % 5 ? old[p + k] : (old[p + k] + 1) % E.V);
                ++dp.rounds;
                return d;
            };
        dp.lookup = lookup;
        if (!dp.nmtp && lookup < 1) return nullptr;
        return [this](const std::vector<int>& ctx, int room) { return dp.next(ctx, std::min(room, wmax - 1)); };
    }
};

// ds4 --serve --native V4.gguf [--max-context N] [--spec K: drafts of the head in DS4_MTP] [--lookup K] [--conversation-cache-mib N]; DS4_CHUNK: the prompt's chunks (16384; 0: windows of TW tokens)
static int serve_main(int argc, char** argv) {
    const q4e::ServeArgs s = q4e::parse_serve_args(argc, argv);
    Args a;
    a.model = s.model, a.ctx = s.max_ctx, a.chunk = std::max(0, std::min(env_i("DS4_CHUNK", 16384), s.max_ctx)), a.slots = env_i("DS4_SLOTS", 0), a.virt = env_i("DS4_VIRTUAL", 0) != 0;
    g_threads = env_i("DS4_LOAD_THREADS", 8);
    Engine& E = *new Engine(a);   // (never taken down: an error must end the program, not wait for threads)
    E.load();
    Serve S(E, s.spec);
    S.wmax = TW;
    S.eos = (int) E.g.i("tokenizer.ggml.eos_token_id");
    S.park_setup(s.cache_mib);
    if (S.pd.on()) signal(SIGPIPE, SIG_IGN), E.ending = q4e::end_serving;   // (a server that stops goes first: a closed pipe must not end the engine before it has saved)
    const int rc = q4e::serve(S, s);
    if (!rc) S.save_all();
    // straight out: the protocol's reader may still wait in stdin with its lock, which exit() would wait for
    quit_with(rc);
    return rc;
}
}  // namespace ds4
