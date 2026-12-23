// ds4_serve.cuh (22 Dec 2026): serving. q4e's line protocol (q4e_serve.cpp, as engine-m5n has it) with this engine underneath: one
// conversation, prompts in chunks, drafts from the model's draft head (DS4_MTP) and the conversation itself checked in windows of up to TW
// tokens.
// Going back: the compressed rows only grow at their end, so an earlier position needs just the rings (the last raw rows and the
// compressors' last rows). Those of the compressors at ratio 4 hold 8 positions back (a window's turned-down drafts take up to 3 of them); further back
// the rings come from a copy in host memory, one after every chunk of a prompt. Both cards have the same rings, so card 0's copy serves both.
// V4.1: a chunk that the text goes on behind leaves the last layers out (Engine::plan_layers): a copy made there serves texts with enough tokens to come.
#pragma once
#include "q4e_serve.hpp"

namespace ds4 {
struct Serve : q4e::ServeEngine {
    static constexpr int BACK = 8, SELF = BACK - (TW - 1);   // positions back from a copy, from the rings as they are
    Engine& E;
    int wmax = 1, win_n = 0, win_tok[TW] = {};
    int chunk_min = std::max(1, env_i("DS4_CHUNK_MIN", 32));
    struct Snap { int pos; uint8_t* h; int lack; };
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

    void snapshot() {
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
        snaps.push_back({pos, h, E.lack});
        Card& K = E.cards[0];
        CK(cudaSetDevice(K.dev));
        for (const Layer& L : K.L) rings(L, [&](void* p, size_t n) { CK(cudaMemcpyAsync(h, p, n, cudaMemcpyDeviceToHost, K.s)), h += n; });
        CK(cudaStreamSynchronize(K.s));
    }
    int rewind(int p, int total) override {   // total: the new text's tokens
        win_n = 0;
        const int n = (int) E.toks.size();
        const bool whole = E.lack == 0 || total - n >= E.lack;   // (a read broken off, or gone on with by another text)
        if (p >= n && whole) return n;
        p = std::min(p, n);
        int kept = p;
        if ((n - p > SELF || !whole) && p > 0) {
            int b = -1;
            auto to = [&](int i) { return std::min(p, snaps[(size_t) i].pos); };
            for (int i = 0; i < (int) snaps.size(); ++i)
                if (snaps[(size_t) i].pos - p <= BACK && (!snaps[(size_t) i].lack || total - to(i) >= snaps[(size_t) i].lack + BACK) && (b < 0 || to(i) > to(b) || (to(i) == to(b) && snaps[(size_t) i].pos < snaps[(size_t) b].pos))) b = i;
            kept = b < 0 ? 0 : to(b);
            E.lack = b < 0 ? 0 : snaps[(size_t) b].lack;
            if (V41) E.mtp_fed = 0;   // (the drafter's rings too are the copy's: it reads its last 127 positions again)
            if (b >= 0)
                for (Card& K : E.cards) {
                    const uint8_t* h = snaps[(size_t) b].h;
                    CK(cudaSetDevice(K.dev));
                    for (const Layer& L : K.L) rings(L, [&](void* q, size_t m) { CK(cudaMemcpyAsync(q, h, m, cudaMemcpyHostToDevice, K.s)), h += m; });
                    CK(cudaStreamSynchronize(K.s));
                }
        }
        // copies past the new end describe another text (one up to BACK past it goes too: its last rows would)
        for (size_t i = 0; i < snaps.size();)
            if (snaps[i].pos > kept) spare.push_back(snaps[i].h), snaps.erase(snaps.begin() + (long) i);
            else ++i;
        E.toks.resize((size_t) kept);
        E.mtp_back(kept);
        return kept;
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
        for (int i = 0; i < n;) {
            const int left = n - i, T = TC && left >= chunk_min ? std::min(left, TC) : std::min(left, wmax);
            if (T > wmax) {
                next = E.run_chunk(ids + i, T, left - T);
            } else {
                E.run(ids + i, T, nx);
                next = nx[T - 1];
            }
            i += T;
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
            CK(cudaMemcpy(row.data() + (size_t) E.VH * K.c, lrow(K.c, r), (size_t) E.VH * 4, cudaMemcpyDeviceToHost));
        }
        return row.data();
    }
    static constexpr int TK_MAX = 1024;
    unsigned long long *tk_d[NC][2] = {}, *tk_h[NC] = {};
    int top_logits(int r, int k, float* vals, int* ids) override {
        if (k < 1 || k > TK_MAX || k > E.VH) return -1;
        for (Card& K : E.cards) {
            const int c = K.c;
            CK(cudaSetDevice(K.dev));
            int n = E.VH, blocks = (n + 2047) / 2048, cur = 0;
            k_top_keys<<<blocks, 1024, 0, K.s>>>(lrow(c, r), nullptr, n, E.VH * c, k, tk_d[c][cur]);
            while (blocks > 1) {
                n = blocks * k, blocks = (n + 2047) / 2048;
                k_top_keys<<<blocks, 1024, 0, K.s>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                cur = 1 - cur;
            }
            CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, K.s));
        }
        for (Card& K : E.cards) CK(cudaSetDevice(K.dev)), CK(cudaStreamSynchronize(K.s));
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

// ds4 --serve --native V4.gguf [--max-context N] [--spec K: drafts of the head in DS4_MTP] [--lookup K]; DS4_CHUNK: the prompt's chunks (16384; 0: windows of TW tokens)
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
    const int rc = q4e::serve(S, s);
    // straight out: the protocol's reader may still wait in stdin with its lock, which exit() would wait for
    quit_with(rc);
    return rc;
}
}  // namespace ds4
