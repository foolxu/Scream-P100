// mg_draft.cuh (21 Dec 2026): the host side of Glimmer's DFlash 2 drafter (kernels: mg_df2.cuh), included by mg.cu inside namespace mg after
// Engine. A round: the target's window leaves its features (Card::wfeat); the committed rows go into the drafter's context at the next
// draft (or before a window that has no room behind them: without drafts, eight tokens at a time); the block of R rows; the cards' top-16; the walk
// over the selector's lattice here.
#pragma once

struct Drafter {
    Model& M;
    Engine& E;
    q4e::GgufMin g;
    struct Lay {
        Mat qkv, o, gu, fd;
        uint4 *pa = nullptr, *pf = nullptr;                          // the convolutions' projections (f16, 1664 x N, IL32; split: this card's 832 rows)
        float *an, *fn, *qn, *kn, *ab, *fb;
        __half *K, *V;                                               // [D2KV][D2RING][HD]
    };
    struct Dev {
        Lay L[D2L];
        Mat fc, kv;                                                  // kv: every layer's k and v rows (the context's rows go into all layers at once)
        float* kns;                                                  // their norms' weights [D2L][HD]
        __half *Ks, *Vs;                                             // the layers' rings one after another
        uint4* sel = nullptr;                                        // selector_hidden (split: this card's half of its rows)
        float *encn, *outn, *maskrow;
        LrX lx{};                                                    // fc's prepared vectors
        float *x, *xn, *cx, *dyn, *dynp, *qkv, *ap, *o, *gu, *logits, *half, *kvb, *tv1, *tv, *gate, *gatep;
        int *ti1, *ti;
        __half* ff;                                                  // a read chunk's piece
    } D[NC];
    // 30 Dec: the block through the windows' kernels (Engine::nw; MG_D2_NW=0: its launches of 21-22 Dec)
    const bool nw = E.nw && !(env("MG_D2_NW") && std::atoi(env("MG_D2_NW")) == 0);
    int R = env("MG_D2_ROWS") ? std::atoi(env("MG_D2_ROWS")) : 0;     // the block's rows (a guess less); 0: 4 or 8 as the text goes (rows())
    bool own_rows = false;
    float qmin = env("MG_D2_QMIN") ? (float) std::atof(env("MG_D2_QMIN")) : 0.f;   // > 0: drafts up to the first with q under it (no plan)
    bool all = false;                                                 // every draft (the judge)
    // the plan: n drafts so that (tokens expected) x (what a token costs) - (the window's time) is largest. The chance of a draft from
    // its q (measured on 7,719 places of 20 replies, 22 Dec), a window's time per size and a token's time as running means of this process
    double tw[WMAX + 1] = {0, 16.2, 17.8, 19.5, 21.5, 25, 27.5, 30, 32}, tok_ms = 9.5;   // (at 125 W; the launches of 21-22 Dec: 19.3 .. 38.5, 11: set below)
    void window_time(int n, double s) {
        const double ms = s * 1e3;
        if (ms < 4 * tw[n]) {   // the sizes not seen move along a little (a deeper conversation: all of them take longer)
            const double d = ms - tw[n];
            for (int i = 1; i <= WMAX; ++i) tw[i] += (i == n ? 0.05 : 0.02) * d;
        }
        last_w = ms, last_n = n;
    }
    double last_w = 0, last_d = 0;
    int last_n = 1;
    void round_done(int produced) {   // tokens a round gave
        const double a = 0.02;
        r_ms += a * (last_w + last_d - r_ms), r_tok += a * (produced - r_tok);
        tok_ms = r_ms / r_tok;
        learn(produced - 1), rows(produced), pays(produced);
        last_d = 0;
    }
    // drafts only where they pay (22 Dec): where few of them stand (free prose), a token a window is quicker than the drafter's block and a wider
    // window. A reply's decaying sums (32 rounds) of time and tokens against a one-token window's time: when drafts are 4 % slower, none for
    // `hold` tokens, then another try, each next pause twice as long. The replies are the same either way. MG_D2_HOLD=0: drafts always
    int off_hold = env("MG_D2_HOLD") ? std::atoi(env("MG_D2_HOLD")) : 48, off = 0, hold = 0, tried = 0;
    double p_ms = 0, p_tok = 0;
    void try_drafts() { tried = 0, p_ms = 4 * tw[1], p_tok = 5; }
    void new_reply() {
        off = 0, hold = off_hold, f_exp = f_got = 0;
        try_drafts();
    }
    void pays(int produced) {
        if (off_hold <= 0) return;
        if (off > 0) {
            off = std::max(0, off - produced);
            return;
        }
        if (last_d <= 0) return;   // (no room for drafts this round)
        p_ms += last_w + last_d - p_ms / 32, p_tok += produced - p_tok / 32;
        if (p_ms > 1.04 * p_tok * tw[1]) {
            off = hold, hold = std::min(2 * hold, 256);
            try_drafts();
        } else if (++tried >= 64) hold = off_hold;
    }
    // the next block's rows (22 Dec): the first guesses of a block of 4 are as good as those of 8 (accepted 1.23 of 3 against 1.24 on 5,004 places)
    // and it takes 4.0 ms, not 5.9. 8 after a block of 4 whose guesses were all offered and all stood, as long as 4 or more pay
    int last_nd = 0;
    double last_cum = 0;   // the chance that the whole block stood
    void rows(int produced) {
        if (!own_rows || last_d <= 0) return;
        R = (R == 4 && last_nd == 3 && (produced == 4 || last_cum > 0.5)) || (R == WMAX && last_nd >= 4) ? WMAX : 4;
    }
    // this reply's own rate (22 Dec): the table's chances of failing, times failures seen / expected in this reply (decaying sums, 6 expected ones
    // to begin with). Code the drafter knows by heart gets more drafts than the table alone would give it, free prose fewer
    double f_exp = 0, f_got = 0;
    double stands(float q) const { return 1 - std::min(1.0, (1 - chance(q)) * std::max(0.625, std::min(1.6, (f_got + 6) / (f_exp + 6)))); }
    void learn(int stood) {
        if (last_d <= 0) return;
        f_exp *= 0.99, f_got *= 0.99;
        for (int i = 0; i < std::min(last_nd, stood + 1); ++i) f_exp += 1 - chance(lastq[(size_t) i]), f_got += i >= stood;
    }
    double r_ms = 33, r_tok = 3;
    static float chance(float q) {   // how often a draft of confidence q stood when all before it did
        static const float x[] = {0.f, 0.17f, 0.256f, 0.352f, 0.451f, 0.549f, 0.649f, 0.752f, 0.842f, 0.912f, 0.956f, 0.982f, 0.995f, 1.f};
        static const float y[] = {0.f, 0.055f, 0.10f, 0.21f, 0.315f, 0.393f, 0.463f, 0.549f, 0.656f, 0.736f, 0.798f, 0.866f, 0.936f, 0.995f};
        int i = 1;
        while (i < 13 && q > x[i]) ++i;
        return y[i - 1] + (y[i] - y[i - 1]) * std::min(1.f, (q - x[i - 1]) / (x[i] - x[i - 1]));
    }
    int inj_lo = 0, inj_hi = 0, top = 0;                             // the context's rows [inj_lo, inj_hi); top: one past the last ring row written
    int pend = 0;                                                    // committed rows (at inj_hi .., features in wfeat[0, pend)) not in the context yet
    int inj = 0;                                                     // of them, what the running window puts into the context first
    float *hx = nullptr, *htv[NC] = {}, *hgate = nullptr;
    int* hti[NC] = {};
    std::vector<uint16_t> A, B;                                      // the selector's codebooks (BF16), in RAM
    double t_draft = 0;
    long rounds = 0, offered = 0;
    bool warned = false;
    std::vector<float> lastq;

    static float bf(uint16_t b) {
        const uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    // rows x N BF16 (a multiple of 32 rows) as f16 in IL32 (8 weights a lane); tap >= 0: a convolution's rows of this tap only ([2 sides][2 taps][D2NG] rows)
    // (tap < 0: nr rows from r0 on, 0: all)
    uint4* up_h(Card& K, const q4e::GTensor& t, int tap = -1, int r0 = 0, int nr = 0) {
        const int all = (int) t.ne[1], cols = (int) t.ne[0], rows = tap >= 0 ? all / 2 : nr ? nr : all;
        if (t.type != q4e::G_BF16 || cols != N || rows % 32 || (tap >= 0 && all != D2DYN)) throw std::runtime_error("mg: drafter: " + t.name);
        const uint16_t* s = (const uint16_t*) t.data;
        std::vector<__half> h((size_t) rows * cols);
        for (int r = 0; r < rows; ++r) {
            const uint16_t* a = s + (size_t) (tap < 0 ? r0 + r : (r / D2NG * 2 + tap) * D2NG + r % D2NG) * cols;
            for (int c = 0; c < cols; ++c) h[((size_t) (r / 32) * cols * 32) + (size_t) (c / 8) * 256 + (r % 32) * 8 + c % 8] = __float2half(bf(a[c]));
        }
        uint4* p = (uint4*) dalloc(K, h.size() * 2);
        CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        return p;
    }
    static std::vector<float> neox(const q4e::GTensor& t) {   // a norm's weights in the order of the heads' rows (up_cat)
        if (t.type != q4e::G_F32 || t.ne[0] != HD) throw std::runtime_error("mg: drafter: " + t.name);
        std::vector<float> v(HD);
        for (int i = 0; i < HD; ++i) v[(size_t) i] = ((const float*) t.data)[(i >> 1) + (i & 1) * (HD / 2)];
        return v;
    }
    static constexpr int KV5 = D2L * 2 * D2KV * HD;
    void load(int c) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        const size_t v0 = K.vram;
        const int kv = D2KV * HD, tap = nw ? c : -1;
        const size_t ring = (size_t) kv * D2RING;
        d.Ks = halloc(K, ring * D2L), d.Vs = halloc(K, ring * D2L), d.kns = falloc(K, D2L * HD);
        std::vector<RowPart> kvp;
        for (int il = 0; il < D2L; ++il)
            for (const char* n : {"attn_k.weight", "attn_v.weight"}) kvp.push_back({&g.t("blk." + std::to_string(il) + "." + n), (int64_t) kv * c, kv, n[5] == 'k'});
        d.kv = up_cat(K, kvp);
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            auto t = [&](const char* n) -> const q4e::GTensor& { return g.t("blk." + std::to_string(il) + "." + n); };
            L.qkv = up_cat(K, {{&t("attn_q.weight"), (int64_t) QC * c, QC, true}, {&t("attn_k.weight"), (int64_t) kv * c, kv, true}, {&t("attn_v.weight"), (int64_t) kv * c, kv}});
            L.o = up_cols(K, t("attn_output.weight"), NBO * c, NBO);
            L.gu = up_cat(K, {{&t("ffn_gate.weight"), (int64_t) FFC * c, FFC}, {&t("ffn_up.weight"), (int64_t) FFC * c, FFC}});
            L.fd = up_cols(K, t("ffn_down.weight"), NBD * c, NBD);
            L.pa = up_h(K, t("attn_conv_proj.weight"), tap), L.pf = up_h(K, t("ffn_conv_proj.weight"), tap);
            L.an = up_f32(K, t("attn_norm.weight")), L.fn = up_f32(K, t("ffn_norm.weight"));
            const std::vector<float> qn = neox(t("attn_q_norm.weight")), kn = neox(t("attn_k_norm.weight"));
            L.qn = falloc(K, HD), L.kn = d.kns + il * HD;
            CK(cudaMemcpy(L.qn, qn.data(), HD * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(L.kn, kn.data(), HD * 4, cudaMemcpyHostToDevice));
            L.ab = up_f32(K, t("attn_conv_base")), L.fb = up_f32(K, t("ffn_conv_base"));
            L.K = d.Ks + il * ring, L.V = d.Vs + il * ring;
        }
        d.fc = up_rows(K, g.t("fc.weight"), (int64_t) N / 2 * c, N / 2);
        if (nw) d.sel = up_h(K, g.t("selector_hidden.weight"), -1, D2R / 2 * c, D2R / 2);
        else if (c == 0) d.sel = up_h(K, g.t("selector_hidden.weight"));
        d.encn = up_f32(K, g.t("enc.output_norm.weight")), d.outn = up_f32(K, g.t("output_norm.weight"));
        d.maskrow = falloc(K, N);
        std::vector<float> m(N);
        deq_q4k_row(M.embd + (size_t) D2MASK * NBN * QB, NBN, m.data());
        CK(cudaMemcpy(d.maskrow, m.data(), N * 4, cudaMemcpyHostToDevice));
        d.lx.xh = (uint4*) dalloc(K, (size_t) WMAX * d.fc.nb * 32 * 16), d.lx.ssn = falloc(K, (size_t) WMAX * d.fc.nb * 8), d.lx.un = falloc(K, LWP * WMAX);
        const size_t P = PIECE, W = WMAX;
        d.x = falloc(K, P * N), d.xn = falloc(K, P * N), d.cx = falloc(K, W * N), d.dyn = falloc(K, W * D2DYN), d.dynp = falloc(K, W * D2DYN * D2SEG);
        d.qkv = falloc(K, 6 * W * D2QKV), d.o = falloc(K, W * QC), d.gu = falloc(K, 6 * W * 2 * FFC), d.logits = falloc(K, W * VH);
        d.half = falloc(K, P * N / 2), d.kvb = falloc(K, P * KV5);
        if (!nw) d.ap = falloc(K, W * D2H * (D2WIN / WT + 3) * APART);
        d.tv1 = falloc(K, W * D2TS * D2K), d.tv = falloc(K, W * D2K), d.gate = falloc(K, W * D2R), d.gatep = falloc(K, W * D2R * D2SEG);
        d.ti1 = (int*) falloc(K, W * D2TS * D2K), d.ti = (int*) falloc(K, W * D2K);
        K.wfeat = falloc(K, W * D2FC), K.rfeat = halloc(K, (size_t) M.tmax * D2FC);
        CK(cudaHostAlloc((void**) &htv[c], W * D2TS * D2K * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hti[c], W * D2TS * D2K * 4, cudaHostAllocPortable));
        std::fprintf(stderr, "mg: drafter: card %d: %.2f GiB\n", c, (K.vram - v0) / 1073741824.0);
    }
    static constexpr int PIECE = 256;   // rows of a read chunk's features at a time
    Drafter(Model& m, Engine& e, const std::string& path) : M(m), E(e), g(path) {
        if (!g_il) throw std::runtime_error("mg: the drafter needs MG_LR=1");
        if (g.i("dflash.embedding_length") != N || g.i("dflash.block_count") < D2L || g.i("dflash.selector_rank") != D2R)
            throw std::runtime_error("mg: " + path + " is not Muse Glimmer 1.5's DFlash 2 drafter");
        auto book = [&](const char* n) {
            const auto& t = g.t(n);
            if (t.type != q4e::G_BF16 || t.ne[0] != D2R || t.ne[1] < VOCAB) throw std::runtime_error(std::string("mg: drafter: ") + n);
            const uint16_t* p = (const uint16_t*) t.data;
            return std::vector<uint16_t>(p, p + (size_t) D2R * VOCAB);
        };
        A = book("selector_predecessor.weight"), B = book("selector_successor.weight");
        CK(cudaHostAlloc((void**) &hx, N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hgate, (size_t) WMAX * D2R * 4, cudaHostAllocPortable));
        std::thread t1([&]() { load(1); });
        load(0);
        t1.join();
        own_rows = R <= 0;
        R = own_rows ? 4 : std::max(2, std::min(R, WMAX));
        if (!nw) {
            const double t[WMAX + 1] = {0, 19.3, 21.1, 23.5, 27.1, 30.7, 33.5, 36, 38.5};
            std::copy(t, t + WMAX + 1, tw), tok_ms = 11.0;
        }
        E.before_window = [this](int c) {
            if (inj > 0) inject_window(c, inj_hi, inj);
        };
    }
    // ---- the context
    void kv_of(Card& K, Dev& d, int pos0, int n) {   // n rows into every layer's rings: from the vector in K.lx (a window's), or a read's piece in K.xa16
        const dim3 g(D2KV, n, D2L);
        if (n > WMAX) {
            gemm_q4k(d.kv.d, d.kv.rows, d.kv.nb, K.xa16, n, d.kvb, KV5, K.st);
            k_d2_heads<1><<<g, HD, 0, K.st>>>(d.kvb, KV5, 0, nullptr, d.kns, pos0, THETA, d.Ks, d.Vs);
        } else if (nw) {
            E.lw_T(K, Engine::QKV, d.kv, K.lx, n, d.kvb, KV5);
            k_d2_heads<LWP><<<g, HD, 0, K.st>>>(d.kvb, KV5, 0, nullptr, d.kns, pos0, THETA, d.Ks, d.Vs, (size_t) n * KV5);
        } else {
            E.lr_T(K, Engine::D2KVK, d.kv, K.lx, n, d.kvb, KV5);
            k_d2_heads<SG_D2KV><<<g, HD, 0, K.st>>>(d.kvb, KV5, 0, nullptr, d.kns, pos0, THETA, d.Ks, d.Vs, (size_t) n * KV5);
        }
    }
    static constexpr float THETA = 500000.f;
    template <int NSEG>
    void joinp(Card& K, int T, const float* dy, const float* b, float* x, const float* wn, float* xn) {
        const size_t ss = (size_t) T * N;
        const unsigned k = K.jk++;
        if (E.xw == 4) k_d2_joinp<4, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
        else if (E.xw == 2) k_d2_joinp<2, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
        else k_d2_joinp<1, NSEG><<<T, 1024, 0, K.st>>>(K.part, ss, K.XF, K.X, k, K.c, dy, b, x, wn, xn);
    }
    void inject_window(int c, int pos0, int n) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        k_lrprep<0, D2FC / QK><<<n, 1024, 0, K.st>>>(K.wfeat, D2FC, d.fc.nb, d.lx);
        E.lr_T(K, Engine::D2FCK, d.fc, d.lx, n, d.half, N / 2);
        if (nw) {
            const unsigned k = K.jk++;
            k_d2_fcq<SG_D2FC><<<dim3(n, LWP), XQT, 0, K.st>>>(d.half, (size_t) n * (N / 2), (uint4*) K.XF.send, (uint4*) K.XF.recv, k, c, d.encn, K.lx, K.meet, K.mk++);
        } else {
            k_d2_half<<<cdiv(n * N, 256), 256, 0, K.st>>>(d.half, n, c, K.part, E.seg[Engine::D2FCK], (size_t) n * (N / 2));
            joinp<1>(K, n, nullptr, nullptr, d.x, d.encn, d.xn);
            k_lrprep<0><<<n, 1024, 0, K.st>>>(d.xn, N, NBN, K.lx);
        }
        kv_of(K, d, pos0, n);
    }
    // the last read chunk's rows [r0, T) (features in K.rfeat), the chunk at pos0. (A last piece of 1 .. WMAX rows: from K.lx, as a window's)
    void inject_chunk(int c, int pos0, int r0, int T) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaSetDevice(c));
        for (int a = r0; a < T; a += PIECE) {
            const int n = std::min(PIECE, T - a);
            gemm_q4k(d.fc.d, d.fc.rows, d.fc.nb, K.rfeat + (size_t) a * D2FC, n, d.half, N / 2, K.st);
            k_d2_half<<<cdiv(n * N, 256), 256, 0, K.st>>>(d.half, n, c, K.part);
            k_d2_join<<<n, 1024, 0, K.st>>>(K.part, K.X, K.jk++, c, nullptr, nullptr, d.x, d.encn, d.xn);
            if (n > WMAX) k_rms_t<<<n, 1024, 0, K.st>>>(d.x, d.encn, nullptr, K.xa16, N, EPS);
            else k_lrprep<0><<<n, 1024, 0, K.st>>>(d.xn, N, NBN, K.lx);
            kv_of(K, d, pos0 + a, n);
        }
        CK(cudaStreamSynchronize(K.st));
    }
    void injected(int a, int b) {   // rows [a, b) are now in the context
        if (a != inj_hi) inj_lo = a;
        inj_hi = b, top = std::max(top, b);
        inj_lo = std::max(inj_lo, top - D2RING);
    }
    // a read chunk of T tokens at pos0, the read ends at end: only what a later draft can see
    void after_chunk(int pos0, int T, int end) {
        flush();
        const int from = std::max(pos0, end - D2RING + 2 * WMAX), r0 = from - pos0;
        if (r0 >= T) return;
        g_pool.both([&](int c) { inject_chunk(c, pos0, r0, T); });
        injected(from, pos0 + T);
    }
    void before(int pos0, int T) {   // a window of T tokens at pos0: its features go behind the waiting rows; when they do not fit, those go into the context first
        inj = pend + T > WMAX || inj_hi + pend != pos0 ? pend : 0;
        E.wfrow = pend - inj;
    }
    void after() {   // the window is through
        if (inj > 0) done_pend();
        inj = 0;
    }
    void wrote(int pos0, int n) {   // the first n rows of the window at pos0 stay
        if (inj_hi + pend != pos0) inj_lo = inj_hi = pos0;   // (then none waits)
        pend += n;
    }
    void committed(int pos0, int n) {
        round_done(n);
        wrote(pos0, n);
    }
    void rewound(int p) {
        flush();
        if (p < inj_hi) inj_hi = p;
        if (inj_lo > inj_hi) inj_lo = inj_hi;
        if (p == 0) inj_lo = inj_hi = top = 0;
    }
    void flush() {
        if (pend <= 0) return;
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            inject_window(c, inj_hi, pend);
            CK(cudaStreamSynchronize(M.cards[c].st));
        });
        done_pend();
    }
    void done_pend() {
        if (pend > 0) injected(inj_hi, inj_hi + pend);
        pend = 0;
    }
    // ---- the block of R rows at P (the anchor's embedding in hx)
    template <class F> static void hmvT(int T, F f) {
        switch (T) {
            case 1: f(std::integral_constant<int, 1>()); break;
            case 2: f(std::integral_constant<int, 2>()); break;
            case 3: f(std::integral_constant<int, 3>()); break;
            case 4: f(std::integral_constant<int, 4>()); break;
            case 5: f(std::integral_constant<int, 5>()); break;
            case 6: f(std::integral_constant<int, 6>()); break;
            case 7: f(std::integral_constant<int, 7>()); break;
            default: f(std::integral_constant<int, 8>()); break;
        }
    }
    void hmvp(Card& K, const uint4* W, int rows, const float* x, int T, float* p) {   // p: D2SEG column parts
        hmvT(T, [&](auto n) { k_d2_hmv<decltype(n)::value><<<dim3(rows / 32, D2SEG), 32, 0, K.st>>>(W, rows, x, p); });
    }
    void hmv(Card& K, const uint4* W, int rows, const float* x, int T, float* p, float* y) {
        hmvp(K, W, rows, x, T, p);
        k_d2_seg<<<cdiv(rows * T, 256), 256, 0, K.st>>>(p, rows, T, y);
    }
    // the same through the windows' kernels of 30 Dec (Engine::nw); the convolutions' projections are split between the cards
    void convq(Card& K, Dev& d, const uint4* W, const float* b) {
        hmvp(K, W, D2DYN / 2, d.xn, R, d.dynp);
        const unsigned k = K.jk++;
        k_d2_convq<<<dim3(R, LWP), XQT, 0, K.st>>>(d.xn, d.dynp, R, b, d.dyn, (uint4*) K.XF.send, (uint4*) K.XF.recv, k, K.c, K.lx);
    }
    void joinq(Card& K, Dev& d, const float* b, const float* wn) {
        const unsigned k = K.jk++;
        k_d2_joinq<LWP><<<dim3(R, LWP), XQT, 0, K.st>>>(K.part, (size_t) R * N, (uint4*) K.XF.send, (uint4*) K.XF.recv, k, d.dyn, b, d.x, wn, d.xn, K.meet, K.mk++);
    }
    void block_nw(Card& K, Dev& d, int P) {
        k_wrot<<<R, 64, 0, K.st>>>(P, THETA, K.rot), K.rotp = M.rope_base == THETA ? P : -1, K.rotn = R;   // (also for the window that begins here)
        k_rms_t<<<R, 1024, 0, K.st>>>(d.x, d.L[0].an, d.xn, nullptr, N, EPS);
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            convq(K, d, L.pa, L.ab);
            E.lw_T(K, Engine::QKV, L.qkv, K.lx, R, d.qkv, D2QKV);
            At1 A{d.qkv, (size_t) R * D2QKV, D2QKV, L.qn, L.kn, (const float4*) K.rot, L.K, L.V, D2RING, P, R, 0, 0, D2WIN, 0, 0, 0, 1.f / sqrtf((float) HD), K.at1p, K.acnt, 0u, K.lx, L.o.nb};
            A.vcol = D2KV * HD, A.hcol = HD, A.hkv = (size_t) D2RING * HD, A.from = inj_lo, A.all = true;
            at1_launch(A, K.come, K.st);
            E.lw_T(K, Engine::WO, L.o, K.lx, R, K.part, N);
            joinq(K, d, L.ab + 2 * N, L.fn);
            convq(K, d, L.pf, L.fb);
            E.lw_T(K, Engine::GU, L.gu, K.lx, R, d.gu, 2 * FFC);
            k_silup<LWP><<<dim3(R, LWP), 320, 0, K.st>>>(d.gu, 2 * FFC, (size_t) R * 2 * FFC, L.fd.nb, K.lx);
            E.lw_T(K, Engine::WD, L.fd, K.lx, R, K.part, N);
            joinq(K, d, L.fb + 2 * N, il + 1 < D2L ? d.L[il + 1].an : d.outn);
        }
        // the head's values stay in their column parts (the window's logits buffer: nobody reads the last window's any more), the first pass of the top-16; the host merges its lists
        const int n = R - 1;
        const float* hid = d.xn + N;
        k_lrprep<0><<<n, 1024, 0, K.st>>>(hid, N, NBN, K.lx);
        E.lw_T(K, Engine::HEAD, K.out, K.lx, n, K.logits, VH);
        k_d2_top16<LWP><<<dim3(n, D2TS), 128, 0, K.st>>>(K.logits, nullptr, VH, VH, cdiv(VH, D2TS), K.c * VH, d.tv1, d.ti1, (size_t) n * VH);
        CK(cudaMemcpyAsync(htv[K.c], d.tv1, (size_t) n * D2TS * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaMemcpyAsync(hti[K.c], d.ti1, (size_t) n * D2TS * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        hmv(K, d.sel, D2R / 2, hid, R, d.gatep, d.gate);   // (half of the gate's rows a card; R rows, one of them for nothing: the kernel of this block's size is near the SMs)
        CK(cudaMemcpyAsync(hgate + (size_t) K.c * WMAX * D2R / 2, d.gate, (size_t) n * D2R / 2 * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaPeekAtLastError());
    }
    // row e's 16 best of the cards' lists (each sorted: values descending, ties: the smaller id first)
    void merge16(int e, float* u, int* id) const {
        const int per = nw ? D2TS : 1, nl = NC * per;
        const float* v[NC * D2TS];
        const int* w[NC * D2TS];
        int at[NC * D2TS] = {};
        for (int i = 0; i < nl; ++i) v[i] = htv[i / per] + ((size_t) e * per + i % per) * D2K, w[i] = hti[i / per] + ((size_t) e * per + i % per) * D2K;
        for (int j = 0; j < D2K; ++j) {
            int m = -1;
            for (int i = 0; i < nl; ++i)
                if (at[i] < D2K && w[i][at[i]] >= 0 && (m < 0 || v[i][at[i]] > v[m][at[m]] || (v[i][at[i]] == v[m][at[m]] && w[i][at[i]] < w[m][at[m]]))) m = i;
            u[j] = m < 0 ? -INFINITY : v[m][at[m]], id[j] = m < 0 ? -1 : w[m][at[m]];
            if (m >= 0) ++at[m];
        }
    }
    void block(int c, int P) {
        Card& K = M.cards[c];
        Dev& d = D[c];
        CK(cudaMemcpyAsync(d.x, hx, N * 4, cudaMemcpyHostToDevice, K.st));
        k_d2_mask<<<cdiv((R - 1) * N, 256), 256, 0, K.st>>>(d.maskrow, R, d.x);
        if (nw) return block_nw(K, d, P);
        const int lo = std::max({P - (D2WIN - 1), inj_lo, 0}), zb = lo / WT, S = (P + R - 1) / WT - zb + 1;
        const dim3 ag(S, 8);
        const float scale = 1.f / sqrtf((float) HD);
        k_rms_t<<<R, 1024, 0, K.st>>>(d.x, d.L[0].an, d.xn, nullptr, N, EPS);
        for (int il = 0; il < D2L; ++il) {
            Lay& L = d.L[il];
            hmvp(K, L.pa, D2DYN, d.xn, R, d.dynp);
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.ab, d.dyn, K.lx);
            E.lr_T(K, Engine::QKV, L.qkv, K.lx, R, d.qkv, D2QKV);
            k_d2_heads<SG_QKV><<<dim3(D2H + D2KV, R), HD, 0, K.st>>>(d.qkv, D2QKV, D2H, L.qn, L.kn, P, THETA, L.K, L.V, (size_t) R * D2QKV);
            if (R > 4) k_wattn<8, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            else k_wattn<4, 2, true><<<ag, WT, 0, K.st>>>(d.qkv, D2QKV, 0, R, L.K, L.V, D2RING, P, D2WIN, zb, 1, S, scale, d.ap, inj_lo);
            k_attn_comb<<<dim3(R, D2H), HD, 0, K.st>>>(d.ap, S, nullptr, 0, d.o, nullptr);
            E.lr<0>(K, Engine::WO, L.o, d.o, QC, R, K.part, N);
            joinp<SG_O>(K, R, d.dyn, L.ab + 2 * N, d.x, L.fn, d.xn);
            hmvp(K, L.pf, D2DYN, d.xn, R, d.dynp);
            k_d2_convp<<<R, 1024, 0, K.st>>>(d.xn, d.dynp, R, L.fb, d.dyn, K.lx);
            E.lr_T(K, Engine::GU, L.gu, K.lx, R, d.gu, 2 * FFC);
            E.lr<1>(K, Engine::WD, L.fd, d.gu, 2 * FFC, R, K.part, N);
            joinp<SG_D>(K, R, d.dyn, L.fb + 2 * N, d.x, il + 1 < D2L ? d.L[il + 1].an : d.outn, d.xn);
        }
        const float* hid = d.xn + N;
        const int n = R - 1, span = cdiv(VH, D2TS);
        E.lr<0>(K, Engine::HEAD, K.out, hid, N, n, d.logits, VH);
        k_d2_top16<<<dim3(n, D2TS), 128, 0, K.st>>>(d.logits, nullptr, VH, VH, span, c * VH, d.tv1, d.ti1);
        k_d2_top16<<<dim3(n, 1), 128, 0, K.st>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, 0, d.tv, d.ti);
        CK(cudaMemcpyAsync(htv[c], d.tv, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaMemcpyAsync(hti[c], d.ti, (size_t) n * D2K * 4, cudaMemcpyDeviceToHost, K.st));
        if (c == 0) {
            hmv(K, d.sel, D2R, hid, n, d.gatep, d.gate);
            CK(cudaMemcpyAsync(hgate, d.gate, (size_t) n * D2R * 4, cudaMemcpyDeviceToHost, K.st));
        }
    }
    // Q4E_COUPLE (mg_noise.hpp): a reply at a temperature is drawn as the highest of l + T G; the guess is then the highest of the selector's scores + T G, the same G, not the most
    // likely word. place: the guessed token's index in the conversation. The words that the reply's top_p would leave out of the drafter's own distribution are left out here too.
    // s becomes the scores with the noise (the confidence is made from them as from the scores alone: how far the best word is ahead)
    q4e::NoiseKey nk{};
    float top_p = 1.f;
    int with_noise(float* s, const int* id, int place, int first) const {
        int by[D2K];
        for (int j = 0; j < D2K; ++j) by[j] = j;
        std::sort(by, by + D2K, [&](int a, int b) { return s[a] > s[b]; });
        float sum = 0.f, cum = 0.f;
        const float mx = s[first];
        for (int j = 0; j < D2K; ++j) sum += expf(s[j] - mx);
        const q4e::NoiseRow z = q4e::noise_row(nk, place);
        int best = -1;
        for (int i = 0; i < D2K; ++i) {
            const int j = by[i];
            const float p = expf(s[j] - mx) / sum;
            if (i > 0 && cum >= top_p) {
                s[j] = -INFINITY;
                continue;
            }
            cum += p;
            s[j] += nk.temp * (float) q4e::gumbel_host(z, id[j]);
            if (best < 0 || s[j] > s[best]) best = j;
        }
        return best;
    }
    // up to k drafts after the anchor (the pending token at P)
    int draft(int anchor, int P, int k, int* out) {
        if (k <= 0 || P + R > M.ctx || inj_hi + pend != P || (off > 0 && !all)) return 0;
        const double t0 = now_s();
        k = std::min(k, R - 1);
        deq_q4k_row(M.embd + (size_t) anchor * NBN * QB, NBN, hx);
        const int p0 = inj_hi, n = pend;
        if (n > 0) done_pend();
        g_pool.both([&](int c) {
            CK(cudaSetDevice(c));
            if (n > 0) inject_window(c, p0, n);
            block(c, P);
            CK(cudaStreamSynchronize(M.cards[c].st));
        });
        top = std::max(top, P + R);
        int prev = anchor, nd = 0;
        lastq.clear();
        for (int e = 0; e < k; ++e) {
            float u[D2K], s[D2K], ag[D2R];
            int id[D2K];
            merge16(e, u, id);
            const uint16_t* ar = A.data() + (size_t) prev * D2R;
            if (nw)
                for (int c = 0, h = D2R / 2; c < NC; ++c)
                    for (int r = 0; r < h; ++r) ag[c * h + r] = bf(ar[c * h + r]) * hgate[((size_t) c * WMAX + e) * h + r];
            else
                for (int r = 0; r < D2R; ++r) ag[r] = bf(ar[r]) * hgate[(size_t) e * D2R + r];
            int best = 0;
            if (id[0] < 0 || id[D2K - 1] < 0 || !(u[0] == u[0])) {   // logits that are no numbers: no drafts, the window goes on alone
                if (!warned) std::fprintf(stderr, "mg: the drafter gave no valid logits at position %d\n", P), warned = true;
                break;
            }
            for (int j = 0; j < D2K; ++j) {
                const uint16_t* br = B.data() + (size_t) id[j] * D2R;
                float a = 0.f;
                for (int r = 0; r < D2R; ++r) a += ag[r] * bf(br[r]);
                s[j] = u[j] + a;
                if (s[j] > s[best]) best = j;
            }
            if (nk.temp > 0.f) best = with_noise(s, id, P + 1 + e, best);
            float tot = 0.f;
            for (int j = 0; j < D2K; ++j) tot += expf(s[j] - s[best]);
            const float q = 1.f / tot;
            if (!all && q < qmin) break;
            lastq.push_back(q);
            prev = id[best];
            out[nd++] = prev;
        }
        if (!all && qmin <= 0.f) {
            double exp = 1, best = tok_ms - tw[1];
            int bn = 0;
            last_cum = 1;
            for (int i = 0; i < nd; ++i) {
                last_cum *= stands(lastq[(size_t) i]), exp += last_cum;
                const double v = exp * tok_ms - tw[i + 2];
                if (v > best) best = v, bn = i + 1;
            }
            nd = bn;
        }
        last_d = (now_s() - t0) * 1e3, last_nd = nd;
        t_draft += now_s() - t0;
        ++rounds, offered += nd;
        return nd;
    }
};
