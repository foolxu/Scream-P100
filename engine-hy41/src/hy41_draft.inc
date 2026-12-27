// hy41_draft.inc (24 Dec 2026): members of Engine: the model's own drafter, split between the cards like the layers
struct DLayer { Layer l; float *in = nullptr, *pn = nullptr, *mn = nullptr; Mat fg, fu, fd; };
struct Q4 { const uint32_t* w = nullptr; const uint16_t* s = nullptr; };   // packed int4 rows, a scale a 128 columns
struct Dr {
    DLayer L[DL];
    Mat eh, head, ld;
    Q4 lg, lu, lo;
    float *en, *hn, *gates, *fn, *lhn, *len, *cw, *cat, *x, *lgt, *low;
    float scale[DK], cb = 0;
    int* tok;                        // the token before the slot in work
    int* out = nullptr;              // mapped: the drafts, how sure (logits)
    float* conf = nullptr;
} D_[NC];
bool drafts = false;
uint16_t* pemb = nullptr;            // the embeddings in page-locked memory
int* danchor = nullptr;              // mapped: the block's first token
static int draft_plane(int il) { return il >= 25 && il % 4 == 1 ? (il - 25) / 4 : DL; }   // which copy of the indexer's choice a sparse layer writes
int dT = 0, dp = 0, drow = 0;
bool dlist = false;                  // the last commit's rows chose groups
void draft_load(Card& C) {
    Dr& D = D_[C.c];
    const std::string p = "model.dfly_layers.";
    for (int i = 0; i < DL; ++i) {
        DLayer& d = D.L[i];
        const std::string q = p + std::to_string(i) + ".", s = q + "self_attn.", f = q + "mlp.";
        attention_weights(C, d.l, s, 32);
        d.l.cache = C.L[25 + 4 * i].cache;
        d.in = vec(C, q + "input_layernorm.weight", N), d.pn = vec(C, s + "post_proj_norm.weight", N), d.mn = vec(C, q + "post_attention_layernorm.weight", N);
        d.fg = rows_half(C, f + "gate_proj.weight", DFFC * NC, N), d.fu = rows_half(C, f + "up_proj.weight", DFFC * NC, N), d.fd = cols_half(C, f + "down_proj.weight", N, DFFC * NC);
    }
    const std::string m = p + "mtp_fusion.", lc = p + "logit_correction.";
    D.eh = full(C, m + "eh_proj.weight", N, 2 * N), D.en = vec(C, m + "enorm.weight", N), D.hn = vec(C, m + "hnorm.weight", N);
    std::vector<float> g;
    for (const char* n : {"gate", "gate1", "gate2"}) { const auto v = f32(need(m + n, {N})); g.insert(g.end(), v.begin(), v.end()); }
    D.gates = C.up(g.data(), g.size());
    D.fn = vec(C, p + "final_norm.weight", N), D.head = rows_half(C, p + "lm_head.weight", NV, N);
    D.lhn = vec(C, lc + "hidden_norm.weight", N), D.len = vec(C, lc + "embed_norm.weight", N);
    D.lg = q4(C, lc + "gate_proj", LCF, 2 * N, 0, LCF), D.lu = q4(C, lc + "up_proj", LCF, 2 * N, 0, LCF), D.ld = i4(C, lc + "down_proj", LCR, LCF, 0, LCR);
    D.lo = q4(C, lc + "out_proj", NV, LCR, C.c * NVC, NVC);
    const auto sc = f32(need(lc + "slot_scale", {DK}));
    std::copy(sc.begin(), sc.end(), D.scale);
    auto cw = f32(need(p + "confidence_head.proj.weight", {1, N + LCR}));
    D.cb = f32(need(p + "confidence_head.proj.bias", {1}))[0], D.cw = C.up(cw.data(), cw.size());
    auto f = [&](size_t n) { return (float*) C.dalloc(n * 4); };
    D.cat = f(2 * N + N), D.x = f(DK * N), D.lgt = f((size_t) DK * NVC), D.low = f(LCF + LCR), D.tok = (int*) f(1);
    D.out = hmap<int>(DK), D.conf = hmap<float>(DK);
}
Q4 q4(Card& C, const std::string& n, int rows, int cols, int r0, int nr) {
    const StTensor &t = need(n + ".weight_packed", {rows, cols / 8}), &s = need(n + ".weight_scale", {rows, cols / 128});
    if (s.dtype != "BF16") throw std::runtime_error("hy41: the scales of " + n);
    return {C.up((const uint32_t*) (t.data + (size_t) r0 * (cols / 2)), (size_t) nr * (cols / 8)), C.up((const uint16_t*) (s.data + (size_t) r0 * (cols / 128) * 2), (size_t) nr * (cols / 128))};
}
// a packed int4 matrix with a scale a 128 columns, its rows [r0, r0 + nr) as FP16 rows (q * the scale has at most 11 bits, so exact)
Mat i4(Card& C, const std::string& n, int rows, int cols, int r0, int nr) {
    const StTensor &t = need(n + ".weight_packed", {rows, cols / 8}), &s = need(n + ".weight_scale", {rows, cols / 128});
    std::vector<uint16_t> h((size_t) nr * cols);
    std::vector<float> rs(nr);
    par_for((nr + 255) / 256, 4, [&](int k) {
        for (int r = k * 256; r < std::min(nr, (k + 1) * 256); ++r) {
            float sc[64], mx = 0;
            for (int g = 0; g < cols / 128; ++g) { uint16_t u; std::memcpy(&u, s.data + ((size_t) (r0 + r) * (cols / 128) + g) * 2, 2), sc[g] = bf(u), mx = std::max(mx, std::fabs(sc[g])); }
            int e = 0;
            std::frexp(mx * 8, &e);
            rs[r] = std::ldexp(1.f, e);
            for (int i = 0; i < cols; ++i) {
                uint32_t w;
                std::memcpy(&w, t.data + ((size_t) (r0 + r) * (cols / 8) + i / 8) * 4, 4);
                h[(size_t) r * cols + i] = half((float) ((int) (w >> (4 * (i & 7)) & 15) - 8) * sc[i / 128] / rs[r]);
            }
        }
    });
    Mat m;
    m.rows = nr, m.cols = cols, m.type = W_F16, m.w = C.up(h.data(), h.size()), m.rs = C.up(rs.data(), rs.size());
    return m;
}
void draft_run(Card& C) {   // dT drafts behind the token *danchor at position dp; the last commit's row: drow
    Dr& D = D_[C.c];
    const int T = dT, H = 32 / NC;
    MvB b;
    if (laps == 2 && !C.c) tl_mark(C, 0);
    k_d_cat<<<2, 1024, 0, C.s>>>(C.xn + (size_t) drow * N, D.hn, pemb, danchor, D.en, 1, D.cat);
    b.add(D.eh, D.cat, 2 * N, D.cat + 2 * N, N), mv(C, b, 1);
    k_d_block<<<T, 1024, 0, C.s>>>(pemb, danchor, D.cat + 2 * N, D.gates, D.x);
    k_d_pos<<<1, TW, 0, C.s>>>(C.pos, dp, T); lap(C, 24);
    for (int i = 0; i < DL; ++i) {
        DLayer& d = D.L[i];
        const Layer& l = d.l;
        k_d_norm<<<T, 1024, 0, C.s>>>(D.x, d.in, C.xn);
        b.add(l.qa, C.xn, N, C.qr, QLR), b.add(l.kva, C.xn, N, C.kvr, KROW), b.add(l.gate, C.xn, N, C.gt, H * HD), mv(C, b, T);
        k_mla_prep<<<dim3(T, 2), 256, 0, C.s>>>(C.qr, l.qn, C.kvr, l.cn, l.cache, 0, nullptr, nullptr, C.pos, 1e7f);
        b.add(l.qb, C.qr, QLR, C.q, H * HD), mv(C, b, T);
        b.add(l.kb, C.q, H * HD, C.qa, H * KVL, 0, KVL, HD), mv(C, b, T);
        const int most = std::min(dp + T, MAXSEL + T), subs = (most + MSUB - 1) / MSUB, nr = std::max(1, std::min(subs, 224 * MHG / (H * T))), per = (subs + nr - 1) / nr;
        const int* sel = C.sel + ((size_t) i * TW + drow) * TOPPOOL;
        k_mla_part<<<dim3(nr, H / MHG, T), 256, 0, C.s>>>(C.qa, C.q, 1e7f, l.cache, C.pos, 0, dlist ? sel : nullptr, dlist ? C.nsel + i * TW + drow : nullptr, H, per, dp, C.opart, C.ml);
        k_mla_comb<<<dim3(H, T, 4), 128, 0, C.s>>>(C.opart, C.ml, l.sink, nr, C.oc, H);
        b.add(l.vb, C.oc, H * KVL, C.ao, H * HD, 0, HD, KVL, C.gt), mv(C, b, T);
        b.add(l.o, C.ao, H * HD, C.part, N), mv(C, b, T);
        ++C.xk;
        k_d_join<<<T, 1024, 0, C.s>>>(C.part, C.X, C.xk, C.c, d.pn, D.x);
        k_d_norm<<<T, 1024, 0, C.s>>>(D.x, d.mn, C.xn);
        b.add(d.fg, C.xn, N, C.gu, DFFC), b.add(d.fu, C.xn, N, C.gu + (size_t) T * DFFC, DFFC), mv(C, b, T);
        k_swiglu<<<dim3(DFFC / 256, T), 256, 0, C.s>>>(C.gu, C.gu + (size_t) T * DFFC, C.hs, DFFC);
        b.add(d.fd, C.hs, DFFC, C.part, N), mv(C, b, T);
        ++C.xk;
        k_d_join<<<T, 1024, 0, C.s>>>(C.part, C.X, C.xk, C.c, nullptr, D.x);
    }
    lap(C, 25);
    k_d_norm<<<T, 1024, 0, C.s>>>(D.x, D.fn, C.xn);
    b.add(D.head, C.xn, N, D.lgt, NVC), mv(C, b, T); lap(C, 26);
    for (int s = 0; s < T; ++s) {
        const float* h = C.xn + (size_t) s * N;
        float *hs = D.low, *low = hs + LCF;
        k_d_cat<<<2, 1024, 0, C.s>>>(h, D.lhn, pemb, s ? D.tok : danchor, D.len, 0, D.cat);
        k_d_gu<<<LCF / 16, 256, 0, C.s>>>(D.lg.w, D.lg.s, D.lu.w, D.lu.s, D.cat, hs);
        b.add(D.ld, hs, LCF, low, LCR), mv(C, b, 1);
        k_d_low<<<1, 1024, 0, C.s>>>(low, D.scale[s], h, D.cw, D.cb, D.conf + s);
        k_d_out<<<(NVC + 255) / 256, 256, 0, C.s>>>(D.lo.w, D.lo.s, low, NVC, D.lgt + (size_t) s * NVC);
        ++C.xk;
        k_d_pick<<<1, 1024, 0, C.s>>>(D.lgt + (size_t) s * NVC, C.X, C.xk, C.c, D.tok, D.out + s);
    }
    lap(C, 27);
    CK(cudaStreamSynchronize(C.s));
}
// How long a block to ask for: two more than the last round took, so that a round that takes nearly all gets a longer one next, and prose does not pay for seven
int dwant = DK, dsteady = env_i("HY41_DRAFTS_STEADY", 0);
int block_len(int most) const { return dsteady ? most : std::min(most, dwant); }
void block_took(int took, int asked) { dwant = std::max(3, std::min(DK, took >= asked - 1 ? asked + 2 : std::max(took + 2, dwant - 1))); }
// up to DK drafts behind token `last` at position p (not read yet); row: the last window's row that was kept last (0 after a chunk).
// out: the tokens, sure: the chance each stands if the ones before it do
int draft(int last, int p, int row, int n, int* out, float* sure) {
    n = std::min({n, DK, a.ctx - p});
    if (!drafts || n < 1) return 0;
    *danchor = last, dT = n, dp = p, drow = row;
    crew([&](int i) { if (i < 2) draft_run(K[i]); });
    if (laps == 2) tl_read();
    for (int i = 0; i < n; ++i) out[i] = D_[0].out[i], sure[i] = 1.f / (1.f + std::exp(-D_[0].conf[i]));
    return n;
}
