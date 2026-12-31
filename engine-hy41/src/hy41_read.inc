// hy41_read.inc (24 Dec 2026): members of Engine: the reading path. A chunk of T tokens goes through the layers whole, in slices of S; a slice's
// first half of tokens lives on card 0, the other half on card 1 (their streams, and what is made of them for both cards), while heads, hidden units
// and experts' halves stay split as in the writing path. Work of a step is queued for all slices before the next step begins, so what a slice waits
// for from the other card is there by the time its turn comes. The experts without a slot stream through staging buffers ahead of the compute.
// After engine-ds4's chunk().
struct Slice { int a, m, b; };
struct Span { int a, b, r; int n() const { return b - a; } };   // tokens [a, b) of the chunk; r: the first one's row among its card's own
static constexpr int SL = 1024, HS = SL / 2, BX = 16, NSB = 24, NSB0 = 8, PB = 8192, TCMAX = 16384;
int t8 = env_i("HY41_T8", 2),   // 2: tile8 for the experts and the dense products, 1: for the experts alone (needs HY41_P12=0)
    vals = env_i("HY41_VALS", 1),
    lanes = env_i("HY41_LANES", 2),   // streams for the slices
    xstreams = env_i("HY41_XS", 2),   // streams for the experts
    hcm = env_i("HY41_HCM", 1),   // the streams' mixes of 8 tokens a block
    egn = env_i("HY41_EGN", HS),   // tokens a launch of the Engram's products
    early = env_i("HY41_EARLY", 1),   // the picks go to the host before the shared expert is computed
    band = env_i("HY41_BAND", 2048),   // window layers of a chunk of this many tokens or more: keys and values per head (hy41_band.cuh; 0: never)
    whole = env_i("HY41_WHOLE", 1);   // 1: the cards add up the experts' sums before the way up (each its tokens), 0: after it (each all tokens, its part)
static constexpr int MAXST = 4;
const int lanes_max = std::max(1, std::min(MAXST, std::max(lanes, env_i("HY41_STREAMS_MAX", 2)))), xs_max = std::max(1, std::min(MAXST, std::max(xstreams, env_i("HY41_STREAMS_MAX", 2))));   // what there is room for (tests)
const int pb = std::max(256, std::min(PB, env_i("HY41_PB", PB) / 128 * 128));   // tile8's products; streams for the experts; picks a pass
struct Pf {
    int TC = 0;
    cudaStream_t px = nullptr, up = nullptr;    // to the other card; from RAM
    cudaStream_t st[MAXST]{};                   // [0] the card's own; slices and groups of experts go through them in turn
    float *R, *post, *po, *moe, *y[MAXST], *ivg;
    struct Scr { float *xn, *hp, *qr, *kvr, *pt, *lat, *logit; uint8_t* scr; } mine[MAXST];   // the scratch of a lane's slice
    float *xn, *hp, *qr, *kvr, *pt, *lat, *logit;   // the running lane's
    __half *xh, *qh, *rw, *ps, *pr, *lat16, *h16, *hv[MAXST], *mo, *mr;   // mo, mr: the experts' sums of the other card's tokens, its sums of ours
    float *xs, *qs, *pss, *prs, *ls, *hs, *w, *mos, *mrs;
    __half *bk = nullptr, *bv, *kt;             // window layers of long chunks: [head][ldk][256], position cp0 - SWA first; K_b turned round
    float *bks, *bvs, *kts, *ones;
    int ldk = 0;
    int *sel, *grp, *nsel;
    uint8_t *scr, *stage, *darena, *harena;     // scratch of a step; experts on their way; what the host tells a layer's expert kernels
    int* hsel;                                  // mapped [TC][TK]
    // short chunks: the experts' inputs and weights for the processor, its sums
    uint16_t* hlat;
    float *hls, *hw, *hsum;
    size_t scr_b = 0, arena = 0;
    std::vector<cudaEvent_t> ev_a, ev_l, ev_d, ev_s, ev_p[2], ev_q;
    cudaEvent_t ev_x[MAXST], ev_w, ev_t, ev_c[NSB], ev_o[NSB], ev_h, ev_m, ev_y[16];
    // the copies: groups of BX experts of a layer without a slot, in the order they are computed
    struct Grp { int il, e[BX], n; };
    int nb = 8;   // groups that can be on their way at once
    std::vector<Grp> q;
    long qc = 0, qd = 0;                        // issued, computed
    std::vector<int> qfirst;                    // [layer] its first group in q
} P_[NC];
std::vector<Slice> sl;
int cT = 0, cp0 = 0;                            // the running chunk
uint16_t* hembp = nullptr;                      // [TC][N] bf16
uint8_t* hraw = nullptr;                        // [NPLE][TC][ECOL][56] Engram rows as in the file
std::atomic<int> cr_at{0}, cn_at{0}, cr_left[NPLE];
std::atomic<bool> cr_stop{false};
int stage = env_i("HY41_STAGE", 24);     // groups of BX experts on their way at most (24 hold a layer's)
int rows_ahead = env_i("HY41_ROWS_AHEAD", 1), cold = 0;   // cold (measuring): forget the Engram table's pages (2: and keep_table() again); once, at the next chunk 0
double t_chunk = 0, t_er[NPLE] = {};

Span own(int c, int i) const { const Slice& s = sl[i]; return c ? Span{s.m, s.b, i * HS} : Span{s.a, s.m, i * HS}; }
int chunk_max = 0;                              // tokens a chunk at most
int lent = 0;                                   // the reading path's buffers lie in expert slots, room for chunks of so many tokens; 0: the slots hold experts
// the buffers for chunks of up to TC tokens at base (none: only their size), with room for ng groups of experts on their way
size_t chunk_place(Card& C, int TC, uint8_t* base, int ng) {
    const int nr = TC / 2;
    Pf Q, &P = base ? P_[C.c] : Q;
    size_t o = 0;
    auto b = [&](size_t n) { uint8_t* q = base + o; o += (n + 255) / 256 * 256; return q; };
    auto f = [&](size_t n) { return (float*) b(n * 4); };
    auto h = [&](size_t n) { return (__half*) b(n * 2); };
    P.TC = TC;
    P.R = f((size_t) nr * DR), P.post = f((size_t) nr * HC), P.po = f((size_t) nr * N), P.moe = f((size_t) TC * LAT);
    P.ivg = f((size_t) TC * 2 * IXD);
    P.xh = h((size_t) TC * N), P.qh = h((size_t) TC * QLR), P.rw = h((size_t) (TC + SWA) * KROW), P.ps = h((size_t) nr * N), P.pr = h((size_t) nr * N), P.lat16 = h((size_t) TC * LAT);
    P.h16 = h((size_t) TC * FEC);
    P.mo = h((size_t) nr * LAT), P.mr = h((size_t) nr * LAT), P.mos = f(nr), P.mrs = f(nr);
    for (int k = 0; k < xs_max; ++k) P.y[k] = f((size_t) pb * LAT), P.hv[k] = h((size_t) pb * FEC);
    P.xs = f(TC), P.qs = f(TC), P.pss = f(nr), P.prs = f(nr), P.ls = f(TC), P.hs = f(TC), P.w = f((size_t) TC * TK), P.sel = (int*) f((size_t) TC * TK);
    P.grp = (int*) f((size_t) TC * TOPPOOL), P.nsel = (int*) f(TC);
    P.scr_b = (size_t) HS * 32 * (HD * 4 * 3 + KVL * 4 + KROW * 2 + KVL * 2 + HD * 2 + SWA * 4) + (8 << 20);
    for (int k = 0; k < lanes_max; ++k) P.mine[k] = {f((size_t) HS * N), f((size_t) HS * HCB * 9), f((size_t) HS * QLR), f((size_t) HS * KROW), f((size_t) HS * N), f((size_t) HS * LAT), f((size_t) HS * NE), b(P.scr_b)};
    P.bk = nullptr;
    if (band > 0 && TC >= chunk_up(band)) {
        const size_t H = 64 / NC;
        P.ldk = SWA + TC;
        P.bk = h(H * P.ldk * HD), P.bv = h(H * P.ldk * HD), P.kt = h(H * NOPE * KVL);
        P.bks = f(P.ldk), P.bvs = f(P.ldk), P.ones = f(P.ldk), P.kts = f(H * NOPE);
    }
    P.nb = ng;
    P.stage = b((size_t) ng * BX * HALF_EXP);
    P.arena = (size_t) TC * TK * (4 + 40) + (size_t) (TC * TK / 32 + 4 * NE + 64) * 16 + NE * 8 + 4096;
    P.darena = b(P.arena);
    return o;
}
// A layer has some 370 experts to copy, 55 ms over PCIe 3.0 x16. Beside a long chunk's products 8 groups on their way are enough; a shorter one would wait for the
// rest, so it gets up to HY41_STAGE of them, as far as its buffers take no more than the longest chunk's
int groups_ahead(Card& C, int TC) {
    if (TC >= chunk_max) return NSB0;
    const size_t most = chunk_place(C, chunk_max, nullptr, NSB0), me = chunk_place(C, TC, nullptr, 0);
    return std::max(NSB0, std::min(std::min(NSB, stage), (int) ((most - std::min(most, me)) / ((size_t) BX * HALF_EXP))));
}
size_t chunk_size(Card& C, int TC) { return (chunk_place(C, TC, nullptr, groups_ahead(C, TC)) + HALF_EXP - 1) / HALF_EXP; }   // in expert slots
int lend_slots(Card& C, int TC) { return std::max(0, (int) chunk_size(C, TC) - NTRANS); }   // slots a chunk takes from the experts
static int chunk_up(int T) { return std::min(TCMAX, (T + SL - 1) / SL * SL); }
void chunk_host(int TC) {                       // what stays: streams, events, page-locked memory
    TC = chunk_max = chunk_up(TC);
    for (Card& C : K) {
        CK(cudaSetDevice(C.dev));
        Pf& P = P_[C.c];
        const size_t arena = (size_t) TC * TK * (4 + 40) + (size_t) (TC * TK / 32 + 4 * NE + 64) * 16 + NE * 8 + 4096;
        CK(cudaStreamCreate(&P.px)), CK(cudaStreamCreate(&P.up));
        P.st[0] = C.s;
        for (int k = 1; k < MAXST; ++k) CK(cudaStreamCreate(&P.st[k]));
        P.harena = hmap<uint8_t>(arena * 2), P.hsel = hmap<int>((size_t) TC * TK);
        const int hm = CpuExperts::MOST;
        P.hlat = hmap<uint16_t>((size_t) hm * LAT), P.hls = hmap<float>(hm), P.hw = hmap<float>((size_t) hm * TK), P.hsum = hmap<float>((size_t) hm * LAT);
        for (auto* v : {&P.ev_a, &P.ev_l, &P.ev_d, &P.ev_s, &P.ev_p[0], &P.ev_p[1], &P.ev_q}) { v->resize(TC / SL); for (auto& e : *v) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
        for (cudaEvent_t* e : {&P.ev_t, &P.ev_h, &P.ev_m, &P.ev_w}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        for (int i = 0; i < NSB; ++i) CK(cudaEventCreateWithFlags(P.ev_c + i, cudaEventDisableTiming)), CK(cudaEventCreateWithFlags(P.ev_o + i, cudaEventDisableTiming));
        for (auto& e : P.ev_x) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (auto& e : P.ev_y) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    hembp = hmap<uint16_t>((size_t) TC * N), hraw = hmap<uint8_t>((size_t) NPLE * TC * ECOL * 56);
    CK(cudaSetDevice(K[0].dev));
}
// The buffers (0.9 GB for chunks of 8192) lie in the pool's last slots, and only while a prompt is read: as engine-ds4 and engine-m5n
void lend(int T) {
    T = chunk_up(T);
    if (lent >= T) return;
    crew([&](int i) {
        if (i > 1) return;
        Card& C = K[i];
        C.lent = lend_slots(C, T);
        kv_set(C, C.kv_cap);
        chunk_place(C, T, C.pool + ((size_t) C.ns + NTRANS - chunk_size(C, T)) * HALF_EXP, groups_ahead(C, T));
    });
    lent = T;
}
void give_back(bool fill) {                     // the slots to the experts again, the ones used most lately into them
    if (!lent) return;
    lent = 0;
    crew([&](int i) { if (i < 2) { K[i].lent = 0, kv_set(K[i], K[i].kv_cap); if (fill && lim > 1) settle(K[i]); } });
}
// Slices go in turn through two streams, each with scratch of its own: a launch of few blocks leaves cores idle, the other lane's fill them. Within a
// step no slice needs another one's results; between the steps meet() puts each lane behind both
// ---- what a better guess is learned from (hy41_learn.cuh): the sums of this card's tokens
struct Lrn { float *sums = nullptr, *x[2], *y, *post; long n = 0; } lrn[NC];
static constexpr size_t LXX = 300 * 16384, LXY = 96 * 16384;   // tiles of 128 x 128
float* learn_at(Card& C, int v, int il) { return lrn[C.c].sums + (size_t) ((il - 1) * 2 + v) * (LXX + LXY); }
void learn_alloc(Card& C) {
    if (!env_i("HY41_LEARN", 0) || !a.chunk) return;
    Lrn& L = lrn[C.c];
    const size_t nr = chunk_up(a.chunk) / 2, all = (size_t) (lim - 1) * 2 * (LXX + LXY) * 4;
    L.sums = (float*) C.dalloc(all);
    CK(cudaMemset(L.sums, 0, all));
    for (float*& x : L.x) x = (float*) C.dalloc(nr * N * 4);
    L.y = (float*) C.dalloc(nr * NE * 4), L.post = (float*) C.dalloc(nr * HC * 4);
}
void learn_x(Card& C, int il, int v, int r, int n) {   // the streams of own rows r .. as layer il's router would read them now
    Pf& P = P_[C.c];
    const Layer& l = C.L[il];
    k_hc_mix<<<dim3(n, HCB), 256, 0, C.s>>>(P.R + (size_t) r * DR, l.hcf.fn, 2 * HC, P.hp);
    k_hc_fin<><<<n, 256, 0, C.s>>>(P.R + (size_t) r * DR, P.hp, l.hcf, 2 * HC, lrn[C.c].post + (size_t) r * HC, l.fn, lrn[C.c].x[v] + (size_t) r * N, nullptr, nullptr);
}
void learn_add(Card& C, int il) {   // behind the router of all slices
    Lrn& L = lrn[C.c];
    const Span o = own(C.c, (int) sl.size() - 1);
    const int n = o.r + o.n();
    if (il) {
        for (int v = 0; v < 2; ++v) {
            float* p = learn_at(C, v, il);
            k_xty<<<300, 128, 0, C.s>>>(L.x[v], N, L.x[v], N, 0, n, true, p), k_xty<<<96, 128, 0, C.s>>>(L.x[v], N, L.y, NE, 4, n, false, p + LXX);
        }
        if (il == 1) L.n += n;
    }
    if (il + 1 < lim) for (int i = 0; i < (int) sl.size(); ++i) if (const Span q = own(C.c, i); q.n()) learn_x(C, il + 1, 0, q.r, q.n());
}
void learn_save(const std::string& name) {   // both cards' sums added: tokens, layers (two int64), then for each layer and v the tiles of x x^T and x y^T
    FILE* f = std::fopen(name.c_str(), "wb");
    if (!f || !lrn[0].sums) { std::printf("nothing learned\n"); return; }
    const int64_t h[2] = {lrn[0].n + lrn[1].n, lim - 1};
    std::fwrite(h, 8, 2, f);
    std::vector<float> a_(LXX + LXY), b_(LXX + LXY);
    for (int il = 1; il < lim; ++il) for (int v = 0; v < 2; ++v) {
        CK(cudaMemcpy(a_.data(), learn_at(K[0], v, il), a_.size() * 4, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(b_.data(), learn_at(K[1], v, il), a_.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a_.size(); ++i) a_[i] += b_[i];
        std::fwrite(a_.data(), 4, a_.size(), f);
    }
    std::fclose(f);
    std::printf("learned from %ld tokens: %s\n", (long) h[0], name.c_str());
}
int nlanes() const { return std::max(1, std::min(lanes, lanes_max)); }
int nxs() const { return std::max(1, std::min(xstreams, xs_max)); }
struct Lane {
    Card& C;
    Pf& P;
    cudaStream_t s;
    Lane(Engine& E, Card& c, int i) : C(c), P(E.P_[c.c]), s(c.s) {
        const int k = i % E.nlanes();
        const auto& m = P.mine[k];
        C.s = P.st[k];
        P.xn = m.xn, P.hp = m.hp, P.qr = m.qr, P.kvr = m.kvr, P.pt = m.pt, P.lat = m.lat, P.logit = m.logit, P.scr = m.scr;
    }
    ~Lane() { C.s = s; }
};
void meet(Card& C) {
    const int n = nlanes();
    if (n < 2) return;
    Pf& P = P_[C.c];
    for (int k = 0; k < n; ++k) CK(cudaEventRecord(P.ev_x[k], P.st[k]));
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) if (j != k) wait_on(P.st[k], P.ev_x[j]);
}
// ---- small steps
static void wait_on(cudaStream_t s, cudaEvent_t e) { CK(cudaStreamWaitEvent(s, e, 0)); }
void send_to(Card& C, const void* mine, void* theirs, size_t bytes) {
    if (!bytes) return;
    const Card& O = K[1 - C.c];
    if (O.dev == C.dev) CK(cudaMemcpyAsync(theirs, mine, bytes, cudaMemcpyDeviceToDevice, P_[C.c].px));
    else CK(cudaMemcpyPeerAsync(theirs, O.dev, mine, C.dev, bytes, P_[C.c].px));
}
void behind(Card& C) { CK(cudaEventRecord(P_[C.c].ev_t, C.s)), wait_on(P_[C.c].px, P_[C.c].ev_t); }   // px goes on behind what C.s has so far
void gm(Card& C, const Mat& m, const __half* x, const float* xs, int ldx, int T, float* y, int ldy, int add = 0, int rg = 1 << 30, int xg = 0) {
    if (T <= 0) return;
    const Gm g{m.w, m.sc, m.rs, x, xs, y, m.rows, m.cols, ldx, ldy, rg, xg, T, add, m.nrm};
    if (t8 > 1 || m.type == W_P12) {   // tiles of 128 tokens, up to 64 left over in one of 64
        const int R8 = (m.rows + 63) / 64, l = T % 128, T1 = l && l <= 64 ? T - l : T;
        const dim3 d((T1 + 127) / 128, R8), e(1, R8);
        if (T1) m.type == W_P12 ? k_gm8<W_P12, 128, 32, 256, 3><<<d, 128, 0, C.s>>>(g, 0) : m.type == W_F16 ? k_gm8<W_F16, 128, 32, 256, 3><<<d, 128, 0, C.s>>>(g, 0) : k_gm8<W_E4M3, 128, 32, 256, 3><<<d, 128, 0, C.s>>>(g, 0);
        if (T1 < T) m.type == W_P12 ? k_gm8<W_P12, 64, 16, 256, 6><<<e, 64, 0, C.s>>>(g, T1) : m.type == W_F16 ? k_gm8<W_F16, 64, 16, 256, 6><<<e, 64, 0, C.s>>>(g, T1) : k_gm8<W_E4M3, 64, 16, 256, 6><<<e, 64, 0, C.s>>>(g, T1);
        return;
    }
    const int R = (m.rows + 127) / 128;
    if (T > 64) {
        const dim3 d((T + 127) / 128, R);
        m.type == W_F16 ? k_gm<W_F16, 256, 8><<<d, 256, 0, C.s>>>(g) : k_gm<W_E4M3, 256, 8><<<d, 256, 0, C.s>>>(g);
    } else {
        const dim3 d((T + 63) / 64, R);
        m.type == W_F16 ? k_gm<W_F16, 128, 8><<<d, 128, 0, C.s>>>(g) : k_gm<W_E4M3, 128, 8><<<d, 128, 0, C.s>>>(g);
    }
}
template <int ORD = 0> void half_rows(Card& C, const float* x, int ldx, int cols, int T, __half* o, int ldo, float* xs) { if (T > 0) k_rows16<ORD, false><<<T, 256, 0, C.s>>>(x, nullptr, ldx, cols, o, ldo, xs); }
void hc_in(Card& C, const HcW& h, const float* w, int r, int n) {   // own rows r .. of the streams: the sublayer's inputs into xn, the write's mixes into post
    Pf& P = P_[C.c];
    if (n <= 0) return;
    if (hcm) {
        k_hc_mix8<<<(n + 7) / 8, 256, 0, C.s>>>(P.R + (size_t) r * DR, n, h.fn, P.hp);
        k_hc_fin<1><<<n, 256, 0, C.s>>>(P.R + (size_t) r * DR, P.hp, h, 2 * HC, P.post + (size_t) r * HC, w, P.xn, nullptr, nullptr);
        return;
    }
    k_hc_mix<<<dim3(n, HCB), 256, 0, C.s>>>(P.R + (size_t) r * DR, h.fn, 2 * HC, P.hp);
    k_hc_fin<><<<n, 256, 0, C.s>>>(P.R + (size_t) r * DR, P.hp, h, 2 * HC, P.post + (size_t) r * HC, w, P.xn, nullptr, nullptr);
}
// ---- a chunk's Engram rows: raw bytes into page-locked memory, layer by layer
void cr_part() {
    const int T = cT, n = NPLE * T;
    for (int k; (k = cr_at.fetch_add(1)) < n;) {
        const int e = k / T, t = k % T;
        for (int c = 0; c < ECOL; ++c) std::memcpy(hraw + (((size_t) e * P_[0].TC + t) * ECOL + c) * 56, row_at(eg_row(e, &chist[2 + t], c)), EGB);
        cr_left[e].fetch_sub(1, std::memory_order_acq_rel);
    }
    // the next chunk's rows, from the disk into the page cache: a new text's rows are hardly ever there, and its layer 1 would wait for them
    const int m = (int) chist.size() - 2 - T;
    for (int k; (k = cn_at.fetch_add(1)) < NPLE * m && !cr_stop.load(std::memory_order_relaxed);) {
        const int e = k / m, t = T + k % m;
        for (int c = 0; c < ECOL; ++c) { const volatile uint8_t* p = row_at(eg_row(e, &chist[2 + t], c)); (void) p[0], (void) p[EGB - 1]; }
    }
}
std::vector<int> chist;                         // the two tokens before the chunk, the chunk, the tokens of the next one
// ---- the steps of slice i
void join_own(Card& C, int b, int i, const float* w, float* dump = nullptr) {
    Pf& P = P_[C.c];
    const Span o = own(C.c, i);
    if (!o.n()) return;
    Tick tk(*this, C);
    wait_on(C.s, P_[1 - C.c].ev_p[b][i]); tk(b ? "wait for the ffn's part" : "wait for the attention's part");
    k_join_pf<<<o.n(), 1024, 0, C.s>>>(P.po + (size_t) o.r * N, P.pr + (size_t) o.r * N, P.prs + o.r, w, P.R + (size_t) o.r * DR, P.post + (size_t) o.r * HC, dump); tk("join");
}
void st_front(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const Span o = own(C.c, i);
    const int n = o.n(), e = ple_index(il);
    const bool sp = sparse_layer(il);
    Tick tk(*this, C);
    if (n) {
        if (e >= 0) {
            float *er = (float*) P.scr, *ers = er + (size_t) HS * EW, *ekv = ers + HS;
            __half* erh = (__half*) (ekv + (size_t) HS * (HC + 1) * N);
            k_engram_raw<<<dim3(n, ECOL), EDIM, 0, C.s>>>(hraw + ((size_t) e * P.TC + o.a) * ECOL * 56, l.ern, er);
            half_rows(C, er, EW, EW, n, erh, EW, ers);
            const int most = std::max(1, std::min(HS, egn));
            for (int t = 0; t < n; t += most) {
                const int k = std::min(most, n - t);
                for (int j = 0; j <= HC; ++j) gm(C, l.ekv[j], erh + (size_t) t * EW, ers + t, EW, k, ekv + j * N, (HC + 1) * N);
                k_engram_apply<<<k, 1024, 0, C.s>>>(P.R + (size_t) (o.r + t) * DR, ekv, l.eg, nullptr, cp0 + o.a + t);
            }
        }
        tk("front engram");
        hc_in(C, l.hca, l.an, o.r, n); tk("front hc");
        if (lrn[C.c].sums && il) learn_x(C, il, 1, o.r, n);
        wait_on(C.s, P.ev_d[i]);   // (the last layer's inputs have left)
        half_rows(C, P.xn, N, N, n, P.xh + (size_t) o.a * N, N, P.xs + o.a);
        const __half* x = P.xh + (size_t) o.a * N;
        tk("front rows");
        gm(C, l.qa, x, P.xs + o.a, N, n, P.qr, QLR), gm(C, l.kva, x, P.xs + o.a, N, n, P.kvr, KROW); tk("front qa kva");
        const size_t at = (size_t) (sp ? cp0 + o.a : SWA + o.a) * KROW;
        __half* rows = sp ? l.cache : P.rw;
        k_prep_pf<<<dim3(n, 2), 256, 0, C.s>>>(P.qr, l.qn, P.kvr, l.cn, rows + at, cp0 + o.a, sp ? 1e7f : 1e4f);
        half_rows(C, P.qr, QLR, QLR, n, P.qh + (size_t) o.a * QLR, QLR, P.qs + o.a); tk("front prep");
        behind(C);
        send_to(C, x, O.xh + (size_t) o.a * N, (size_t) n * N * 2), send_to(C, P.xs + o.a, O.xs + o.a, n * 4);
        send_to(C, P.qh + (size_t) o.a * QLR, O.qh + (size_t) o.a * QLR, (size_t) n * QLR * 2), send_to(C, P.qs + o.a, O.qs + o.a, n * 4);
        if (!sp) wait_on(P.px, O.ev_w);   // (the other card has kept what it needs of the last window layer's rows there)
        send_to(C, rows + at, (sp ? K[1 - C.c].L[il].cache : O.rw) + at, (size_t) n * KROW * 2);
    }
    CK(cudaEventRecord(P.ev_a[i], P.px));
}
bool lists(int il, int i) const { return sparse_layer(il) && (cp0 + sl[i].b - 1) / KPOOL > TOPPOOL; }
// sparse layers: the indexer's rows of all the slice's tokens, the groups they complete, the lists of this card's tokens
void st_index(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const Slice s = sl[i];
    const Span o = own(C.c, i);
    wait_on(C.s, O.ev_a[i]);
    for (int t = s.a; t < s.b; t += HS) {
        const int n = std::min(HS, s.b - t), g0 = (cp0 + t) / KPOOL, g1 = (cp0 + t + n) / KPOOL;
        float* ik = (float*) P.scr;
        gm(C, l.ik, P.xh + (size_t) t * N, P.xs + t, N, n, ik, IXD);
        k_ix_vg<<<n, 128, 0, C.s>>>(ik, l.ikn, l.ix, P.ivg + (size_t) t * 2 * IXD);
        if (g1 > g0) k_ix_pool<<<g1 - g0, 128, 0, C.s>>>(P.ivg, l.ivg, l.ix, g0, cp0, 1e7f, l.pooled);
    }
    if (lists(il, i) && o.n()) {
        const int ld = ((cp0 + s.b) / KPOOL + 255) / 256 * 256;
        const size_t a = (size_t) IXH * IXD * 6 + 64;
        int most = std::min(HS, (int) ((P.scr_b - (1 << 20)) / (a + (size_t) ld * 4)));
        if (most >= 128) most = most / 128 * 128;
        if (most < 1) throw std::runtime_error("hy41: the indexer's scratch is too small");
        for (int t = o.a; t < o.b; t += most) {
            const int n = std::min(most, o.b - t);
            float *iq = (float*) P.scr, *iw = iq + (size_t) most * IXH * IXD, *is = iw + (size_t) most * IXH, *acc = is + (most + 63) / 64 * 64;
            __half* ih = (__half*) (acc + (size_t) most * ld);
            gm(C, l.iqb, P.qh + (size_t) t * QLR, P.qs + t, QLR, n, iq, IXH * IXD), gm(C, l.iwp, P.xh + (size_t) t * N, P.xs + t, N, n, iw, IXH);
            k_ix_rope<<<n, 512, 0, C.s>>>(iq, cp0 + t, 1e7f);
            half_rows(C, iq, IXH * IXD, IXH * IXD, n, ih, IXH * IXD, is);
            k_ix_score<<<dim3(ld / 256, n), 64, 0, C.s>>>(ih, is, iw, l.pooled, cp0 + t, ld, acc);
            search ? k_idx_top<<<n, 1024, 0, C.s>>>(acc, ld, nullptr, cp0 + t, P.grp + (size_t) t * TOPPOOL, P.nsel + t) : k_idx_topk<<<n, 1024, 0, C.s>>>(acc, ld, nullptr, cp0 + t, P.grp + (size_t) t * TOPPOOL, P.nsel + t);
        }
        behind(C);
        send_to(C, P.grp + (size_t) o.a * TOPPOOL, O.grp + (size_t) o.a * TOPPOOL, (size_t) o.n() * TOPPOOL * 4), send_to(C, P.nsel + o.a, O.nsel + o.a, o.n() * 4);
    }
    CK(cudaEventRecord(P.ev_l[i], P.px));
}
// this card's part of the other card's tokens leaves as FP16 rows
void send_part(Card& C, int b, int i, const float* part) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    const Span o = own(1 - C.c, i);
    if (o.n()) {
        wait_on(C.s, P.ev_p[1 - b][i]);   // the last rows here have left
        half_rows(C, part, N, N, o.n(), P.ps + (size_t) o.r * N, N, P.pss + o.r);
        behind(C);
        send_to(C, P.ps + (size_t) o.r * N, O.pr + (size_t) o.r * N, (size_t) o.n() * N * 2), send_to(C, P.pss + o.r, O.prs + o.r, o.n() * 4);
    }
    CK(cudaEventRecord(P.ev_p[b][i], P.px));
}
void st_attend(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const bool sp = sparse_layer(il), li = lists(il, i);
    const int H = layer_heads(il) / NC;
    wait_on(C.s, O.ev_a[i]);
    if (li) wait_on(C.s, O.ev_l[i]);
    float *q = (float*) P.scr, *gt = q + (size_t) HS * H * HD, *qa = gt + (size_t) HS * H * HD, *ao = qa, *S = qa + (size_t) HS * H * KVL;
    const int ldS = sp ? MAXSEL : SWA, KB = sp ? 256 : 128, MS = ldS / KB;
    __half* q16 = (__half*) (S + (size_t) HS * H * ldS);
    __half *oc = q16 + (size_t) HS * H * KROW, *a16 = q16;
    float *t0 = (float*) (oc + (size_t) HS * H * KVL), *t1 = t0 + HS * H, *M = t1 + HS;
    if ((uint8_t*) (M + (size_t) HS * MS * H) > P.scr + P.scr_b) throw std::runtime_error("hy41: the attention's scratch is too small");
    double tf = now_s();
    auto fm = [&](int k) { if (profile < 2) return; CK(cudaStreamSynchronize(C.s)); if (!C.c) fine[sp][k] += now_s() - tf; tf = now_s(); };
    fm(0);
    for (int k = 0; k < NC; ++k) {
        const Span o = own(k, i);
        const int n = o.n(), p0 = cp0 + o.a;
        if (!n) continue;
        const Keys Y{sp ? l.cache : P.rw, sp ? 0 : cp0 - SWA, sp ? 0 : 1, li ? P.grp + (size_t) o.a * TOPPOOL : nullptr, li ? P.nsel + o.a : nullptr};
        gm(C, l.qb, P.qh + (size_t) o.a * QLR, P.qs + o.a, QLR, n, q, H * HD); fm(1);
        gm(C, l.gate, P.xh + (size_t) o.a * N, P.xs + o.a, N, n, gt, H * HD); fm(2);
        half_rows(C, q, H * HD, H * HD, n, a16, H * HD, t1);
        gm(C, l.kb, a16, t1, H * HD, n, qa, H * KVL, 0, KVL, HD); fm(3);
        k_qrow<<<dim3(H / 8, n), 256, 0, C.s>>>(qa, q, H, p0, sp ? 1e7f : 1e4f, q16, t0); fm(4);
        const int nk = std::min(p0 + n, sp ? MAXSEL : SWA), nm = (nk + KB - 1) / KB;
        if (H == 32) {
            k_att_s<4, 1><<<dim3(nm, n), 128, 0, C.s>>>(q16, t0, Y, p0, S, ldS, M, MS);
            fm(5);
            if (vals == 3) k_att_v8<<<dim3(H / 16, n), 128, 0, C.s>>>(S, ldS, M, MS, nm, H, Y, p0, l.sink, oc, t1);
            else if (vals > 1) k_att_v<4, 16><<<n, 512, 0, C.s>>>(S, ldS, M, MS, nm, Y, p0, l.sink, oc, t1);
            else k_att_v<4, 32><<<n, 512, 0, C.s>>>(S, ldS, M, MS, nm, Y, p0, l.sink, oc, t1);
        } else {
            k_att_s<2, 2><<<dim3(nm, n), 128, 0, C.s>>>(q16, t0, Y, p0, S, ldS, M, MS);
            fm(5);
            if (vals == 3) k_att_v8<<<dim3(H / 16, n), 128, 0, C.s>>>(S, ldS, M, MS, nm, H, Y, p0, l.sink, oc, t1);
            else if (vals) k_att_v<2, 16><<<n, 256, 0, C.s>>>(S, ldS, M, MS, nm, Y, p0, l.sink, oc, t1);
            else k_att_v<2, 32><<<n, 256, 0, C.s>>>(S, ldS, M, MS, nm, Y, p0, l.sink, oc, t1);
        }
        fm(6);
        gm(C, l.vb, oc, t1, H * KVL, n, ao, H * HD, 0, HD, KVL);
        fm(7);
        k_rows16<0, true><<<n, 256, 0, C.s>>>(ao, gt, H * HD, H * HD, a16, H * HD, t1);
        fm(8);
        float* part = k == C.c ? P.po + (size_t) o.r * N : P.pt;
        gm(C, l.o, a16, t1, H * HD, n, part, N);
        fm(9);
        if (k != C.c) send_part(C, 0, i, part);
    }
    if (!own(1 - C.c, i).n()) CK(cudaEventRecord(P.ev_p[0][i], P.px));
}
// window layers of long chunks (hy41_band.cuh): K_b turned round, a slice's keys and values per head (the first one's with the SWA positions before the
// chunk), and st_attend with them
bool banded(int il) const { return band > 0 && cT >= band && !sparse_layer(il) && P_[0].bk; }
void st_turn(Card& C, int il) {
    Pf& P = P_[C.c];
    const Mat& m = C.L[il].kb;
    k_ones<<<1, 256, 0, C.s>>>(P.ones, P.ldk);
    k_kt<<<dim3(m.rows / KVL, NOPE / 16), 128, 0, C.s>>>(m.w, m.rs, m.type, P.kt, P.kts);
}
void st_expand(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const int H = 64 / NC, a = i ? SWA + sl[i].a : 0, b = SWA + sl[i].b, end = SWA + sl[i].a + (sl[i].b - sl[i].a + 127) / 128 * 128;   // rows of P.rw; a last tile's rows behind the chunk: zeros
    Mat kt;
    kt.w = P.kt, kt.rs = P.kts, kt.rows = H * NOPE, kt.cols = KVL, kt.type = W_F16;
    wait_on(C.s, O.ev_a[i]);
    Tick tk(*this, C);
    for (int t = a; t < b; t += SL) {
        const int n = std::min(SL, b - t), m = t + n == b ? end - t : n;
        float* y = (float*) P.scr;
        const __half* r = P.rw + (size_t) t * KROW;
        gm(C, l.vb, r, P.ones, KROW, n, y, H * HD); tk("attention values");
        k_band_rows<false><<<m, 256, 0, C.s>>>(y, r, H, n, cp0 - SWA + t, P.bv + (size_t) t * HD, P.ldk, P.bvs + t); tk("attention rows");
        gm(C, kt, r, P.ones, KROW, n, y, H * NOPE); tk("attention keys");
        k_band_rows<true><<<m, 256, 0, C.s>>>(y, r, H, n, cp0 - SWA + t, P.bk + (size_t) t * HD, P.ldk, P.bks + t); tk("attention rows");
    }
}
void st_band(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const int H = 64 / NC;
    wait_on(C.s, O.ev_a[i]);
    float *q = (float*) P.scr, *gt = q + (size_t) HS * H * HD, *ao = gt + (size_t) HS * H * HD, *S = ao + (size_t) HS * H * HD, *M = S + (size_t) HS * H * BKW, *t0 = M + (size_t) HS * H * BKN, *t1 = t0 + HS * H;
    __half *Q = (__half*) (t1 + HS), *W = Q + (size_t) HS * H * HD, *a16 = W + (size_t) HS * H * BKW;
    if ((uint8_t*) (a16 + (size_t) HS * H * HD) > P.scr + P.scr_b) throw std::runtime_error("hy41: the attention's scratch is too small");
    double tf = now_s();
    auto fm = [&](int k) { if (profile < 2) return; CK(cudaStreamSynchronize(C.s)); if (!C.c) fine[0][k] += now_s() - tf; tf = now_s(); };
    fm(0);
    for (int k = 0; k < NC; ++k) {
        const Span o = own(k, i);
        const int n = o.n(), p0 = cp0 + o.a, nt = (n + 127) / 128;
        if (!n) continue;
        gm(C, l.qb, P.qh + (size_t) o.a * QLR, P.qs + o.a, QLR, n, q, H * HD); fm(1);
        gm(C, l.gate, P.xh + (size_t) o.a * N, P.xs + o.a, N, n, gt, H * HD); fm(2);
        k_band_q<<<dim3(H / 8, n), 256, 0, C.s>>>(q, H, p0, 1e4f, Q, HS, t0); fm(4);
        const Band B{Q, P.bk, P.bv, t0, P.bks, P.bvs, l.sink, S, M, W, ao, H, n, p0, cp0 - SWA, HS, P.ldk};
        k_band_s<<<dim3(BKN, H, nt), 128, 0, C.s>>>(B); fm(5);
        k_band_w<<<(n * H + 7) / 8, 256, 0, C.s>>>(B); fm(10);
        k_band_v<<<dim3(HD / BR8, H, nt), 128, 0, C.s>>>(B); fm(6);
        k_rows16<0, true><<<n, 256, 0, C.s>>>(ao, gt, H * HD, H * HD, a16, H * HD, t1); fm(8);
        float* part = k == C.c ? P.po + (size_t) o.r * N : P.pt;
        gm(C, l.o, a16, t1, H * HD, n, part, N); fm(9);
        if (k != C.c) send_part(C, 0, i, part);
    }
    if (!own(1 - C.c, i).n()) CK(cudaEventRecord(P.ev_p[0][i], P.px));
}
void st_route(Card& C, int il, int i) {
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const Span o = own(C.c, i);
    const int n = o.n();
    Tick tk(*this, C);
    if (n) {
        hc_in(C, l.hcf, l.fn, o.r, n); tk("route hc");
        wait_on(C.s, P.ev_a[i]);   // (the attention's inputs have left)
        __half* x = P.xh + (size_t) o.a * N;
        half_rows(C, P.xn, N, N, n, x, N, P.xs + o.a);
        const size_t at = (size_t) o.a * TK, al = (size_t) o.a * LAT;
        if (il) {
            tk("route rows");
            gm(C, l.router, x, P.xs + o.a, N, n, P.logit, NE), gm(C, l.rdown, x, P.xs + o.a, N, n, P.lat, LAT); tk("route router rdown");
            if (lrn[C.c].sums) CK(cudaMemcpyAsync(lrn[C.c].y + (size_t) o.r * NE, P.logit, (size_t) n * NE * 4, cudaMemcpyDeviceToDevice, C.s));
            k_route_pf<<<n, 512, 0, C.s>>>(P.logit, l.bias, P.sel + at, P.w + at);
            tk("route pick");
            half_rows<1>(C, P.lat, LAT, LAT, n, P.lat16 + al, LAT, P.ls + o.a); tk("route rows");
        }
        behind(C);
        send_to(C, x, O.xh + (size_t) o.a * N, (size_t) n * N * 2), send_to(C, P.xs + o.a, O.xs + o.a, n * 4);
        if (il) {
            send_to(C, P.sel + at, O.sel + at, (size_t) n * TK * 4), send_to(C, P.w + at, O.w + at, (size_t) n * TK * 4);
            send_to(C, P.lat16 + al, O.lat16 + al, (size_t) n * LAT * 2), send_to(C, P.ls + o.a, O.ls + o.a, n * 4);
        }
    }
    CK(cudaEventRecord(P.ev_d[i], P.px));
}
void st_shared(Card& C, int il, int i, int part) {   // part 1: the picks to the host, 2: the shared expert's hidden units
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    Layer& l = C.L[il];
    const Slice s = sl[i];
    if (part & 1) wait_on(C.s, O.ev_d[i]);
    if (!il) return;
    if (part & 1) {
    CK(cudaMemcpyAsync(P.hsel + (size_t) s.a * TK, P.sel + (size_t) s.a * TK, (size_t) (s.b - s.a) * TK * 4, cudaMemcpyDeviceToHost, C.s));
    if (const int n = s.b - s.a; helps()) {
        CK(cudaMemcpyAsync(P.hlat + (size_t) s.a * LAT, P.lat16 + (size_t) s.a * LAT, (size_t) n * LAT * 2, cudaMemcpyDeviceToHost, C.s));
        CK(cudaMemcpyAsync(P.hls + s.a, P.ls + s.a, n * 4, cudaMemcpyDeviceToHost, C.s)), CK(cudaMemcpyAsync(P.hw + (size_t) s.a * TK, P.w + (size_t) s.a * TK, (size_t) n * TK * 4, cudaMemcpyDeviceToHost, C.s));
    }
    CK(cudaEventRecord(P.ev_s[i], C.s));
    }
    if (!(part & 2)) return;
    const int n = s.b - s.a;
    float* gu = (float*) P.scr;
    gm(C, l.sg, P.xh + (size_t) s.a * N, P.xs + s.a, N, n, gu, 2 * FEC), gm(C, l.su, P.xh + (size_t) s.a * N, P.xs + s.a, N, n, gu + FEC, 2 * FEC);
    k_swi16<<<n, 256, 0, C.s>>>(gu, 2 * FEC, FEC, FEC, P.h16 + (size_t) s.a * FEC, P.hs + s.a);
    if (!whole) return;
    for (int k = 0; k < NC; ++k) {   // this card's part of the shared expert's output; the other one's travels while the experts are computed
        const Span o = own(k, i);
        if (!o.n()) continue;
        float* part = k == C.c ? P.po + (size_t) o.r * N : P.pt;
        gm(C, l.sd, P.h16 + (size_t) o.a * FEC, P.hs + o.a, FEC, o.n(), part, N);
        if (k != C.c) send_part(C, 1, i, part);
    }
    if (!own(1 - C.c, i).n()) CK(cudaEventRecord(P.ev_p[1][i], P.px));
}
void st_sums(Card& C, int i) {   // the experts' sums of the other card's tokens go there
    Pf &P = P_[C.c], &O = P_[1 - C.c];
    const Span o = own(1 - C.c, i);
    if (o.n()) {
        half_rows(C, P.moe + (size_t) o.a * LAT, LAT, LAT, o.n(), P.mo + (size_t) o.r * LAT, LAT, P.mos + o.r);
        behind(C);
        send_to(C, P.mo + (size_t) o.r * LAT, O.mr + (size_t) o.r * LAT, (size_t) o.n() * LAT * 2), send_to(C, P.mos + o.r, O.mrs + o.r, o.n() * 4);
    }
    CK(cudaEventRecord(P.ev_q[i], P.px));
}
void st_up(Card& C, int il, int i) {   // the whole sums of this card's tokens and their way up
    Pf& P = P_[C.c];
    const Span o = own(C.c, i);
    if (!o.n()) return;
    Tick tk(*this, C);
    wait_on(C.s, P_[1 - C.c].ev_q[i]); tk("wait for the sums");
    __half* m = (__half*) P.scr;
    float* ms = (float*) (m + (size_t) HS * LAT);
    k_sum16<<<o.n(), 256, 0, C.s>>>(P.moe + (size_t) o.a * LAT, P.mr + (size_t) o.r * LAT, P.mrs + o.r, LAT, m, ms); tk("out rows");
    gm(C, C.L[il].rup, m, ms, LAT, o.n(), P.po + (size_t) o.r * N, N, 1); tk("out rup");
}
void st_out(Card& C, int il, int i) {   // the feed-forward's part of every token
    Pf& P = P_[C.c];
    Layer& l = C.L[il];
    for (int k = 0; k < NC; ++k) {
        const Span o = own(k, i);
        const int n = o.n();
        if (!n) continue;
        float* part = k == C.c ? P.po + (size_t) o.r * N : P.pt;
        if (il) {
            __half* m = (__half*) P.scr;
            float* ms = (float*) (m + (size_t) HS * LAT);
            Tick tk(*this, C);
            half_rows(C, P.moe + (size_t) o.a * LAT, LAT, LAT, n, m, LAT, ms); tk("out rows");
            gm(C, l.rup, m, ms, LAT, n, part, N); tk("out rup"); gm(C, l.sd, P.h16 + (size_t) o.a * FEC, P.hs + o.a, FEC, n, part, N, 1); tk("out sd");
        } else {
            float *gu = (float*) P.scr, *hs = gu + (size_t) HS * 2 * FFDC;
            __half* h = (__half*) (hs + HS);
            const __half* x = P.xh + (size_t) o.a * N;
            gm(C, l.fg, x, P.xs + o.a, N, n, gu, 2 * FFDC), gm(C, l.fu, x, P.xs + o.a, N, n, gu + FFDC, 2 * FFDC);
            k_swi16<<<n, 256, 0, C.s>>>(gu, 2 * FFDC, FFDC, FFDC, h, hs);
            gm(C, l.fd, h, hs, FFDC, n, part, N);
        }
        if (k != C.c) send_part(C, 1, i, part);
    }
    if (!own(1 - C.c, i).n()) CK(cudaEventRecord(P.ev_p[1][i], P.px));
}
// ---- the experts
// A layer's experts without a slot as groups of copies. A copy takes as long as any other, so the one the card has the most to do with goes first: it is computed
// while the next ones come (Johnson's rule for two machines in a row). With cnt: those with picks that have not left yet; without: the `most` groups used most lately
void groups_of(Card& C, int il, const int* cnt, const char* gone, int most) {
    Pf& P = P_[C.c];
    std::pair<float, int> o[NE];
    int n = 0;
    for (int e = 0; e < NE; ++e) if (C.tab[il * NE + e] < 0 && (!cnt || (cnt[e] && !gone[e]))) o[n++] = {cnt ? (float) -cnt[e] : -C.score[il * NE + e], e};
    std::sort(o, o + n);
    if (!cnt) n = std::min(n, most * BX);
    Pf::Grp g{il, {}, 0};
    for (int i = 0; i < n; ++i) {
        g.e[g.n++] = o[i].second;
        if (g.n == BX) P.q.push_back(g), g.n = 0;
    }
    if (g.n) P.q.push_back(g);
}
void pump(Card& C) {   // the copies as far as the staging buffers allow
    Pf& P = P_[C.c];
    for (; P.qc < (long) P.q.size() && P.qc < P.qd + P.nb; ++P.qc) {
        const Pf::Grp& g = P.q[P.qc];
        const int b = (int) (P.qc % P.nb);
        wait_on(P.up, P.ev_o[b]);
        for (int j = 0; j < g.n; ++j) CK(cudaMemcpyAsync(P.stage + (size_t) (b * BX + j) * HALF_EXP, C.half[g.il * NE + g.e[j]], HALF_EXP, cudaMemcpyHostToDevice, P.up));
        CK(cudaEventRecord(P.ev_c[b], P.up));
        C.fills += g.n;
    }
}
// Short chunks wait for the copies: hundreds of a layer's experts have a few picks each. So the processor computes those of the fewest, as many as it
// gets done while the others are copied. HY41_READ_CPU: up to so many tokens (0: never)
int read_cpu = std::min(CpuExperts::MOST, env_i("HY41_READ_CPU", CpuExperts::MOST));
bool helps() const { return cT <= read_cpu && lim > 1; }
static float cpu_picks_us(int n) { return 45.f * ((n + TW - 1) / TW) + 22.f * n; }
// While a layer's attention runs, its missing experts leave already: all of them, or, where the processor helps (it computes those of the fewest picks, and they
// must not be on their way yet), a group for every HY41_LEAD tokens of the chunk (0: none before the picks are known)
int lead = env_i("HY41_LEAD", 256);
void leave_ahead(Card& C, int il) { P_[C.c].qfirst[il] = (long) P_[C.c].q.size(), groups_of(C, il, nullptr, nullptr, !helps() ? NE : lead > 0 ? cT / lead : 0), pump(C); }
void st_experts(Card& C, int il, int t0) {   // of the tokens t0 .. (0; the last layer: its last slice's)
    Pf& P = P_[C.c];
    const int T = cT, np = T * TK;
    for (size_t i = t0 / SL; i < sl.size(); ++i) CK(cudaEventSynchronize(P.ev_s[i]));
    const double tpl = now_s();
    std::vector<int> cnt(NE, 0), at(NE + 1, 0);
    const int i0 = t0 * TK;
    for (int i = i0; i < np; ++i) ++cnt[P.hsel[i]];
    std::vector<int> all = cnt;         // (cnt: the card's from here on)
    std::vector<CpuJob> jobs;
    std::vector<char> gone(NE, 0);      // (only this layer's groups are in the queue from qfirst on)
    int way = 0;                        // copies under way
    for (long q = P.qfirst[il]; q < P.qc; ++q) {
        for (int j = 0; j < P.q[q].n; ++j) gone[P.q[q].e[j]] = 1;
        if (cudaEventQuery(P.ev_c[q % P.nb]) == cudaErrorNotReady) way += P.q[q].n;
    }
    if (helps()) {
        std::vector<int> c;
        for (int e = 0; e < NE; ++e) if (cnt[e] && C.tab[il * NE + e] < 0 && !gone[e]) c.push_back(e);
        std::sort(c.begin(), c.end(), [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] < cnt[b] : a < b; });
        float cp = (float) (c.size() + way) * pcie_us, us = 0;
        std::vector<int> open(NE, -1);
        for (int e : c) {
            const float t = cpu_picks_us(cnt[e]);
            if ((us += t) > (cp -= pcie_us)) break;
            open[e] = 0, C.miss += cnt[e], cnt[e] = 0;
        }
        for (int i = i0; i < np; ++i) {
            const int e = P.hsel[i];
            if (open[e] < 0) continue;
            if (!open[e] || jobs[open[e] - 1].n == TW) jobs.push_back(CpuJob{C.half[il * NE + e], 0, {}, {}}), open[e] = (int) jobs.size();
            CpuJob& J = jobs[open[e] - 1];
            J.t[J.n] = i / TK, J.w[J.n++] = P.hw[i];
        }
    }
    P.q.resize(P.qc), groups_of(C, il, cnt.data(), gone.data(), 0);   // the copies still to come: only what is picked
    for (int e = 0; e < NE; ++e) at[e + 1] = at[e] + cnt[e];
    uint8_t* h = P.harena + P.arena * (il & 1);
    if (il > 2) CK(cudaEventSynchronize(P.ev_h));   // (two layers back: read by now. The event is the last layer's copy)
    const uint8_t** base = (const uint8_t**) h;
    int* rows = (int*) (h + NE * 8);
    ExTile* tl = (ExTile*) (rows + np);
    // passes: runs of experts of a group with at most pb picks, an expert with more in pieces
    struct Pass { long q; int r0, np, t0, nt[3], s0, ns; };
    std::vector<Pass> ps;
    std::vector<int> order;     // the picks' places in `rows`: expert by expert in the order of the passes
    int nr = 0, nt = 0;
    std::vector<int> start(NE, 0);
    std::vector<ExTile> part[3];
    Pass p{-1, 0, 0, 0, {0, 0, 0}, 0, 0};
    auto close = [&] {
        if (!p.np) return;
        p.t0 = nt;
        for (int k = 0; k < 3; ++k) { p.nt[k] = (int) part[k].size(); for (const ExTile& x : part[k]) tl[nt++] = x; part[k].clear(); }
        ps.push_back(p), p.r0 += p.np, p.np = 0;
    };
    auto put = [&](int e, long q) {
        if (p.q != q) close(), p.q = q;
        start[e] = nr, nr += cnt[e];
        for (int o = 0; o < cnt[e];) {
            if (p.np == pb) close();
            const int left = std::min(cnt[e] - o, pb - p.np), k = left > 96 ? 0 : left > 32 ? 1 : 2, n = std::min(left, k == 0 ? 128 : k == 1 ? 64 : 32);
            part[k].push_back(ExTile{e, p.np, n, 0}), p.np += n, o += n;
        }
    };
    for (int e = 0; e < NE; ++e) {
        base[e] = nullptr;
        if (all[e]) C.used(il * NE + e, all[e] * std::min(1.f, 1.f / (1.f - DECAY) / T));
        const int s = C.tab[il * NE + e];
        if (s < 0) continue;
        base[e] = C.pool + (size_t) s * HALF_EXP;
        if (cnt[e]) C.hits += cnt[e], put(e, -1);
    }
    const long q0 = P.qfirst[il], q1 = (long) P.q.size();
    for (long q = q0; q < q1; ++q)
        for (int j = 0; j < P.q[q].n; ++j) {
            const int e = P.q[q].e[j];
            base[e] = P.stage + (size_t) (q % P.nb * BX + j) * HALF_EXP;
            if (cnt[e]) C.miss += cnt[e], put(e, q);
        }
    close();
    int nh = 0;
    for (const CpuJob& J : jobs) nh += J.n;
    if (nr + nh != np - i0) throw std::runtime_error("hy41: an expert of the chunk is missing");
    for (int i = i0; i < np; ++i) if (const int e = P.hsel[i]; cnt[e]) rows[start[e]++] = i;
    SumRow* sr = (SumRow*) (((uintptr_t) (tl + nt) + 63) & ~(uintptr_t) 63);
    int ns = 0;
    std::vector<int> seen(T, -1);
    for (Pass& x : ps) {
        x.s0 = ns;
        for (int o = 0; o < x.np; ++o) {
            const int t = rows[x.r0 + o] / TK;
            int& k = seen[t];
            if (k < x.s0) k = ns, sr[ns].t = t, sr[ns++].n = 0;
            sr[k].pos[sr[k].n++] = (uint16_t) o;
        }
        x.ns = ns - x.s0;
    }
    const size_t bytes = (uint8_t*) (sr + ns) - h;
    if (bytes > P.arena) throw std::runtime_error("hy41: the expert plan is too long");
    CK(cudaMemcpyAsync(P.darena, h, bytes, cudaMemcpyHostToDevice, C.s)), CK(cudaEventRecord(P.ev_h, C.s));
    CK(cudaMemsetAsync(P.moe, 0, (size_t) T * LAT * 4, C.s));
    auto dev = [&](const void* q) { return P.darena + ((const uint8_t*) q - h); };
    long q = q0;
    pump(C);
    if (!C.c) { plan_t += now_s() - tpl, x_pass += ps.size(), x_pick += nr; for (const Pass& x : ps) for (int j = 0; j < 3; ++j) x_place[j] += x.nt[j]; }
    // two streams in turn, a group's passes in one: the kernels of one run beside the other's last blocks. The sums go into moe in the passes' order
    CK(cudaEventRecord(P.ev_m, C.s));
    const int nx = nxs();
    for (int j = 1; j < nx; ++j) wait_on(P.st[j], P.ev_m);
    auto str = [&](long g) { return P.st[g % nx]; };
    auto done = [&](long to) { for (; q < to; ++q) CK(cudaEventRecord(P.ev_o[q % P.nb], str(q))), P.qd = q + 1, pump(C); };
    int k = 0;
    for (const Pass& x : ps) {
        const int b = (int) ((x.q >= 0 ? x.q : k) % nx);
        const cudaStream_t S = P.st[b];
        if (x.q >= 0) {
            done(x.q);
            if (P.qc <= x.q) throw std::runtime_error("hy41: a group is not staged");
            wait_on(S, P.ev_c[x.q % P.nb]);
        }
        const ExTile* t = (const ExTile*) dev(tl + x.t0);
        ExW W{(const uint8_t* const*) dev(base), (const int*) dev(rows + x.r0), P.lat16, P.ls, P.w, P.hv[b]};
        const int *n = x.nt;
        if (t8) {
            if (n[0]) k_ex8<true, 128, 32, 512, 3><<<dim3(24, n[0]), 128, 0, S>>>(t, W);
            if (n[1]) k_ex8<true, 64, 16, 512, 6><<<dim3(24, n[1]), 64, 0, S>>>(t + n[0], W);
            if (n[2]) k_ex8<true, 32, 16, 512, 8><<<dim3(24, n[2]), 32, 0, S>>>(t + n[0] + n[1], W);
        } else {
            if (n[0]) k_ex<true, 256, 8><<<dim3(12, n[0]), 256, 0, S>>>(t, W);
            if (n[1]) k_ex<true, 128, 8><<<dim3(12, n[1]), 128, 0, S>>>(t + n[0], W);
            if (n[2]) k_ex<true, 128, 4><<<dim3(12, n[2]), 128, 0, S>>>(t + n[0] + n[1], W);
        }
        W.x = P.hv[b], W.out = P.y[b];
        if (t8) {
            if (n[0]) k_ex8<false, 128, 32, 512, 3><<<dim3(24, n[0]), 128, 0, S>>>(t, W);
            if (n[1]) k_ex8<false, 64, 16, 512, 6><<<dim3(24, n[1]), 64, 0, S>>>(t + n[0], W);
            if (n[2]) k_ex8<false, 32, 16, 512, 8><<<dim3(24, n[2]), 32, 0, S>>>(t + n[0] + n[1], W);
        } else {
            if (n[0]) k_ex<false, 256, 8><<<dim3(12, n[0]), 256, 0, S>>>(t, W);
            if (n[1]) k_ex<false, 128, 8><<<dim3(12, n[1]), 128, 0, S>>>(t + n[0], W);
            if (n[2]) k_ex<false, 128, 4><<<dim3(12, n[2]), 128, 0, S>>>(t + n[0] + n[1], W);
        }
        if (k && nx > 1) wait_on(S, P.ev_y[(k - 1) % 16]);
        if (t8) k_ex_sum16<<<x.ns, 384, 0, S>>>((const SumRow*) dev(sr + x.s0), (const __half*) P.y[b], P.moe);
        else k_ex_sum<<<x.ns, 384, 0, S>>>((const SumRow*) dev(sr + x.s0), P.y[b], P.moe);
        if (nx > 1) CK(cudaEventRecord(P.ev_y[k % 16], S));
        ++k;
    }
    if (k && nx > 1) wait_on(C.s, P.ev_y[(k - 1) % 16]);
    done(q1);
    if (!jobs.empty()) {   // (all copies and launches are queued)
        const double t1 = now_s();
        C.cpu->begin(P.hlat, P.hls, T, P.hsum), C.cpu->more(jobs.data(), (int) jobs.size());
        C.t_cpu += now_s() - t1;
        float* u = (float*) P.mine[0].scr;
        CK(cudaMemcpyAsync(u, P.hsum, (size_t) T * LAT * 4, cudaMemcpyHostToDevice, C.s));
        k_add_rows<<<T, 384, 0, C.s>>>(u, P.moe);
    }
    if (il + 1 < lim) leave_ahead(C, il + 1);
}
// ---- a chunk on card C (a thread a card): tokens cp0 .. cp0 + cT, rows of all caches left as the windows leave them
// HY41_PROF=1: seconds of each step on card 0, all layers together, the cards run dry between them
static constexpr const char* PN[8] = {"front", "index", "attention", "route", "shared", "experts", "out", "end"};
double prof[8] = {}, plan_t = 0;   // plan_t: the host's part of st_experts
long x_pass = 0, x_pick = 0, x_place[3] = {};   // passes, picks, tiles of 128, 64 and 32
double fine[2][16] = {};   // HY41_PROF=2: the attention's kernels, window layers and sparse ones
std::map<std::string, double> small_t;   // and the other steps' pieces
struct Tick {
    Engine& E;
    Card& C;
    double t;
    Tick(Engine& e, Card& c) : E(e), C(c), t(0) { if (E.profile > 1) CK(cudaStreamSynchronize(C.s)), t = now_s(); }
    void operator()(const char* n) { if (E.profile < 2) return; CK(cudaStreamSynchronize(C.s)); if (!C.c) E.small_t[n] += now_s() - t; t = now_s(); }
};
int profile = env_i("HY41_PROF", 0);
int search = env_i("HY41_SEARCH", 1);   // hy41_sel.cuh (0: the first way)
void chunk_run(Card& C) {
    Pf& P = P_[C.c];
    const int ns = (int) sl.size(), T = cT, p0 = cp0;
    const bool ref = !a.ref.empty();
    CK(cudaStreamSynchronize(C.s)), CK(cudaStreamSynchronize(C.cp));
    C.pass(std::min(T, 1024));
    P.q.clear(), P.qc = P.qd = 0, P.qfirst.assign(NL, -1);
    if (lim > 1) leave_ahead(C, 1);
    for (int i = 0; i < ns; ++i) if (const Span o = own(C.c, i); o.n()) k_start_pf<<<dim3(N / 256, o.n()), 256, 0, C.s>>>(hembp + (size_t) o.a * N, P.R + (size_t) o.r * DR);
    double tp = now_s();
    auto mark = [&](int k) { if (!profile) return; CK(cudaStreamSynchronize(C.s)); for (int j = 1; j < MAXST; ++j) CK(cudaStreamSynchronize(P.st[j])); CK(cudaStreamSynchronize(P.px)); bar.wait(); if (!C.c) prof[k] += now_s() - tp; tp = now_s(); };
    int wi = 0;   // window layers so far
    CK(cudaEventRecord(P.ev_w, C.s));
    bar.wait();
    for (int il = 0; il < lim; ++il) {
        Layer& l = C.L[il];
        const bool sp = sparse_layer(il);
        if (const int e = ple_index(il); e >= 0) {
            const double t = now_s();
            while (cr_left[e].load(std::memory_order_acquire) > 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
            if (!C.c) t_er[e] += now_s() - t;
        }
        if (!sp && p0) k_rows_cp<<<std::min(p0, SWA), 288, 0, C.s>>>((const uint32_t*) l.cache, RING, std::max(0, p0 - SWA), (uint32_t*) P.rw, 1 << 30, std::max(0, SWA - p0), KROW / 2);
        meet(C);
        for (int i = 0; i < ns; ++i) {
            const Lane k(*this, C, i);
            if (il && !ref) join_own(C, 1, i, C.L[il - 1].fo);
            st_front(C, il, i);
        }
        meet(C);
        bar.wait();
        mark(0);
        if (sp) {
            for (int i = 0; i < ns; ++i) { const Lane k(*this, C, 0); st_index(C, il, i); }   // (in one: a slice looks for groups of the ones before)
            meet(C);
            bar.wait();
            mark(1);
        }
        // the last layer's output is needed for the last token alone: its other tokens leave their rows and stop there
        const int i0 = il + 1 == lim && il && !ref && !lrn[C.c].sums ? ns - 1 : 0;
        const bool bd = banded(il);
        if (bd) {
            st_turn(C, il);
            meet(C);
            for (int i = 0; i < ns; ++i) { const Lane k(*this, C, i); st_expand(C, il, i); }
            meet(C);
        }
        for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); if (bd) st_band(C, il, i); else st_attend(C, il, i); }
        if (drafts && draft_plane(il) < DL && lists(il, ns - 1)) {   // the last token's choice, for the drafter
            const size_t k = draft_plane(il) * TW;
            CK(cudaMemcpyAsync(C.sel + k * TOPPOOL, P.grp + (size_t) (T - 1) * TOPPOOL, TOPPOOL * 4, cudaMemcpyDeviceToDevice, C.s));
            CK(cudaMemcpyAsync(C.nsel + k, P.nsel + T - 1, 4, cudaMemcpyDeviceToDevice, C.s));
        }
        meet(C);
        bar.wait();
        mark(2);
        for (int i = i0; i < ns; ++i) {
            const Lane k(*this, C, i);
            join_own(C, 0, i, l.ao, ref ? P.xn : nullptr);
            if (ref) keep_own(C, i, P.xn, N, out_a[il]);
            st_route(C, il, i);
        }
        if (lrn[C.c].sums) meet(C), learn_add(C, il), meet(C);
        bar.wait();
        mark(3);
        // the picks first: the host plans the experts' products while the cards compute the shared one
        if (early) for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); st_shared(C, il, i, 1); }
        for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); st_shared(C, il, i, early ? 2 : 3); }
        meet(C);
        mark(4);
        if (il) st_experts(C, il, sl[i0].a);
        meet(C);
        mark(5);
        if (il && whole) {
            for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); st_sums(C, i); }
            bar.wait();
            for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); st_up(C, il, i); }
        } else
            for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); st_out(C, il, i); }
        meet(C);
        bar.wait();
        mark(6);
        if (ref || il + 1 == lim) {
            for (int i = i0; i < ns; ++i) { const Lane k(*this, C, i); join_own(C, 1, i, l.fo); }
            meet(C);
            if (ref) for (int i = 0; i < ns; ++i) keep_own(C, i, P.R + (size_t) own(C.c, i).r * DR, DR, out_l[il]);
        }
        if (!sp && !C.c) for (const auto& s : keep_rows)   // copies of the rings as they were at positions inside the chunk
            CK(cudaMemcpyAsync(s.second + (size_t) wi * KEEP_SR * KROW * 2, (const uint8_t*) P.rw + (size_t) (SWA + s.first - p0 - KEEP_SR) * KROW * 2, (size_t) KEEP_SR * KROW * 2, cudaMemcpyDeviceToHost, C.s));
        wi += !sp;
        // what the next tokens need: a window layer's last rows, the indexer's last ones
        if (!sp) { const int k = std::min(T, RING); k_rows_cp<<<k, 288, 0, C.s>>>((const uint32_t*) P.rw, 1 << 30, SWA + T - k, (uint32_t*) l.cache, RING, p0 + T - k, KROW / 2), CK(cudaEventRecord(P.ev_w, C.s)); bar.wait(); }
        else { const int k = std::min(T, KPOOL); k_rows_cp<<<k, 256, 0, C.s>>>((const uint32_t*) P.ivg, 1 << 30, T - k, (uint32_t*) l.ivg, IVR, p0 + T - k, 2 * IXD); }
    }
    mark(7);
    // the last token's streams on both cards, then its logits as in a window
    const Span o = own(own(1, ns - 1).n() ? 1 : 0, ns - 1);
    const bool mine = C.c == (own(1, ns - 1).n() ? 1 : 0);
    if (mine) {
        CK(cudaMemcpyAsync(C.R, P.R + (size_t) (o.r + o.n() - 1) * DR, DR * 4, cudaMemcpyDeviceToDevice, C.s));
        behind(C);
        send_to(C, C.R, K[1 - C.c].R, DR * 4);
    }
    CK(cudaEventRecord(P.ev_h, P.px));
    bar.wait();
    if (!mine) wait_on(C.s, P_[1 - C.c].ev_h);
    head(C, 1);
    CK(cudaStreamSynchronize(C.s)), CK(cudaStreamSynchronize(P.px)), CK(cudaStreamSynchronize(P.up));
    for (int j = 1; j < MAXST; ++j) CK(cudaStreamSynchronize(P.st[j]));
}
std::mutex kmu;
void keep_own(Card& C, int i, const float* p, int w, std::vector<float>& o) {   // tests: this card's rows of slice i into the chunk's place of o
    const Span s = own(C.c, i);
    CK(cudaStreamSynchronize(C.s));
    {
        std::lock_guard<std::mutex> g(kmu);
        if (o.size() < (size_t) (cp0 + cT) * w) o.resize((size_t) (cp0 + cT) * w);
    }
    if (s.n()) CK(cudaMemcpy(o.data() + (size_t) (cp0 + s.a) * w, p, (size_t) s.n() * w * 4, cudaMemcpyDeviceToHost));
    bar.wait();
}
static constexpr int KEEP_SR = SWA + KPOOL;             // the rows of a copy: going on up to 3 tokens before its end still finds SWA of them
std::vector<std::pair<int, uint8_t*>> keep_rows;       // the next chunk's: a position inside it (KPOOL or more behind its start), where its window layers' rows go
void forget_rows() {
    kept_rows = 0;
    const size_t at = (uintptr_t) et->data & 4095;
    madvise((void*) (et->data - at), et->nbytes + at, MADV_DONTNEED);
    if (const int fd = ::open(a.engram.c_str(), O_RDONLY); fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
}
// tokens ids[0 .. T) at positions p0 ..; ids[-1], ids[-2]: the ones before. Returns the best token behind the last one
int chunk(const int* ids, int T, int p0, const int* after = nullptr, int nafter = 0) {   // after: the tokens behind these, as far as they are known
    has_rows(ids, T, p0);
    const Working busy(*this);
    const double t0 = now_s();
    kv_need(std::min(a.ctx, p0 + T + DK));
    lend(T);
    ++seq, cT = T, cp0 = p0, sl.clear();
    for (int a = 0; a < T; a += SL) {
        const int b = std::min(T, a + SL), h = std::min(HS, ((b - a + 1) / 2 + 127) / 128 * 128);
        sl.push_back(Slice{a, std::min(b, a + h), b});
    }
    chist.assign(ids - 2, ids + T);
    if (rows_ahead && nafter > 0) chist.insert(chist.end(), after, after + std::min(nafter, chunk_max));
    for (int& x : chist) x = eg_id(x);
    cr_at = cn_at = 0, cr_stop = false;
    for (auto& x : cr_left) x = T;
    std::vector<std::thread> rd;
    if (lim > 1) for (int i = 0; i < env_i("HY41_CHUNK_READERS", 32); ++i) rd.emplace_back([this] { pin_to(helper_cpus); setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 10); cr_part(); });   // (behind the threads that feed the cards)
    par_for(T, 4, [&](int t) { emb_row(ids[t], p0 + t, hembp + (size_t) t * N); });
    crew([&](int i) { if (i < 2) chunk_run(K[i]); });
    cr_stop = true;
    for (auto& x : rd) x.join();
    dlist = (p0 + T - 1) / KPOOL > TOPPOOL;
    t_chunk += now_s() - t0;
    return K[1].av[0] > K[0].av[0] ? K[1].am[0] + NVC : K[0].am[0];
}
