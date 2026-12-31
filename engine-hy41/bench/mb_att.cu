// mb_att: a window's attention as the engine did it up to 30 Dec 2026 (nine launches in a row) against hy41_chain.cuh's (three, and the gate beside them), with
// random weights in the model's shapes and types: the same bits, the sums' error against double precision, launches one behind the other without a pause
// (a race would show), and the time.   mb_att [check] [chain] [time] [b1=] [bg=] [wb=] [b3=] [b3v=] [side=] [gk=] [n=]
#include "mb_util.cuh"
struct Lay { Mat qa, kva, qb, gate, kb, vb, o, router, guess, ik, iqb, iwp; float *qn, *cn, *ikn, *sink; __half* cache; };
constexpr int ROWS = 12288;   // positions a sparse layer's cache holds here
static Lay layer(bool sp) {
    const int H = sp ? 16 : 32;
    Lay l;
    l.qa = mat(QLR, N, false), l.kva = mat(KROW, N, false), l.qb = mat(H * HD, QLR, true), l.gate = mat(H * HD, N, true), l.kb = mat(H * KVL, NOPE, false), l.vb = mat(H * HD, KVL, false), l.o = mat(N, H * HD, true);
    l.guess = l.router = mat(NE, N, false);
    if (sp) l.ik = mat(IXD, N, false), l.iqb = mat(IXH * IXD, QLR, false), l.iwp = mat(IXH, N, false);
    l.qn = up(normal(QLR, 0.3f, 1.f)), l.cn = up(normal(KVL, 0.3f, 1.f)), l.ikn = up(normal(IXD, 0.3f, 1.f)), l.sink = up(normal(H, 1.f));
    l.cache = nullptr;
    return l;
}
struct Buf { float *qr, *kvr, *gt, *ik, *iw, *iq, *q, *qa, *oc, *ao, *out, *glog, *opart, *ml; };
static Buf buffers() {
    const int F = 8, HM = 32;
    return Buf{dev<float>(F * QLR), dev<float>(F * KROW), dev<float>((size_t) F * HM * HD), dev<float>(F * IXD), dev<float>(F * IXH), dev<float>(F * IXH * IXD), dev<float>((size_t) F * HM * HD), dev<float>((size_t) F * HM * KVL),
               dev<float>((size_t) F * HM * KVL), dev<float>((size_t) F * HM * HD), dev<float>(F * N), dev<float>(F * NE), dev<float>((size_t) 512 * MHG * KVL), dev<float>(512 * MHG * 2)};
}
struct Case { bool sp, pick; int p0, T; };
static float *Xn, *Xg;   // the streams of a position: row p % 8 (so a position's K/V row is the same whoever writes it)
static int *Pos, *Sel, *Nsel;
static float2* Rope;
__global__ void k_ropes(float2* rope, const int* pos, float b0, float b1) {   // (k_start's table) grid (1, TW) x RP_N ROT / 2
    const int i = threadIdx.x;
    rope_row(rope, blockIdx.y, i / (ROT / 2), i % (ROT / 2), pos[blockIdx.y], i < ROT / 2 ? b0 : b1);
}
static const float2* turns(bool sp) { return Rope + (sp ? TW * (ROT / 2) : 0); }
static void place(const Case& c) {   // (the stream's: a window's positions)
    int p[TW];
    for (int t = 0; t < TW; ++t) p[t] = c.p0 + t;
    CK(cudaMemcpyAsync(Pos, p, sizeof p, cudaMemcpyHostToDevice, S0));
    k_ropes<<<dim3(1, TW), RP_N * ROT / 2, 0, S0>>>(Rope, Pos, 1e4f, 1e7f);
    int n[TW];
    for (int t = 0; t < TW; ++t) n[t] = (c.p0 + t) / KPOOL > TOPPOOL ? TOPPOOL * KPOOL + (c.p0 + t) % KPOOL + 1 : -1;
    CK(cudaMemcpyAsync(Nsel, n, sizeof n, cudaMemcpyHostToDevice, S0));
}
static void old_a(const Lay& l, const Case& c, const Buf& B, __half* cache, bool ref) {
    const int H = c.sp ? 16 : 32, T = c.T;
    const float base = c.sp ? 1e7f : 1e4f;
    MvB b;
    b.add(l.router, Xg + (size_t) (c.p0 % 8) * N, N, B.glog, NE), b.add(l.qa, Xn + (size_t) (c.p0 % 8) * N, N, B.qr, QLR), b.add(l.kva, Xn + (size_t) (c.p0 % 8) * N, N, B.kvr, KROW), b.add(l.gate, Xn + (size_t) (c.p0 % 8) * N, N, B.gt, H * HD);
    if (c.sp) b.add(l.ik, Xn + (size_t) (c.p0 % 8) * N, N, B.ik, IXD);
    if (c.pick) b.add(l.iwp, Xn + (size_t) (c.p0 % 8) * N, N, B.iw, IXH);
    mv(b, T, ref);
    k_mla_prep<<<dim3(T, c.sp ? 3 : 2), 256, 0, S0>>>(B.qr, l.qn, B.kvr, l.cn, cache, c.sp ? 0 : RING, B.ik, l.ikn, Pos, base);
    b.add(l.qb, B.qr, QLR, B.q, H * HD);
    if (c.pick) b.add(l.iqb, B.qr, QLR, B.iq, IXH * IXD);
    mv(b, T, ref);
    b.add(l.kb, B.q, H * HD, B.qa, H * KVL, 0, KVL, HD), mv(b, T, ref);
}
static void old_b(const Lay& l, const Case& c, const Buf& B, __half* cache) {
    const int H = c.sp ? 16 : 32, T = c.T, most = c.sp ? std::min(c.p0 + T, MAXSEL) : std::min(c.p0 + T, SWA), subs = (most + MSUB - 1) / MSUB, nr = std::max(1, std::min(subs, 224 * MHG / (H * T))), per = (subs + nr - 1) / nr;
    k_mla_part<<<dim3(nr, H / MHG, T), 256, 0, S0>>>(B.qa, B.q, c.sp ? 1e7f : 1e4f, cache, Pos, c.sp ? 0 : 1, c.pick ? Sel : nullptr, c.pick ? Nsel : nullptr, H, per, -1, B.opart, B.ml);
    k_mla_comb<<<dim3(H, T, 4), 128, 0, S0>>>(B.opart, B.ml, l.sink, nr, B.oc, H);
}
static void old_c(const Lay& l, const Case& c, const Buf& B, bool ref) {
    const int H = c.sp ? 16 : 32, T = c.T;
    MvB b;
    b.add(l.vb, B.oc, H * KVL, B.ao, H * HD, 0, HD, KVL, B.gt), mv(b, T, ref);
    b.add(l.o, B.ao, H * HD, B.out, N), mv(b, T, ref);
}
static void new_a(Chain& ch, Lay l, const Case& c, const Buf& B, __half* cache) {
    l.cache = cache;
    ch.first(l, c.sp, c.sp ? 16 : 32, turns(c.sp), Xn + (size_t) (c.p0 % 8) * N, Xg + (size_t) (c.p0 % 8) * N, B.glog, B.ik, c.pick ? B.iw : nullptr, B.iq, B.qa, Pos, c.T, S0);
}
static void new_b(Chain& ch, Lay l, const Case& c, const Buf& B, __half* cache) {
    l.cache = cache;
    ch.scores(l, c.sp, c.sp ? 16 : 32, turns(c.sp), B.qa, Pos, c.pick ? Sel : nullptr, c.pick ? Nsel : nullptr, B.oc, c.T, S0);
}
static void new_c(Chain& ch, const Lay& l, const Case& c, const Buf& B, const float* oc) { ch.last(l, c.sp, c.sp ? 16 : 32, oc, B.out, c.T, S0); }
static void sync(Chain& ch) { CK(cudaStreamSynchronize(S0)), CK(cudaStreamSynchronize(ch.g)); }
// ---------------------------------------------------------------- checks
__global__ void k_rq(const float* qs, const int* pos, float base, int H, float* o) {   // the rotated part of every head's query as the kernels see it. Grid (H, T) x 32
    const int l = threadIdx.x;
    const size_t at = (size_t) blockIdx.y * H + blockIdx.x;
    float2 v = *(const float2*) &qs[at * HD + NOPE + 2 * l];
    rope_pair(v.x, v.y, rope_at(pos[blockIdx.y], l), l, base);
    o[at * ROT + 2 * l] = v.x, o[at * ROT + 2 * l + 1] = v.y;
}
static int wrong = 0;
static void same(const char* what, const Case& c, const void* a, const void* b, size_t bytes) {
    const auto x = down((const uint8_t*) a, bytes), y = down((const uint8_t*) b, bytes);
    size_t d = 0, first = 0;
    for (size_t i = 0; i < bytes / 2; ++i) if (std::memcmp(&x[2 * i], &y[2 * i], 2)) { if (!d++) first = i; }
    if (!d) return;
    ++wrong;
    const float *u = (const float*) x.data(), *v = (const float*) y.data();
    std::printf("  %s, %d tokens at %d%s: %s differs in %zu of %zu halves, the first one %zu (%.7g %.7g)\n", c.sp ? "sparse" : "window", c.T, c.p0, c.pick ? " (chosen)" : "", what, d, bytes / 2, first, u[first / 2], v[first / 2]);
}
static float h2(uint16_t h) {
    const int s = h >> 15, e = h >> 10 & 31, m = h & 1023;
    const float v = e ? std::ldexp(1.f + m / 1024.f, e - 15) : std::ldexp(m / 1024.f, -14);
    return s ? -v : v;
}
// the outputs in double precision from the kernels' own inputs (qa, q and the rows)
static std::vector<double> truth(const Lay& l, const Case& c, const Buf& B, const __half* cache, float* rq) {
    const int H = c.sp ? 16 : 32, T = c.T;
    k_rq<<<dim3(H, T), 32, 0, S0>>>(B.q, Pos, c.sp ? 1e7f : 1e4f, H, rq);
    const auto qa = down(B.qa, (size_t) T * H * KVL), r = down(rq, (size_t) T * H * ROT), sink = down(l.sink, H);
    const auto raw = down((const uint16_t*) cache, (size_t) (c.sp ? ROWS : RING) * KROW);
    std::vector<float> R(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) R[i] = h2(raw[i]);
    const auto sel = down(Sel, TW * TOPPOOL);
    std::vector<double> o((size_t) T * H * KVL);
    std::vector<std::thread> th;
    for (int w = 0; w < 3; ++w) th.emplace_back([&, w] {
        for (int i = w; i < T * H; i += 3) {
            const int t = i / H, p = c.p0 + t;
            std::vector<int> at;
            if (!c.sp) for (int j = std::max(0, p - SWA + 1); j <= p; ++j) at.push_back(j % RING);
            else if (p / KPOOL <= TOPPOOL) for (int j = 0; j <= p; ++j) at.push_back(j);
            else {
                for (int g = 0; g < TOPPOOL; ++g) for (int k = 0; k < 4; ++k) at.push_back(sel[(size_t) t * TOPPOOL + g] * 4 + k);
                for (int j = p / 4 * 4; j <= p; ++j) at.push_back(j);
            }
            std::vector<double> s(at.size());
            double m = sink[i % H];
            for (size_t j = 0; j < at.size(); ++j) {
                const float* k = &R[(size_t) at[j] * KROW];
                double a = 0;
                for (int d = 0; d < KVL; ++d) a += (double) qa[(size_t) i * KVL + d] * k[d];
                for (int d = 0; d < ROT; ++d) a += (double) r[(size_t) i * ROT + d] * k[KVL + d];
                s[j] = a / 16, m = std::max(m, s[j]);
            }
            double den = std::exp(sink[i % H] - m);
            for (size_t j = 0; j < at.size(); ++j) {
                const double e = std::exp(s[j] - m);
                den += e;
                const float* k = &R[(size_t) at[j] * KROW];
                for (int d = 0; d < KVL; ++d) o[(size_t) i * KVL + d] += e * k[d];
            }
            for (int d = 0; d < KVL; ++d) o[(size_t) i * KVL + d] /= den;
        }
    });
    for (auto& t : th) t.join();
    return o;
}
static double err(const std::vector<double>& t, const float* oc, double* worst) {   // of all heads: the mean and the largest |o - truth| / |truth|
    const auto o = down(oc, t.size());
    double sum = 0;
    *worst = 0;
    for (size_t i = 0; i < t.size(); i += KVL) {
        double a = 0, b = 0;
        for (int d = 0; d < KVL; ++d) a += (o[i + d] - t[i + d]) * (o[i + d] - t[i + d]), b += t[i + d] * t[i + d];
        const double e = std::sqrt(a / (b + 1e-20));
        sum += e, *worst = !(e <= *worst) ? e : *worst;
    }
    return sum / (t.size() / KVL);
}
static double rms(const std::vector<float>& v) { double a = 0; for (float x : v) a += (double) x * x; return std::sqrt(a / v.size()); }
int main(int argc, char** argv) {
    bool check = false, chain = false, time = false, back = false;
    int reps = 200, bnd = 0, every = 50;
    int sm = 0;
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    Chain ch;
    ch.b1 = sm, ch.bg = sm, ch.wb = 2, ch.b3 = sm, ch.b3v = sm, ch.warps = 6 * sm;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto num = [&](const char* n, int& v) { const std::string k = std::string(n) + "="; if (s.rfind(k, 0) == 0) v = std::atoi(s.c_str() + k.size()); };
        check |= s == "check", chain |= s == "chain", time |= s == "time", back |= s == "back";
        num("b1", ch.b1), num("bg", ch.bg), num("wb", ch.wb), num("b3", ch.b3), num("b3v", ch.b3v), num("warps", ch.warps), num("side", ch.side), num("gk", ch.gk), ch.flush |= s == "flush", num("n", reps), num("every", every), num("sm", bnd);
    }
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "trace") ch.after = [&](const char* n) { const auto e = cudaStreamSynchronize(S0), f = cudaStreamSynchronize(ch.g); std::printf("%s: %s %s", n, cudaGetErrorString(e), cudaGetErrorString(f)); if (e || f) std::printf("\n"), std::fflush(stdout), std::_Exit(1);
#ifdef HY41_STUCK
        unsigned g[16]; CK(cudaMemcpyFromSymbol(g, g_stuck, sizeof g)); std::printf(", waited in vain:"); for (int k = 0; k < 6; ++k) std::printf(" %u", g[k]);
#endif
        std::printf("\n"), std::fflush(stdout); };
    std::printf("%d SMs; blocks: first %d, gate %d%s, second %d warps in blocks of %d, last %d (v_b %d)\n", sm, ch.b1, ch.bg, ch.side ? " beside it" : " before it", ch.warps, ch.wb, ch.b3, ch.b3v);
    CK(cudaStreamCreate(&S0));
    ch.init([](size_t n) { return (void*) dev<uint8_t>(n); });
    Lay L[2] = {layer(false), layer(true)};
    for (float** x : {&Xn, &Xg}) { std::vector<float> v = normal((size_t) 16 * N); std::copy(v.begin(), v.begin() + 8 * N, v.begin() + 8 * N), *x = up(v); }
    Pos = dev<int>(TW), Nsel = dev<int>(TW), Sel = dev<int>(TW * TOPPOOL), Rope = dev<float2>(RP_N * TW * ROT / 2);
    const Buf A = buffers(), B = buffers();
    float* rq = dev<float>(4 * 32 * ROT);
    __half* cache[2][2];
    for (int k = 0; k < 2; ++k) {
        const int rows = k ? ROWS : RING;
        std::vector<float> v = normal((size_t) rows * KROW, 1.f);
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {   // to FP16, toward zero
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            const int e = (int) (u >> 23 & 255) - 112;
            h[i] = (uint16_t) ((u >> 16 & 0x8000) | (e <= 0 ? 0 : (e << 10 | (u >> 13 & 1023))));
        }
        cache[k][0] = (__half*) up(h), cache[k][1] = (__half*) up(h);
    }
    // scores of a sensible size: q and q K_b to a root mean square of 1 and `hot`
    auto calib = [&](float hot) {
        for (int k = 0; k < 2; ++k) {
            const Case c{k == 1, false, 600, 4};
            const int H = k ? 16 : 32;
            for (int i = 0; i < 2; ++i) {
                place(c), old_a(L[k], c, A, cache[k][0], true);
                CK(cudaStreamSynchronize(S0));
                if (!i) {
                    const int e = (int) std::lround(-std::log2(rms(down(A.q, (size_t) 4 * H * HD))));
                    auto sc = down(L[k].qb.sc, (size_t) (L[k].qb.rows / 128) * (L[k].qb.cols / 128));
                    for (auto& v : sc) v += e * 128;
                    L[k].qb.sc = up(sc);
                } else {
                    const float f = hot / (float) rms(down(A.qa, (size_t) 4 * H * KVL));
                    auto rs = down(L[k].kb.rs, L[k].kb.rows);
                    for (auto& v : rs) v *= f;
                    L[k].kb.rs = up(rs);
                }
            }
            CK(cudaMemcpy(cache[k][1], cache[k][0], (size_t) (k ? ROWS : RING) * KROW * 2, cudaMemcpyDeviceToDevice));
        }
    };
    calib(2.f);
    auto choose = [&](int p) {   // groups before p's own, at random, in order
        const int vis = p / KPOOL;
        std::vector<int> s(TW * TOPPOOL);
        for (int t = 0; t < TW; ++t) {
            int left = TOPPOOL, n = 0;
            for (int g = 0; g < vis && left; ++g) if ((int) (rnd() % (vis - g)) < left) s[(size_t) t * TOPPOOL + n++] = g, --left;
        }
        CK(cudaMemcpy(Sel, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
    };
    choose(9000);
    std::vector<Case> cs;
    for (int T = 1; T <= FT; ++T) {
        for (int p : {0, 5, 510, 1023, 5001}) cs.push_back({false, false, p, T});
        for (int p : {1, 6, 699, 2040}) cs.push_back({true, false, p, T});
        for (int p : {9000, 9002, 12001}) cs.push_back({true, true, p, T});
    }
    if (check) for (float hot : {2.f, 40.f}) {
        if (hot != 2.f) calib(hot);
        std::printf("scores of deviation %.1f\n", hot * 1.41);
        double em[2] = {}, ew[2] = {};
        int n = 0;
        for (const Case& c : cs) {
            const Lay& l = L[c.sp];
            const int H = c.sp ? 16 : 32, T = c.T;
            place(c);
            old_a(l, c, A, cache[c.sp][0], true), old_b(l, c, A, cache[c.sp][0]), old_c(l, c, A, true);
            CK(cudaStreamSynchronize(S0));
            new_a(ch, l, c, B, cache[c.sp][1]), sync(ch);
            same("the router's guess", c, A.glog, B.glog, T * NE * 4), same("kv_a", c, A.kvr, ch.kvr, T * KROW * 4), same("the gate", c, A.gt, ch.gt[ch.turn], (size_t) T * H * HD * 4);
            same("q", c, A.q, ch.q, (size_t) T * H * HD * 4), same("q K_b", c, A.qa, B.qa, (size_t) T * H * KVL * 4), same("the cache", c, cache[c.sp][0], cache[c.sp][1], (size_t) (c.sp ? ROWS : RING) * KROW * 2);
            if (c.sp) same("the indexer's key", c, A.ik, B.ik, T * IXD * 4);
            if (c.pick) same("the indexer's heads", c, A.iw, B.iw, T * IXH * 4), same("the indexer's query", c, A.iq, B.iq, T * IXH * IXD * 4);
            const auto t = truth(l, c, A, cache[c.sp][0], rq);
            new_b(ch, l, c, B, cache[c.sp][1]), sync(ch);
            double w[2], e[2] = {err(t, A.oc, &w[0]), err(t, B.oc, &w[1])};
            for (int k = 0; k < 2; ++k) em[k] += e[k], ew[k] = std::max(ew[k], w[k]);
            ++n;
            if (!(e[1] < 3e-6)) ++wrong, std::printf("  %s, %d tokens at %d%s: sums off by %.2g (before %.2g), worst head %.2g (%.2g)\n", c.sp ? "sparse" : "window", T, c.p0, c.pick ? " (chosen)" : "", e[1], e[0], w[1], w[0]);
            new_c(ch, l, c, B, A.oc), sync(ch);
            same("the output", c, A.out, B.out, T * N * 4);
            const auto z = down((const unsigned*) ch.q, (size_t) FT * 32 * HD);
            for (unsigned v : z) if (v != NONE) { ++wrong, std::printf("  q not put back\n"); break; }
        }
        std::printf("%d windows; the sums' error against double precision: before %.2g (worst head %.2g), now %.2g (%.2g)\n", n, em[0] / n, ew[0], em[1] / n, ew[1]), std::fflush(stdout);
        if (hot != 2.f) calib(2.f);
    }
    if (chain) {
        std::vector<float*> want;
        for (const Case& c : cs) place(c), new_a(ch, L[c.sp], c, B, cache[c.sp][1]), sync(ch), new_b(ch, L[c.sp], c, B, cache[c.sp][1]), new_c(ch, L[c.sp], c, B, B.oc), sync(ch);
        for (const Case& c : cs) {
            place(c), new_a(ch, L[c.sp], c, B, cache[c.sp][1]), sync(ch), new_b(ch, L[c.sp], c, B, cache[c.sp][1]), new_c(ch, L[c.sp], c, B, B.oc), sync(ch);
            want.push_back(dev<float>(FT * N));
            CK(cudaMemcpy(want.back(), B.out, c.T * N * 4, cudaMemcpyDeviceToDevice));
        }
        unsigned* bad = dev<unsigned>(1);
        const double t0 = now();
        long done = 0;
        for (int i = 0; i < reps * 10; ++i, ++done) {
            const size_t k = rnd() % cs.size();
            const Case& c = cs[k];
            place(c), new_a(ch, L[c.sp], c, B, cache[c.sp][1]), new_b(ch, L[c.sp], c, B, cache[c.sp][1]), new_c(ch, L[c.sp], c, B, B.oc);
            k_diff<<<12, 256, 0, S0>>>((const unsigned*) want[k], (const unsigned*) B.out, c.T * N, bad);
            if (i % every == every - 1) CK(cudaStreamSynchronize(S0));
        }
        sync(ch);
        const unsigned b = down(bad, 1)[0];
        wrong += b != 0;
        std::printf("%ld windows one behind the other in %.1f s: %u numbers differ\n", done, now() - t0, b), std::fflush(stdout);
    }
#ifdef HY41_BACK_VAR
    if (back) for (int copies = 0; copies < 2; ++copies) for (int r : {0, 100, 200, 300, 500, 800, 1500, 3000}) {   // the pause between two looks, without and with copies from RAM beside
        rest(r), CK(cudaDeviceSynchronize());
        std::printf("%s, a rest of %4d:", copies ? "copies beside" : "alone        ", r);
        for (int k = 0; k < 2; ++k) for (int T : {1, 2, 4}) {
            const Case c{k == 1, k == 1, k ? 9000 : 5001, T};
            place(c), sync(ch);
            auto go = [&](int n) { for (int j = 0; j < n; ++j) new_a(ch, L[k], c, B, cache[k][1]), new_b(ch, L[k], c, B, cache[k][1]), new_c(ch, L[k], c, B, B.oc); sync(ch); };
            go(20);
            Copies C;
            if (copies) C.start(0);
            const double t0 = now();
            for (int i = 0; i < reps / 20; ++i) go(20);
            const double t = (now() - t0) * 1e6 / (reps / 20 * 20), us = copies ? C.stop() : 0;
            std::printf("  %s %d: %.1f", k ? "sparse" : "window", T, t);
            if (copies) std::printf(" (%.0f a copy)", us);
        }
        std::printf("\n"), std::fflush(stdout);
    }
#endif
    if (time) {
        cudaEvent_t ev[4];
        for (auto& e : ev) CK(cudaEventCreate(&e));
        for (int k = 0; k < 2; ++k) for (int T = 1; T <= FT; ++T) {
            const Case c{k == 1, k == 1, k ? 9000 : 5001, T};
            const Lay& l = L[k];
            double t[2] = {};
            place(c);
            for (int i = 0; i < reps / 20 + 1; ++i) for (int m = 0; m < 2; ++m) {
                sync(ch);
                const double t0 = now();
                for (int j = 0; j < 20; ++j) {
                    if (m) new_a(ch, l, c, B, cache[k][1]), new_b(ch, l, c, B, cache[k][1]), new_c(ch, l, c, B, B.oc);
                    else old_a(l, c, A, cache[k][0], false), old_b(l, c, A, cache[k][0]), old_c(l, c, A, false);
                    if (j % every == every - 1) sync(ch);
                }
                sync(ch);
                if (i) t[m] += now() - t0;
            }
            double p[3] = {};
            for (int j = 0; j < 20; ++j) {
                CK(cudaEventRecord(ev[0], S0)), new_a(ch, l, c, B, cache[k][1]), CK(cudaEventRecord(ev[1], S0)), new_b(ch, l, c, B, cache[k][1]), CK(cudaEventRecord(ev[2], S0)), new_c(ch, l, c, B, B.oc), CK(cudaEventRecord(ev[3], S0));
                sync(ch);
                for (int q = 0; q < 3; ++q) { float ms; CK(cudaEventElapsedTime(&ms, ev[q], ev[q + 1])), p[q] += ms * 50; }
            }
            const double u = 1e6 / (reps / 20 * 20);
            std::printf("%s, %d tokens: before %6.1f us, now %6.1f us (%.0f + %.0f + %.0f)\n", k ? "sparse" : "window", T, t[0] * u, t[1] * u, p[0], p[1], p[2]), std::fflush(stdout);
        }
    }
    std::printf("%d wrong\n", wrong);
    return wrong != 0;
}
