// mb_lc.cu (29 Dec 2026): the kernels with less code (m5n_wr4.cuh: k_gdp_step<T, true>, k_exp_up6, k_exp_dnc7) against the ones they replace, each in a loop of itself (its code warm): the bits and what the loops cost. mb_lc [T,..]
#include "bench_race.cuh"
#include <unistd.h>
static double ms(const std::function<void()>& f, int reps = 12) {   // short bursts with rests: the card stays at its full clock, as in the engine
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(2000); f(); CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(1000 * m / reps); }
    std::sort(t.begin(), t.end()); return t[7];
}
struct V { const char* name; std::function<void()> f; };
static void cmp(const char* what, const std::vector<Out>& outs, const std::vector<V>& vs) {
    std::vector<std::vector<uint8_t>> ref; printf("%-22s", what);
    for (const V& v : vs) {
        for (const Out& o : outs) CK(cudaMemset(o.p, 0x55, o.n));
        v.f(); CK(cudaDeviceSynchronize()); size_t bad = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            std::vector<uint8_t> h(outs[i].n); CK(cudaMemcpy(h.data(), outs[i].p, outs[i].n, cudaMemcpyDeviceToHost));
            if (&v == &vs[0]) ref.push_back(h); else for (size_t k = 0; k < h.size(); k += 4) bad += memcmp(&h[k], &ref[i][k], 4) != 0;
        }
        printf(" | %s %.1f%s", v.name, ms(v.f), &v == &vs[0] ? "" : bad ? (" " + std::to_string(bad) + " WORDS DIFFER").c_str() : " same");
    }
    printf("\n"); fflush(stdout);
}
template <int T> static void gdp(std::mt19937& g) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (auto& x : v) x = nd(g) * s; return put(v); };
    const auto room = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    const size_t NS = (size_t) GHC * GV * GK, NCV = (size_t) GCH_C * 3;
    std::vector<float> a(GHC); for (auto& x : a) x = -0.02f - 0.01f * (float) (g() % 8);
    std::vector<int8_t> q((size_t) N * GZ_C); for (auto& v : q) v = (int8_t) g();
    std::vector<uint16_t> qs(q.size() / 32); for (auto& v : qs) v = (uint16_t) (0x1400 + g() % 0x0c00);
    const int8_t* Q = put(q); const uint16_t* Qs = put(qs); const float *S0 = rnd(NS, .3f), *c0 = rnd(NCV, 1.f), *gy = rnd(4 * GROWS_C, 1.f), *w = rnd(4 * GCH_C, .5f), *dtb = rnd(GHC, 1.f), *A = put(a), *nw = rnd(GZ_C, 1.f);
    float *S = room(NS), *cst = room(NCV), *cn = room(NCV), *go = room(4 * GZ_C), *cs = room(4 * NCV), *ss = room(4 * NS), *y = room(4 * N);
    const auto re = [&] { CK(cudaMemcpyAsync(S, S0, NS * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpyAsync(cst, c0, NCV * 4, cudaMemcpyDeviceToDevice)); };
    const std::vector<Out> outs{{S, NS * 4}, {cn, NCV * 4}, {go, (size_t) 4 * T * GZ_C}, {ss, 4 * NS * (T - 1)}, {cs, 4 * NCV * (T - 1)}};
    char w1[32]; sprintf(w1, "recurrence T%d", T);
    cmp(w1, outs, {{"copies + k_gdp_step", [&] { re(); k_gdp_step<T><<<dim3(GHC, 4), 256>>>(S, gy, w, cst, cn, dtb, A, go, cs, ss); }},
                   {"loops", [&] { re(); k_gdp_step<T, true><<<dim3(GHC, 4), 256>>>(S, gy, w, cst, cn, dtb, A, go, cs, ss); }}, {"copies alone", [&] { re(); }}});
}
template <int W> static void exps(std::mt19937& g) {
    const int ne = 48, np = W * TK; const auto h = experts(g, ne); const uint8_t* pool = put(h);
    const Picks pk = picks(g, W, ne); std::vector<int> z(np, 0);
    const int *sel = put(pk.sel), *dl = put(pk.sel), *dm = put(z);   // (the slot of expert e: e)
    std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> l((size_t) W * LAT); for (auto& x : l) x = nd(g); std::vector<float> ws(np); for (auto& x : ws) x = .1f + .001f * (g() % 100);
    const float *lat = put(l), *wsel = put(ws); float *eh, *ey; CK(cudaMalloc(&eh, (size_t) 4 * np * FEC)); CK(cudaMalloc(&ey, (size_t) 4 * np * LAT));
    ExpArg a; a.sel = sel, a.dslot = dl, a.dmiss = dm, a.pool = pool, a.np = np;
    char w[48]; sprintf(w, "UP window %d, %d experts", W, pk.nu); const dim3 gu(FEC / 128, np), gd(LAT / 256, np);
    cmp(w, {{eh, (size_t) 4 * np * FEC}}, {{"up5_M 2 1", [&] { k_exp_up5_M<128, 2, 1, false><<<gu, 128>>>(sel, dl, dm, np, pool, lat, eh); }}, {"up6 2 1", [&] { k_exp_up6<2, 1, false><<<gu, 128>>>(a, lat, eh); }},
        {"L 2 1", [&] { k_exp_up6<2, 1, true><<<gu, 128>>>(a, lat, eh); }}, {"L 4 2", [&] { k_exp_up6<4, 2, true><<<gu, 128>>>(a, lat, eh); }}, {"L 2 2", [&] { k_exp_up6<2, 2, true><<<gu, 128>>>(a, lat, eh); }}, {"L 4 4", [&] { k_exp_up6<4, 4, true><<<gu, 128>>>(a, lat, eh); }}});
    sprintf(w, "DOWN window %d", W);
    cmp(w, {{ey, (size_t) 4 * np * LAT}}, {{"dnc6_M", [&] { k_exp_dnc6_M<1><<<gd, 1024>>>(sel, dl, dm, np, pool, eh, wsel, ey); }}, {"dnc7", [&] { k_exp_dnc7<<<gd, 1024>>>(a, eh, wsel, ey); }}});
    // the host's tiles: n experts of their own, their halves in VRAM or (DOWN) in page-locked RAM, one or two picks each
    uint8_t* ram; CK(cudaHostAlloc(&ram, h.size(), 0)); memcpy(ram, h.data(), h.size()); uint8_t* ramd; CK(cudaHostGetDevicePointer((void**) &ramd, ram, 0));
    for (int n : {1, 2, 4}) for (int two = 0; two < 2; ++two) {
        if (n * (two + 1) > np) continue;
        std::vector<const uint8_t*> bv(n), bd(n); std::vector<int> rows(np); std::vector<PfTile> t(n);
        for (int u = 0; u < n; ++u) bv[u] = pool + (size_t) (7 + 5 * u) * HALF_EXP, bd[u] = ramd + (size_t) (7 + 5 * u) * HALF_EXP, t[u] = PfTile{u, u * (1 + two), 1 + two, 0};
        for (int i = 0; i < np; ++i) rows[i] = two ? (i & 1 ? (i / 2 + TK) % np : i / 2) : i;
        const uint8_t *const *Bv = put(bv), *const *Bd = put(bd); const int* R = put(rows); const PfTile* tl = put(t);
        ExpArg av; av.E = PfExp{Bv, nullptr, R}, av.tiles = tl; ExpArg ad = av; ad.E.base = Bd;
        sprintf(w, "%d tiles of %d: UP", n, 1 + two);
        cmp(w, {{eh, (size_t) 4 * np * FEC}}, {{"up5_W", [&] { if (two) k_exp_up5_W<2><<<dim3(n, FEC / 128), 128>>>(av.E, tl, lat, eh); else k_exp_up5_W<1><<<dim3(n, FEC / 128), 128>>>(av.E, tl, lat, eh); }},
            {"up6 2 1", [&] { k_exp_up6<2, 1, false><<<dim3(FEC / 128, n), 128>>>(av, lat, eh); }}, {"L 2 1", [&] { k_exp_up6<2, 1, true><<<dim3(FEC / 128, n), 128>>>(av, lat, eh); }}, {"L 4 2", [&] { k_exp_up6<4, 2, true><<<dim3(FEC / 128, n), 128>>>(av, lat, eh); }}});
        k_exp_up5_M<128, 2, 1, false><<<gu, 128>>>(sel, dl, dm, np, pool, lat, eh);
        for (int r = 0; r < 2; ++r) {
            const ExpArg& e = r ? ad : av; sprintf(w, "%d tiles of %d: DOWN %s", n, 1 + two, r ? "RAM" : "VRAM");
            cmp(w, {{ey, (size_t) 4 * np * LAT}}, {{"dnc5_W", [&] { if (two) k_exp_dnc5_W<2><<<dim3(n, LAT / 128), 256>>>(e.E, tl, eh, wsel, ey); else k_exp_dnc5_W<1><<<dim3(n, LAT / 128), 256>>>(e.E, tl, eh, wsel, ey); }},
                {"dnc7", [&] { if (two) k_exp_dnc5_W<2><<<dim3(n, LAT / 128), 256>>>(e.E, tl, eh, wsel, ey); else k_exp_dnc7<<<dim3(LAT / 256, n), 1024>>>(e, eh, wsel, ey); }}});
        }
    }
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1,3"; std::mt19937 g(7);
#define GO(T) if (ts.find(#T) != std::string::npos) { gdp<T>(g); exps<T>(g); }
    GO(1) GO(2) GO(3) GO(4)
}
