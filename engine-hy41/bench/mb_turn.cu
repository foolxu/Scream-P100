// mb_turn: what lies between a layer's attention and the experts (join, router, picks, their list, the shared expert's gate and up) and between the experts and the
// next layer (their sum, up, the shared expert's down, join): the engine's launches one after the other up to 30 Dec 2026 against hy41_turn.cuh's two, with random
// weights in the model's shapes: the same bits, windows without a pause and a host that answers late (a race would show), and the time a layer needs around the
// host's work.
//   mb_turn [check] [chain] [time] [hold=] [late=US] [n=]
// One card plays both: its words to the other card come back to itself
#include <atomic>
#include "mb_util.cuh"
struct Lay { Mat router, rdown, rup, sg, su, sd; float* bias; HcW hcf, hca; float *fn, *an, *ao, *fo; };
static float* U(size_t n, float s = 1.f, float m = 0.f) { return up(normal(n, s, m)); }
static HcW hc() { return HcW{U((size_t) 2 * HC * DR, 0.01f), U(2, 0.1f, 1.f), U(2 * HC, 0.5f)}; }
static Lay layer() {
    Lay l;
    l.router = mat(NE, N, false), l.rdown = mat(LAT, N, false), l.rup = mat(N, LAT, false), l.sg = mat(FEC, N, false), l.su = mat(FEC, N, false), l.sd = mat(N, FEC, false);
    l.bias = U(NE, 0.05f), l.hcf = hc(), l.hca = hc(), l.fn = U(N, 0.3f, 1.f), l.an = U(N, 0.3f, 1.f), l.ao = U(N, 0.1f, 0.5f), l.fo = U(N, 0.1f, 0.5f);
    return l;
}
template <class T> static T* pin(size_t n) { T* p; CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped)); std::memset(p, 0, n * sizeof(T)); return p; }
struct Set {
    float *R, *post, *part, *xn, *xg, *logit, *lat, *moe, *dump, *gu, *hs, *shp;
    Route Q;
    ExpJobs J;
    Xch X;
    unsigned long long* meet;
    unsigned met = 0, xk = 0, *there, *back;
    Set() {
        R = dev<float>((size_t) FT * DR), post = dev<float>(FT * HC), part = dev<float>(FT * N), xn = dev<float>(FT * N), xg = dev<float>(FT * N), logit = dev<float>(FT * NE), lat = dev<float>(FT * LAT), moe = dev<float>(FT * LAT), dump = dev<float>(FT * N);
        gu = dev<float>(2 * FT * FEC), hs = dev<float>(FT * FEC), shp = dev<float>(FT * N), J = ExpJobs{dev<int>(1), dev<int>(TW * TK), dev<int>(TW * TK + 1), dev<int>(TW * TK)};
        Q.w = dev<float>(TW * TK), Q.sel = dev<int>(TW * TK), Q.x16 = dev<__half>(TW * LAT), Q.xs = dev<float>(TW), Q.hsel = pin<int>(TW * TK), Q.hw = pin<float>(TW * TK), Q.hlat = pin<float>(TW * LAT);
        X.send = dev<unsigned long long>((size_t) XR * XS), X.recv = X.send, meet = dev<unsigned long long>(TW * SPB * SPW), there = pin<unsigned>(TW), back = pin<unsigned>(1);
    }
};
static float *R0, *post0, *part0, *y, *hsum;
static int* tab;
static StepA step(Set& S, const Lay& l, bool end) {
    return end ? StepA{S.part, S.shp, S.X, ++S.xk, l.fo, S.R, S.post, l.hca, l.an, S.xn, l.hcf, l.fn, S.xg, S.meet, ++S.met, nullptr}
               : StepA{S.part, nullptr, S.X, ++S.xk, l.ao, S.R, S.post, l.hcf, l.fn, S.xn, l.hcf, nullptr, nullptr, S.meet, ++S.met, S.dump};
}
static void begin(Set& S, int T) {
    CK(cudaMemcpyAsync(S.R, R0, (size_t) T * DR * 4, cudaMemcpyDeviceToDevice, S0)), CK(cudaMemcpyAsync(S.post, post0, T * HC * 4, cudaMemcpyDeviceToDevice, S0)), CK(cudaMemcpyAsync(S.part, part0, T * N * 4, cudaMemcpyDeviceToDevice, S0));
}
static void turn_old(const Lay& l, Set& S, unsigned seq, int T, bool ref) {
    k_step<<<dim3(SPB, T), 256, 0, S0>>>(step(S, l, false));
    MvB b;
    b.add(l.router, S.xn, N, S.logit, NE), b.add(l.rdown, S.xn, N, S.lat, LAT), mv(b, T, ref);
    k_route<<<T, 512, 0, S0>>>(S.logit, l.bias, S.lat, tab, S.Q, S.there, seq);
    k_route_jobs<<<1, TW * TK, 0, S0>>>(S.Q.sel, T, S.J);
    b.add(l.sg, S.xn, N, S.gu, FEC), b.add(l.su, S.xn, N, S.gu + T * FEC, FEC), mv(b, T, ref);
}
static void end_old(const Lay& l, Set& S, unsigned seq, int T, bool ref) {
    MvB b;
    k_swiglu<<<dim3(FEC / 256, T), 256, 0, S0>>>(S.gu, S.gu + T * FEC, S.hs, FEC);
    b.add(l.sd, S.hs, FEC, S.shp, N), mv(b, T, ref);
    k_moe_sum<<<T, 512, 0, S0>>>(y, S.Q.sel, hsum, S.back, seq, S.moe);
    b.add(l.rup, S.moe, LAT, S.part, N), mv(b, T, ref);
    k_step<<<dim3(SPB, T), 256, 0, S0>>>(step(S, l, true));
}
static void turn_new(Turns& tn, const Lay& l, Set& S, unsigned seq, int T) { tn.turn(l, step(S, l, false), S.Q, S.J, tab, S.there, seq, S.gu, T, S0); }
static void end_new(Turns& tn, const Lay& l, Set& S, unsigned seq, int T) {
    StepA s = step(S, l, true);
    s.add = nullptr;
    tn.end(l, s, y, S.Q.sel, hsum, S.back, seq, S.gu, T, S0);
}
#ifdef HY41_WHO
static unsigned* g_said;
static void sync() {
    const cudaError_t e = cudaStreamSynchronize(S0);
    if (e) for (unsigned i = 0; i < std::min(60u, g_said[0]); ++i) std::printf("waits: line %u, block %u, thread %u, word %d\n", g_said[4 + 4 * i], g_said[5 + 4 * i], g_said[6 + 4 * i], (int) g_said[7 + 4 * i]);
    CK(e);
}
#else
static void sync() { CK(cudaStreamSynchronize(S0)); }
#endif
static int wrong = 0;
static void same(const char* what, int T, const void* a, const void* b, size_t bytes, bool host = false) {
    std::vector<uint32_t> x(bytes / 4), z(bytes / 4);
    if (host) std::memcpy(x.data(), a, bytes), std::memcpy(z.data(), b, bytes);
    else x = down((const uint32_t*) a, bytes / 4), z = down((const uint32_t*) b, bytes / 4);
    size_t d = 0, first = 0;
    for (size_t i = 0; i < x.size(); ++i) if (x[i] != z[i]) { if (!d++) first = i; }
    float u, v;
    if (d) ++wrong, std::memcpy(&u, &x[first], 4), std::memcpy(&v, &z[first], 4), std::printf("  %d tokens: %s differs in %zu of %zu words, the first %zu (%.7g %.7g)\n", T, what, d, x.size(), first, u, v);
}
static void rest(const char* what, const float* p, size_t n) {
    for (unsigned v : down((const unsigned*) p, n)) if (v != NONE) { ++wrong, std::printf("  %s not put back\n", what); return; }
}
// the host of a chain of windows: when window seq's picks are there, after `us` its answer
struct Host {
    std::vector<std::pair<int, int>> q;   // tokens, wait in us
    unsigned* there;
    unsigned* back;
    unsigned first;
    std::thread th;
    std::atomic<bool> stop{false};
    double pick = 0;    // when the last window's picks were there
    void run() {
        th = std::thread([this] {
            for (size_t i = 0; i < q.size() && !stop; ++i) {
                for (int t = 0; t < q[i].first; ++t) while ((int) (((volatile unsigned*) there)[t] - (first + (unsigned) i)) < 0 && !stop) {}
                const double t0 = pick = now();
                while (now() - t0 < q[i].second * 1e-6) {}
                std::atomic_thread_fence(std::memory_order_release);
                *(volatile unsigned*) back = first + (unsigned) i;
            }
        });
    }
};
int main(int argc, char** argv) {
    bool check = false, chain = false, time = false, trace = false, back = false;
    int reps = 200, sm = 0, late = 150, every = 20;
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    Turns tn;
    tn.hold = 2 * sm;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto num = [&](const char* n, int& v) { const std::string k = std::string(n) + "="; if (s.rfind(k, 0) == 0) v = std::atoi(s.c_str() + k.size()); };
        check |= s == "check", chain |= s == "chain", time |= s == "time", back |= s == "back", trace |= s == "trace";
        num("hold", tn.hold), num("n", reps), num("late", late), num("every", every);
    }
    if (trace) tn.after = [&](const char* n) { std::printf("%s: %s\n", n, cudaGetErrorString(cudaStreamSynchronize(S0))), std::fflush(stdout); };
    std::printf("%d SMs, blocks on the card %d\n", sm, tn.hold);
    CK(cudaStreamCreate(&S0));
#ifdef HY41_WHO
    g_said = pin<unsigned>(256);
    { unsigned* p = g_said; CK(cudaMemcpyToSymbol(g_who, &p, sizeof p)); }
#endif
    tn.init([](size_t n) { return (void*) dev<uint8_t>(n); });
    const Lay L[2] = {layer(), layer()};
    R0 = U((size_t) FT * DR), post0 = U(FT * HC, 0.2f, 0.8f), part0 = U(FT * N, 0.5f), y = U((size_t) FT * TK * LAT, 0.2f), hsum = pin<float>(FT * LAT), tab = pin<int>(NE);
    {
        const auto v = normal(FT * LAT, 0.3f);
        std::memcpy(hsum, v.data(), v.size() * 4);
        for (int e = 0; e < NE; ++e) tab[e] = rnd() % 4 ? (int) (rnd() % 700) : -1;
    }
    Set A, B;
    unsigned seq = 0;
    if (check) {
        for (int k = 0; k < 24; ++k) {
            const int T = 1 + k % FT;
            const Lay& l = L[k / FT & 1];
            if (k >= 12) for (int e = 0; e < NE; ++e) tab[e] = k & 8 ? (int) (rnd() % 700) : -1;   // (all there, none there)
            ++seq, *A.back = *B.back = seq;
            begin(A, T), begin(B, T), turn_old(l, A, seq, T, true), turn_new(tn, l, B, seq, T), sync();
            same("R behind the attention", T, A.R, B.R, (size_t) T * DR * 4), same("post", T, A.post, B.post, T * HC * 4), same("what is added", T, A.dump, B.dump, T * N * 4), same("the input", T, A.xn, tn.xn, T * N * 4);
            same("the picks", T, A.Q.sel, B.Q.sel, T * TK * 4), same("the weights", T, A.Q.w, B.Q.w, T * TK * 4), same("the latents", T, A.Q.x16, B.Q.x16, T * LAT * 2), same("their scale", T, A.Q.xs, B.Q.xs, T * 4);
            same("the host's picks", T, A.Q.hsel, B.Q.hsel, T * TK * 4, true), same("the host's weights", T, A.Q.hw, B.Q.hw, T * TK * 4, true), same("the host's latents", T, A.Q.hlat, B.Q.hlat, T * LAT * 4, true), same("the flags", T, A.there, B.there, T * 4, true);
            const int jobs = down(A.J.n, 1)[0], hits = down(A.J.first, jobs + 1)[jobs];
            same("the number of jobs", T, A.J.n, B.J.n, 4), same("the jobs' slots", T, A.J.slot, B.J.slot, jobs * 4), same("the jobs' places", T, A.J.first, B.J.first, jobs * 4 + 4), same("the jobs' picks", T, A.J.pick, B.J.pick, hits * 4);
            same("the shared expert's gate and up", T, A.gu, B.gu, 2 * T * FEC * 4);
            rest("logits", tn.logit, FT * NE), rest("latents", tn.lat, FT * LAT), rest("sums", tn.moe, FT * LAT);
            end_old(l, A, seq, T, true), end_new(tn, l, B, seq, T), sync();
            same("the experts' sum", T, A.moe, tn.moe, T * LAT * 4), same("R behind the experts", T, A.R, B.R, (size_t) T * DR * 4), same("post behind them", T, A.post, B.post, T * HC * 4), same("the next input", T, A.xn, B.xn, T * N * 4), same("the next guess's", T, A.xg, B.xg, T * N * 4);
            rest("up's results", tn.part, FT * N), rest("the input", tn.xn, FT * N);
        }
        std::printf("check: 24 layers, %d wrong\n", wrong), std::fflush(stdout);
    }
    if (chain) {
        struct Want { float *R, *xn, *xg; } want[2][FT];
        for (int e = 0; e < NE; ++e) tab[e] = rnd() % 4 ? (int) (rnd() % 700) : -1;
        for (int k = 0; k < 2; ++k) for (int T = 1; T <= FT; ++T) {
            ++seq, *A.back = seq, begin(A, T), turn_old(L[k], A, seq, T, true), end_old(L[k], A, seq, T, true), sync();
            Want& w = want[k][T - 1] = {dev<float>((size_t) FT * DR), dev<float>(FT * N), dev<float>(FT * N)};
            CK(cudaMemcpy(w.R, A.R, (size_t) T * DR * 4, cudaMemcpyDeviceToDevice)), CK(cudaMemcpy(w.xn, A.xn, T * N * 4, cudaMemcpyDeviceToDevice)), CK(cudaMemcpy(w.xg, A.xg, T * N * 4, cudaMemcpyDeviceToDevice));
        }
        unsigned* bad = dev<unsigned>(1);
        Host h;
        h.there = B.there, h.back = B.back, h.first = seq + 1;
        std::vector<int> ks;
        for (int i = 0; i < reps * 10; ++i) h.q.push_back({1 + (int) (rnd() % FT), rnd() % 3 ? 0 : (int) (rnd() % 120)}), ks.push_back(rnd() & 1);
        const double t0 = now();
        h.run();
        for (size_t i = 0; i < h.q.size(); ++i) {
            const int T = h.q[i].first, k = ks[i];
            const Want& w = want[k][T - 1];
            ++seq, begin(B, T), turn_new(tn, L[k], B, seq, T), end_new(tn, L[k], B, seq, T);
            k_diff<<<12, 256, 0, S0>>>((const unsigned*) w.R, (const unsigned*) B.R, T * DR, bad), k_diff<<<12, 256, 0, S0>>>((const unsigned*) w.xn, (const unsigned*) B.xn, T * N, bad), k_diff<<<12, 256, 0, S0>>>((const unsigned*) w.xg, (const unsigned*) B.xg, T * N, bad);
            if (i % every == size_t(every - 1)) sync();
            else cudaStreamQuery(S0);
        }
        sync(), h.th.join();
        const unsigned b = down(bad, 1)[0];
        wrong += b != 0;
        std::printf("chain: %zu layers one behind the other in %.1f s: %u numbers differ\n", h.q.size(), now() - t0, b), std::fflush(stdout);
    }
#ifdef HY41_BACK_VAR
    if (back) for (int copies = 0; copies < 2; ++copies) for (int r : {0, 100, 200, 300, 500, 800, 1500, 3000}) {
        rest(r), CK(cudaDeviceSynchronize());
        std::printf("%s, a rest of %4d:", copies ? "copies beside" : "alone        ", r);
        cudaEvent_t ev[3];
        for (auto& e : ev) CK(cudaEventCreate(&e));
        for (int T : {1, 2, 4}) {
            Copies C;
            if (copies) C.start(0);
            double a = 0, b = 0, w = 0;
            for (int i = -5; i < reps / 4; ++i) {
                ++seq, *B.back = seq;
                begin(B, T);
                CK(cudaEventRecord(ev[0], S0)), turn_new(tn, L[0], B, seq, T), CK(cudaEventRecord(ev[1], S0)), end_new(tn, L[0], B, seq, T), CK(cudaEventRecord(ev[2], S0)), sync();
                if (i >= 0) a += usec(ev[0], ev[1]), b += usec(ev[1], ev[2]);
            }
            for (int i = -5; i < reps / 4; ++i) {
                Host h;
                h.there = B.there, h.back = B.back, h.first = ++seq, h.q.push_back({T, late});
                begin(B, T), sync(), h.run();
                const double t0 = now();
                turn_new(tn, L[0], B, seq, T), end_new(tn, L[0], B, seq, T), sync();
                const double t1 = now();
                h.th.join();
                if (i >= 0) w += (t1 - t0) * 1e6 - late;
            }
            const double u = 1. / (reps / 4), us = copies ? C.stop() : 0;
            std::printf("  %d: picks %.1f, behind %.1f, around the host %.1f", T, a * u, b * u, w * u);
            if (copies) std::printf(" (%.0f a copy)", us);
        }
        std::printf("\n"), std::fflush(stdout);
    }
#endif
    if (time) {
        cudaEvent_t ev[4];
        for (auto& e : ev) CK(cudaEventCreate(&e));
        for (int e = 0; e < NE; ++e) tab[e] = rnd() % 4 ? (int) (rnd() % 700) : -1;
        for (int T = 1; T <= FT; ++T) {
            double a[2] = {}, b[2] = {}, w[2] = {}, p[2] = {};
            for (int i = -5; i < reps / 4; ++i) for (int m = 0; m < 2; ++m) {   // everything there already: the launches alone
                ++seq, *A.back = *B.back = seq;
                begin(m ? B : A, T);
                CK(cudaEventRecord(ev[0], S0));
                m ? turn_new(tn, L[0], B, seq, T) : turn_old(L[0], A, seq, T, false);
                CK(cudaEventRecord(ev[1], S0));
                m ? end_new(tn, L[0], B, seq, T) : end_old(L[0], A, seq, T, false);
                CK(cudaEventRecord(ev[2], S0)), sync();
                if (i >= 0) a[m] += usec(ev[0], ev[1]), b[m] += usec(ev[1], ev[2]);
            }
            for (int i = -5; i < reps / 4; ++i) for (int m = 0; m < 2; ++m) {   // the host answers `late` us behind the picks: the time around its work
                Set& S = m ? B : A;
                Host h;
                h.there = S.there, h.back = S.back, h.first = ++seq, h.q.push_back({T, late});
                begin(S, T), sync(), h.run();
                const double t0 = now();
                m ? turn_new(tn, L[0], B, seq, T) : turn_old(L[0], A, seq, T, false);
                m ? end_new(tn, L[0], B, seq, T) : end_old(L[0], A, seq, T, false);
                sync();
                const double t1 = now();
                h.th.join();
                if (i >= 0) w[m] += (t1 - t0) * 1e6 - late, p[m] += (h.pick - t0) * 1e6;
            }
            const double u = 1. / (reps / 4);
            std::printf("%d tokens: to the picks %.1f -> %.1f us, behind the experts %.1f -> %.1f us; around a host that takes %d us %.1f -> %.1f us (launch to picks %.1f -> %.1f)\n", T, a[0] * u, a[1] * u, b[0] * u, b[1] * u, late, w[0] * u, w[1] * u, p[0] * u, p[1] * u), std::fflush(stdout);
        }
    }
    std::printf("%d wrong\n", wrong);
    return wrong != 0;
}
