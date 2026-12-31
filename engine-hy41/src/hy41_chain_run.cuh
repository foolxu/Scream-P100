// hy41_chain_run.cuh (31 Dec 2026): the launches of hy41_chain.cuh and hy41_att.cuh (Chain) and of hy41_turn.cuh (Turns) for one card, shared by the engine and
// the benchmarks. Layer: the engine's (or anything with the same names: qa, kva, qb, gate, kb, vb, o, router, ik, iqb, iwp, qn, cn, ikn, sink, cache)
#pragma once
#include <functional>
#include <stdexcept>
#include "hy41_att.cuh"
#include "hy41_chain.cuh"
#include "hy41_turn.cuh"
struct Chain {
    float *qr = nullptr, *kvr, *ikr, *q, *ao, *gt[2], *part, *ms;   // qr .. gt: NONE at rest
    unsigned *there, tag = 0;
    cudaStream_t g = nullptr;          // the gate's
    cudaEvent_t go = nullptr, done = nullptr;
    int owe_ao = 0, owe_gt[2] = {}, turn = 0;   // words of ao and gt that the next launch has to put back
    // blocks: the first launch's in the chain, the gate's, warps a block of the second, the third's (with v_b's rows, all). A launch whose blocks wait for the
    // gate must leave room for the gate's on the card (b3 of 256 threads and up to 128 registers: half of it), or none of them ever goes on
    int b1 = 56, bg = 56, wb = 2, b3 = 56, b3v = 56, warps = AT_WARPS;   // (warps: the second launch's, all on the card together)
    int side = 1;                      // 0: the gate in the same stream, behind the first launch; 2: beside it, and the last launch waits for its end (tests)
    int gk = 1;                        // 1: the gate by k_att3's code (an SM keeps 128 KB of what a layer launches), 0: k_gate's
    bool flush = false;
    std::function<void(const char*)> after;   // (tests: behind each launch)
    static constexpr int HM = 32;
    void init(const std::function<void*(size_t)>& alloc) {
        auto f = [&](size_t n) {
            unsigned* p = (unsigned*) alloc(n * 4);
            k_none<<<64, 256>>>(p, n);
            return (float*) p;
        };
        qr = f((size_t) FT * QLR), kvr = f((size_t) FT * KROW), ikr = f((size_t) FT * IXD), q = f((size_t) FT * HM * HD), ao = f((size_t) FT * HM * HD), gt[0] = f((size_t) FT * HM * HD), gt[1] = f((size_t) FT * HM * HD);
        part = (float*) alloc((size_t) AT_WARPS * 2 * AQ * KVL * 4), ms = (float*) alloc((size_t) AT_WARPS * 2 * AQ * 2 * 4), there = (unsigned*) alloc((size_t) FT * HM / AQ * AT_RANGES * 4);
        cudaMemset(there, 0, (size_t) FT * HM / AQ * AT_RANGES * 4);
        cudaStreamCreate(&g), cudaEventCreateWithFlags(&go, cudaEventDisableTiming), cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        cudaDeviceSynchronize();
    }
    template <class Mat> static MvD of(const Mat& m, const float* x, int ldx, float* y, int ldy, int rg = 1 << 30, int xg = 0, const float* gate = nullptr) {
        return MvD{m.w, m.sc, m.rs, x, y, m.rows, m.cols, ldx, ldy, rg, xg, m.type, 0, gate, m.nrm};
    }
    template <class Layer> static bool fits(const Layer& l, bool sp) {   // the types these launches know
        auto p = [](const auto& m) { return m.type == W_P12; };
        auto e = [](const auto& m) { return m.type == W_E4M3; };
        return p(l.qa) && p(l.kva) && p(l.kb) && p(l.vb) && e(l.qb) && e(l.gate) && e(l.o) && (!l.router.rows || p(l.router)) && (!sp || (p(l.ik) && p(l.iqb) && p(l.iwp)));
    }
    static int tm(int T) { return T <= 2 ? T : 4; }
    // rope: the window's table for this kind of layer (k_start); xn: the streams as this sublayer reads them; xg -> glog: the router's guess (0: none); ik, iw, iq: the indexer's (iw 0: it does not choose)
    template <class Layer> void first(const Layer& l, bool sp, int H, const float2* rope, const float* xn, const float* xg, float* glog, float* ik, float* iw, float* iq, float* qa, const int* pos, int T, cudaStream_t s) {
        turn ^= 1;
        const MvD G = of(l.gate, xn, N, gt[turn], H * HD);
        auto gate = [&](cudaStream_t on) {
            if (gk) {   // (the last launch's code: nothing of its first part, and inputs that are there)
                Att3 a{};
                a.o = G;
                if (T == 1) k_att3<1><<<bg / 2, 256, 0, on>>>(a, T);
                else if (T == 2) k_att3<2><<<bg / 2, 256, 0, on>>>(a, T);
                else k_att3<4><<<bg / 2, 256, 0, on>>>(a, T);
            } else if (T == 1) k_gate<1, 128><<<bg, 128, 0, on>>>(G, T);
            else if (T == 2) k_gate<2, 128><<<bg, 128, 0, on>>>(G, T);
            else k_gate<4, 128><<<bg, 128, 0, on>>>(G, T);
        };
        if (side) cudaEventRecord(go, s);
        if (side && flush) cudaStreamQuery(s);   // (Windows: the other stream goes on only when the batch that holds the event has run, and the last launch would be in it)
        Att1 A{};
        int n = 0;
        auto add = [&](const MvD& d) { A.l[A.nl] = d, A.end[A.nl++] = n += (d.rows + 31) / 32; };
        add(of(l.qa, xn, N, qr, QLR));
        if (glog) add(of(l.guess, xg, N, glog, NE));
        add(of(l.kva, xn, N, kvr, KROW));
        if (sp) add(of(l.ik, xn, N, ikr, IXD));
        if (sp && iw) add(of(l.iwp, xn, N, iw, IXH));
        A.qb = of(l.qb, nullptr, 0, q, H * HD);
        if (sp && iw) A.iqb = of(l.iqb, nullptr, 0, iq, IXH * IXD);
        A.kb = of(l.kb, q, H * HD, qa, H * KVL, KVL, HD);
        A.qr = qr, A.qw = l.qn, A.kvr = kvr, A.kw = l.cn, A.cache = l.cache, A.ring = sp ? 0 : RING, A.B = b1, A.sp = sp, A.ikr = ikr, A.ikw = l.ikn, A.ik = ik, A.pos = pos, A.rope = rope;
        A.clr = Clr{{(unsigned*) ao, (unsigned*) gt[turn ^ 1], nullptr, nullptr}, {owe_ao, owe_gt[turn ^ 1], 0, 0}};
        const int blocks = b1 + T * (sp ? 2 : 1);
        if (T == 1) k_att1<1><<<blocks, 256, 0, s>>>(A, T);
        else if (T == 2) k_att1<2><<<blocks, 256, 0, s>>>(A, T);
        else k_att1<4><<<blocks, 256, 0, s>>>(A, T);
        if (after) after("k_att1");
        owe_ao = 0, owe_gt[turn ^ 1] = 0;
        if (side) cudaStreamWaitEvent(g, go, 0), gate(g), cudaStreamQuery(g);
        else gate(s);
        if (after) after("k_gate");
        owe_gt[turn] = T * H * HD;
    }
    // sel, nsel: the indexer's choice (0: every row up to the token's own)
    template <class Layer> void scores(const Layer& l, bool sp, int H, const float2* rope, const float* qa, const int* pos, const int* sel, const int* nsel, float* oc, int T, cudaStream_t s) {
        const int nr = att_ranges(T, H, warps);
        if (sel && (TOPPOOL + nr) / nr > 64) throw std::runtime_error("hy41: too few ranges for the indexer's choice");   // (a warp keeps its groups in two registers a lane)
        const Att2 A{qa, q, l.cache, pos, sel, nsel, l.sink, part, ms, there, ++tag, oc, rope, H, sp ? 0 : 1, nr};
        const int used = nr * (T * H / AQ);
        if (wb == 2) k_att2<2><<<(used + 1) / 2, 64, 0, s>>>(A, T);
        else k_att2<4><<<(used + 3) / 4, 128, 0, s>>>(A, T);
        if (after) after("k_att2");
    }
    template <class Layer> void last(const Layer& l, bool sp, int H, const float* oc, float* out, int T, cudaStream_t s) {
        if (side == 2) cudaEventRecord(done, g), cudaStreamWaitEvent(s, done, 0);
        Att3 A{};
        A.vb = of(l.vb, oc, H * KVL, ao, H * HD, HD, KVL, gt[turn]), A.o = of(l.o, ao, H * HD, out, N), A.B = b3v;
        A.clr = Clr{{(unsigned*) qr, (unsigned*) kvr, (unsigned*) q, (unsigned*) ikr}, {T * QLR, T * KROW, T * H * HD, sp ? T * IXD : 0}};
        if (T == 1) k_att3<1><<<b3, 256, 0, s>>>(A, T);
        else if (T == 2) k_att3<2><<<b3, 256, 0, s>>>(A, T);
        else k_att3<4><<<b3, 256, 0, s>>>(A, T);
        if (after) after("k_att3");
        owe_ao = T * H * HD;
    }
};

struct Turns {
    float *xn = nullptr, *logit, *lat, *moe, *part;   // NONE at rest
    unsigned* ctr;
    int owe_xn = 0, owe_moe = 0;                       // words that the next launch has to put back
    int hold = 112;                                    // blocks of 256 threads and 128 registers that the card holds: the rows' get what the others leave
    std::function<void(const char*)> after;
    void init(const std::function<void*(size_t)>& alloc) {
        auto f = [&](size_t n) {
            unsigned* p = (unsigned*) alloc(n * 4);
            k_none<<<64, 256>>>(p, n);
            return (float*) p;
        };
        xn = f((size_t) FT * N), logit = f((size_t) FT * NE), lat = f((size_t) FT * LAT), moe = f((size_t) FT * LAT), part = f((size_t) FT * N);
        ctr = (unsigned*) alloc(4), cudaMemset(ctr, 0, 4);
        cudaDeviceSynchronize();
    }
    int room(int T) const { return T > 2 ? hold + hold / 4 : hold; }   // (measured on P100s, 56 SMs: 112 best for one and two tokens, 140 for three and four)
    template <class Layer> static bool fits(const Layer& l) {
        auto p = [](const auto& m) { return m.type == W_P12; };
        return p(l.router) && p(l.rdown) && p(l.rup) && p(l.sg) && p(l.su) && p(l.sd);
    }
    void go(const BetA& A, int T, cudaStream_t st, const char* what) {
        const int blocks = (A.mode ? SPB + 2 : SPB + 1) * T + A.RB;
        if (T == 1) k_between<1><<<blocks, 256, 0, st>>>(A, T);
        else if (T == 2) k_between<2><<<blocks, 256, 0, st>>>(A, T);
        else k_between<4><<<blocks, 256, 0, st>>>(A, T);
        if (after) after(what);
    }
    // behind the attention. s: the join and the reading for the experts (s.xn is set here); tab, flag: this layer's; gu: [2][T][FEC], the shared expert's gate and up
    template <class Layer> void turn(const Layer& l, StepA s, const Route& Q, const ExpJobs& J, const int* tab, unsigned* flag, unsigned seq, float* gu, int T, cudaStream_t st) {
        if (owe_xn) k_none<<<8, 256, 0, st>>>((unsigned*) xn, owe_xn);   // (no end() since the last one)
        BetA A{};
        s.xn = xn, A.s = s;
        int n = 0, k = 0;
        for (const MvD& d : {Chain::of(l.router, xn, N, logit, NE), Chain::of(l.rdown, xn, N, lat, LAT), Chain::of(l.sg, xn, N, gu, FEC), Chain::of(l.su, xn, N, gu + T * FEC, FEC)}) A.l[k] = d, A.end[k++] = n += d.rows / 16;
        A.RB = std::min(n, std::max(8, room(T) - (SPB + 1) * T));
        A.r = RouteA{logit, lat, l.bias, tab, Q, flag, seq, J, ctr};
        A.clr = Clr{{(unsigned*) moe, nullptr, nullptr, nullptr}, {owe_moe, 0, 0, 0}};
        go(A, T, st, "k_between (attention)");
        owe_moe = 0, owe_xn = T * N;
    }
    // behind the experts. y, sel: those in VRAM; hsum, hflag: the processor's; s: the join and the reading for the next layer (s.part is set here)
    template <class Layer> void end(const Layer& l, StepA s, const float* y, const int* sel, const float* hsum, const unsigned* hflag, unsigned seq, const float* gu, int T, cudaStream_t st) {
        BetA A{};
        A.mode = 1, s.part = part, A.s = s;
        A.y = y, A.sel = sel, A.hsum = hsum, A.hflag = hflag, A.seq = seq, A.gu = gu;
        A.l[0] = Chain::of(l.rup, moe, LAT, part, N), A.l[1] = Chain::of(l.sd, nullptr, 0, nullptr, 0);
        A.end[0] = N / 16, A.RB = std::min(A.end[0], std::max(8, room(T) - (SPB + 2) * T));
        A.clr = Clr{{(unsigned*) xn, nullptr, nullptr, nullptr}, {owe_xn, 0, 0, 0}};
        go(A, T, st, "k_between (experts)");
        owe_xn = 0, owe_moe = T * LAT;
    }
};
