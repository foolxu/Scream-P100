// mb_qsa2.cu (16 Dec 2026): k_pf_qsa2 (Q4E_PF_QSA2=1) against k_pf_qsa<true> and k_pf_qsap<true> (the engine's default), the read's
// QSA attention: T tokens at a depth of ~36k, each over its 2,048-2,051 sorted positions (512 blocks of 4 in block order and its own
// incomplete block's, neighbouring tokens' blocks mostly the same, some in runs of 16 blocks = 64 positions), 8 heads x 256 dims, f16 K
// and V, G blocks a token. Every part (m, l and the sums of every block of every token) must be the same bits: the count of differing
// floats is printed for every case (k_pf_qsap<true> against k_pf_qsa<true>, k_pf_qsa2 against both) and must be 0. Times: median of R
// runs, us a token (one launch each, the combine not included), k_pf_qsa2 also as a share of k_pf_qsap<true>.
// Cases:
//   1. one tier (the card's rows), G = 2 timed, G = 1, 3, 4 checked
//   2. two tiers through kt: a block table with half the blocks in random slots of the card's rows, the rest from the "host" rows
//   3. staged segments at a depth of ~70k (two segments of QSA_SEG): one launch a segment from Ks / Vs, the segment's rows whole and
//      gathered (smap, from k_pf_cover / k_seg_list / k_seg_gather as the engine builds them), against one launch over the card's rows
// Build (P100):   nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -diag-suppress 177 -I../src -o mb_qsa2 mb_qsa2.cu
// Build (sm_75):  the same with -arch=sm_75
// Run:            ./mb_qsa2 [T = 1024] [R = 20]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "q4e_pf.cuh"

using namespace q4e;
using pf::QSA_SEG;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// T tokens at positions r0 .. r0 + T - 1: 512 blocks of 4 below each (the first 8 always, runs of 16 blocks and single ones, token t's
// set from token t - 1's with a few blocks changed and the newest complete block in), in block order, then the tail
static void make_lists(int T, int r0, std::mt19937& rng, std::vector<int>& pl, std::vector<int>& pln) {
    pl.assign((size_t) T * QSA_PL, 0);
    pln.assign(T, 0);
    std::set<int> sel;
    const int nv0 = (r0 + 1) / 4;
    for (int i = 0; i < 8; ++i) sel.insert(i);
    while ((int) sel.size() < 8 + 16 * 16) {   // 16 runs of 16 blocks
        const int b0 = 8 + (int) (rng() % (unsigned) (nv0 - 24));
        for (int i = 0; i < 16 && (int) sel.size() < 8 + 16 * 16; ++i) sel.insert(b0 + i);
    }
    for (int i = 1; i <= 32; ++i) sel.insert(nv0 - i);   // the newest
    while ((int) sel.size() < QSA_TOP) sel.insert((int) (rng() % (unsigned) nv0));
    for (int t = 0; t < T; ++t) {
        const int r = r0 + t, nv = (r + 1) / 4;
        if (t > 0) {
            if (!sel.count(nv - 1)) {   // the newest complete block in, one older one out
                sel.insert(nv - 1);
                for (;;) {
                    auto it = sel.begin();
                    std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                    if (*it != nv - 1) {
                        sel.erase(it);
                        break;
                    }
                }
            }
            for (int c = rng() % 6; c > 0; --c) {   // a few others swapped
                const int nb = (int) (rng() % (unsigned) nv);
                if (sel.count(nb)) continue;
                auto it = sel.begin();
                std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                sel.erase(it);
                sel.insert(nb);
            }
        }
        if ((int) sel.size() != QSA_TOP || *sel.rbegin() >= nv) {
            std::fprintf(stderr, "make_lists: token %d: %zu blocks, last %d of %d\n", t, sel.size(), *sel.rbegin(), nv);
            std::exit(1);
        }
        int* o = pl.data() + (size_t) t * QSA_PL;
        int c = 0;
        for (int x : sel)
            for (int m = 0; m < 4; ++m) o[c++] = 4 * x + m;
        const int ntail = (r + 1) & 3;
        for (int m = 0; m < ntail; ++m) o[c++] = r - ntail + 1 + m;
        pln[t] = c;
    }
}

struct Data {
    int T = 0, NPOS = 0;
    __half *K = nullptr, *V = nullptr;
    float* q = nullptr;
    int *pl = nullptr, *pln = nullptr;
};
static Data make_data(int T, int r0, std::mt19937& rng) {
    Data d;
    d.T = T, d.NPOS = r0 + T + 4;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hk((size_t) d.NPOS * 256), hv(hk.size());
    for (int p = 0; p < d.NPOS; ++p) {
        const float f = rng() % 10 == 0 ? 2.5f : 1.f;   // some keys stand out: the softmax's max moves from tile to tile
        for (int i = 0; i < 256; ++i) {
            hk[(size_t) p * 256 + i] = __float2half_rn(f * nd(rng));
            hv[(size_t) p * 256 + i] = __float2half_rn(nd(rng));
        }
    }
    std::vector<float> hq((size_t) T * 4608);
    for (auto& x : hq) x = 0.5f * nd(rng);
    std::vector<int> hpl, hpln;
    make_lists(T, r0, rng, hpl, hpln);
    CK(cudaMalloc(&d.K, hk.size() * 2));
    CK(cudaMalloc(&d.V, hv.size() * 2));
    CK(cudaMalloc(&d.q, hq.size() * 4));
    CK(cudaMalloc(&d.pl, hpl.size() * 4));
    CK(cudaMalloc(&d.pln, T * 4));
    CK(cudaMemcpy(d.K, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.V, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pl, hpl.data(), hpl.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pln, hpln.data(), T * 4, cudaMemcpyHostToDevice));
    return d;
}

enum Kern { QSA, QSAP, QSA2 };
static const char* kname[] = {"k_pf_qsa<true>", "k_pf_qsap<true>", "k_pf_qsa2"};
// one launch of kernel k (the engine's grid and block)
template <class... A>
static void launch(Kern k, dim3 grid, cudaStream_t st, A... a) {
    if (k == QSA) pf::k_pf_qsa<true><<<grid, 256, 0, st>>>(a...);
    else if (k == QSAP) pf::k_pf_qsap<true><<<grid, 256, 0, st>>>(a...);
    else pf::k_pf_qsa2<<<grid, 64, 0, st>>>(a...);
    CK(cudaGetLastError());
}
static size_t ndiff(const std::vector<float>& x, const std::vector<float>& y, const char* what) {
    size_t c = 0, first = (size_t) -1;
    for (size_t i = 0; i < x.size(); ++i)
        if (std::memcmp(&x[i], &y[i], 4)) {
            if (first == (size_t) -1) first = i;
            ++c;
        }
    if (c) {
        const size_t blk = first / (8 * 258), e = first % (8 * 258);
        std::printf("    %s: first difference at part block %zu head %zu entry %zu: %.9g against %.9g\n", what, blk, e / 258, e % 258, x[first],
                    y[first]);
    }
    return c;
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, R = argc > 2 ? std::atoi(argv[2]) : 20, R0 = 36000;
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s (sm_%d%d, %d SMs), T = %d tokens at positions %d.., QSA_SEG %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, T,
                R0, QSA_SEG);
    {
        cudaFuncAttributes fa;
        CK(cudaFuncGetAttributes(&fa, pf::k_pf_qsa2));
        int nb = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pf::k_pf_qsa2, 64, 0));
        std::printf("k_pf_qsa2: %d registers, %zu bytes of shared memory, %zu of local, %d blocks an SM\n", fa.numRegs, fa.sharedSizeBytes, fa.localSizeBytes,
                    nb);
        CK(cudaFuncGetAttributes(&fa, pf::k_pf_qsap<true>));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pf::k_pf_qsap<true>, 256, 0));
        std::printf("k_pf_qsap<true>: %d registers, %zu bytes of shared memory, %zu of local, %d blocks an SM\n", fa.numRegs, fa.sharedSizeBytes,
                    fa.localSizeBytes, nb);
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(7);
    const float scale = 1.f / 16.f;
    const int GMAX = 4;
    float* part;
    const size_t partn = (size_t) T * GMAX * 8 * 258;
    CK(cudaMalloc(&part, partn * 4));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    // the parts of one run (part filled with a pattern first: every entry must be written)
    auto get = [&](int G, int Tn, auto run) {
        CK(cudaMemsetAsync(part, 0x7f, (size_t) Tn * G * 8 * 258 * 4, st));
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> h((size_t) Tn * G * 8 * 258);
        CK(cudaMemcpy(h.data(), part, h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto timeit = [&](int Tn, auto run) {   // us a token, median of R
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        for (int r = 0; r < R; ++r) {
            CK(cudaEventRecord(ea, st));
            run();
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            ts.push_back(1e3f * ms / Tn);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    size_t bad = 0;
    // the three kernels' parts (and times) of one case: k_pf_qsap<true> against k_pf_qsa<true>, k_pf_qsa2 against both (k_pf_qsap<true>
    // is the engine's default, Q4E_PF_QSAP on since 8 Dec)
    auto report = [&](const char* tag, const std::vector<float>* h, const float* tt, bool timed) {
        const size_t pa = ndiff(h[QSAP], h[QSA], "k_pf_qsap<true> against k_pf_qsa<true>");
        const size_t qa = ndiff(h[QSA2], h[QSA], "k_pf_qsa2 against k_pf_qsa<true>");
        const size_t qp = ndiff(h[QSA2], h[QSAP], "k_pf_qsa2 against k_pf_qsap<true>");
        bad += pa + qa + qp;
        if (timed) {
            std::printf("  %s  k_pf_qsa<true>   %7.2f us a token\n", tag, tt[QSA]);
            std::printf("  %s  k_pf_qsap<true>  %7.2f us a token (%5.1f %% of k_pf_qsa)                      differing floats: %zu against k_pf_qsa\n",
                        tag, tt[QSAP], 100.f * tt[QSAP] / tt[QSA], pa);
            std::printf("  %s  k_pf_qsa2        %7.2f us a token (%5.1f %% of k_pf_qsap, %5.1f %% of k_pf_qsa)  differing floats: %zu against k_pf_qsap, %zu against "
                        "k_pf_qsa\n",
                        tag, tt[QSA2], 100.f * tt[QSA2] / tt[QSAP], 100.f * tt[QSA2] / tt[QSA], qp, qa);
        } else
            std::printf("  %s  differing floats: k_pf_qsap against k_pf_qsa %zu, k_pf_qsa2 against k_pf_qsap %zu, against k_pf_qsa %zu\n", tag, pa, qp,
                        qa);
    };
    char tag[64];

    // ---- 1. one tier
    Data d = make_data(T, R0, rng);
    std::printf("1. one tier (the card's rows), depth %d\n", R0);
    for (int G : {2, 1, 3, 4}) {
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
            h[k] = get(G, T, run);
            if (G == 2) tt[k] = timeit(T, run);
        }
        std::snprintf(tag, sizeof tag, "G %d", G);
        report(tag, h, tt, G == 2);
    }

    // ---- 2. two tiers: half the blocks on the card in random slots (kv_at through kt.bt), the rest the "host" rows (device memory
    // here: kv_at only takes the pointer)
    std::printf("2. two tiers through kt (half the blocks in random slots of the card's rows)\n");
    {
        const int nb = d.NPOS / 4, cb = nb / 2;
        std::vector<int> perm(nb), bt(nb, -1);
        for (int i = 0; i < nb; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        __half *Kc, *Vc;
        int* dbt;
        CK(cudaMalloc(&Kc, (size_t) cb * 4 * 512));
        CK(cudaMalloc(&Vc, (size_t) cb * 4 * 512));
        CK(cudaMalloc(&dbt, nb * 4));
        for (int sl = 0; sl < cb; ++sl) {
            const int b = perm[sl];
            bt[b] = sl;
            CK(cudaMemcpy(Kc + (size_t) sl * 4 * 256, d.K + (size_t) b * 4 * 256, 4 * 512, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(Vc + (size_t) sl * 4 * 256, d.V + (size_t) b * 4 * 256, 4 * 512, cudaMemcpyDeviceToDevice));
        }
        CK(cudaMemcpy(dbt, bt.data(), nb * 4, cudaMemcpyHostToDevice));
        KvTier kt;
        kt.Kh = d.K, kt.Vh = d.V, kt.bt = dbt, kt.cb = cb;
        const int G = 2;
        auto run1 = [&] { launch(QSA, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
        const std::vector<float> one = get(G, T, run1);
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, Kc, Vc, d.pl, d.pln, QSA_PL, scale, part, kt); };
            h[k] = get(G, T, run);
            tt[k] = timeit(T, run);
        }
        const size_t n1 = ndiff(h[QSA], one, "k_pf_qsa<true> two tiers against one");
        std::printf("  (k_pf_qsa<true> through kt against one tier: %zu differing floats)\n", n1);
        bad += n1;
        report("G 2", h, tt, true);
        CK(cudaFree(Kc));
        CK(cudaFree(Vc));
        CK(cudaFree(dbt));
    }
    CK(cudaFree(d.K));
    CK(cudaFree(d.V));
    CK(cudaFree(d.q));
    CK(cudaFree(d.pl));
    CK(cudaFree(d.pln));

    // ---- 3. staged segments, depth past QSA_SEG
    {
        const int T3 = std::min(T, 256), R3 = QSA_SEG + 4500;
        std::printf("3. staged segments: %d tokens at positions %d.. (one launch a segment from Ks / Vs)\n", T3, R3);
        Data e = make_data(T3, R3, rng);
        const int nseg = (e.NPOS + QSA_SEG - 1) / QSA_SEG, G = 2;
        __half *Ks, *Vs;
        CK(cudaMalloc(&Ks, (size_t) QSA_SEG * 512));
        CK(cudaMalloc(&Vs, (size_t) QSA_SEG * 512));
        unsigned* need;
        int *map, *list, *cnt;
        CK(cudaMalloc(&need, (size_t) nseg * (QSA_SEG / 128) * 4));
        CK(cudaMalloc(&map, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&list, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&cnt, 4));
        CK(cudaMemset(need, 0, (size_t) nseg * (QSA_SEG / 128) * 4));
        pf::k_pf_cover<<<T3, 256>>>(e.pl, e.pln, QSA_PL, need);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        KvTier kt;   // the engine passes the layer's kt with the staged rows; kv_at is not used then
        std::vector<float> one;
        {
            auto run = [&] { launch(QSA, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part); };
            one = get(G, T3, run);
        }
        for (int ga = 0; ga < 2; ++ga) {
            std::vector<float> h[3];
            for (Kern k : {QSA, QSAP, QSA2}) {
                auto run = [&] {
                    for (int s = 0; s < nseg; ++s) {
                        const int r0 = s * QSA_SEG, r1 = std::min(e.NPOS, (s + 1) * QSA_SEG);
                        if (ga) {
                            pf::k_seg_list<<<1, 1024, 0, st>>>(need, s, map, list, cnt);
                            pf::k_seg_gather<<<64, 256, 0, st>>>(e.K, e.V, list, cnt, Ks, Vs);
                        } else {
                            CK(cudaMemcpyAsync(Ks, e.K + (size_t) r0 * 256, (size_t) (r1 - r0) * 512, cudaMemcpyDeviceToDevice, st));
                            CK(cudaMemcpyAsync(Vs, e.V + (size_t) r0 * 256, (size_t) (r1 - r0) * 512, cudaMemcpyDeviceToDevice, st));
                        }
                        launch(k, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part, kt, s, s + 1, Ks, Vs, ga ? map : nullptr);
                    }
                };
                h[k] = get(G, T3, run);
            }
            const size_t n1 = ndiff(h[QSA], one, "k_pf_qsa<true> by segments against one launch");
            std::printf("  (%s: k_pf_qsa<true> by segments against one launch over the card's rows: %zu differing floats)\n",
                        ga ? "gathered" : "whole segments", n1);
            bad += n1;
            report(ga ? "gathered (smap), G 2" : "whole segments, G 2", h, nullptr, false);
        }
        // the one-launch path at this depth (two segments in one launch)
        {
            std::vector<float> h[3];
            for (Kern k : {QSA, QSAP, QSA2}) {
                auto run = [&] { launch(k, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part); };
                h[k] = get(G, T3, run);
            }
            report("one launch over both segments, G 2", h, nullptr, false);
        }
    }
    std::printf(bad ? "FAILED: %zu differing floats in all\n" : "all parts the same bits\n", bad);
    return bad ? 1 : 0;
}
