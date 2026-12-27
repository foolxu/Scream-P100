// mb_at.cu (23 Dec 2026): m5n_att.cuh on one P100 against the kernels it replaces: the same bits, and what each takes.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_at bench/mb_at.cu && ./mb_at [CARD]
#include "../src/m5n_kv.cuh"
#include "../src/m5n_att.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc((void**) &p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static std::vector<T> get(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
template <class T> static void put(T* p, const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static bool same(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

int main(int argc, char** argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const auto us = [&](const char* what, const auto& f) {
        const int reps = 20;
        f();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float x; CK(cudaEventElapsedTime(&x, e0, e1));
        printf("  %-58s %7.1f us\n", what, x * 1e3 / reps);
    };
    int bad = 0;
    const auto check = [&](const char* what, bool ok) { if (!ok) ++bad, printf("%s: DIFFERENT\n", what); };
    // ---------------------------------------------------------------- the selection of the ITOP best
    const int nmax = 16384;
    float* sc = dev<float>(nmax);
    uint8_t* fl = dev<uint8_t>(nmax);
    int *cnt = dev<int>(256), *l1 = dev<int>(ITOP), *l2 = dev<int>(ITOP);
    TopkSt* tk = dev<TopkSt>(1);
    const auto lst = [&](int n) {
        const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
        k_flag_cnt<<<nbs, 256>>>(fl, n, seg, cnt);
        k_flag_list<<<nbs, 256>>>(fl, n, seg, cnt, l1);
    };
    const auto old1 = [&](int n) { k_topk_flags<<<1, 1024>>>(sc, n, ITOP, fl), lst(n); };
    const auto many = [&](int n) {
        const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
        for (int j = 0; j < 3; ++j) { k_topk_hist<<<nbk, 256>>>(sc, n, tk, j); k_topk_sel<<<1, 1024>>>(tk, ITOP, j); }
        k_sel_cnt<<<nbs, 256>>>(sc, n, seg, tk, (int2*) cnt);
        k_sel_list<<<nbs, 256>>>(sc, n, seg, tk, (const int2*) cnt, l1);
    };
    const auto new1 = [&](int n) {
        if (n <= 4096) k_sel1<4><<<1, 1024>>>(sc, n, l2);
        else if (n <= 8192) k_sel1<8><<<1, 1024>>>(sc, n, l2);
        else k_sel1<16><<<1, 1024>>>(sc, n, l2);
    };
    for (int test = 0; test < 7; ++test)
        for (int n : {ITOP + 1, 2500, 4096, 5001, 8192, 12000, 16384}) {
            std::vector<float> h((size_t) nmax);
            for (int i = 0; i < nmax; ++i) {
                float v = nd(rng);
                if (test == 1) v = std::floor(v * 8) / 8;
                if (test == 2) v = v < 1.5f ? 0.f : v;
                if (test == 3) v = i % 3 ? 0.f : 1.f;
                if (test == 4) v = 0.5f;
                if (test == 5) v = 1.f + v * 1e-6f;
                if (test == 6) v = i % 2 ? -v * 1e-30f : v;
                h[(size_t) i] = v;
            }
            put(sc, h);
            old1(n), new1(n);
            check("the ITOP best", same(get(l1, ITOP), get(l2, ITOP)));
        }
    // many scores: k_samp's four kernels against k_topk_hist's
    const int big = 800000;
    float* sb = dev<float>(big);
    SampSt* ss = dev<SampSt>(1);
    uint2* cd = dev<uint2>(SCAP);
    const auto segs = [](int n) { const int nbk = std::min((n + 255) / 256, 112); return ((n + nbk - 1) / nbk + 255) / 256 * 256; };
    const auto manyb = [&](int n) {
        const int nbk = std::min((n + 255) / 256, 112), seg = segs(n), nbs = (n + seg - 1) / seg;
        for (int j = 0; j < 3; ++j) { k_topk_hist<<<nbk, 256>>>(sb, n, tk, j); k_topk_sel<<<1, 1024>>>(tk, ITOP, j); }
        k_sel_cnt<<<nbs, 256>>>(sb, n, seg, tk, (int2*) cnt);
        k_sel_list<<<nbs, 256>>>(sb, n, seg, tk, (const int2*) cnt, l1);
    };
    const auto samp = [&](int n) {
        const int seg = segs(n), nbs = (n + seg - 1) / seg;
        k_samp<<<1, 1024>>>(sb, n, ss);
        k_samp_cnt<<<nbs, 256>>>(sb, n, seg, ss);
        k_samp_get<<<nbs, 256>>>(sb, n, seg, ss, cd);
        k_samp_pick<<<1, 1024>>>(sb, n, nbs, ss, cd, l2);
    };
    int astray = 0, runs = 0;
    for (int test = 0; test < 10; ++test)
        for (int n : {16385, 40000, 112128, 230001, 367104, 800000}) {
            std::vector<float> h((size_t) big);
            for (int i = 0; i < big; ++i) {
                float v = nd(rng);
                if (test == 1) v = std::floor(v * 8) / 8;
                if (test == 2) v = v < 2.f ? 0.f : v;
                if (test == 3) v = i % 3 ? 0.f : 1.f;
                if (test == 4) v = 0.5f;
                if (test == 5) v += i > n * 0.97 ? 6.f : 0.f;      // the best close together
                if (test == 6) v += (i % 1024) < 8 ? 9.f : 0.f;    // a period
                if (test == 7) v = i < 5000 ? 5.f + v : v;
                h[(size_t) i] = v;
            }
            if (test == 8) for (int j = 0; j < 4096; ++j) h[(size_t) j * n / 4096] = 100.f;   // exactly the sampled ones: too few above the threshold
            if (test == 9) for (int j = 0; j < 4096; ++j) h[(size_t) j * n / 4096] = -100.f;  // the sampled ones far below: too many
            put(sb, h);
            manyb(n), samp(n);
            check("the ITOP best of many", same(get(l1, ITOP), get(l2, ITOP)));
            const SampSt a = get(ss, 1)[0];
            const int seg = segs(n);
            int c = 0;
            for (int i = 0; i < (n + seg - 1) / seg; ++i) c += a.cnt[i];
            astray += c < ITOP || c > SCAP, ++runs;
        }
    printf("the ITOP best of many scores as a list (in %d of %d tests the sample misled)\n", astray, runs);
    {
        std::vector<float> h((size_t) big);
        for (auto& v : h) v = nd(rng);
        put(sb, h);
    }
    for (int n : {16385, 65536, 112128, 367104, 800000}) {
        char s[96];
        snprintf(s, sizeof s, "%6d: k_topk_hist / _sel x3 + k_sel_cnt + k_sel_list", n), us(s, [&] { manyb(n); });
        snprintf(s, sizeof s, "%6d: k_samp + _cnt + _get + _pick", n), us(s, [&] { samp(n); });
    }
    us("   of it k_samp", [&] { k_samp<<<1, 1024>>>(sb, big, ss); });
    printf("the ITOP best of n scores as a list\n");
    for (int n : {4096, 8192, 16384}) {
        char s[96];
        snprintf(s, sizeof s, "%5d: k_topk_flags + k_flag_cnt + k_flag_list", n), us(s, [&] { old1(n); });
        snprintf(s, sizeof s, "%5d: k_topk_hist / _sel x3 + k_sel_cnt + k_sel_list", n), us(s, [&] { many(n); });
        snprintf(s, sizeof s, "%5d: k_sel1", n), us(s, [&] { new1(n); });
    }
    // ---------------------------------------------------------------- the attention over a list
    const int rows = 65536;
    __half *K = dev<__half>((size_t) rows * HD), *V = dev<__half>((size_t) rows * HD);
    {
        std::vector<uint16_t> h((size_t) rows * HD);
        for (auto& x : h) x = (uint16_t) ((rng() & 0x8000u) | ((rng() % 14 + 4) << 10) | (rng() & 0x3ffu));   // halves of about 2^-11 .. 2^2
        CK(cudaMemcpy(K, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        std::shuffle(h.begin(), h.end(), rng);
        CK(cudaMemcpy(V, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
    float *q = dev<float>(QHC * HD), *s1 = dev<float>(QHC * ITOP), *s2 = dev<float>(QHC * ITOP), *pm = dev<float>(QHC * (ITOP / AKL)), *u1 = dev<float>(QHC), *u2 = dev<float>(QHC);
    float *o1 = dev<float>(QHC * HD), *o2 = dev<float>(QHC * HD);
    for (int test = 0; test < 8; ++test) {
        std::vector<float> hq((size_t) QHC * HD);
        for (auto& x : hq) x = nd(rng) * (test & 1 ? (test & 2 ? 64.f : 8.f) : 0.5f);   // (odd ones: weights that underflow to zero)
        put(q, hq);
        std::vector<int> l((size_t) ITOP), all((size_t) rows);
        for (int i = 0; i < rows; ++i) all[(size_t) i] = i;
        if (test >= 6) for (int i = 0; i < rows; ++i) all[(size_t) i] = (i % 512) < 96 ? i : rows;   // few residues, long chains
        if (test >= 6) all.erase(std::remove(all.begin(), all.end(), rows), all.end());
        std::vector<int> pickd;
        if (test < 2) for (int i = 0; i < ITOP; ++i) l[(size_t) i] = i;
        else { std::sample(all.begin(), all.end(), std::back_inserter(pickd), ITOP, rng); l = pickd; std::sort(l.begin(), l.end()); }
        put(l1, l);
        k_attn_scl<<<ITOP / AKL, 256>>>(q, K, l1, s1, 1.f / 16.f, pm);
        CK(cudaMemcpy(s2, s1, QHC * ITOP * 4, cudaMemcpyDeviceToDevice));
        k_attn_el<<<QHC, 256>>>(l1, s1, pm, ITOP / AKL, u1);
        k_attn_el2<<<QHC, 256>>>(l1, s2, pm, ITOP / AKL, u2);
        check("k_attn_el2's weights", same(get(s1, QHC * ITOP), get(s2, QHC * ITOP)));
        check("k_attn_el2's sums", same(get(u1, QHC), get(u2, QHC)));
        int zeros = 0;
        for (float e : get(s1, QHC * ITOP)) zeros += e == 0.f;
        printf("attention test %d: %d of %d weights are zero\n", test, zeros, QHC * ITOP);
        k_attn_vx<<<HD / 32, 256>>>(V, l1, s1, u1, o1);
        k_attn_vx2<<<dim3(HD / 32, QHC / 2), 64>>>(V, l1, s1, u1, o2);
        check("k_attn_vx2", same(get(o1, QHC * HD), get(o2, QHC * HD)));
    }
    printf("the attention over a list of %d\n", ITOP);
    {   // an ordinary list
        std::vector<int> all((size_t) rows), l;
        for (int i = 0; i < rows; ++i) all[(size_t) i] = i;
        std::sample(all.begin(), all.end(), std::back_inserter(l), ITOP, rng);
        put(l1, l);
    }
    us("k_attn_scl", [&] { k_attn_scl<<<ITOP / AKL, 256>>>(q, K, l1, s1, 1.f / 16.f, pm); });
    us("k_attn_scl + k_attn_el", [&] { k_attn_scl<<<ITOP / AKL, 256>>>(q, K, l1, s1, 1.f / 16.f, pm); k_attn_el<<<QHC, 256>>>(l1, s1, pm, ITOP / AKL, u1); });
    us("k_attn_scl + k_attn_el2", [&] { k_attn_scl<<<ITOP / AKL, 256>>>(q, K, l1, s1, 1.f / 16.f, pm); k_attn_el2<<<QHC, 256>>>(l1, s1, pm, ITOP / AKL, u1); });
    us("k_attn_vx", [&] { k_attn_vx<<<HD / 32, 256>>>(V, l1, s1, u1, o1); });
    us("k_attn_vx2", [&] { k_attn_vx2<<<dim3(HD / 32, QHC / 2), 64>>>(V, l1, s1, u1, o2); });
    // ---------------------------------------------------------------- the indexer's head weights, the K/V rows
    float *W = dev<float>((size_t) IH * N), *x = dev<float>((size_t) 4 * N), *y1 = dev<float>(4 * IH), *y2 = dev<float>(4 * IH);
    {
        std::vector<float> h((size_t) IH * N), g((size_t) 4 * N);
        for (auto& v : h) v = nd(rng) * 0.02f;
        for (auto& v : g) v = nd(rng);
        put(W, h), put(x, g);
    }
    for (int t = 0; t < 4; ++t) k_mv_f32<<<1, 256, N * 4>>>(W, N, IH, x + (size_t) t * N, y1 + t * IH);
    k_iw<<<4, 32 * IH>>>(W, x, y2);
    check("k_iw", same(get(y1, 4 * IH), get(y2, 4 * IH)));
    printf("the indexer's head weights\n");
    us("k_mv_f32", [&] { k_mv_f32<<<1, 256, N * 4>>>(W, N, IH, x, y1); });
    us("k_iw", [&] { k_iw<<<1, 32 * IH>>>(W, x, y2); });
    float *ay = dev<float>(AROWS_C), *ln = dev<float>(2 * ID), *ik = dev<float>(ID);
    __half *Ki1 = dev<__half>(16 * ID), *Ki2 = dev<__half>(16 * ID), *K2 = dev<__half>(16 * HD), *V2 = dev<__half>(16 * HD);
    {
        std::vector<float> h((size_t) AROWS_C), g((size_t) 2 * ID);
        for (auto& v : h) v = nd(rng);
        for (auto& v : g) v = nd(rng);
        put(ay, h), put(ln, g);
    }
    const auto kv1 = [&] {
        k_kv_store<<<1, HD>>>(ay + QHC * HD, K, V, 5);
        k_layernorm<<<1, 128>>>(ay + QHC * HD + 2 * HD, ln, ln + ID, ik, ID, 1e-6f);
        k_idx_store<<<1, ID>>>(ik, Ki1, 5);
    };
    const auto kv2 = [&] { k_kv_T<<<1, 256>>>(ay, K2, V2, Ki2, ln, ln + ID, 1e-6f, 5, nullptr); };
    kv1(), kv2();
    const auto hb = [&](const __half* p, size_t n) { return get((const uint16_t*) p, n); };
    check("k_kv_T of one token", same(hb(K + 5 * HD, HD), hb(K2 + 5 * HD, HD)) && same(hb(V + 5 * HD, HD), hb(V2 + 5 * HD, HD)) && same(hb(Ki1, 16 * ID), hb(Ki2, 16 * ID)));
    us("k_kv_store + k_layernorm + k_idx_store", kv1);
    us("k_kv_T", kv2);
    // ---------------------------------------------------------------- two lists into one
    unsigned long long *ca = dev<unsigned long long>(ITOP), *cb = dev<unsigned long long>(ITOP);
    k_cand<<<ITOP / 256, 256>>>(l1, sc, 0, 5u, ca, cb);
    printf("two lists into one\n");
    us("k_top2", [&] { k_top2<<<1, 1024>>>(ca, cb, 5u, l2); });
    printf(bad ? "%d checks FAILED\n" : "every check: the same bits\n", bad);
    return bad != 0;
}
