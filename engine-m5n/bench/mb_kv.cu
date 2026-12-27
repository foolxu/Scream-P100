// mb_kv.cu (23 Dec 2026): m5n_kv.cuh on one P100: k_cand + k_top2 against the one-card search (the same list), k_row_map + k_row_in against the rows
// themselves (the same bytes), and what each part takes. The RAM is touched on the NUMA node this runs on (numactl).
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_kv bench/mb_kv.cu && ./mb_kv [CARD] [N]
#include "../src/m5n_kv.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc((void**) &p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

int main(int argc, char** argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    const int n = argc > 2 ? atoi(argv[2]) : 734000;
    std::mt19937 rng(7);
    float* sc = dev<float>(n + 256);
    TopkSt* tk = dev<TopkSt>(1);
    uint8_t* fl = dev<uint8_t>(n + 256);
    int *cnt = dev<int>(128), *l1 = dev<int>(ITOP), *l2 = dev<int>(ITOP), *l3 = dev<int>(ITOP);
    unsigned long long *ca = dev<unsigned long long>(ITOP), *cb = dev<unsigned long long>(ITOP), *co = dev<unsigned long long>(ITOP);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const auto ms = [&](const char* what, int reps, const auto& f) {
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float x; CK(cudaEventElapsedTime(&x, e0, e1));
        if (what) printf("  %-44s %8.1f us\n", what, x * 1e3 / reps);
        return x / reps;
    };
    const auto one = [&](const float* s, int m, int* list) {   // the engine's search of the flags and the list (topk_flags, attn_core)
        CK(cudaMemsetAsync(tk, 0, sizeof(TopkSt)));
        const int nbk = std::min((m + 255) / 256, 112), seg = ((m + nbk - 1) / nbk + 255) / 256 * 256, nbs = (m + seg - 1) / seg;
        for (int j = 0; j < 3; ++j) { k_topk_hist<<<nbk, 256>>>(s, m, tk, j); k_topk_sel<<<1, 1024>>>(tk, ITOP, j); }
        k_topk_flag2<<<nbk, 256>>>(s, m, tk, fl);
        k_topk_ties<<<1, 1024>>>(s, m, tk, fl);
        k_flag_cnt<<<nbs, 256>>>(fl, m, seg, cnt);
        k_flag_list<<<nbs, 256>>>(fl, m, seg, cnt, list);
    };
    int2* c2 = dev<int2>(128);
    const auto two = [&](const float* s, int m, int* list) {   // the same in fewer passes (topk_list)
        const int nbk = std::min((m + 255) / 256, 112), seg = ((m + nbk - 1) / nbk + 255) / 256 * 256, nbs = (m + seg - 1) / seg;
        for (int j = 0; j < 3; ++j) { k_topk_hist<<<nbk, 256>>>(s, m, tk, j); k_topk_sel<<<1, 1024>>>(tk, ITOP, j); }
        k_sel_cnt<<<nbs, 256>>>(s, m, seg, tk, c2);
        k_sel_list<<<nbs, 256>>>(s, m, seg, tk, c2, list);
    };
    int bad = 0;
    for (int test = 0; test < 6; ++test) {   // random scores, many ties, zeros, the best all in one half
        std::vector<float> h((size_t) n);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int i = 0; i < n; ++i) {
            float v = nd(rng);
            if (test == 1) v = std::floor(v * 8) / 8;
            if (test == 2) v = v < 2.9f ? 0.f : v;
            if (test == 3) v += i > n * 0.95 ? 6.f : 0.f;
            if (test == 4) v = i % 3 ? 0.f : 1.f;
            if (test == 5) v -= i > n / 2 ? 9.f : 0.f;
            h[(size_t) i] = v;
        }
        CK(cudaMemcpy(sc, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        const int m = n / 2 / 256 * 256 + (test & 1) * 256;
        one(sc, n, l1);
        two(sc, m, l2); k_cand<<<ITOP / 256, 256>>>(l2, sc, 0, 5u, ca, co);
        two(sc + m, n - m, l2); k_cand<<<ITOP / 256, 256>>>(l2, sc + m, m, 5u, cb, co);
        k_top2<<<1, 1024>>>(ca, cb, 5u, l3);
        std::vector<int> a(ITOP), b(ITOP);
        CK(cudaMemcpy(a.data(), l1, ITOP * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), l3, ITOP * 4, cudaMemcpyDeviceToHost));
        two(sc, n, l2);
        std::vector<int> d(ITOP);
        CK(cudaMemcpy(d.data(), l2, ITOP * 4, cudaMemcpyDeviceToHost));
        const bool ok = a == b && a == d;
        bad += !ok;
        printf("search test %d: %s\n", test, ok ? "the same list" : "DIFFERENT");
    }
    printf("search at %d positions\n", n);
    ms("the flags and the list, all positions", 20, [&] { one(sc, n, l1); });
    ms("the flags and the list, half of them", 20, [&] { one(sc, n / 2, l1); });
    ms("k_sel_cnt + k_sel_list, all positions", 20, [&] { two(sc, n, l1); });
    ms("k_sel_cnt + k_sel_list, half of them", 20, [&] { two(sc, n / 2, l1); });
    ms("of it k_topk_hist + k_topk_sel, half", 20, [&] { for (int j = 0; j < 3; ++j) { k_topk_hist<<<112, 256>>>(sc, n / 2, tk, j); k_topk_sel<<<1, 1024>>>(tk, ITOP, j); } });
    ms("k_cand", 50, [&] { k_cand<<<ITOP / 256, 256>>>(l1, sc, 0, 5u, ca, co); });
    ms("k_top2", 50, [&] { k_top2<<<1, 1024>>>(ca, cb, 5u, l3); });

    // the rows
    const int R = 400000, C = 32768;   // positions in RAM, the ring
    __half *hK, *hV, *dK, *dV;
    CK(cudaHostAlloc((void**) &hK, (size_t) R * HD * 2, cudaHostAllocMapped)); CK(cudaHostAlloc((void**) &hV, (size_t) R * HD * 2, cudaHostAllocMapped));
    uint16_t *uK = (uint16_t*) hK, *uV = (uint16_t*) hV;
    for (size_t i = 0; i < (size_t) R * HD; ++i) uK[i] = (uint16_t) (i * 2654435761u >> 13), uV[i] = (uint16_t) (i * 40503u + 77);
    CK(cudaHostGetDevicePointer((void**) &dK, hK, 0)); CK(cudaHostGetDevicePointer((void**) &dV, hV, 0));
    __half *cK = dev<__half>((size_t) C * HD), *cV = dev<__half>((size_t) C * HD);
    int *tab = dev<int>(R), *own = dev<int>(C), *slot = dev<int>(ITOP);
    int2* ml = dev<int2>(ITOP);
    RowSt* st = dev<RowSt>(1);
    CK(cudaMemset(tab, 255, (size_t) R * 4)); CK(cudaMemset(own, 255, (size_t) C * 4));
    std::vector<int> cur((size_t) R);
    for (int i = 0; i < R; ++i) cur[(size_t) i] = i;
    std::shuffle(cur.begin(), cur.end(), rng);
    std::vector<__half> ck((size_t) C * HD), cv((size_t) C * HD);
    int tb = 0;
    float tm[4] = {};
    const int turn[4] = {2048, 1024, 512, 256};   // of the list's rows new each token
    for (int it = 0; it < 240; ++it) {
        const int q = it / 60, k = turn[q];
        for (int i = 0; i < k; ++i) std::swap(cur[(size_t) (rng() % ITOP)], cur[(size_t) (ITOP + rng() % (it % 3 ? 9000 : R - ITOP))]);
        std::vector<int> l(cur.begin(), cur.begin() + ITOP), s(ITOP);
        std::sort(l.begin(), l.end());
        CK(cudaMemcpy(l1, l.data(), ITOP * 4, cudaMemcpyHostToDevice));
        tm[q] += ms(nullptr, 1, [&] {
            k_row_map<<<1, 1024>>>(l1, tab, own, C, ITOP, st, slot, ml, true);
            k_row_in<<<ITOP / 4, 256>>>(ml, st, dK, dV, cK, cV);
        });
        if (it % 10 == 9) {   // every slot of the list holds its position's row
            CK(cudaMemcpy(s.data(), slot, ITOP * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ck.data(), cK, ck.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cv.data(), cV, cv.size() * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < ITOP; ++i)
                if (s[i] < 0 || s[i] >= C || memcmp(&ck[(size_t) s[i] * HD], uK + (size_t) l[i] * HD, HD * 2) || memcmp(&cv[(size_t) s[i] * HD], uV + (size_t) l[i] * HD, HD * 2)) ++tb;
        }
        if (it % 60 == 59) {
            RowSt h; CK(cudaMemcpy(&h, st, sizeof h, cudaMemcpyDeviceToHost));
            printf("rows: %4d swapped a token: %6.0f fetched, %7.1f us\n", k, (double) h.missed / (h.used / ITOP), tm[q] * 1e3 / 60);
            CK(cudaMemset(&st->used, 0, 16));
        }
    }
    printf("rows: %d wrong of %d checked\n", tb, 24 * ITOP);
    RowSt z{0, ITOP, 0, 0}; CK(cudaMemcpy(st, &z, sizeof z, cudaMemcpyHostToDevice));
    std::vector<int2> m2(ITOP);
    for (int i = 0; i < ITOP; ++i) m2[(size_t) i] = make_int2((int) (rng() % R), i);
    CK(cudaMemcpy(ml, m2.data(), ITOP * 8, cudaMemcpyHostToDevice));
    for (int k : {2048, 1024, 512, 128, 0}) {
        z.miss = k; CK(cudaMemcpy(st, &z, sizeof z, cudaMemcpyHostToDevice));
        const float x = ms(nullptr, 40, [&] { k_row_in<<<ITOP / 4, 256>>>(ml, st, dK, dV, cK, cV); });
        printf("  k_row_in of %4d rows %7.1f us (%.1f GB/s)\n", k, x * 1e3, k * 1024.0 / x / 1e6);
    }
    ms("k_row_map, no row missing", 40, [&] { k_row_map<<<1, 1024>>>(l1, tab, own, C, ITOP, st, slot, ml, true); });
    ms("a block's K rows over DMA (400 MB)", 1, [&] { CK(cudaMemcpyAsync(cK, hK, (size_t) C * HD * 2, cudaMemcpyHostToDevice, 0)); });
    return bad || tb;
}
