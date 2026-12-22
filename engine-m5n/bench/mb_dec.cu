// mb_dec.cu (21 Dec 2026): one written token's attention layer deep in the context on one P100, as attn_mixer runs it past ITOP:
//   old: k_idx_score, the topk2 flags (k_topk_hist / k_topk_sel x 3, k_topk_flag2, k_topk_ties), k_attn_sc + k_attn_v
//   new: k_idx_score_T3 (one query), the same flags, k_flag_cnt + k_flag_list, k_attn_scl + k_attn_vl
// Checks the scores, the list against the flags and the attention output bit for bit, and times each part.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_dec bench/mb_dec.cu && ./mb_dec N [REPS]
#include "../src/m5n_pf.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

using namespace m5n;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 220000;
    const int reps = argc > 2 ? atoi(argv[2]) : 20;
    const int ctx = n + 64;
    std::mt19937 rng(4321);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hki((size_t) n * ID), hk((size_t) n * HD), hv((size_t) n * HD);
    for (auto& x : hki) x = __float2half(nd(rng));
    for (auto& x : hk) x = __float2half(nd(rng));
    for (auto& x : hv) x = __float2half(nd(rng));
    std::vector<float> hq(IH * ID), hw(IH), hay(AROWS_C);
    for (auto& x : hq) x = 0.08f * nd(rng);
    for (auto& x : hw) x = std::fabs(nd(rng));
    for (auto& x : hay) x = 0.3f * nd(rng);
    __half *Ki, *Kc, *Vc;
    float *q, *w, *ay, *sc1, *sc3, *scA, *pmax, *ao1, *ao2, *ao3, *sums;
    uint8_t* flag;
    TopkSt* tk;
    int *cnt, *list;
    CK(cudaMalloc(&Ki, hki.size() * 2)); CK(cudaMalloc(&Kc, hk.size() * 2)); CK(cudaMalloc(&Vc, hv.size() * 2));
    CK(cudaMalloc(&q, hq.size() * 4)); CK(cudaMalloc(&w, hw.size() * 4)); CK(cudaMalloc(&ay, hay.size() * 4));
    CK(cudaMalloc(&sc1, (size_t) ctx * 4)); CK(cudaMalloc(&sc3, (size_t) ctx * 4)); CK(cudaMalloc(&scA, (size_t) QHC * ctx * 4));
    CK(cudaMalloc(&pmax, (size_t) QHC * std::max(ctx / AKB + 1, ITOP / AKL) * 4)); CK(cudaMalloc(&ao1, QHC * HD * 4)); CK(cudaMalloc(&ao2, QHC * HD * 4)); CK(cudaMalloc(&ao3, QHC * HD * 4)); CK(cudaMalloc(&sums, QHC * 4));
    CK(cudaMalloc(&flag, ctx)); CK(cudaMalloc(&tk, sizeof(TopkSt))); CK(cudaMalloc(&cnt, 112 * 4)); CK(cudaMalloc(&list, ITOP * 4));
    CK(cudaMemcpy(Ki, hki.data(), hki.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(Kc, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(Vc, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ay, hay.data(), hay.size() * 4, cudaMemcpyHostToDevice));
    const float wscale = 1.f / sqrtf((float) (IH * ID));
    const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
    const int nb = (n + AKB - 1) / AKB;
    auto score_old = [&] { k_idx_score<<<(n + 7) / 8, 256>>>(q, w, wscale, Ki, n, sc1); };
    auto score_new = [&] { k_idx_score_T3<<<dim3((n + IK3 - 1) / IK3, 1), IK3>>>(q, w, wscale, Ki, n - 1, 0, 1, sc3, ctx); };
    auto flags = [&] {
        CK(cudaMemsetAsync(tk, 0, sizeof(TopkSt)));
        for (int j = 0; j < 3; ++j) {
            k_topk_hist<<<nbk, 256>>>(sc1, n, tk, j);
            k_topk_sel<<<1, 1024>>>(tk, ITOP, j);
        }
        k_topk_flag2<<<nbk, 256>>>(sc1, n, tk, flag);
        k_topk_ties<<<1, 1024>>>(sc1, n, tk, flag);
    };
    auto attn_old = [&] {
        k_attn_sc<<<nb, 256>>>(ay, Kc, n, flag, scA, ctx, 1.f / 16.f, pmax);
        k_attn_v<<<QHC, 256>>>(Vc, n, scA, ctx, pmax, nb, ao1);
    };
    auto attn_new = [&] {
        k_flag_cnt<<<nbs, 256>>>(flag, n, seg, cnt);
        k_flag_list<<<nbs, 256>>>(flag, n, seg, cnt, list);
        k_attn_scl<<<ITOP / AKL, 256>>>(ay, Kc, list, scA, 1.f / 16.f, pmax);
        k_attn_vl<<<QHC, 256>>>(Vc, list, scA, pmax, ITOP / AKL, ao2);
    };
    auto attn_new2 = [&] {
        k_flag_cnt<<<nbs, 256>>>(flag, n, seg, cnt);
        k_flag_list<<<nbs, 256>>>(flag, n, seg, cnt, list);
        k_attn_scl<<<ITOP / AKL, 256>>>(ay, Kc, list, scA, 1.f / 16.f, pmax);
        k_attn_el<<<QHC, 256>>>(list, scA, pmax, ITOP / AKL, sums);
        k_attn_vx<<<HD / 32, 256>>>(Vc, list, scA, sums, ao3);
    };
    score_old(); score_new(); flags(); attn_old(); attn_new(); attn_new2();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<float> a1(n), a3(n), o1(QHC * HD), o2(QHC * HD), o3(QHC * HD);
    std::vector<uint8_t> fl(n);
    std::vector<int> li(ITOP);
    CK(cudaMemcpy(a1.data(), sc1, (size_t) n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a3.data(), sc3, (size_t) n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o1.data(), ao1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o2.data(), ao2, o2.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o3.data(), ao3, o3.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fl.data(), flag, n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(li.data(), list, ITOP * 4, cudaMemcpyDeviceToHost));
    std::vector<int> want;
    for (int p = 0; p < n; ++p) if (fl[p]) want.push_back(p);
    const bool list_ok = (int) want.size() == ITOP && !memcmp(want.data(), li.data(), ITOP * 4);
    printf("n %d: scores T3 %s k_idx_score, list %s the flags (%zu flagged), attention output vl %s, el+vx %s\n", n,
           memcmp(a1.data(), a3.data(), (size_t) n * 4) ? "DIFFER from" : "= ", list_ok ? "=" : "DIFFERS from", want.size(),
           memcmp(o1.data(), o2.data(), o1.size() * 4) ? "DIFFERS" : "the same bits", memcmp(o1.data(), o3.data(), o1.size() * 4) ? "DIFFERS" : "the same bits");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto timeit = [&](auto fn) {
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) fn();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.f * ms / reps;
    };
    const float ts1 = timeit(score_old), ts3 = timeit(score_new), tf = timeit(flags), ta1 = timeit(attn_old), ta2 = timeit(attn_new), ta3 = timeit(attn_new2);
    printf("  us a layer: scores %.0f -> %.0f, flags %.0f, attention %.0f -> %.0f (vl) / %.0f (el+vx); old %.0f, new %.0f (x8 layers: %.2f -> %.2f ms a token)\n",
           ts1, ts3, tf, ta1, ta2, ta3, ts1 + tf + ta1, ts3 + tf + ta3, 8e-3 * (ts1 + tf + ta1), 8e-3 * (ts3 + tf + ta3));
    return 0;
}
