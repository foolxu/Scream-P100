// mb_idx.cu (21 Dec 2026): the indexer of a chunk's read deep in the context on one P100: k_idx_score_T2 (the engine's), the new
// k_idx_score_T3 (a thread a key) and k_topk_list_T, as chunk_layer runs them (P.nq queries a launch over a chunk of T tokens at
// p0). Checks that T3 gives the same bits as T2 and times each.
// k_topk_list_T2 (one pass over a sample's candidates) is checked against k_topk_list_T list for list; QUANT > 0 rounds the
// scores down to multiples of QUANT first (many ties: the quota and the fallback).
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_idx bench/mb_idx.cu && ./mb_idx P0 [T] [NQ] [REPS] [QUANT]
#include "../src/m5n_pf.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

using namespace m5n;

__global__ void k_quant(float* s, size_t n, float q) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) s[i] = floorf(s[i] / q) * q;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int p0 = argc > 1 ? atoi(argv[1]) : 200000;
    const int T = argc > 2 ? atoi(argv[2]) : 2048;
    const int NQ = argc > 3 ? atoi(argv[3]) : 32;
    const int reps = argc > 4 ? atoi(argv[4]) : 1;
    const float quant = argc > 5 ? atof(argv[5]) : 0.f;
    const int ctx = p0 + T + 64;
    const size_t nk = (size_t) p0 + T;
    printf("p0 %d, T %d, nq %d, ctx %d\n", p0, T, NQ, ctx);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> hk(nk * ID);
    for (auto& x : hk) x = __float2half(nd(rng));
    std::vector<float> hq((size_t) T * IH * ID), hw((size_t) T * IH);
    for (auto& x : hq) x = 0.08f * nd(rng);
    for (auto& x : hw) x = nd(rng);
    __half* Ki; float *q, *w, *s2, *s3; int *list, *list2; unsigned* cand;
    CK(cudaMalloc(&Ki, nk * ID * 2));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&w, hw.size() * 4));
    CK(cudaMalloc(&s2, (size_t) NQ * ctx * 4));
    CK(cudaMalloc(&s3, (size_t) NQ * ctx * 4));
    CK(cudaMalloc(&list, (size_t) T * ITOP * 4));
    CK(cudaMalloc(&list2, (size_t) T * ITOP * 4));
    CK(cudaMalloc(&cand, (size_t) NQ * 2 * TKC * 4));
    CK(cudaMemset(list, 0xff, (size_t) T * ITOP * 4));
    CK(cudaMemset(list2, 0xee, (size_t) T * ITOP * 4));
    CK(cudaMemcpy(Ki, hk.data(), nk * ID * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    const float wscale = 1.f / sqrtf((float) (IH * ID));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // bits: T2 against T3 over every launch of the chunk
    size_t diff = 0, cmpd = 0;
    std::vector<float> a2, a3;
    for (int t0 = 0; t0 < T; t0 += NQ) {
        const int nq = std::min(NQ, T - t0), nmax = p0 + t0 + nq;
        CK(cudaMemset(s2, 0xff, (size_t) NQ * ctx * 4));
        CK(cudaMemset(s3, 0xff, (size_t) NQ * ctx * 4));
        k_idx_score_T2<<<dim3((nmax + 63) / 64, (nq + IQB - 1) / IQB), 256>>>(q, w, wscale, Ki, p0, t0, nq, s2, ctx);
        k_idx_score_T3<<<dim3((nmax + IK3 - 1) / IK3, (nq + IQ3 - 1) / IQ3), IK3>>>(q, w, wscale, Ki, p0, t0, nq, s3, ctx);
        CK(cudaGetLastError());
        if (quant > 0.f) k_quant<<<1024, 256>>>(s2, (size_t) NQ * ctx, quant);
        k_topk_list_T<<<nq, 1024>>>(s2, ctx, p0, t0, list);
        k_topk_list_T2<<<nq, 1024>>>(s2, ctx, p0, t0, list2, cand);
        CK(cudaGetLastError());
        if (t0 == 0 || t0 + nq >= T || t0 == (T / 2 / NQ) * NQ) {   // three launches compared in full
            a2.resize((size_t) nq * ctx), a3.resize((size_t) nq * ctx);
            CK(cudaMemcpy(a2.data(), s2, a2.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(a3.data(), s3, a3.size() * 4, cudaMemcpyDeviceToHost));
            for (int a = 0; a < nq; ++a) {
                const int n = p0 + t0 + a + 1;
                diff += memcmp(&a2[(size_t) a * ctx], &a3[(size_t) a * ctx], (size_t) n * 4) != 0;
                cmpd += n;
            }
        }
    }
    CK(cudaDeviceSynchronize());
    printf("bits: %s (%zu scores in 3 launches compared, %zu queries differ)\n", diff ? "DIFFER" : "the same", cmpd, diff);
    {
        std::vector<int> l1((size_t) T * ITOP), l2((size_t) T * ITOP);
        CK(cudaMemcpy(l1.data(), list, l1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(l2.data(), list2, l2.size() * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0, first = (size_t) -1;
        for (int t = 0; t < T; ++t)
            if (p0 + t + 1 > ITOP && memcmp(&l1[(size_t) t * ITOP], &l2[(size_t) t * ITOP], ITOP * 4)) { ++bad; if (first == (size_t) -1) first = t; }
        printf("lists: %s (%zu of %d tokens differ%s)\n", bad ? "DIFFER" : "the same", bad, T, bad ? ", first shown below" : "");
        if (bad) { for (int i = 0; i < 8; ++i) printf("  %d/%d", l1[first * ITOP + i], l2[first * ITOP + i]); printf("\n"); }
    }
    auto timeit = [&](int which) {
        float best = 1e30f;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0));
            for (int t0 = 0; t0 < T; t0 += NQ) {
                const int nq = std::min(NQ, T - t0), nmax = p0 + t0 + nq;
                if (which == 2)
                    k_idx_score_T2<<<dim3((nmax + 63) / 64, (nq + IQB - 1) / IQB), 256>>>(q, w, wscale, Ki, p0, t0, nq, s2, ctx);
                else if (which == 3)
                    k_idx_score_T3<<<dim3((nmax + IK3 - 1) / IK3, (nq + IQ3 - 1) / IQ3), IK3>>>(q, w, wscale, Ki, p0, t0, nq, s3, ctx);
                else if (which == 4)
                    k_topk_list_T<<<nq, 1024>>>(s2, ctx, p0, t0, list);
                else
                    k_topk_list_T2<<<nq, 1024>>>(s2, ctx, p0, t0, list2, cand);
            }
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        return best;
    };
    const float t2 = timeit(2), t3 = timeit(3), tk = timeit(4), tk2 = timeit(5);
    const double pairs = (double) T * p0 + (double) T * (T + 1) / 2;
    printf("chunk of %d at %d: score T2 %.1f ms (%.2f Gpair/s), T3 %.1f ms (%.2f Gpair/s), topk_list %.1f ms, T2 %.1f ms\n", T, p0, t2,
           pairs / t2 / 1e6, t3, pairs / t3 / 1e6, tk, tk2);
    {   // 21 Dec (night): k_idx_score_H (half2) against T3: the time, the scores' difference, how many of the top-ITOP lists' positions move
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int t0 = 0, nq = std::min(NQ, T), nmax = p0 + t0 + nq;
        const dim3 g((nmax + IK3 - 1) / IK3, (nq + IQ3 - 1) / IQ3);
        std::vector<float> x((size_t) ctx * nq), y(x.size());
        k_idx_score_T3<<<g, IK3>>>(q, w, wscale, Ki, p0, t0, nq, s3, ctx);
        CK(cudaMemcpy(x.data(), s3, x.size() * 4, cudaMemcpyDeviceToHost));
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            CK(cudaEventRecord(e0));
            for (int r = 0; r < 8; ++r) {
                if (v == 0) k_idx_score_T3<<<g, IK3>>>(q, w, wscale, Ki, p0, t0, nq, s3, ctx);
                else k_idx_score_H<<<g, IK3>>>(q, w, wscale, Ki, p0, t0, nq, s3, ctx);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms[v], e0, e1));
        }
        CK(cudaMemcpy(y.data(), s3, y.size() * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0;
        for (int a = 0; a < nq; ++a)
            for (int p = 0; p <= p0 + a; ++p) {
                const double u = x[(size_t) a * ctx + p], z = y[(size_t) a * ctx + p];
                se += (u - z) * (u - z), sr += u * u;
            }
        printf("k_idx_score_H: %.2f ms against T3's %.2f for %d queries; rms error %.1e of the rms score (%s)\n", ms[1] / 8, ms[0] / 8, nq, std::sqrt(se / sr),
               cudaGetErrorString(cudaGetLastError()));
    }
    return 0;
}
