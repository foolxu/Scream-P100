// gemm2bench.cu (21 Dec 2026): reading's products on real matrices (layer 7) and 1024 tokens: k_gemm (ggml rows / IL32) and k_gemm2's tiles.
// error: against k_gemm; the f32 reference is one-token k_mv2 (DT 1) on 8 of the tokens
#include "gguf_min.hpp"
#include "mg_pf2.cuh"
#include "mg_lr.cuh"
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace mg;
int main(int argc, char** argv) {
    q4e::GgufMin g(argv[1]);
    const int T = argc > 2 ? std::atoi(argv[2]) : 1024, reps = 6;
    CK(cudaSetDevice(0));
    struct Sh { const char* name; std::vector<const char*> n; std::vector<int> rows; int M, nb; };
    std::vector<Sh> sh = {{"qkvg", {"blk.7.attn_q.weight", "blk.7.attn_k.weight", "blk.7.attn_v.weight", "blk.7.attn_gate.weight"}, {QC, HD, HD, QC}, 2 * QC + 2 * HD, NBN},
                          {"o", {"blk.7.attn_output.weight"}, {N}, N, NBO},
                          {"gu", {"blk.7.ffn_gate.weight", "blk.7.ffn_up.weight"}, {FFC, FFC}, 2 * FFC, NBN},
                          {"down", {"blk.7.ffn_down.weight"}, {N}, N, NBD}};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double tot[8] = {};
    const char* nm[8] = {"k_gemm rows", "k_gemm IL32", "2: 4x16", "2: 8x8", "2: 4x16 4w", "2: 4x24", "2: 4x16 nofold", ""};
    for (auto& s : sh) {
        const int K = s.nb * QK;
        std::vector<uint8_t> h, hi;
        for (size_t i = 0; i < s.n.size(); ++i) {
            const auto& t = g.t(s.n[i]);
            const size_t rb = (size_t) (t.ne[0] / QK) * QB;
            for (int r = 0; r < s.rows[i]; ++r) h.insert(h.end(), t.data + rb * r, t.data + rb * r + (size_t) s.nb * QB);
        }
        hi.resize(h.size());
        to_il32(h.data(), s.M, s.nb, hi.data());
        uint8_t *W, *WI;
        CK(cudaMalloc((void**) &W, h.size()));
        CK(cudaMalloc((void**) &WI, h.size()));
        CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(WI, hi.data(), h.size(), cudaMemcpyHostToDevice));
        std::vector<__half> hx((size_t) T * K);
        std::vector<float> fx((size_t) 8 * K);
        for (size_t i = 0; i < hx.size(); ++i) {
            const float v = nd(rng);
            hx[i] = __float2half(v);
            if (i < fx.size()) fx[i] = __half2float(hx[i]);
        }
        __half* X;
        float *Y, *R, *FX;
        CK(cudaMalloc((void**) &X, hx.size() * 2));
        CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**) &FX, fx.size() * 4));
        CK(cudaMemcpy(FX, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**) &Y, (size_t) T * s.M * 4));
        CK(cudaMalloc((void**) &R, (size_t) 8 * s.M * 4));
        for (int t = 0; t < 8; ++t) k_mv2<32, 0, 1><<<(s.M + 127) / 128, 1024, mv_smem(s.nb, 1)>>>(W, s.M, s.nb, FX + (size_t) t * K, R + (size_t) t * s.M, 4, nullptr, 0);
        std::vector<float> hr((size_t) 8 * s.M), hy(hr.size());
        CK(cudaMemcpy(hr.data(), R, hr.size() * 4, cudaMemcpyDeviceToHost));
        const DenseKT<false> p0{W, s.M, K, s.nb, X, K, T, Y, s.M};
        const DenseKT<true> p1{WI, s.M, K, s.nb, X, K, T, Y, s.M};
        const double flop = 2.0 * s.M * (double) K * T;
        std::printf("%-5s", s.name);
        for (int v = 0; v < 7; ++v) {
            auto f = [&]() {
                switch (v) {
                    case 0: k_gemm<DenseKT<false>, 256, 16, 8, 8><<<dim3(cdiv(s.M, 128), cdiv(T, 128)), 256>>>(p0); break;
                    case 1: k_gemm<DenseKT<true>, 256, 16, 8, 8><<<dim3(cdiv(s.M, 128), cdiv(T, 128)), 256>>>(p1); break;
                    case 2: k_gemm2<DenseKT<true>, 4, 16><<<dim3(cdiv(s.M, 128), cdiv(T, 128)), 256>>>(p1); break;
                    case 3: k_gemm2<DenseKT<true>, 8, 8><<<dim3(cdiv(s.M, 256), cdiv(T, 64)), 256>>>(p1); break;
                    case 4: k_gemm2<DenseKT<true>, 4, 16, 4><<<dim3(cdiv(s.M, 128), cdiv(T, 64)), 128>>>(p1); break;
                    case 5: k_gemm2<DenseKT<true>, 4, 24><<<dim3(cdiv(s.M, 128), cdiv(T, 192)), 256>>>(p1); break;
                    default: k_gemm2<DenseKT<true>, 4, 16, 8, 100000><<<dim3(cdiv(s.M, 128), cdiv(T, 128)), 256>>>(p1); break;
                }
            };
            f();
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) f();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            ms /= reps;
            CK(cudaMemcpy(hy.data(), Y, hy.size() * 4, cudaMemcpyDeviceToHost));
            double e = 0, n = 0;
            for (size_t i = 0; i < hy.size(); ++i) e += (double) (hy[i] - hr[i]) * (hy[i] - hr[i]), n += (double) hr[i] * hr[i];
            std::printf(" | %s %.2f ms %.2f TF err %.1e", nm[v], ms, flop / ms / 1e9, std::sqrt(e / n));
            std::fflush(stdout);
            tot[v] += ms;
        }
        std::printf("\n");
        for (void* q : {(void*) W, (void*) WI, (void*) X, (void*) FX, (void*) Y, (void*) R}) CK(cudaFree(q));
    }
    for (int v = 0; v < 7; ++v) std::printf("%-15s %.2f ms a layer, x%.3f\n", nm[v], tot[v], tot[0] / tot[v]);
}
