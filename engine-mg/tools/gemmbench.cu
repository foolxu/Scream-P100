// gemmbench.cu (20 Dec 2026): times engine-mg's reading product (k_gemm, mg_pf.cuh) alone on card 0, on random Q4_K weights of the
// engine's shapes and a chunk of f16 tokens, with variants that remove one cost each (for analysis; B, C, D compute wrong numbers):
//   A  k_gemm<DenseK, 256, 16, 8, 8>          the engine's default (tile 4)
//   B  A with the f16 -> f32 folds only at the end
//   C  f16 weights in memory, no Q4_K decoding (DenseH: a unit's 16 halves loaded twice)
//   D  C and B: the MAC loop with its shared memory alone
//   E  k_gemm<DenseK, 128, 8, 8, 4>           q4e's tile (2)
//   nvcc -O3 -std=c++17 -arch=sm_60 -DMG_PF3_BENCH -I../src -o gemmbench gemmbench.cu ; ./gemmbench [T] [reps]
#include <cstring>
#include <vector>

#include "mg_pf.cuh"
#include <cublas_v2.h>

using namespace mg;

namespace mg {
// f16 weights [M][K]: a unit's first 16 values (2 uint4) stand for all 32 (timing only)
struct DenseH {
    const __half* W;
    int M, K;
    const __half* X;
    int ldx, T;
    float* Y;
    int ldy;
    struct Tile {
        int r0, t0, nt;
    };
    template <int BM, int BT>
    __device__ bool setup(Tile& c) const {
        c.r0 = blockIdx.x * BM;
        c.t0 = blockIdx.y * BT;
        c.nt = min(BT, T - c.t0);
        return c.nt > 0;
    }
    __device__ void wload(const Tile& c, int lr, int h, int k0, Raw& r) const {
        const __half* row = W + (size_t) min(c.r0 + lr, M - 1) * K + k0 + 16 * h;
        r.a = __ldg((const uint4*) row);
        r.c = __ldg((const uint4*) (row + 8));
    }
    __device__ void wdec(const Tile&, const Raw& r, int, int, uint4* o) const { o[0] = r.a, o[1] = r.c, o[2] = r.a, o[3] = r.c; }
    __device__ const uint4* xrow(const Tile& c, int tl) const { return tl < c.nt ? (const uint4*) (X + (size_t) (c.t0 + tl) * ldx) : nullptr; }
    template <int TL, int RL>
    __device__ void epi(const Tile& c, int tl0, int lr0, const float (&s)[TL][RL]) const {
#pragma unroll
        for (int i = 0; i < TL; ++i) {
            if (tl0 + i >= c.nt) break;
            float* y = Y + (size_t) (c.t0 + tl0 + i) * ldy + c.r0 + lr0;
#pragma unroll
            for (int r = 0; r < RL; ++r)
                if (c.r0 + lr0 + r < M) y[r] = s[i][r];
        }
    }
};
}  // namespace mg

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, reps = argc > 2 ? std::atoi(argv[2]) : 5;
    CK(cudaSetDevice(0));
    struct Shape {
        const char* name;
        int M, nb;
    } shapes[] = {{"qkvg", 2 * QC + 2 * HD, NBN}, {"gu", 2 * FFC, NBN}, {"down", N, NBD}};
    uint64_t st = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() { st = st * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (st >> 33); };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (auto& s : shapes) {
        const int K = s.nb * QK;
        const size_t qbytes = (size_t) s.M * s.nb * QB;
        std::vector<uint8_t> hq(qbytes);
        for (size_t i = 0; i < qbytes; i += 4) {
            const uint32_t v = rnd();
            std::memcpy(&hq[i], &v, 4);
        }
        for (size_t b = 0; b < qbytes; b += QB) {
            const uint16_t d = 0x1C00 + (rnd() & 0x3FF), dm = 0x1800 + (rnd() & 0x3FF);
            std::memcpy(&hq[b], &d, 2);
            std::memcpy(&hq[b + 2], &dm, 2);
        }
        std::vector<__half> hx((size_t) T * K), hw((size_t) s.M * K);
        for (auto& v : hx) v = __float2half(((int) (rnd() % 2001) - 1000) / 500.f);
        for (auto& v : hw) v = __float2half(((int) (rnd() % 2001) - 1000) / 20000.f);
        uint8_t* Wq;
        __half *Wh, *X;
        float* Y;
        CK(cudaMalloc(&Wq, qbytes));
        CK(cudaMalloc(&Wh, hw.size() * 2));
        CK(cudaMalloc(&X, hx.size() * 2));
        CK(cudaMalloc(&Y, (size_t) T * s.M * 4));
        CK(cudaMemcpy(Wq, hq.data(), qbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(Wh, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        const DenseK pk{Wq, s.M, K, s.nb, X, K, T, Y, s.M};
        const DenseH ph{Wh, s.M, K, X, K, T, Y, s.M};
        const dim3 g4(cdiv(s.M, 128), cdiv(T, 128)), g2(cdiv(s.M, 64), cdiv(T, 64));
        auto time = [&](auto launch) {
            launch();
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) launch();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / reps;
        };
        const double flop = 2.0 * s.M * (double) K * T;
        const float tA = time([&]() { k_gemm<DenseK, 256, 16, 8, 8><<<g4, 256>>>(pk); });
        const float tB = time([&]() { k_gemm<DenseK, 256, 16, 8, 8, 100000><<<g4, 256>>>(pk); });
        const float tC = time([&]() { k_gemm<DenseH, 256, 16, 8, 8><<<g4, 256>>>(ph); });
        const float tD = time([&]() { k_gemm<DenseH, 256, 16, 8, 8, 100000><<<g4, 256>>>(ph); });
        const float tE = time([&]() { k_gemm<DenseK, 128, 8, 8, 4><<<g2, 128>>>(pk); });
        static cublasHandle_t hb = nullptr;
        if (!hb) cublasCreate(&hb);
        __half* Yh;
        CK(cudaMalloc(&Yh, (size_t) T * s.M * 2));
        const __half one = __float2half(1.f), zero = __float2half(0.f);
        const float onef = 1.f, zerof = 0.f;
        const float tF = time([&]() { cublasHgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, s.M, T, K, &one, Wh, K, X, K, &zero, Yh, s.M); });
        const float tG = time([&]() { cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, s.M, T, K, &onef, Wh, CUDA_R_16F, K, X, CUDA_R_16F, K, &zerof, Y, CUDA_R_32F, s.M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); });
        CK(cudaFree(Yh));
        std::printf("%-5s M %5d K %5d T %d:", s.name, s.M, K, T);
        const char* nm[] = {"A", "B nofold", "C f16w", "D f16w nofold", "E tile2", "F cublasHgemm", "G cublas f32acc"};
        const float tt[] = {tA, tB, tC, tD, tE, tF, tG};
        for (int i = 0; i < 7; ++i) std::printf(" | %s %.2f ms %.2f TF", nm[i], tt[i], flop / tt[i] / 1e9);
        std::printf("\n");
        CK(cudaFree(Wq));
        CK(cudaFree(Wh));
        CK(cudaFree(X));
        CK(cudaFree(Y));
    }
    return 0;
}
