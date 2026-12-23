// mb_blk.cu (23 Dec 2026): a chunk's dense products in blocks of few warps. k_gemm_half's blocks of 256 threads stand still at every barrier unless a
// second one fits beside them, and read 12 words of shared memory for 32 HFMA2. Here 1, 2 or 4 warps a block, 8 tokens x 8 rows a lane (16 words
// for 64 HFMA2), f32 sums every 256 columns; five or more blocks an SM. Prints ms, TFLOPS and the relative difference from cuBLAS's Sgemm.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_blk bench/mb_blk.cu -lcublas && ./mb_blk [T=4096]
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)

// NT threads; BT tokens x BR rows a block, TL tokens x RL rows a lane ((BT / TL) (BR / RL) = NT); CS columns a step. x's pairs as k_rows_half<1> has them
// LAY 0: a word is (pair k, row r): ws[k][r]; LD 4: read 4 rows at once, 2: 2 at once
// ABL leaves a piece out (timing only): 1 products, 2 shared loads, 4 global loads, 8 decode and shared stores, 16 barriers
template <int NT, int BT, int BR, int TL, int RL, int CS, int LD, int F32, int ABL = 0>
__global__ void __launch_bounds__(NT) k_blk(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows, const __half* __restrict__ X,
                                            const float* __restrict__ xs, int T, float* __restrict__ Y, int ldy) {
    constexpr int KP = CS / 2, TG = BT / TL, RG = BR / RL, FL = (F32 > 1 ? F32 : 256) / CS;   // pairs a step, lane groups of tokens and of rows, steps a fold
    static_assert(TG * RG == NT, "tile");
    constexpr int WU = BR * (CS / 16), XU = BT * (CS / 8);                  // a step's 16-byte loads of weights and of x
    constexpr int WT = (WU + NT - 1) / NT, XT = (XU + NT - 1) / NT;
    __shared__ __align__(16) uint32_t ws[KP][BR + 4];
    __shared__ __align__(16) uint32_t xw[KP][BT + 4];
    const int tid = threadIdx.x, t0 = blockIdx.x * BT, r0 = blockIdx.y * BR, ns = ncols / CS;
    const int tg = tid / RG, rg = tid % RG;   // a warp: tokens groups NT / RG .. , all rows' groups
    const __half2 off = as_h2(0xe480e480u);   // -1152
    uint4 q[WT], x[XT];
    float d[WT];
    const uint4 *qp[WT], *xp[XT];
    const uint16_t* sp[WT];
#pragma unroll
    for (int j = 0; j < WT; ++j) {
        const int u = tid + j * NT, r = u / (CS / 16), h = u % (CS / 16);
        qp[j] = (const uint4*) (Q + (size_t) (r0 + r) * ncols) + h, sp[j] = S + (size_t) (r0 + r) * (ncols >> 5);
    }
#pragma unroll
    for (int j = 0; j < XT; ++j) {
        const int u = tid + j * NT, t = u / (CS / 8), h = u % (CS / 8);
        xp[j] = t0 + t < T ? (const uint4*) (X + (size_t) (t0 + t) * ncols) + h : nullptr, x[j] = make_uint4(0, 0, 0, 0);
    }
    auto fetch = [&](int s) {
#pragma unroll
        for (int j = 0; j < WT; ++j) {
            q[j] = __ldg(qp[j] + (size_t) s * (CS / 16));
            if (CS == 32 || !(s & 1)) d[j] = h16(sp[j] + (CS == 32 ? s : s >> 1));
        }
#pragma unroll
        for (int j = 0; j < XT; ++j) if (xp[j]) x[j] = __ldg(xp[j] + (size_t) s * (CS / 8));
    };
    __half2 acc[TL][RL], hi[TL][RL / 2];   // hi (F32 > 1: every F32 columns): two rows' sums of both halves in one register
    float sum[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int j = 0; j < RL / 2; ++j) hi[i][j] = as_h2(0u);
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int j = 0; j < RL; ++j) acc[i][j] = as_h2(0u), sum[i][j] = 0.f;
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        if (!(ABL & 16)) __syncthreads();
        if (!(ABL & 8))
#pragma unroll
        for (int j = 0; j < WT; ++j) {
            const int u = tid + j * NT, r = u / (CS / 16), h = u % (CS / 16);
            const __half2 e = __float2half2_rn(d[j] * GSC);
            const uint32_t v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ws[8 * h + 2 * i][r] = as_u32(__hmul2(__hadd2(as_h2((v[i] & 0x00ff00ffu) ^ 0x64806480u), off), e));
                ws[8 * h + 2 * i + 1][r] = as_u32(__hmul2(__hadd2(as_h2(((v[i] >> 8) & 0x00ff00ffu) ^ 0x64806480u), off), e));
            }
        }
        if (!(ABL & 8))
#pragma unroll
        for (int j = 0; j < XT; ++j) {
            const int u = tid + j * NT, t = u / (CS / 8), h = u % (CS / 8);
            uint32_t* o = &xw[4 * h][t];
            o[0] = x[j].x, o[BT + 4] = x[j].y, o[2 * (BT + 4)] = x[j].z, o[3 * (BT + 4)] = x[j].w;
        }
        if (!(ABL & 16)) __syncthreads();
        if (!(ABL & 4) && s + 1 < ns) fetch(s + 1);
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            uint32_t a[TL], b[RL];
            if (ABL & 2) {
#pragma unroll
                for (int i = 0; i < TL; ++i) a[i] = x[i % XT].x + i * T;
#pragma unroll
                for (int j = 0; j < RL; ++j) b[j] = q[0].x + j * nrows;
            } else if (LD == 4) {
#pragma unroll
                for (int i = 0; i < TL; i += 4) { const uint4 v = *(const uint4*) &xw[k][tg * TL + i]; a[i] = v.x, a[i + 1] = v.y, a[i + 2] = v.z, a[i + 3] = v.w; }
#pragma unroll
                for (int j = 0; j < RL; j += 4) { const uint4 v = *(const uint4*) &ws[k][rg * RL + j]; b[j] = v.x, b[j + 1] = v.y, b[j + 2] = v.z, b[j + 3] = v.w; }
            } else {
#pragma unroll
                for (int i = 0; i < TL; i += 2) { const uint2 v = *(const uint2*) &xw[k][tg * TL + i]; a[i] = v.x, a[i + 1] = v.y; }
#pragma unroll
                for (int j = 0; j < RL; j += 2) { const uint2 v = *(const uint2*) &ws[k][rg * RL + j]; b[j] = v.x, b[j + 1] = v.y; }
            }
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int j = 0; j < RL; ++j)
                    if (ABL & 1) acc[i][j] = i < RL && j == 0 ? as_h2(as_u32(acc[i][j]) ^ a[i] ^ b[i % RL]) : acc[i][j];
                    else acc[i][j] = __hfma2(as_h2(a[i]), as_h2(b[j]), acc[i][j]);
        }
        if (F32 > 1 && s % FL == FL - 1) {
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int j = 0; j < RL / 2; ++j) {
                    hi[i][j] = __hadd2(hi[i][j], __halves2half2(__hadd(__low2half(acc[i][2 * j]), __high2half(acc[i][2 * j])), __hadd(__low2half(acc[i][2 * j + 1]), __high2half(acc[i][2 * j + 1]))));
                    acc[i][2 * j] = acc[i][2 * j + 1] = as_h2(0u);
                }
        }
        if (F32 == 1 && s % FL == FL - 1)
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int j = 0; j < RL; ++j) sum[i][j] += __half2float(__hadd(__low2half(acc[i][j]), __high2half(acc[i][j]))), acc[i][j] = as_h2(0u);
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + tg * TL + i;
        if (t >= T) break;
        const float f = xs[t] * (1.f / GSC);
        float* o = Y + (size_t) t * ldy + r0 + rg * RL;
#pragma unroll
        for (int j = 0; j < RL; j += 4) {
            float r[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) r[c] = (F32 == 1 ? sum[i][j + c] : F32 ? __half2float((c & 1) ? __high2half(hi[i][(j + c) / 2]) : __low2half(hi[i][(j + c) / 2])) : h2sum(acc[i][j + c])) * f;
            *(float4*) (o + j) = make_float4(r[0], r[1], r[2], r[3]);
        }
    }
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 4096, C = 4096, R = 4096;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<int8_t> q((size_t) R * C);
    std::vector<uint16_t> s((size_t) R * C / 32);
    std::vector<float> wf((size_t) R * C), xf((size_t) T * C);
    for (auto& v : q) v = (int8_t) std::max(-127.f, std::min(127.f, nd(rng) * 40.f));
    for (auto& v : s) v = 0x0c00 + (rng() & 0x3ff);
    auto hf = [](uint16_t h) { return std::ldexp((float) ((h & 0x3ff) | 0x400), (int) (h >> 10) - 25); };
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = q[i] * hf(s[i / 32]);
    for (auto& v : xf) v = nd(rng);
    int8_t* Q; uint16_t* S; float *W, *Xf, *Y0, *Y, *xs, *xs2; __half *X;
    CK(cudaMalloc(&Q, q.size())); CK(cudaMalloc(&S, s.size() * 2)); CK(cudaMalloc(&W, wf.size() * 4)); CK(cudaMalloc(&Xf, xf.size() * 4));
    CK(cudaMalloc(&Y0, (size_t) T * R * 4)); CK(cudaMalloc(&Y, (size_t) T * R * 4)); CK(cudaMalloc(&xs, T * 4)); CK(cudaMalloc(&X, (size_t) (T + 256) * C * 2)); CK(cudaMalloc(&xs2, T * 4));
    CK(cudaMemcpy(Q, q.data(), q.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(S, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(W, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Xf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    k_rows_half<1><<<T, 256>>>(Xf, C, C, X, xs);
    cublasHandle_t h; cublasCreate(&h);
    const float one = 1.f, zero = 0.f;
    std::vector<float> y0((size_t) T * R), y((size_t) T * R);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto run = [&](const char* n, auto f, float* out) {
        CK(cudaMemset(out, 0, (size_t) T * R * 4)); f(); CK(cudaDeviceSynchronize());
        cudaEventRecord(a); for (int i = 0; i < 4; ++i) f(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 4;
        CK(cudaMemcpy(y.data(), out, y.size() * 4, cudaMemcpyDeviceToHost));
        if (out == Y0) y0 = y;
        double e = 0, z = 0;
        for (size_t i = 0; i < y.size(); i += 7) e += (double) (y[i] - y0[i]) * (y[i] - y0[i]), z += (double) y0[i] * y0[i];
        printf("%-58s %8.2f ms %6.2f TFLOPS  %.2e\n", n, ms, 2. * T * R * C / ms / 1e9, std::sqrt(e / z)), fflush(stdout);
    };
    run("cuBLAS Sgemm", [&] { cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, W, C, Xf, C, &zero, Y0, R); }, Y0);
    run("k_gemm_half (now)", [&] { k_gemm_half<<<dim3((T + GP - 1) / GP, R / TR, 1), 256>>>(Q, S, C, R, X, xs, T, Y, R, 0); }, Y);
#define V(NT, BT, BR, TL, RL, CS, LD, F32) \
    run("  " #NT " threads, " #BT " x " #BR ", lane " #TL " x " #RL ", step " #CS ", LDS " #LD " F32 " #F32, \
        [&] { k_blk<NT, BT, BR, TL, RL, CS, LD, F32><<<dim3((T + BT - 1) / BT, R / BR), NT>>>(Q, S, C, R, X, xs, T, Y, R); }, Y);
#define A(NT, BT, BR, TL, RL, CS, F32) \
    run("  " #NT " thr, " #BT " x " #BR ", " #TL " x " #RL ", step " #CS ", second sums every " #F32, \
        [&] { k_blk<NT, BT, BR, TL, RL, CS, 4, F32><<<dim3((T + BT - 1) / BT, R / BR), NT>>>(Q, S, C, R, X, xs, T, Y, R); }, Y);
#define B(BT, CS, MB) \
    run("  k_gemm8, " #BT " tokens, step " #CS ", " #MB " blocks an SM", [&] { k_gemm8<BT, CS, MB><<<dim3(R / BR8, (T + BT - 1) / BT, 1), BT>>>(Q, S, C, R, X, xs, 0, T, Y, R, 0); }, Y);
#if PART == 0
    B(128, 32, 1)
    B(128, 32, 3)
    B(128, 32, 4)
#else
    A(128, 128, 64, 8, 8, 32, 512)
    B(64, 16, 1)
    B(64, 16, 6)
    B(64, 16, 8)
    B(32, 16, 12)
#endif
}
