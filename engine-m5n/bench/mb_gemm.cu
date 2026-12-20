// mb_gemm.cu (19 Dec 2026): a chunk's biggest GEMM (GDP's gw: 9264 x 3072, 1024 tokens) on one P100 through cuBLAS four ways:
// Sgemm (f32, the exact read), Hgemm (f16 in, f16 sums), GemmEx f16 in / f32 out with f32 compute and with COMPUTE_32F_FAST_16F.
// TFLOPS and the largest relative difference from Sgemm.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_gemm bench/mb_gemm.cu -lcublas && CUDA_VISIBLE_DEVICES=0 ./mb_gemm
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void k_f2h(const float* a, __half* b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = __float2half(a[i]);
}
__global__ void k_h2f(const __half* a, float* b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = __half2float(a[i]);
}

int main() {
    const int M = 9264, K = 3072, T = 1024;
    const int iters = getenv("ITERS") ? atoi(getenv("ITERS")) : 20;
    std::vector<float> hw((size_t) M * K), hx((size_t) T * K);
    srand(1);
    for (auto& v : hw) v = (rand() / (float) RAND_MAX - 0.5f) * 0.05f;
    for (auto& v : hx) v = (rand() / (float) RAND_MAX - 0.5f) * 2.f;
    float *w, *x, *y, *yr, *yf;
    __half *wh, *xh, *yh;
    cudaMalloc(&w, hw.size() * 4), cudaMalloc(&x, hx.size() * 4), cudaMalloc(&y, (size_t) M * T * 4), cudaMalloc(&yr, (size_t) M * T * 4);
    cudaMalloc(&yf, (size_t) M * T * 4);
    cudaMalloc(&wh, hw.size() * 2), cudaMalloc(&xh, hx.size() * 2), cudaMalloc(&yh, (size_t) M * T * 2);
    cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    k_f2h<<<1024, 256>>>(w, wh, hw.size());
    k_f2h<<<1024, 256>>>(x, xh, hx.size());
    cublasHandle_t cb;
    cublasCreate(&cb);
    const float one = 1.f, zero = 0.f;
    const __half hone = __float2half(1.f), hzero = __float2half(0.f);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    std::vector<float> ref((size_t) M * T), got((size_t) M * T);
    for (int v = 0; v < 4; ++v) {
        auto run = [&]() {
            if (v == 0) cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, w, K, x, K, &zero, y, M);
            if (v == 1) cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &hone, wh, K, xh, K, &hzero, yh, M);
            if (v == 2) cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, wh, CUDA_R_16F, K, xh, CUDA_R_16F, K, &zero, y, CUDA_R_32F, M,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (v == 3) cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, wh, CUDA_R_16F, K, xh, CUDA_R_16F, K, &zero, y, CUDA_R_32F, M,
                                     CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT);
        };
        run();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) run();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        ms /= iters;
        if (v == 1) k_h2f<<<1024, 256>>>(yh, y, (size_t) M * T);
        cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
        if (v == 0) ref = got;
        double mx = 0, sum = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + 1e-2);
            mx = std::max(mx, d), sum += d;
        }
        const char* name[] = {"Sgemm f32", "Hgemm f16", "GemmEx f16 in, f32 compute", "GemmEx f16 in, 32F_FAST_16F"};
        std::printf("%-30s %7.3f ms  %5.2f TFLOPS  rel diff max %.2e mean %.2e  (%s)\n", name[v], ms, 2.0 * M * K * T / (ms * 1e9), mx,
                    sum / got.size(), cudaGetErrorString(cudaGetLastError()));
    }
    return 0;
}
