// mb_pol.cu: does cublasSgemm(rows x cols, T tokens) give the same bits as two calls over halves of the tokens?
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
    cublasHandle_t cb; cublasCreate(&cb);
    std::mt19937 g(3); std::normal_distribution<float> nd(0.f, 1.f);
    const int C = 3072, T = 4096;
    for (int R : {512, 768, 3072, 9264}) {
        std::vector<float> w((size_t) R * C), x((size_t) T * C), a((size_t) T * R), b(a.size());
        for (float& e : w) e = 0.02f * nd(g);
        for (float& e : x) e = nd(g);
        float *dw, *dx, *dy; cudaMalloc(&dw, w.size() * 4); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, a.size() * 4);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        const float one = 1, zero = 0;
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, dw, C, dx, C, &zero, dy, R);
        cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost);
        for (int S : {2, 4}) {
            const int n = T / S;
            for (int s = 0; s < S; ++s) cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, n, C, &one, dw, C, dx + (size_t) s * n * C, C, &zero, dy + (size_t) s * n * R, R);
            cudaMemcpy(b.data(), dy, b.size() * 4, cudaMemcpyDeviceToHost);
            size_t diff = 0; double e = 0, z = 0;
            for (size_t i = 0; i < a.size(); ++i) diff += memcmp(&a[i], &b[i], 4) != 0, e += (double) (a[i] - b[i]) * (a[i] - b[i]), z += (double) a[i] * a[i];
            printf("%d x %d, %d tokens in %d parts: %.2f %% of the values differ, rms %.2e of the values\n", R, C, T, S, 100.0 * diff / a.size(), sqrt(e / z));
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }
}
