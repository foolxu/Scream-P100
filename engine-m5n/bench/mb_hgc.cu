// mb_hgc.cu (22 Dec 2026): the chunk's dense products in half2 with short chains (k_hgc of m5n_pf.cuh) against cuBLAS Hgemm (one long f16
// chain) and Sgemm: time and error (rms of the difference to Sgemm over the rms of the values)
//   nvcc -O3 -arch=sm_60 -std=c++17 -diag-suppress 177 -o mb_hgc bench/mb_hgc.cu -lcublas && ./mb_hgc [ROWS COLS TOKENS]
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__global__ void k_f(const __half* a, float* b, size_t n) { for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) b[i] = __half2float(a[i]); }
int main(int argc, char** argv) {
    const int R = argc > 1 ? atoi(argv[1]) : 9264, C = argc > 2 ? atoi(argv[2]) : 3072, T = argc > 3 ? atoi(argv[3]) : 4096;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> q((size_t) R * C);
    std::vector<uint16_t> s((size_t) R * C / 32);
    for (size_t b = 0; b < s.size(); ++b) {
        float v[32], m = 0;
        for (float& e : v) e = nd(g) * 0.02f, m = std::max(m, fabsf(e));
        { const __half h = __float2half(m / 127.f); memcpy(&s[b], &h, 2); }
        const float d = __half2float(*(__half*) &s[b]);
        for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::max(-127.f, std::min(127.f, roundf(v[j] / d)));
    }
    std::vector<float> xf((size_t) T * C);
    for (float& e : xf) e = nd(g) * (nd(g) > 2.5f ? 6.f : 1.f);
    int8_t* dq; uint16_t* ds; float *dx, *w32, *yr, *y32; __half *x16, *w16, *y16;
    const size_t nw = (size_t) R * C, ny = (size_t) T * R;
    CK(cudaMalloc(&dq, nw)); CK(cudaMalloc(&ds, s.size() * 2)); CK(cudaMalloc(&dx, xf.size() * 4)); CK(cudaMalloc(&w32, nw * 4)); CK(cudaMalloc(&yr, ny * 4)); CK(cudaMalloc(&y32, ny * 4));
    CK(cudaMalloc(&x16, xf.size() * 2)); CK(cudaMalloc(&w16, nw * 2)); CK(cudaMalloc(&y16, ny * 2));
    CK(cudaMemcpy(dq, q.data(), nw, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, s.data(), s.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    cublasHandle_t cb; cublasCreate(&cb);
    cudaStream_t st = 0;
    const unsigned gb = (unsigned) std::min<size_t>((nw + 255) / 256, 4096);
    k_rows_f16<<<4096, 256>>>(dx, C, C, T, x16);
    const double fl = 2.0 * T * R * C / 1e9;
    std::vector<float> a(ny), b(ny);
    const float one = 1, zero = 0; const __half h1 = __float2half(1.f), h0 = __float2half(0.f);
    auto med = [&](auto f) {
        std::vector<double> t; double t00 = now();
        for (int i = 0; i < 400 && (i < 5 || now() - t00 < 1200); ++i) { CK(cudaDeviceSynchronize()); const double a0 = now(); f(); CK(cudaDeviceSynchronize()); t.push_back(now() - a0); }
        std::sort(t.begin(), t.end()); return t[t.size() / 2];
    };
    auto rep = [&](const char* n, double t, bool h) {
        double e = 0, z = 0, mx = 0;
        if (h) { k_f<<<4096, 256>>>(y16, y32, ny); CK(cudaMemcpy(b.data(), y32, ny * 4, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < ny; ++i) { const double d = b[i] - a[i]; e += d * d, z += (double) a[i] * a[i], mx = std::max(mx, fabs(d)); } }
        printf("%-34s %8.2f ms %6.2f TFLOPS  error %.5f %%, largest %.4f\n", n, t, fl / t, h ? 100 * sqrt(e / z) : 0., mx); fflush(stdout);
    };
    printf("%d x %d, %d tokens\n", R, C, T);
    double t = med([&] { k_q8_f32<<<std::min<unsigned>((nw / 4 + 255) / 256, 4096), 256>>>(dq, ds, nw, w32);
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, w32, C, dx, C, &zero, yr, R); });
    CK(cudaMemcpy(a.data(), yr, ny * 4, cudaMemcpyDeviceToHost));
    { int bad = 0; for (float e : a) bad += !(fabsf(e) < 1e30f); float w0[4], x0[4]; CK(cudaMemcpy(w0, w32, 16, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(x0, dx, 16, cudaMemcpyDeviceToHost));
      printf("reference: %d not finite; y %g %g, w %g %g %g, q %d %d s %04x, x %g %g\n", bad, a[0], a[1], w0[0], w0[1], w0[2], q[0], q[1], s[0], x0[0], x0[1]); }
    rep("Sgemm (the reference)", t, false);
    auto hg = [&] { k_q8_f16<<<gb, 256>>>(dq, ds, nw, w16); cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &h1, w16, C, x16, C, &h0, y16, R); };
    rep("Hgemm (one chain)", med(hg), true);
#define VC(F, LV, NAME) rep(NAME, med([&] { k_hgc<F, LV><<<dim3((T + 127) / 128, (R + 127) / 128), 256>>>(dq, ds, R, C, x16, T, y16, R); }), true);
    VC(1, 0, "k_hgc 128x128, one chain")
    VC(2, 1, "k_hgc 128x128, f16 every 64")
    VC(4, 1, "k_hgc 128x128, f16 every 128")
    VC(2, 2, "k_hgc 128x128, f32 every 64")
    VC(4, 2, "k_hgc 128x128, f32 every 128")
    rep("Hgemm (one chain)", med(hg), true);
    return 0;
}
