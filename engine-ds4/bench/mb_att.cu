// mb_att.cu (23 Dec 2026): a chunk's attention between q_b and the output matrices, step by step: k_q, k_att_s, k_att_e, k_att_v, k_rows_half against k_qh, k_att_sm, k_att_vm.
// n tokens at position p0 of a layer with 0, 1 : 4 and 1 : 128 compressed blocks. Prints microseconds a token, and how far the two results are apart.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_att bench/mb_att.cu && ./mb_att
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
__global__ void k_rnd(float* p, __half* h, size_t n, float a, unsigned seed) {
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) {
        unsigned x = (unsigned) i * 2654435761u ^ seed;
        x ^= x >> 15, x *= 2246822519u, x ^= x >> 13, x *= 3266489917u, x ^= x >> 16;
        const float v = a * ((float) x * 4.6566129e-10f - 1.f);
        if (p) p[i] = v; else h[i] = __float2half_rn(v);
    }
}
int main() {
    const int n = 1024, p0 = 7168, ldS = 768, MS = 6;
    __half *raw = dev<__half>((size_t) (p0 + n) * HD), *comp = dev<__half>((size_t) (p0 + n) / 4 * HD);
    k_rnd<<<1024, 256>>>(nullptr, raw, (size_t) (p0 + n) * HD, 1.7f, 1), k_rnd<<<1024, 256>>>(nullptr, comp, (size_t) (p0 + n) / 4 * HD, 1.7f, 2);
    float *q0 = dev<float>((size_t) n * NHC * HD), *q = dev<float>((size_t) n * NHC * HD), *S = dev<float>((size_t) n * NHC * ldS), *S2 = dev<float>((size_t) n * NHC * ldS);
    float *ao = dev<float>((size_t) n * NHC * HD), *M = dev<float>((size_t) n * NHC * MS), *x1 = dev<float>((size_t) n * OGC), *x2 = dev<float>((size_t) n * OGC), *fr = dev<float>(32), *sink = dev<float>(32);
    uint32_t* qh = dev<uint32_t>((size_t) n * NHC * HD / 2);
    __half* qf = dev<__half>((size_t) n * NHC * HD);   // q_b's sums
    float* one = dev<float>(n);
    { std::vector<float> v(n, GSC); CK(cudaMemcpy(one, v.data(), n * 4, cudaMemcpyHostToDevice)); }
    k_rnd<<<1024, 256>>>(nullptr, qf, (size_t) n * NHC * HD, 3.f, 3);
    __half *o1 = dev<__half>((size_t) n * NHC * HD), *o2 = dev<__half>((size_t) n * NHC * HD);
    int* list = dev<int>((size_t) n * ITOP);
    k_rnd<<<1024, 256>>>(q0, nullptr, (size_t) n * NHC * HD, 3.f, 3), k_rnd<<<1, 256>>>(sink, nullptr, 32, 2.f, 4);
    std::vector<float> f(32);
    for (int i = 0; i < 32; ++i) f[i] = (float) std::pow(10000., -i / 32.);
    CK(cudaMemcpy(fr, f.data(), 128, cudaMemcpyHostToDevice));
    std::vector<int> l((size_t) n * ITOP);
    for (int t = 0; t < n; ++t) for (int i = 0; i < ITOP; ++i) l[(size_t) t * ITOP + i] = (int) ((unsigned) (i * 3 + (t / 8) * 7 + (i * i) % 3) % (unsigned) ((p0 + t + 1) / 4));
    CK(cudaMemcpy(list, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
    for (int ratio : {0, 128, 4}) {
        const Keys K{raw, Ring{0, (1 << 30) - 1}, comp, list, ratio, ratio == 4};
        const int pe = p0 + n, nk = 128 + (ratio == 4 ? ITOP : ratio ? pe / 128 : 0);
        auto time = [&](const char* what, auto go) {
            double best = 1e9;
            for (int r = 0; r < 5; ++r) {
                CK(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                go();
                CK(cudaDeviceSynchronize());
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            CK(cudaGetLastError());
            printf("  %-14s %6.3f", what, best * 1e6 / n);
        };
        printf("1 : %-3d, %d keys\n old", ratio, nk);
        time("q", [&] { k_q<HD, true><<<dim3(NHC / 8, n), 256>>>(q0, NHC, p0, fr, 1e-6f); });
        time("s 4 2", [&] { k_att_s<4, 2><<<dim3((nk + 255) / 256, n), 256>>>(q0, K, p0, 0, S, ldS); });
        time("e", [&] { k_att_s<4, 2><<<dim3((nk + 255) / 256, n), 256>>>(q0, K, p0, 0, S, ldS), k_att_e<<<dim3(NHC, n), 256>>>(S, ldS, K, p0, 0, sink); });
        time("v", [&] { k_att_v<4, 4, 16><<<dim3(1, n), 512>>>(S, ldS, K, p0, 0, fr, ao); });
        time("rows", [&] { k_rows_half<1><<<n * OGC, 256>>>(ao, N, N, o1, x1); });
        printf("   (e: with s)\n new");
        time("q", [&] { k_qh<<<dim3(NHC / 8, n), 256>>>(qf, one, NHC, p0, fr, 1e-6f, qh); });
        k_rnd<<<1024, 256>>>(q0, nullptr, (size_t) n * NHC * HD, 3.f, 3);
        k_q<HD, true><<<dim3(NHC / 8, n), 256>>>(q0, NHC, p0, fr, 1e-6f);
        k_att_s<4, 2><<<dim3((nk + 255) / 256, n), 256>>>(q0, K, p0, 0, S, ldS), k_att_e<<<dim3(NHC, n), 256>>>(S, ldS, K, p0, 0, sink);
        k_att_v<4, 4, 16><<<dim3(1, n), 512>>>(S, ldS, K, p0, 0, fr, ao), k_rows_half<1><<<n * OGC, 256>>>(ao, N, N, o1, x1);
        time("s 4 2", [&] { k_att_sm<4, 2><<<dim3((nk + 255) / 256, n), 256>>>(qh, K, p0, 0, S2, ldS, M, MS); });
        time("s 4 1", [&] { k_att_sm<4, 1><<<dim3((nk + 127) / 128, n), 128>>>(qh, K, p0, 0, S2, ldS, M, MS); });
        time("s 2 2", [&] { k_att_sm<2, 2><<<dim3((nk + 127) / 128, n), 256>>>(qh, K, p0, 0, S2, ldS, M, MS); });
        time("v 16", [&] { k_att_vm<16><<<n, 512>>>(S2, ldS, M, MS, (nk + 127) / 128, K, p0, 0, fr, sink, (uint32_t*) o2, x2); });
        time("v 32", [&] { k_att_vm<32><<<n, 512>>>(S2, ldS, M, MS, (nk + 127) / 128, K, p0, 0, fr, sink, (uint32_t*) o2, x2); });
        printf("\n");
        std::vector<__half> a((size_t) n * NHC * HD), b(a.size());
        std::vector<float> xa((size_t) n * OGC), xb(xa.size());
        CK(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xa.data(), x1, xa.size() * 4, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(xb.data(), x2, xb.size() * 4, cudaMemcpyDeviceToHost));
        double d = 0, s = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double u = (double) __half2float(a[i]) * xa[i / N], v = (double) __half2float(b[i]) * xb[i / N];
            d += (u - v) * (u - v), s += u * u;
        }
        printf(" apart: %.2e of the size %.3f\n", std::sqrt(d / s), std::sqrt(s / (double) a.size()));
    }
}
