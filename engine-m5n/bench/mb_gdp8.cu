// mb_gdp8.cu (23 Dec 2026): the read's GDP steps: k_gdp_core_T3 against k_gdp_pre + k_gdp_core8 (m5n_pf3.cuh, 8 tokens at a time). Time, and each one's
// outputs and last states against the same recurrence in double precision
//   bash bench/build_bench.sh bench/mb_gdp8.cu mb_gdp8 && ./mb_gdp8
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include "../src/m5n_pf3.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main() {
    const int TM = 4096;
    std::mt19937 g(5); std::normal_distribution<float> nd(0.f, 1.f); std::uniform_real_distribution<float> un(0.f, 1.f);
    std::vector<float> gc((size_t) TM * GCH_C), gy((size_t) TM * GROWS_C, 0.f), dtb(GHC), A(GHC), S0((size_t) GHC * GV * GK);
    // keys and queries of unit length with a common part (neighbouring tokens' keys look alike), values ~1, decays a token .85 .. .9999
    std::vector<float> base(GK * 4 * GHC); for (auto& v : base) v = nd(g);
    for (int t = 0; t < TM; ++t) {
        float* c = &gc[(size_t) t * GCH_C];
        for (int i = 0; i < GQ_C + GKK_C; i += GK) {
            double n = 0; for (int j = 0; j < GK; ++j) c[i + j] = nd(g) + base[i + j], n += (double) c[i + j] * c[i + j];
            for (int j = 0; j < GK; ++j) c[i + j] *= (float) (1 / std::sqrt(n));
        }
        for (int i = GQ_C + GKK_C; i < GCH_C; ++i) c[i] = nd(g);
        for (int i = GCH_C + GZ_C; i < GROWS_C; ++i) gy[(size_t) t * GROWS_C + i] = nd(g);
    }
    for (int h = 0; h < GHC; ++h) dtb[h] = -6.f + 5.f * un(g), A[h] = -0.05f - un(g);
    for (auto& v : S0) v = 0.1f * nd(g);
    const float *dc = put(gc), *dy = put(gy), *dd = put(dtb), *dA = put(A), *dS0 = put(S0);
    float *S, *go; float4* pre; CK(cudaMalloc(&S, S0.size() * 4)); CK(cudaMalloc(&go, (size_t) TM * GZ_C * 4)); CK(cudaMalloc(&pre, (size_t) (TM + 7) / 8 * GHC * GPRE * 16));
    std::vector<std::pair<const char*, std::function<void(int)>>> runs{
        {"k_gdp_core_T2", [=](int T) { k_gdp_core_T2<<<dim3(GHC, 4), 64>>>(S, dc, dy, dd, dA, go, T); }},
        {"k_gdp_core_T3", [=](int T) { k_gdp_core_T3<<<dim3(GHC, 4), 128>>>(S, dc, dy, dd, dA, go, T); }},
        {"k_gdp_pre + k_gdp_core8", [=](int T) {
            const int U = T / 8 * 8;
            if (U) k_gdp_pre<<<dim3(U / 8, GHC), 192>>>(dc, dy, dd, dA, pre, U), k_gdp_core8<<<dim3(GHC, 4), 128>>>(S, dc, pre, go, U);
            if (T > U) k_gdp_core_T3<<<dim3(GHC, 4), 128>>>(S, dc + (size_t) U * GCH_C, dy + (size_t) U * GROWS_C, dd, dA, go + (size_t) U * GZ_C, T - U); }},
        {"  k_gdp_pre alone", [=](int T) { if (T >= 8) k_gdp_pre<<<dim3(T / 8, GHC), 192>>>(dc, dy, dd, dA, pre, T / 8 * 8); }}};
    for (int T : {4096, 809}) {
        printf("%d tokens\n", T);
        std::vector<double> ref, Sr(S0.begin(), S0.end());
        const int TR = std::min(T, 1024);   // the double reference
        ref.resize((size_t) TR * GZ_C);
        for (int h = 0; h < GHC; ++h)
            for (int t = 0; t < TR; ++t) {
                const float *c = &gc[(size_t) t * GCH_C], *y = &gy[(size_t) t * GROWS_C + GCH_C + GZ_C];
                const double dec = std::exp(std::log1p(std::exp((double) y[3 * GHC + h] + dtb[h])) * A[h]);
                double* s = &Sr[(size_t) h * GV * GK];
                for (int j = 0; j < GV; ++j) {
                    double* r = s + j * GK;
                    for (int i = 0; i < GK; ++i) r[i] *= dec;
                    for (int m = 0; m < GR; ++m) {
                        const float* k = c + GQ_C + (m * GHC + h) * GK;
                        double sk = 0; for (int i = 0; i < GK; ++i) sk += r[i] * k[i];
                        const double d = (c[GQ_C + GKK_C + (m * GHC + h) * GV + j] - sk) / (1 + std::exp(-(double) y[m * GHC + h]));
                        for (int i = 0; i < GK; ++i) r[i] += d * k[i];
                    }
                    double o = 0; for (int i = 0; i < GK; ++i) o += r[i] * c[h * GK + i];
                    ref[(size_t) t * GZ_C + h * GV + j] = o / std::sqrt((double) GK);
                }
            }
        for (auto& [name, f] : runs) {
            double best = 1e9, sum = 0; int n = 0;
            for (int r = 0; r < 12; ++r) {
                CK(cudaMemcpy(S, dS0, S0.size() * 4, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
                const double a = now(); f(T); CK(cudaDeviceSynchronize()); const double d = now() - a;
                best = std::min(best, d); if (r > 1) sum += d, ++n;
            }
            printf("  %-26s %8.3f ms", name, sum / n);
            if (name[0] != ' ') {
                CK(cudaMemcpy(S, dS0, S0.size() * 4, cudaMemcpyDeviceToDevice)); f(TR);
                std::vector<float> o((size_t) TR * GZ_C), s(S0.size());
                CK(cudaDeviceSynchronize()); CK(cudaMemcpy(o.data(), go, o.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s.data(), S, s.size() * 4, cudaMemcpyDeviceToHost));
                double e = 0, q = 0, m = 0, es = 0, qs = 0;
                for (size_t i = 0; i < o.size(); ++i) { const double d = o[i] - ref[i]; e += d * d, q += ref[i] * ref[i], m = std::max(m, std::fabs(d)); }
                for (size_t i = 0; i < s.size(); ++i) { const double d = s[i] - Sr[i]; es += d * d, qs += Sr[i] * Sr[i]; }
                printf("   against double: outputs %.2e relative, %.1e at most; the state %.2e", std::sqrt(e / q), m, std::sqrt(es / qs));
            }
            printf("\n"); fflush(stdout);
        }
    }
    return 0;
}
