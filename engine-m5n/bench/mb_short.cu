// mb_short.cu (27 Dec 2026): a short read's dense product, k_hgs (m5n_short.cuh) against k_hg3, whose bits it keeps: a launch's time for 5 to 1,024 tokens
//   bash bench/build_bench.sh bench/mb_short.cu mb_short k_hg3,k_hgs && ./mb_short [MS A KERNEL]
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include "../src/m5n_pf3.cuh"
#include "../src/m5n_short.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main(int argc, char** argv) {
    const double ms = argc > 1 ? atof(argv[1]) : 40;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t MW = (size_t) 9264 * 3072, MX = (size_t) 1152 * 6144;
    std::vector<int8_t> q(MW); std::vector<uint16_t> s(MW / 32);
    for (size_t b = 0; b < s.size(); ++b) {
        float v[32], m = 0; for (float& e : v) e = nd(g) * 0.02f, m = std::max(m, fabsf(e));
        const __half h = __float2half(m / 127.f); memcpy(&s[b], &h, 2); const float d = __half2float(h);
        for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::max(-128.f, std::min(127.f, roundf(v[j] / d)));
    }
    std::vector<__half> x(MX); for (auto& e : x) e = __float2half(nd(g) * (nd(g) > 2.5f ? 6.f : 1.f));
    int8_t* dq = put(q); uint16_t* ds = put(s); __half* dx = put(x);
    void* y; CK(cudaMalloc(&y, (size_t) 1024 * 9264 * 4));
    struct Sh { const char* n; int R, C, times; };   // times: how many a chunk has (a card)
    const Sh shapes[] = {{"gw", 9264, 3072, 32}, {"gwo", 3072, 768, 32}, {"aw", 2688, 3072, 8}, {"awo", 3072, 2048, 8}, {"su", 2048, 3072, 28}, {"sd", 3072, 2048, 28},
                         {"ldown", 768, 3072, 28}, {"lup", 3072, 384, 28}, {"fu", 6144, 3072, 4}, {"fd", 3072, 6144, 4}};
    const int Ts[] = {5, 17, 32, 33, 64, 96, 128, 160, 200, 256, 404, 512, 1024};
    printf("%6s", "T"); for (const Sh& h : shapes) printf(" %13s", h.n); printf(" | a chunk, ms: k_hg3 -> k_hgs\n");
    for (const int T : Ts) {
        double sum[2] = {}; bool same = true;
        printf("%6d", T);
        for (const Sh& h : shapes) {
            const bool f32 = h.R == 9264 || h.R == 2688 || h.R == 768;   // (these go into f32 rows)
            const size_t bytes = (size_t) T * h.R * (f32 ? 4 : 2);
            std::vector<uint8_t> r[2]; double t[2];
            for (int k = 0; k < 2; ++k) {
                const auto run = [&] {
                    if (k == 0) {
                        const dim3 gr((T + 127) / 128, (h.R + 127) / 128);
                        if (f32) k_hg3<1, float, 1><<<gr, 256>>>(dq, ds, h.R, h.C, dx, T, (float*) y, h.R); else k_hg3<1, __half, 1><<<gr, 256>>>(dq, ds, h.R, h.C, dx, T, (__half*) y, h.R);
                    } else {
                        const dim3 gr((T + 31) / 32, (h.R + 63) / 64);
                        if (f32) k_hgs<float, 1><<<gr, 256>>>(dq, ds, h.R, h.C, dx, T, (float*) y, h.R); else k_hgs<__half, 1><<<gr, 256>>>(dq, ds, h.R, h.C, dx, T, (__half*) y, h.R);
                    }
                };
                CK(cudaMemset(y, 0x55, bytes)); run(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
                r[k].resize(bytes); CK(cudaMemcpy(r[k].data(), y, bytes, cudaMemcpyDeviceToHost));
                const double a = now(); int n = 0;
                do { for (int i = 0; i < 8; ++i) run(); CK(cudaDeviceSynchronize()); n += 8; } while (now() < a + ms);
                t[k] = (now() - a) / n, sum[k] += t[k] * h.times;
            }
            const bool eq = memcmp(r[0].data(), r[1].data(), bytes) == 0; same = same && eq;
            printf(" %5.0f->%4.0f%s", 1e3 * t[0], 1e3 * t[1], eq ? "  " : " !");
        }
        printf(" | %6.1f -> %5.1f  %s\n", sum[0], sum[1], same ? "the same bits" : "BITS DIFFER"); fflush(stdout);
    }
    return 0;
}
