// mb_pf3.cu (23 Dec 2026): the FP16 read's dense product k_hg3 (m5n_pf3.cuh) against k_hgc, whose bits it keeps. Time, TFLOPS, bits. The runs go
// round in turn, so that heat and clock hit all alike
//   bash bench/build_bench.sh bench/mb_pf3.cu mb_pf3 k_hgc,k_hg3 && ./mb_pf3 [SECONDS A KERNEL]
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include "../src/m5n_pf3.cuh"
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
static double secs = 1.0;
struct Run { std::string name; std::function<void()> f; };
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
// all runs in turn; out: what they write (bytes), run 0 the reference
static void race(const char* what, std::vector<Run> rs, void* out, size_t bytes, double gfl) {
    printf("%s\n", what);
    std::vector<std::vector<uint8_t>> res(rs.size(), std::vector<uint8_t>(bytes));
    std::vector<std::vector<double>> t(rs.size());
    for (size_t r = 0; r < rs.size(); ++r) { CK(cudaMemset(out, 0x55, bytes)); rs[r].f(); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(res[r].data(), out, bytes, cudaMemcpyDeviceToHost)); }
    const double end = now() + 1000 * secs * rs.size();
    while (now() < end)
        for (size_t r = 0; r < rs.size(); ++r) {
            const double a = now(), stop = a + 150; int n = 0;
            do { for (int k = 0; k < 4; ++k) rs[r].f(); CK(cudaDeviceSynchronize()); n += 4; } while (now() < stop);
            t[r].push_back((now() - a) / n);
        }
    for (size_t r = 0; r < rs.size(); ++r) {
        std::sort(t[r].begin(), t[r].end());
        const double m = t[r][t[r].size() / 2];
        size_t bad = 0; for (size_t i = 0; i < bytes; i += 2) bad += memcmp(&res[r][i], &res[0][i], 2) != 0;
        printf("  %-34s %8.3f ms %6.2f TFLOPS  %s\n", rs[r].name.c_str(), m, gfl / m, r == 0 ? "reference" : bad ? (std::to_string(bad) + " halves differ").c_str() : "the same bits");
    }
    fflush(stdout);
}
int main(int argc, char** argv) {
    if (argc > 1) secs = atof(argv[1]);
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int shapes[][3] = {{9264, 3072, 2048}, {2040, 3072, 2048}, {3072, 3072, 2048}, {3072, 1536, 2000}, {6144, 3072, 809}};
    {
        const size_t nw = (size_t) 9264 * 3072, nx = (size_t) 2048 * 3072;
        std::vector<int8_t> q(nw); std::vector<uint16_t> s(nw / 32);
        for (size_t b = 0; b < s.size(); ++b) {
            float v[32], m = 0; for (float& e : v) e = nd(g) * 0.02f, m = std::max(m, fabsf(e));
            const __half h = __float2half(m / 127.f); memcpy(&s[b], &h, 2); const float d = __half2float(h);
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::max(-128.f, std::min(127.f, roundf(v[j] / d)));
        }
        std::vector<__half> x(nx + 128 * 3072); for (auto& e : x) e = __float2half(nd(g) * (nd(g) > 2.5f ? 6.f : 1.f));
        int8_t* dq = put(q); uint16_t* ds = put(s); __half* dx = put(x);
        void* y; CK(cudaMalloc(&y, (size_t) 2048 * 9264 * 4));
        for (const auto& S : shapes) {
            const int R = S[0], C = S[1], T = S[2]; const dim3 gr((T + 127) / 128, (R + 127) / 128);
            char w[96]; snprintf(w, sizeof w, "dense %d x %d, %d tokens", R, C, T);
            std::vector<Run> rs{{"k_hgc<4, 1>", [=] { k_hgc<4, 1><<<gr, 256>>>(dq, ds, R, C, dx, T, (__half*) y, R); }},
                                {"k_hg3<1, half, 0>", [=] { k_hg3<1, __half, 0><<<gr, 256>>>(dq, ds, R, C, dx, T, (__half*) y, R); }},
                                {"k_hg3<1, half, 1>", [=] { k_hg3<1, __half, 1><<<gr, 256>>>(dq, ds, R, C, dx, T, (__half*) y, R); }}};
            race(w, rs, y, (size_t) T * R * 2, 2.0 * T * R * C / 1e9);
            if (&S == &shapes[1])
                race("  into f32 rows", {{"k_hgc<4, 1, float>", [=] { k_hgc<4, 1, float><<<gr, 256>>>(dq, ds, R, C, dx, T, (float*) y, R); }},
                                         {"k_hg3<1, float, 1>", [=] { k_hg3<1, float, 1><<<gr, 256>>>(dq, ds, R, C, dx, T, (float*) y, R); }}}, y, (size_t) T * R * 4, 2.0 * T * R * C / 1e9);
        }
        cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(y);
    }
    return 0;
}
