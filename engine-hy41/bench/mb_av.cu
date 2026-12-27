// mb_av: the values of a chunk's attention: k_att_v against k_att_v8: time under a lasting load, error against doubles
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "../src/hy41_av.cuh"
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
static double hd(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const double v = e ? std::ldexp(1 + m / 1024.0, e - 15) : std::ldexp(m / 1024.0, -14); return h & 0x8000 ? -v : v; }
static uint16_t fh(float f) { int e; const float m = std::frexp(std::fabs(f), &e); const int x = (int) std::lround(std::ldexp(m, 11)); if (e < -13) return 0; return (uint16_t) ((f < 0 ? 0x8000 : 0) + ((e + 14) << 10) + (x - 1024)); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))), CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
int main() {
    std::mt19937_64 g(5);
    std::normal_distribution<float> nd;
    const int P = 20000, n = 512, p0 = 16000;
    std::vector<uint16_t> rows((size_t) P * KROW);
    for (auto& v : rows) v = fh(nd(g));
    const __half* R = (const __half*) up(rows);
    auto secs = [&](const std::function<void()>& f) {
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = now(), t1 = 0;
        int c = 0, c1 = 0;
        while (now() - t0 < 4) { for (int i = 0; i < 8; ++i) f(); CK(cudaDeviceSynchronize()); c += 8; if (!t1 && now() - t0 > 2) t1 = now(), c1 = c; }
        return (now() - t1) / (c - c1);
    };
    for (int H : {16, 32}) {
        const bool sp = H == 16;
        const int ldS = sp ? MAXSEL : SWA, KB = sp ? 256 : 128, MS = ldS / KB;
        std::vector<uint16_t> q((size_t) n * H * KROW);
        for (auto& v : q) v = fh(0.25f * nd(g));
        std::vector<float> qs((size_t) n * H, 0.08f), sink(H);
        for (auto& v : sink) v = nd(g);
        std::vector<int> grp((size_t) n * TOPPOOL), ns(n);
        for (int t = 0; t < n; ++t) {   // neighbours share most of their groups
            std::vector<int> all((p0 + t) / KPOOL);
            for (size_t i = 0; i < all.size(); ++i) all[i] = (int) i;
            std::mt19937_64 gg(t / 8);
            std::shuffle(all.begin(), all.end(), gg);
            std::sort(all.begin(), all.begin() + TOPPOOL);
            std::copy(all.begin(), all.begin() + TOPPOOL, grp.begin() + (size_t) t * TOPPOOL), ns[t] = TOPPOOL * KPOOL + (p0 + t) % KPOOL + 1;
        }
        const Keys K{sp ? R : R + (size_t) (p0 - SWA) * KROW, sp ? 0 : p0 - SWA, sp ? 0 : 1, sp ? up(grp) : nullptr, sp ? up(ns) : nullptr};
        const __half* Q = (const __half*) up(q);
        const float *QS = up(qs), *SK = up(sink);
        float *S = up(std::vector<float>((size_t) n * H * ldS)), *M = up(std::vector<float>((size_t) n * MS * H)), *xs = up(std::vector<float>(n));
        __half* O = (__half*) up(std::vector<uint16_t>((size_t) n * H * KVL));
        const int nk = sp ? MAXSEL : SWA, nm = (nk + KB - 1) / KB;
        const double ts = secs([&] { if (sp) k_att_s<2, 2><<<dim3(nm, n), 128>>>(Q, QS, K, p0, S, ldS, M, MS); else k_att_s<4, 1><<<dim3(nm, n), 128>>>(Q, QS, K, p0, S, ldS, M, MS); });
        const auto s = down(S, (size_t) n * H * ldS);
        std::printf("%d heads: scores %.2f TFLOPS\n", H, 2. * n * H * nk * KROW / ts * 1e-12);
        auto check = [&](const char* nm_, double sec) {
            const auto o = down((const uint16_t*) O, (size_t) n * H * KVL);
            const auto x = down(xs, n);
            double e = 0, a = 0;
            for (int t : {0, 1, 2, 3, 77, 300, 511}) for (int h = 0; h < H; h += 5) {
                const int p = p0 + t, c = sp ? ns[t] : SWA;
                std::vector<double> y(KVL, 0.);
                double mx = sink[h], z;
                for (int k = 0; k < c; ++k) mx = std::max(mx, (double) s[((size_t) t * H + h) * ldS + k]);
                z = std::exp(sink[h] - mx);
                for (int k = 0; k < c; ++k) {
                    const int pos = sp ? k < TOPPOOL * KPOOL ? grp[(size_t) t * TOPPOOL + k / 4] * 4 + k % 4 : p / 4 * 4 + k - TOPPOOL * KPOOL : p - c + 1 + k;
                    const double w = std::exp(s[((size_t) t * H + h) * ldS + k] - mx);
                    z += w;
                    for (int d = 0; d < KVL; ++d) y[d] += w * hd(rows[(size_t) pos * KROW + d]);
                }
                for (int d = 0; d < KVL; ++d) { const double r = y[d] / z, v = hd(o[((size_t) t * H + h) * KVL + d]) * x[t]; e += (r - v) * (r - v), a += r * r; }
            }
            std::printf("  %s: %.2f TFLOPS, %.2f ms, relative error %.2e\n", nm_, 2. * n * H * nk * KVL / sec * 1e-12, sec * 1e3, std::sqrt(e / a));
            std::fflush(stdout);
        };
        double t = secs([&] { if (sp) k_att_v<2, 16><<<n, 256>>>(S, ldS, M, MS, nm, K, p0, SK, O, xs); else k_att_v<4, 32><<<n, 512>>>(S, ldS, M, MS, nm, K, p0, SK, O, xs); });
        check("k_att_v ", t);
        t = secs([&] { k_att_v8<<<dim3(H / 16, n), 128>>>(S, ldS, M, MS, nm, H, K, p0, SK, O, xs); });
        check("k_att_v8", t);
    }
}
