// mb_pf.cu: the reading path's tile products against doubles, and their speed. usage: mb_pf [tokens]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include "../src/hy41_pf8.cuh"
static void ck_(cudaError_t e, const char* s) { if (e != cudaSuccess) { std::printf("%s: %s\n", s, cudaGetErrorString(e)); std::exit(1); } }
#define CK(x) ck_((x), #x)
static float bfh(uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }
static uint16_t fbh(float f) { uint32_t v; std::memcpy(&v, &f, 4); return (uint16_t) (v >> 16); }
static double e4d(uint8_t b) { const int e = b >> 3 & 15, m = b & 7; const double v = e ? std::ldexp(1 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6); return b & 128 ? -v : v; }
static double hd(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const double v = e ? std::ldexp(1 + m / 1024.0, e - 15) : std::ldexp(m / 1024.0, -14); return h & 0x8000 ? -v : v; }
template <class T> T* dev(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
// seconds a call under a lasting load: the card is at its power limit (125 W here) after a second, and a kernel's speed there is another than in a short burst
static double warm_s = 1.0;
template <class F> double timed(F f, int n) {
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    auto go = [&](int k) {
        cudaEventRecord(a);
        for (int i = 0; i < k; ++i) f();
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        return ms / k * 1e-3;
    };
    double t = go(n), sum = 0;
    for (double w = t * n; w < warm_s; w += t * n) n = std::max(n, (int) (0.1 / t)), t = go(n);
    for (int i = 0; i < 4; ++i) sum += go(n);
    return sum / 4;
}
int main(int c, char** v) {
    const int T = c > 1 ? std::atoi(v[1]) : 1024, R = c > 2 ? std::atoi(v[2]) : 2048, K = 3072;
    if (c > 3) warm_s = std::atof(v[3]);
    std::mt19937 g(1);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * K);
    for (auto& a : x) a = nd(g) * 0.37f;
    float *X = dev(x), *xs, *Y;
    __half *H0, *H1;
    CK(cudaMalloc(&xs, T * 4)), CK(cudaMalloc(&Y, (size_t) T * R * 4)), CK(cudaMalloc(&H0, (size_t) T * K * 2)), CK(cudaMalloc(&H1, (size_t) T * K * 2));
    k_rows16<0, false><<<T, 256>>>(X, nullptr, K, K, H0, K, xs);
    CK(cudaDeviceSynchronize());
    auto check = [&](const char* n, auto w, double s, double flop) {   // w(r, k): the weight
        std::vector<float> y((size_t) T * R);
        CK(cudaMemcpy(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost));
        double d = 0, q = 0;
        for (int t = 0; t < T; t += 131)
            for (int r = 0; r < R; r += 37) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += w(r, k) * x[(size_t) t * K + k];
                d += (a - y[(size_t) t * R + r]) * (a - y[(size_t) t * R + r]), q += a * a;
            }
        std::printf("%-28s relative error %.2e, %6.2f TFLOPS\n", n, std::sqrt(d / q), flop / s * 1e-12);
        std::fflush(stdout);
    };
    {
        std::vector<uint16_t> w((size_t) R * K);
        std::vector<float> rs(R);
        for (int r = 0; r < R; ++r) { rs[r] = std::ldexp(1.f, (int) (g() % 5) - 6); for (int k = 0; k < K; ++k) { const float f = std::max(-0.99f, std::min(0.99f, nd(g) * 0.25f)); w[(size_t) r * K + k] = (uint16_t) ((f < 0 ? 0x8000 : 0) | (std::fabs(f) < 0x1p-14f ? 0 : ((std::ilogb(std::fabs(f)) + 15) << 10 | (int) ((std::fabs(f) / std::ldexp(1.f, std::ilogb(std::fabs(f))) - 1) * 1024)))); } }
        Gm M{dev(w), nullptr, dev(rs), H0, xs, Y, R, K, K, R, 1 << 30, 0, T, 0};
        double s = timed([&] { k_gm<W_F16, 256, 8><<<dim3((T + 127) / 128, R / 128), 256>>>(M); }, 8);
        check("FP16, 128 tokens a tile", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 128, 32, 512, 3><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP16, tile8 128 x 32, 512", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 128, 32, 256, 3><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP16, tile8 128 x 32, 256", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 128, 32, 128, 3><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP16, tile8 128 x 32, 128", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 128, 16, 512, 4><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP16, tile8 128 x 16, 512", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 64, 32, 512, 6><<<dim3((T + 63) / 64, R / 64), 64>>>(M, 0); }, 8);
        check("FP16, tile8 64 x 32, 512", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_F16, 64, 16, 512, 6><<<dim3((T + 63) / 64, R / 64), 64>>>(M, 0); }, 8);
        check("FP16, tile8 64 x 16, 512", [&](int r, int k) { return hd(w[(size_t) r * K + k]) * rs[r]; }, s, 2.0 * T * R * K);
        cudaFree((void*) M.w);
    }
    {
        std::vector<uint8_t> w((size_t) R * K);
        for (auto& b : w) { b = (uint8_t) g(); if ((b & 127) == 127) b ^= 1; }
        std::vector<uint16_t> sc(R / 128 * (K / 128));
        for (auto& a : sc) a = fbh(0.0003f * (1 + (g() & 255) / 256.f));
        Gm M{dev(w), dev(sc), nullptr, H0, xs, Y, R, K, K, R, 1 << 30, 0, T, 0};
        double s = timed([&] { k_gm<W_E4M3, 256, 8><<<dim3((T + 127) / 128, R / 128), 256>>>(M); }, 8);
        check("FP8 E4M3", [&](int r, int k) { return e4d(w[(size_t) r * K + k]) * bfh(sc[r / 128 * (K / 128) + k / 128]); }, s, 2.0 * T * R * K);
        M.nrm = 2.f;
        s = timed([&] { k_gm8<W_E4M3, 128, 32, 512, 3><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP8, tile8 128 x 32, 512", [&](int r, int k) { return e4d(w[(size_t) r * K + k]) * bfh(sc[r / 128 * (K / 128) + k / 128]); }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_E4M3, 128, 32, 256, 3><<<dim3((T + 127) / 128, R / 64), 128>>>(M, 0); }, 8);
        check("FP8, tile8 128 x 32, 256", [&](int r, int k) { return e4d(w[(size_t) r * K + k]) * bfh(sc[r / 128 * (K / 128) + k / 128]); }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_E4M3, 64, 32, 512, 6><<<dim3((T + 63) / 64, R / 64), 64>>>(M, 0); }, 8);
        check("FP8, tile8 64 x 32, 512", [&](int r, int k) { return e4d(w[(size_t) r * K + k]) * bfh(sc[r / 128 * (K / 128) + k / 128]); }, s, 2.0 * T * R * K);
        s = timed([&] { k_gm8<W_E4M3, 64, 16, 512, 6><<<dim3((T + 63) / 64, R / 64), 64>>>(M, 0); }, 8);
        check("FP8, tile8 64 x 16, 512", [&](int r, int k) { return e4d(w[(size_t) r * K + k]) * bfh(sc[r / 128 * (K / 128) + k / 128]); }, s, 2.0 * T * R * K);
        cudaFree((void*) M.w);
    }
    {   // experts: E of them, T TK picks spread evenly; the output of a token's picks against doubles
        const int E = 8, NP = std::min(T * TK, 8192), L = LAT;
        std::vector<uint8_t> half(E * HALF_EXP);
        for (auto& b : half) b = (uint8_t) g();
        for (int e = 0; e < E; ++e) for (size_t i = OFF_GS; i < HALF_EXP; i += 2) { const uint16_t u = fbh(0.004f * (1 + (g() & 255) / 256.f)); std::memcpy(&half[e * HALF_EXP + i], &u, 2); }
        uint8_t* W = dev(half);
        std::vector<const uint8_t*> base(NE, W);
        for (int e = 0; e < E; ++e) base[e] = W + e * HALF_EXP;
        k_rows16<1, false><<<T, 256>>>(X, nullptr, K, L, H1, L, xs);
        std::vector<float> wt(T * TK);
        for (auto& a : wt) a = 0.2f + (g() & 255) / 512.f;
        for (int nt : {128, 64, 32}) {
            std::vector<int> rows;
            std::vector<ExTile> tl;
            for (int i = 0; i < NP / nt; ++i) { tl.push_back({i % E, (int) rows.size(), nt, 0}); for (int j = 0; j < nt; ++j) rows.push_back((int) (((long) i * nt + j) * 7919 % (T * TK))); }
            __half* hv;
            float* y;
            CK(cudaMalloc(&hv, (size_t) NP * FEC * 2)), CK(cudaMalloc(&y, (size_t) NP * LAT * 4));
            const ExTile* dt = dev(tl);
            const int* dr = dev(rows);
            const float* dw = dev(wt);
            const ExW A{dev(base), dr, H1, xs, dw, hv}, B{A.base, dr, hv, xs, dw, y};
            const int n = (int) tl.size();
          for (int kv = 0; kv < 3; ++kv) {
            double s1 = timed([&] {
                if (nt == 128) k_ex<true, 256, 8><<<dim3(12, n), 256>>>(dt, A); else if (nt == 64) k_ex<true, 128, 8><<<dim3(12, n), 128>>>(dt, A); else k_ex<true, 128, 4><<<dim3(12, n), 128>>>(dt, A); }, 4);
            if (kv) s1 = timed([&] {
                if (nt == 128) kv == 1 ? k_ex8<true, 128, 32, 512, 3><<<dim3(24, n), 128>>>(dt, A) : k_ex8<true, 128, 32, 256, 3><<<dim3(24, n), 128>>>(dt, A); else if (nt == 64) kv == 1 ? k_ex8<true, 64, 32, 512, 6><<<dim3(24, n), 64>>>(dt, A) : k_ex8<true, 64, 16, 512, 6><<<dim3(24, n), 64>>>(dt, A); else kv == 1 ? k_ex8<true, 32, 32, 512, 8><<<dim3(24, n), 32>>>(dt, A) : k_ex8<true, 32, 16, 512, 8><<<dim3(24, n), 32>>>(dt, A); }, 4);
            double s2 = timed([&] {
                if (nt == 128) k_ex<false, 256, 8><<<dim3(12, n), 256>>>(dt, B); else if (nt == 64) k_ex<false, 128, 8><<<dim3(12, n), 128>>>(dt, B); else k_ex<false, 128, 4><<<dim3(12, n), 128>>>(dt, B); }, 4);
            if (kv) s2 = timed([&] {
                if (nt == 128) kv == 1 ? k_ex8<false, 128, 32, 512, 3><<<dim3(24, n), 128>>>(dt, B) : k_ex8<false, 128, 32, 256, 3><<<dim3(24, n), 128>>>(dt, B); else if (nt == 64) kv == 1 ? k_ex8<false, 64, 32, 512, 6><<<dim3(24, n), 64>>>(dt, B) : k_ex8<false, 64, 16, 512, 6><<<dim3(24, n), 64>>>(dt, B); else kv == 1 ? k_ex8<false, 32, 32, 512, 8><<<dim3(24, n), 32>>>(dt, B) : k_ex8<false, 32, 16, 512, 8><<<dim3(24, n), 32>>>(dt, B); }, 4);
            std::vector<float> o((size_t) NP * LAT);
#if HY41_P5000
            if (kv) {   // tile8's down output is FP16 times Y16, summed by k_ex_sum16
                std::vector<__half> oh(o.size());
                CK(cudaMemcpy(oh.data(), y, oh.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < o.size(); ++i) o[i] = __half2float(oh[i]) / Y16;
            } else
#endif
            CK(cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost));
            double d = 0, q = 0;
            auto word = [&](const uint8_t* p, int G, int r, int k) { const uint32_t* a = (const uint32_t*) (p + (size_t) (r / 16) * G * 1024) + (k / 8) * 16 + r % 16; return (double) ((int) (*a >> (4 * (k % 8)) & 15) - 8); };
            auto scl = [&](const uint8_t* p, int G, int r, int k) { uint16_t u; std::memcpy(&u, p + ((size_t) (r / 16) * G + k / 128) * 32 + r % 16 * 2, 2); return (double) bfh(u); };
            for (int p = 5; p < NP; p += NP / 6) {
                const uint8_t* e = &half[(size_t) tl[p / nt].e * HALF_EXP];
                const int t = rows[p] / TK;
                std::vector<double> h(FEC);
                for (int r = 0; r < FEC; ++r) {
                    double a = 0, b = 0;
                    for (int k = 0; k < LAT; ++k) a += word(e + OFF_G, 12, r, k) * scl(e + OFF_GS, 12, r, k) * x[(size_t) t * K + k], b += word(e + OFF_U, 12, r, k) * scl(e + OFF_US, 12, r, k) * x[(size_t) t * K + k];
                    a = std::min(a, 10.0), b = std::max(-10.0, std::min(10.0, b)), h[r] = a / (1 + std::exp(-a)) * b;
                }
                for (int r = 0; r < LAT; r += 13) {
                    double a = 0;
                    for (int k = 0; k < FEC; ++k) a += word(e + OFF_D, 6, r, k) * scl(e + OFF_DS, 6, r, k) * h[k];
                    a *= wt[rows[p]];
                    d += (a - o[(size_t) p * LAT + r]) * (a - o[(size_t) p * LAT + r]), q += a * a;
                }
            }
            const double f = 2.0 * n * nt * LAT * FEC;
            std::printf("experts %d, %3d picks a tile   relative error %.2e, gate and up %6.2f TFLOPS, down %6.2f\n", kv, nt, std::sqrt(d / q), 2 * f / s1 * 1e-12, f / s2 * 1e-12);
            std::fflush(stdout);
          }
            cudaFree(hv), cudaFree(y);
        }
    }
}
