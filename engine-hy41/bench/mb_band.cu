// mb_band: the window layers' band attention (k_band_s, k_band_w, k_band_v) against a CPU reference
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
#include "../src/hy41_band.cuh"
static void CK(cudaError_t e) { if (e) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1); }
static double hd(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const double v = e ? std::ldexp(1 + m / 1024.0, e - 15) : std::ldexp(m / 1024.0, -14); return h & 0x8000 ? -v : v; }
static uint16_t fh(float f) { int e; const float m = std::frexp(std::fabs(f), &e); const int x = (int) std::lround(std::ldexp(m, 11)); if (e < -13) return 0; return (uint16_t) ((f < 0 ? 0x8000 : 0) + ((e + 14) << 10) + (x - 1024)); }
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))), CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
int main() {
    std::mt19937_64 g(7);
    std::normal_distribution<float> nd;
    const int H = 2, n = 256, p0 = 200, b0 = p0 - SWA, ldq = n, ldk = n + SWA + 128;
    std::vector<uint16_t> Q((size_t) H * ldq * HD), K((size_t) H * ldk * HD), V((size_t) H * ldk * HD);
    for (auto& v : Q) v = fh(0.5f * nd(g));
    for (auto& v : K) v = fh(0.5f * nd(g));
    for (auto& v : V) v = fh(0.5f * nd(g));
    std::vector<float> qs((size_t) H * ldq), ks(ldk), vs(ldk), sink(H);
    std::uniform_real_distribution<float> ud(0.03f, 0.2f);
    for (auto& v : qs) v = ud(g);
    for (auto& v : ks) v = ud(g);
    for (auto& v : vs) v = ud(g);
    for (auto& v : sink) v = nd(g);
    float *S = up(std::vector<float>((size_t) n * H * BKW)), *M = up(std::vector<float>((size_t) n * H * BKN));
    __half *W = (__half*) up(std::vector<uint16_t>((size_t) H * ldq * BKW));
    float *O = up(std::vector<float>((size_t) n * H * HD));
    const Band B{(const __half*) up(Q), (const __half*) up(K), (const __half*) up(V), up(qs), up(ks), up(vs), up(sink), S, M, W, O, H, n, p0, b0, ldq, ldk};
    auto secs = [&](const std::function<void()>& f) {
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = now(), t1 = 0; int c = 0, c1 = 0;
        while (now() - t0 < 2) { for (int i = 0; i < 8; ++i) f(); CK(cudaDeviceSynchronize()); c += 8; if (!t1 && now() - t0 > 1) t1 = now(), c1 = c; }
        return (now() - t1) / (c - c1);
    };
    const int nt = (n + 127) / 128;
    const double ts = secs([&] { k_band_s<<<dim3(BKN, H, nt), 128>>>(B); });
    const double tw = secs([&] { k_band_w<<<(n * H + 7) / 8, 256>>>(B); });
    const double tv = secs([&] { k_band_v<<<dim3(HD / BR8, H, nt), 128>>>(B); });
    const auto s = down(S, (size_t) n * H * BKW), m = down(M, (size_t) n * H * BKN);
    const auto w = down((const uint16_t*) W, (size_t) H * ldq * BKW);
    const auto o = down(O, (size_t) n * H * HD);
    double es = 0, as = 0, ew = 0, aw = 0, eo = 0, ao = 0;
    for (int t = 0; t < n; ++t) for (int h = 0; h < H; ++h) {
        const int t0 = t & ~127, tl = t - t0;
        std::vector<double> se(BKW, -INFINITY);
        double mx = sink[h];
        for (int j = 0; j < BKW; ++j) {
            const int pos = p0 + t0 - SWA + j;
            if (j < tl + 1 || j > tl + SWA || pos < 0) continue;
            double d = 0;
            for (int c = 0; c < HD; ++c) d += hd(Q[((size_t) h * ldq + t) * HD + c]) * hd(K[((size_t) h * ldk + t0 + j) * HD + c]);
            se[j] = d * qs[(size_t) h * ldq + t] * ks[t0 + j];
            mx = std::max(mx, se[j]);
        }
        double z = std::exp(sink[h] - mx);
        for (int j = 0; j < BKW; ++j) if (se[j] != -INFINITY) z += std::exp(se[j] - mx);
        for (int j = 0; j < BKW; ++j) {
            const double sv = se[j];
            if (p0 + t0 - SWA + (j & ~63) + BKT > 0) {   // early tiles leave S untouched (M is -inf)
                const double got = s[((size_t) t * H + h) * BKW + j];
                if (sv == -INFINITY) { if (got != -INFINITY) es += 1, as += 1; }
                else { es += (got - sv) * (got - sv); as += sv * sv; }
            }
            const double we = sv == -INFINITY ? 0. : BWS * std::exp(sv - mx) / z * vs[t0 + j];
            const double wg = hd(w[((size_t) h * ldq + t) * BKW + j]);
            ew += (wg - we) * (wg - we); aw += we * we;
        }
        if (t % 17 == 0 || t == n - 1) for (int d = 0; d < HD; ++d) {
            double y = 0;
            for (int j = 0; j < BKW; ++j) if (se[j] != -INFINITY) y += BWS * std::exp(se[j] - mx) / z * vs[t0 + j] * hd(V[((size_t) h * ldk + t0 + j) * HD + d]);
            y /= BWS;
            const double got = o[((size_t) t * H + h) * HD + d];
            eo += (got - y) * (got - y); ao += y * y;
        }
    }
    bool badm = false;
    for (int t = 0; t < n; ++t) for (int h = 0; h < H; ++h) for (int k = 0; k < BKN; ++k) {
        const int t0 = t & ~127, tl = t - t0;
        double mx = -INFINITY;
        for (int r = 0; r < BKT; ++r) { const int j = k * BKT + r, pos = p0 + t0 - SWA + j; if (j >= tl + 1 && j <= tl + SWA && pos >= 0) {
            double d = 0; for (int c = 0; c < HD; ++c) d += hd(Q[((size_t) h * ldq + t) * HD + c]) * hd(K[((size_t) h * ldk + t0 + j) * HD + c]);
            mx = std::max(mx, d * qs[(size_t) h * ldq + t] * ks[t0 + j]);
        } }
        if (std::isfinite(m[((size_t) t * H + h) * BKN + k]) != std::isfinite(mx)) badm = true;
    }
    std::printf("band: s %.1f us, w %.1f us, v %.1f us\n", ts * 1e6, tw * 1e6, tv * 1e6);
    std::printf("  scores rel %.2e, weights rel %.2e, out rel %.2e%s\n", std::sqrt(es / as), std::sqrt(ew / aw), std::sqrt(eo / ao), badm ? ", M mismatch" : "");
    return std::sqrt(es / as) < 3e-3 && std::sqrt(ew / aw) < 3e-3 && std::sqrt(eo / ao) < 3e-3 && !badm ? 0 : 1;
}
