// cpu_sse.cpp (31 Dec 2026), tests only: hy41_cpu.hpp for a processor without AVX2, so that the engine's launches can be tried on any machine with SSE4.1.
// The same steps as hy41_cpu.cpp in 128-bit vectors and one thread's order; without FMA and with libm's exp the last bits differ from its results
#include "../src/hy41_cpu.hpp"
#include <pthread.h>
#include <sched.h>
#include <smmintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace {
struct Qx { alignas(64) int8_t v[LAT]; int sum[LAT / 128]; float s[LAT / 128]; };
void quant(const float* x, int n, Qx& q) {
    static const int ord[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    for (int g = 0; g < n / 128; ++g) {
        float m = 0;
        for (int i = 0; i < 128; ++i) m = std::max(m, std::fabs(x[g * 128 + i]));
        const float k = m > 0 ? 127.f / m : 0.f;
        q.s[g] = m / 127.f;
        int s = 0;
        for (int i = 0; i < 128; ++i) { const int c = (i & ~7) | ord[i & 7]; const int v = (int) std::nearbyint(x[g * 128 + c] * k); q.v[g * 128 + i] = (int8_t) v, s += v; }
        q.sum[g] = 8 * s;
    }
}
void strips(const uint8_t* W, const uint8_t* S, int s0, int s1, int G, const Qx& q, float* y) {
    const __m128i m4 = _mm_set1_epi8(15), one = _mm_set1_epi16(1);
    const uint8_t *w = W + (size_t) s0 * G * 1024, *sc = S + (size_t) s0 * G * 32;
    for (int s = s0; s < s1; ++s) {
        __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
        for (int g = 0; g < G; ++g, sc += 32) {
            __m128i t[4];
            for (auto& v : t) v = _mm_set1_epi32(-q.sum[g]);
            for (int f = 0; f < 2; ++f, w += 512) {
                __m128i a[4][2];
                for (auto& v : a) v[0] = v[1] = _mm_setzero_si128();
                for (int b = 0; b < 8; ++b) {
                    int32_t x[2];
                    std::memcpy(x, q.v + g * 128 + f * 64 + b * 8, 8);
                    const __m128i x0 = _mm_set1_epi32(x[0]), x1 = _mm_set1_epi32(x[1]);
                    for (int i = 0; i < 4; ++i) {
                        const __m128i u = _mm_loadu_si128((const __m128i*) (w + b * 64 + 16 * i));
                        a[i][0] = _mm_add_epi16(a[i][0], _mm_maddubs_epi16(_mm_and_si128(u, m4), x0));
                        a[i][1] = _mm_add_epi16(a[i][1], _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(u, 4), m4), x1));
                    }
                }
                for (int i = 0; i < 4; ++i) t[i] = _mm_add_epi32(t[i], _mm_add_epi32(_mm_madd_epi16(a[i][0], one), _mm_madd_epi16(a[i][1], one)));
            }
            for (int i = 0; i < 4; ++i) {
                const __m128 k = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*) (sc + 8 * i))), 16));
                acc[i] = _mm_add_ps(acc[i], _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(t[i]), _mm_set1_ps(q.s[g])), k));
            }
        }
        for (int i = 0; i < 4; ++i) _mm_storeu_ps(y + 16 * (s - s0) + 4 * i, acc[i]);
    }
}
float half(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, m = h & 0x7fff;
    if (m < 0x400) { const float f = (float) m * 0x1p-24f; return s ? -f : f; }
    const uint32_t u = s | (((m >> 10) + 112) << 23) | ((m & 0x3ff) << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}   // namespace
struct CpuExperts::Work {
    const CpuJob* jobs = nullptr;
    int n = 0, T = 0;
    float* out = nullptr;
    std::vector<Qx> x;
    std::atomic<int> q{0};
    std::mutex sum;
};
bool CpuExperts::supported() { return __builtin_cpu_supports("sse4.1"); }
std::vector<int> helper_cpus;
void pin_to(const std::vector<int>& cpus) {
    if (cpus.empty()) return;
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int c : cpus) CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
CpuExperts::CpuExperts(std::vector<int> cpus, int threads, bool) : cpus_(std::move(cpus)), nt_(threads) { w_ = new Work, w_->x.resize(MOST); }
CpuExperts::~CpuExperts() { delete w_; }
void CpuExperts::loop(int, bool) {}
void CpuExperts::touch(const uint8_t*, int, int) const {}
void CpuExperts::warm(const uint8_t* const* halves, int n) { n = std::min(n, WARM); for (int i = 0; i < n; ++i) wl_[i] = halves[i];
    nw_ = n;
}
void CpuExperts::next(int) {}
void CpuExperts::window(int, unsigned) {}
void CpuExperts::part(int) {   // a job at a time
    Work& W = *w_;
    std::vector<float> h(FEC), g(FEC), u(FEC), y(LAT);
    std::unique_ptr<Qx> hq(new Qx);
    for (int j; (j = W.q.fetch_add(1)) < W.n;) {
        const CpuJob& J = W.jobs[j];
        for (int i = 0; i < J.n; ++i) {
            strips(J.half + OFF_G, J.half + OFF_GS, 0, FEC / 16, LAT / 128, W.x[J.t[i]], g.data());
            strips(J.half + OFF_U, J.half + OFF_US, 0, FEC / 16, LAT / 128, W.x[J.t[i]], u.data());
            for (int k = 0; k < FEC; ++k) { const float a = std::min(g[k], CLAMP), b = std::max(std::min(u[k], CLAMP), -CLAMP); h[k] = a / (1.f + std::exp(-a)) * b; }
            quant(h.data(), FEC, *hq);
            strips(J.half + OFF_D, J.half + OFF_DS, 0, LAT / 16, FEC / 128, *hq, y.data());
            float* o = W.out + (size_t) J.t[i] * LAT;
            for (int k = 0; k < LAT; ++k) o[k] += y[k] * J.w[i];
        }
    }
}
void CpuExperts::go(const CpuJob* jobs, int n) { w_->jobs = jobs, w_->n = n, w_->q = 0; }
void CpuExperts::start(const CpuJob* jobs, int n, const float* lat, int T, float* out) {
    for (int t = 0; t < T; ++t) quant(lat + (size_t) t * LAT, LAT, w_->x[t]);
    std::memset(out, 0, (size_t) T * LAT * 4), w_->out = out, w_->T = T;
    go(jobs, n);
}
void CpuExperts::finish() { part(0); }
void CpuExperts::begin(const uint16_t* lat16, const float* ls, int T, float* out) {
    static const int o[8] = {0, 2, 4, 6, 1, 3, 5, 7};   // k_rows16's order 1
    std::vector<float> v(LAT);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < LAT; ++i) v[i] = half(lat16[(size_t) t * LAT + (i & ~7) + o[i & 7]]) * ls[t];
        quant(v.data(), LAT, w_->x[t]);
    }
    std::memset(out, 0, (size_t) T * LAT * 4), w_->out = out, w_->T = T;
}
void CpuExperts::more(const CpuJob* jobs, int n) { go(jobs, n), part(0); }
int least(const float* v, int n) { return n ? (int) (std::min_element(v, v + n) - v) : -1; }
bool likely(float* logit, const float* bias, int n, int k, int* out) {
    for (int i = 0; i < n; ++i) { int u; std::memcpy(&u, logit + i, 4); if (u == NOT_YET) return false; }
    float best[33];
    for (int i = 0; i <= k; ++i) best[i] = -1e30f;
    for (int i = 0; i < n; ++i) {
        const float v = 1.f / (1.f + std::exp(-logit[i])) + bias[i];
        const int no = NOT_YET;
        std::memcpy(logit + i, &no, 4);
        int p = k - 1;
        if (v <= best[p]) continue;
        for (; p > 0 && best[p - 1] < v; --p) best[p] = best[p - 1], out[p] = out[p - 1];
        best[p] = v, out[p] = i;
    }
    return true;
}
