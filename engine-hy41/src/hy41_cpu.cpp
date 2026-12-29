// hy41_cpu.cpp (24 Dec 2026): see hy41_cpu.hpp. Built with -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mprefer-vector-width=256, or for
// AVX2 with -mavx2 -mfma -mf16c -mbmi2: the same results, bit for bit
#include "hy41_cpu.hpp"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

// All of it in 256-bit steps on purpose: this processor (Xeon Bronze 3106) falls to 0.8 GHz under 512-bit products and holds 1.3 GHz under 256-bit ones
namespace {
// what differs between a build with AVX-512 VL and one with AVX2 and FMA only
#ifdef __AVX512VL__
inline __m128i low8(__m256i v) { return _mm256_cvtepi32_epi8(v); }
inline __m256 times2n(__m256 p, __m256 n) { return _mm256_scalef_ps(p, n); }
inline unsigned same(__m256i a, __m256i b) { return _mm256_cmpeq_epi32_mask(a, b); }
inline unsigned above(__m256 a, __m256 b) { return _mm256_cmp_ps_mask(a, b, _CMP_GT_OQ); }
#else
inline __m128i low8(__m256i v) {          // (-127 .. 127: nothing saturates)
    const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return _mm_packs_epi16(w, w);
}
inline __m256 times2n(__m256 p, __m256 n) {   // n in -126 .. 127 (vexp's limits)
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
inline unsigned same(__m256i a, __m256i b) { return (unsigned) _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))); }
inline unsigned above(__m256 a, __m256 b) { return (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_GT_OQ)); }
#endif
struct Qx {                               // a token's input in 8 bits, every 128 columns with a scale of their own; each block of 8 columns as columns 0 2 4 6 | 1 3 5 7
    alignas(64) int8_t v[LAT];
    int sum[LAT / 128];                   // 8 times the sum of a group's numbers
    float s[LAT / 128];
};
inline float hmax(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}
void quant(const float* x, int n, Qx& q) {
    const __m256 ab = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128i ord = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int g = 0; g < n / 128; ++g) {
        __m256 m = _mm256_setzero_ps();
        for (int i = g * 128; i < g * 128 + 128; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(x + i), ab));
        const float mx = hmax(m);
        const __m256 k = _mm256_set1_ps(mx > 0 ? 127.f / mx : 0.f);
        q.s[g] = mx / 127.f;
        __m256i a = _mm256_setzero_si256();
        for (int i = g * 128; i < g * 128 + 128; i += 8) {
            const __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), k));
            a = _mm256_add_epi32(a, v);
            _mm_storel_epi64((__m128i*) (q.v + i), _mm_shuffle_epi8(low8(v), ord));
        }
        const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)), u = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
        q.sum[g] = 8 * _mm_cvtsi128_si32(_mm_add_epi32(u, _mm_shuffle_epi32(u, 0xb1)));
    }
}
// a += b in place: GCC 13 would copy every sum once a round, and the loop below runs at the four instructions a clock the processor takes in
inline __attribute__((always_inline)) void add(__m256i& a, __m256i b) { __asm__("vpaddw %1, %0, %0" : "+v"(a) : "v"(b)); }
// y[j][16 (s - s0) + row] = W x_j for the strips s0 .. s1 - 1 (G groups of 128 columns a row)
template <int J> void strips(const uint8_t* W, const uint8_t* S, int s0, int s1, int G, const Qx* const* q, float* const* y) {
    const __m256i one = _mm256_set1_epi16(1);
    __m256i m4 = _mm256_set1_epi8(15);
    __asm__("" : "+v"(m4));   // (kept in a register)
    const uint8_t* w = W + (size_t) s0 * G * 1024;
    const uint8_t* sc = S + (size_t) s0 * G * 32;
    for (int s = s0; s < s1; ++s) {
        __m256 acc[J][2];
        for (int j = 0; j < J; ++j) acc[j][0] = acc[j][1] = _mm256_setzero_ps();
        for (int g = 0; g < G; ++g, sc += 32) {
            __m256i t[J][2];
#pragma GCC unroll 4
            for (int j = 0; j < J; ++j) t[j][0] = t[j][1] = _mm256_set1_epi32(-q[j]->sum[g]);
#pragma GCC unroll 1
            for (int f = 0; f < 2; ++f, w += 512) {
                __m256i a[J][2][2];   // sums of 8 pairs of products, each at most 2 * 15 * 127: they fit in 16 bits
#pragma GCC unroll 4
                for (int j = 0; j < J; ++j)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c) a[j][c >> 1][c & 1] = _mm256_setzero_si256();
#pragma GCC unroll 8
                for (int b = 0; b < 8; ++b) {
                    const uint8_t* v = w + b * 64;
                    _mm_prefetch((const char*) v + 1536, _MM_HINT_T0);
                    __m256i lo[2], hi[2];
#pragma GCC unroll 2
                    for (int i = 0; i < 2; ++i) {
                        const __m256i u = _mm256_load_si256((const __m256i*) (v + 32 * i));
                        lo[i] = _mm256_and_si256(u, m4), hi[i] = _mm256_and_si256(_mm256_srli_epi16(u, 4), m4);
                    }
#pragma GCC unroll 4
                    for (int j = 0; j < J; ++j) {
                        const int32_t* x = (const int32_t*) (q[j]->v + g * 128 + f * 64) + 2 * b;
                        const __m256i x0 = _mm256_set1_epi32(x[0]), x1 = _mm256_set1_epi32(x[1]);
#pragma GCC unroll 2
                        for (int i = 0; i < 2; ++i) add(a[j][i][0], _mm256_maddubs_epi16(lo[i], x0)), add(a[j][i][1], _mm256_maddubs_epi16(hi[i], x1));
                    }
                }
#pragma GCC unroll 4
                for (int j = 0; j < J; ++j)
#pragma GCC unroll 2
                    for (int i = 0; i < 2; ++i) t[j][i] = _mm256_add_epi32(t[j][i], _mm256_add_epi32(_mm256_madd_epi16(a[j][i][0], one), _mm256_madd_epi16(a[j][i][1], one)));
            }
#pragma GCC unroll 2
            for (int i = 0; i < 2; ++i) {
                const __m256 k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (sc + 16 * i))), 16));
#pragma GCC unroll 4
                for (int j = 0; j < J; ++j) acc[j][i] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(t[j][i]), _mm256_set1_ps(q[j]->s[g])), k, acc[j][i]);
            }
        }
        for (int j = 0; j < J; ++j)
            for (int i = 0; i < 2; ++i) _mm256_storeu_ps(y[j] + 16 * (s - s0) + 8 * i, acc[j][i]);
    }
}
void strips_n(const uint8_t* W, const uint8_t* S, int s0, int s1, int G, const Qx* const* q, float* const* y, int n) {
    for (; n >= 4; n -= 4, q += 4, y += 4) strips<4>(W, S, s0, s1, G, q, y);
    if (n == 3) strips<3>(W, S, s0, s1, G, q, y);
    else if (n == 2) strips<2>(W, S, s0, s1, G, q, y);
    else if (n) strips<1>(W, S, s0, s1, G, q, y);
}
inline __m256 vexp(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.f)), _mm256_set1_ps(-87.f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.f / 720);
    for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    return times2n(p, n);
}
void swiglu(const float* g, const float* u, float* h, int n) {
    const __m256 c = _mm256_set1_ps(CLAMP), nc = _mm256_set1_ps(-CLAMP), one = _mm256_set1_ps(1.f), z = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 a = _mm256_min_ps(_mm256_loadu_ps(g + i), c), b = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(u + i), c), nc);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(one, vexp(_mm256_sub_ps(z, a)))), b));
    }
}
constexpr int GS = 8, DS = 8, MAXJ = TW * TK, GP = FEC / 16 / GS, DP = LAT / 16 / DS;   // strips a task (128 rows); an expert's tasks: gate and up, down
}   // namespace
struct CpuExperts::Work {
    const CpuJob* jobs = nullptr;
    int n = 0, T = 0;
    const float* lat = nullptr;
    const uint16_t* lat16 = nullptr;
    const float* ls = nullptr;
    float* out = nullptr;
    std::atomic<int> q{0}, gd{0}, dd{0};
    std::atomic<int> left[MAXJ];
    std::atomic<uint8_t> cg[MAXJ * GP], cd[DP];   // tasks somebody has taken: of the first step by job, of the second
    std::atomic<int> ready{0};
    Qx* x = nullptr;                      // [MOST]
    std::vector<int> at;                  // a job's first (job, token) pair
    int pairs = 0;
    alignas(64) float h[MAXJ][FEC];
    Qx* hq = nullptr;
};
bool CpuExperts::supported() {
#ifdef __AVX512VL__
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi2");
#endif
}
std::vector<int> helper_cpus;
void pin_to(const std::vector<int>& cpus) {
    if (cpus.empty()) return;
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int c : cpus) CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
CpuExperts::CpuExperts(std::vector<int> cpus, int threads) : cpus_(std::move(cpus)), nt_(threads) {
    w_ = new (std::align_val_t(64)) Work;
    w_->hq = (Qx*) std::aligned_alloc(64, sizeof(Qx) * MAXJ), w_->x = (Qx*) std::aligned_alloc(64, sizeof(Qx) * MOST);
    w_->at.resize(MAXJ + 1);
    for (int i = 1; i < nt_; ++i) th_.emplace_back([this, i] { loop(i); });
}
CpuExperts::~CpuExperts() {
    { std::lock_guard<std::mutex> l(mu_); quit_ = true; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
    std::free(w_->hq), std::free(w_->x);
    w_->~Work();
    ::operator delete(w_, std::align_val_t(64));
}
void CpuExperts::loop(int i) {
    if (i < (int) cpus_.size()) pin_to({cpus_[i]});
    unsigned seen = 0;
    for (;;) {
        unsigned g = 0;
        for (int spin = 0; (g = gen_.load(std::memory_order_acquire)) == seen;) {
            if (++spin < 400000) { _mm_pause(); continue; }
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return gen_.load(std::memory_order_acquire) != seen || quit_; });
            if (quit_) return;
        }
        if (quit_) return;
        seen = g;   // (whatever was in between was a warm: nobody waits for those)
        if (g & 1) {
            for (int e = 0; e < nw_; ++e)
                for (int k = 0; k < WARM_STEPS; ++k) { if (gen_.load(std::memory_order_relaxed) != g) goto next; touch(wl_[e].load(std::memory_order_relaxed), i, k); }
        next:;
            continue;
        }
        part(i);
        done_.fetch_add(1, std::memory_order_acq_rel);
    }
}
// step 0 .. 71 of thread me's rows of an expert half: 24 of gate, 24 of up (128 rows of 1536 columns each), 24 of down (256 rows of 768), the scales with the first
void CpuExperts::touch(const uint8_t* half, int me, int k) const {
    static_assert(GP == 6 && DP == 12 && GU_W / GP == 24 * 4096 && DN_W / GP == 24 * 4096, "WARM_STEPS");
    if (me >= GP) return;
    const int m = k / 24, i = k % 24;
    const uint8_t* p = half + (m == 0 ? OFF_G : m == 1 ? OFF_U : OFF_D) + (size_t) me * 24 * 4096 + i * 4096;
    if (i == 0) for (const uint8_t *q = half + (m == 0 ? OFF_GS : m == 1 ? OFF_US : OFF_DS) + (size_t) me * 3072, *e = q + 3072; q < e; q += 64) _mm_prefetch((const char*) q, _MM_HINT_T1);
    for (int o = 0; o < 4096; o += 64) _mm_prefetch((const char*) p + o, _MM_HINT_T1);
}
void CpuExperts::warm(const uint8_t* const* halves, int n) {
    n = std::min(n, WARM);
    for (int i = 0; i < n; ++i) wl_[i].store(halves[i], std::memory_order_relaxed);
    nw_ = n;
    next(true);
}
void CpuExperts::next(bool w) {
    const unsigned g = gen_.load(std::memory_order_relaxed);
    gen_.store(((g >> 1) + 1) << 1 | (w ? 1u : 0u), std::memory_order_release);
    if (nt_ > 1) {
        { std::lock_guard<std::mutex> l(mu_); }   // a sleeper has either seen the new number or is waiting for the call
        cv_.notify_all();
    }
}
void CpuExperts::part(int me) {
    Work& W = *w_;
    for (int t; (t = W.q.fetch_add(1)) < W.T;) {
        if (W.lat) quant(W.lat + (size_t) t * LAT, LAT, W.x[t]);
        else {
            alignas(64) float v[LAT];
            const __m256 k = _mm256_set1_ps(W.ls[t]);
            const __m256i o = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
            for (int i = 0; i < LAT; i += 8) _mm256_store_ps(v + i, _mm256_mul_ps(_mm256_permutevar8x32_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (W.lat16 + (size_t) t * LAT + i))), o), k));
            quant(v, LAT, W.x[t]);
        }
        std::memset(W.out + (size_t) t * LAT, 0, LAT * 4);
        W.ready.fetch_add(1, std::memory_order_acq_rel);
    }
    while (W.ready.load(std::memory_order_acquire) < W.T) _mm_pause();
    // everybody takes the same rows of every expert first (they may be in this core's cache: warm), then what is left of the others'
    auto take = [](std::atomic<uint8_t>& a) { return !a.load(std::memory_order_relaxed) && !a.exchange(1, std::memory_order_acq_rel); };
    for (int d = 0; d < GP; ++d) for (int j = 0, p = (me + d) % GP; j < W.n; ++j) {   // gate and up, 128 units a task
        if (!take(W.cg[j * GP + p])) continue;
        const int s0 = p * GS;
        const CpuJob& J = W.jobs[j];
        alignas(64) float g[TW][GS * 16], u[TW][GS * 16];
        const Qx* q[TW];
        float *yg[TW], *yu[TW];
        for (int i = 0; i < J.n; ++i) q[i] = &W.x[J.t[i]], yg[i] = g[i], yu[i] = u[i];
        strips_n(J.half + OFF_G, J.half + OFF_GS, s0, s0 + GS, LAT / 128, q, yg, J.n);
        strips_n(J.half + OFF_U, J.half + OFF_US, s0, s0 + GS, LAT / 128, q, yu, J.n);
        for (int i = 0; i < J.n; ++i) swiglu(g[i], u[i], W.h[W.at[j] + i] + s0 * 16, GS * 16);
        if (W.left[j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int i = 0; i < J.n; ++i) quant(W.h[W.at[j] + i], FEC, W.hq[W.at[j] + i]);
            W.gd.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    while (W.gd.load(std::memory_order_acquire) < W.n) _mm_pause();
    for (int d = 0; d < DP; ++d) {   // down: a range of the output for every job in order
        const int k = (2 * me + d) % DP, s0 = k * DS;
        if (!take(W.cd[k])) continue;
        alignas(64) float y[TW][DS * 16];
        for (int j = 0; j < W.n; ++j) {
            const CpuJob& J = W.jobs[j];
            const Qx* q[TW];
            float* yy[TW];
            for (int i = 0; i < J.n; ++i) q[i] = &W.hq[W.at[j] + i], yy[i] = y[i];
            strips_n(J.half + OFF_D, J.half + OFF_DS, s0, s0 + DS, FEC / 128, q, yy, J.n);
            for (int i = 0; i < J.n; ++i) {
                float* o = W.out + (size_t) J.t[i] * LAT + s0 * 16;
                const __m256 w = _mm256_set1_ps(J.w[i]);
                for (int r = 0; r < DS * 16; r += 8) _mm256_storeu_ps(o + r, _mm256_fmadd_ps(_mm256_load_ps(y[i] + r), w, _mm256_loadu_ps(o + r)));
            }
        }
        W.dd.fetch_add(1, std::memory_order_acq_rel);
    }
    while (W.dd.load(std::memory_order_acquire) < DP) _mm_pause();
}
void CpuExperts::start(const CpuJob* jobs, int n, const float* lat, int T, float* out) {
    Work& W = *w_;
    W.T = T, W.lat = lat, W.out = out, W.q = 0, W.ready = 0;
    launch(jobs, n);
}
void CpuExperts::begin(const uint16_t* lat16, const float* ls, int T, float* out) {
    Work& W = *w_;
    W.T = T, W.lat = nullptr, W.lat16 = lat16, W.ls = ls, W.out = out, W.q = 0, W.ready = 0;
    go(nullptr, 0);
}
void CpuExperts::more(const CpuJob* jobs, int n) {   // as many at once as have MAXJ inputs
    for (int j = 0; j < n;) {
        int k = j, p = 0;
        while (k < n && p + jobs[k].n <= MAXJ) p += jobs[k++].n;
        go(jobs + j, k - j), j = k;
    }
}
void CpuExperts::launch(const CpuJob* jobs, int n) {
    Work& W = *w_;
    W.jobs = jobs, W.n = n;
    W.at[0] = 0;
    for (int j = 0; j < n; ++j) W.at[j + 1] = W.at[j] + jobs[j].n, W.left[j].store(GP, std::memory_order_relaxed);
    for (int j = 0; j < n * GP; ++j) W.cg[j].store(0, std::memory_order_relaxed);
    for (auto& x : W.cd) x.store(0, std::memory_order_relaxed);
    W.gd = 0, W.dd = 0, done_ = 0;
    next(false);
}
void CpuExperts::finish() {
    part(0);
    while (done_.load(std::memory_order_acquire) < nt_ - 1) _mm_pause();
}
int least(const float* v, int n) {
    __m256 m = _mm256_set1_ps(1e38f);
    for (int i = 0; i < n; i += 8) m = _mm256_min_ps(m, _mm256_loadu_ps(v + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, m);
    const __m256 k = _mm256_set1_ps(*std::min_element(t, t + 8));
    for (int i = 0; i < n; i += 8)
        if (const unsigned b = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), k, _CMP_EQ_OQ))) return i + __builtin_ctz(b);
    return -1;
}
bool likely(float* logit, const float* bias, int n, int k, int* out) {
    const __m256i no = _mm256_set1_epi32(NOT_YET);
    for (int i = 0; i < n; i += 8) if (same(_mm256_load_si256((const __m256i*) (logit + i)), no)) return false;
    const __m256 one = _mm256_set1_ps(1.f), z = _mm256_setzero_ps();
    float best[33];   // the k best so far, the best first
    for (int i = 0; i <= k; ++i) best[i] = -1e30f;
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_add_ps(_mm256_div_ps(one, _mm256_add_ps(one, vexp(_mm256_sub_ps(z, _mm256_load_ps(logit + i))))), _mm256_loadu_ps(bias + i));
        _mm256_store_si256((__m256i*) (logit + i), no);
        unsigned m = above(v, _mm256_set1_ps(best[k - 1]));
        if (!m) continue;
        alignas(32) float x[8];
        _mm256_store_ps(x, v);
        for (; m; m &= m - 1) {
            const int l = __builtin_ctz(m);
            int p = k - 1;
            if (x[l] <= best[p]) continue;
            for (; p > 0 && best[p - 1] < x[l]; --p) best[p] = best[p - 1], out[p] = out[p - 1];
            best[p] = x[l], out[p] = i + l;
        }
    }
    return true;
}
