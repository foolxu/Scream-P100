// ds4_cpu.cpp (22 Dec 2026): see ds4_cpu.hpp. Weights as bytes times 16-bit activations (AVX-512 VNNI, two byte products), scaled and summed in
// FP32. Built with -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -mf16c -mbmi2; supported() is checked at run time.
#include "ds4_cpu.hpp"
#ifdef DS41
#include "ds41_cpu.hpp"
#endif

#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <cstdlib>

namespace ds4 {
#if defined(DS41) && defined(__AVX512VNNI__)
const Tables41 T41;
#endif
namespace {
constexpr int FEh = EH, Nn = EN, CG = 32, CD = 128;   // a card's hidden units; rows a chunk of gate / up (of both) and of down
#ifdef __AVX512VNNI__
#ifndef DS41
struct Tables {
    alignas(64) uint64_t g2[512];     // IQ2_XS: 8 magnitudes (bytes)
    alignas(64) uint32_t g3[256];     // IQ3_XXS: 4
    Tables() {
        for (int i = 0; i < 512; ++i) g2[i] = iq2xs_grid[i];
        for (int i = 0; i < 256; ++i) g3[i] = iq3xxs_grid[i];
    }
};
const Tables T;
#endif
// 64 weights as magnitudes (u8) and signs (a bit each) times x: 16 sums of 4 products. B8: x is a byte (its step belongs to 256 values, bs of
// the dot products below); else x = 256 hi + lo (hi signed, lo unsigned) of one step a token
template <bool B8> inline __m512i mul64(__m512i mag, __mmask64 sg, const int8_t* hi, const uint8_t* lo) {
    const __m512i z = _mm512_setzero_si512(), h = _mm512_loadu_si512(hi);
    const __m512i a = _mm512_dpbusd_epi32(z, mag, _mm512_mask_sub_epi8(h, sg, z, h));
    if (B8) return a;
    const __m512i b = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(lo), _mm512_mask_sub_epi8(mag, sg, z, mag));
    return _mm512_add_epi32(_mm512_slli_epi32(a, 8), b);
}
#ifdef DS41
template <uint32_t TY> inline float dot41(const MatFmt& f, const uint8_t* half, int r, const int8_t* hi, const uint8_t* lo) {
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    Row41 R(f, half, r, 0);
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < f.un / 2; ++i, R.code += 2 * R.cb, R.aux += 2 * R.ab, R.a2 += 2 * R.a2b, hi += 64, lo += 64) {
        if (!(i & 7)) _mm_prefetch((const char*) R.code + 1024, _MM_HINT_T0), _mm_prefetch((const char*) R.aux + 1024, _MM_HINT_T0);
        __m512i mag;
        __mmask64 sg;
        __m128i sc;
        pair41<TY, 1>(R.code, R.aux, R.a2, mag, sg, sc);
        const __m512 k = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(_mm_mul_ps(_mm_cvtepi32_ps(sc), _mm_set1_ps(R.step(i)))));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(mul64<false>(mag, sg, hi, lo)), k, acc);
    }
    return _mm512_reduce_add_ps(acc);
}
template <bool B8> inline float dot(const MatFmt& f, const uint8_t* half, int r, const int8_t* hi, const uint8_t* lo, const float*) {
    static_assert(!B8 || true);
    switch (f.type) {
        case q4e::G_IQ1_S: return dot41<q4e::G_IQ1_S>(f, half, r, hi, lo);
        case q4e::G_IQ1_M: return dot41<q4e::G_IQ1_M>(f, half, r, hi, lo);
        case q4e::G_IQ2_XXS: return dot41<q4e::G_IQ2_XXS>(f, half, r, hi, lo);
        case q4e::G_IQ2_XS: return dot41<q4e::G_IQ2_XS>(f, half, r, hi, lo);
        default: return dot41<q4e::G_IQ2_S>(f, half, r, hi, lo);
    }
}
#else
inline float half1(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
template <bool B8> inline float dot_iq2(const uint8_t* code, const uint8_t* aux, const uint16_t* dp, int sb, const int8_t* hi, const uint8_t* lo, const float* bs) {
    const __m512i par = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i n15 = _mm512_set1_epi8(15);
    __m512 acc = _mm512_setzero_ps();
    alignas(32) uint64_t sg[4];
    for (int b = 0; b < sb; ++b, code += 64, aux += 8, hi += 256, lo += 256) {
        // the 16 scales of a superblock: d * (2 s + 1) / 8, the low nibble first
        const __m128i n = _mm_loadl_epi64((const __m128i*) aux), l4 = _mm_and_si128(n, _mm_set1_epi8(15)), h4 = _mm_and_si128(_mm_srli_epi16(n, 4), _mm_set1_epi8(15));
        const __m512 s = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(l4, h4)));
        const __m512 sc = _mm512_mul_ps(_mm512_set1_ps(half1(dp[b]) * (B8 ? 0.125f * bs[b] : 0.125f)), _mm512_add_ps(_mm512_add_ps(s, s), _mm512_set1_ps(1.f)));
        // 32 codes: 9 bits of codebook, 7 signs; the 8th sign makes their count even
        const __m512i v = _mm512_loadu_si512(code), s7 = _mm512_srli_epi16(v, 9), ix = _mm512_and_si512(v, _mm512_set1_epi16(511));
        _mm_prefetch((const char*) code + 1024, _MM_HINT_T0), _mm_prefetch((const char*) aux + 512, _MM_HINT_T0);
        const __m512i p = _mm512_xor_si512(_mm512_shuffle_epi8(par, _mm512_and_si512(s7, n15)), _mm512_shuffle_epi8(par, _mm512_and_si512(_mm512_srli_epi16(s7, 4), n15)));
        _mm256_store_si256((__m256i*) sg, _mm512_cvtepi16_epi8(_mm512_or_si512(s7, _mm512_and_si512(p, _mm512_set1_epi16(0x80)))));
        const __m512i i0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(ix)), i1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(ix, 1));
        const __m256i id[4] = {_mm512_castsi512_si256(i0), _mm512_extracti64x4_epi64(i0, 1), _mm512_castsi512_si256(i1), _mm512_extracti64x4_epi64(i1, 1)};
        for (int k = 0; k < 4; ++k) {
            const __m512i q = mul64<B8>(_mm512_i32gather_epi64(id[k], T.g2, 8), _cvtu64_mask64(sg[k]), hi + 64 * k, lo + 64 * k);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), _mm512_permutexvar_ps(_mm512_add_epi32(lane, _mm512_set1_epi32(4 * k)), sc), acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}
template <bool B8> inline float dot_iq3(const uint8_t* code, const uint8_t* aux, const uint16_t* dp, int sb, const int8_t* hi, const uint8_t* lo, const float* bs) {
    __m512 acc = _mm512_setzero_ps();
    const __m512i two = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    for (int b = 0; b < sb; ++b, code += 64, aux += 32) {
        _mm_prefetch((const char*) code + 1024, _MM_HINT_T0), _mm_prefetch((const char*) aux + 512, _MM_HINT_T0);
        const __m256i w = _mm256_loadu_si256((const __m256i*) aux), sh = _mm256_srli_epi32(w, 28);
        const __m512 sc = _mm512_castps256_ps512(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(sh, sh), _mm256_set1_epi32(1))),
                                                               _mm256_set1_ps(half1(dp[b]) * (B8 ? 0.25f * bs[b] : 0.25f))));
        for (int k = 0; k < 4; ++k, hi += 64, lo += 64) {
            uint64_t w2;
            std::memcpy(&w2, aux + 8 * k, 8);
            uint64_t s = _pdep_u64(w2 & 0x0fffffffu, 0x7f7f7f7fu) | _pdep_u64((w2 >> 32) & 0x0fffffffu, 0x7f7f7f7fu) << 32;
            uint64_t p = s ^ (s >> 4 & 0x0f0f0f0f0f0f0f0full);
            p ^= p >> 2 & 0x3f3f3f3f3f3f3f3full, p ^= p >> 1 & 0x7f7f7f7f7f7f7f7full;
            s |= (p & 0x0101010101010101ull) << 7;
            const __m512i g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (code + 16 * k))), T.g3, 4);
            const __m512i q = mul64<B8>(g, _cvtu64_mask64(s), hi, lo);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), _mm512_permutexvar_ps(_mm512_add_epi32(two, _mm512_set1_epi32(2 * k)), sc), acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}
template <bool B8> inline float dot_mx(const uint8_t* code, const uint8_t* aux, int sb, const int8_t* hi, const uint8_t* lo, const float* bs) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i ord = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    const __m256i n15 = _mm256_set1_epi8(15);
    __m512 acc = _mm512_setzero_ps();
    for (int k = 0; k < 4 * sb; ++k, code += 32, hi += 64, lo += 64) {   // two blocks: 16 low nibbles, then the 16 high ones, each
        const __m256i q = _mm256_loadu_si256((const __m256i*) code);
        const __m512i v = _mm512_permutexvar_epi64(ord, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, n15)), _mm256_and_si256(_mm256_srli_epi16(q, 4), n15), 1));
        const uint32_t u[2] = {((uint32_t) aux[2 * k] - 1u) << 23, ((uint32_t) aux[2 * k + 1] - 1u) << 23};   // 2^(e - 128)
        float s[2];
        std::memcpy(s, u, 8);
        if (B8) s[0] *= bs[k >> 2], s[1] *= bs[k >> 2];
        const __m512i r = mul64<B8>(_mm512_shuffle_epi8(lut, v), _mm512_test_epi8_mask(v, _mm512_set1_epi8(8)), hi, lo);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), _mm512_insertf32x8(_mm512_set1_ps(s[0]), _mm256_set1_ps(s[1]), 1), acc);
    }
    return _mm512_reduce_add_ps(acc);
}
template <bool B8> inline float dot(const MatFmt& f, const uint8_t* half, int r, const int8_t* hi, const uint8_t* lo, const float* bs) {
    const size_t k = (size_t) r * f.sb;
    const uint8_t *code = half + f.code + k * MatFmt::code_b(f.type), *aux = half + f.aux + k * MatFmt::aux_b(f.type);
    const uint16_t* d = (const uint16_t*) (half + f.d) + k;
    if (f.type == q4e::G_IQ2_XS) return dot_iq2<B8>(code, aux, d, f.sb, hi, lo, bs);
    if (f.type == q4e::G_IQ3_XXS) return dot_iq3<B8>(code, aux, d, f.sb, hi, lo, bs);
    return dot_mx<B8>(code, aux, f.sb, hi, lo, bs);
}
#endif
// n values as bytes of a step each 256 (their largest at 127), as llama.cpp's own CPU code has them
void split8(const float* x, int n, int8_t* hi, float* bs) {
    for (int b = 0; b < n / 256; ++b, x += 256, hi += 256) {
        __m512 m = _mm512_setzero_ps();
        for (int i = 0; i < 256; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
        const float mx = _mm512_reduce_max_ps(m), st = mx > 0 ? mx / 127.f : 1.f;
        const __m512 inv = _mm512_set1_ps(1.f / st);
        for (int i = 0; i < 256; i += 16) _mm_storeu_si128((__m128i*) (hi + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), inv))));
        bs[b] = st;
    }
}
// n values as 16-bit integers of a common step (their largest at 32000), split into bytes; returns the step
float split16(const float* x, int n, int8_t* hi, uint8_t* lo) {
    __m512 m = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    const float mx = _mm512_reduce_max_ps(m), st = mx > 0 ? mx / 32000.f : 1.f;
    const __m512 inv = _mm512_set1_ps(1.f / st);
    for (int i = 0; i < n; i += 16) {
        const __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), inv));
        _mm_storeu_si128((__m128i*) (lo + i), _mm512_cvtepi32_epi8(v));
        _mm_storeu_si128((__m128i*) (hi + i), _mm512_cvtepi32_epi8(_mm512_srai_epi32(v, 8)));
    }
    return st;
}
#else   // a build without AVX-512 VNNI: the same steps in plain code, only to test the engine around them (DS4_CPU_PLAIN=1)
template <bool B8> inline float dot(const MatFmt& f, const uint8_t* half, int r, const int8_t* hi, const uint8_t* lo, const float* bs) {
    float w[Nn];
    unpack_row(f, half, r, w);
    float s = 0;
#ifdef DS41
    const int n = 32 * f.un;
#else
    const int n = 256 * f.sb;
#endif
    for (int i = 0; i < n; ++i) s += w[i] * (B8 ? (float) hi[i] * bs[i / 256] : (float) (256 * hi[i] + lo[i]));
    return s;
}
void split8(const float* x, int n, int8_t* hi, float* bs) {
    for (int b = 0; b < n / 256; ++b, x += 256, hi += 256) {
        float mx = 0;
        for (int i = 0; i < 256; ++i) mx = std::max(mx, std::fabs(x[i]));
        bs[b] = mx > 0 ? mx / 127.f : 1.f;
        for (int i = 0; i < 256; ++i) hi[i] = (int8_t) std::lrint(x[i] / bs[b]);
    }
}
float split16(const float* x, int n, int8_t* hi, uint8_t* lo) {
    float mx = 0;
    for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
    const float st = mx > 0 ? mx / 32000.f : 1.f;
    for (int i = 0; i < n; ++i) {
        const int v = (int) std::lrint(x[i] / st);
        lo[i] = (uint8_t) (v & 255), hi[i] = (int8_t) (v >> 8);
    }
    return st;
}
#endif
}  // namespace

void take_x(const uint32_t* w, uint32_t tag, float scale, float* out) {
#ifdef __AVX512VNNI__
    const __m512i tg = _mm512_set1_epi32((int) tag);
    const __m512 sc = _mm512_set1_ps(scale);
    for (int i = 0; i < Nn; i += 16) {
        __m512i v = _mm512_load_si512(w + i);
        while (_mm512_cmpneq_epi32_mask(_mm512_srli_epi32(v, 16), tg)) {
            _mm_pause();
            v = _mm512_load_si512(*(const uint32_t* const volatile*) &w + i);
        }
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_cvtph_ps(_mm512_cvtepi32_epi16(v)), sc));
    }
#else
    const volatile uint32_t* p = w;
    for (int i = 0; i < Nn; ++i) {
        uint32_t v;
        while ((v = p[i]) >> 16 != tag) _mm_pause();
        const uint32_t e = v >> 10 & 31, m = v & 1023;   // f16 -> f32
        const float f = e ? std::ldexp((float) (m | 1024), (int) e - 25) : std::ldexp((float) m, -24);
        out[i] = (v & 0x8000 ? -f : f) * scale;
    }
#endif
}
#ifdef __AVX512VNNI__
const bool CPU_VNNI = true;
#else
const bool CPU_VNNI = false;
#endif
bool CpuExperts::supported() {
#ifdef __AVX512VNNI__
    for (int ok : {__builtin_cpu_supports("avx512f"), __builtin_cpu_supports("avx512bw"), __builtin_cpu_supports("avx512dq"), __builtin_cpu_supports("avx512vl"),
                   __builtin_cpu_supports("avx512vnni"), __builtin_cpu_supports("bmi2")})
        if (!ok) return false;
    return true;
#else
    return std::getenv("DS4_CPU_PLAIN");   // (a copy to the cards is much faster than this code)
#endif
}
CpuExperts::CpuExperts(int n) : left_(64) {
    for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
}
CpuExperts::~CpuExperts() {
    quit_ = true;
    { std::lock_guard<std::mutex> l(mu_); job_.fetch_add(1); }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}
void CpuExperts::loop(int) {
    long seen = 0;
    for (;;) {
        // spin while a reply is being written (a thread that slept takes longer to come back than an expert), then sleep
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; job_.load(std::memory_order_acquire) == seen; ++k) {
            _mm_pause();
            if ((k & 1023) == 1023 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(spin_ms)) {
                std::unique_lock<std::mutex> l(mu_);
                asleep_.fetch_add(1);
                cv_.wait(l, [&] { return job_.load(std::memory_order_acquire) != seen; });
                asleep_.fetch_sub(1);
            }
        }
        if (quit_) return;
        busy_.fetch_add(1, std::memory_order_seq_cst);
        seen = job_.load(std::memory_order_acquire);
        work();
        busy_.fetch_sub(1, std::memory_order_acq_rel);
    }
}
void CpuExperts::start(const CpuExpert* e, int n, int Tn, float* y) {
    next_.store(1 << 30, std::memory_order_seq_cst);             // a worker that comes only now finds nothing to do
    while (busy_.load(std::memory_order_seq_cst)) _mm_pause();   // no worker of the last job still looks at its counters
    if ((size_t) n > left_.size()) { std::vector<std::atomic<int>> v((size_t) n); left_.swap(v); }
    e_.assign(e, e + n), first_.assign((size_t) Tn + 1, n);
    for (int i = n - 1; i >= 0; --i) first_[(size_t) e[i].t] = i;
    for (int t = Tn - 1; t >= 0; --t) first_[(size_t) t] = std::min(first_[(size_t) t], first_[(size_t) t + 1]);
    if (h_.size() < (size_t) n * NCARD * FEh) h_.resize((size_t) n * NCARD * FEh);
    if (x_.size() < (size_t) (Tn + n) * 2 * Nn + 64) x_.resize((size_t) (Tn + n) * 2 * Nn + 64), xb_ = (uint8_t*) (((uintptr_t) x_.data() + 63) & ~(uintptr_t) 63);   // the tokens' x (hi | lo), then the experts' h
    st_.assign((size_t) (Tn + n), 1.f);
    for (int t = 0; t < Tn; ++t)
        if (first_[(size_t) t] < first_[(size_t) t + 1]) split(e[first_[(size_t) t]].x, Nn, t);
    y_ = y, n_ = n, T_ = Tn;
    for (int i = 0; i < n; ++i) left_[(size_t) i].store(NCARD * FEh / CG + 1, std::memory_order_relaxed);
    ngu_ = n * NCARD * FEh / CG, ntot_ = ngu_ + Tn * Nn / CD;
    done_.store(0, std::memory_order_relaxed), next_.store(0, std::memory_order_release);
    job_.fetch_add(1, std::memory_order_acq_rel);
    if (asleep_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> l(mu_);
        cv_.notify_all();
    }
}
void CpuExperts::split(const float* x, int n, int i) {
    if (bits8 && EN == 4096) split8(x, n, xhi(i), xst(i)), st_[(size_t) i] = 1.f;
    else st_[(size_t) i] = split16(x, n, xhi(i), xlo(i));
}
template <bool B8> void CpuExperts::gu(int c) {
    const int i = c / (NCARD * FEh / CG), r0 = c % (NCARD * FEh / CG) * CG, k = r0 / FEh;
    const CpuExpert& e = e_[(size_t) i];
    float *he = h_.data() + (size_t) i * NCARD * FEh, *h = he + r0;
    // (all a row's loop reads is this thread's own: a line shared with a counter other threads write costs an expert 0.42 ms instead of 0.28)
    const float st = st_[(size_t) e.t];
    const MatFmt fg = e.f[k]->gate, fu = e.f[k]->up;
    const uint8_t *half = e.half[k], *lo = xlo(e.t);
    const int8_t* hi = xhi(e.t);
    const float* bs = xst(e.t);
    float gv[CG], hv[CG];
    for (int r = 0; r < CG; ++r) gv[r] = dot<B8>(fg, half, r0 % FEh + r, hi, lo, bs);
    for (int r = 0; r < CG; ++r) {
        const float g = std::min(gv[r] * st, 10.f), u = std::max(-10.f, std::min(dot<B8>(fu, half, r0 % FEh + r, hi, lo, bs) * st, 10.f));
        hv[r] = g / (1.f + std::exp(-g)) * u;
    }
    std::memcpy(h, hv, sizeof hv);
    // the expert's last chunk splits its hidden units for the down rows
    if (left_[(size_t) i].fetch_sub(1, std::memory_order_acq_rel) == 2) {
        split(he, NCARD * FEh, T_ + i);
        left_[(size_t) i].store(0, std::memory_order_release);
    }
}
template <bool B8> void CpuExperts::down(int c) {
    const int t = c / (Nn / CD), r0 = c % (Nn / CD) * CD;
    float y[CD] = {};
    for (int i = first_[(size_t) t]; i < first_[(size_t) t + 1]; ++i) {
        const CpuExpert& e = e_[(size_t) i];
        while (left_[(size_t) i].load(std::memory_order_acquire)) _mm_pause();
        const int8_t* hi = xhi(T_ + i);
        const uint8_t* lo = xlo(T_ + i);
        const float* bs = xst(T_ + i);
        const float w = e.w * st_[(size_t) (T_ + i)];
        for (int r = 0; r < CD; ++r) {
            float acc = 0.f;
            for (int k = 0; k < NCARD; ++k) acc += dot<B8>(e.f[k]->down, e.half[k], r0 + r, hi + k * FEh, lo + k * FEh, bs + k * (FEh / 256));
            y[r] += w * acc;
        }
    }
    std::memcpy(y_ + (size_t) t * Nn + r0, y, sizeof y);
}
void CpuExperts::work() {
    for (;;) {
        const int c = next_.fetch_add(1, std::memory_order_acq_rel);
        if (c >= ntot_) return;
        if (bits8 && EN == 4096) { if (c < ngu_) gu<true>(c); else down<true>(c - ngu_); }
        else if (c < ngu_) gu<false>(c); else down<false>(c - ngu_);
        done_.fetch_add(1, std::memory_order_acq_rel);
    }
}
void CpuExperts::wait() {
    work();
    while (done_.load(std::memory_order_acquire) < ntot_) _mm_pause();
}
}  // namespace ds4
