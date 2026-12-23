// cpu_pack.cpp (22 Dec 2026): where the CPU's time for an expert goes, and what a faster form of its weights would bring: the rows of today's
// kernels from the first-level cache, from memory, on 1 and on 10 threads; the same weights 16 rows side by side as plain magnitudes and signs.
//   g++ -O3 -std=c++17 -march=cascadelake -pthread cpu_pack.cpp && ./a.out
#include <immintrin.h>
#include <x86intrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include "../src/ds4_quant.hpp"
using namespace ds4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
alignas(64) static uint64_t g2[512];
static inline __m512i mul64(__m512i mag, __mmask64 sg, const int8_t* hi, const uint8_t* lo) {
    const __m512i z = _mm512_setzero_si512(), h = _mm512_loadu_si512(hi);
    const __m512i a = _mm512_dpbusd_epi32(z, mag, _mm512_mask_sub_epi8(h, sg, z, h));
    const __m512i b = _mm512_dpbusd_epi32(z, _mm512_loadu_si512(lo), _mm512_mask_sub_epi8(mag, sg, z, mag));
    return _mm512_add_epi32(_mm512_slli_epi32(a, 8), b);
}
static inline float half1(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
// today's dot_iq2; G 1: scalar loads in place of the gathers
template <int G> static float dot_iq2(const uint8_t* code, const uint8_t* aux, const uint16_t* dp, int sb, const int8_t* hi, const uint8_t* lo) {
    const __m512i par = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), n15 = _mm512_set1_epi8(15);
    __m512 acc = _mm512_setzero_ps();
    alignas(32) uint64_t sg[4];
    alignas(64) uint16_t ii[32];
    for (int b = 0; b < sb; ++b, code += 64, aux += 8, hi += 256, lo += 256) {
        const __m128i n = _mm_loadl_epi64((const __m128i*) aux), l4 = _mm_and_si128(n, _mm_set1_epi8(15)), h4 = _mm_and_si128(_mm_srli_epi16(n, 4), _mm_set1_epi8(15));
        const __m512 s = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(l4, h4)));
        const __m512 sc = _mm512_mul_ps(_mm512_set1_ps(half1(dp[b]) * 0.125f), _mm512_add_ps(_mm512_add_ps(s, s), _mm512_set1_ps(1.f)));
        const __m512i v = _mm512_loadu_si512(code), s7 = _mm512_srli_epi16(v, 9), ix = _mm512_and_si512(v, _mm512_set1_epi16(511));
        _mm_prefetch((const char*) code + 1024, _MM_HINT_T0), _mm_prefetch((const char*) aux + 512, _MM_HINT_T0);
        const __m512i p = _mm512_xor_si512(_mm512_shuffle_epi8(par, _mm512_and_si512(s7, n15)), _mm512_shuffle_epi8(par, _mm512_and_si512(_mm512_srli_epi16(s7, 4), n15)));
        _mm256_store_si256((__m256i*) sg, _mm512_cvtepi16_epi8(_mm512_or_si512(s7, _mm512_and_si512(p, _mm512_set1_epi16(0x80)))));
        __m256i id[4];
        if (G) _mm512_store_si512(ii, ix);
        else {
            const __m512i i0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(ix)), i1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(ix, 1));
            id[0] = _mm512_castsi512_si256(i0), id[1] = _mm512_extracti64x4_epi64(i0, 1), id[2] = _mm512_castsi512_si256(i1), id[3] = _mm512_extracti64x4_epi64(i1, 1);
        }
        for (int k = 0; k < 4; ++k) {
            __m512i m;
            if (G) {
                const uint16_t* j = ii + 8 * k;
                const __m128i a = _mm_insert_epi64(_mm_loadl_epi64((const __m128i*) (g2 + j[0])), (long long) g2[j[1]], 1) ;
                const __m128i bb = _mm_insert_epi64(_mm_loadl_epi64((const __m128i*) (g2 + j[2])), (long long) g2[j[3]], 1);
                const __m128i c = _mm_insert_epi64(_mm_loadl_epi64((const __m128i*) (g2 + j[4])), (long long) g2[j[5]], 1);
                const __m128i d = _mm_insert_epi64(_mm_loadl_epi64((const __m128i*) (g2 + j[6])), (long long) g2[j[7]], 1);
                m = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(a), bb, 1)), _mm256_inserti128_si256(_mm256_castsi128_si256(c), d, 1), 1);
            } else m = _mm512_i32gather_epi64(id[k], g2, 8);
            const __m512i q = mul64(m, _cvtu64_mask64(sg[k]), hi + 64 * k, lo + 64 * k);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), _mm512_permutexvar_ps(_mm512_add_epi32(lane, _mm512_set1_epi32(4 * k)), sc), acc);
        }
    }
    return _mm512_reduce_add_ps(acc);
}
// 16 rows side by side, 256 columns a step: 2-bit magnitudes [1024], signs [512], scales [16][16] bytes (2 s + 1), d [16] f32 (64 bytes): 1856 bytes.
// u: x + 32768 as bytes; the rows' constant is taken off at the end
static constexpr int GB = 1856;
static void rows16_iq2(const uint8_t* p, int sb, const uint8_t* uh, const uint8_t* ul, const float* off, float* out) {
    const __m512i l0 = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0));
    const __m512i l1 = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 8, 8, 8, 25, 25, 25, 25, 43, 43, 43, 43, 0, 0, 0, 0)), n15 = _mm512_set1_epi8(15), z = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < sb; ++b, p += GB, uh += 256, ul += 256) {
        const uint64_t* sg = (const uint64_t*) (p + 1024);
        const uint8_t* sc = p + 1536;
        __m512 ab = _mm512_setzero_ps();
        for (int g = 0; g < 16; ++g) {   // 16 columns
            const __m512i v = _mm512_load_si512(p + 64 * g), a = _mm512_and_si512(v, n15), c = _mm512_and_si512(_mm512_srli_epi16(v, 4), n15);
            __m512i m[4] = {_mm512_shuffle_epi8(l0, a), _mm512_shuffle_epi8(l1, a), _mm512_shuffle_epi8(l0, c), _mm512_shuffle_epi8(l1, c)};
            __m512i h = z, l = z;
            for (int k = 0; k < 4; ++k) {
                const __m512i w = _mm512_mask_sub_epi8(m[k], _load_mask64((__mmask64*) (sg + 4 * g + k)), z, m[k]);
                h = _mm512_dpbusd_epi32(h, _mm512_set1_epi32(*(const int*) (uh + 16 * g + 4 * k)), w);
                l = _mm512_dpbusd_epi32(l, _mm512_set1_epi32(*(const int*) (ul + 16 * g + 4 * k)), w);
            }
            const __m512i q = _mm512_add_epi32(_mm512_slli_epi32(h, 8), l);
            ab = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*) (sc + 16 * g)))), ab);
        }
        acc = _mm512_fmadd_ps(ab, _mm512_load_ps(p + 1792), acc);
    }
    _mm512_storeu_ps(out, _mm512_sub_ps(acc, _mm512_loadu_ps(off)));
}
int main() {
    for (int i = 0; i < 512; ++i) g2[i] = iq2xs_grid[i];
    std::mt19937_64 rn(1);
    const size_t MB = 1u << 20, big = 1024 * MB;
    uint8_t* mem = (uint8_t*) std::aligned_alloc(2 * MB, big);
    madvise(mem, big, MADV_HUGEPAGE);
    for (size_t i = 0; i < big / 8; ++i) ((uint64_t*) mem)[i] = rn();
    alignas(64) static uint8_t hi[4096], lo[4096];
    for (int i = 0; i < 4096; ++i) hi[i] = rn(), lo[i] = rn();
    static float off[16], out[16];
    volatile float sink = 0;
    // cycles for 256 weights, one thread
    auto cyc = [&](const char* n, auto f, double w256) {
        const double hz = [] { const double t = now(); const uint64_t a = __rdtsc(); while (now() - t < 0.02) {} return (double) (__rdtsc() - a) / (now() - t); }();
        double best = 1e18;
        for (int k = 0; k < 5; ++k) { const double t = now(); f(); best = std::min(best, now() - t); }
        std::printf("%-58s %6.1f ns = %5.1f TSC cycles for 256 weights\n", n, best / w256 * 1e9, best / w256 * hz);
    };
    // a row of 4096: 16 superblocks of 64 + 8 + 2 bytes in three places
    auto rows = [&](auto dot, size_t nr, size_t span) {
        float s = 0;
        for (size_t r = 0; r < nr; ++r) {
            const size_t q = r % span;
            s += dot(mem + q * 1024, mem + big / 2 + q * 128, (const uint16_t*) (mem + big / 4 * 3 + q * 32), 16, (const int8_t*) hi, lo);
        }
        sink = sink + s;
    };
    cyc("IQ2 today, rows in L1", [&] { rows(dot_iq2<0>, 20000, 8); }, 20000 * 16.);
    cyc("IQ2 with scalar loads, rows in L1", [&] { rows(dot_iq2<1>, 20000, 8); }, 20000 * 16.);
    cyc("IQ2 today, rows from memory", [&] { rows(dot_iq2<0>, 200000, 200000); }, 200000 * 16.);
    cyc("IQ2 with scalar loads, rows from memory", [&] { rows(dot_iq2<1>, 200000, 200000); }, 200000 * 16.);
    auto r16 = [&](size_t n, size_t span) { for (size_t r = 0; r < n; ++r) rows16_iq2(mem + r % span * 16 * GB, 16, hi, lo, off, out); sink = sink + out[3]; };
    cyc("16 rows side by side, from L1 / L2", [&] { r16(4000, 2); }, 4000 * 256.);
    cyc("16 rows side by side, from memory", [&] { r16(30000, 30000); }, 30000 * 256.);
    for (int nt : {5, 9, 10}) {
        auto par = [&](const char* n, double bytes, auto f) {   // every thread its own stretch of memory
            double best = 1e9;
            for (int k = 0; k < 4; ++k) {
                std::vector<std::thread> th;
                std::atomic<int> go{0};
                std::vector<double> t1((size_t) nt);
                double t0 = 0;
                for (int i = 0; i < nt; ++i) th.emplace_back([&, i] { ++go; while (go.load() <= nt) _mm_pause(); f(i); t1[(size_t) i] = now(); });
                while (go.load() < nt) {}
                t0 = now(), ++go;
                for (auto& t : th) t.join();
                double e = 0;
                for (double t : t1) e = std::max(e, t);
                best = std::min(best, e - t0);
            }
            std::printf("%2d threads: %-46s %6.1f GB/s\n", nt, n, bytes / best / 1e9);
            return best;
        };
        const size_t nr = 20000;
        const double a = par("IQ2 today", nt * (double) nr * 16 * 74, [&](int i) {
            float s = 0;
            for (size_t r = 0; r < nr; ++r) { const size_t q = (size_t) i * 40000 + r; s += dot_iq2<0>(mem + q * 1024, mem + big / 2 + q * 128, (const uint16_t*) (mem + big / 4 * 3 + q * 32), 16, (const int8_t*) hi, lo); }
            sink = s; });
        const double b = par("IQ2 with scalar loads", nt * (double) nr * 16 * 74, [&](int i) {
            float s = 0;
            for (size_t r = 0; r < nr; ++r) { const size_t q = (size_t) i * 40000 + r; s += dot_iq2<1>(mem + q * 1024, mem + big / 2 + q * 128, (const uint16_t*) (mem + big / 4 * 3 + q * 32), 16, (const int8_t*) hi, lo); }
            sink = s; });
        const double c = par("16 rows side by side", nt * 3000. * 16 * GB, [&](int i) {
            float o[16];
            for (size_t r = 0; r < 3000; ++r) rows16_iq2(mem + ((size_t) i * 3000 + r) * 16 * GB, 16, hi, lo, off, o);
            sink = o[1]; });
        par("only reading", nt * 64. * MB, [&](int i) { __m512i s = _mm512_setzero_si512(); const uint8_t* q = mem + (size_t) i * 100 * MB; for (size_t k = 0; k < 64 * MB; k += 64) s = _mm512_xor_si512(s, _mm512_load_si512(q + k)); sink = (float) _mm512_reduce_add_epi32(s); });
        const double w = nt * (double) nr * 4096, e = 25165824.;
        std::printf("            an expert's 25 M weights at that pace: %.0f, %.0f, side by side %.0f us\n", a / w * e * 1e6, b / w * e * 1e6, c / (nt * 3000. * 16 * 4096) * e * 1e6);
    }
}
