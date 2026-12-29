// ds4_cpub.cpp (23 Dec 2026): see ds4_cpub.hpp. Built with the same flags as ds4_cpu.cpp; without AVX-512 VNNI the same steps in plain code (tests only).
#include "ds4_cpub.hpp"
#ifdef DS41
#include "ds41_cpu.hpp"
#endif

#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
namespace ds4 {
namespace {
constexpr int FEh = EH, Nn = EN, NR = 32, SB = 256, CB = 512, HB = EN == 4096 ? 512 : ((EH % 384 == 0) ? 384 : 192);   // HB: the hidden units of a task, and the columns of down's packs
// 32 rows x 512 (HB) columns as int8: [column / 4][row][4], the rows' steps and -128 times their sums
struct Pack {
    alignas(64) int8_t q[CB / 4][NR][4];
    alignas(64) int32_t a[12][NR];   // room for the kernel's sums: they come right behind the columns there are
    alignas(64) int32_t off[NR];
    alignas(64) float step[NR];
};
#ifdef __AVX512VNNI__
#ifndef DS41
struct Tables {
    alignas(64) uint64_t g2[512];
    alignas(64) uint32_t g3[256];
    alignas(64) int16_t m2[16][16], m3[16][16];   // [largest scale][scale]: what a magnitude << 2 is multiplied by (and shifted right by 15)
    Tables() {
        for (int i = 0; i < 512; ++i) g2[i] = iq2xs_grid[i];
        for (int i = 0; i < 256; ++i) g3[i] = iq3xxs_grid[i];
        for (int m = 0; m < 16; ++m)
            for (int s = 0; s < 16; ++s) {
                const double r = (double) (2 * std::min(s, m) + 1) / (2 * m + 1) * 8192. * 127.;
                m2[m][s] = (int16_t) std::lround(r / 43.), m3[m][s] = (int16_t) std::lround(r / 62.);
            }
    }
};
const Tables T;
#endif
inline float half1(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline int max_nibble(__m128i n) {   // of 16 bytes 0 .. 15
    const __m128i x = _mm_sub_epi8(_mm_set1_epi8(15), n);
    return 15 - (_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(x, _mm_srli_epi16(x, 8)))) & 255);   // (minpos: the place comes in the bits above)
}
inline __m512i scaled(__m512i mag, __mmask64 sg, __m512i mul) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i lo = _mm512_mulhrs_epi16(_mm512_slli_epi16(_mm512_unpacklo_epi8(mag, z), 2), mul), hi = _mm512_mulhrs_epi16(_mm512_slli_epi16(_mm512_unpackhi_epi8(mag, z), 2), mul);
    const __m512i v = _mm512_packs_epi16(lo, hi);
    return _mm512_mask_sub_epi8(v, sg, z, v);
}
#ifndef DS41
// a superblock's largest scale and the step its values would have as int8
struct Block { int m; float step; };
inline __m128i nibbles(const uint8_t* aux) {
    const __m128i n = _mm_loadl_epi64((const __m128i*) aux);
    return _mm_unpacklo_epi8(_mm_and_si128(n, _mm_set1_epi8(15)), _mm_and_si128(_mm_srli_epi16(n, 4), _mm_set1_epi8(15)));
}
inline Block block_iq2(const uint8_t* aux, uint16_t d) {
    const int m = max_nibble(nibbles(aux));
    return {m, half1(d) * 0.125f * (float) (2 * m + 1) * (43.f / 127.f)};
}
inline Block block_iq3(const uint8_t* aux, uint16_t d) {
    const __m256i s = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*) aux), 28);
    const __m128i a = _mm_max_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)), b = _mm_max_epi32(a, _mm_shuffle_epi32(a, 0x4e)), c = _mm_max_epi32(b, _mm_shuffle_epi32(b, 0xb1));
    const int m = _mm_cvtsi128_si32(c);
    return {m, half1(d) * 0.25f * (float) (2 * m + 1) * (62.f / 127.f)};
}
inline Block block_mx(const uint8_t* aux) {
    int m = 0;
    for (int i = 0; i < 8; ++i) m = std::max(m, (int) aux[i]);
    return {m, std::ldexp(12.f / 127.f, m - 128)};
}
// a superblock's values as int8 with the step b.step / k, |k| <= 1
inline int16_t q15(float k) { return (int16_t) std::max(-32767l, std::min(32767l, std::lrint(k * 32768.f))); }
inline void vals_iq2(const uint8_t* code, const uint8_t* aux, Block b, float k, __m512i* out) {
    const __m512i par = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0)), n15 = _mm512_set1_epi8(15);
    const __m512i mul = _mm512_castsi256_si512(_mm256_mulhrs_epi16(_mm256_permutexvar_epi16(_mm256_cvtepu8_epi16(nibbles(aux)), _mm256_load_si256((const __m256i*) T.m2[b.m])), _mm256_set1_epi16(q15(k))));
    alignas(64) static const uint16_t lane[4][32] = {
#define L4(a, b, c, d) {a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b, c, c, c, c, c, c, c, c, d, d, d, d, d, d, d, d}
        L4(0, 1, 2, 3), L4(4, 5, 6, 7), L4(8, 9, 10, 11), L4(12, 13, 14, 15)};
    const __m512i v = _mm512_loadu_si512(code), s7 = _mm512_srli_epi16(v, 9), ix = _mm512_and_si512(v, _mm512_set1_epi16(511));
    const __m512i p = _mm512_xor_si512(_mm512_shuffle_epi8(par, _mm512_and_si512(s7, n15)), _mm512_shuffle_epi8(par, _mm512_and_si512(_mm512_srli_epi16(s7, 4), n15)));
    alignas(32) uint64_t sg[4];
    _mm256_store_si256((__m256i*) sg, _mm512_cvtepi16_epi8(_mm512_or_si512(s7, _mm512_and_si512(p, _mm512_set1_epi16(0x80)))));
    const __m512i i0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(ix)), i1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(ix, 1));
    const __m256i id[4] = {_mm512_castsi512_si256(i0), _mm512_extracti64x4_epi64(i0, 1), _mm512_castsi512_si256(i1), _mm512_extracti64x4_epi64(i1, 1)};
    for (int j = 0; j < 4; ++j)
        out[j] = scaled(_mm512_i32gather_epi64(id[j], T.g2, 8), _cvtu64_mask64(sg[j]), _mm512_permutexvar_epi16(_mm512_load_si512(lane[j]), mul));
}
inline void vals_iq3(const uint8_t* code, const uint8_t* aux, Block b, float k, __m512i* out) {
    alignas(32) uint32_t s[8];
    _mm256_store_si256((__m256i*) s, _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*) aux), 28));
    const __m512i r = _mm512_set1_epi16(q15(k));
    for (int j = 0; j < 4; ++j) {
        uint64_t w2;
        std::memcpy(&w2, aux + 8 * j, 8);
        uint64_t g = _pdep_u64(w2 & 0x0fffffffu, 0x7f7f7f7fu) | _pdep_u64((w2 >> 32) & 0x0fffffffu, 0x7f7f7f7fu) << 32;
        uint64_t p = g ^ (g >> 4 & 0x0f0f0f0f0f0f0f0full);
        p ^= p >> 2 & 0x3f3f3f3f3f3f3f3full, p ^= p >> 1 & 0x7f7f7f7f7f7f7f7full;
        g |= (p & 0x0101010101010101ull) << 7;
        const __m512i mag = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (code + 16 * j))), T.g3, 4);
        const __m512i mul = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(T.m3[b.m][s[2 * j]])), _mm256_set1_epi16(T.m3[b.m][s[2 * j + 1]]), 1);
        out[j] = scaled(mag, _cvtu64_mask64(g), _mm512_mulhrs_epi16(mul, r));
    }
}
inline void vals_mx(const uint8_t* code, const uint8_t* aux, Block b, float k, __m512i* out) {
    static const int v[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    alignas(64) int8_t o[SB];
    for (int j = 0; j < 8; ++j) {
        const float f = std::ldexp(127.f / 12.f, (int) aux[j] - b.m) * k;
        for (int i = 0; i < 16; ++i) o[32 * j + i] = (int8_t) std::lrint(f * v[code[16 * j + i] & 15]), o[32 * j + i + 16] = (int8_t) std::lrint(f * v[code[16 * j + i] >> 4]);
    }
    for (int j = 0; j < 4; ++j) out[j] = _mm512_load_si512(o + 64 * j);
}
#endif
// 16 rows of 16 dwords <-> 16 columns
inline void transpose16(__m512i* r) {
    __m512i t[16];
    for (int i = 0; i < 16; i += 2) t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]), t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    for (int i = 0; i < 16; i += 4) {
        r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]), r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]), r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        t[i] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88), t[i + 4] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xdd);
        t[i + 8] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88), t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xdd);
    }
    for (int i = 0; i < 4; ++i) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88), r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
        r[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88), r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd);
    }
}
#ifdef DS41
// rows r0 .. r0 + 31 x columns C b .. C b + C - 1
template <uint32_t TY, int C> void unpack_as(const MatFmt& f, const uint8_t* half, int r0, int b, Pack& P) {
    constexpr int NP = C / 64;   // pairs of units a row
    constexpr float MX = iq1<TY>() ? 36.f : 43.f, KS = iq1<TY>() ? 0.25f : 1.f;
    const __m512i one = _mm512_set1_epi8(1), lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (int g = 0; g < NR / 16; ++g) {
        __m512i v[16][NP];
        for (int i = 0; i < 16; ++i) {
            Row41 R(f, half, r0 + 16 * g + i, b * (C / 32));
            const size_t ln = (size_t) (C / 32);
            for (size_t o = 0; o < ln * R.cb; o += 64) _mm_prefetch((const char*) R.code + ln * R.cb + o, _MM_HINT_T0);
            for (size_t o = 0; o < ln * R.ab; o += 64) _mm_prefetch((const char*) R.aux + ln * R.ab + o, _MM_HINT_T0);
            if (!b && r0 + 16 * g + i + 64 < f.rows) {   // a row's first columns, two packs ahead
                const size_t q = 64 * (size_t) f.un;
                _mm_prefetch((const char*) (R.code + q * R.cb), _MM_HINT_T0), _mm_prefetch((const char*) (R.aux + q * R.ab), _MM_HINT_T0);
                _mm_prefetch((const char*) (R.a2 + q * R.a2b), _MM_HINT_T0), _mm_prefetch((const char*) (R.d + 64 * (size_t) f.dn), _MM_HINT_T0);
            }
            __m512i mag[NP];
            __mmask64 sg[NP];
            __m128 k[NP], m = _mm_setzero_ps();
            for (int j = 0; j < NP; ++j) {
                __m128i sc;
                pair41<TY, 4>(R.code + 2 * j * R.cb, R.aux + 2 * j * R.ab, R.a2 + 2 * j * R.a2b, mag[j], sg[j], sc);
                k[j] = _mm_mul_ps(_mm_cvtepi32_ps(sc), _mm_set1_ps(R.step(j) * KS));
                m = _mm_max_ps(m, _mm_andnot_ps(_mm_set1_ps(-0.f), k[j]));
            }
            m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x4e)), m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0xb1));
            const float most = _mm_cvtss_f32(m), st = most > 0 ? most * MX / 127.f : 1.f;
            P.step[16 * g + i] = st;
            const __m128 to = _mm_set1_ps(8192.f / st);
            for (int j = 0; j < NP; ++j) {
                const __m128i q = _mm_cvtps_epi32(_mm_mul_ps(k[j], to));   // (steps are positive in these files; a negative one would still be right)
                const __m128i w = _mm_or_si128(_mm_slli_epi32(q, 16), _mm_and_si128(q, _mm_set1_epi32(0xffff)));
                v[i][j] = scaled(mag[j], sg[j], _mm512_permutexvar_epi32(lane, _mm512_castsi128_si512(w)));
            }
        }
        __m512i sum = _mm512_setzero_si512();
        for (int k = 0; k < NP; ++k) {
            __m512i t[16];
            for (int i = 0; i < 16; ++i) t[i] = v[i][k];
            transpose16(t);
            for (int c = 0; c < 16; ++c) _mm512_store_si512(P.q[16 * k + c][16 * g], t[c]), sum = _mm512_dpbusd_epi32(sum, one, t[c]);
        }
        _mm512_store_si512(P.off + 16 * g, _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(sum, 7)));
    }
}
template <int C> void unpack(const MatFmt& f, const uint8_t* half, int r0, int b, Pack& P) {
    switch (f.type) {
        case q4e::G_IQ1_S: return unpack_as<q4e::G_IQ1_S, C>(f, half, r0, b, P);
        case q4e::G_IQ1_M: return unpack_as<q4e::G_IQ1_M, C>(f, half, r0, b, P);
        case q4e::G_IQ2_XXS: return unpack_as<q4e::G_IQ2_XXS, C>(f, half, r0, b, P);
        case q4e::G_IQ2_XS: return unpack_as<q4e::G_IQ2_XS, C>(f, half, r0, b, P);
        default: return unpack_as<q4e::G_IQ2_S, C>(f, half, r0, b, P);
    }
}
#else
// rows r0 .. r0 + 31 x columns 512 b .. 512 b + 511
template <uint32_t TY> void unpack_as(const MatFmt& f, const uint8_t* half, int r0, int b, Pack& P) {
    const size_t cb = MatFmt::code_b(f.type), ab = MatFmt::aux_b(f.type);
    const uint8_t *code = half + f.code, *aux = half + f.aux;
    const uint16_t* d = (const uint16_t*) (half + f.d);
    const __m512i one = _mm512_set1_epi8(1);
    for (int g = 0; g < NR / 16; ++g) {
        __m512i v[16][CB / 64];
        for (int i = 0; i < 16; ++i) {
            const size_t k = (size_t) (r0 + 16 * g + i) * f.sb + 2 * b;
            for (int j = 0; j < 2; ++j) _mm_prefetch((const char*) (code + (k + 2 + j) * cb), _MM_HINT_T0), _mm_prefetch((const char*) (code + (k + 4 + j) * cb), _MM_HINT_T1);
            _mm_prefetch((const char*) (aux + (k + 2) * ab), _MM_HINT_T0);
            if (const size_t q = k + 64 * (size_t) f.sb; !b && r0 + 16 * g + i + 64 < f.rows) {   // a row's first columns, two packs ahead
                for (int j = 0; j < 2; ++j) _mm_prefetch((const char*) (code + (q + j) * cb), _MM_HINT_T0);
                _mm_prefetch((const char*) (aux + q * ab), _MM_HINT_T0), _mm_prefetch((const char*) (d + q), _MM_HINT_T0);
            }
            Block s[2];
            for (int j = 0; j < 2; ++j) s[j] = TY == q4e::G_IQ2_XS ? block_iq2(aux + (k + j) * ab, d[k + j]) : TY == q4e::G_IQ3_XXS ? block_iq3(aux + (k + j) * ab, d[k + j]) : block_mx(aux + (k + j) * ab);
            const float most = std::max(std::fabs(s[0].step), std::fabs(s[1].step)), st = most > 0 ? most : 1.f;
            P.step[16 * g + i] = st;
            for (int j = 0; j < 2; ++j) {
                const uint8_t *c = code + (k + j) * cb, *a = aux + (k + j) * ab;
                const float r = s[j].step / st;
                if constexpr (TY == q4e::G_IQ2_XS) vals_iq2(c, a, s[j], r, v[i] + 4 * j);
                else if constexpr (TY == q4e::G_IQ3_XXS) vals_iq3(c, a, s[j], r, v[i] + 4 * j);
                else vals_mx(c, a, s[j], r, v[i] + 4 * j);
            }
        }
        __m512i sum = _mm512_setzero_si512();
        for (int k = 0; k < CB / 64; ++k) {
            __m512i t[16];
            for (int i = 0; i < 16; ++i) t[i] = v[i][k];
            transpose16(t);
            for (int c = 0; c < 16; ++c) _mm512_store_si512(P.q[16 * k + c][16 * g], t[c]), sum = _mm512_dpbusd_epi32(sum, one, t[c]);
        }
        _mm512_store_si512(P.off + 16 * g, _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(sum, 7)));
    }
}
template <int C> void unpack(const MatFmt& f, const uint8_t* half, int r0, int b, Pack& P) {
    static_assert(C == CB);
    if (f.type == q4e::G_IQ2_XS) unpack_as<q4e::G_IQ2_XS>(f, half, r0, b, P);
    else if (f.type == q4e::G_IQ3_XXS) unpack_as<q4e::G_IQ3_XXS>(f, half, r0, b, P);
    else unpack_as<0>(f, half, r0, b, P);
}
#endif
// the 128 steps for J tokens' 512 bytes, side by side at x, into P.a. In assembly: the compiler keeps part of the 24 sums in memory, which costs more than
// half of the speed. A step: 24 products (12 cycles), 14 loads, 40 micro-operations
#define DS4_TOK(k, a, b) "vpbroadcastd " k "*512(%[x],%[i]),%%zmm4\n\tvpdpbusd %%zmm0,%%zmm4,%%zmm" a "\n\tvpdpbusd %%zmm1,%%zmm4,%%zmm" b "\n\t"
#define DS4_ZERO(a) "vpxord %%zmm" a ",%%zmm" a ",%%zmm" a "\n\t"
#define DS4_OUT(k, a) "vmovdqa64 %%zmm" a "," k "*64(%[q])\n\t"
#define DS4_T12 DS4_TOK("0", "8", "9") DS4_TOK("1", "10", "11") DS4_TOK("2", "12", "13") DS4_TOK("3", "14", "15") DS4_TOK("4", "16", "17") DS4_TOK("5", "18", "19") DS4_TOK("6", "20", "21") DS4_TOK("7", "22", "23") DS4_TOK("8", "24", "25") DS4_TOK("9", "26", "27") DS4_TOK("10", "28", "29") DS4_TOK("11", "30", "31")
#define DS4_Z12 DS4_ZERO("8") DS4_ZERO("9") DS4_ZERO("10") DS4_ZERO("11") DS4_ZERO("12") DS4_ZERO("13") DS4_ZERO("14") DS4_ZERO("15") DS4_ZERO("16") DS4_ZERO("17") DS4_ZERO("18") DS4_ZERO("19") DS4_ZERO("20") DS4_ZERO("21") DS4_ZERO("22") DS4_ZERO("23") DS4_ZERO("24") DS4_ZERO("25") DS4_ZERO("26") DS4_ZERO("27") DS4_ZERO("28") DS4_ZERO("29") DS4_ZERO("30") DS4_ZERO("31")
#define DS4_O12 DS4_OUT("0", "8") DS4_OUT("1", "9") DS4_OUT("2", "10") DS4_OUT("3", "11") DS4_OUT("4", "12") DS4_OUT("5", "13") DS4_OUT("6", "14") DS4_OUT("7", "15") DS4_OUT("8", "16") DS4_OUT("9", "17") DS4_OUT("10", "18") DS4_OUT("11", "19") DS4_OUT("12", "20") DS4_OUT("13", "21") DS4_OUT("14", "22") DS4_OUT("15", "23") DS4_OUT("16", "24") DS4_OUT("17", "25") DS4_OUT("18", "26") DS4_OUT("19", "27") DS4_OUT("20", "28") DS4_OUT("21", "29") DS4_OUT("22", "30") DS4_OUT("23", "31")
#define DS4_T8 DS4_TOK("0", "8", "9") DS4_TOK("1", "10", "11") DS4_TOK("2", "12", "13") DS4_TOK("3", "14", "15") DS4_TOK("4", "16", "17") DS4_TOK("5", "18", "19") DS4_TOK("6", "20", "21") DS4_TOK("7", "22", "23")
#define DS4_Z8 DS4_ZERO("8") DS4_ZERO("9") DS4_ZERO("10") DS4_ZERO("11") DS4_ZERO("12") DS4_ZERO("13") DS4_ZERO("14") DS4_ZERO("15") DS4_ZERO("16") DS4_ZERO("17") DS4_ZERO("18") DS4_ZERO("19") DS4_ZERO("20") DS4_ZERO("21") DS4_ZERO("22") DS4_ZERO("23")
#define DS4_O8 DS4_OUT("0", "8") DS4_OUT("1", "9") DS4_OUT("2", "10") DS4_OUT("3", "11") DS4_OUT("4", "12") DS4_OUT("5", "13") DS4_OUT("6", "14") DS4_OUT("7", "15") DS4_OUT("8", "16") DS4_OUT("9", "17") DS4_OUT("10", "18") DS4_OUT("11", "19") DS4_OUT("12", "20") DS4_OUT("13", "21") DS4_OUT("14", "22") DS4_OUT("15", "23")
#define DS4_T4 DS4_TOK("0", "8", "9") DS4_TOK("1", "10", "11") DS4_TOK("2", "12", "13") DS4_TOK("3", "14", "15")
#define DS4_Z4 DS4_ZERO("8") DS4_ZERO("9") DS4_ZERO("10") DS4_ZERO("11") DS4_ZERO("12") DS4_ZERO("13") DS4_ZERO("14") DS4_ZERO("15")
#define DS4_O4 DS4_OUT("0", "8") DS4_OUT("1", "9") DS4_OUT("2", "10") DS4_OUT("3", "11") DS4_OUT("4", "12") DS4_OUT("5", "13") DS4_OUT("6", "14") DS4_OUT("7", "15")
#define DS4_T2 DS4_TOK("0", "8", "9") DS4_TOK("1", "10", "11")
#define DS4_Z2 DS4_ZERO("8") DS4_ZERO("9") DS4_ZERO("10") DS4_ZERO("11")
#define DS4_O2 DS4_OUT("0", "8") DS4_OUT("1", "9") DS4_OUT("2", "10") DS4_OUT("3", "11")
#define DS4_T1 DS4_TOK("0", "8", "9")
#define DS4_Z1 DS4_ZERO("8") DS4_ZERO("9")
#define DS4_O1 DS4_OUT("0", "8") DS4_OUT("1", "9")
#define DS4_LOOP(Z, TOK, OUT)                                                                                                                                  \
    asm volatile(Z ".p2align 5\n1:\n\tvmovdqa64 (%[q]),%%zmm0\n\tvmovdqa64 64(%[q]),%%zmm1\n\t" TOK "add $128,%[q]\n\tadd $4,%[i]\n\tjnz 1b\n\t" OUT                   \
                 : [q] "+r"(q), [i] "+r"(i)                                                                                                                    \
                 : [x] "r"(x + C)                                                                                                                             \
                 : "memory", "cc", "zmm0", "zmm1", "zmm4", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", \
                   "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31")
template <int C, int J> inline void kern(Pack& P, const uint8_t* x, const float* xs, float* y) {
    static_assert(offsetof(Pack, a) == sizeof(P.q));
    int8_t* q = P.q[0][0];
    long i = -C;
    if constexpr (J == 12) DS4_LOOP(DS4_Z12, DS4_T12, DS4_O12);
    if constexpr (J == 8) DS4_LOOP(DS4_Z8, DS4_T8, DS4_O8);
    if constexpr (J == 4) DS4_LOOP(DS4_Z4, DS4_T4, DS4_O4);
    if constexpr (J == 2) DS4_LOOP(DS4_Z2, DS4_T2, DS4_O2);
    if constexpr (J == 1) DS4_LOOP(DS4_Z1, DS4_T1, DS4_O1);
    const int32_t* a = (const int32_t*) q;   // (behind the last columns)
    const __m512i o0 = _mm512_load_si512(P.off), o1 = _mm512_load_si512(P.off + 16);
    const __m512 s0 = _mm512_load_ps(P.step), s1 = _mm512_load_ps(P.step + 16);
    for (int j = 0; j < J; ++j) {
        const __m512 k = _mm512_set1_ps(xs[j]);
        float* o = y + NR * j;
        _mm512_store_ps(o, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(o0, _mm512_load_si512(a + NR * j))), _mm512_mul_ps(s0, k), _mm512_load_ps(o)));
        _mm512_store_ps(o + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(o1, _mm512_load_si512(a + NR * j + 16))), _mm512_mul_ps(s1, k), _mm512_load_ps(o + 16)));
    }
}
// y[j][32] += the pack times n tokens' 512 bytes x[j], steps xs[j]
template <int C> void mul(Pack& P, const uint8_t* x, const float* xs, int n, float* y) {
    int j = 0;
    auto go = [&](auto J) { for (; j + J() <= n; j += J()) kern<C, J()>(P, x + (size_t) j * CB, xs + j, y + (size_t) j * NR); };
    go(std::integral_constant<int, 12>()), go(std::integral_constant<int, 8>()), go(std::integral_constant<int, 4>()), go(std::integral_constant<int, 2>()), go(std::integral_constant<int, 1>());
}
template <int C> inline void ahead(const uint8_t* x) { for (int i = 0; i < C; i += 64) _mm_prefetch((const char*) x + i, _MM_HINT_T0); }
template <int C> inline void copy(uint8_t* o, const uint8_t* x) { for (int i = 0; i < C; i += 64) _mm512_store_si512(o + i, _mm512_loadu_si512(x + i)); }
inline __m512 sigmoid(__m512 x) {   // 1 / (1 + e^-x)
    const __m512 z = _mm512_mul_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(-1.44269504f)), n = _mm512_roundscale_ps(z, 8), r = _mm512_mul_ps(_mm512_sub_ps(z, n), _mm512_set1_ps(0.693147181f));
    __m512 p = _mm512_set1_ps(1.f / 720);
    for (float c : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(_mm512_set1_ps(1.f), _mm512_scalef_ps(p, n)));
}
// h = silu(min(g, 10)) * clamp(u, -10, 10) of 32 units, f16
inline void swiglu(const float* g, const float* u, uint16_t* h) {
    const __m512 ten = _mm512_set1_ps(10.f);
    for (int i = 0; i < NR; i += 16) {
        const __m512 a = _mm512_min_ps(_mm512_load_ps(g + i), ten), b = _mm512_max_ps(_mm512_min_ps(_mm512_load_ps(u + i), ten), _mm512_set1_ps(-10.f));
        _mm256_store_si256((__m256i*) (h + i), _mm512_cvtps_ph(_mm512_mul_ps(_mm512_mul_ps(a, sigmoid(a)), b), 0));
    }
}
// HB values as step * (byte - 128)
inline float bytes(const uint16_t* x, uint8_t* o) {
    __m512 m = _mm512_setzero_ps();
    for (int i = 0; i < HB; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i*) (x + i)))));
    const float mx = _mm512_reduce_max_ps(m), st = mx > 0 ? mx / 127.f : 1.f;
    const __m512 inv = _mm512_set1_ps(1.f / st);
    for (int i = 0; i < HB; i += 16)
        _mm_store_si128((__m128i*) (o + i), _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i*) (x + i))), inv)), _mm512_set1_epi32(128))));
    return st;
}
inline void put(const float* v, float w, uint16_t* y, bool first) {
    const __m512 k = _mm512_set1_ps(w);
    for (int i = 0; i < NR; i += 16) {
        const __m512 a = _mm512_load_ps(v + i);
        _mm256_store_si256((__m256i*) (y + i), _mm512_cvtps_ph(first ? _mm512_mul_ps(a, k) : _mm512_fmadd_ps(a, k, _mm512_cvtph_ps(_mm256_load_si256((const __m256i*) (y + i)))), 0));
    }
}
#else
template <int C> void unpack(const MatFmt& f, const uint8_t* half, int r0, int b, Pack& P) {
    std::vector<float> w((size_t) Nn);
    for (int r = 0; r < NR; ++r) {
        unpack_row(f, half, r0 + r, w.data());
        const float* v = w.data() + b * C;
        float m = 0;
        for (int i = 0; i < C; ++i) m = std::max(m, std::fabs(v[i]));
        P.step[r] = m > 0 ? m / 127.f : 1.f, P.off[r] = 0;
        for (int i = 0; i < C; ++i) P.q[i / 4][r][i & 3] = (int8_t) std::lrint(v[i] / P.step[r]), P.off[r] -= 128 * P.q[i / 4][r][i & 3];
    }
}
template <int C> void mul(Pack& P, const uint8_t* x, const float* xs, int n, float* y) {
    for (int j = 0; j < n; ++j)
        for (int r = 0; r < NR; ++r) {
            int s = P.off[r];
            for (int i = 0; i < C; ++i) s += (int) x[(size_t) j * CB + i] * P.q[i / 4][r][i & 3];
            y[(size_t) j * NR + r] += (float) s * P.step[r] * xs[j];
        }
}
template <int C> inline void ahead(const uint8_t*) {}
template <int C> inline void copy(uint8_t* o, const uint8_t* x) { std::memcpy(o, x, C); }
inline void swiglu(const float* g, const float* u, uint16_t* h) {
    for (int i = 0; i < NR; ++i) {
        const float a = std::min(g[i], 10.f);
        h[i] = f2h(a / (1.f + std::exp(-a)) * std::max(-10.f, std::min(u[i], 10.f)));
    }
}
inline float bytes(const uint16_t* x, uint8_t* o) {
    float m = 0;
    for (int i = 0; i < HB; ++i) m = std::max(m, std::fabs(h2f(x[i])));
    const float st = m > 0 ? m / 127.f : 1.f;
    for (int i = 0; i < HB; ++i) o[i] = (uint8_t) (std::lrint(h2f(x[i]) / st) + 128);
    return st;
}
inline void put(const float* v, float w, uint16_t* y, bool first) {
    for (int i = 0; i < NR; ++i) y[i] = f2h((first ? 0.f : h2f(y[i])) + w * v[i]);
}
#endif
template <class V> V* al64(V* p) { return (V*) (((uintptr_t) p + 63) & ~(uintptr_t) 63); }
}  // namespace
struct CpuBatch::Work {
    Pack P;
    std::vector<float> f;
    float* take(size_t n) {   // n floats from a cache line's start
        if (f.size() < n + 16) f.resize(n + 16);
        return al64(f.data());
    }
};
// n picks in groups of at most 684 and of about the same size: a group's inputs and sums of one pass stay in the second-level cache
static int group(int n) {
    const int k = (n + 683) / 684;
    return k < 2 ? n : ((n + k - 1) / k + 11) / 12 * 12;
}
void CpuBatch::gu(Slot& s, int e, int part, Work& w) {
    const BatchExpert& E = s.j.e[(size_t) e];
    const int u0 = part * HB, m = group(E.n);   // hidden units u0 .. u0 + HB - 1
    const uint8_t* half = E.half[u0 / FEh];
    const HalfFmt& F = *E.f[u0 / FEh];
    for (int j0 = 0; j0 < E.n; j0 += m) {
        const int n = std::min(m, E.n - j0), R = n <= 342 ? HB / 2 : 128;   // R units a pass
        const int* pick = E.pick + j0;
        const size_t S = (size_t) n * NR, a = s.at[(size_t) e] + (size_t) j0;
        float* g = w.take(S * 2 * (R / NR) + (size_t) n * (CB / 2 + CB / 4 + 1));
        uint16_t* h = (uint16_t*) (g + S * 2 * (R / NR));
        uint8_t* x = (uint8_t*) (h + (size_t) n * CB);   // a block of columns of all picks, side by side: where they lie, a row apart, they share a few sets of the caches
        float* xs = (float*) (x + (size_t) n * CB);
        auto from = [&](int j, int b) { return s.j.x + (size_t) (pick[j] / 6) * Nn + b * CB; };
        for (int r = 0; r < HB; r += R) {
            std::memset(g, 0, S * 2 * (R / NR) * 4);
            for (int b = 0; b < Nn / CB; ++b) {
                for (int j = 0; j < n; ++j) {
                    if (j + 6 < n) ahead<CB>(from(j + 6, b));
                    copy<CB>(x + (size_t) j * CB, from(j, b)), xs[j] = s.j.xs[(size_t) (pick[j] / 6) * (Nn / CB) + b];
                }
                for (int i = 0; i < R / NR; ++i) {
                    unpack<CB>(F.gate, half, u0 % FEh + r + i * NR, b, w.P), mul<CB>(w.P, x, xs, n, g + S * 2 * i);
                    unpack<CB>(F.up, half, u0 % FEh + r + i * NR, b, w.P), mul<CB>(w.P, x, xs, n, g + S * (2 * i + 1));
                }
            }
            for (int i = 0; i < R / NR; ++i)
                for (int j = 0; j < n; ++j) swiglu(g + S * 2 * i + (size_t) j * NR, g + S * (2 * i + 1) + (size_t) j * NR, h + (size_t) j * CB + r + i * NR);
        }
        for (int j = 0; j < n; ++j) s.hs[(a + j) * GU + part] = bytes(h + (size_t) j * CB, s.h8 + (a + j) * NCARD * FEh + u0);
    }
    s.left[(size_t) e].fetch_sub(1, std::memory_order_acq_rel);
}
void CpuBatch::down(Slot& s, int e, int part, Work& w) {
    const BatchExpert& E = s.j.e[(size_t) e];
    const int r0 = part * SB, m = group(E.n);
    while (s.left[(size_t) e].load(std::memory_order_acquire)) _mm_pause();
    for (int j0 = 0; j0 < E.n; j0 += m) {
        const int n = std::min(m, E.n - j0);
        const int* pick = E.pick + j0;
        const size_t S = (size_t) n * NR, a = s.at[(size_t) e] + (size_t) j0;
        float* o = w.take(S * (SB / NR) + (size_t) n * (CB / 4 + 1));
        uint8_t* x = (uint8_t*) (o + S * (SB / NR));
        float* xs = (float*) (x + (size_t) n * CB);
        std::memset(o, 0, S * (SB / NR) * 4);
        for (int b = 0; b < GU; ++b) {
            for (int j = 0; j < n; ++j) copy<HB>(x + (size_t) j * CB, s.h8 + (a + j) * NCARD * FEh + b * HB), xs[j] = s.hs[(a + j) * GU + b];
            for (int r = 0; r < SB; r += NR) unpack<HB>(E.f[b / (FEh / HB)]->down, E.half[b / (FEh / HB)], r0 + r, b % (FEh / HB), w.P), mul<HB>(w.P, x, xs, n, o + (size_t) (r / NR) * S);
        }
        // one thread at a time adds to these 256 columns of the sums
        std::atomic<int>& l = s.lock[part];
        while (l.exchange(1, std::memory_order_acquire)) _mm_pause();
        for (int j = 0; j < n; ++j) {
            const int k = s.j.row[pick[j] / 6];
            uint8_t& seen = s.seen[(size_t) k * DN + part];
            for (int r = 0; r < SB / NR; ++r) put(o + (size_t) r * S + (size_t) j * NR, s.j.w[pick[j]], s.j.y + (size_t) k * Nn + r0 + r * NR, !seen);
            seen = 1;
        }
        l.store(0, std::memory_order_release);
    }
}
bool CpuBatch::supported() {
#ifdef __AVX512VNNI__
    for (int ok : {__builtin_cpu_supports("avx512f"), __builtin_cpu_supports("avx512bw"), __builtin_cpu_supports("avx512dq"), __builtin_cpu_supports("avx512vl"),
                   __builtin_cpu_supports("avx512vnni"), __builtin_cpu_supports("bmi2")})
        if (!ok) return false;
    return true;
#else
    return std::getenv("DS4_CPU_PLAIN");
#endif
}
CpuBatch::CpuBatch(int n) : pos_(new Pos[(size_t) n]), use_(n) {
    for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
}
CpuBatch::~CpuBatch() {
    { std::lock_guard<std::mutex> l(mu_); quit_ = true; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}
void CpuBatch::loop(int id) {
    Work w;
    for (long at = 0;; pos_[(size_t) id].at.store(++at, std::memory_order_release)) {
        for (int k = 0; n_.load(std::memory_order_acquire) <= at; ++k) {
            if (quit_) return;
            _mm_pause();
            if (k > 20000) {   // (about a millisecond)
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return quit_ || n_.load(std::memory_order_acquire) > at; });
            }
        }
        Slot& s = s_[at % RING];
        const auto t0 = std::chrono::steady_clock::now();
        for (int k; id < use_.load(std::memory_order_relaxed) && (k = s.next.fetch_add(1, std::memory_order_acq_rel)) < (int) s.task.size();) {
            const int e = s.task[(size_t) k] / 32, p = s.task[(size_t) k] % 32;
            if (p < GU) gu(s, e, p, w); else down(s, e, p - GU, w);
            s.left_all.fetch_sub(1, std::memory_order_acq_rel);
        }
        busy_ns_.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    }
}
long CpuBatch::submit(BatchJob&& j) {
    const long id = n_.load(std::memory_order_relaxed);
    Slot& s = s_[id % RING];
    for (size_t i = 0; i < th_.size(); ++i) while (pos_[i].at.load(std::memory_order_acquire) <= id - RING) _mm_pause();   // no thread looks at the slot's last job
    s.j = std::move(j);
    const int ne = (int) s.j.e.size();
    s.at.assign((size_t) ne + 1, 0);
    for (int e = 0; e < ne; ++e) s.at[(size_t) e + 1] = s.at[(size_t) e] + (size_t) s.j.e[(size_t) e].n;
    const size_t np = s.at[(size_t) ne];
    if (s.h8_.size() < np * (NCARD * FEh + GU * 4) + 128) s.h8_.resize(np * (NCARD * FEh + GU * 4) * 5 / 4 + 128);
    s.h8 = al64(s.h8_.data()), s.hs = (float*) (s.h8 + np * NCARD * FEh);
    if (s.nleft < (size_t) ne) s.left.reset(new std::atomic<int>[(size_t) ne]), s.nleft = (size_t) ne;
    for (int e = 0; e < ne; ++e) s.left[(size_t) e].store(GU, std::memory_order_relaxed);
    s.seen.assign((size_t) s.j.nrow * DN, 0);
    for (auto& l : s.lock) l.store(0, std::memory_order_relaxed);
    // an expert's down rows only after the gate and up of the next two: nobody waits for the last of its own
    constexpr int LAG = 2;
    s.task.clear();
    for (int e = 0; e < ne + LAG; ++e) {
        if (e < ne) for (int p = 0; p < GU; ++p) s.task.push_back(e * 32 + p);
        if (e >= LAG) for (int p = 0; p < DN; ++p) s.task.push_back((e - LAG) * 32 + GU + p);
    }
    s.left_all.store((int) s.task.size(), std::memory_order_relaxed), s.next.store(0, std::memory_order_relaxed);
    macs_.fetch_add((long) np * 3 * NCARD * FEh * Nn, std::memory_order_relaxed), experts_.fetch_add(ne, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> l(mu_); n_.store(id + 1, std::memory_order_release); }
    cv_.notify_all();
    return id;
}
bool CpuBatch::done(long id) const {   // (a job whose slot has been taken again is long done)
    return n_.load(std::memory_order_acquire) > id + RING - 1 || s_[id % RING].left_all.load(std::memory_order_acquire) == 0;
}
void CpuBatch::wait(long id) const { while (!done(id)) _mm_pause(); }
}  // namespace ds4
