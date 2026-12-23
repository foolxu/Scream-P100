// ds41_cpu.hpp (23 Dec 2026): V4.1's expert formats (MatFmt) for the CPU's products: two units of 32 columns at a time as 64 magnitudes, 64 signs and the
// four scales of their 16 columns each. A value is d / 8 * scale * +-magnitude (IQ1: the magnitudes are 8 times -1, 0, 1 moved by an eighth)
#pragma once
#include "ds4_quant.hpp"

#include <immintrin.h>

namespace ds4 {
#ifdef __AVX512VNNI__
struct Tables41 {
    alignas(64) uint64_t g1[2048], g2[256], g3[512], g4[1024];
    Tables41() {
        static const uint64_t m2[3] = {8, 25, 43};
        for (int c = 0; c < 2048; ++c) { g1[c] = 0; for (int i = 0; i < 8; ++i) g1[c] |= (uint64_t) (iq1_code[c] >> (2 * i) & 3) << (8 * i); }
        for (int c = 0; c < 256; ++c) { g2[c] = 0; for (int i = 0; i < 8; ++i) g2[c] |= m2[iq2xxs_code[c] >> (2 * i) & 3] << (8 * i); }
        for (int c = 0; c < 512; ++c) g3[c] = iq2xs_grid[c];
        for (int c = 0; c < 1024; ++c) { g4[c] = 0; for (int i = 0; i < 8; ++i) g4[c] |= m2[iq2s_code[c] >> (2 * i) & 3] << (8 * i); }
    }
};
extern const Tables41 T41;
template <uint32_t TY> constexpr bool iq1() { return TY == q4e::G_IQ1_S || TY == q4e::G_IQ1_M; }
// MUL: IQ1's magnitudes times this (4 for the batches: their int8 have room for it)
template <uint32_t TY, int MUL> inline __attribute__((always_inline)) void pair41(const uint8_t* code, const uint8_t* aux, const uint8_t* a2, __m512i& mag, __mmask64& sg, __m128i& sc) {
    const __m128i one = _mm_set1_epi32(1);
    if constexpr (iq1<TY>()) {
        constexpr bool S = TY == q4e::G_IQ1_S;
        uint32_t a;
        std::memcpy(&a, aux, 4);
        const __m128i u = _mm_cvtepu16_epi32(_mm_cvtsi32_si128((int) a));
        const __m256i A = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(u), _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
        const __m256i hi = _mm256_srlv_epi32(A, S ? _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9) : _mm256_setr_epi32(0, 4, 8, 12, 0, 4, 8, 12));
        const __m256i ix = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(hi, _mm256_set1_epi32(7)), 8), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) code)));
        const __mmask8 neg = S ? _mm256_test_epi32_mask(A, _mm256_set1_epi32(0x8000)) : _mm256_test_epi32_mask(hi, _mm256_set1_epi32(8));
        __m512i v = _mm512_i32gather_epi64(ix, T41.g1, 8);
        v = _mm512_mask_add_epi64(v, neg, v, _mm512_set1_epi8(4));
        mag = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_setr_epi8(7 * MUL, 1 * MUL, 9 * MUL, 0, 9 * MUL, 1 * MUL, 7 * MUL, 0, 0, 0, 0, 0, 0, 0, 0, 0)), v);
        sg = _mm512_movepi8_mask(_mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_setr_epi8(-1, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)), v));
        __m128i s;
        if (S) s = _mm_and_si128(_mm_srli_epi32(_mm_shuffle_epi32(u, 0x50), 12), _mm_set1_epi32(7));
        else {
            uint16_t b;
            std::memcpy(&b, a2, 2);
            s = _mm_and_si128(_mm_srlv_epi32(_mm_shuffle_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(b)), 0x50), _mm_setr_epi32(0, 3, 0, 3)), _mm_set1_epi32(7));
        }
        sc = _mm_add_epi32(_mm_add_epi32(s, s), one);
    } else if constexpr (TY == q4e::G_IQ2_XXS) {
        uint64_t w;
        std::memcpy(&w, aux, 8);
        uint64_t s = _pdep_u64(w & 0x0fffffffu, 0x7f7f7f7fu) | _pdep_u64((w >> 32) & 0x0fffffffu, 0x7f7f7f7fu) << 32;
        uint64_t p = s ^ (s >> 4 & 0x0f0f0f0f0f0f0f0full);
        p ^= p >> 2 & 0x3f3f3f3f3f3f3f3full, p ^= p >> 1 & 0x7f7f7f7f7f7f7f7full;
        s |= (p & 0x0101010101010101ull) << 7;
        sg = _cvtu64_mask64(s);
        mag = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) code)), T41.g2, 8);
        const __m128i n = _mm_srli_epi32(_mm_shuffle_epi32(_mm_cvtsi64_si128((long long) w), 0x50), 28);
        sc = _mm_add_epi32(_mm_add_epi32(n, n), one);
    } else {
        __m128i n;
        if constexpr (TY == q4e::G_IQ2_XS) {
            const __m128i par = _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0), n15 = _mm_set1_epi8(15);
            const __m128i v = _mm_loadu_si128((const __m128i*) code), s7 = _mm_srli_epi16(v, 9);
            const __m128i p = _mm_xor_si128(_mm_shuffle_epi8(par, _mm_and_si128(s7, n15)), _mm_shuffle_epi8(par, _mm_and_si128(_mm_srli_epi16(s7, 4), n15)));
            sg = _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm_cvtepi16_epi8(_mm_or_si128(s7, _mm_and_si128(p, _mm_set1_epi16(0x80))))));
            mag = _mm512_i32gather_epi64(_mm256_cvtepu16_epi32(_mm_and_si128(v, _mm_set1_epi16(511))), T41.g3, 8);
            uint16_t b;
            std::memcpy(&b, a2, 2);
            n = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(b));
        } else {
            uint64_t s;
            uint32_t b;
            std::memcpy(&s, aux, 8), std::memcpy(&b, a2, 4);
            sg = _cvtu64_mask64(s);
            const __m128i q = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) b));   // high bits, scales, high bits, scales
            const __m256i h = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(_mm256_castsi128_si256(q), _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2)), _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)), _mm256_set1_epi32(3));
            mag = _mm512_i32gather_epi64(_mm256_or_si256(_mm256_slli_epi32(h, 8), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) code))), T41.g4, 8);
            n = _mm_shuffle_epi32(q, 0x0d);   // (1, 3)
        }
        n = _mm_and_si128(_mm_srlv_epi32(_mm_shuffle_epi32(n, 0x50), _mm_setr_epi32(0, 4, 0, 4)), _mm_set1_epi32(15));
        sc = _mm_add_epi32(_mm_add_epi32(n, n), one);
    }
}
// a row's streams from unit u on
struct Row41 {
    const uint8_t *code, *aux, *a2;
    const uint16_t* d;
    size_t cb, ab, a2b;
    int u;   // the first unit's place, counted from its superblock's first
    Row41(const MatFmt& f, const uint8_t* half, int r, int u0) : cb(MatFmt::code_b(f.type)), ab(MatFmt::aux_b(f.type)), a2b(MatFmt::aux2_b(f.type)), u(f.uo + u0) {
        const size_t k = (size_t) r * f.un + (size_t) u0;
        code = half + f.code + k * cb, aux = half + f.aux + k * ab, a2 = half + f.aux2 + k * a2b, d = (const uint16_t*) (half + f.d) + (size_t) r * f.dn;
    }
    float step(int i) const { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d[(u + 2 * i) >> 3]))) * 0.125f; }   // of pair i
};
#endif
}  // namespace ds4
