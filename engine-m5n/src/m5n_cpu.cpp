// m5n_cpu.cpp (29 Dec 2026): see m5n_cpu.hpp. No -m flags: only the functions between the two pragmas are AVX-512 code, so the program still starts on a processor without it
#include "m5n_cpu.hpp"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,fma,bmi,bmi2,prefer-vector-width=256,tune=skylake-avx512")
namespace m5n {
namespace {
constexpr int LAT = CX_LAT, FEC = CX_FEC, UPB = LAT / 32, DNB = FEC / 32;
constexpr size_t UP_QS = (size_t) FEC * UPB * 16, UP_SC = (size_t) FEC * UPB, DN_QS = (size_t) LAT * DNB * 16;
// MXFP4's 16 numbers (e2m1), with the sign of a zero as the card has it
alignas(32) const float LUT[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
#define CX_INL inline __attribute__((always_inline))
CX_INL __m256 num(__m256i idx, __m256 lo, __m256 hi) { return _mm256_permutex2var_ps(lo, idx, hi); }

// ------------------------------------------------------------------ UP: a row is 24 blocks of 32 columns, a block a chain of 32 FMAs in the order of its nibbles (0, 16, 1, 17, ..)
// Eight chains a register: the lanes 0 .. 7 are the blocks 0 2 4 6 1 3 5 7 of a group of 8, so that the four words of a block are picked out of memory by masked loads
// (no shuffles: the shuffle port has the table lookups to do)
constexpr int LANE[8] = {0, 2, 4, 6, 1, 3, 5, 7};
struct Xt { alignas(64) float v[3][32][8]; };   // a token's latents times 2^-26 (the card's sums carry that factor), by group of blocks, place in the chain, lane
CX_INL void turn(__m256* v) {   // 8 x 8 transposed
    __m256 t[8], u[8];
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) t[2 * k] = _mm256_unpacklo_ps(v[2 * k], v[2 * k + 1]), t[2 * k + 1] = _mm256_unpackhi_ps(v[2 * k], v[2 * k + 1]);
#pragma GCC unroll 2
    for (int k = 0; k < 2; ++k) {
        u[4 * k] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0x44), u[4 * k + 1] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0xee);
        u[4 * k + 2] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0x44), u[4 * k + 3] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0xee);
    }
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) v[k] = _mm256_permute2f128_ps(u[k], u[k + 4], 0x20), v[k + 4] = _mm256_permute2f128_ps(u[k], u[k + 4], 0x31);
}
void spread(const float* lat, Xt& X) {
    const __m256 f = _mm256_set1_ps(0x1p-26f);
    for (int g = 0; g < 3; ++g)
        for (int m = 0; m < 32; m += 8) {   // the columns m .. m + 7 of 8 blocks: places 2 m (+ 1 above 16) in the chains
            __m256 v[8];
#pragma GCC unroll 8
            for (int l = 0; l < 8; ++l) v[l] = _mm256_mul_ps(_mm256_loadu_ps(lat + 32 * (8 * g + LANE[l]) + m), f);
            turn(v);
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i) _mm256_store_ps(X.v[g][2 * ((m + i) & 15) + (m >> 4)], v[i]);
        }
}
CX_INL __m256i word(const uint32_t* p, int d) {   // the word d of 8 blocks
    __m256i w = _mm256_loadu_si256((const __m256i*) (p + d));
    w = _mm256_mask_loadu_epi32(w, 0x22, p + d + 7);
    w = _mm256_mask_loadu_epi32(w, 0x44, p + d + 14);
    return _mm256_mask_loadu_epi32(w, 0x88, p + d + 21);
}
CX_INL __m256 scale8(const uint8_t* s) {   // 2^(e + 26 - 127) of 8 blocks in the lanes' order
    const __m128i o = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i e = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*) s), o));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(26)), 23));
}
// S[j][r]: the 24 block sums of row r for token j, folded as the card's first two shuffles do: (group 0 + group 2) + group 1
template <int J, int R> CX_INL void rows(const uint8_t* q, const uint8_t* sc, const Xt* const* X, __m256 (*S)[R]) {
    const __m256 lo = _mm256_load_ps(LUT), hi = _mm256_load_ps(LUT + 8);
    __m256 a[J][R][3];
#pragma GCC unroll 4
    for (int j = 0; j < J; ++j)
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
            for (int g = 0; g < 3; ++g) a[j][r][g] = _mm256_setzero_ps();
#pragma GCC unroll 1
    for (int d = 0; d < 4; ++d) {
        __m256i w[R][3];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
#pragma GCC unroll 4
            for (int g = 0; g < 3; ++g) w[r][g] = word((const uint32_t*) (q + r * 384 + g * 128), d);
#pragma GCC unroll 8
        for (int n = 0; n < 8; ++n)
#pragma GCC unroll 4
            for (int g = 0; g < 3; ++g)
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    const __m256 v = num(n ? _mm256_srli_epi32(w[r][g], 4 * n) : w[r][g], lo, hi);
#pragma GCC unroll 4
                    for (int j = 0; j < J; ++j) a[j][r][g] = _mm256_fmadd_ps(v, _mm256_load_ps(X[j]->v[g][8 * d + n]), a[j][r][g]);
                }
    }
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
        const __m256 s0 = scale8(sc + r * UPB), s1 = scale8(sc + r * UPB + 8), s2 = scale8(sc + r * UPB + 16);
#pragma GCC unroll 4
        for (int j = 0; j < J; ++j)
            S[j][r] = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a[j][r][0], s0), _mm256_mul_ps(a[j][r][2], s2)), _mm256_mul_ps(a[j][r][1], s1));
    }
}
// the tree's other three rounds (blocks 4, 2, 1 apart) for 8 rows
CX_INL __m256 fold(const __m256* s) {
    __m256 p[4], q[2];
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const __m256d a = _mm256_castps_pd(s[2 * i]), b = _mm256_castps_pd(s[2 * i + 1]);
        p[i] = _mm256_add_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(a, b)), _mm256_castpd_ps(_mm256_unpackhi_pd(a, b)));
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) q[i] = _mm256_add_ps(_mm256_shuffle_ps(p[2 * i], p[2 * i + 1], 0x88), _mm256_shuffle_ps(p[2 * i], p[2 * i + 1], 0xdd));
    return _mm256_add_ps(_mm256_permute2f128_ps(q[0], q[1], 0x20), _mm256_permute2f128_ps(q[0], q[1], 0x31));
}
CX_INL __m256 act(__m256 e, const float* tab) {   // relu(16 tanh(e / 16))^2 as nvcc makes it
    const __m256 a = _mm256_mul_ps(e, _mm256_set1_ps(1.f / 16)), t = _mm256_mul_ps(a, a), z = _mm256_setzero_ps();
    __m256 p = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_set1_epi32(0x3C80F082)), t, _mm256_castsi256_ps(_mm256_set1_epi32((int) 0xBD563CAEu)));
    p = _mm256_fmadd_ps(p, t, _mm256_castsi256_ps(_mm256_set1_epi32(0x3E085941)));
    p = _mm256_fmadd_ps(p, t, _mm256_castsi256_ps(_mm256_set1_epi32((int) 0xBEAAA9EDu)));
    p = _mm256_fmadd_ps(p, t, z);
    const __m256 r = _mm256_max_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, a, a), _mm256_set1_ps(16.f)), z);
    __m256 y = _mm256_mul_ps(r, r);
    if (unsigned big = _mm256_cmp_ps_mask(e, _mm256_castsi256_ps(_mm256_set1_epi32((int) CX_T0)), _CMP_GE_OQ); __builtin_expect(big, 0)) {
        alignas(32) float v[8]; alignas(32) uint32_t b[8];
        _mm256_store_ps(v, y), _mm256_store_si256((__m256i*) b, _mm256_castps_si256(e));
        for (; big; big &= big - 1) {
            const int l = __builtin_ctz(big);
            v[l] = b[l] >= CX_T1 ? 256.f : tab[b[l] - CX_T0];
        }
        y = _mm256_load_ps(v);
    }
    if (unsigned neg = _mm256_cmp_ps_mask(a, _mm256_set1_ps(-0x1.333334p-1f), _CMP_LE_OQ); __builtin_expect(neg, 0)) y = _mm256_mask_mov_ps(y, (__mmask8) neg, z);   // (the polynomial is not meant for them)
    return y;
}
constexpr int UT = 32, UR = FEC / UT;   // an expert's UP: 32 tasks of 64 rows
template <int J> void up(const uint8_t* half, int r0, const Xt* const* X, float* const* h, uint32_t* const* nz, const float* tab) {
    constexpr int R = J <= 2 ? 2 : 1;
    const uint8_t *q = half + (size_t) r0 * 384, *sc = half + UP_QS + (size_t) r0 * UPB;
    uint32_t m[J] = {};
    for (int r = 0; r < UR; r += 8) {
        __m256 S[J][8];
#pragma GCC unroll 1
        for (int i = 0; i < 8; i += R) {
            const uint8_t* p = q + (size_t) (r + i) * 384;
#pragma GCC unroll 12
            for (int l = 0; l < 6 * R; ++l) _mm_prefetch((const char*) p + 3072 + 64 * l, _MM_HINT_T0);
            __m256 s[J][R];
            rows<J, R>(p, sc + (size_t) (r + i) * UPB, X, s);
#pragma GCC unroll 4
            for (int j = 0; j < J; ++j)
#pragma GCC unroll 2
                for (int k = 0; k < R; ++k) S[j][i + k] = s[j][k];
        }
#pragma GCC unroll 4
        for (int j = 0; j < J; ++j) {
            const __m256 y = act(fold(S[j]), tab);
            _mm256_store_ps(h[j] + r0 + r, y);
            m[j] |= (uint32_t) _mm256_cmp_ps_mask(y, _mm256_setzero_ps(), _CMP_NEQ_UQ) << (r & 31);
            if ((r & 31) == 24) nz[j][(r0 + r) >> 5] = m[j], m[j] = 0;
        }
    }
}
// ------------------------------------------------------------------ DOWN by columns: only those of the units above 0 (~14 %). A block of 32 units is a chain in the order 0, 16, 1, 17, ..;
// the 64 blocks are added in a tree: 32, 16, 8, 4, 2, 1 apart, which is the order of the bit-reversed numbers with a stack. A task is a subtree of 8 blocks for all the rows (a column is
// 6 cache lines in a row, and no two tasks share a page); the 8 subtrees' sums are added at the end
constexpr int DT = 8, DB = DNB / DT;
const uint8_t REV[64] = {0, 32, 16, 48, 8, 40, 24, 56, 4, 36, 20, 52, 12, 44, 28, 60, 2, 34, 18, 50, 10, 42, 26, 58, 6, 38, 22, 54, 14, 46, 30, 62,
                         1, 33, 17, 49, 9, 41, 25, 57, 5, 37, 21, 53, 13, 45, 29, 61, 3, 35, 19, 51, 11, 43, 27, 59, 7, 39, 23, 55, 15, 47, 31, 63};
struct Sub { alignas(64) __m256 v[6][16]; };   // [128 rows][2 x 8]: lane l of register (a, k) is row 64 a + 8 l + k
CX_INL __m256 fma_1(__m256 v, const float* x, __m256 a) { __asm__("vfmadd231ps %2%{1to8%}, %1, %0" : "+v"(a) : "v"(v), "m"(*x)); return a; }
// 64 rows at a time through the task's 8 blocks: the tree's lower two rounds stay in registers, and a column's next line is asked for a whole round before its use, one by one (a core has 12
// places for lines under way: a block's all at once stood in line there). 9.4 -> 6.7 us a task out of the RAM
CX_INL void leaf(const uint8_t* const* W, const float* hx, int c0, int c1, int o, const uint8_t* e, __m256 lo, __m256 hi, __m256* __restrict a, __m256i* __restrict ev) {
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) a[k] = _mm256_setzero_ps();
    for (int c = c0; c < c1; ++c) {
        const uint8_t* p = W[c] + o;
        _mm_prefetch((const char*) p + 64, _MM_HINT_T0);
        const __m256i w = _mm256_loadu_si256((const __m256i*) p);
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k) a[k] = fma_1(num(k ? _mm256_srli_epi32(w, 4 * k) : w, lo, hi), hx + c, a[k]);
    }
    _mm_prefetch((const char*) e + 128, _MM_HINT_T0);   // the scales: byte k of the quad word l is row 8 l + k
    const __m256i c26 = _mm256_set1_epi8(26), ord = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    const __m256i q0 = _mm256_loadu_si256((const __m256i*) e), q1 = _mm256_loadu_si256((const __m256i*) (e + 32));
    ev[0] = _mm256_add_epi8(_mm256_permutevar8x32_epi32(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(q0), _mm256_castsi256_ps(q1), 0x88)), ord), c26);
    ev[1] = _mm256_add_epi8(_mm256_permutevar8x32_epi32(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(q0), _mm256_castsi256_ps(q1), 0xdd)), ord), c26);
}
CX_INL __m256 sc_of(const __m256i* ev, int k, __m256i top) {   // 2^(e - 101) of the rows 8 l + k
    const __m256i d = ev[k >> 2];
    const __m256i s = (k & 3) == 3 ? _mm256_srli_epi32(d, 1) : (k & 3) == 2 ? _mm256_slli_epi32(d, 7) : (k & 3) == 1 ? _mm256_slli_epi32(d, 15) : _mm256_slli_epi32(d, 23);
    return _mm256_castsi256_ps(_mm256_and_si256(s, top));
}
void down(const uint8_t* half, int s, const float* h, const uint32_t* nz, Sub& out) {
    const uint8_t *qs = half + UP_QS + UP_SC, *sc = qs + DN_QS;
    const __m256 lo = _mm256_load_ps(LUT), hi = _mm256_load_ps(LUT + 8);
    const __m256i top = _mm256_set1_epi32(0x7f800000);
    const uint8_t *W[DB * 32 + 1], *E[DB];   // the columns in the chains' order
    alignas(64) float hx[DB * 32 + 1];
    int at[DB + 1], n = 0;
    for (int i = 0; i < DB; ++i) {
        const int b = REV[DB * s + i];
        at[i] = n, E[i] = sc + (size_t) b * LAT;
        for (uint32_t m = nz[b], c = _pdep_u32(m & 0xffffu, 0x55555555u) | _pdep_u32(m >> 16, 0xAAAAAAAAu); c; c &= c - 1) {
            const int p = __builtin_ctz(c), u = 32 * b + (p >> 1) + 16 * (p & 1);
            W[n] = qs + (size_t) u * (LAT / 2), hx[n] = h[u] * 0x1p-26f;
            _mm_prefetch((const char*) W[n], _MM_HINT_T0), ++n;
        }
        _mm_prefetch((const char*) E[i], _MM_HINT_T0), _mm_prefetch((const char*) E[i] + 64, _MM_HINT_T0);
    }
    at[DB] = n;
    __m256 t2[8];
#pragma GCC unroll 1
    for (int y = 0; y < 12; ++y) {
        __m256 a[8], t0[8], t1[8];
        __m256i ev[2];
#define CX_LEAF(I) leaf(W, hx, at[I], at[I + 1], 32 * y, E[I] + 64 * y, lo, hi, a, ev)
#define CX_K _Pragma("GCC unroll 8") for (int k = 0; k < 8; ++k)
#define CX_PUT _mm256_mul_ps(a[k], sc_of(ev, k, top))
#define CX_ADD _mm256_fmadd_ps(a[k], sc_of(ev, k, top), t0[k])   // (a power of two: the product is exact, so the sum is rounded as if it stood alone)
        CX_LEAF(0); CX_K t0[k] = CX_PUT;
        CX_LEAF(1); CX_K t1[k] = CX_ADD;
        CX_LEAF(2); CX_K t0[k] = CX_PUT;
        CX_LEAF(3); CX_K t2[k] = _mm256_add_ps(t1[k], CX_ADD);
        CX_LEAF(4); CX_K t0[k] = CX_PUT;
        CX_LEAF(5); CX_K t1[k] = CX_ADD;
        CX_LEAF(6); CX_K t0[k] = CX_PUT;
        CX_LEAF(7); CX_K out.v[y >> 1][8 * (y & 1) + k] = _mm256_add_ps(t2[k], _mm256_add_ps(t1[k], CX_ADD));
#undef CX_ADD
#undef CX_PUT
#undef CX_K
#undef CX_LEAF
    }
}
void gather(const Sub* s, float* out) {   // the last three rounds of the tree (4, 2, 1 apart), and the rows into their order: 8 x 8 transpositions
    for (int g = 0; g < 6; ++g)
        for (int a = 0; a < 2; ++a) {
            __m256 v[8], t[8], u[8];
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * a + k;
                const __m256 p = _mm256_add_ps(_mm256_add_ps(s[0].v[g][i], s[1].v[g][i]), _mm256_add_ps(s[2].v[g][i], s[3].v[g][i]));
                const __m256 q = _mm256_add_ps(_mm256_add_ps(s[4].v[g][i], s[5].v[g][i]), _mm256_add_ps(s[6].v[g][i], s[7].v[g][i]));
                v[k] = _mm256_add_ps(p, q);
            }
            for (int k = 0; k < 4; ++k) t[2 * k] = _mm256_unpacklo_ps(v[2 * k], v[2 * k + 1]), t[2 * k + 1] = _mm256_unpackhi_ps(v[2 * k], v[2 * k + 1]);
            for (int k = 0; k < 2; ++k) {
                u[4 * k] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0x44), u[4 * k + 1] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0xee);
                u[4 * k + 2] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0x44), u[4 * k + 3] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0xee);
            }
            float* o = out + 128 * g + 64 * a;
            for (int k = 0; k < 4; ++k) {
                _mm256_storeu_ps(o + 8 * k, _mm256_permute2f128_ps(u[k], u[k + 4], 0x20));
                _mm256_storeu_ps(o + 8 * (k + 4), _mm256_permute2f128_ps(u[k], u[k + 4], 0x31));
            }
        }
}
}   // namespace
// After ~0.7 ms without 256-bit arithmetic a core leaves the clock and voltage it needs for it, and the next batch pays 25-31 us for the way back (the gaps between a window's
// blocks are just as long). A few hundred FMAs now and then keep it there
void CpuExperts::warm() {
    __m256 a = _mm256_set1_ps(1.0001f), x[8];
    for (int i = 0; i < 8; ++i) x[i] = _mm256_set1_ps(.5f + .01f * (float) i);
    for (int k = 0; k < warm_n; ++k)
        for (auto& y : x) y = _mm256_fmadd_ps(y, a, a);
    for (int i = 1; i < 8; ++i) x[0] = _mm256_add_ps(x[0], x[i]);
    __asm__ volatile("" :: "x"(x[0]));
}
void CpuExperts::none(float* p, size_t n, uint32_t word) {
    const __m256i w = _mm256_set1_epi32((int) word);
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_si256((__m256i*) (p + i), w);
    _mm_sfence();
}
bool CpuExperts::wait(const float* p, size_t n, uint32_t word) {
    const __m256i w = _mm256_set1_epi32((int) word);
    size_t spins = 0;
    for (size_t i = 0; i < n; i += 8)
        while (_mm256_cmpeq_epi32_mask(_mm256_loadu_si256((const __m256i*) (p + i)), w)) {
            _mm_pause();
            if (++spins > 30000000) return false;
            __asm__ volatile("" ::: "memory");
        }
    return true;
}
}   // namespace m5n
#pragma GCC pop_options
namespace m5n {
namespace {
void pin(int c) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
}   // namespace

struct CpuExperts::Work {
    std::atomic<uint64_t> gen{0};         // the batch it holds; 0: closed
    alignas(64) std::atomic<int> in{0};   // the threads in it: only an empty one is filled again
    CpuJob jobs[CX_MAXJ];
    int n = 0, np = 0;
    float* out = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t ticket = 0;
    struct { int job, i; } pk[CX_MAXJ];   // the picks one after the other (DOWN's tasks), jobs[j]'s first at at[j]
    int at[CX_MAXJ + 1];
    double t0 = 0;
    std::atomic<double> t1{0};
    alignas(64) std::atomic<int> line_u{0}, line_d{0};   // the next task in line
    alignas(64) std::atomic<int> part_left[CX_MAXJ][4];  // UP tasks still to do of those two subtrees of a half read
    alignas(64) std::atomic<int> rows_left{0};
    alignas(64) std::atomic<uint8_t> cu[CX_MAXJ * UT];   // a task: 0 free, 1 taken, 2 done
    alignas(64) std::atomic<uint8_t> cd[CX_MAXJ * DT];
    alignas(64) std::atomic<int> sub_left[CX_MAXJ];      // a pick's subtrees still to do: who does the last one adds them up
    std::atomic<uint8_t> there[CX_MAXJ];                 // a pick's row is out
    Sub sub[CX_MAXJ][DT];
    Xt x[CX_MAXT];
    alignas(64) float h[CX_MAXJ][FEC];
    alignas(64) uint32_t nz[CX_MAXJ][DNB];
};
bool CpuExperts::supported() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("bmi2");
}
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
CpuExperts::CpuExperts(std::vector<int> cpus, int threads, const float* tab) : cpus_(std::move(cpus)), nt_(threads), tab_(tab) {
    w_ = static_cast<Work*>(::operator new((sizeof(Work) * CX_RING + 4095) & ~(size_t) 4095, std::align_val_t(4096)));
    for (int r = 0; r < CX_RING; ++r) new (w_ + r) Work;
    for (int i = 1; i < nt_; ++i) th_.emplace_back([this, i] { loop(i); });
}
CpuExperts::~CpuExperts() {
    { std::lock_guard<std::mutex> l(mu_); quit_ = true; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
    tat_.store(~(size_t) 0 >> 1);
    for (auto& t : tt_) t.join();
    for (int r = 0; r < CX_RING; ++r) w_[r].~Work();
    ::operator delete(w_, std::align_val_t(4096));
}
void* CpuExperts::work(size_t* bytes) const { return *bytes = (sizeof(Work) * CX_RING + 4095) & ~(size_t) 4095, w_; }
void CpuExperts::loop(int i) {
    if (i < (int) cpus_.size()) pin(cpus_[(size_t) i]);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = 0;
        for (int spin = 0; (g = gen_.load(std::memory_order_acquire)) == seen && !quit_.load(std::memory_order_relaxed);) {   // a reply's blocks follow each other within a fraction of a
            if (++spin < 400000) {                                                                                             // millisecond; after ~30 ms without one it sleeps
                _mm_pause();
                if (warm_every && spin % warm_every == 0) warm();
                continue;
            }
            std::unique_lock<std::mutex> l(mu_);
            ++asleep_;   // (start() looks here behind its new number: one of the two sees the other)
            cv_.wait(l, [&] { return gen_.load() != seen || quit_; });
            --asleep_;
        }
        if (quit_) return;
        seen = g;
        Work& W = w_[g % CX_RING];
        W.in.fetch_add(1);
        if (W.gen.load() == g) part(W, i);   // (else it came too late, the batch is long done)
        W.in.fetch_sub(1);
    }
}
// UP's 32 tasks of a half and DOWN's 8 a pick stand in one line. The subtree s of DOWN reads the units of the blocks b = s's three bits reversed (mod 8), which the UP tasks k = b / 2 make: with s's
// lower two bits reversed they are the 8 tasks k = r (mod 4). So UP goes r by r and a subtree starts as soon as its 8 are done; before, everybody waited for the last UP task of the batch.
// A thread the system takes its core from for a few ms (the cards' driver, the server's other processes) held the whole window up: every batch waited for its last task. Who finds nothing left to
// take waits as long as a task lasts, then does the missing ones again: the same numbers in the same places, whoever is first counts. The late one ends its task in a Work nobody has filled again
void CpuExperts::part(Work& W, int) {
    const auto take = [](std::atomic<uint8_t>& a) { uint8_t z = 0; return !a.load(std::memory_order_relaxed) && a.compare_exchange_strong(z, 1); };
    const auto first = [](std::atomic<uint8_t>& a) { return a.exchange(2) != 2; };
    const auto up_task = [&](int j, int k) {
        const CpuJob& J = W.jobs[j];
        const Xt* X[CX_MAXT];
        float* h[CX_MAXT];
        uint32_t* nz[CX_MAXT];
        for (int i = 0; i < J.n; ++i) X[i] = &W.x[J.t[i]], h[i] = W.h[W.at[j] + i], nz[i] = W.nz[W.at[j] + i];
        if (J.n == 1) up<1>(J.half, k * UR, X, h, nz, tab_);
        else if (J.n == 2) up<2>(J.half, k * UR, X, h, nz, tab_);
        else if (J.n == 3) up<3>(J.half, k * UR, X, h, nz, tab_);
        else up<4>(J.half, k * UR, X, h, nz, tab_);
        if (first(W.cu[j * UT + k])) W.part_left[j][k & 3].fetch_sub(1);
    };
    const auto row = [&](int p) {
        const int r = W.jobs[W.pk[p].job].row[W.pk[p].i];
        gather(W.sub[p], W.out + (size_t) r * LAT);
        if (W.flag) { std::atomic_thread_fence(std::memory_order_release); W.flag[r] = W.ticket; }   // (behind the numbers: x86 keeps the order of stores)
        if (!W.there[p].exchange(1)) W.t1.store(now_us()), W.rows_left.fetch_sub(1);
    };
    constexpr int SUB[8] = {0, 4, 2, 6, 1, 5, 3, 7};   // the subtrees in the order UP makes them possible, two a part
    const auto ready = [&](int k) { return W.part_left[W.pk[k / DT].job][(k % DT) >> 1].load(std::memory_order_acquire) <= 0; };
    const auto dn_task = [&](int k) {
        const int p = k / DT, s = SUB[k % DT];
        down(W.jobs[W.pk[p].job].half, s, W.h[p], W.nz[p], W.sub[p][s]);
        if (first(W.cd[k]) && W.sub_left[p].fetch_sub(1) == 1) row(p);
    };
    uint64_t len = 20000;   // cycles
    const int nu = W.n * UT, nd = W.np * DT;
    for (int t; (t = W.line_u.fetch_add(1)) < nu;) {
        const int j = t / UT, k = 4 * (t & 7) + ((t % UT) >> 3);
        if (!take(W.cu[j * UT + k])) continue;
        const uint64_t c = __rdtsc();
        up_task(j, k);
        len = __rdtsc() - c;
    }
    uint64_t idle = __rdtsc();
    while (W.rows_left.load(std::memory_order_acquire) > 0) {
        bool did = false;
        for (int k = W.line_d.load(); k < nd; ++k) {   // the first one in line whose units are there
            if (!ready(k) || !take(W.cd[k])) continue;
            const uint64_t c = __rdtsc();
            dn_task(k);
            idle = __rdtsc(), len = idle - c, did = true;
            for (int f = k; f == W.line_d.load() && f < nd && W.cd[f].load(); ++f) { int e = f; W.line_d.compare_exchange_strong(e, f + 1); }   // (the line begins behind what is taken)
            if (W.rows_left.load(std::memory_order_acquire) <= 0) return;
        }
        if (did) continue;
        if (__rdtsc() - idle < len + len / 2) { _mm_pause(); continue; }
        for (int k = 0; k < nu && W.rows_left.load(std::memory_order_acquire) > 0; ++k)   // somebody has lost his core
            if (W.cu[k].load() != 2) up_task(k / UT, k % UT), again.fetch_add(1, std::memory_order_relaxed);
        for (int k = 0; k < nd && W.rows_left.load(std::memory_order_acquire) > 0; ++k)
            if (W.cd[k].load() != 2) dn_task(k), again.fetch_add(1, std::memory_order_relaxed);
        for (int q = 0; q < W.np && W.rows_left.load(std::memory_order_acquire) > 0; ++q)   // (between a subtree and the row)
            if (!W.there[q].load() && W.sub_left[q].load() <= 0) row(q);
    }
}
void CpuExperts::touch(const uint8_t* p, size_t n) {
    if (touching()) return;
    for (auto& t : tt_) t.join();
    tt_.clear();
    tat_.store(0), tn_.store(nt_ - 1), tt0_ = now_us();
    for (int i = 1; i < nt_; ++i)
        tt_.emplace_back([this, p, n, i] {
            if (i < (int) cpus_.size()) pin(cpus_[(size_t) i]);
            constexpr size_t part = (size_t) 4 << 20;
            for (size_t a; (a = tat_.fetch_add(part)) < n;)
                for (size_t b = a; b < std::min(a + part, n); b += 4096) (void) *(const volatile uint8_t*) (p + b);
            if (tn_.fetch_sub(1) == 1) tms_.store((now_us() - tt0_) / 1000);
        });
}
int CpuExperts::slot() {   // the place of the batch before, its lines are still in the caches; another one only while a late thread is in it
    if (slot_ >= 0) return slot_;
    finish();
    const uint64_t round = next_ / CX_RING + 1;
    for (int r = (int) (next_ % CX_RING);; r = (r + 1) % CX_RING) {
        Work& W = w_[r];
        W.gen.store(0);
        if (W.in.load() == 0) { next_ = round * CX_RING + (uint64_t) r; return slot_ = r; }
    }
}
int CpuExperts::start(const CpuJob* jobs, int n, const float* lat, int T, float* out, volatile uint32_t* flag, uint32_t ticket) {
    const int r = slot();
    Work& W = w_[r];
    slot_ = -1, busy_ = true;
    W.t0 = now_us();
    W.n = n, W.out = out + (size_t) r * CX_MAXJ * LAT, W.flag = flag ? flag + (size_t) r * CX_FLAGS : nullptr, W.ticket = ticket, W.np = 0;
    std::copy(jobs, jobs + n, W.jobs);
    for (int t = 0; t < T; ++t) spread(lat + (size_t) t * LAT, W.x[t]);
    for (int j = 0; j < n; ++j) {
        W.at[j] = W.np;
        for (int i = 0; i < jobs[j].n; ++i) W.pk[W.np++] = {j, i};
    }
    std::memset((void*) W.cu, 0, (size_t) n * UT), std::memset((void*) W.cd, 0, (size_t) W.np * DT), std::memset((void*) W.there, 0, (size_t) W.np);
    for (int p = 0; p < W.np; ++p) W.sub_left[p].store(DT, std::memory_order_relaxed);
    for (int j = 0; j < n; ++j)
        for (auto& q : W.part_left[j]) q.store(UT / 4, std::memory_order_relaxed);
    W.line_u.store(0, std::memory_order_relaxed), W.line_d.store(0, std::memory_order_relaxed), W.rows_left.store(W.np, std::memory_order_relaxed);
    W.gen.store(next_), gen_.store(next_);
    if (asleep_.load() > 0) {
        { std::lock_guard<std::mutex> l(mu_); }   // a sleeper has either seen the new number or is waiting for the call
        cv_.notify_all();
    }
    return r;
}
void CpuExperts::finish() {
    if (!busy_) return;
    busy_ = false;
    Work& W = w_[next_ % CX_RING];
    part(W, 0);   // (back when every row is out; a late thread may still be in it)
    last_us = W.t1.load() - W.t0, busy_us += last_us, ++batches;
}
}   // namespace m5n
