// q4e_g3.cuh (23 Dec 2026): the read's product once more (after engine-mg's k_gemm3, which came from this engine's k_gemm), with fewer
// instructions beside the HFMA2. The cards are busy all through a read, so what counts is how many issue slots are products:
//   - a thread's token rows and weight units lie at constant distances (one pointer, immediate offsets) and move by a constant a k-step;
//   - the short decoders: a quantized value stays where it is in its byte, a half with only low bits set is the f16 subnormal v 2^-24 2^p,
//     and one HFMA2 with a scale carrying 2^(24 - p) makes the weight (no 1024 + v - 1024). The scale must stay under 65504, so the
//     weights are made 2^-SH of their size and the sums are multiplied by 2^SH at the end (g3_fits checks every matrix at load);
//   - a sum's two f16 halves are added in f16 and go to f32 in one step each FK k-steps (64 FK columns; k_gemm: every 64, halves in f32);
//   - a thread goes through the 8 column groups by xor from its own group: one address a row, an xor a group. The order of a sum's
//     parts depends only on its row in the tile, not on the token or the tile's shape: the same bits in every chunk size.
// The same tiles and epilogues as k_gemm (P: Dense8, HcUp, MoeGU, MoeDown); the sums' last bits differ.
// Token rows past the tile's count are read (their sums are not written): the buffers have room for a whole tile (Bufs::lay).
#pragma once
#include <type_traits>
#include "q4e_g3fit.hpp"

namespace q4e {
namespace pf {

// the decoders' shifts: weights are made 2^-SH of their size
template <int TY> struct G3SH;
constexpr int T_G3_Q8 = 8;                                      // Q8_0:  v 2^-24, d < 0.0624
template <> struct G3SH<T_G3_Q8> { static constexpr int S = 4; };
template <> struct G3SH<T_Q4_K> { static constexpr int S = 2; };   // v 2^-20 (bits 4-7), d sc < 0.2499
template <> struct G3SH<T_Q5_K> { static constexpr int S = 2; };   // v 2^-21 (bits 3-7), d sc < 0.1249
template <> struct G3SH<T_Q6_K> { static constexpr int S = 3; };   // v 2^-22 (bits 2-7), |d sc| < 0.1249
template <> struct G3SH<T_Q6_KX> { static constexpr int S = 3; };

// bytes 0, 1 (sel 0x4140) or 2, 3 (sel 0x4342) of v as two f16 subnormals, times a, plus b
__device__ __forceinline__ uint32_t g3_cv(uint32_t v, half2 a, half2 b, uint32_t sel) { return h2u(__hfma2(u2h(__byte_perm(v, 0u, sel)), a, b)); }
__device__ __forceinline__ void g3_put(uint4& o, uint32_t v0, uint32_t v1, half2 a, half2 b) {   // 8 values, a quarter turn on (the MAC)
    o.y = g3_cv(v0, a, b, 0x4140u), o.z = g3_cv(v0, a, b, 0x4342u), o.w = g3_cv(v1, a, b, 0x4140u), o.x = g3_cv(v1, a, b, 0x4342u);
}
__device__ __forceinline__ void g3_q8(const Raw& r, uint4* out) {
    const half2 e12 = u2h(0x6C006C00u), e8 = u2h(0x5C005C00u), m8 = u2h(0xC800C800u);   // 2^12, 2^8, -128 2^-4
    const half2 d0 = u2h((r.s & 0xFFFFu) | (r.s << 16)), d1 = u2h((r.s >> 16) | (r.s & 0xFFFF0000u));
    const half2 a0 = __hmul2(__hmul2(d0, e12), e8), a1 = __hmul2(__hmul2(d1, e12), e8), b0 = __hmul2(d0, m8), b1 = __hmul2(d1, m8);
    const uint32_t f = 0x80808080u;
    g3_put(out[0], r.a.x ^ f, r.a.y ^ f, a0, b0);
    g3_put(out[1], r.a.z ^ f, r.a.w ^ f, a0, b0);
    g3_put(out[2], r.b.x ^ f, r.b.y ^ f, a1, b1);
    g3_put(out[3], r.b.z ^ f, r.b.w ^ f, a1, b1);
}
template <int TY>
__device__ __forceinline__ void g3_kq(const Raw& r, int j, uint4* out) {   // j: the superblock's quarter
    const uint32_t wa[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    uint32_t v0[4], v1[4];
    half2 a0, b0, a1, b1;
    if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        int sc0, m0, sc1, m1;
        kq_scale_min(r.c, 2 * j, sc0, m0);
        kq_scale_min(r.c, 2 * j + 1, sc1, m1);
        const float2 dm = __half22float2(u2h(r.c.x));   // d, dmin
        const float d = dm.x * (TY == T_Q4_K ? 262144.f : 524288.f), m = dm.y * -0.25f;   // 2^(20 - 2), 2^(21 - 2)
        a0 = dupf(d * (float) sc0), b0 = dupf(m * (float) m0), a1 = dupf(d * (float) sc1), b1 = dupf(m * (float) m1);
        const uint32_t qh[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (TY == T_Q4_K) {
                v0[k] = (wa[k] << 4) & 0xF0F0F0F0u, v1[k] = wa[k] & 0xF0F0F0F0u;
            } else {
                const uint32_t q = qh[k] >> (2 * j);
                v0[k] = ((wa[k] << 3) & 0x78787878u) | ((q << 7) & 0x80808080u);
                v1[k] = ((wa[k] >> 1) & 0x78787878u) | ((q << 6) & 0x80808080u);
            }
        }
    } else {   // Q6_K: d sc (v - 32)
        const int o4 = 4 * (j & 1);
        const float d = __half2float(__ushort_as_half((unsigned short) (r.s & 0xFFFFu))) * 524288.f;   // 2^(22 - 3)
        a0 = dupf(d * (float) (int8_t) ((r.s >> 16) & 0xFFu)), a1 = dupf(d * (float) ((int) r.s >> 24));
        const half2 m = u2h(0x80808080u);   // -32 2^-22 = -2^-17 (an f16 subnormal)
        b0 = __hmul2(a0, m), b1 = __hmul2(a1, m);
        const uint32_t wb[4] = {r.b.x, r.b.y, r.b.z, r.b.w}, wc[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t h = wc[k] >> o4;
            v0[k] = (((wa[k] >> o4) << 2) & 0x3C3C3C3Cu) | ((h << 6) & 0xC0C0C0C0u);
            v1[k] = (((wb[k] >> o4) << 2) & 0x3C3C3C3Cu) | ((h << 4) & 0xC0C0C0C0u);
        }
    }
    g3_put(out[0], v0[0], v0[1], a0, b0);
    g3_put(out[1], v0[2], v0[3], a0, b0);
    g3_put(out[2], v1[0], v1[1], a1, b1);
    g3_put(out[3], v1[2], v1[3], a1, b1);
}

// ---------------------------------------------------------------- where a problem's weights and tokens lie
// Q8_0 rows, LDW values long (their scales LDW / 32 apart), K columns a product, tokens LDX halves apart. One unit a thread
template <int KC, int LDW, int LDX>
struct G3Dense {
    static constexpr int K = KC, SH = G3SH<T_G3_Q8>::S, LX = LDX;
    static constexpr bool LIST = false;
    struct W {
        const uint4* q;
        const uint32_t* d;
    };
    template <class P, class C> __device__ static __forceinline__ int row(const P& p, const C& c, int lr) {
        if constexpr (std::is_same<P, Dense8>::value) return min(c.r0 + lr, p.M - 1);
        else return (lr & 3) * N + ((c.r0 + lr) >> 2);   // HcUp: stream lr % 4 of column (r0 + lr) / 4
    }
    template <class P, class C> __device__ static __forceinline__ void winit(const P& p, const C& c, int lr, int h, W& w) {
        const int r = row(p, c, lr);
        w.q = (const uint4*) (p.q + (size_t) r * LDW) + h, w.d = (const uint32_t*) (p.d + (size_t) r * (LDW / 32));
        if constexpr (std::is_same<P, Dense8>::value) w.q += c.z * (K / 16), w.d += c.z * (K / 64);
    }
    template <int NT> __device__ static __forceinline__ void load(const W& w, int, int, int, Raw& r) { r.a = __ldg(w.q), r.b = __ldg(w.q + 2), r.s = __ldg(w.d); }
    __device__ static __forceinline__ void step(W& w, int) { w.q += 4, w.d += 1; }
    __device__ static __forceinline__ void dec(const Raw& r, int, uint4* o) { g3_q8(r, o); }
    template <class P, class C> __device__ static __forceinline__ const uint4* x0(const P& p, const C& c) {
        if constexpr (std::is_same<P, Dense8>::value) return (const uint4*) (p.X + (size_t) c.t0 * LDX + (size_t) c.z * K);
        else return (const uint4*) (p.lo + (size_t) c.t0 * LDX);
    }
};
// the experts' K-quant rows: GU gate and up (2048 columns), else down (256)
template <int TY, bool GU>
struct G3Exp {
    static constexpr int K = GU ? N : FFH, SH = G3SH<TY>::S, LX = GU ? N : FFH;
    static constexpr bool LIST = true;
    static constexpr int SB = KSB<TY>::B / 16;                                                             // uint4s a superblock
    static constexpr int RB = (K / 256) * SB + (TY == T_Q6_KX && GU ? 1 : 0);                              // a row (Q6_KX: 8 d behind it)
    struct W {
        const uint4* q;
        const unsigned short* d;   // Q6_KX's d
    };
    template <class P, class C> __device__ static __forceinline__ void winit(const P& p, const C& c, int lr, int h, W& w) {
        if constexpr (GU) {
            const uint8_t* m = ((lr >> 2) & 1) ? p.U : p.G;
            w.q = (const uint4*) (m + (size_t) c.e * p.eb) + (size_t) (c.r0 + (lr >> 3) * 4 + (lr & 3)) * RB;
            w.d = (const unsigned short*) (w.q + (K / 256) * SB);
        } else {
            const uint8_t* e = p.W + (size_t) c.e * p.eb;
            w.q = (const uint4*) e + (size_t) (c.r0 + lr) * RB;
            w.d = (const unsigned short*) q6x_ddn(e, c.r0 + lr);
        }
    }
    // unit u of the thread: NT / 2 rows of the tile on (gate|up: half as many rows of each)
    template <int NT> __device__ static __forceinline__ void load(const W& w, int u, int j, int h, Raw& r) {
        const uint4* q = w.q + u * (GU ? NT / 4 : NT / 2) * RB;
        if constexpr (TY == T_Q4_K) {
            r.c = __ldg(q), r.a = __ldg(q + 1 + 2 * j + h);
        } else if constexpr (TY == T_Q5_K) {
            r.c = __ldg(q), r.a = __ldg(q + 3 + 2 * j + h), r.b = __ldg(q + 1 + h);
        } else {
            const int n2 = j >> 1;
            const uint4* s = q + 4 * n2 + h;
            r.a = __ldg(s), r.b = __ldg(s + 2), r.c = __ldg(q + 8 + 2 * n2 + h);
            const uint32_t sc = __ldg((const uint32_t*) (q + 12) + j);
            const uint32_t d = TY == T_Q6_KX ? __ldg(w.d + u * (GU ? NT / 4 * RB * 8 : NT / 2)) : __ldg((const unsigned short*) (q + 13));
            r.s = __byte_perm(d, sc, h ? 0x7510u : 0x6410u);
        }
    }
    __device__ static __forceinline__ void step(W& w, int ks) {   // on to k-step ks
        if ((ks & 3) == 0) {
            w.q += SB;
            if constexpr (TY == T_Q6_KX && GU) w.d += 1;
        }
    }
    __device__ static __forceinline__ void dec(const Raw& r, int j, uint4* o) { g3_kq<TY>(r, j, o); }
    // token row tl of the tile (the last one's again past the count)
    template <class P, class C> __device__ static __forceinline__ const uint4* xl(const P& p, const C& c, int tl) {
        const int s = p.mt.list[c.t0 + min(tl, c.nt - 1)];
        if constexpr (GU) return (const uint4*) (p.x + (size_t) (s >> 3) * N);
        else return (const uint4*) (p.h + (size_t) s * FFH);
    }
};

// ---------------------------------------------------------------- the product
template <class P, class F, int NT, int RG, int RL, int TL, int FK>
__global__ void __launch_bounds__(NT) k_gemm3(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT, XSTEP = NT / 8 * F::LX / 8, KN = F::K / KS;
    static_assert(NT % RG == 0 && (2 * BM) % NT == 0 && (BT * 8) % NT == 0 && RG >= 8 && RL == 8 && (F::LIST || UPT == 1), "q4e_g3: tile shape");
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG, h = tid & 1;
    const bool idle = p.idle(c, ti * TL);
    typename F::W w;
    F::winit(p, c, tid >> 1, h, w);
    const uint4* xp[F::LIST ? XPT : 1];
    if constexpr (F::LIST) {
#pragma unroll
        for (int j = 0; j < XPT; ++j) xp[j] = F::xl(p, c, (tid + j * NT) >> 3) + (tid & 7);
    } else {
        xp[0] = F::x0(p, c) + (size_t) (tid >> 3) * (F::LX / 8) + (tid & 7);
    }
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int ks) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) F::template load<NT>(w, j, ks & 3, h, raw[j]);
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = __ldg(F::LIST ? xp[F::LIST ? j : 0] : xp[0] + j * XSTEP);
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    const uint4 *wa[8], *xa[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) wa[m] = sw + ((ni * RL * 8 + (tid & 7)) ^ m), xa[m] = sx + ((ti * TL * 8 + (tid & 7)) ^ m);
    fetch(0);
    for (int ks = 0; ks < KN; ++ks) {
        uint4 dec[UPT][4];
#pragma unroll
        for (int j = 0; j < UPT; ++j) F::dec(raw[j], ks & 3, dec[j]);   // before the barrier: registers only
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int lr = (tid >> 1) + j * (NT / 2);
#pragma unroll
            for (int q = 0; q < 4; ++q) sw[lr * 8 + (((q & 1) + 2 * h + 4 * (q >> 1)) ^ (lr & 7))] = dec[j][q];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[(v >> 3) * 8 + ((v & 7) ^ ((v >> 3) % TL))] = xv[j];
        }
        if (ks + 1 < KN) {
#pragma unroll
            for (int j = 0; j < (F::LIST ? XPT : 1); ++j) xp[j] += 8;
            F::step(w, ks + 1);
            fetch(ks + 1);
        }
        __syncthreads();
        if (idle) continue;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = wa[st ^ r][r * 8];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = xa[st ^ i][i * 8];
#define Q4E_G3_MAC(A, B) \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].A), u2h(xr[i].B), a[i][r]);
            Q4E_G3_MAC(y, x) Q4E_G3_MAC(z, y) Q4E_G3_MAC(w, z) Q4E_G3_MAC(x, w)
#undef Q4E_G3_MAC
        }
        if (FK == 1 || (ks + 1) % FK == 0 || ks + 1 == KN) {
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    s[i][r] += __half2float(__hadd(__low2half(a[i][r]), __high2half(a[i][r])));
                    a[i][r] = u2h(0u);
                }
        }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] *= (float) (1 << F::SH);
    p.epi(c, ti * TL, ni * RL, s);
}

}  // namespace pf
}  // namespace q4e
