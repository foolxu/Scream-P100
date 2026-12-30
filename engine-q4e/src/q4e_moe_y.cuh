// q4e_moe_y.cuh (28 Dec 2026, 404 Engine): the experts' launch again (k_moe_x's values, the same bits), made around what its time line showed (bench/mb_exp5 -DQ4E_STAMP, 3 rows, 63 us, of which
// the memory needs 41): x was staged after 5.5 us because its loads stood under one unknown count with the first rows' (a load behind an `if`), and a warp asked for its next rows only behind the
// dots, so the memory rested while all 16 warps computed. So here:
//   - every load is made whatever comes (a place that is there anyway when nothing is left to ask for), so ptxas can count them, and m5_here waits for the unit in hand before the next is asked for;
//   - rows come in units of half an item (gate row and up row: 16 bytes a lane of each; down: two rows' low and high bits): the next unit goes out right in front of the dots of the one that has
//     come. One unit under way a warp, no register more than an item needs;
//   - the unit behind the last gate | up row is the first of down's: the same registers, no pause between the two steps;
//   - the small loads (picks, their weights, the shared expert's h and gate) at the very start; the division of silu without its slow way (a CAL waits for all of a warp's loads);
//   - a block's rows are its own (every nb-th), a warp takes them from a counter in the block.
#pragma once
#include "q4e_mix5.cuh"
namespace q4e {
__device__ __forceinline__ uint32_t my_ld2b(const void* p, int) {   // 2 bytes
    uint32_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t my_of(const int4& v, int i) { return (uint32_t) (i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w); }
// silu(v) o with the bits of nvcc's v / d (correctly rounded: the same sum of steps), without its slow way unless a lane needs it
__device__ __forceinline__ float my_silu(float v) {
    const float d = 1.f + __expf(-v);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.f), r);
    float q = __fmul_rn(v, r);
    q = fmaf(fmaf(-d, q, v), r, q);
    q = fmaf(fmaf(-d, q, v), r, q);
    const float a = fabsf(v);
    if (__builtin_expect(!(d < 0x1p90f && a > 0x1p-30f && a < 0x1p90f), 0)) q = v / d;
    return q;
}
#ifdef Q4E_MOEY   // (not used since k_moe_z; nvcc 12.4 stops with an internal error on it)
// k_moe_x's arguments (FL): h two buffers of LEAP_T N words, all XNONE at first; mf: launches made, a word a block; zero: 0, which the compiler does not know
template <int TYG, int TYD, bool SH = true>
__global__ void __launch_bounds__(512) k_moe_y(const uint8_t* G, const uint8_t* U, const uint8_t* Dw, const int* sel, const float* wsel, const float* x, float* h, float* y,
                                               const int8_t* shq, const __half* shd, const float* shh, const float* gs, int gstride, int T, int inv, unsigned zero, unsigned* mf) {
    static_assert(TYG == T_Q4_K || TYG == T_Q5_K, "gate | up of Q4_K or Q5_K");
    static_assert(TYD == T_Q6_KX || TYD == T_Q5_K, "down of Q6_KX or Q5_K");
    constexpr bool G5 = TYG == T_Q5_K, D6 = TYD == T_Q6_KX;
    constexpr int NR = 8 * 256, NP = N / 2;                                                                  // a token's gate | up rows, its pairs of down rows
    constexpr int B = KSB<TYG>::B, RB = (N / 256) * B, QO = B - 128, DB = KSB<TYD>::B;                       // bytes: a superblock, a gate row, the low bits' place, a down row
    constexpr uint32_t EB = D6 ? (uint32_t) N * 210 : (uint32_t) N * DB;                                      // a down expert
    constexpr float XL = XP_48, XH = TYG == T_Q4_K ? XP_44 : XP_48;
    __shared__ __align__(16) float xs[32 * 68], ss[288];
    __shared__ float ws[8], gsh;
    __shared__ int ps[8], tk[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sb = lane >> 2, q = lane & 3;
    const int bk = blockIdx.x, j = (bk * inv) >> 16, t = bk - j * T, nb = (((int) gridDim.x + T - 1 - t) * inv) >> 16;   // block j of the token's nb
    Q4E_ST(0);
    // ---- the small loads, x, then the first unit of rows
    const uint8_t *gh = G + sb * B, *uh = U + sb * B;
    const int e8 = (int) m5_ld1<0>(sel + 8 * t + (tid & 7));
    const int4 v4 = m2_ld4<0>(x + (size_t) t * N + 4 * tid);
    const unsigned m0 = m5_ld1<0>(mf + bk);
    const uint32_t w1 = m5_ld1<0>(warp == 0 ? (const void*) (wsel + 8 * t + (tid & 7)) : (const void*) (gs + (size_t) t * gstride));
    const int4 u4 = m2_ld4<0>(shh + (size_t) t * 256 + 4 * (tid & 63));
    auto place = [&](int n, int e) { return (uint32_t) (uint16_t) (e * 256 + (n & 255)) * (uint32_t) RB; };   // of row n, of expert e
    int n = j + warp * nb;   // (below 16 nb: there is such a row)
    int4 W[2][2], HH[2][2];   // [row][unit]: low bits, high bits (gate, up; then down's two rows)
    uint4 hd[2];
    uint32_t at = place(n, __shfl_sync(0xffffffffu, e8, n >> 8));
    auto gu0 = [&](const uint8_t* p, const uint8_t* r, const uint8_t* ph, const uint8_t* rh, uint32_t f) {   // unit 0: p, r: the low bits of the two rows, ph, rh: their headers
        W[0][0] = m2_ld4<0>(m2_after(p, f, zero)), W[1][0] = m2_ld4<0>(m2_after(r, f, zero));
        if constexpr (G5) HH[0][0] = m2_ld4<16>(m2_after(ph, f, zero)), HH[1][0] = m2_ld4<16>(m2_after(rh, f, zero));
    };
    gu0(gh + at + QO + 32 * q, uh + at + QO + 32 * q, gh + at, uh + at, 0u);
    Q4E_ST(1);
#ifdef Q4E_STAMP
    if (v4.x == 0x12345678) xs[0] = 1.f;
    Q4E_ST(10);
#endif
    {
        const float s = tid & 8 ? XH : XL;   // a piece's values 0..31 meet low nibbles, 32..63 high ones
        *(float4*) (xs + 68 * (tid >> 4) + 4 * (tid & 15)) = make_float4(__int_as_float(v4.x) * s, __int_as_float(v4.y) * s, __int_as_float(v4.z) * s, __int_as_float(v4.w) * s);
        if (tid < 8) ps[tid] = e8, ws[tid] = __uint_as_float(w1);
        if (tid == 32) gsh = __uint_as_float(w1);
        if (tid == 0) tk[0] = 16, tk[1] = 16;
        if (SH && tid < 64)
            *(float4*) (ss + 4 * tid + 4 * (tid >> 3)) = make_float4(__int_as_float(u4.x) * XP_24, __int_as_float(u4.y) * XP_24, __int_as_float(u4.z) * XP_24, __int_as_float(u4.w) * XP_24);
    }
    Q4E_ST(11);
    float* const hn = h + (!(m0 & 1u) ? (size_t) LEAP_T * N : 0);
    __syncthreads();
    Q4E_ST(12);
    auto sums = [&](float lo, float hi) {   // the sums of 32 staged values each, in order (the mins'), times 2^24
        if (tid < 64) {
            const float* p = xs + 68 * (tid >> 1) + 32 * (tid & 1);
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 z = *(const float4*) (p + l);
                a += z.x;
                a += z.y;
                a += z.z;
                a += z.w;
            }
            xs[68 * (tid >> 1) + 64 + (tid & 1)] = a * (tid & 1 ? hi : lo);
        }
        __syncthreads();
    };
    sums(XP_24 / XL, XP_24 / XH);
    Q4E_ST(2);
    // ---- down's first pair, whose first unit goes out behind this warp's last gate | up row
    const uint8_t* const ex = Dw + (size_t) ((uint32_t) ps[sb] * EB);   // the lane's expert
    const uint8_t *pl = ex + (D6 ? 0 : 48) + 32 * q, *pv = ex + 192 + 4 * (q & 2), *pd = ex + (size_t) N * Q6X_SB;
    const uint8_t* const pb = ex + (D6 ? 128 + 16 * (q & 2) : 0);   // Q6_KX: the high bits; Q5_K: the header, the high bits behind it
    const int2* const qs = (const int2*) (shq + 8 * lane);
    const uint16_t* const ds = (const uint16_t*) shd + sb;
    int m = j + warp * nb;   // (below NP: 16 nb pairs at most, 16 x 56 < 1024)
    auto dplace = [&](int i) { return (uint32_t) (uint16_t) i * (uint32_t) (2 * DB); };
    // ---- gate | up: h[t][k][r] = silu(gate row r of pick k . x[t]) (up row r . x[t])
    const float* xq = xs + 68 * lane;
    const XpCut cut = xp_cut(q);
    {
        const float s0 = xq[64], s1 = xq[65];
        const int q2 = 2 * q;
        const bool up = lane >= 16;
#pragma unroll 1
        for (;;) {
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
            const int row = n;
            bool more = false;
            m2_each<2>([&](auto pp) {
                constexpr int P = decltype(pp)::value;
                uint32_t f;
                if constexpr (P == 0) {
                    f = m5_here(W[0][0].x | W[1][0].x | (G5 ? HH[0][0].x | HH[1][0].x : 0), zero);
                    const uint8_t *a = m2_after(gh + at, f, zero), *c = m2_after(uh + at, f, zero);
                    W[0][1] = m2_ld4<QO + 16>(a + 32 * q), W[1][1] = m2_ld4<QO + 16>(c + 32 * q);
                    if constexpr (G5) HH[0][1] = m2_ld4<32>(a), HH[1][1] = m2_ld4<32>(c);
                    const int4 e = m2_ld4<0>(a), g = m2_ld4<0>(c);
                    hd[0] = make_uint4(e.x, e.y, e.z, e.w), hd[1] = make_uint4(g.x, g.y, g.z, g.w);
                } else {
                    f = m5_here(W[0][1].x | W[1][1].x | (G5 ? HH[0][1].x | HH[1][1].x : 0) | (int) (hd[0].x | hd[1].x), zero);
                    n = j + m3_ticket(&tk[0], lane) * nb, more = n < NR;
                    at = place(n, ps[(n >> 8) & 7]);
                    const uint8_t *p = gh + at + QO + 32 * q, *r = uh + at + QO + 32 * q, *ph = gh + at, *rh = uh + at;
                    if (!more) p = pl + dplace(m), r = p + DB, ph = pb + dplace(m), rh = ph + DB;
                    gu0(p, r, ph, rh, f);   // (Q5_K's down: its high bits stand 16 bytes behind the header too)
                }
                const float* const xf = xq + (int) f + 16 * P;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xa = *(const float4*) (xf + 4 * i), xb = *(const float4*) (xf + 32 + 4 * i);
                    float4 l, u;
                    xp_dec<TYG, false>(my_of(W[0][P], i), G5 ? my_of(HH[0][P], i) : 0u, q2, l, u);
                    a0 = xp_mac(a0, l, xa), a1 = xp_mac(a1, u, xb);
                    xp_dec<TYG, false>(my_of(W[1][P], i), G5 ? my_of(HH[1][P], i) : 0u, q2, l, u);
                    b0 = xp_mac(b0, l, xa), b1 = xp_mac(b1, u, xb);
                }
            });
            const float ga = xp_end(hd[0], cut, a0, a1, s0, s1), ua = xp_end(hd[1], cut, b0, b1, s0, s1);
            // warp_sum's tree for both at once: lanes 0..15 end with the gate's sum, 16..31 with up's
            float v = up ? ua : ga;
            v += __shfl_xor_sync(0xffffffffu, up ? ga : ua, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float o = __shfl_xor_sync(0xffffffffu, v, 16), r = my_silu(v) * o;
            if (lane == 0) hn[(size_t) t * NR + row] = r;
#ifdef Q4E_STAMP
            if (row == j + warp * nb) Q4E_ST(3);
#endif
            if (!more) break;
        }
    }
    Q4E_ST(4);
    // ---- down: y[t][r] = sum over the picks k of wsel[t][k] (row r of pick k . h[t][k]), plus sigmoid(gs) (the shared expert's row r . shh[t]). Pair m: rows 2 m and 2 m + 1
    int2 sw[2];
    uint32_t sd[2] = {0u, 0u}, dd = 0u;
    uint2 sv[2];
    auto d0 = [&](bool low, int i, uint32_t f) {   // unit 0 of pair i (low: its low bits too)
        const uint32_t o = dplace(i);
        const uint8_t *p = m2_after(pl + o, f, zero), *b = m2_after(pb + o, f, zero);
        if (low) W[0][0] = m2_ld4<0>(p), W[1][0] = m2_ld4<DB>(p);
        if (low || !G5 || D6) HH[0][0] = m2_ld4<(D6 ? 0 : 16)>(b), HH[1][0] = m2_ld4<(D6 ? 0 : 16) + DB>(b);
        if constexpr (SH) {
            const int2* const s = m2_after(qs + 64 * i, f, zero);
            const uint16_t* const d = m2_after(ds + 16 * i, f, zero);
            const uint2 a = m2_ld2<0>(s), c = m2_ld2<256>(s);
            sw[0] = make_int2((int) a.x, (int) a.y), sw[1] = make_int2((int) c.x, (int) c.y);
            sd[0] = my_ld2b(d, 0), sd[1] = my_ld2b(d + 8, 0);
        }
    };
    d0(false, m, 0u);
    Q4E_ST(5);
    {   // the other buffer for the next launch; then h
        const int e = bk * 512 + tid;   // (at least LEAP_T N / 512 = 32 blocks)
        if (e < LEAP_T * N) ((unsigned*) h)[(m0 & 1u ? (size_t) LEAP_T * N : 0) + e] = XNONE;
        if (tid == 0) mf[bk] = m0 + 1u;
    }
    uint4 hv;
    const uint4* const hp = (const uint4*) (hn + (size_t) t * N + 4 * tid);
#pragma unroll 1
    for (unsigned c = 0;; ++c) {
        hv = m2_cv(hp);
        if (__all_sync(0xffffffffu, come(hv))) break;
        if (c == FLOW_TRIES) __trap();
        m2_pause(100u);
    }
    Q4E_ST(6);
    __syncthreads();   // (everybody is through with x)
    {   // h staged as stage68 does (Q6_K in its own order)
        const int i = 4 * tid;
        int piece, half;   // the piece (a lane's), its half: 0 for the low nibbles, 1 for the high ones
        if constexpr (D6) piece = 4 * (i >> 8) + 2 * ((i >> 7) & 1) + ((i >> 5) & 1), half = (i >> 6) & 1;
        else piece = i >> 6, half = (i >> 5) & 1;
        const float4 v = as_f4(hv);
        *(float4*) (xs + 68 * piece + 32 * half + (i & 31)) = make_float4(v.x * XP_48, v.y * XP_48, v.z * XP_48, v.w * XP_48);
    }
    __syncthreads();
    if constexpr (!D6) sums(XP_24 / XP_48, XP_24 / XP_48);
    const float s0 = D6 ? 0.f : xq[64], s1 = D6 ? 0.f : xq[65], wk = ws[sb], g = SH ? sigm(gsh) : 0.f;
    const float* const sp = ss + 8 * lane + 4 * sb;
    const int q2 = D6 ? 2 * (q & 1) : 2 * q;
    const bool odd = lane >= 16, sh8 = (lane & 8) != 0;   // odd: the half of the warp that ends with row 2 m + 1
    Q4E_ST(7);
#pragma unroll 1
    for (;;) {
        float a[2][4], v[2], s[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) a[r][0] = 0.f, a[r][1] = 0.f, a[r][2] = 0.f, a[r][3] = 0.f, s[r] = 0.f;
        const int pair = m;
        bool more = false;
        m2_each<2>([&](auto pp) {
            constexpr int P = decltype(pp)::value;
            uint32_t f;
            if constexpr (P == 0) {
                f = m5_here(W[0][0].x | W[1][0].x | HH[0][0].x | HH[1][0].x | (SH ? sw[0].x | sw[1].x | (int) (sd[0] | sd[1]) : 0), zero);
                const uint32_t o = dplace(m);
                const uint8_t *p = m2_after(pl + o, f, zero), *b = m2_after(pb + o, f, zero);
                W[0][1] = m2_ld4<16>(p), W[1][1] = m2_ld4<16 + DB>(p), HH[0][1] = m2_ld4<(D6 ? 16 : 32)>(b), HH[1][1] = m2_ld4<(D6 ? 16 : 32) + DB>(b);
                if constexpr (D6) {
                    const uint8_t* const c = m2_after(pv + o, f, zero);
                    sv[0] = m2_ld2<0>(c), sv[1] = m2_ld2<DB>(c);
                    dd = m5_ld1<0>(m2_after(pd + 4 * m, f, zero));   // both rows' d
                } else {
                    const int4 e = m2_ld4<0>(b), c = m2_ld4<DB>(b);
                    hd[0] = make_uint4(e.x, e.y, e.z, e.w), hd[1] = make_uint4(c.x, c.y, c.z, c.w);
                }
                if constexpr (SH) {   // the lane's 8 int8 of the shared expert's rows
                    const float4 x0 = *(const float4*) (sp + (int) f), x1 = *(const float4*) (sp + (int) f + 4);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint32_t e = (uint32_t) sw[r].x ^ 0x80808080u, c = (uint32_t) sw[r].y ^ 0x80808080u;
                        const float2 e0 = xp_h2b(e & 0x00FF00FFu, 0x80808080u), e1 = xp_h2b((e >> 8) & 0x00FF00FFu, 0x80808080u);
                        const float2 f0 = xp_h2b(c & 0x00FF00FFu, 0x80808080u), f1 = xp_h2b((c >> 8) & 0x00FF00FFu, 0x80808080u);
                        float z = xp_mac(0.f, make_float4(e0.x, e1.x, e0.y, e1.y), x0);
                        z = xp_mac(z, make_float4(f0.x, f1.x, f0.y, f1.y), x1);
                        s[r] = fmaf(xp_h2(sd[r]).x, z, 0.f);
                    }
                }
            } else {
                f = m5_here(W[0][1].x | W[1][1].x | HH[0][1].x | HH[1][1].x | (int) (D6 ? sv[0].x | sv[1].x | dd : hd[0].x | hd[1].x), zero);
                m = j + m3_ticket(&tk[1], lane) * nb, more = m < NP;
                d0(true, more ? m : 0, f);
            }
            const float* const xf = xq + (int) f + 16 * P;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xa = *(const float4*) (xf + 4 * i), xb = *(const float4*) (xf + 32 + 4 * i);
                constexpr int z = D6 ? P : 0;   // Q6_K: 16 values a scale
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float4 l, u;
                    xp_dec<TYD, false>(my_of(W[r][P], i), my_of(HH[r][P], i), q2, l, u);
                    a[r][z] = xp_mac(a[r][z], l, xa);
                    a[r][2 + z] = xp_mac(a[r][2 + z], u, xb);
                }
            }
        });
        float2 d2 = make_float2(0.f, 0.f);
        if constexpr (D6) d2 = xp_h2(dd);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (D6) {   // (moe_down_run's)
                const uint32_t e = __byte_perm(sv[r].x, sv[r].y, cut.pk) ^ 0x80808080u;
                const float2 p = xp_h2b(e & 0x00FF00FFu, 0x80808080u), c = xp_h2b((e >> 8) & 0x00FF00FFu, 0x80808080u);   // (c0, c2), (c1, c3)
                const float f = fmaf(c.y, a[r][3], fmaf(p.y, a[r][2], fmaf(p.x, a[r][0], __fmul_rn(c.x, a[r][1]))));
                v[r] = __fmul_rn(wk, __fmul_rn(r ? d2.y : d2.x, f));
            } else {
                v[r] = __fmul_rn(wk, xp_end(hd[r], cut, a[r][0], a[r][2], s0, s1));
            }
        }
        // warp_sum's tree for all at once: lanes 0..7 end with row 2 m's experts, 8..15 with its shared expert, 16..23 and 24..31 with row 2 m + 1's
        float p = odd ? v[1] : v[0];
        p += __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 16);
        if constexpr (SH) {
            float e = odd ? s[1] : s[0];
            e += __shfl_xor_sync(0xffffffffu, odd ? s[0] : s[1], 16);
            const float give = sh8 ? p : e;
            p = sh8 ? e : p;
            p += __shfl_xor_sync(0xffffffffu, give, 8);
        } else {
            p += __shfl_xor_sync(0xffffffffu, p, 8);
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        float r = 0.f + p;
        if constexpr (SH) r = fmaf(g, __shfl_xor_sync(0xffffffffu, p, 8), r);
        if ((lane & 15) == 0) y[(size_t) t * N + 2 * pair + (lane >> 4)] = r;
#ifdef Q4E_STAMP
        if (pair == j + warp * nb) Q4E_ST(8);
#endif
        if (!more) break;
    }
    Q4E_ST(9);
    Q4E_ST_SYNC();
}
#endif
}  // namespace q4e
