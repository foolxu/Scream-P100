// mg_xq.cuh (30 Dec 2026): the windows' exchange with half of the bytes and one wait less. A card's partials of a token (6,656 floats) cross to the other card as 832 words of
// 16 bytes, eight values each: 15-bit integers under a common power of two. BOTH cards add the rounded values, their own too, so both hold the same residual bit for bit. The
// rounding (about 4e-5 of a value) is far below that of the f16 products behind it (2e-3), and nothing here depends on the window's size.
// A thread has one word and, with it, one unit of the next product's vector (lr_store), so nothing is transposed on the way.
#pragma once
#include "mg_lr.cuh"

namespace mg {

constexpr int XQN = N / 8;   // words a token
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float ex2a(float x) {   // 2^x, a few units in the last place; -inf: 0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcpa(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rsqa(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float two(int e) { return __int_as_float((127 + e) << 23); }   // 2^e, -126 <= e <= 127
// the power of two S that brings a largest value mx to 2^13 .. 2^14 (0 stays 0)
__device__ __forceinline__ int lr_exp(float mx) { return mx > 1e-30f ? 14 - ((__float_as_int(mx) >> 23) - 126) : 0; }
__device__ __forceinline__ float sigma(float x) { return rcpa(1.f + ex2a(-LOG2E * x)); }
__device__ __forceinline__ void st128(uint4* p, uint4 v) { asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); }
__device__ __forceinline__ uint4 ldv128(const uint4* p) {
    uint4 r;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// Every 32 bits hold two values and two bits of the exponent that are never both set, so no part of a word can look like XNIL. 81 exponents: the largest of the eight values in
// 2^-57 .. 2^24 (smaller ones: rounded at 2^-70)
__device__ __forceinline__ uint4 xq_pack(float (&v)[8]) {   // v becomes what the other card will read
    float m = fabsf(v[0]);
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    const int e = min(max((int) (__float_as_uint(m) >> 23) - 70, 0), 80);                 // m < 2^(e - 56)
    const float s = __uint_as_float((uint32_t) (127 + 14 + 56 - e) << 23), r = __uint_as_float((uint32_t) (127 - 14 - 56 + e) << 23);
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float t = fminf(v[i] * s, 16383.f) + 12582912.f;                             // the integer in the low bits
        q[i] = __float_as_uint(t) & 0x7FFFu;
        v[i] = (t - 12582912.f) * r;
    }
    const uint32_t d3 = (uint32_t) (e * 19) >> 9, r3 = (uint32_t) e - 27 * d3, d2 = (r3 * 57) >> 9, r2 = r3 - 9 * d2, d1 = (r2 * 11) >> 5, d0 = r2 - 3 * d1;
    return make_uint4(q[0] | (q[1] << 15) | (d0 << 30), q[2] | (q[3] << 15) | (d1 << 30), q[4] | (q[5] << 15) | (d2 << 30), q[6] | (q[7] << 15) | (d3 << 30));
}
__device__ __forceinline__ void xq_unpack(uint4 w, float (&v)[8]) {
    const int e = (int) ((w.x >> 30) + 3 * (w.y >> 30) + 9 * (w.z >> 30) + 27 * (w.w >> 30));
    const float r = __uint_as_float((uint32_t) (127 - 14 - 56 + e) << 23);
    const uint32_t a[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = (float) ((int) (a[i] << 17) >> 17) * r, v[2 * i + 1] = (float) ((int) (a[i] << 2) >> 17) * r;
}
__device__ __forceinline__ uint4 xq_wait(const uint4* p, unsigned k) {
    uint4 w = ldv128(p);
    if (w.x != XNIL && w.y != XNIL && w.z != XNIL && w.w != XNIL) return w;
    const long long t0 = clock64();
    do {
        w = ldv128(p);
        if (clock64() - t0 > 30000000000LL) {
            printf("mg: window exchange %u waits too long\n", k);
            __trap();
        }
    } while (w.x == XNIL || w.y == XNIL || w.z == XNIL || w.w == XNIL);
    return w;
}
// the block's four sums, for every thread, one barrier; red: one float4 a warp
__device__ __forceinline__ float4 block_sum4(float4 a, float4* red) {
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1)
        a.x += __shfl_xor_sync(0xffffffffu, a.x, o), a.y += __shfl_xor_sync(0xffffffffu, a.y, o), a.z += __shfl_xor_sync(0xffffffffu, a.z, o), a.w += __shfl_xor_sync(0xffffffffu, a.w, o);
    if (lane == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = lane < nw ? red[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int o = 16; o; o >>= 1)
        a.x += __shfl_xor_sync(0xffffffffu, a.x, o), a.y += __shfl_xor_sync(0xffffffffu, a.y, o), a.z += __shfl_xor_sync(0xffffffffu, a.z, o), a.w += __shfl_xor_sync(0xffffffffu, a.w, o);
    return a;
}
__device__ __forceinline__ float block_max1(float a, float* red) {
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if (lane == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = lane < nw ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}
// eight values (columns 64 (u / 8) + 4 (u % 8) .. + 3 and those 32 further on) of token t's vector to P; column part k has its own scale, from its largest value mx (k_lrprep's layout)
__device__ __forceinline__ void lr_part(LrX P, int t, int nb, int k, int u, bool on, const float (&a)[8], float mx) {
    const int S = lr_exp(mx);
    const float sc = two(S), sn = two(S - 24);
    float sl = a[0] + a[1] + a[2] + a[3], sh = a[4] + a[5] + a[6] + a[7];
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) sl += __shfl_xor_sync(0xffffffffu, sl, o), sh += __shfl_xor_sync(0xffffffffu, sh, o);
    if (threadIdx.x == 0) P.un[k * WMAXB + t] = two(24 - S);
    if (!on) return;
    if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl * sn, sh * sn);
    P.xh[(size_t) t * nb * 32 + u] = make_uint4(pk_h2(a[0] * sc, a[2] * sc), pk_h2(a[1] * sc, a[3] * sc), pk_h2(a[4] * sc, a[6] * sc), pk_h2(a[5] * sc, a[7] * sc));
}
struct F8 { float4 lo, hi; };
__device__ __forceinline__ F8 f8ld(const float* p, int base) { return F8{__ldg((const float4*) (p + base)), __ldg((const float4*) (p + base + 32))}; }
__device__ __forceinline__ void f8_to(const F8& a, float (&v)[8]) { v[0] = a.lo.x, v[1] = a.lo.y, v[2] = a.lo.z, v[3] = a.lo.w, v[4] = a.hi.x, v[5] = a.hi.y, v[6] = a.hi.z, v[7] = a.hi.w; }
// k_joinp's work: s = the two cards' partials (NSEG column parts ss floats apart), x += rms(s, EPS_POST) pw, the next product's vector rms(x) wn into P. inbox: [XSLOTS][WMAXB][XQN].
// Grid (tokens, LWP): a block has the columns of one column part of the next product, whose scale is then this block's own largest value. (An SM reads 14 bytes a clock: with one block
// a token the 186 KB of its rows took longer than PCIe.) The norm of the new residual comes from sums made along with the first one (the squares multiplied out), so a token's
// blocks meet once: meet: [2][WMAXB][LWP], XNIL = not there yet; exchange n uses [n % 2] and clears the other half for the next one
constexpr int XQT = ((NBN + LWP - 1) / LWP) * 32;   // threads: the widest part's words
template <int NSEG>
__global__ void __launch_bounds__(XQT) k_joinq(const float* __restrict__ part, size_t ss, uint4* __restrict__ send, uint4* __restrict__ recv, unsigned k, float* __restrict__ x,
                                               const float* __restrict__ pw, const float* __restrict__ wn, LrX P, uint4* __restrict__ meet, unsigned n) {
    __shared__ __align__(16) float4 red[XQT / 32];
    __shared__ float redm[XQT / 32];
    const int t = blockIdx.x, kp = blockIdx.y, tid = threadIdx.x, u0 = lw_b(NBN, kp) * 32, nu = lw_b(NBN, kp + 1) * 32 - u0;
    const bool on = tid < nu;
    const int u = u0 + (on ? tid : 0), base = 64 * (u >> 3) + 4 * (u & 7);
    const size_t row = (size_t) t * N, slot = (size_t) (k % XSLOTS) * WMAXB * XQN + (size_t) t * XQN + u;
    const uint4 nil = make_uint4(XNIL, XNIL, XNIL, XNIL);
    F8 p[NSEG];
#pragma unroll
    for (int s = 0; s < NSEG; ++s) p[s] = f8ld(part + (size_t) s * ss + row, base);
    const F8 x0 = F8{*(const float4*) (x + row + base), *(const float4*) (x + row + base + 32)}, pp = f8ld(pw, base), ww = f8ld(wn, base);
#pragma unroll
    for (int s = 1; s < NSEG; ++s) p[0].lo = f4add(p[0].lo, p[s].lo), p[0].hi = f4add(p[0].hi, p[s].hi);
    float v[8], o[8], xx[8], pq[8], wq[8];
    f8_to(p[0], v), f8_to(x0, xx), f8_to(pp, pq), f8_to(ww, wq);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t == 0 && tid < WMAXB) st128(meet + (((n + 1) & 1) * WMAXB + tid) * LWP + kp, nil);
    if (on) {
        st128(send + slot, xq_pack(v));
        xq_unpack(xq_wait(recv + slot, k), o);
        st128(recv + slot, nil);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = v[i] + o[i];
            a.x = fmaf(s, s, a.x);
            v[i] = s * pq[i];
            a.y = fmaf(xx[i], v[i], a.y);
            a.z = fmaf(v[i], v[i], a.z);
            a.w = fmaf(xx[i], xx[i], a.w);
        }
    }
    a = block_sum4(a, red);
    uint4* const mt = meet + ((n & 1) * WMAXB + t) * LWP;
    if (tid == 0) st128(mt + kp, make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w)));
    float4 b[LWP];
#pragma unroll
    for (int i = 0; i < LWP; ++i) {
        const uint4 w = xq_wait(mt + i, k);
        b[i] = make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
    }
    a = b[0];
#pragma unroll
    for (int i = 1; i < LWP; ++i) a = f4add(a, b[i]);
    const float sc = rsqrtf(a.x / N + EPS_POST), sq = fmaf(sc, fmaf(sc, a.z, 2.f * a.y), a.w), sc2 = rsqrtf(sq / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xx[i] = fmaf(v[i], sc, xx[i]);
        v[i] = xx[i] * sc2 * wq[i];
        mx = fmaxf(mx, fabsf(v[i]));
    }
    if (on) {
        *(float4*) (x + row + base) = make_float4(xx[0], xx[1], xx[2], xx[3]);
        *(float4*) (x + row + base + 32) = make_float4(xx[4], xx[5], xx[6], xx[7]);
    }
    lr_part(P, t, NBN, kp, u, on, v, block_max1(on ? mx : 0.f, redm));
}

}  // namespace mg
