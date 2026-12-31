// hy41_step.cuh (24 Dec 2026): a window between two sublayers in one kernel: the cards' join, the streams' eight mixes and their reading for the next
// sublayer (after engine-ds4's k_hc_step; here with one meeting of a token's blocks instead of three). A token is SPB blocks of 256 positions. With
// a = full * w and R' = R + s post a, everything that needs all positions follows from 32 sums over them: fn_j . R and fn_j . (post a) (8 + 8), the
// streams' products R_p . R_q (10) and R_p . a (4), a . a and full . full. They go through words of the card's memory that carry their own "ready"
// (tag << 32 | a float) and are added in the same order everywhere. A token's blocks have to be on the card together: handed out token by token.
#pragma once
#include "hy41_kern.cuh"
constexpr int SPB = N / 256, SPW = 40;
// words that say themselves whether their value has come (hy41_chain.cuh, hy41_turn.cuh): a buffer somebody waits for holds NONE at rest
constexpr unsigned NONE = 0x7fc0deadu;   // (a NaN no product gives)
// a load that asks again every time (ptxas has taken __ldcv's ld.global.cv out of a waiting loop that stores nothing)
__device__ __forceinline__ float ask(const float* p) { float v; asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
__device__ __forceinline__ float4 ask(const float4* p) { float4 v; asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ bool come(float v) { return __float_as_uint(v) != NONE; }
__device__ __forceinline__ bool come(const float4& v) { return come(v.x) && come(v.y) && come(v.z) && come(v.w); }
#ifdef HY41_WHO
#define too_long(t0) who(t0, __LINE__, 0)
#else
__device__ __forceinline__ void too_long(long long t0) { if (clock64() - t0 > 60000000000LL) __trap(); breathe(); }   // between two looks (the host or the other card may end this wait: by the clock, about 45 s)
#endif
// P sums (a power of two) over a warp in P - 1 + log2(32 / P) shuffles: lane l ends with sum l / (32 / P)
// (a template that calls itself: with a loop over the stages the compiler keeps m in local memory)
template <int P, int O = 16> __device__ __forceinline__ float sums_to_lanes(float* m) {
    constexpr int n = P / 2;
    if constexpr (n > 0) {
        const bool up = threadIdx.x & O;
#pragma unroll
        for (int j = 0; j < n; ++j) m[j] = (up ? m[j + n] : m[j]) + __shfl_xor_sync(0xffffffffu, up ? m[j] : m[j + n], O);
    } else m[0] += __shfl_xor_sync(0xffffffffu, m[0], O);
    if constexpr (O > 1) return sums_to_lanes<(n > 0 ? n : 1), O / 2>(m);
    else return m[0];
}
__device__ __forceinline__ float g_wait(volatile unsigned long long* o, unsigned tag) {   // (whole warps)
    unsigned long long w = *o;
    for (const long long t0 = clock64(); !all_here((unsigned) (w >> 32) == tag); w = *o) too_long(t0);
    return __uint_as_float((unsigned) w);
}
// Block b of token t. post: the sublayer's before it is read, the next one's after; g: TW * SPB * SPW words. gx: the streams as
// the sublayer after the next one would read them now (by h2 and the norm weights gw; 0: no), for a guess at what it will pick
struct StepA {
    float* part;           // this card's sums of the sublayer; cv: NONE until they have come, and NONE again behind this block's reading
    const float* add;      // (0: none) added to them
    Xch X;
    unsigned k;
    const float* w;
    float *R, *post;
    HcW h;
    const float* nw;
    float* xn;
    HcW h2;
    const float* gw;
    float* gx;
    volatile unsigned long long* g;
    unsigned tag;
    float* dump;
};
struct StepS { float red[8][32], fin[32], pre[HC], pst[HC], red2[8][8], fin2[8], pre2[HC]; };   // a block's shared memory
__device__ __forceinline__ void step_run(const StepA& A, const int t, const int b, const bool cv, StepS& S) {
    float (&red)[8][32] = S.red, (&fin)[32] = S.fin, (&pre)[HC] = S.pre, (&pst)[HC] = S.pst, (&red2)[8][8] = S.red2, (&fin2)[8] = S.fin2, (&pre2)[HC] = S.pre2;
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, i = b * 256 + th;
    const unsigned k = A.k, tag = A.tag;
    const HcW h = A.h, h2 = A.h2;
    const float *w = A.w, *nw = A.nw, *gw = A.gw;
    float *post = A.post, *xn = A.xn, *gx = A.gx, *dump = A.dump;
    volatile unsigned long long* g = A.g;
    const size_t at = (size_t) (k % XR) * XS + (size_t) t * N, q0 = (size_t) t * N + i;
    const float ad = A.add ? A.add[q0] : 0.f;
    float f = cv ? ask(A.part + q0) : A.part[q0];
    const bool here = !cv || all_here(come(f));
    if (here) f += ad, A.X.send[at + i] = ((unsigned long long) k << 32) | __float_as_uint(f);
    float* r = A.R + (size_t) t * DR + i;
    float v[HC], p[HC], m[32], m2[8];
#pragma unroll
    for (int c = 0; c < HC; ++c) v[c] = r[c * N], p[c] = post[t * HC + c];
#pragma unroll
    for (int j = 0; j < 2 * HC; ++j) {
        float d = 0.f, e = 0.f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float a = __ldg(h.fn + (size_t) j * DR + c * N + i);
            d = fmaf(a, v[c], d), e = fmaf(a, p[c], e);
        }
        m[j] = d, m[8 + j] = e;
    }
    if (gx)
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            float d = 0.f, e = 0.f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float a = __ldg(h2.fn + (size_t) j * DR + c * N + i);
                d = fmaf(a, v[c], d), e = fmaf(a, p[c], e);
            }
            m2[j] = d, m2[HC + j] = e;
        }
#pragma unroll
    for (int c = 0; c < HC; ++c) m[16 + c] = v[c] * v[c];
    m[20] = v[0] * v[1], m[21] = v[0] * v[2], m[22] = v[0] * v[3], m[23] = v[1] * v[2], m[24] = v[1] * v[3], m[25] = v[2] * v[3];
    if (!here) {   // (everything that does not need it is done)
        for (const long long t0 = clock64(); !all_here(come(f)); f = ask(A.part + q0)) too_long(t0);
        f += ad, A.X.send[at + i] = ((unsigned long long) k << 32) | __float_as_uint(f);
    }
    if (cv) A.part[q0] = __uint_as_float(NONE);
    f += x_wait<true>(A.X.recv + at, i, k);   // (a sum of two: the same bits on both cards)
    const float a = f * w[i];
#pragma unroll
    for (int j = 0; j < 2 * HC; ++j) m[8 + j] *= a;
#pragma unroll
    for (int c = 0; c < HC; ++c) m[26 + c] = v[c] * a;
    m[30] = a * a, m[31] = f * f;
    // 32 sums over a warp in 31 shuffles: lane l ends with sum l
    red[wp][lane] = sums_to_lanes<32>(m);
    if (gx) {
#pragma unroll
        for (int j = 0; j < HC; ++j) m2[HC + j] *= a;
        const float s = sums_to_lanes<8>(m2);
        if ((lane & 3) == 0) red2[wp][lane >> 2] = s;
    }
    __syncthreads();
    volatile unsigned long long* gt = g + t * SPB * SPW;
    if (wp == 0) {
        float s = red[0][lane];
#pragma unroll
        for (int j = 1; j < 8; ++j) s += red[j][lane];
        gt[b * SPW + lane] = (unsigned long long) tag << 32 | __float_as_uint(s);
    } else if (gx && wp == 1 && lane < 8) {
        float s = red2[0][lane];
#pragma unroll
        for (int j = 1; j < 8; ++j) s += red2[j][lane];
        gt[b * SPW + 32 + lane] = (unsigned long long) tag << 32 | __float_as_uint(s);
    }
    __syncthreads();
    if (wp < SPB / 2) red[wp][lane] = g_wait(gt + 2 * wp * SPW + lane, tag) + g_wait(gt + (2 * wp + 1) * SPW + lane, tag);
    else if (gx) {   // 64 threads, 12 blocks of 8 sums
        static_assert(SPB == 12, "k_step's second sums");
        const int o = (th >> 3) & 7, j = th & 7;
        float s = g_wait(gt + o * SPW + 32 + j, tag);
        if (o + 8 < SPB) s += g_wait(gt + (o + 8) * SPW + 32 + j, tag);
        red2[o][j] = s;
    }
    __syncthreads();
    if (wp == 0) {
        float s = red[0][lane];
#pragma unroll
        for (int j = 1; j < SPB / 2; ++j) s += red[j][lane];
        fin[lane] = s;
    } else if (gx && wp == 1 && lane < 8) {
        float s = red2[0][lane];
#pragma unroll
        for (int j = 1; j < 8; ++j) s += red2[j][lane];
        fin2[lane] = s;
    }
    __syncthreads();
    const float s = rsqrtf(fin[31] / N + EPS), ss = s * s * fin[30];
    float G[10];   // the products of the streams behind the join, in the sums' order
#pragma unroll
    for (int c = 0; c < HC; ++c) G[c] = fmaf(p[c] * p[c], ss, fmaf(2.f * s * p[c], fin[26 + c], fin[16 + c]));
    auto cross = [&](int o, int c, int d) { G[o] = fmaf(p[c] * p[d], ss, fmaf(s, p[c] * fin[26 + d] + p[d] * fin[26 + c], fin[16 + o])); };
    cross(4, 0, 1), cross(5, 0, 2), cross(6, 0, 3), cross(7, 1, 2), cross(8, 1, 3), cross(9, 2, 3);
    if (th < 2 * HC) {
        const float kr = rsqrtf((G[0] + G[1] + G[2] + G[3]) / DR + EPS), mj = fmaf(s, fin[8 + th], fin[th]) * kr;
        if (th < HC) pre[th] = sigm(mj * h.scale[0] + h.base[th]) + HC_EPS;
        else pst[th - HC] = sigm(mj * h.scale[1] + h.base[th]) * HC_MAG + HC_EPS;
        if (gx && th < HC) pre2[th] = sigm(fmaf(s, fin2[HC + th], fin2[th]) * kr * h2.scale[0] + h2.base[th]) + HC_EPS;
    }
    __syncthreads();
    const float a0 = pre[0], a1 = pre[1], a2 = pre[2], a3 = pre[3];
    auto norm2 = [&](float a, float b, float c, float d) { return a * a * G[0] + b * b * G[1] + c * c * G[2] + d * d * G[3] + 2.f * (a * (b * G[4] + c * G[5] + d * G[6]) + b * (c * G[7] + d * G[8]) + c * d * G[9]); };
    const float sx = norm2(a0, a1, a2, a3);
    const float kk = rsqrtf(fmaxf(sx, 0.f) / N + EPS), u = a * s;
    if (dump) dump[q0] = u;
#pragma unroll
    for (int c = 0; c < HC; ++c) v[c] = fmaf(p[c], u, v[c]), r[c * N] = v[c];
    xn[q0] = (a0 * v[0] + a1 * v[1] + a2 * v[2] + a3 * v[3]) * kk * nw[i];
    if (gx) {
        const float b0 = pre2[0], b1 = pre2[1], b2 = pre2[2], b3 = pre2[3];
        gx[q0] = (b0 * v[0] + b1 * v[1] + b2 * v[2] + b3 * v[3]) * rsqrtf(fmaxf(norm2(b0, b1, b2, b3), 0.f) / N + EPS) * gw[i];
    }
    if (b == 0 && th < HC) post[t * HC + th] = pst[th];
}
__global__ void __launch_bounds__(256) k_step(const StepA A) { __shared__ StepS S; step_run(A, blockIdx.y, blockIdx.x, false, S); }   // grid (SPB, T)
