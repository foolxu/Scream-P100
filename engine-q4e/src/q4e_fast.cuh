// q4e_fast.cuh: q4e's faster decode kernels (4 Dec 2026). The vector a block multiplies sits in shared memory (each block
// reads it once, not each warp), the weights come in 16-byte loads. K-quant vectors are kept with one pad float after every
// 64 (chunk c at 65 c), so the 32 lanes of a warp (8 superblocks x 4 quarters) read 32 different banks. Q6_K superblocks are
// padded to 224 bytes at the load (16-byte aligned). Every sum is still f32, in the same order as the first kernels within a
// lane; only the order of the lanes' partial sums can differ.
#pragma once
#include "q4e_kern.cuh"

namespace q4e {

constexpr int Q6K_SB = 224;   // a Q6_K superblock as stored here: ql 128 | qh 64 | scales 16 | d 2 | pad 14

template <int TY>
struct KSB;
template <> struct KSB<T_Q4_K> { static constexpr int B = 144; };
template <> struct KSB<T_Q5_K> { static constexpr int B = 176; };
template <> struct KSB<T_Q6_K> { static constexpr int B = Q6K_SB; };
// Q6_KX (12 Dec, UD-Q5_K_XL's experts: ~0.4 GB a card): the experts' Q6_K without the pad. gate|up: a row's N / 256 superblocks of
// 208 bytes (ql | qh | scales) then their d (1680 bytes a row, the file's own size); down (one superblock a row): an expert's N rows
// of 208 bytes, then their N d (N x 210 an expert)
constexpr int Q6X_SB = 208;
template <> struct KSB<T_Q6_KX> { static constexpr int B = Q6X_SB; };
template <> struct KSB<T_IQ3_S> { static constexpr int B = IQ3S_SB; };
template <> struct KSB<T_IQ4_XS> { static constexpr int B = IQ4XS_SB; };

// Q6_KX's d: gate|up (b: the superblock's bytes, sb: its index in the row), down (e: the expert's first byte, r: the row)
__device__ __forceinline__ const uint8_t* q6x_dgu(const uint8_t* b, int sb) { return b + (N / 256) * Q6X_SB - (Q6X_SB - 2) * sb; }
__device__ __forceinline__ const uint8_t* q6x_ddn(const uint8_t* e, int r) { return e + (size_t) N * Q6X_SB + 2 * r; }

__device__ __forceinline__ int byte_of(const uint32_t* w, int l) { return (w[l >> 2] >> (8 * (l & 3))) & 0xFF; }

// x (n floats, n a multiple of 4) -> shared xs with a pad after every 64; float4 loads, all of a thread's issued at once
__device__ __forceinline__ void stage_padded(const float* __restrict__ x, float* xs, int n) {
    const float4* x4 = (const float4*) x;
    if (n == N && blockDim.x == 256) {   // the common case: 2 float4 a thread
        float4 v[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) v[u] = __ldg(x4 + threadIdx.x + 256 * u);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i = 4 * (threadIdx.x + 256 * u), o = i + (i >> 6);
            xs[o] = v[u].x, xs[o + 1] = v[u].y, xs[o + 2] = v[u].z, xs[o + 3] = v[u].w;
        }
        return;
    }
    for (int j = threadIdx.x; j < n / 4; j += blockDim.x) {
        const float4 v = __ldg(x4 + j);
        const int i = 4 * j, o = i + (i >> 6);
        xs[o] = v.x, xs[o + 1] = v.y, xs[o + 2] = v.z, xs[o + 3] = v.w;
    }
}

// quarter q of a K-quant superblock b; xc: the superblock's 4 padded chunks (xc + 65 c)
template <int TY>
__device__ __forceinline__ float dotq2(const uint8_t* __restrict__ b, int q, const float* xc, const uint8_t* dq = nullptr) {
    if constexpr (TY == T_IQ3_S || TY == T_IQ4_XS) {   // quarter q's 64 values in order: its padded chunk xc + 65 q (not 16-byte aligned)
        return iq_dot64<TY, true>(b, q, xc + 65 * q);
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        const uint4 hd = __ldg((const uint4*) b);
        const uint8_t* hb = (const uint8_t*) &hd;
        int sc0, m0, sc1, m1;
        k_scale_min(2 * q, hb + 4, sc0, m0);
        k_scale_min(2 * q + 1, hb + 4, sc1, m1);
        __half_raw r0, r1;
        r0.x = (unsigned short) (hd.x & 0xFFFF);
        r1.x = (unsigned short) (hd.x >> 16);
        const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
        const uint8_t* qs = b + (TY == T_Q4_K ? 16 : 48) + 32 * q;
        uint32_t w[8];
        *(uint4*) &w[0] = __ldg((const uint4*) qs);
        *(uint4*) &w[4] = __ldg((const uint4*) (qs + 16));
        uint32_t hh[8];
        if constexpr (TY == T_Q5_K) {
            *(uint4*) &hh[0] = __ldg((const uint4*) (b + 16));
            *(uint4*) &hh[4] = __ldg((const uint4*) (b + 32));
        }
        const float* x0 = xc + 65 * q;
        float a0 = 0.f, a1 = 0.f, s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t lo = w[wi] & 0x0F0F0F0Fu, hi = (w[wi] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                lo |= ((hh[wi] >> (2 * q)) & 0x01010101u) << 4;
                hi |= ((hh[wi] >> (2 * q + 1)) & 0x01010101u) << 4;
            }
            const float4 fl = u8x4(lo, 0.f), fh = u8x4(hi, 0.f);
            const float lv[4] = {fl.x, fl.y, fl.z, fl.w}, hv[4] = {fh.x, fh.y, fh.z, fh.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int l = 4 * wi + j;
                const float xa = x0[l], xb = x0[32 + l];
                a0 += lv[j] * xa;
                a1 += hv[j] * xb;
                s0 += xa;
                s1 += xb;
            }
        }
        return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
    } else {   // Q6_K, padded
        const int n = q >> 1, o = q & 1;
        uint32_t wl[8], wh[8];
        *(uint4*) &wl[0] = __ldg((const uint4*) (b + 64 * n + 32 * o));
        *(uint4*) &wl[4] = __ldg((const uint4*) (b + 64 * n + 32 * o + 16));
        *(uint4*) &wh[0] = __ldg((const uint4*) (b + 128 + 32 * n));
        *(uint4*) &wh[4] = __ldg((const uint4*) (b + 128 + 32 * n + 16));
        const uint4 sv = __ldg((const uint4*) (b + 192));
        const int8_t* sc = (const int8_t*) &sv;
        const float d = h2f(TY == T_Q6_KX ? dq : b + 208);   // (Q6_KX: d apart)
        const float* xr0 = xc + 65 * (2 * n) + 32 * o;
        const float* xr1 = xc + 65 * (2 * n + 1) + 32 * o;
        const int sh0 = 2 * o, sh1 = 2 * o + 4;
        float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const float4 f0 = u8x4((wl[wi] & 0x0F0F0F0Fu) | (((wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
            const float4 f1 = u8x4(((wl[wi] >> 4) & 0x0F0F0F0Fu) | (((wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
            const float v0[4] = {f0.x, f0.y, f0.z, f0.w}, v1[4] = {f1.x, f1.y, f1.z, f1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int l = 4 * wi + j;
                if (l < 16) {
                    a00 += v0[j] * xr0[l];
                    a10 += v1[j] * xr1[l];
                } else {
                    a01 += v0[j] * xr0[l];
                    a11 += v1[j] * xr1[l];
                }
            }
        }
        const int r0 = 8 * n + 2 * o, r1 = 8 * n + 2 * (o + 2);
        return d * (sc[r0] * a00 + sc[r0 + 1] * a01 + sc[r1] * a10 + sc[r1 + 1] * a11);
    }
}

// y[r] (+)= scale * W[r] . x, K-quant rows; a block of 8 warps, each warp rpw rows; x staged padded
template <int TY>
__global__ void k_mv_k2(const uint8_t* __restrict__ W, size_t rb, int ncols, const float* __restrict__ x, float* __restrict__ y, int nrows,
                        int rpw, float scale, int accumulate) {
    extern __shared__ float xs[];
    stage_padded(x, xs, ncols);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * 8 + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * rb;
        float s = 0.f;
        for (int sb = lane >> 2; sb < ncols / 256; sb += 8) s += dotq2<TY>(row + (size_t) sb * KSB<TY>::B, lane & 3, xs + 260 * sb);
        s = warp_sum(s);
        if (lane == 0) y[r] = (accumulate ? y[r] : 0.f) + scale * s;
    }
}

// Q8_0 (values and scales apart), x in shared: lane l reads columns 128 i + 4 l (one int32 of values, a float4 of x)
__global__ void k_mv_q8s(const int8_t* __restrict__ q, const __half* __restrict__ d, int ncols, const float* __restrict__ x,
                         float* __restrict__ y, int nrows, int rpw, float scale, int accumulate) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * 8 + warp;
        if (r >= nrows) return;
        const int8_t* qr = q + (size_t) r * ncols;
        const __half* dr = d + (size_t) r * (ncols >> 5);
        float s = 0.f;
        for (int c = 4 * lane; c < ncols; c += 128) {
            const int w = __ldg((const int*) (qr + c));
            const float4 xx = *(const float4*) (xs + c);
            const float a = dot_s8x4((uint32_t) w, xx.x, xx.y, xx.z, xx.w);
            s += __half2float(dr[c >> 5]) * a;
        }
        s = warp_sum(s);
        if (lane == 0) y[r] = (accumulate ? y[r] : 0.f) + scale * s;
    }
}

// F32 rows (the router), x in shared, float4 a lane
__global__ void k_mv_f32s(const float* __restrict__ W, int ncols, const float* __restrict__ x, float* __restrict__ y, int nrows, int rpw) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * 8 + warp;
        if (r >= nrows) return;
        const float4* w = (const float4*) (W + (size_t) r * ncols);
        float s = 0.f;
        for (int i = lane; i < ncols / 4; i += 32) {
            const float4 a = __ldg(w + i), b = *(const float4*) (xs + 4 * i);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        s = warp_sum(s);
        if (lane == 0) y[r] = s;
    }
}

// MoE gate|up: items (expert k, row r) of nexp x rows; a warp an item at a time (rpw items), lane = superblock * 4 + quarter
template <int TY>
__global__ void k_moe_gu2(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes, const int* __restrict__ sel,
                          const float* __restrict__ x, float* __restrict__ h, int rows, int nexp, int rpw) {
    __shared__ float xs[N + N / 64];
    stage_padded(x, xs, N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int w = (blockIdx.x * rpw + rr) * 8 + warp;
        if (w >= nexp * rows) return;
        const int k = w / rows, r = w % rows;
        const size_t off = (size_t) sel[k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        const bool x6 = TY == T_Q6_KX;
        float a = dotq2<TY>(G + off, qq, xs + 260 * sb, x6 ? q6x_dgu(G + off, sb) : nullptr),
              b = dotq2<TY>(U + off, qq, xs + 260 * sb, x6 ? q6x_dgu(U + off, sb) : nullptr);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) h[w] = silu(a) * b;
    }
}

// MoE down (one superblock a row): a warp an output row at a time, lane = expert * 4 + quarter; h staged padded
template <int TY>
__global__ void k_moe_down2(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                            const float* __restrict__ h, float* __restrict__ y, int rpw) {
    __shared__ float hs[8 * 256 + 32];
    stage_padded(h, hs, 8 * 256);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = lane >> 2;
    const float wk = wsel[k];
    const size_t eoff = (size_t) sel[k] * ebytes;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * 8 + warp;
        if (r >= N) return;
        float s = wk * dotq2<TY>(Dw + eoff + (size_t) r * rb, lane & 3, hs + 260 * k, TY == T_Q6_KX ? q6x_ddn(Dw + eoff, r) : nullptr);
        s = warp_sum(s);
        if (lane == 0) y[r] += s;
    }
}

// the router's softmax and top 8 in one warp (lane l holds logits l + 32 j): no block barriers; the same picks as k_route2
// (ties: the lower index), the softmax's sum in another order
__global__ void k_route3(const float* __restrict__ logit, int ld, int* __restrict__ sel, float* __restrict__ wsel) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* lg = logit + (size_t) t * ld;
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = lg[lane + 32 * j];
        mx = fmaxf(mx, v[j]);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __expf(v[j] - mx);
        s += v[j];
    }
    s = warp_sum(s);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] /= s;
    float pk[8];
    int ik[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1.f;
        int bi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
            if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
        }
        pk[k] = bv;
        ik[k] = bi;
        if ((bi & 31) == lane) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j == (bi >> 5)) v[j] = -1.f;
        }
    }
    if (lane == 0) {
        float ws = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ws += pk[k];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sel[t * 8 + k] = ik[k];
            wsel[t * 8 + k] = pk[k] / ws;
        }
    }
}

// ------------------------------------------------------------------ fused pieces (fewer launches)
// hyper-connection mixer, part 1: every block finds the 4 streams' rms of res, stages xn = res * r_s * w (D floats), and its
// warps compute rows of li = di . xn / HC (Q8_0, D columns). Block 0 leaves r_s in rs[0..4).
__global__ void k_hc1(const float* __restrict__ res, const float* __restrict__ w, const int8_t* __restrict__ q, const __half* __restrict__ d,
                      float* __restrict__ li, float* __restrict__ rs, int nrows, float eps, const float* __restrict__ sqp) {
    extern __shared__ float xs[];   // D floats
    __shared__ float rsq[HC];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // the streams' sums of squares: the 8 partials of each stream (k_res_part), added in order
    if (threadIdx.x < HC) {
        float s = 0.f;
        for (int b = 0; b < 8; ++b) s += sqp[8 * threadIdx.x + b];
        rsq[threadIdx.x] = rsqrtf(s / N + eps);
    }
    __syncthreads();
    {
        const float4* r4 = (const float4*) res;
        const float4* w4 = (const float4*) w;
        float4* x4 = (float4*) xs;
#pragma unroll 4
        for (int i = threadIdx.x; i < D / 4; i += blockDim.x) {
            const float4 a = r4[i], b = w4[i];
            const float rq = rsq[(4 * i) / N];
            x4[i] = make_float4(a.x * rq * b.x, a.y * rq * b.y, a.z * rq * b.z, a.w * rq * b.w);
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < HC) rs[threadIdx.x] = rsq[threadIdx.x];
    // 4 rows a block, two warps a row (half the columns each), added in shared memory
    const int r = blockIdx.x * 4 + (warp >> 1), half = warp & 1;
    float s = 0.f;
    if (r < nrows) {
        const int8_t* qr = q + (size_t) r * D;
        const __half* dr = d + (size_t) r * (D >> 5);
#pragma unroll 4
        for (int c = half * (D / 2) + 4 * lane; c < (half + 1) * (D / 2); c += 128) {
            const int wv = __ldg((const int*) (qr + c));
            const float4 xx = *(const float4*) (xs + c);
            const float a = dot_s8x4((uint32_t) wv, xx.x, xx.y, xx.z, xx.w);
            s += __half2float(dr[c >> 5]) * a;
        }
        s = warp_sum(s);
    }
    __shared__ float hs[8];
    if (lane == 0) hs[warp] = s;
    __syncthreads();
    if (half == 0 && lane == 0 && r < nrows) li[r] = (hs[warp] + hs[warp + 1]) * (1.f / HC);
}
// part 1 in two kernels: xn once (32 blocks), then the rows of li with four warps a row (one stream each), xn read from L2
__global__ void k_hc_xn(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float* __restrict__ xn,
                        float* __restrict__ rs, float eps) {
    __shared__ float rsq;
    const int s = blockIdx.x / 8;   // 8 blocks a stream
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int b = 0; b < 8; ++b) t += sqp[8 * s + b];
        rsq = rsqrtf(t / N + eps);
        if (blockIdx.x % 8 == 0) rs[s] = rsq;
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    xn[i] = res[i] * rsq * w[i];
}
__global__ void k_hc1g(const float* __restrict__ xn, const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ li,
                       int nrows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 2 + (warp >> 2), s4 = warp & 3;
    float sm = 0.f;
    if (r < nrows) {
        const int8_t* qr = q + (size_t) r * D + s4 * N;
        const __half* dr = d + (size_t) r * (D >> 5) + s4 * (N >> 5);
        const float* xs = xn + s4 * N;
#pragma unroll 4
        for (int c = 4 * lane; c < N; c += 128) {
            const int wv = __ldg((const int*) (qr + c));
            const float4 xx = __ldg((const float4*) (xs + c));
            const float a = dot_s8x4((uint32_t) wv, xx.x, xx.y, xx.z, xx.w);
            sm += __half2float(dr[c >> 5]) * a;
        }
        sm = warp_sum(sm);
    }
    __shared__ float hs[8];
    if (lane == 0) hs[warp] = sm;
    __syncthreads();
    if (s4 == 0 && lane == 0 && r < nrows) li[r] = ((hs[warp] + hs[warp + 1]) + (hs[warp + 2] + hs[warp + 3])) * (1.f / HC);
}
// part 2: lo = silu(li[0..LR)) staged; a warp a column i: gate_s = up[s N + i] . lo (Q8_0, LR columns: 8 a lane), then
// mixed[i] = mean_s xn_s[i] sigmoid(gate_s), xn_s[i] = res[s N + i] r_s w[s N + i]
__global__ void k_hc2(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ rs, const float* __restrict__ li,
                      const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ mixed) {
    __shared__ float lo[LR];
    for (int i = threadIdx.x; i < LR; i += blockDim.x) lo[i] = silu(li[i]);
    __syncthreads();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= N) return;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int r = s * N + i;
        const int2 wv = __ldg((const int2*) (q + (size_t) r * LR + 8 * lane));
        const float* lv = lo + 8 * lane;
        float a = dot_s8x4((uint32_t) wv.x, lv[0], lv[1], lv[2], lv[3]) +
                  dot_s8x4((uint32_t) wv.y, lv[4], lv[5], lv[6], lv[7]);
        a *= __half2float(d[(size_t) r * (LR >> 5) + (lane >> 2)]);
        a = warp_sum(a);
        m += res[r] * rs[s] * w[r] * sigm(a);
    }
    if (lane == 0) mixed[i] = m * (1.f / HC);
}

// Q8_0 rows (values and scales apart), y[r] += sigmoid(g[0]) * W[r] . x (the shared expert's down), x in shared
__global__ void k_mv_q8_gated(const int8_t* __restrict__ q, const __half* __restrict__ d, int ncols, const float* __restrict__ x,
                              float* __restrict__ y, int nrows, const float* __restrict__ g) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const float gs = sigm(g[0]);
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    const int8_t* qr = q + (size_t) r * ncols;
    const __half* dr = d + (size_t) r * (ncols >> 5);
    float s = 0.f;
    for (int c = 4 * lane; c < ncols; c += 128) {
        const int wv = __ldg((const int*) (qr + c));
        const float4 xx = *(const float4*) (xs + c);
        const float a = dot_s8x4((uint32_t) wv, xx.x, xx.y, xx.z, xx.w);
        s += __half2float(dr[c >> 5]) * a;
    }
    s = warp_sum(s);
    if (lane == 0) y[r] += gs * s;
}
// the shared expert's gate and up (Q8_0, rows of N) in one: h[r] = silu(gate[r] . x) * (up[r] . x); x in shared
__global__ void k_sh_gu(const int8_t* __restrict__ gq, const __half* __restrict__ gd, const int8_t* __restrict__ uq, const __half* __restrict__ ud,
                        const float* __restrict__ x, float* __restrict__ h, int rows) {
    __shared__ float xs[N];
    for (int i = threadIdx.x; i < N; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float a = 0.f, b = 0.f;
    for (int c = 4 * lane; c < N; c += 128) {
        const float4 xx = *(const float4*) (xs + c);
        const int wg = __ldg((const int*) (gq + (size_t) r * N + c)), wu = __ldg((const int*) (uq + (size_t) r * N + c));
        const float sg = __half2float(gd[(size_t) r * (N >> 5) + (c >> 5)]), su = __half2float(ud[(size_t) r * (N >> 5) + (c >> 5)]);
        a += sg * (dot_s8x4((uint32_t) wg, xx.x, xx.y, xx.z, xx.w));
        b += su * (dot_s8x4((uint32_t) wu, xx.x, xx.y, xx.z, xx.w));
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) h[r] = silu(a) * b;
}

// GDN: conv (kernel 4) + silu, then the L2 norm of the q and k heads; block b of 128 threads: b < 8 q head b, b < 16 k head b - 8,
// else value head b - 16 (no norm)
__global__ void k_gdn_conv_l2(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ y, float eps) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    const float* wc = w + 4 * c;
    float* sc = st + 3 * c;
    const float v = x[c];
    const float o = silu(wc[0] * sc[0] + wc[1] * sc[1] + wc[2] * sc[2] + wc[3] * v);
    sc[0] = sc[1];
    sc[1] = sc[2];
    sc[2] = v;
    if (blockIdx.x < 16) {
        const float s = block_sum(o * o);
        y[c] = o * rsqrtf(s + eps);
    } else {
        y[c] = o;
    }
}
// GDN: the step for a value head (one block of 128: thread j, state [h][i][j]), then o = rms(o) * w * sigmoid(z)
__global__ void k_gdn_core(float* __restrict__ S, const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                           const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, const float* __restrict__ nw,
                           const float* __restrict__ z, float* __restrict__ o, int nvh, float eps) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % (nvh / 2);
    __shared__ float ks[128], qs[128];
    ks[j] = k[kh * 128 + j];
    qs[j] = q[kh * 128 + j];
    __syncthreads();
    const float beta = sigm(ba[h]);
    const float a = ba[nvh + h] + dt_bias[h];
    const float sp = a > 20.f ? a : log1pf(__expf(a));
    const float g = __expf(sp * ssm_a[h]);
    float* Sh = S + (size_t) h * 128 * 128 + j;
    float sk = 0.f;
#pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s = Sh[i * 128] * g;
        Sh[i * 128] = s;
        sk += s * ks[i];
    }
    const float dlt = (v[h * 128 + j] - sk) * beta;
    float sq = 0.f;
#pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s = Sh[i * 128] + ks[i] * dlt;
        Sh[i * 128] = s;
        sq += s * qs[i];
    }
    const float ov = sq * 0.08838834764831845f;
    const float ss = block_sum(ov * ov);
    o[h * 128 + j] = ov * rsqrtf(ss / 128.f + eps) * nw[j] * sigm(z[h * 128 + j]);
}

// attention: blocks 0..7 norm + rope the query heads (stride 512 in [q|gate]), block 8 the key (and stores K, V at pos)
__global__ void k_attn_prep(float* __restrict__ qkv, const float* __restrict__ qn, const float* __restrict__ kn, __half* __restrict__ K,
                            __half* __restrict__ V, const int* __restrict__ ppos, float base, float eps) {
    const int pos = ppos[0], i = threadIdx.x;
    const bool isk = blockIdx.x == 8;
    float* h = isk ? qkv + 8 * 512 : qkv + blockIdx.x * 512;
    const float* w = isk ? kn : qn;
    const float v = h[i];
    const float s = block_sum(v * v);
    __shared__ float t[256];
    t[i] = v * rsqrtf(s / 256.f + eps) * w[i];
    __syncthreads();
    float r = t[i];
    if (i < 64) {
        const int p = i & 31;
        const float th = (float) pos * powf(base, -(float) (2 * p) / 64.f);
        float sn, cs;
        sincosf(th, &sn, &cs);
        r = i < 32 ? t[i] * cs - t[i + 32] * sn : t[i - 32] * sn + t[i] * cs;
    }
    if (isk) {
        K[(size_t) pos * 256 + i] = __float2half_rn(r);
        V[(size_t) pos * 256 + i] = __float2half_rn(qkv[8 * 512 + 256 + i]);
    } else {
        h[i] = r;
    }
}
// attention for the 8 query heads over keys 0..pos, then times sigmoid(gate)
__global__ void k_attn_dec2(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ ppos,
                            int maxpos, float scale, float* __restrict__ sc, float* __restrict__ out) {
    const int h = blockIdx.x, t = threadIdx.x;
    const int n = ppos[0] + 1;
    const float* qh = qkv + (size_t) h * 512;
    float* s = sc + (size_t) h * maxpos;
    __shared__ float qs[256];
    qs[t] = qh[t];
    __syncthreads();
    float mx = -INFINITY;
    for (int p = t; p < n; p += blockDim.x) {
        const __half* kp = K + (size_t) p * 256;
        float a = 0.f;
        for (int i = 0; i < 64; ++i) {
            const float4 kk = ldh4(kp + 4 * i);
            a += qs[4 * i] * kk.x + qs[4 * i + 1] * kk.y + qs[4 * i + 2] * kk.z + qs[4 * i + 3] * kk.w;
        }
        a *= scale;
        s[p] = a;
        mx = fmaxf(mx, a);
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    float sum = 0.f;
    for (int p = t; p < n; p += blockDim.x) {
        const float e = __expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < n; ++p) acc += s[p] * __half2float(V[(size_t) p * 256 + t]);
    out[h * 256 + t] = acc / sum * sigm(qh[256 + t]);
}

// res[i] += out[i % N] * 2 sigmoid(inject[i / N]) and the block's sum of squares (32 blocks of 256: block b in stream b / 8)
__global__ void k_combine_part(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject, float* __restrict__ sqp) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = res[i] + out[i % N] * 2.f * sigm(inject[i / N]);
    res[i] = r;
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) sqp[blockIdx.x] = s;
}
// the same partials of res as it is (after the embedding or PLE); with e, res = e in every stream first
__global__ void k_res_part(float* __restrict__ res, const float* __restrict__ e, float* __restrict__ sqp) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = e ? e[i % N] : res[i];
    if (e) res[i] = r;
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) sqp[blockIdx.x] = s;
}

}  // namespace q4e
