// m5n_win.cuh (19 Dec 2026): engine-m5n's verify windows (phase 4): up to TWMAX tokens through the trunk at once, the weights read
// once for all of them. Every sum in the token path's order (the same bits as the tokens one after another): the matrix x vector
// kernels keep k_mv_bf16's lanes, chunks and tree for each vector; the rest is phase 3's per-token kernels (m5n_pf.cuh) and the
// 8-byte exchange of k_join for each token's row.
#pragma once
#include "m5n_pf.cuh"

namespace m5n {

// y[t][r] (row stride ldy) = W[r] . x[t] (row stride ldx) for t < T; RPW rows a warp; act 1: relu2c; acc: y += (k_mv_bf16's bits)
// SH: the T vectors staged in shared memory a segment of MVT_SEG columns at a time (each lane's chunks in the same order: the
// same bits); otherwise read through the read-only cache
constexpr int MVT_SEG = 1024;
template <int T, int RPW, bool SH>
__global__ void __launch_bounds__(256) k_mvT(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, int ldx,
                                             float* __restrict__ y, int ldy, int act, int acc) {
    __shared__ __align__(16) float xsh[SH ? T * MVT_SEG : 4];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const bool live = r0 < nrows;
    const int nc8 = ncols >> 3;
    const uint4* w = (const uint4*) (W + (size_t) (live ? r0 : 0) * ncols);
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
    for (int seg = 0; seg < (SH ? ncols : 1); seg += MVT_SEG) {
    const int cbeg = SH ? seg >> 3 : 0, cend = SH ? min(nc8, (seg + MVT_SEG) >> 3) : nc8;
    if (SH) {
        __syncthreads();
        const int sc = min(MVT_SEG, ncols - seg);
        for (int i = threadIdx.x; i < T * sc; i += blockDim.x) xsh[(i / sc) * MVT_SEG + i % sc] = x[(size_t) (i / sc) * ldx + seg + i % sc];
        __syncthreads();
    }
    if (live)
#pragma unroll 3
    for (int c = cbeg + lane; c < cend; c += 32) {
        float4 xa[T], xb[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (SH) {
                xa[t] = ((const float4*) (xsh + (size_t) t * MVT_SEG))[2 * (c - cbeg)];
                xb[t] = ((const float4*) (xsh + (size_t) t * MVT_SEG))[2 * (c - cbeg) + 1];
            } else {
                xa[t] = __ldg((const float4*) (x + (size_t) t * ldx) + 2 * c);
                xb[t] = __ldg((const float4*) (x + (size_t) t * ldx) + 2 * c + 1);
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint4 q = r0 + r < nrows ? __ldg(w + (size_t) r * nc8 + c) : make_uint4(0, 0, 0, 0);
            const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xffff0000u), w2 = __uint_as_float(q.y << 16),
                        w3 = __uint_as_float(q.y & 0xffff0000u), w4 = __uint_as_float(q.z << 16), w5 = __uint_as_float(q.z & 0xffff0000u),
                        w6 = __uint_as_float(q.w << 16), w7 = __uint_as_float(q.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = s[r][t];
                v = fmaf(w0, xa[t].x, v);
                v = fmaf(w1, xa[t].y, v);
                v = fmaf(w2, xa[t].z, v);
                v = fmaf(w3, xa[t].w, v);
                v = fmaf(w4, xb[t].x, v);
                v = fmaf(w5, xb[t].y, v);
                v = fmaf(w6, xb[t].z, v);
                v = fmaf(w7, xb[t].w, v);
                s[r][t] = v;
            }
        }
    }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = warp_sum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) {
                if (act == 1) v = relu2c(v);
                float* yy = y + (size_t) t * ldy + r0 + r;
                *yy = acc ? *yy + v : v;
            }
        }
}
// the router's BF16 rows (k_mv_f32's order: a lane's chunks of 4) for T vectors
template <int T>
__global__ void __launch_bounds__(256) k_mv_bf16x4T(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x,
                                                    float* __restrict__ y) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    const uint2* w = (const uint2*) (W + (size_t) row * ncols);
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
    for (int c = lane; c < (ncols >> 2); c += 32) {
        const uint2 q = __ldg(w + c);
        const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xffff0000u), w2 = __uint_as_float(q.y << 16),
                    w3 = __uint_as_float(q.y & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xx = __ldg((const float4*) (x + (size_t) t * ncols) + c);
            s[t] = fmaf(w0, xx.x, s[t]);
            s[t] = fmaf(w1, xx.y, s[t]);
            s[t] = fmaf(w2, xx.z, s[t]);
            s[t] = fmaf(w3, xx.w, s[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(s[t]);
        if (lane == 0) y[(size_t) t * nrows + row] = v;
    }
}
// a window's exchange (k_join's arithmetic a token a block: its row in the slot's [t][N]), the HC write and the next reads;
// k_cnt_inc after it moves the exchange count on
__global__ void __launch_bounds__(1024) k_join_w(const float* __restrict__ part, Xch X, int c, float* __restrict__ st, const float* __restrict__ mix,
                                                 const float* __restrict__ hw, HcRd r1, HcRd r2, float eps) {
    __shared__ float red[32];
    const unsigned k = X.cnt[0];
    const int t = blockIdx.x, x = threadIdx.x;
    unsigned long long* s = X.send + (size_t) (k % XR8) * XS + (size_t) t * N;
    const float* p = part + (size_t) t * N;
    float mine[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = x + 1024 * j;
        mine[j] = p[i];
        s[i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine[j]);
    }
    const volatile unsigned long long* o = X.recv + (size_t) (k % XR8) * XS + (size_t) t * N;
    float* sb = st + (size_t) t * HCS * N;
    float sv[3][HCS];
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2], m10 = mix[3], m11 = mix[4], m12 = mix[5], m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float h0 = hw[0], h1 = hw[1], h2 = hw[2];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = x + 1024 * j;
        const float theirs = x_wait(o, i, k);
        const float full = c == 0 ? mine[j] + theirs : theirs + mine[j];
        const float a = sb[i], b = sb[N + i], cc = sb[2 * N + i];
        sv[j][0] = fmaf(h0, full, fmaf(m02, cc, fmaf(m01, b, m00 * a)));
        sv[j][1] = fmaf(h1, full, fmaf(m12, cc, fmaf(m11, b, m10 * a)));
        sv[j][2] = fmaf(h2, full, fmaf(m22, cc, fmaf(m21, b, m20 * a)));
        sb[i] = sv[j][0], sb[N + i] = sv[j][1], sb[2 * N + i] = sv[j][2];
    }
    if (r1.y) {
        HcRd r = r1;
        r.y += (size_t) t * N;
        hc_read3(r, sv, eps, red);
    }
    if (r2.y) {
        HcRd r = r2;
        r.y += (size_t) t * N;
        hc_read3(r, sv, eps, red);
    }
}
// a window's experts' sums in pick order, the latent's exchange and its RMS norm (k_join_lat's arithmetic, a token a block);
// y [t][TK][LAT]
__global__ void __launch_bounds__(768) k_join_lat_w(const float* __restrict__ y, Xch X, int c, const float* __restrict__ rn,
                                                    float* __restrict__ latn, float eps) {
    __shared__ float red[32];
    const unsigned k = X.cnt[0];
    const int t = blockIdx.x, i = threadIdx.x;
    const float* yt = y + (size_t) t * TK * LAT;
    float mine = yt[i];
#pragma unroll
    for (int p = 1; p < TK; ++p) mine += yt[(size_t) p * LAT + i];
    X.send[(size_t) (k % XR8) * XS + (size_t) t * N + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine);
    const float theirs = x_wait(X.recv + (size_t) (k % XR8) * XS + (size_t) t * N, i, k);
    const float full = c == 0 ? mine + theirs : theirs + mine;
    const float sc = rsqrtf(block_sum(fmaf(full, full, 0.f), red) / LAT + eps);
    latn[(size_t) t * LAT + i] = full * sc * rn[i];
}

// ------------------------------------------------------------------ the MTP head (blk.40, phase 4): no HC streams, a plain residual.
// llama.cpp's build_mtp: x = eh_proj [rms(e) enorm | rms(h) hnorm]; res = x + MQA(rms(x) attn_norm); out = res + MoE(rms(res)
// ffn_norm, routed = rms(x) ffn_pre_exp_norm); the draft's hidden = rms(out) shared_head_norm, its logits through the trunk's head.
// rms(x) w of a row of N as hc_read3 makes it (1024 threads, 3 columns each, block_sum's tree)
__device__ __forceinline__ void rms3(const float (&v)[3], const float* __restrict__ w, float* __restrict__ y, float eps, float* red) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) ss = fmaf(v[j], v[j], ss);
    const float sc = rsqrtf(block_sum(ss, red) / N + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        y[i] = v[j] * sc * w[i];
    }
}
// me[t] = [rms(e[t]) enorm | rms(h[t]) hnorm] (e: host page-locked rows, h: device rows of stride ldh); a token a block of 1024
__global__ void __launch_bounds__(1024) k_mtp_in(const float* __restrict__ e, const float* __restrict__ h, int ldh, const float* __restrict__ en,
                                                 const float* __restrict__ hn, float* __restrict__ me, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = e[(size_t) t * N + threadIdx.x + 1024 * j];
    rms3(v, en, me + (size_t) t * 2 * N, eps, red);
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = h[(size_t) t * ldh + threadIdx.x + 1024 * j];
    rms3(v, hn, me + (size_t) t * 2 * N + N, eps, red);
}
// y1[t] = rms(x[t]) w1, y2[t] = rms(x[t]) w2
__global__ void __launch_bounds__(1024) k_norm2_T(const float* __restrict__ x, const float* __restrict__ w1, float* __restrict__ y1,
                                                  const float* __restrict__ w2, float* __restrict__ y2, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = x[(size_t) t * N + threadIdx.x + 1024 * j];
    rms3(v, w1, y1 + (size_t) t * N, eps, red);
    rms3(v, w2, y2 + (size_t) t * N, eps, red);
}
// the head's exchange (k_join_w's 8-byte words): full = card 0's + card 1's; res[t] = base[t] + full; y[t] = rms(res[t]) nw.
// k_cnt_inc after it
__global__ void __launch_bounds__(1024) k_mtp_join(const float* __restrict__ part, Xch X, int c, const float* __restrict__ base,
                                                   float* __restrict__ res, const float* __restrict__ nw, float* __restrict__ y, float eps) {
    __shared__ float red[32];
    const unsigned k = X.cnt[0];
    const int t = blockIdx.x, x = threadIdx.x;
    unsigned long long* s = X.send + (size_t) (k % XR8) * XS + (size_t) t * N;
    const float* p = part + (size_t) t * N;
    float mine[3], v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = x + 1024 * j;
        mine[j] = p[i];
        s[i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(mine[j]);
    }
    const volatile unsigned long long* o = X.recv + (size_t) (k % XR8) * XS + (size_t) t * N;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = x + 1024 * j;
        const float theirs = x_wait(o, i, k);
        const float full = c == 0 ? mine[j] + theirs : theirs + mine[j];
        v[j] = base[(size_t) t * N + i] + full;
        res[(size_t) t * N + i] = v[j];
    }
    rms3(v, nw, y + (size_t) t * N, eps, red);
}
__global__ void k_cnt_inc(unsigned* cnt) { cnt[0] += 1; }

}  // namespace m5n
