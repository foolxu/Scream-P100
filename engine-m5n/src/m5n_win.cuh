// m5n_win.cuh (19 Dec 2026): engine-m5n's verify windows (phase 4): up to TWMAX tokens through the trunk at once, the weights read
// once for all of them. Every sum in the token path's order (the same bits as the tokens one after another): the matrix x vector
// kernels keep k_mv_bf16's lanes, chunks and tree for each vector; the rest is phase 3's per-token kernels (m5n_pf.cuh) and the
// 8-byte exchange of k_join for each token's row.
#pragma once
#include "m5n_noise.hpp"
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
// 21 Dec: k_mvT with Q8_0 rows (k_mv3q's weights d * q, exact, and its Q8_0 order for each vector, so the token path's bits for
// every t; the vectors through the read-only cache). A chunk's 16 weights are built once and used for all T vectors.
template <int T, int RPW>
__global__ void __launch_bounds__(256) k_mvTq(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows,
                                              const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int act, int acc) {
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (r0 >= nrows) return;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
    // 21 Dec (evening): each 4-column piece of x loaded once for all RPW rows (it was loaded again for every row: 8 bytes of L1
    // a weight at T = 4); every (row, t) sum still gets its fmaf in column order
    for (int c = lane; c < nc16; c += 32) {
        uint4 q[RPW];
        float e[RPW], f[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const bool in = r0 + r < nrows;
            q[r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const float d = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
            e[r] = d * 0.00390625f, f[r] = d * -32896.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = __ldg((const float4*) (x + (size_t) t * ldx) + 4 * c + i);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = s[r][t];
                    v = fmaf(w0, xx[t].x, v);
                    v = fmaf(w1, xx[t].y, v);
                    v = fmaf(w2, xx[t].z, v);
                    v = fmaf(w3, xx[t].w, v);
                    s[r][t] = v;
                }
            }
        }
    }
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

// 21 Dec (night): k_mv3q / k_mvTq with the block's x staged in shared memory once (T vectors, a lane's 16 columns as four float4 a
// row of nc16: consecutive lanes read consecutive float4, no bank conflicts), so the L1 / texture path carries only weights. The
// same order (a lane's chunks of 16 columns, fmaf in column order, warp_sum's tree): the same bits. Shared: 4 T ncols bytes
template <int T, int RPW>
__global__ void k_mvTs(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows, const float* __restrict__ x,
                       int ldx, float* __restrict__ y, int ldy, int act, int acc) {
    extern __shared__ float xs[];
    float4* xs4 = (float4*) xs;
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    for (int j = threadIdx.x; j < 4 * nc16; j += blockDim.x)   // j = 4 c + i -> [i][c]
#pragma unroll
        for (int t = 0; t < T; ++t) xs4[(t * 4 + (j & 3)) * nc16 + (j >> 2)] = __ldg((const float4*) (x + (size_t) t * ldx) + j);
    __syncthreads();
    if (r0 >= nrows) return;
    const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
    const uint16_t* sc = S + (size_t) r0 * nb;
    float s[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) s[r][t] = 0.f;
    for (int c = lane; c < nc16; c += 32) {
        uint4 q[RPW];
        float e[RPW], f[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const bool in = r0 + r < nrows;
            q[r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0u, 0u, 0u, 0u);
            const float d = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
            e[r] = d * 0.00390625f, f[r] = d * -32896.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 4 + i) * nc16 + c];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    s[r][t] = fmaf(w0, xx[t].x, s[r][t]);
                    s[r][t] = fmaf(w1, xx[t].y, s[r][t]);
                    s[r][t] = fmaf(w2, xx[t].z, s[r][t]);
                    s[r][t] = fmaf(w3, xx[t].w, s[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = warp_sum(s[r][t]);
            if (lane == 0 && r0 + r < nrows) {
                if (act == 1) v = relu2c(v);
                float* o = y + (size_t) t * ldy + r0 + r;
                *o = acc ? *o + v : v;
            }
        }
}

// 27 Dec (night): k_mvTs with a grid that stays (a multiple of the 56 SMs): a block stages x once and its warps take one group of RPW rows after
// another, dealt out block by block, so x is staged a fifth as often and every SM gets the same share. The same bits
template <int T, int RPW>
__global__ void k_mvTg(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, int nrows, const float* __restrict__ x,
                       int ldx, float* __restrict__ y, int ldy, int act, int acc) {
    extern __shared__ float xs[];
    float4* xs4 = (float4*) xs;
    const int lane = threadIdx.x & 31;
    const int nc16 = ncols >> 4, nb = ncols >> 5;
    for (int j = threadIdx.x; j < 4 * nc16; j += blockDim.x)   // j = 4 c + i -> [i][c]
#pragma unroll
        for (int t = 0; t < T; ++t) xs4[(t * 4 + (j & 3)) * nc16 + (j >> 2)] = __ldg((const float4*) (x + (size_t) t * ldx) + j);
    __syncthreads();
    for (int g = threadIdx.x >> 5;; g += blockDim.x >> 5) {
        const int r0 = (g * gridDim.x + blockIdx.x) * RPW;
        if (r0 >= nrows) return;
        const uint4* w = (const uint4*) (Q + (size_t) r0 * ncols);
        const uint16_t* sc = S + (size_t) r0 * nb;
        float s[RPW][T];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) s[r][t] = 0.f;
        for (int c = lane; c < nc16; c += 32) {
            uint4 q[RPW];
            float e[RPW], f[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const bool in = r0 + r < nrows;
                q[r] = in ? __ldg(w + (size_t) r * nc16 + c) : make_uint4(0u, 0u, 0u, 0u);
                const float d = in ? h16f(sc + (size_t) r * nb + (c >> 1)) : 0.f;
                e[r] = d * 0.00390625f, f[r] = d * -32896.f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 xx[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xx[t] = xs4[(t * 4 + i) * nc16 + c];
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                    const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        s[r][t] = fmaf(w0, xx[t].x, s[r][t]);
                        s[r][t] = fmaf(w1, xx[t].y, s[r][t]);
                        s[r][t] = fmaf(w2, xx[t].z, s[r][t]);
                        s[r][t] = fmaf(w3, xx[t].w, s[r][t]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(s[r][t]);
                if (lane == 0 && r0 + r < nrows) {
                    if (act == 1) v = relu2c(v);
                    float* o = y + (size_t) t * ldy + r0 + r;
                    *o = acc ? *o + v : v;
                }
            }
    }
}

// 21 Dec (night): k_mv_bf16x4's sums (the same bits: a lane's chunks of 4 columns in order) with the block's x staged in shared memory
// and RPW rows a warp
template <int RPW>
__global__ void k_mv_bf16x4s(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float xs[];
    float4* xs4 = (float4*) xs;
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW, nc4 = ncols >> 2;
    for (int j = threadIdx.x; j < nc4; j += blockDim.x) xs4[j] = __ldg((const float4*) x + j);
    __syncthreads();
    if (r0 >= nrows) return;
    const uint2* w = (const uint2*) (W + (size_t) r0 * ncols);
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = 0.f;
#pragma unroll 2
    for (int c = lane; c < nc4; c += 32) {
        uint2 q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) q[r] = r0 + r < nrows ? __ldg(w + (size_t) r * nc4 + c) : make_uint2(0u, 0u);
        const float4 xx = xs4[c];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            s[r] = fmaf(__uint_as_float(q[r].x << 16), xx.x, s[r]);
            s[r] = fmaf(__uint_as_float(q[r].x & 0xffff0000u), xx.y, s[r]);
            s[r] = fmaf(__uint_as_float(q[r].y << 16), xx.z, s[r]);
            s[r] = fmaf(__uint_as_float(q[r].y & 0xffff0000u), xx.w, s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = warp_sum(s[r]);
        if (lane == 0 && r0 + r < nrows) y[r0 + r] = v;
    }
}

// 21 Dec night: a window's routed experts, a tile = one expert's M picks (1 or 2 of the window's tokens), their x in registers as the
// token path's k_exp_up2 / k_exp_down2 (whose chains, scales and shuffle trees these are: the same bits), the nibbles decoded once a tile
// (nib8_f32). The older k_exp_up_T / k_exp_down_T read x from shared memory and always ran 4 / 2 picks' chains
template <int M>
__device__ __forceinline__ void mx_dot_m(const uint4 q, uint32_t e, const float (&x)[M][32], float (&s)[M]) {
    const uint32_t wv[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int m = 0; m < M; ++m) s[m] = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float v[8];
        nib8_f32(wv[b], v);
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[m] = fmaf(v[2 * i], x[m][4 * b + i], s[m]), s[m] = fmaf(v[2 * i + 1], x[m][4 * b + i + 16], s[m]);
    }
    const float sc = __uint_as_float((e + 26u) << 23);
#pragma unroll
    for (int m = 0; m < M; ++m) s[m] *= sc;
}
template <int M, int RPW>
__global__ void __launch_bounds__(256) k_exp_up_W(PfExp E, const PfTile* __restrict__ tiles, const float* __restrict__ lat, float* __restrict__ eh) {
    const PfTile tl = tiles[blockIdx.x];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const bool on = lane < UPB;
    const int b = on ? lane : 0;
    const uint8_t* base = E.base[tl.u];
    int row[M];
    float x[M][32];
#pragma unroll
    for (int m = 0; m < M; ++m) row[m] = E.rows[tl.o0 + m], load_x32<2>(x[m], lat + (size_t) (row[m] / TK) * LAT + 32 * b);
    const uint4* qs = (const uint4*) base + (size_t) r0 * UPB + b;
    const uint8_t* sc = base + UP_QS + (size_t) r0 * UPB + b;
#pragma unroll
    for (int g = 0; g < RPW; g += 4) {
        uint4 q[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = on ? __ldg(qs + (size_t) (g + j) * UPB) : make_uint4(0, 0, 0, 0);
            e[j] = on ? __ldg(sc + (size_t) (g + j) * UPB) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s[M];
            mx_dot_m<M>(q[j], e[j], x, s);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float t = warp_sum(on ? s[m] : 0.f);
                if (lane == 0) eh[(size_t) row[m] * FEC + r0 + g + j] = relu2c(t);
            }
        }
    }
}
template <int M, int RPW>
__global__ void __launch_bounds__(256) k_exp_down_W(PfExp E, const PfTile* __restrict__ tiles, const float* __restrict__ eh,
                                                    const float* __restrict__ wsel, float* __restrict__ ey) {
    const PfTile tl = tiles[blockIdx.x];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    int row[M];
    float xa[M][32], xb[M][32], wk[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        row[m] = E.rows[tl.o0 + m], wk[m] = wsel[row[m]];
        load_x32<2>(xa[m], eh + (size_t) row[m] * FEC + 32 * lane), load_x32<2>(xb[m], eh + (size_t) row[m] * FEC + 32 * (lane + 32));
    }
    const uint4* qs = (const uint4*) base + (size_t) r0 * DNB + lane;
    const uint8_t* sc = base + DN_QS + (size_t) r0 * DNB + lane;
#pragma unroll
    for (int g = 0; g < RPW; g += 2) {
        uint4 q[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            q[2 * j] = __ldg(qs + (size_t) (g + j) * DNB), q[2 * j + 1] = __ldg(qs + (size_t) (g + j) * DNB + 32);
            e[2 * j] = __ldg(sc + (size_t) (g + j) * DNB), e[2 * j + 1] = __ldg(sc + (size_t) (g + j) * DNB + 32);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s1[M], s2[M];
            mx_dot_m<M>(q[2 * j], e[2 * j], xa, s1);
            mx_dot_m<M>(q[2 * j + 1], e[2 * j + 1], xb, s2);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float t = warp_sum(s1[m] + s2[m]);
                if (lane == 0) ey[(size_t) row[m] * LAT + r0 + g + j] = t * wk[m];
            }
        }
    }
}

// 22 Dec: a window's DOWN from the column layout (dnc_core): grid (tiles, LAT / 128) x 256, tiles of M picks of an expert; k_exp_down_W's bits
template <int M>
__global__ void __launch_bounds__(256, 2) k_exp_dnc_W(PfExp E, const PfTile* __restrict__ tiles, const float* __restrict__ eh,
                                                      const float* __restrict__ wsel, float* __restrict__ ey) {
    __shared__ float ps[M][16][128];
    const PfTile tl = tiles[blockIdx.x];
    const int g = blockIdx.y;
    const float* hk[M];
    int row[M];
#pragma unroll
    for (int m = 0; m < M; ++m) row[m] = E.rows[tl.o0 + m], hk[m] = eh + (size_t) row[m] * FEC;
    float r[M];
    dnc_core<M>(E.base[tl.u] + UP_QS + UP_SC, hk, g, ps, r);
    if (threadIdx.x < 128)
#pragma unroll
        for (int m = 0; m < M; ++m) ey[(size_t) row[m] * LAT + 128 * g + threadIdx.x] = r[m] * wsel[row[m]];
}

// 28 Dec: a window's states after position a (ssave / csave rows) back into the live ones, all the GDP blocks at once: 16 KiB a block of threads
struct KeepE {
    float4 *S, *cv;
    const float4 *ss, *cs;
};
constexpr int KEEP_S = GHC * GV * GK / 4, KEEP_C = GCH_C * 3 / 4, KEEP_P = (KEEP_S + 1023) / 1024 + (KEEP_C + 1023) / 1024;
static_assert(GHC * GV * GK % 4 == 0 && GCH_C * 3 % 4 == 0, "k_keep moves 16 bytes at a time");
__global__ void k_keep(const KeepE* __restrict__ tab, int a) {
    const KeepE e = tab[blockIdx.y];
    const int ps = (KEEP_S + 1023) / 1024, q = blockIdx.x;
    const bool st = q < ps;
    const int n = st ? KEEP_S : KEEP_C, i0 = (st ? q : q - ps) * 1024;
    const float4* const from = st ? e.ss + (size_t) a * KEEP_S : e.cs + (size_t) a * KEEP_C;
    float4* const to = st ? e.S : e.cv;
    for (int i = i0 + (int) threadIdx.x; i < min(n, i0 + 1024); i += blockDim.x) to[i] = from[i];
}

// 30 Dec, Q4E_COUPLE (after 404 Engine's couple): the draft of a reply at a temperature T: the highest of l(i) + T G(i) over a card's half of the logits, G the reply's
// noise at the draft's place in the conversation (m5n_noise.hpp): out[0] its value, [1] its row (base + row without ids), [2] the second highest, for the lead between them
// says how sure the draft is. ids: the rows' tokens (M5N_MTP_TOKENS)
__device__ __forceinline__ void top2_join(float& v, int& i, float& s, float v2, int i2, float s2) {
    if (v2 > v || (v2 == v && i2 < i)) s = fmaxf(v, s2), v = v2, i = i2;
    else s = fmaxf(s, v2);
}
__global__ void __launch_bounds__(256) k_top2_p(const float* __restrict__ l, const int* __restrict__ ids, int base, int n, q4e::NoiseRow z, float* __restrict__ part) {
    __shared__ float bv[8], bs[8];
    __shared__ int bi[8];
    const int per = (n + AMB - 1) / AMB, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    float v = -INFINITY, s = -INFINITY;
    int idx = i0;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x) {
        const float x = l[i] + z.temp * q4e::gumbel(z, ids ? ids[i] : base + i);
        if (x > v) s = v, v = x, idx = i;
        else if (x > s) s = x;
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        top2_join(v, idx, s, v2, i2, s2);
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) bv[w] = v, bs[w] = s, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) top2_join(v, idx, s, bv[i], bi[i], bs[i]);
        float* const p = part + 3 * blockIdx.x;
        p[0] = v, p[1] = __int_as_float(idx), p[2] = s;
    }
}
__global__ void k_top2_f(const float* __restrict__ part, int base, float* __restrict__ out) {
    const float* p = part + 3 * threadIdx.x;
    float v = p[0], s = p[2];
    int idx = __float_as_int(p[1]);
    for (int j = (int) threadIdx.x + 32; j < AMB; j += 32) p = part + 3 * j, top2_join(v, idx, s, p[0], __float_as_int(p[1]), p[2]);
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        top2_join(v, idx, s, v2, i2, s2);
    }
    if (threadIdx.x == 0) out[0] = v, out[1] = __int_as_float(base + idx), out[2] = s;
}

// ... and log(sum of exp((l - am[0]) / T)) over the half, behind k_top2_f: out[3]. The host then knows the drafted token's own probability at the temperature
__global__ void __launch_bounds__(256) k_lset_p(const float* __restrict__ l, int n, const float* __restrict__ am, float inv_t, float* __restrict__ part) {
    __shared__ float bv[8];
    const int per = (n + AMB - 1) / AMB, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float m = am[0];
    float v = 0.f;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x) {
        const float x = (l[i] - m) * inv_t;
        if (x > -30.f) v += expf(x);
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) v += bv[i];
        part[blockIdx.x] = v;
    }
}
__global__ void k_lset_f(const float* __restrict__ part, float* __restrict__ out) {
    float v = part[threadIdx.x];
    for (int j = (int) threadIdx.x + 32; j < AMB; j += 32) v += part[j];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) out[3] = logf(v);
}

// 27 Dec night: how sure the MTP head is of its draft. AMB blocks add up exp(l - max) over a card's half of the logits, one warp adds the
// AMB sums: out[2] = log(sum of exp) of the half. The host puts the two halves together: p = 1 / (exp(o0 - max) + exp(o1 - max))
__global__ void __launch_bounds__(256) k_lse_p(const float* __restrict__ l, int n, const float* __restrict__ am, float* __restrict__ part) {
    __shared__ float bv[8];
    const int per = (n + AMB - 1) / AMB, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float m = am[0];
    float v = 0.f;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x) {
        const float d = l[i] - m;
        if (d > -30.f) v += expf(d);
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) v += bv[i];
        part[blockIdx.x] = v;
    }
}
__global__ void k_lse_f(const float* __restrict__ part, float* __restrict__ out) {
    float v = part[threadIdx.x];
    for (int j = (int) threadIdx.x + 32; j < AMB; j += 32) v += part[j];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) out[2] = out[0] + logf(v);
}

}  // namespace m5n
