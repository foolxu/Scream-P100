// m5n_pf.cuh (19 Dec 2026): engine-m5n's prompt read in chunks of up to TC tokens (phase 3). The dense matrices go through cuBLAS
// (the BF16 rows widened to f32 first, so a GEMM's sums are cuBLAS's: not the token path's bits, KL against llama.cpp checks
// them); everything that runs token by token (the HC streams, GDP's conv and delta steps, norms, the router's pick, the experts'
// MXFP4 dot products, attention) does the token path's arithmetic in the token path's order. Layouts: [t][...] rows of a chunk.
#pragma once
#include "m5n_kern.cuh"

namespace m5n {

// ------------------------------------------------------------------ helpers
__global__ void k_bf16_f32(const uint16_t* __restrict__ w, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) w[i] << 16);
}
// 21 Dec: a Q8_0 matrix (q, s: k_mv3q's layout) widened to f32, d * q exact; a thread 4 weights (n a multiple of 32)
__global__ void k_q8_f32(const int8_t* __restrict__ q, const uint16_t* __restrict__ s, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t) gridDim.x * blockDim.x) {
        const uint32_t v = __ldg((const unsigned*) q + i) ^ 0x80808080u;
        const float d = h16f(s + i / 8), e = d * 0.00390625f, f = d * -32896.f;
        ((float4*) out)[i] = make_float4(q8w(v, 0, e, f), q8w(v, 1, e, f), q8w(v, 2, e, f), q8w(v, 3, e, f));
    }
}
// 21 Dec (night), lossy reading (M5N_PF_HALF, off by default): the chunk's dense GEMMs in FP16 through cuBLAS Hgemm (f16 products
// and sums at the P100's double rate), the weights d * q rounded to f16, the inputs too
__global__ void k_q8_f16(const int8_t* __restrict__ q, const uint16_t* __restrict__ s, size_t n, __half* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t) gridDim.x * blockDim.x) {
        const uint32_t v = __ldg((const unsigned*) q + i) ^ 0x80808080u;
        const float d = h16f(s + i / 8), e = d * 0.00390625f, f = d * -32896.f;
        out[4 * i] = __float2half_rn(q8w(v, 0, e, f)), out[4 * i + 1] = __float2half_rn(q8w(v, 1, e, f));
        out[4 * i + 2] = __float2half_rn(q8w(v, 2, e, f)), out[4 * i + 3] = __float2half_rn(q8w(v, 3, e, f));
    }
}
__global__ void k_bf16_f16(const uint16_t* __restrict__ w, size_t n, __half* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = __float2half_rn(__uint_as_float((uint32_t) w[i] << 16));
}
// T rows of cols floats (row stride ldx) to f16 rows of cols
__global__ void k_rows_f16(const float* __restrict__ x, int ldx, int cols, int T, __half* __restrict__ out) {
    const size_t n = (size_t) T * cols;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = __float2half_rn(x[(i / cols) * (size_t) ldx + i % cols]);
}
// y[t][r] (row stride ldy) = y16[t][r] + beta y (rows a token); beta 0 does not read y
__global__ void k_f16_acc(const __half* __restrict__ y16, int rows, int T, float* __restrict__ y, int ldy, float beta) {
    const size_t n = (size_t) T * rows;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        float* o = y + (i / rows) * (size_t) ldy + i % rows;
        const float v = __half2float(y16[i]);
        *o = beta != 0.f ? beta * *o + v : v;
    }
}

// y = relu2c(y) over n
__global__ void k_relu2c(float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = relu2c(y[i]);
}

// ------------------------------------------------------------------ HC (one block of 1024 a token)
// the chunk's start: every stream = the token's embedding, then the first HC read (r1.y + t N)
__global__ void __launch_bounds__(1024) k_start_T(const float* __restrict__ emb, float* __restrict__ st, HcRd r1, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* e = emb + (size_t) t * N;
    float* s = st + (size_t) t * HCS * N;
    float sv[3][HCS];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        const float v = e[i];
        s[i] = v, s[N + i] = v, s[2 * N + i] = v;
        sv[j][0] = sv[j][1] = sv[j][2] = v;
    }
    HcRd r = r1;
    r.y += (size_t) t * N;
    hc_read3(r, sv, eps, red);
}
// an HC read of every token (k_hc_read's arithmetic): y[t] = rms(sum_s w[s] st[t][s]) * nw
__global__ void __launch_bounds__(1024) k_hc_read_T(const float* __restrict__ st, HcRd r1, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* s = st + (size_t) t * HCS * N;
    float sv[3][HCS];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        sv[j][0] = s[i], sv[j][1] = s[N + i], sv[j][2] = s[2 * N + i];
    }
    HcRd r = r1;
    r.y += (size_t) t * N;
    hc_read3(r, sv, eps, red);
}
// the join after a chunk's exchange: full = card 0's + card 1's partials (mine: part, theirs: other), the HC write, the next reads
// (k_join's arithmetic, a token a block)
__global__ void __launch_bounds__(1024) k_join_T(const float* __restrict__ part, const float* __restrict__ other, int c, float* __restrict__ st,
                                                 const float* __restrict__ mix, const float* __restrict__ hw, HcRd r1, HcRd r2, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float* s = st + (size_t) t * HCS * N;
    const float* p = part + (size_t) t * N;
    const float* o = other + (size_t) t * N;
    float sv[3][HCS];
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2], m10 = mix[3], m11 = mix[4], m12 = mix[5], m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float h0 = hw[0], h1 = hw[1], h2 = hw[2];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        const float mine = p[i], theirs = o[i];
        const float full = c == 0 ? mine + theirs : theirs + mine;
        const float a = s[i], b = s[N + i], cc = s[2 * N + i];
        sv[j][0] = fmaf(h0, full, fmaf(m02, cc, fmaf(m01, b, m00 * a)));
        sv[j][1] = fmaf(h1, full, fmaf(m12, cc, fmaf(m11, b, m10 * a)));
        sv[j][2] = fmaf(h2, full, fmaf(m22, cc, fmaf(m21, b, m20 * a)));
        s[i] = sv[j][0], s[N + i] = sv[j][1], s[2 * N + i] = sv[j][2];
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
// k_join_T with f16 partials (M5N_PF_HALF): this card's part = a0 (+ a1), the other's = b0 (+ b1), each addend a Hgemm's output as
// it is, added in f32
__global__ void __launch_bounds__(1024) k_join_H(const __half* __restrict__ a0, const __half* __restrict__ a1, const __half* __restrict__ b0,
                                                 const __half* __restrict__ b1, float* __restrict__ st, const float* __restrict__ mix,
                                                 const float* __restrict__ hw, HcRd r1, HcRd r2, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float* s = st + (size_t) t * HCS * N;
    float sv[3][HCS];
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2], m10 = mix[3], m11 = mix[4], m12 = mix[5], m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float h0 = hw[0], h1 = hw[1], h2 = hw[2];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 1024 * j;
        const size_t k = (size_t) t * N + i;
        float mine = __half2float(a0[k]), theirs = __half2float(b0[k]);
        if (a1) mine += __half2float(a1[k]), theirs += __half2float(b1[k]);
        const float full = mine + theirs;
        const float a = s[i], b = s[N + i], cc = s[2 * N + i];
        sv[j][0] = fmaf(h0, full, fmaf(m02, cc, fmaf(m01, b, m00 * a)));
        sv[j][1] = fmaf(h1, full, fmaf(m12, cc, fmaf(m11, b, m10 * a)));
        sv[j][2] = fmaf(h2, full, fmaf(m22, cc, fmaf(m21, b, m20 * a)));
        s[i] = sv[j][0], s[N + i] = sv[j][1], s[2 * N + i] = sv[j][2];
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
// the experts' sum in pick order, the latent's two halves added (card 0's first) and its RMS norm (k_join_lat's arithmetic):
// y [t][TK][LAT] this card's picks' outputs, other: the other card's sums [t][LAT]; sum: this card's sums (for the other card)
__global__ void __launch_bounds__(768) k_lat_sum_T(const float* __restrict__ y, float* __restrict__ sum) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float* yt = y + (size_t) t * TK * LAT;
    float s = yt[i];
#pragma unroll
    for (int p = 1; p < TK; ++p) s += yt[(size_t) p * LAT + i];
    sum[(size_t) t * LAT + i] = s;
}
__global__ void __launch_bounds__(768) k_lat_norm_T(const float* __restrict__ mine, const float* __restrict__ other, int c, const float* __restrict__ rn,
                                                    float* __restrict__ latn, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, i = threadIdx.x;
    const float a = mine[(size_t) t * LAT + i], b = other[(size_t) t * LAT + i];
    const float full = c == 0 ? a + b : b + a;
    const float sc = rsqrtf(block_sum(fmaf(full, full, 0.f), red) / LAT + eps);
    latn[(size_t) t * LAT + i] = full * sc * rn[i];
}

// ------------------------------------------------------------------ the router of every token (k_router's arithmetic; a block of 512 a token)
__global__ void k_router_T(const float* __restrict__ logit, const float* __restrict__ bias, float scale, int* __restrict__ sel, float* __restrict__ wsel) {
    __shared__ float sv[NE];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[TK];
    __shared__ float pw[TK];
    const int tk = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float* lg = logit + (size_t) tk * NE;
    const float p = sigm(lg[t]);
    sv[t] = p + bias[t];
    __syncthreads();
    for (int k = 0; k < TK; ++k) {
        float v = sv[t];
        int idx = t;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
        }
        if (lane == 0) bv[w] = v, bi[w] = idx;
        __syncthreads();
        if (t == 0) {
            float bb = bv[0];
            int ii = bi[0];
            for (int i = 1; i < NE / 32; ++i)
                if (bv[i] > bb || (bv[i] == bb && bi[i] < ii)) bb = bv[i], ii = bi[i];
            pick[k] = ii;
            sv[ii] = -INFINITY;
        }
        __syncthreads();
    }
    if (t < TK) pw[t] = sigm(lg[pick[t]]);
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int k = 0; k < TK; ++k) s += pw[k];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < TK; ++k) {
            sel[tk * TK + k] = pick[k];
            wsel[tk * TK + k] = pw[k] / s * scale;
        }
    }
}

// 21 Dec (night), lossy reading (M5N_READ_TOPK / M5N_READ_RES): token t's weights over its kept picks only (k_router_T's
// normalization: the kept picks' sigmoids summed in pick order), 0 for the dropped ones
__global__ void k_wsel_keep(const float* __restrict__ logit, const int* __restrict__ sel, const uint8_t* __restrict__ keep, float scale, int T,
                            float* __restrict__ wsel) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float pw[TK], s = 0.f;
#pragma unroll
    for (int k = 0; k < TK; ++k) {
        pw[k] = keep[t * TK + k] ? sigm(logit[(size_t) t * NE + sel[t * TK + k]]) : 0.f;
        s += pw[k];
    }
    s = fmaxf(s, 6.103515625e-5f);
#pragma unroll
    for (int k = 0; k < TK; ++k) wsel[t * TK + k] = keep[t * TK + k] ? pw[k] / s * scale : 0.f;
}

// ------------------------------------------------------------------ GDP over a chunk
// conv (k_gdp_conv's arithmetic), token after token in each channel: gy rows [t][GROWS_C], gc rows [t][GCH_C]
// save (windows): the state after each token t at save + t GCH_C 3 (nullptr: none)
__global__ void k_gdp_conv_T(const float* __restrict__ gy, const float* __restrict__ w, float* __restrict__ cst, float* __restrict__ gc, int T,
                             float* __restrict__ save = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCH_C) return;
    const float* wc = w + 4 * c;
    float* s = cst + 3 * c;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = 0; t < T; ++t) {
        const float xi = gy[(size_t) t * GROWS_C + c];
        float a = s0 * w0;
        a = fmaf(s1, w1, a);
        a = fmaf(s2, w2, a);
        a = fmaf(xi, w3, a);
        s0 = s1, s1 = s2, s2 = xi;
        gc[(size_t) t * GCH_C + c] = silu(a);
        if (save) {
            float* sv = save + (size_t) t * GCH_C * 3 + 3 * c;
            sv[0] = s0, sv[1] = s1, sv[2] = s2;
        }
    }
    s[0] = s0, s[1] = s1, s[2] = s2;
}
// 22 Dec: k_gdp_conv_T with a chunk's tokens side by side: the convolution has no feedback (its state is the last three inputs), so a block
// takes 256 channels x TS tokens; the same chain a value, the same bits. The state for the next chunk: k_gdp_conv_st, after it
constexpr int GCS = 64;
__global__ void k_gdp_conv_P(const float* __restrict__ gy, const float* __restrict__ w, const float* __restrict__ cst, float* __restrict__ gc, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * GCS, t1 = min(T, t0 + GCS);
    if (c >= GCH_C) return;
    const float* wc = w + 4 * c;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* x = gy + c;
    float s0, s1, s2;
    if (t0 == 0) s0 = cst[3 * c], s1 = cst[3 * c + 1], s2 = cst[3 * c + 2];
    else s0 = x[(size_t) (t0 - 3) * GROWS_C], s1 = x[(size_t) (t0 - 2) * GROWS_C], s2 = x[(size_t) (t0 - 1) * GROWS_C];
#pragma unroll 4
    for (int t = t0; t < t1; ++t) {
        const float xi = x[(size_t) t * GROWS_C];
        float a = s0 * w0;
        a = fmaf(s1, w1, a);
        a = fmaf(s2, w2, a);
        a = fmaf(xi, w3, a);
        s0 = s1, s1 = s2, s2 = xi;
        gc[(size_t) t * GCH_C + c] = silu(a);
    }
}
__global__ void k_gdp_conv_st(const float* __restrict__ gy, float* __restrict__ cst, int T) {   // (T >= 3)
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCH_C) return;
#pragma unroll
    for (int i = 0; i < 3; ++i) cst[3 * c + i] = gy[(size_t) (T - 3 + i) * GROWS_C + c];
}
// l2 norm of every token's q and k rows (k_l2n128's arithmetic): grid ((48 + 7) / 8, T)
__global__ void k_l2n_T(float* __restrict__ gc, float eps) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = blockIdx.y;
    if (r >= GHC + GR * GHC) return;
    float* p = gc + (size_t) t * GCH_C + (size_t) r * 128;
    float v[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = p[lane + 32 * j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) p[lane + 32 * j] = v[j] * sc;
}
// the delta steps of every token in order (k_gdp_core's arithmetic): S in registers for the whole chunk
// save (windows): S after each token t at save + t GHC GV GK (nullptr: none)
__global__ void __launch_bounds__(64) k_gdp_core_T(float* __restrict__ S, const float* __restrict__ gc, const float* __restrict__ gy,
                                                    const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ go, int T,
                                                    float* __restrict__ save = nullptr) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * 16 + (t >> 2), part = t & 3;
    __shared__ float kq[GR + 1][GK];
    __shared__ float vv[GR][GV];
    __shared__ float bab[GR + 1];
    float* Sh = S + (size_t) h * GV * GK + (size_t) j * GK + part * 32;
    float r[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] = Sh[i];
    const float dt = dtb[h], Ah = A[h];
    for (int tok = 0; tok < T; ++tok) {
        const float* conv = gc + (size_t) tok * GCH_C;
        const float* ba = gy + (size_t) tok * GROWS_C + GCH_C + GZ_C;
        __syncthreads();
        for (int i = t; i < GK; i += blockDim.x) {
            for (int s = 0; s < GR; ++s) kq[s][i] = conv[GQ_C + (s * GHC + h) * GK + i];
            kq[GR][i] = conv[h * GK + i];
        }
        for (int i = t; i < GR * GV; i += blockDim.x) vv[i / GV][i % GV] = conv[GQ_C + GKK_C + ((i / GV) * GHC + h) * GV + i % GV];
        if (t < GR) bab[t] = ba[t * GHC + h];
        if (t == GR) bab[GR] = ba[GR * GHC + h];
        __syncthreads();
        const float g = softplus(bab[GR] + dt) * Ah;
        const float dec = expf(g);
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll
        for (int s = 0; s < GR; ++s) {
            const float beta = sigm(bab[s]);
            const float* k = kq[s] + part * 32;
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) sk = fmaf(r[i], k[i], sk);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            const float d = (vv[s][j] - sk) * beta;
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
        }
        const float* q = kq[GR] + part * 32;
        float oq = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) oq = fmaf(r[i], q[i], oq);
        oq += __shfl_xor_sync(0xffffffffu, oq, 1);
        oq += __shfl_xor_sync(0xffffffffu, oq, 2);
        if (part == 0) go[(size_t) tok * GZ_C + h * GV + j] = oq * rsqrtf((float) GK);
        if (save) {
            float* sv = save + (size_t) tok * GHC * GV * GK + (size_t) h * GV * GK + (size_t) j * GK + part * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) sv[i] = r[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[i] = r[i];
}
// 19 Dec night: k_gdp_core_T's arithmetic (the same bits) with the next token's k, q, v, beta and decay loaded into registers while
// this token computes, two shared buffers and one barrier a token; beta and the decay computed once a block (threads 0..3)
__global__ void __launch_bounds__(64) k_gdp_core_T2(float* __restrict__ S, const float* __restrict__ gc, const float* __restrict__ gy,
                                                     const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ go, int T) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * 16 + (t >> 2), part = t & 3;
    __shared__ float kq[2][GR + 1][GK];
    __shared__ float vv[2][GR][GV];
    __shared__ float bd[2][GR + 1];   // beta of the 3 steps, then the decay exp(g)
    float* Sh = S + (size_t) h * GV * GK + (size_t) j * GK + part * 32;
    float r[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] = Sh[i];
    const float dt = dtb[h], Ah = A[h];
    // this thread's share of a token: kq values t + 64 m (m < 8), vv values t + 64 m (m < 3), the raw scalar t (t < 4)
    float pk[8], pv[3], ps = 0.f;
    auto fetch = [&](int tok) {
        const float* conv = gc + (size_t) tok * GCH_C;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int f = t + 64 * m, s = f / GK, i = f % GK;
            pk[m] = s < GR ? conv[GQ_C + (s * GHC + h) * GK + i] : conv[h * GK + i];
        }
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int f = t + 64 * m, s = f / GV, i = f % GV;
            pv[m] = conv[GQ_C + GKK_C + (s * GHC + h) * GV + i];
        }
        if (t <= GR) ps = gy[(size_t) tok * GROWS_C + GCH_C + GZ_C + t * GHC + h];
    };
    auto put = [&](int b) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int f = t + 64 * m;
            kq[b][f / GK][f % GK] = pk[m];
        }
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int f = t + 64 * m;
            vv[b][f / GV][f % GV] = pv[m];
        }
        if (t < GR) bd[b][t] = sigm(ps);
        if (t == GR) bd[b][GR] = expf(softplus(ps + dt) * Ah);
    };
    fetch(0);
    put(0);
    __syncthreads();
    for (int tok = 0; tok < T; ++tok) {
        const int b = tok & 1;
        if (tok + 1 < T) fetch(tok + 1);
        const float dec = bd[b][GR];
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll
        for (int s = 0; s < GR; ++s) {
            const float beta = bd[b][s];
            const float* k = kq[b][s] + part * 32;
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) sk = fmaf(r[i], k[i], sk);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            const float d = (vv[b][s][j] - sk) * beta;
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
        }
        const float* q = kq[b][GR] + part * 32;
        float oq = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) oq = fmaf(r[i], q[i], oq);
        oq += __shfl_xor_sync(0xffffffffu, oq, 1);
        oq += __shfl_xor_sync(0xffffffffu, oq, 2);
        if (part == 0) go[(size_t) tok * GZ_C + h * GV + j] = oq * rsqrtf((float) GK);
        if (tok + 1 < T) put(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[i] = r[i];
}
// the output of every token (k_gdp_out's arithmetic): grid T, 32 * GHC threads
__global__ void k_gdp_out_T(const float* __restrict__ go, const float* __restrict__ gy, const float* __restrict__ nw, float* __restrict__ gn, float eps) {
    const int tok = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    if (h >= GHC) return;
    const float* o = go + (size_t) tok * GZ_C;
    const float* z = gy + (size_t) tok * GROWS_C + GCH_C;
    const int i0 = h * GV + lane, i1 = i0 + 32;
    const float a = o[i0] * silu(z[i0]), b = o[i1] * silu(z[i1]);
    const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
    gn[(size_t) tok * GZ_C + i0] = a * sc * nw[i0];
    gn[(size_t) tok * GZ_C + i1] = b * sc * nw[i1];
}

// LayerNorm with bias of every token (k_layernorm's arithmetic): grid T, rows of n
__global__ void k_layernorm_T(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* y, int n, float eps) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = xr[i] - mean;
        v = fmaf(d, d, v);
    }
    const float sc = rsqrtf(block_sum(v, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * sc * w[i] + b[i];
}

// ------------------------------------------------------------------ MQA over a chunk
// K / V rows of every token (k_kv_store), the indexer's k (k_layernorm over 128 + k_idx_store): grid T, 256 threads
__global__ void k_kv_T(const float* __restrict__ ay, __half* __restrict__ K, __half* __restrict__ V, __half* __restrict__ Ki,
                       const float* __restrict__ ikw, const float* __restrict__ ikb, float eps, int p0, int* __restrict__ tab) {
    __shared__ float red[32];
    const int tok = blockIdx.x, i = threadIdx.x;
    if (tab && i == 0) tab[p0 + tok] = -1;   // (M5N_KVRAM: the position's slot in the ring forgotten)
    const float* a = ay + (size_t) tok * AROWS_C;
    const size_t pos = (size_t) p0 + tok;
    K[pos * HD + i] = __float2half(a[QHC * HD + i]);
    V[pos * HD + i] = __float2half(a[QHC * HD + HD + i]);
    // k_layernorm with 128 threads: here 256, the second half adds zeros (the same tree)
    const float x = i < ID ? a[QHC * HD + 2 * HD + i] : 0.f;
    const float mean = block_sum(i < ID ? x : 0.f, red) / ID;
    const float d = i < ID ? x - mean : 0.f;
    const float sc = rsqrtf(block_sum(fmaf(d, d, 0.f), red) / ID + eps);
    if (i < ID) Ki[pos * ID + i] = __float2half((x - mean) * sc * ikw[i] + ikb[i]);
}
// the indexer's scores of NQ queries (tokens t0 .. t0 + NQ of the chunk) over the keys 0 .. pos (each its own count); a warp a key,
// k_idx_score's arithmetic. q: [t][IH * ID], w: [t][IH]; score: [NQ][ctx]. grid (ceil(nmax / 8), NQ)
__global__ void k_idx_score_T(const float* __restrict__ q, const float* __restrict__ w, float wscale, const __half* __restrict__ Ki,
                              int p0, int t0, float* __restrict__ score, int ctx) {
    __shared__ float qs[IH * ID];
    const int qi = blockIdx.y, tok = t0 + qi;
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) qs[i] = q[(size_t) tok * IH * ID + i];
    __syncthreads();
    const int n = p0 + tok + 1;
    const int lane = threadIdx.x & 31, p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n) return;
    const __half* k = Ki + (size_t) p * ID;
    float kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kk[j] = __half2float(k[lane + 32 * j]);
    const float* wt = w + (size_t) tok * IH;
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d = fmaf(qs[h * ID + lane + 32 * j], kk[j], d);
        d = warp_sum(d);
        s = fmaf(fmaxf(d, 0.f), wt[h] * wscale, s);
    }
    if (lane == 0) score[(size_t) qi * ctx + p] = s;
}
// 19 Dec night: k_idx_score_T's scores (each pair's arithmetic unchanged: the same bits) with a warp's key row read once for
// IQB queries instead of once a query: a block IQB queries x 64 keys, a warp 8 keys one after another, each for its queries.
// grid (ceil(nmax / 64), ceil(NQ / IQB))
constexpr int IQB = 8;
__global__ void __launch_bounds__(256) k_idx_score_T2(const float* __restrict__ q, const float* __restrict__ w, float wscale,
                                                      const __half* __restrict__ Ki, int p0, int t0, int nq, float* __restrict__ score,
                                                      int ctx) {
    __shared__ float qs[IQB][IH * ID];
    __shared__ float ws[IQB][IH];
    const int q0 = blockIdx.y * IQB, nqb = min(IQB, nq - q0);
    for (int i = threadIdx.x; i < IQB * IH * ID; i += blockDim.x) {
        const int a = i / (IH * ID), b = i % (IH * ID);
        qs[a][b] = a < nqb ? q[(size_t) (t0 + q0 + a) * IH * ID + b] : 0.f;
    }
    if (threadIdx.x < IQB * IH) {
        const int a = threadIdx.x / IH, h = threadIdx.x % IH;
        ws[a][h] = a < nqb ? w[(size_t) (t0 + q0 + a) * IH + h] : 0.f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int nlast = p0 + t0 + q0 + nqb;   // keys past this one no query of the block sees
    for (int kk = 0; kk < 8; ++kk) {
        const int p = blockIdx.x * 64 + wp * 8 + kk;
        if (p >= nlast) break;
        const __half* k = Ki + (size_t) p * ID;
        float kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = __half2float(k[lane + 32 * j]);
        for (int a = 0; a < nqb; ++a) {
            const int tok = t0 + q0 + a;
            if (p >= p0 + tok + 1) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) d = fmaf(qs[a][h * ID + lane + 32 * j], kv[j], d);
                d = warp_sum(d);
                s = fmaf(fmaxf(d, 0.f), ws[a][h] * wscale, s);
            }
            if (lane == 0) score[(size_t) (q0 + a) * ctx + p] = s;
        }
    }
}
// 21 Dec: k_idx_score_T2's scores with a thread a key instead of a warp: the key's 128 values in registers (as floats), and the
// warp's arithmetic done in one thread in the same order, so the same bits: lane i's four products in j order
// (fmaf(q[i + 32j], k[i + 32j], d) from d = 0), then warp_sum's xor tree (16, 8, 4, 2, 1). The tree is a binary tree over the
// lanes in bit-reversed order, so the leaves are taken in that order and summed on a stack of 5 partial sums. No shuffles
// (T2: 20 a pair). The queries come from shared memory as float4 (a lane's four q values), the same for the whole warp.
// grid (ceil(nmax / IK3), ceil(NQ / IQ3)), IK3 threads
constexpr int IQ3 = 8, IK3 = 128;
__global__ void __launch_bounds__(IK3, 3) k_idx_score_T3(const float* __restrict__ q, const float* __restrict__ w, float wscale,
                                                         const __half* __restrict__ Ki, int p0, int t0, int nq,
                                                         float* __restrict__ score, int ctx) {
    __shared__ float4 qs[IQ3][IH][32];   // qs[a][h][i] = q_h[i], q_h[i + 32], q_h[i + 64], q_h[i + 96]
    __shared__ float ws[IQ3][IH];        // w_h * wscale (T2's product)
    const int q0 = blockIdx.y * IQ3, nqb = min(IQ3, nq - q0);
    for (int x = threadIdx.x; x < IQ3 * IH * 32; x += blockDim.x) {
        const int a = x / (IH * 32), h = (x / 32) % IH, i = x % 32;
        const float* qq = q + (size_t) (t0 + q0 + a) * IH * ID + h * ID + i;
        qs[a][h][i] = a < nqb ? make_float4(qq[0], qq[32], qq[64], qq[96]) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (threadIdx.x < IQ3 * IH) {
        const int a = threadIdx.x / IH, h = threadIdx.x % IH;
        ws[a][h] = a < nqb ? w[(size_t) (t0 + q0 + a) * IH + h] * wscale : 0.f;
    }
    __syncthreads();
    const int p = blockIdx.x * IK3 + threadIdx.x;
    if (p >= p0 + t0 + q0 + nqb) return;   // past every query of the block
    float kf[ID];
    {
        const uint4* k4 = reinterpret_cast<const uint4*>(Ki + (size_t) p * ID);
#pragma unroll
        for (int v = 0; v < ID / 8; ++v) {
            const uint4 u = k4[v];
            const uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&uu[e]));
                kf[8 * v + 2 * e] = f.x, kf[8 * v + 2 * e + 1] = f.y;
            }
        }
    }
    for (int a = 0; a < nqb; ++a) {
        if (p >= p0 + t0 + q0 + a + 1) continue;   // past this query's last key
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            float t0s = 0.f, t1s = 0.f, t2s = 0.f, t3s = 0.f, d = 0.f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int i = ((r & 1) << 4) | ((r & 2) << 2) | (r & 4) | ((r & 8) >> 2) | ((r & 16) >> 4);   // lane: r bit-reversed
                const float4 qv = qs[a][h][i];
                float v = 0.f;
                v = fmaf(qv.x, kf[i], v);
                v = fmaf(qv.y, kf[i + 32], v);
                v = fmaf(qv.z, kf[i + 64], v);
                v = fmaf(qv.w, kf[i + 96], v);
                // the xor tree: lanes i and i ^ 16 first (r, r + 1), then pairs of those (i ^ 8), ...
                if (!(r & 1)) { t0s = v; continue; }
                v = t0s + v;
                if (!(r & 2)) { t1s = v; continue; }
                v = t1s + v;
                if (!(r & 4)) { t2s = v; continue; }
                v = t2s + v;
                if (!(r & 8)) { t3s = v; continue; }
                v = t3s + v;
                if (!(r & 16)) { d = v; continue; }
                d = d + v;
            }
            s = fmaf(fmaxf(d, 0.f), ws[a][h], s);
        }
        score[(size_t) (q0 + a) * ctx + p] = s;
    }
}
// the ITOP largest of a query's n scores as a list of positions in ascending order (ties: the earlier positions first, as
// k_topk_flags): an 8-bit radix select of the order-preserving keys, then a block scan. One block of 1024 a query
__global__ void __launch_bounds__(1024) k_topk_list_T(const float* __restrict__ score, int ctx, int p0, int t0, int* __restrict__ list) {
    __shared__ unsigned hist[256];
    __shared__ unsigned pre_s, need_s;
    __shared__ int wcnt[32], wcnt2[32];
    const int qi = blockIdx.x, tok = t0 + qi, n = p0 + tok + 1;
    const float* sc = score + (size_t) qi * ctx;
    int* out = list + (size_t) tok * ITOP;
    if (threadIdx.x == 0) pre_s = 0, need_s = ITOP;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {   // the threshold's bytes from the top: count keys with the prefix by their next byte
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned pre = pre_s, mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const unsigned key = fkey(sc[p]);
            if ((key & mask) == pre) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the byte where the count from the top reaches need
            unsigned need = need_s, acc = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            pre_s = pre | ((unsigned) b << shift);
            need_s = need - acc;
        }
        __syncthreads();
    }
    const unsigned T = pre_s;
    const int quota = (int) need_s;   // how many keys equal to T go in (the earliest)
    // a block-wide scan in position order: keys > T all, keys == T the first `quota`
    int base_gt = 0, base_eq = 0;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int base = 0; base < n; base += blockDim.x) {
        const int p = base + threadIdx.x;
        const unsigned key = p < n ? fkey(sc[p]) : 0u;
        const bool gt = p < n && key > T, eq = p < n && key == T;
        const unsigned mg = __ballot_sync(0xffffffffu, gt), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wcnt[w] = __popc(mg), wcnt2[w] = __popc(me);
        __syncthreads();
        int bg = 0, be = 0, tg = 0, te = 0;
        for (int i = 0; i < 32; ++i) {
            if (i < w) bg += wcnt[i], be += wcnt2[i];
            tg += wcnt[i], te += wcnt2[i];
        }
        const int rg = base_gt + bg + __popc(mg & ((1u << lane) - 1u));
        const int re = base_eq + be + __popc(me & ((1u << lane) - 1u));
        // the list in position order: a selected position's place = the selected before it (gt before it + eq before it, capped)
        const bool take = gt || (eq && re < quota);
        // place = (gt positions before p) + min(eq positions before p, quota)
        const int place = rg + min(re, quota);
        if (take) out[place] = p;
        base_gt += tg, base_eq += te;
        __syncthreads();
    }
}
// 21 Dec: k_topk_list_T's lists (the same: the ITOP largest keys, ties at the threshold to the earlier positions, positions in
// ascending order) with one pass over a query's n scores instead of five (four radix passes with most keys on one or two bins'
// shared atomics, and the scan). A sample of TKS scores at evenly spaced positions gives a lower bound tlo: its R-th largest, R
// about twice the sample's share of ITOP. One pass copies the keys >= tlo with their positions, in position order, into the
// query's candidate rows (cand: [NQ] x (TKC keys, TKC positions)); k_topk_list_T's radix select and scan then run over the
// candidates. When at least ITOP keys are >= tlo, every key >= the ITOP-th largest is a candidate, so the list is the same; when
// the sample misleads (fewer than ITOP candidates, or more than TKC) the block does k_topk_list_T's work over all n scores, as it
// does for short rows (n < TKMIN).
constexpr int TKS = 2048, TKC = 16384, TKMIN = 16384;
// k_topk_list_T's body over key_at(i), i < n, writing pos_at(i) (one block of 1024)
template <class KeyAt, class PosAt>
__device__ __forceinline__ void tk_select_list(KeyAt key_at, PosAt pos_at, int n, int* __restrict__ out) {
    __shared__ unsigned hist[256];
    __shared__ unsigned pre_s, need_s;
    __shared__ int wcnt[32], wcnt2[32];
    if (threadIdx.x == 0) pre_s = 0, need_s = ITOP;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned pre = pre_s, mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const unsigned key = key_at(p);
            if ((key & mask) == pre) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned need = need_s, acc = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            pre_s = pre | ((unsigned) b << shift);
            need_s = need - acc;
        }
        __syncthreads();
    }
    const unsigned T = pre_s;
    const int quota = (int) need_s;
    int base_gt = 0, base_eq = 0;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int base = 0; base < n; base += blockDim.x) {
        const int p = base + threadIdx.x;
        const unsigned key = p < n ? key_at(p) : 0u;
        const bool gt = p < n && key > T, eq = p < n && key == T;
        const unsigned mg = __ballot_sync(0xffffffffu, gt), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wcnt[w] = __popc(mg), wcnt2[w] = __popc(me);
        __syncthreads();
        int bg = 0, be = 0, tg = 0, te = 0;
        for (int i = 0; i < 32; ++i) {
            if (i < w) bg += wcnt[i], be += wcnt2[i];
            tg += wcnt[i], te += wcnt2[i];
        }
        const int rg = base_gt + bg + __popc(mg & ((1u << lane) - 1u));
        const int re = base_eq + be + __popc(me & ((1u << lane) - 1u));
        if (gt || (eq && re < quota)) out[rg + min(re, quota)] = pos_at(p);
        base_gt += tg, base_eq += te;
        __syncthreads();
    }
}
__global__ void __launch_bounds__(1024) k_topk_list_T2(const float* __restrict__ score, int ctx, int p0, int t0, int* __restrict__ list,
                                                       unsigned* __restrict__ cand) {
    __shared__ unsigned smp[TKS];
    __shared__ int wc[8 * 32], we[8 * 32];
    __shared__ int tot_s[2];
    const int qi = blockIdx.x, tok = t0 + qi, n = p0 + tok + 1;
    const float* sc = score + (size_t) qi * ctx;
    int* out = list + (size_t) tok * ITOP;
    auto full_key = [sc](int p) { return fkey(sc[p]); };
    auto full_pos = [](int p) { return p; };
    if (n < TKMIN) {
        tk_select_list(full_key, full_pos, n, out);
        return;
    }
    for (int s = threadIdx.x; s < TKS; s += blockDim.x) smp[s] = fkey(sc[(int) ((long long) s * n / TKS)]);
    __syncthreads();
    for (int k = 2; k <= TKS; k <<= 1)   // a bitonic sort of the sample, ascending
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = threadIdx.x; t < TKS / 2; t += blockDim.x) {
                const int i = 2 * j * (t / j) + (t % j), l = i + j;
                const unsigned a = smp[i], b = smp[l];
                if ((a > b) == ((i & k) == 0)) smp[i] = b, smp[l] = a;
            }
            __syncthreads();
        }
    const int R = min(TKS, 2 * ((ITOP * TKS + n - 1) / n) + 8);
    const unsigned tlo = smp[TKS - R];
    unsigned* ck = cand + (size_t) qi * 2 * TKC;
    int* cp = reinterpret_cast<int*>(ck + TKC);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    // candidates: every key > tlo, and of the keys == tlo only the first ITOP by position (more can never be taken: when the
    // threshold is tlo, the quota is at most ITOP). A position's place = (keys > tlo before it) + min(keys == tlo before it, ITOP)
    int bgt = 0, beq = 0;
    bool ovf = false;
    for (int b0 = 0; b0 < n; b0 += 8 * 1024) {   // 8 rows of 1024 positions a step, in position order (row, warp, lane)
        unsigned kk[8], mg[8], me[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = b0 + j * 1024 + threadIdx.x;
            kk[j] = p < n ? fkey(sc[p]) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool in = b0 + j * 1024 + (int) threadIdx.x < n;
            mg[j] = __ballot_sync(0xffffffffu, in && kk[j] > tlo);
            me[j] = __ballot_sync(0xffffffffu, in && kk[j] == tlo);
        }
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < 8; ++j) wc[j * 32 + w] = __popc(mg[j]), we[j * 32 + w] = __popc(me[j]);
        __syncthreads();
        if (w < 2) {   // the 256 counts' exclusive scan (warp 0: > tlo, warp 1: == tlo): lane l takes entries 8l .. 8l + 7
            int* c = w ? we : wc;
            int v[8], s = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = c[lane * 8 + e], s += v[e];
            int incl = s;
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += u;
            }
            int ex = incl - s;
#pragma unroll
            for (int e = 0; e < 8; ++e) c[lane * 8 + e] = ex, ex += v[e];
            if (lane == 31) tot_s[w] = incl;
        }
        __syncthreads();
        const int tg = tot_s[0], te = tot_s[1];
        if (bgt + tg + min(beq + te, ITOP) > TKC) {
            ovf = true;
            break;
        }
        const unsigned lt = (1u << lane) - 1u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int G = bgt + wc[j * 32 + w] + __popc(mg[j] & lt), E = beq + we[j * 32 + w] + __popc(me[j] & lt);
            if (((mg[j] >> lane) & 1u) || (((me[j] >> lane) & 1u) && E < ITOP)) {
                const int r = G + min(E, ITOP);
                ck[r] = kk[j], cp[r] = b0 + j * 1024 + threadIdx.x;
            }
        }
        bgt += tg, beq += te;
        __syncthreads();
    }
    const int base = bgt + min(beq, ITOP);
    if (ovf || bgt + beq < ITOP) {
        tk_select_list(full_key, full_pos, n, out);
        return;
    }
    tk_select_list([ck](int i) { return ck[i]; }, [cp](int i) { return cp[i]; }, base, out);
}
// attention of every token's 8 heads over its keys (all positions 0 .. pos, or the ITOP of its list past ITOP): k_attn_f's
// arithmetic in position order. grid (QHC, T), 256 threads; s: scratch [T][QHC][ITOP]
__global__ void __launch_bounds__(256) k_attn_T(const float* __restrict__ ay, const __half* __restrict__ K, const __half* __restrict__ V,
                                                const int* __restrict__ list, int p0, float scale, float* __restrict__ ao) {
    __shared__ float qs[HD];
    __shared__ float red[32];
    __shared__ float s[ITOP];
    const int h = blockIdx.x, tok = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = p0 + tok + 1;
    const bool sel = n > ITOP;
    const int m = sel ? ITOP : n;
    const int* L = list + (size_t) tok * ITOP;
    qs[t] = ay[(size_t) tok * AROWS_C + h * HD + t];
    __syncthreads();
    float mx = -INFINITY;
    for (int i = w; i < m; i += 8) {
        const int p = sel ? L[i] : i;
        const __half* k = K + (size_t) p * HD;
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(qs[lane + 32 * j], __half2float(k[lane + 32 * j]), d);
        d = warp_sum(d) * scale;
        if (lane == 0) s[i] = d;
        mx = fmaxf(mx, d);
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = t; i < m; i += 256) {
        const float e = expf(s[i] - mx);
        s[i] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    float acc = 0.f;
    for (int i = 0; i < m; ++i) {
        const int p = sel ? L[i] : i;
        acc = fmaf(s[i], __half2float(V[(size_t) p * HD + t]), acc);
    }
    ao[(size_t) tok * QHC * HD + h * HD + t] = acc / sum;
}

// 19 Dec night: k_attn_T's bits with NH (2 or 4) of a token's query heads a block (MQA: one K/V head), so each key's K row and V row is read
// once for NH heads instead of once a head: the scores (a warp a key, k_attn_f's dot and shuffle tree a head), each head's max,
// its exp and sum (thread t: i = t, t + 256, ..., then block_sum), its V chain in list order. grid (QHC / NH, T), 256 threads
template <int NH>
__global__ void __launch_bounds__(256) k_attn_T4(const float* __restrict__ ay, const __half* __restrict__ K, const __half* __restrict__ V,
                                                 const int* __restrict__ list, int p0, float scale, float* __restrict__ ao) {

    __shared__ float qs[NH][HD];
    __shared__ float red[32];
    __shared__ float wmx[8][NH];
    __shared__ float s[NH][ITOP];
    const int h0 = blockIdx.x * NH, tok = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = p0 + tok + 1;
    const bool sel = n > ITOP;
    const int m = sel ? ITOP : n;
    const int* L = list + (size_t) tok * ITOP;
#pragma unroll
    for (int h = 0; h < NH; ++h) qs[h][t] = ay[(size_t) tok * AROWS_C + (h0 + h) * HD + t];
    __syncthreads();
    float mx[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) mx[h] = -INFINITY;
#pragma unroll 2
    for (int i = w; i < m; i += 8) {
        const int p = sel ? L[i] : i;
        const __half* k = K + (size_t) p * HD;
        float kv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = __half2float(k[lane + 32 * j]);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(qs[h][lane + 32 * j], kv[j], d);
            d = warp_sum(d) * scale;
            if (lane == 0) s[h][i] = d;
            mx[h] = fmaxf(mx[h], d);
        }
    }
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < NH; ++h) wmx[w][h] = mx[h];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        mx[h] = wmx[0][h];
        for (int i = 1; i < 8; ++i) mx[h] = fmaxf(mx[h], wmx[i][h]);
    }
    float sum[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        sum[h] = 0.f;
        for (int i = t; i < m; i += 256) {
            const float e = expf(s[h][i] - mx[h]);
            s[h][i] = e;
            sum[h] += e;
        }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) sum[h] = block_sum(sum[h], red);
    float acc[NH] = {};
#pragma unroll 4
    for (int i = 0; i < m; ++i) {
        const int p = sel ? L[i] : i;
        const float v = __half2float(V[(size_t) p * HD + t]);
#pragma unroll
        for (int h = 0; h < NH; ++h) acc[h] = fmaf(s[h][i], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) ao[(size_t) tok * QHC * HD + (h0 + h) * HD + t] = acc[h] / sum[h];
}

__device__ __forceinline__ __half2 as_h2(uint32_t u) { return *(__half2*) &u; }
// ------------------------------------------------------------------ 22 Dec: a chunk's attention as two tiled matrix products. k_attn_T4
// ran at ~1 TFLOPS (8 two-byte loads and a shuffle tree a key and head); these three take 9 ms a chunk of 2048 where it took 36.
// S [T][QHC][ITOP] is scratch, sum [T][QHC].
// 1. k_attn5_s: the scores. A tile = one token's 8 heads x 256 keys of its list, a step = 16 of the 256 dimensions: the keys' rows
//    widened into shared memory, a lane 8 heads x 2 keys. A score is one f32 chain over the dimensions (T4: 32 chains and a tree, so the
//    last bits differ; as exact). grid (ITOP / 256, T), 128 threads
// 2. k_attn5_e: each head's largest score, exp, the weights' sum (T4's arithmetic). grid (QHC, T), 256 threads
// 3. k_attn5_v: the V sums, one chain over all keys in the list's order (as T4's), a step = 16 keys' rows, a lane 8 heads x 2
//    dimensions. grid (T), 128 threads
constexpr int A5K = 256;
__global__ void __launch_bounds__(128) k_attn5_s(const float* __restrict__ ay, const __half* __restrict__ K, const int* __restrict__ list, int p0,
                                                   float scale, float* __restrict__ S) {
    static_assert(QHC == 8 && HD == 256, "k_attn5: 8 heads of 256");
    __shared__ __align__(16) float xs[16][QHC + 4];
    __shared__ __align__(16) float ws[16][A5K + 4];
    const int i0 = blockIdx.x * A5K, tok = blockIdx.y, t = threadIdx.x;
    const int n = p0 + tok + 1, m = n > ITOP ? ITOP : n;
    float* out = S + ((size_t) tok * QHC) * ITOP;
    if (i0 >= m) return;
    const float* qr = ay + (size_t) tok * AROWS_C + (t & 7) * HD + (t >> 3);
    const uint4* kr[2];
    uint4 a[2], b[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int i = i0 + t + 128 * r;
        kr[r] = (const uint4*) (K + (size_t) (i < m ? (n > ITOP ? list[(size_t) tok * ITOP + i] : i) : 0) * HD);
        a[r] = __ldg(kr[r]), b[r] = __ldg(kr[r] + 1);
    }
    float x = qr[0];
    float acc[8][2] = {};
    for (int s = 0; s < HD / 16; ++s) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t u[8] = {a[r].x, a[r].y, a[r].z, a[r].w, b[r].x, b[r].y, b[r].z, b[r].w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __half22float2(as_h2(u[j]));
                ws[2 * j][t + 128 * r] = f.x, ws[2 * j + 1][t + 128 * r] = f.y;
            }
        }
        xs[t >> 3][t & 7] = x;
        __syncthreads();
        if (s + 1 < HD / 16) {
#pragma unroll
            for (int r = 0; r < 2; ++r) a[r] = __ldg(kr[r] + 2 * s + 2), b[r] = __ldg(kr[r] + 2 * s + 3);
            x = qr[(s + 1) * 16];
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const float4 q0 = *(const float4*) &xs[d][0], q1 = *(const float4*) &xs[d][4];
            const float q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const float2 k = *(const float2*) &ws[d][2 * t];
#pragma unroll
            for (int h = 0; h < 8; ++h) acc[h][0] = fmaf(q[h], k.x, acc[h][0]), acc[h][1] = fmaf(q[h], k.y, acc[h][1]);
        }
    }
    const int i = i0 + 2 * t;
#pragma unroll
    for (int h = 0; h < 8; ++h) *(float2*) (out + (size_t) h * ITOP + i) = make_float2(i < m ? acc[h][0] * scale : -INFINITY, i + 1 < m ? acc[h][1] * scale : -INFINITY);
}
__global__ void __launch_bounds__(256) k_attn5_e(float* __restrict__ S, int p0, float* __restrict__ sum) {
    __shared__ float red[32];
    __shared__ float wm[8];
    const int h = blockIdx.x, tok = blockIdx.y, t = threadIdx.x, n = p0 + tok + 1, m = n > ITOP ? ITOP : n;
    float* s = S + ((size_t) tok * QHC + h) * ITOP;
    float v[ITOP / 256], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITOP / 256; ++i) v[i] = i * 256 + t < m ? s[i * 256 + t] : -INFINITY, mx = fmaxf(mx, v[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) wm[t >> 5] = mx;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, wm[i]);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < ITOP / 256; ++i) {
        const bool in = i * 256 + t < m;
        const float e = in ? expf(v[i] - mx) : 0.f;
        s[i * 256 + t] = e;
        if (in) a += e;
    }
    a = block_sum(a, red);
    if (t == 0) sum[(size_t) tok * QHC + h] = a;
}
__global__ void __launch_bounds__(128) k_attn5_v(const float* __restrict__ S, const float* __restrict__ sum, const __half* __restrict__ V,
                                                const int* __restrict__ list, int p0, float* __restrict__ ao) {
    __shared__ __align__(16) float xs[16][QHC + 4];
    __shared__ __align__(16) float ws[16][HD + 4];
    const int tok = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = p0 + tok + 1, m = n > ITOP ? ITOP : n, ns = (m + 15) / 16;
    const bool sel = n > ITOP;
    const float* e = S + ((size_t) tok * QHC) * ITOP;
    const int* L = list + (size_t) tok * ITOP;
    const int d0 = lane * 8;   // a thread's loads a step: 8 dimensions (16 B) of 4 keys' V rows
    auto pos = [&](int i) { return (size_t) (i < m ? (sel ? L[i] : i) : 0) * HD + d0; };
    uint4 a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = __ldg((const uint4*) (V + pos(w + 4 * j)));
    const int xh = t & 7, xk = t >> 3;
    float x = e[(size_t) xh * ITOP + xk];
    float acc[8][2] = {};
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(as_h2(a[j].x)), f1 = __half22float2(as_h2(a[j].y)), f2 = __half22float2(as_h2(a[j].z)), f3 = __half22float2(as_h2(a[j].w));
            float* q = &ws[w + 4 * j][d0];
            *(float4*) q = make_float4(f0.x, f0.y, f1.x, f1.y), *(float4*) (q + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        xs[xk][xh] = x;
        __syncthreads();
        if (s + 1 < ns) {
            const int i = (s + 1) * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = __ldg((const uint4*) (V + pos(i + w + 4 * j)));
            x = e[(size_t) xh * ITOP + i + xk];
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 q0 = *(const float4*) &xs[k][0], q1 = *(const float4*) &xs[k][4];
            const float q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            const float2 v = *(const float2*) &ws[k][2 * t];
#pragma unroll
            for (int h = 0; h < 8; ++h) acc[h][0] = fmaf(q[h], v.x, acc[h][0]), acc[h][1] = fmaf(q[h], v.y, acc[h][1]);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float su = sum[(size_t) tok * QHC + h];
        *(float2*) (ao + ((size_t) tok * QHC + h) * HD + 2 * t) = make_float2(acc[h][0] / su, acc[h][1] / su);
    }
}

// ------------------------------------------------------------------ the experts over a chunk: for each used expert u its picks (rows
// of the chunk's [t][TK] picks, in order), its half's place; the same block chains and shuffle tree as k_exp_up2 / k_exp_down2
// (DEC 1), each pick's output the token path's bits
struct PfExp {
    const uint8_t* const* base;   // [u] the half (a VRAM slot or a staging buffer)
    const int* ofs;               // [u] its first pick in rows, its count = ofs[u + 1] - ofs[u]
    const int* rows;              // picks (t * TK + k)
};
// a tile: expert u's picks [o0, o0 + n) (n <= the kernel's tile)
struct PfTile {
    int u, o0, n, pad;
};
// x of a tile in shared memory as [pick][block][36] (a block's 32 values contiguous, padded to 36: lane b's float4 reads hit 4
// distinct banks of its quarter warp), so a lane reads its block's x 4 values an instruction
constexpr int XP = 36;
// up: a block a tile of up to PT picks of one expert, its NW warps over all FEC rows; raw sums out (k_exp_up2's chain, scale and
// shuffle tree; relu2c when the down kernel stages them)
template <int PT, int NW>
__global__ void __launch_bounds__(NW * 32) k_exp_up_T(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ lat,
                                                      float* __restrict__ eh) {
    __shared__ __align__(16) float xs[PT * UPB * XP];
    const PfTile tl = tiles[t0 + blockIdx.x];   // blockIdx.y: the rows' part (see rspan)
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint8_t* base = E.base[tl.u];
    const int* rows = E.rows + tl.o0;
    for (int i = threadIdx.x; i < tl.n * LAT; i += blockDim.x) {   // coalesced reads, consecutive writes (pads skipped)
        const int pi = i / LAT, c = i % LAT;
        xs[(pi * UPB + (c >> 5)) * XP + (c & 31)] = lat[(size_t) (rows[pi] / TK) * LAT + c] * 0x1p100f;
    }
    __syncthreads();
    const bool on = lane < UPB;
    const int b = on ? lane : 0;
    int prow[PT];
#pragma unroll
    for (int pi = 0; pi < PT; ++pi) prow[pi] = pi < tl.n ? rows[pi] : 0;
    // rows: all FEC (a chunk's many tiles), or a gridDim.y-th of them a block (a window's few tiles: more blocks)
    const int rspan = FEC / gridDim.y, rbeg = blockIdx.y * rspan;
    for (int r = rbeg + wp; r < rbeg + rspan; r += NW) {
        float wv[32];
        uint32_t e = 0;
        if (on) {
            const uint4 q = __ldg((const uint4*) base + (size_t) r * UPB + b);
            e = __ldg(base + UP_QS + (size_t) r * UPB + b);
            const uint32_t ww[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t x = ww[k];
                wv[8 * k + 0] = nib_f32<0>(x), wv[8 * k + 1] = nib_f32<4>(x), wv[8 * k + 2] = nib_f32<8>(x), wv[8 * k + 3] = nib_f32<12>(x);
                wv[8 * k + 4] = nib_f32<16>(x), wv[8 * k + 5] = nib_f32<20>(x), wv[8 * k + 6] = nib_f32<24>(x), wv[8 * k + 7] = nib_f32<28>(x);
            }
        }
        const float scl = __uint_as_float((e + 26u) << 23);
#pragma unroll
        for (int p0 = 0; p0 < PT; p0 += 4) {   // 4 picks' chains interleaved (each chain in its own order: the same bits)
            if (p0 >= tl.n) break;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            if (on) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 lo[4], hi[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float* xq = xs + ((p0 + q) * UPB + b) * XP;
                        lo[q] = *(const float4*) (xq + 4 * k);
                        hi[q] = *(const float4*) (xq + 16 + 4 * k);
                    }
                    // mx_dot_reg<1>'s order: byte i of word k: low nibble x[4k + i], high x[4k + i + 16]
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        s[q] = fmaf(wv[8 * k + 0], lo[q].x, s[q]), s[q] = fmaf(wv[8 * k + 1], hi[q].x, s[q]);
                        s[q] = fmaf(wv[8 * k + 2], lo[q].y, s[q]), s[q] = fmaf(wv[8 * k + 3], hi[q].y, s[q]);
                        s[q] = fmaf(wv[8 * k + 4], lo[q].z, s[q]), s[q] = fmaf(wv[8 * k + 5], hi[q].z, s[q]);
                        s[q] = fmaf(wv[8 * k + 6], lo[q].w, s[q]), s[q] = fmaf(wv[8 * k + 7], hi[q].w, s[q]);
                    }
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) s[q] = s[q] * scl;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) s[q] = warp_sum(s[q]);
            if (lane == 0)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (p0 + q < tl.n) eh[(size_t) prow[p0 + q] * FEC + r] = s[q];
        }
    }
}
// down: a block a tile of up to PT picks of one expert (x = relu2c(the up sums) 2^100 times, [pick][64 blocks][36]), its NW warps
// over all LAT rows; lane l the blocks l and l + 32 (k_exp_down2's chains, scales, sum and shuffle tree)
template <int PT, int NW>
__global__ void __launch_bounds__(NW * 32) k_exp_down_T(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ eh,
                                                        const float* __restrict__ wsel, float* __restrict__ ey) {
    extern __shared__ __align__(16) float xs[];   // PT * DNB * XP floats
    const PfTile tl = tiles[t0 + blockIdx.x];   // blockIdx.y: the rows' part (see rspan)
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const int* rows = E.rows + tl.o0;
    for (int i = threadIdx.x; i < tl.n * FEC; i += blockDim.x) {
        const int pi = i / FEC, c = i % FEC;
        xs[(pi * DNB + (c >> 5)) * XP + (c & 31)] = relu2c(eh[(size_t) rows[pi] * FEC + c]) * 0x1p100f;
    }
    __syncthreads();
    int prow[PT];
    float pw[PT];
#pragma unroll
    for (int pi = 0; pi < PT; ++pi) {
        prow[pi] = pi < tl.n ? rows[pi] : 0;
        pw[pi] = pi < tl.n ? wsel[prow[pi]] : 0.f;
    }
    const int rspan = LAT / gridDim.y, rbeg = blockIdx.y * rspan;
    for (int r = rbeg + wp; r < rbeg + rspan; r += NW) {
        float wa[32], wb[32];
        const uint4 qa = __ldg((const uint4*) base + (size_t) r * DNB + lane), qb = __ldg((const uint4*) base + (size_t) r * DNB + lane + 32);
        const uint32_t ea = __ldg(base + DN_QS + (size_t) r * DNB + lane), eb = __ldg(base + DN_QS + (size_t) r * DNB + lane + 32);
        {
            const uint32_t w1[4] = {qa.x, qa.y, qa.z, qa.w}, w2[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t x = w1[k];
                wa[8 * k + 0] = nib_f32<0>(x), wa[8 * k + 1] = nib_f32<4>(x), wa[8 * k + 2] = nib_f32<8>(x), wa[8 * k + 3] = nib_f32<12>(x);
                wa[8 * k + 4] = nib_f32<16>(x), wa[8 * k + 5] = nib_f32<20>(x), wa[8 * k + 6] = nib_f32<24>(x), wa[8 * k + 7] = nib_f32<28>(x);
                x = w2[k];
                wb[8 * k + 0] = nib_f32<0>(x), wb[8 * k + 1] = nib_f32<4>(x), wb[8 * k + 2] = nib_f32<8>(x), wb[8 * k + 3] = nib_f32<12>(x);
                wb[8 * k + 4] = nib_f32<16>(x), wb[8 * k + 5] = nib_f32<20>(x), wb[8 * k + 6] = nib_f32<24>(x), wb[8 * k + 7] = nib_f32<28>(x);
            }
        }
        const float sa = __uint_as_float((ea + 26u) << 23), sb = __uint_as_float((eb + 26u) << 23);
#pragma unroll
        for (int p0 = 0; p0 < PT; p0 += 2) {   // 2 picks x 2 chains interleaved (each chain in its own order: the same bits)
            if (p0 >= tl.n) break;
            float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 alo[2], ahi[2], blo[2], bhi[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float* xa = xs + ((p0 + q) * DNB + lane) * XP;
                    const float* xb = xs + ((p0 + q) * DNB + lane + 32) * XP;
                    alo[q] = *(const float4*) (xa + 4 * k), ahi[q] = *(const float4*) (xa + 16 + 4 * k);
                    blo[q] = *(const float4*) (xb + 4 * k), bhi[q] = *(const float4*) (xb + 16 + 4 * k);
                }
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    s1[q] = fmaf(wa[8 * k + 0], alo[q].x, s1[q]), s1[q] = fmaf(wa[8 * k + 1], ahi[q].x, s1[q]);
                    s1[q] = fmaf(wa[8 * k + 2], alo[q].y, s1[q]), s1[q] = fmaf(wa[8 * k + 3], ahi[q].y, s1[q]);
                    s1[q] = fmaf(wa[8 * k + 4], alo[q].z, s1[q]), s1[q] = fmaf(wa[8 * k + 5], ahi[q].z, s1[q]);
                    s1[q] = fmaf(wa[8 * k + 6], alo[q].w, s1[q]), s1[q] = fmaf(wa[8 * k + 7], ahi[q].w, s1[q]);
                    s2[q] = fmaf(wb[8 * k + 0], blo[q].x, s2[q]), s2[q] = fmaf(wb[8 * k + 1], bhi[q].x, s2[q]);
                    s2[q] = fmaf(wb[8 * k + 2], blo[q].y, s2[q]), s2[q] = fmaf(wb[8 * k + 3], bhi[q].y, s2[q]);
                    s2[q] = fmaf(wb[8 * k + 4], blo[q].z, s2[q]), s2[q] = fmaf(wb[8 * k + 5], bhi[q].z, s2[q]);
                    s2[q] = fmaf(wb[8 * k + 6], blo[q].w, s2[q]), s2[q] = fmaf(wb[8 * k + 7], bhi[q].w, s2[q]);
                }
            }
            float s[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                s[q] = s1[q] * sa;
                s[q] += s2[q] * sb;
                s[q] = warp_sum(s[q]);
            }
            if (lane == 0)
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    if (p0 + q < tl.n) ey[(size_t) prow[p0 + q] * LAT + r] = s[q] * pw[p0 + q];
        }
    }
}


// ------------------------------------------------------------------ phase 3b (19 Dec): the chunk's experts as a GEMM. A block: up to 32
// picks of one expert (a tile) x 64 rows of its half; K in steps of one MXFP4 block (32): the picks' x and the rows' weights
// (decoded once, value = e2m1 x its block's scale) in shared memory, each thread 2 picks x 4 rows in registers. The sums run
// over K straight in f32 (not the token path's per-block chains and shuffle tree): close to it, not its bits (KL checks it).
constexpr int GBM = 32, GBN = 64, GBK = 32;
template <bool UP>
__global__ void __launch_bounds__(256) k_moe_gemm(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ xin,
                                                  const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) float xs[GBK][GBM + 4];
    __shared__ __align__(16) float ws[GBK][GBN + 4];
    __shared__ float lut[16];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * GBN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    if (tid < 16) lut[tid] = kMx[tid];
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const uint8_t* qsb = base;
    const uint8_t* scb = base + (UP ? UP_QS : DN_QS);
    const int* rows = E.rows + tl.o0;
    // this thread's x loads: pick lp = tid / 32 + 8 i, k = tid % 32
    const int lk = tid & 31;
    int xrow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = (tid >> 5) + 8 * i;
        xrow[i] = p < tl.n ? (UP ? rows[p] / TK : rows[p]) : -1;
    }
    // this thread's weight loads: row wr = tid / 4 of the tile, word ww = tid % 4 (8 nibbles)
    const int wr = tid >> 2, ww = tid & 3;
    float acc[2][4] = {};
    for (int kb = 0; kb < NB; ++kb) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = (tid >> 5) + 8 * i;
            xs[lk][p] = xrow[i] >= 0 ? xin[(size_t) xrow[i] * K + kb * 32 + lk] : 0.f;
        }
        {
            const size_t r = (size_t) (n0 + wr);
            const uint32_t q = __ldg((const uint32_t*) (qsb + (r * NB + kb) * 16) + ww);
            const float sc = e8m0_half(__ldg(scb + r * NB + kb));
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (q >> (8 * b)) & 0xff;
                ws[4 * ww + b][wr] = lut[byte & 15] * sc;
                ws[4 * ww + b + 16][wr] = lut[byte >> 4] * sc;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < GBK; ++kk) {
            const float2 a = *(const float2*) &xs[kk][ty * 2];
            const float4 b = *(const float4*) &ws[kk][tx * 4];
            acc[0][0] = fmaf(a.x, b.x, acc[0][0]), acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
            acc[0][2] = fmaf(a.x, b.z, acc[0][2]), acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
            acc[1][0] = fmaf(a.y, b.x, acc[1][0]), acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a.y, b.z, acc[1][2]), acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = ty * 2 + i;
        if (p >= tl.n) continue;
        const int pick = rows[p];
        float* o = out + (size_t) pick * NOUT + n0 + tx * 4;
        if (UP) {
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = relu2c(acc[i][j]);
        } else {
            const float w = wsel[pick];
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = acc[i][j] * w;
        }
    }
}

// ------------------------------------------------------------------ phase 3c (19 Dec night): k_moe_gemm2, the same sums as k_moe_gemm
// (one f32 chain an output over K in order, the same weight values: the same bits) with more work a thread: 256 threads, a tile =
// up to 32 picks x 256 rows, K in steps of 16 (half an MXFP4 block: its low nibbles, then its high ones). A warp = 8 picks x 128
// rows (a lane 8 picks x 4 rows: 32 sums), its picks' x read as broadcasts. The next step's weights and x are loaded into
// registers while this step computes. A warp whose 8 picks all lie past the tile's end only loads and waits, so a tile of n picks
// costs about ceil(n / 8) / 4 of a full one in arithmetic.
constexpr int G2M = 32, G2N = 256, G2K = 16;
// (20 Dec: BN = 256 rows and 256 threads, or 128 and 128: twice the blocks for DOWN's 768 rows, the same sums)
template <bool UP, int BN = G2N>
__global__ void __launch_bounds__(BN, BN == 256 ? 3 : 6) k_moe_gemm2(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ xin,
                                                      const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NS = 2 * NB, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) float xs[G2K][G2M + 4];
    __shared__ __align__(16) float ws[G2K][BN + 4];
    __shared__ float lut[16];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pg = warp & 3, rc = (warp >> 2) * 128 + lane * 4;   // this thread's picks pg*8 .. +7, its rows rc .. rc+3 of the tile
    const bool act = pg * 8 < tl.n;
    if (tid < 16) lut[tid] = kMx[tid];
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const size_t r = (size_t) (n0 + tid);   // this thread's weight row (all 16 k of a step)
    const uint4* qrow = (const uint4*) (base + r * NB * 16);
    const uint8_t* srow = base + (UP ? UP_QS : DN_QS) + r * NB;
    const int* rows = E.rows + tl.o0;
    // this thread's x loads: XV values of a pick's 16 k a step (BN 256: 2, 128: 4)
    constexpr int XV = G2M * G2K / BN, XT = G2K / XV;
    const int xp = tid / XT, xk = (tid % XT) * XV;
    const float* xrow = xp < tl.n ? xin + (size_t) (UP ? rows[xp] / TK : rows[xp]) * K + xk : nullptr;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    float xv[XV] = {};
    auto ldx = [&](const float* p) {
        if constexpr (XV == 4) {
            const float4 v = __ldg((const float4*) p);
            xv[0] = v.x, xv[1] = v.y, xv[2] = v.z, xv[3] = v.w;
        } else {
            const float2 v = __ldg((const float2*) p);
            xv[0] = v.x, xv[1] = v.y;
        }
    };
    if (xrow) ldx(xrow);
    float acc[8][4] = {};
    for (int s = 0; s < NS; ++s) {
        __syncthreads();
        {
            const int sh = (s & 1) * 4;   // even step: the block's low nibbles (k 0..15), odd: the high ones (k 16..31)
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = lut[(w4[j] >> (8 * b + sh)) & 15] * sc;
#pragma unroll
            for (int i = 0; i < XV; ++i) xs[xk + i][xp] = xv[i];
        }
        __syncthreads();
        if (s + 1 < NS) {
            if (s & 1) {
                q = __ldg(qrow + (s + 1) / 2);
                sc = e8m0_half(__ldg(srow + (s + 1) / 2));
            }
            if (xrow) ldx(xrow + (s + 1) * G2K);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const float4 a0 = *(const float4*) &xs[kk][pg * 8];
                const float4 a1 = *(const float4*) &xs[kk][pg * 8 + 4];
                const float4 w = *(const float4*) &ws[kk][rc];
                const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i][0] = fmaf(a[i], w.x, acc[i][0]);
                    acc[i][1] = fmaf(a[i], w.y, acc[i][1]);
                    acc[i][2] = fmaf(a[i], w.z, acc[i][2]);
                    acc[i][3] = fmaf(a[i], w.w, acc[i][3]);
                }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        float4 o;
        if (UP) {
            o = make_float4(relu2c(acc[i][0]), relu2c(acc[i][1]), relu2c(acc[i][2]), relu2c(acc[i][3]));
        } else {
            const float w = wsel[pick];
            o = make_float4(acc[i][0] * w, acc[i][1] * w, acc[i][2] * w, acc[i][3] * w);
        }
        *(float4*) (out + (size_t) pick * NOUT + n0 + rc) = o;
    }
}

// 22 Dec: k_moe_gemm2's DOWN without the zeros. relu^2 leaves ~86 % of an expert's hidden units exactly 0 (measured on 4k of code: 14 %
// not zero, 30 % where any of 4 picks of a tile is not), and 0 . w adds nothing to a chain: the same bits. A warp = 4 picks x all 256
// rows of the tile, so one lane's test is every lane's: a k whose 4 picks are all 0 costs the test. A lane's 8 rows are two runs
// of 4, 128 apart (a load's 32 lanes then touch every shared bank evenly)
__global__ void __launch_bounds__(256, 3) k_moe_dn0(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ xin,
                                                    const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32, NS = 2 * NB;
    __shared__ __align__(16) float xs[G2K][G2M + 4];
    __shared__ __align__(16) float ws[G2K][G2N + 4];
    __shared__ float lut[16];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const int r0 = lane * 4, r1 = r0 + 128;
    const bool act = pg * 4 < tl.n;
    if (tid < 16) lut[tid] = kMx[tid];
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const size_t r = (size_t) (n0 + tid);
    const uint4* qrow = (const uint4*) (base + r * NB * 16);
    const uint8_t* srow = base + DN_QS + r * NB;
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 3, xk = (tid & 7) * 2;
    const float* xrow = xp < tl.n ? xin + (size_t) rows[xp] * K + xk : nullptr;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    float2 xv = make_float2(0.f, 0.f);
    if (xrow) xv = __ldg((const float2*) xrow);
    float acc[4][8] = {};
    for (int s = 0; s < NS; ++s) {
        __syncthreads();
        {
            const int sh = (s & 1) * 4;
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = lut[(w4[j] >> (8 * b + sh)) & 15] * sc;
            xs[xk][xp] = xv.x, xs[xk + 1][xp] = xv.y;
        }
        __syncthreads();
        if (s + 1 < NS) {
            if (s & 1) q = __ldg(qrow + (s + 1) / 2), sc = e8m0_half(__ldg(srow + (s + 1) / 2));
            if (xrow) xv = __ldg((const float2*) (xrow + (s + 1) * G2K));
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 u = *(const uint4*) &xs[kk][pg * 4];
                if ((u.x | u.y | u.z | u.w) == 0) continue;
                const float a[4] = {__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)};
                const float4 v0 = *(const float4*) &ws[kk][r0], v1 = *(const float4*) &ws[kk][r1];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0] = fmaf(a[i], v0.x, acc[i][0]), acc[i][1] = fmaf(a[i], v0.y, acc[i][1]);
                    acc[i][2] = fmaf(a[i], v0.z, acc[i][2]), acc[i][3] = fmaf(a[i], v0.w, acc[i][3]);
                    acc[i][4] = fmaf(a[i], v1.x, acc[i][4]), acc[i][5] = fmaf(a[i], v1.y, acc[i][5]);
                    acc[i][6] = fmaf(a[i], v1.z, acc[i][6]), acc[i][7] = fmaf(a[i], v1.w, acc[i][7]);
                }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = pg * 4 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        const float w = wsel[pick];
        float* o = out + (size_t) pick * LAT + n0;
        *(float4*) (o + r0) = make_float4(acc[i][0] * w, acc[i][1] * w, acc[i][2] * w, acc[i][3] * w);
        *(float4*) (o + r1) = make_float4(acc[i][4] * w, acc[i][5] * w, acc[i][6] * w, acc[i][7] * w);
    }
}
// 22 Dec evening: k_moe_dn0 on the column layout of M5N_DNCOL (m5n_kern.cuh), the same bits
__global__ void __launch_bounds__(256, 3) k_moe_dn0c(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ xin,
                                                    const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32, NS = 2 * NB;
    __shared__ __align__(16) float xs[G2K][G2M + 4];
    __shared__ __align__(16) float ws[G2K][G2N + 4];
    __shared__ float lut[16];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const int r0 = lane * 4, r1 = r0 + 128;
    const bool act = pg * 4 < tl.n;
    if (tid < 16) lut[tid] = kMx[tid];
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const int part = lane, cg = tid >> 5;   // a thread the 8 rows 8 part .. 8 part + 7 of the columns cg and cg + 8 of a step's 16
    const uint32_t* cq = (const uint32_t*) (base + n0 / 2) + part;
    const uint2* cs = (const uint2*) (base + DN_QS + n0) + part;
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 3, xk = (tid & 7) * 2;
    const float* xrow = xp < tl.n ? xin + (size_t) rows[xp] * K + xk : nullptr;
    uint32_t q0 = __ldg(cq + cg * DNW), q1 = __ldg(cq + (cg + 8) * DNW);
    uint2 ev = __ldg(cs);
    float2 xv = make_float2(0.f, 0.f);
    if (xrow) xv = __ldg((const float2*) xrow);
    float acc[4][8] = {};
    for (int s = 0; s < NS; ++s) {
        __syncthreads();
        {
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // row 8 part + j lies at 32 j + part: no bank conflicts
                const float sc = e8m0_half((uint8_t) ((j < 4 ? ev.x : ev.y) >> (8 * (j & 3))));
                ws[cg][32 * j + part] = lut[(q0 >> (4 * j)) & 15] * sc;
                ws[cg + 8][32 * j + part] = lut[(q1 >> (4 * j)) & 15] * sc;
            }
            xs[xk][xp] = xv.x, xs[xk + 1][xp] = xv.y;
        }
        __syncthreads();
        if (s + 1 < NS) {
            const uint32_t* cn = cq + (size_t) ((s + 1) * 16 + cg) * DNW;
            q0 = __ldg(cn), q1 = __ldg(cn + 8 * DNW);
            if (s & 1) ev = __ldg(cs + (size_t) ((s + 1) / 2) * DNW);
            if (xrow) xv = __ldg((const float2*) (xrow + (s + 1) * G2K));
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 u = *(const uint4*) &xs[kk][pg * 4];
                if ((u.x | u.y | u.z | u.w) == 0) continue;
                const float a[4] = {__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)};
                const float4 v0 = *(const float4*) &ws[kk][r0], v1 = *(const float4*) &ws[kk][r1];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0] = fmaf(a[i], v0.x, acc[i][0]), acc[i][1] = fmaf(a[i], v0.y, acc[i][1]);
                    acc[i][2] = fmaf(a[i], v0.z, acc[i][2]), acc[i][3] = fmaf(a[i], v0.w, acc[i][3]);
                    acc[i][4] = fmaf(a[i], v1.x, acc[i][4]), acc[i][5] = fmaf(a[i], v1.y, acc[i][5]);
                    acc[i][6] = fmaf(a[i], v1.z, acc[i][6]), acc[i][7] = fmaf(a[i], v1.w, acc[i][7]);
                }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = pg * 4 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        const float w = wsel[pick];
        float* o = out + (size_t) pick * LAT + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[8 * (4 * (lane & 7) + j) + (lane >> 3)] = acc[i][j] * w, o[8 * (4 * (lane & 7) + j) + (lane >> 3) + 4] = acc[i][4 + j] * w;
    }
}


// 21 Dec (night), fast reading (M5N_PF_HALF): k_moe_gemm2 in half2. The pair is two values of K, 16 apart: a byte of an MXFP4 block
// holds nibbles k and k + 16, so one lookup (256 bytes -> half2) and one multiply decode both, the picks' x are paired the same way,
// and every multiply-add of k_moe_gemm2 does two: a step is a whole block (K 32), each output is two f16 chains (k 0..15 and 16..31
// of the blocks), added into f32 every FL blocks and at the end. Weights are exact in f16 (e2m1 x 2^e, down to 2^-24); x and the
// running sums round to f16. xin, and UP's out, are f16 (relu2c <= 256)
template <bool UP, int FL = 8>
__global__ void __launch_bounds__(G2N, 3) k_moe_half(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin,
                                                     const float* __restrict__ wsel, void* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pg = warp & 3, rc = (warp >> 2) * 128 + lane * 4;   // this thread's picks pg*8 .. +7, its rows rc .. rc+3 of the tile
    const bool act = pg * 8 < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const size_t r = (size_t) (n0 + tid);
    const uint4* qrow = (const uint4*) (base + r * NB * 16);
    const uint8_t* srow = base + (UP ? UP_QS : DN_QS) + r * NB;
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 3, xk = (tid & 7) * 2;   // this thread's x: pick xp, k = xk, xk + 1 and 16 further
    const __half2* xrow = xp < tl.n ? (const __half2*) (xin + (size_t) (UP ? rows[xp] / TK : rows[xp]) * K + xk) : nullptr;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    uint32_t x0 = 0, x1 = 0;
    if (xrow) x0 = __ldg((const uint32_t*) xrow), x1 = __ldg((const uint32_t*) (xrow + 8));
    float sum[8][4];
    __half2 acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = __floats2half2_rn(0.f, 0.f), sum[i][j] = 0.f;
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
            const __half2 sc2 = __float2half2_rn(sc);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0 & 0xffff) | (x1 << 16);
            xw[G2M + 4] = (x0 >> 16) | (x1 & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            q = __ldg(qrow + s + 1);
            sc = e8m0_half(__ldg(srow + s + 1));
            if (xrow) x0 = __ldg((const uint32_t*) (xrow + (s + 1) * 16)), x1 = __ldg((const uint32_t*) (xrow + (s + 1) * 16 + 8));
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * 8];
                const uint4 a1 = *(const uint4*) &xs[kk][pg * 8 + 4];
                const uint4 w = *(const uint4*) &ws[kk][rc];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if ((s + 1) % FL == 0 || s + 1 == NB) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __half22float2(acc[i][j]);
                        sum[i][j] += f.x + f.y;
                        acc[i][j] = __floats2half2_rn(0.f, 0.f);
                    }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        const size_t o = (size_t) pick * NOUT + n0 + rc;
        if (UP) {
            uint2 h;
            *(__half2*) &h.x = __floats2half2_rn(relu2c(sum[i][0]), relu2c(sum[i][1]));
            *(__half2*) &h.y = __floats2half2_rn(relu2c(sum[i][2]), relu2c(sum[i][3]));
            *(uint2*) ((__half*) out + o) = h;
        } else {
            const float w = wsel[pick];
            *(float4*) ((float*) out + o) = make_float4(sum[i][0] * w, sum[i][1] * w, sum[i][2] * w, sum[i][3] * w);
        }
    }
}

// 21 Dec (night), fast reading (M5N_PF_HALF): k_attn_T4 in half2 pairs of heads, all 8 heads of a token in one block and each key's
// K and V row read once. A warp takes 8 keys at a time by itself: a lane holds 8 dimensions (one 16 B load of a row), the dots of the
// 8 keys x 4 head pairs are summed over the warp in one 32 x 32 transpose-and-add (31 shuffles for the 64 scores), each lane then has
// one key's scores of one head pair, a running softmax (the largest score so far; the sums so far scaled down when it grows) gives
// the weights, and the V rows are added at once: no score table, no second pass. The 8 warps' parts are joined at the end.
// f16: queries, dots, weights, the V sums of a warp's 256 keys; f32: scores after the dot, exp, the weights' sums, the join.
// grid (T), 256 threads
__global__ void __launch_bounds__(256) k_attn_H(const float* __restrict__ ay, const __half* __restrict__ K, const __half* __restrict__ V,
                                                const int* __restrict__ list, int p0, float scale, float* __restrict__ ao) {
    static_assert(QHC == 8 && HD == 256, "k_attn_H: 8 heads of 256");
    __shared__ __align__(16) uint32_t wsh[8][8][4];   // [warp][key][head pair]
    __shared__ __align__(16) float2 gm[8][4], gs[8][4];
    __shared__ __align__(16) __half2 osh[8][HD];
    const int tok = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int n = p0 + tok + 1, m = n > ITOP ? ITOP : n;
    const bool sel = n > ITOP;
    const int* L = list + (size_t) tok * ITOP;
    const int pr = lane >> 3, u0 = lane & 7;   // the cell this lane ends up with: head pair, key
    __half2 q[8][4], acc[8][4];
    {
        const float* qr = ay + (size_t) tok * AROWS_C + lane * 8;
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j][p] = __floats2half2_rn(qr[(size_t) (2 * p) * HD + j], qr[(size_t) (2 * p + 1) * HD + j]), acc[j][p] = as_h2(0u);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY, sm0 = 0.f, sm1 = 0.f;
    for (int i0 = w * 8; i0 < m; i0 += 64) {
        int pos[8];
        if (sel) {
            const int4 a = __ldg((const int4*) (L + i0)), b = __ldg((const int4*) (L + i0 + 4));
            pos[0] = a.x, pos[1] = a.y, pos[2] = a.z, pos[3] = a.w, pos[4] = b.x, pos[5] = b.y, pos[6] = b.z, pos[7] = b.w;
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) pos[u] = min(i0 + u, m - 1);   // (a key past the end: its score is dropped below)
        }
        uint4 kr[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) kr[u] = __ldg((const uint4*) (K + (size_t) pos[u] * HD + lane * 8));
        __half2 x[32];   // [pair * 8 + key]
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t k4[4] = {kr[u].x, kr[u].y, kr[u].z, kr[u].w};
            __half2 d[4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t kw = k4[j >> 1];
                const __half2 kd = __half2half2(j & 1 ? __high2half(as_h2(kw)) : __low2half(as_h2(kw)));
#pragma unroll
                for (int p = 0; p < 4; ++p) d[p] = j ? __hfma2(q[j][p], kd, d[p]) : __hmul2(q[j][p], kd);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) x[p * 8 + u] = d[p];
        }
        uint4 vr[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) vr[u] = __ldg((const uint4*) (V + (size_t) pos[u] * HD + lane * 8));
        // the transpose-and-add: after the step of o, a lane keeps the cells whose bit o is its own
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const bool hi = lane & o;
#pragma unroll
            for (int c = 0; c < o; ++c) {
                const __half2 mine = hi ? x[c + o] : x[c];
                __half2 send = hi ? x[c] : x[c + o];
                *(uint32_t*) &send = __shfl_xor_sync(0xffffffffu, *(uint32_t*) &send, o);
                x[c] = __hadd2(mine, send);
            }
        }
        const float2 sf = __half22float2(x[0]);
        const bool in = i0 + u0 < m;
        const float s0 = in ? sf.x * scale : -INFINITY, s1 = in ? sf.y * scale : -INFINITY;
        float n0 = fmaxf(mx0, s0), n1 = fmaxf(mx1, s1);
#pragma unroll
        for (int o = 4; o; o >>= 1) n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, o)), n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, o));
        const float e0 = expf(s0 - n0), e1 = expf(s1 - n1);
        if (__any_sync(0xffffffffu, n0 > mx0 || n1 > mx1)) {
            const float f0 = expf(mx0 - n0), f1 = expf(mx1 - n1);
            sm0 *= f0, sm1 *= f1;
            const __half2 fh = __floats2half2_rn(f0, f1);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2 f = as_h2(__shfl_sync(0xffffffffu, *(const uint32_t*) &fh, p * 8));
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j][p] = __hmul2(acc[j][p], f);
            }
            mx0 = n0, mx1 = n1;
        }
        sm0 += e0, sm1 += e1;
        const __half2 eh = __floats2half2_rn(e0, e1);
        *(volatile uint32_t*) &wsh[w][u0][pr] = *(const uint32_t*) &eh;
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 wu = *(const uint4*) wsh[w][u];
            const uint32_t w4[4] = {wu.x, wu.y, wu.z, wu.w}, v4[4] = {vr[u].x, vr[u].y, vr[u].z, vr[u].w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t vw = v4[j >> 1];
                const __half2 vd = __half2half2(j & 1 ? __high2half(as_h2(vw)) : __low2half(as_h2(vw)));
#pragma unroll
                for (int p = 0; p < 4; ++p) acc[j][p] = __hfma2(as_h2(w4[p]), vd, acc[j][p]);
            }
        }
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) sm0 += __shfl_xor_sync(0xffffffffu, sm0, o), sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
    if (u0 == 0) gm[w][pr] = make_float2(mx0, mx1), gs[w][pr] = make_float2(sm0, sm1);
    __syncthreads();
    float2 g[4], sg[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        g[p] = gm[0][p], sg[p] = make_float2(0.f, 0.f);
#pragma unroll
        for (int i = 1; i < 8; ++i) g[p].x = fmaxf(g[p].x, gm[i][p].x), g[p].y = fmaxf(g[p].y, gm[i][p].y);
#pragma unroll
        for (int i = 0; i < 8; ++i) sg[p].x += gs[i][p].x * expf(gm[i][p].x - g[p].x), sg[p].y += gs[i][p].y * expf(gm[i][p].y - g[p].y);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __half2 f = __floats2half2_rn(expf(gm[w][p].x - g[p].x), expf(gm[w][p].y - g[p].y));
#pragma unroll
        for (int j = 0; j < 8; ++j) osh[w][lane * 8 + j] = __hmul2(acc[j][p], f);
        __syncthreads();
        float2 a = make_float2(0.f, 0.f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 v = __half22float2(osh[i][t]);
            a.x += v.x, a.y += v.y;
        }
        float* o = ao + (size_t) tok * QHC * HD + (2 * p) * HD + t;
        o[0] = a.x / sg[p].x, o[HD] = a.y / sg[p].y;
        __syncthreads();
    }
}

// 21 Dec (night), fast reading (M5N_PF_HALF): k_gdp_core_T2 with 128 threads a block (a row of S over 8 lanes, 16 values each) and the
// dots in four chains side by side: the same f32 sums in another order (as close to exact as T2, not its bits), half the chain lengths
__global__ void __launch_bounds__(128) k_gdp_core_T3(float* __restrict__ S, const float* __restrict__ gc, const float* __restrict__ gy,
                                                      const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ go, int T) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * 16 + (t >> 3), part = t & 7;
    __shared__ __align__(16) float kq[2][GR + 1][GK];
    __shared__ float vv[2][GR][16];
    __shared__ float bd[2][GR + 1];
    float* Sh = S + (size_t) h * GV * GK + (size_t) j * GK + part * 16;
    float r[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = Sh[i];
    const float dt = dtb[h], Ah = A[h];
    // 22 Dec: slot t of a row in shared memory holds dimension dim, so that a warp's float4 reads of a chain step touch every bank once
    const int dim = ((t >> 2) & 7) * 16 + (t >> 5) * 4 + (t & 3);
    // a thread's loads a token: 4 of k / q, one of v (48 values: 3 steps x the block's 16 rows), one of beta / alpha
    float pk[4], pv = 0.f, ps = 0.f;
    const int vs = t >> 4, vi = t & 15;
    auto fetch = [&](int tok) {
        const float* conv = gc + (size_t) tok * GCH_C;
#pragma unroll
        for (int m = 0; m < 4; ++m) pk[m] = m < GR ? conv[GQ_C + (m * GHC + h) * GK + dim] : conv[h * GK + dim];
        if (t < GR * 16) pv = conv[GQ_C + GKK_C + (vs * GHC + h) * GV + blockIdx.y * 16 + vi];
        if (t <= GR) ps = gy[(size_t) tok * GROWS_C + GCH_C + GZ_C + t * GHC + h];
    };
    auto put = [&](int b) {
#pragma unroll
        for (int m = 0; m < 4; ++m) kq[b][m][t] = pk[m];
        if (t < GR * 16) vv[b][vs][vi] = pv;
        if (t < GR) bd[b][t] = sigm(ps);
        if (t == GR) bd[b][GR] = expf(softplus(ps + dt) * Ah);
    };
    auto dot = [&](const float* k) {
        const float4* k4 = (const float4*) k + part;
        float4 s;
        {
            const float4 a = k4[0];
            s = make_float4(r[0] * a.x, r[1] * a.y, r[2] * a.z, r[3] * a.w);
        }
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            const float4 a = k4[8 * i];
            s.x = fmaf(r[4 * i], a.x, s.x), s.y = fmaf(r[4 * i + 1], a.y, s.y), s.z = fmaf(r[4 * i + 2], a.z, s.z), s.w = fmaf(r[4 * i + 3], a.w, s.w);
        }
        float v = (s.x + s.y) + (s.z + s.w);
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    };
    fetch(0);
    put(0);
    __syncthreads();
    for (int tok = 0; tok < T; ++tok) {
        const int b = tok & 1;
        if (tok + 1 < T) fetch(tok + 1);
        const float dec = bd[b][GR];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] *= dec;
#pragma unroll
        for (int s = 0; s < GR; ++s) {
            const float* k = kq[b][s];
            const float d = (vv[b][s][j & 15] - dot(k)) * bd[b][s];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a = ((const float4*) k)[8 * i + part];
                r[4 * i] = fmaf(a.x, d, r[4 * i]), r[4 * i + 1] = fmaf(a.y, d, r[4 * i + 1]);
                r[4 * i + 2] = fmaf(a.z, d, r[4 * i + 2]), r[4 * i + 3] = fmaf(a.w, d, r[4 * i + 3]);
            }
        }
        const float oq = dot(kq[b][GR]);
        if (part == 0) go[(size_t) tok * GZ_C + h * GV + j] = oq * rsqrtf((float) GK);
        if (tok + 1 < T) put(b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) Sh[i] = r[i];
}

// 22 Dec: the indexer's scores as a tiled matrix product (as k_attn5_s): a tile = 8 queries x 4 heads by 256 keys, a step = 16 of the 128
// dimensions of the keys' rows widened into shared memory, a lane 8 of the 32 query rows x 4 keys. A dot is one f32 chain over the
// dimensions (T3: 32 chains and a tree: other last bits, as exact); a query's score = its heads' max(dot, 0) . weight in T3's order.
// grid (ceil(nmax / IK5), ceil(NQ / IQ5)), 256 threads
constexpr int IQ5 = 8, IK5 = 256;
__global__ void __launch_bounds__(256, 3) k_idx_score_T5(const float* __restrict__ q, const float* __restrict__ w, float wscale,
                                                         const __half* __restrict__ Ki, int p0, int t0, int nq,
                                                         float* __restrict__ score, int ctx) {
    static_assert(IH == 4 && ID == 128, "k_idx_score_T5: 4 heads of 128");
    __shared__ __align__(16) float xs[16][IQ5 * IH + 4];
    __shared__ __align__(16) float ws[16][IK5 + 4];
    const int q0 = blockIdx.y * IQ5, nqb = min(IQ5, nq - q0), t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const int k0 = blockIdx.x * IK5, last = p0 + t0 + q0 + nqb;   // the keys before last are some query's
    if (k0 >= last) return;
    const int qg = wp & 3, kc = (wp >> 2) * 128 + lane * 4;       // this lane's rows qg * 8 .. + 7 (queries q0 + 2 qg, + 1), its keys k0 + kc .. + 3
    const uint4* kr = (const uint4*) (Ki + (size_t) min(k0 + t, last - 1) * ID);
    // this thread's query values a step: row t & 31, dimensions 2 (t >> 5), + 1
    const int xr = t & 31, xd = wp * 2;
    const float* qr = xr / IH < nqb ? q + ((size_t) (t0 + q0 + xr / IH) * IH + (xr & 3)) * ID + xd : nullptr;
    uint4 a = __ldg(kr), b = __ldg(kr + 1);
    float2 x = make_float2(0.f, 0.f);
    if (qr) x = *(const float2*) qr;
    float acc[8][4] = {};
    for (int s = 0; s < ID / 16; ++s) {
        __syncthreads();
        {
            const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __half22float2(as_h2(u[j]));
                ws[2 * j][t] = f.x, ws[2 * j + 1][t] = f.y;
            }
            xs[xd][xr] = x.x, xs[xd + 1][xr] = x.y;
        }
        __syncthreads();
        if (s + 1 < ID / 16) {
            a = __ldg(kr + 2 * s + 2), b = __ldg(kr + 2 * s + 3);
            if (qr) x = *(const float2*) (qr + (s + 1) * 16);
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const float4 v0 = *(const float4*) &xs[d][qg * 8], v1 = *(const float4*) &xs[d][qg * 8 + 4], k = *(const float4*) &ws[d][kc];
            const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] = fmaf(v[i], k.x, acc[i][0]), acc[i][1] = fmaf(v[i], k.y, acc[i][1]);
                acc[i][2] = fmaf(v[i], k.z, acc[i][2]), acc[i][3] = fmaf(v[i], k.w, acc[i][3]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int qi = q0 + 2 * qg + e, p = k0 + kc, n = p0 + t0 + qi + 1;
        if (qi >= nq || p >= n) continue;
        float o[4] = {};
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const float wh = w[(size_t) (t0 + qi) * IH + h] * wscale;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = fmaf(fmaxf(acc[e * IH + h][j], 0.f), wh, o[j]);
        }
        float* out = score + (size_t) qi * ctx + p;
        if (p + 3 < n && (((size_t) out) & 15) == 0) *(float4*) out = make_float4(o[0], o[1], o[2], o[3]);
        else
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (p + j < n) out[j] = o[j];
    }
}

// 21 Dec (night), fast reading (M5N_PF_HALF): k_idx_score_T3 in half2: a key's row and the queries' as the pairs they are stored in, a
// dot = four f16 chains of 16 pairs, added in f16 pairs and the last two in f32. Grid and arguments as T3's
__global__ void __launch_bounds__(IK3, 3) k_idx_score_H(const float* __restrict__ q, const float* __restrict__ w, float wscale,
                                                        const __half* __restrict__ Ki, int p0, int t0, int nq,
                                                        float* __restrict__ score, int ctx) {
    __shared__ __align__(16) __half2 qs[IQ3][IH][ID / 2];
    __shared__ float ws[IQ3][IH];
    const int q0 = blockIdx.y * IQ3, nqb = min(IQ3, nq - q0);
    for (int x = threadIdx.x; x < IQ3 * IH * (ID / 2); x += blockDim.x) {
        const int a = x / (IH * (ID / 2)), h = (x / (ID / 2)) % IH, i = x % (ID / 2);
        const float* qq = q + (size_t) (t0 + q0 + a) * IH * ID + h * ID + 2 * i;
        qs[a][h][i] = a < nqb ? __floats2half2_rn(qq[0], qq[1]) : __floats2half2_rn(0.f, 0.f);
    }
    if (threadIdx.x < IQ3 * IH) {
        const int a = threadIdx.x / IH, h = threadIdx.x % IH;
        ws[a][h] = a < nqb ? w[(size_t) (t0 + q0 + a) * IH + h] * wscale : 0.f;
    }
    __syncthreads();
    const int p = blockIdx.x * IK3 + threadIdx.x;
    if (p >= p0 + t0 + q0 + nqb) return;
    uint4 k[ID / 8];
#pragma unroll
    for (int v = 0; v < ID / 8; ++v) k[v] = ((const uint4*) (Ki + (size_t) p * ID))[v];
    for (int a = 0; a < nqb; ++a) {
        if (p >= p0 + t0 + q0 + a + 1) continue;
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            __half2 c0, c1, c2, c3;
#pragma unroll
            for (int v = 0; v < ID / 8; ++v) {
                const uint4 u = *(const uint4*) &qs[a][h][4 * v];
                if (v == 0) {
                    c0 = __hmul2(as_h2(u.x), as_h2(k[0].x)), c1 = __hmul2(as_h2(u.y), as_h2(k[0].y));
                    c2 = __hmul2(as_h2(u.z), as_h2(k[0].z)), c3 = __hmul2(as_h2(u.w), as_h2(k[0].w));
                } else {
                    c0 = __hfma2(as_h2(u.x), as_h2(k[v].x), c0), c1 = __hfma2(as_h2(u.y), as_h2(k[v].y), c1);
                    c2 = __hfma2(as_h2(u.z), as_h2(k[v].z), c2), c3 = __hfma2(as_h2(u.w), as_h2(k[v].w), c3);
                }
            }
            const float2 d = __half22float2(__hadd2(__hadd2(c0, c1), __hadd2(c2, c3)));
            s = fmaf(fmaxf(d.x + d.y, 0.f), ws[a][h], s);
        }
        score[(size_t) (q0 + a) * ctx + p] = s;
    }
}

// the loss of a read (the test CLI's M5N_NLL): per token over the vocabulary in row slices, sum exp(l), the top token and the next token's logit
struct NllRec { double z; float mx; int top; float ln; int pad; };
__global__ void __launch_bounds__(256) k_nll(const float* __restrict__ y, int R, int base, const int* __restrict__ next, NllRec* __restrict__ o, int first) {
    __shared__ double z[256];
    __shared__ float m[256];
    __shared__ int a[256];
    const int t = blockIdx.x, i = threadIdx.x;
    double s = 0;
    float mx = -1e30f;
    int top = 0;
    for (int r = i; r < R; r += 256) {
        const float v = y[(size_t) t * R + r];
        s += exp((double) v);
        if (v > mx) mx = v, top = base + r;
    }
    z[i] = s, m[i] = mx, a[i] = top;
    for (int k = 128; k > 0; k >>= 1) {
        __syncthreads();
        if (i < k) {
            z[i] += z[i + k];
            if (m[i + k] > m[i] || (m[i + k] == m[i] && a[i + k] < a[i])) m[i] = m[i + k], a[i] = a[i + k];
        }
    }
    __syncthreads();
    if (i == 0) {
        NllRec q = o[t];
        if (first) q.z = 0, q.mx = -1e30f, q.top = 0, q.ln = 0, q.pad = 0;
        q.z += z[0];
        if (m[0] > q.mx) q.mx = m[0], q.top = a[0];
        const int n = next[t] - base;
        if (n >= 0 && n < R) q.ln = y[(size_t) t * R + n], q.pad = 1;
        o[t] = q;
    }
}
// 22 Dec (evening), fast reading with shorter sums (M5N_HG): the dense GEMMs of a chunk without cuBLAS. An f16 sum over thousands of columns
// rounds at the size of the whole sum; restarted every 64 columns it rounds at the size of a part
__device__ __forceinline__ uint32_t h2_bits(__half2 h) { return *(uint32_t*) &h; }
// Y16[T][rows] = X16[T][cols] . W^T, W in Q8_0 (q int8 [rows][cols], s f16 a 32 columns); the f16 chains restart every F steps of 32 columns,
// what they held goes to a second level: f16 (LV 1) or f32 (LV 2)
// 128 tokens x 128 rows a block, 256 threads: a thread decodes half a row's 32 columns and loads 16 columns of one token's x, then 8 tokens x
// 8 rows of sums. Registers left for the second level (a tile of 256 rows has none)
template <int F, int LV, class OUT = __half>
__global__ void __launch_bounds__(256, 1) k_hgc(const int8_t* __restrict__ q, const uint16_t* __restrict__ sc, int rows, int cols, const __half* __restrict__ x, int T,
                                                OUT* __restrict__ y, int ldy) {
    __shared__ __align__(16) uint32_t xs[16][128 + 4];
    __shared__ __align__(16) uint32_t ws[16][128 + 4];
    const int tid = threadIdx.x, lane = tid & 31, pg = (tid >> 5) * 2 + (lane >> 4), rc = (lane & 15) * 8;   // tokens pg*8 .. +7, rows rc .. +7
    const int t0 = blockIdx.x * 128, r0 = blockIdx.y * 128, NB = cols / 32, hf = tid >> 7, me = tid & 127;
    const bool rk = r0 + me < rows, xo = t0 + me < T, act = t0 + pg * 8 < T;
    const uint4* qr = (const uint4*) (q + (size_t) (r0 + me) * cols) + hf;
    const uint16_t* sr = sc + (size_t) (r0 + me) * NB;
    const uint4* xr = (const uint4*) (x + (size_t) (t0 + me) * cols) + 2 * hf;
    uint4 qa = make_uint4(0, 0, 0, 0), xa = qa, xb = qa;
    uint16_t sv = 0;
    if (rk) qa = __ldg(qr), sv = __ldg(sr);
    if (xo) xa = __ldg(xr), xb = __ldg(xr + 1);
    __half2 acc[8][8], hi[8][8];
    float su[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = as_h2(0u);
            if (LV == 1) hi[i][j] = as_h2(0u);
            if (LV == 2) su[i][j] = 0.f;
        }
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            const uint32_t w[4] = {qa.x, qa.y, qa.z, qa.w}, d = (uint32_t) sv | (uint32_t) sv << 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {   // a byte u = q + 128 as the f16 256 + u, then - 384: exact; times the scale: one rounding
                const uint32_t u = w[j] ^ 0x80808080u;
                const uint32_t a = 0x5C005C00u | (u & 0xffu) << 2 | (u & 0xff00u) << 10, b = 0x5C005C00u | ((u >> 14) & 0x3fcu) | ((u >> 6) & 0x3fc0000u);
                ws[8 * hf + 2 * j][me] = h2_bits(__hmul2(__hadd2(as_h2(a), as_h2(0xDE00DE00u)), as_h2(d)));
                ws[8 * hf + 2 * j + 1][me] = h2_bits(__hmul2(__hadd2(as_h2(b), as_h2(0xDE00DE00u)), as_h2(d)));
            }
            xs[8 * hf][me] = xa.x, xs[8 * hf + 1][me] = xa.y, xs[8 * hf + 2][me] = xa.z, xs[8 * hf + 3][me] = xa.w;
            xs[8 * hf + 4][me] = xb.x, xs[8 * hf + 5][me] = xb.y, xs[8 * hf + 6][me] = xb.z, xs[8 * hf + 7][me] = xb.w;
        }
        __syncthreads();
        if (s + 1 < NB) {
            if (rk) qa = __ldg(qr + 2 * s + 2), sv = __ldg(sr + s + 1);
            if (xo) xa = __ldg(xr + 4 * s + 4), xb = __ldg(xr + 4 * s + 5);
        }
        if (act) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint4 a0 = *(const uint4*) &xs[k][pg * 8], a1 = *(const uint4*) &xs[k][pg * 8 + 4];
                const uint4 v0 = *(const uint4*) &ws[k][rc], v1 = *(const uint4*) &ws[k][rc + 4];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if (LV && (s + 1) % F == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (LV == 1) hi[i][j] = __hadd2(hi[i][j], acc[i][j]);
                        else { const float2 f = __half22float2(acc[i][j]); su[i][j] += f.x + f.y; }
                        acc[i][j] = as_h2(0u);
                    }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + pg * 8 + i;
        if (t >= T) break;
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y;
            if (LV == 1) { const float2 g = __half22float2(hi[i][j]); r[j] += g.x + g.y; }
            if (LV == 2) r[j] += su[i][j];
        }
        OUT* o = y + (size_t) t * ldy + r0 + rc;
        if constexpr (sizeof(OUT) == 4) {
            if (r0 + rc + 8 <= rows) *(float4*) o = make_float4(r[0], r[1], r[2], r[3]), *(float4*) (o + 4) = make_float4(r[4], r[5], r[6], r[7]);
            else
                for (int j = 0; j < 8 && r0 + rc + j < rows; ++j) o[j] = r[j];
        } else if (r0 + rc + 8 <= rows) {
            uint4 v;
            *(__half2*) &v.x = __floats2half2_rn(r[0], r[1]), *(__half2*) &v.y = __floats2half2_rn(r[2], r[3]);
            *(__half2*) &v.z = __floats2half2_rn(r[4], r[5]), *(__half2*) &v.w = __floats2half2_rn(r[6], r[7]);
            *(uint4*) o = v;
        } else
            for (int j = 0; j < 8 && r0 + rc + j < rows; ++j) o[j] = __float2half_rn(r[j]);
    }
}

// 21 Dec (night): k_moe_half with 128 threads a block and 8 rows a lane (a warp = 8 picks x 256 rows, a tile = 4 warps): four shared
// loads for 64 multiply-adds instead of three for 32. FL 0: the f16 chains run over all of K
// L2: every L2 steps (32 L2 columns) the chains go to a second f16 level (22 Dec, M5N_MOEF)
template <bool UP, int FL = 0, int L2 = 0>
__global__ void __launch_bounds__(128) k_moe_half2(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin,
                                                   const float* __restrict__ wsel, void* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N;
    const int tid = threadIdx.x, pg = tid >> 5, lane = tid & 31, rc = lane * 8;   // picks pg*8 .. +7, rows rc .. rc+7 of the tile
    const bool act = pg * 8 < tl.n;
#pragma unroll
    for (int i = 0; i < 2; ++i) lut[tid + 128 * i] = __floats2half2_rn(kMx[(tid + 128 * i) & 15], kMx[(tid + 128 * i) >> 4]);
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const uint4* qrow[2];
    const uint8_t* srow[2];
    uint4 q[2];
    float sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const size_t r = (size_t) (n0 + tid + 128 * i);
        qrow[i] = (const uint4*) (base + r * NB * 16), srow[i] = base + (UP ? UP_QS : DN_QS) + r * NB;
        q[i] = __ldg(qrow[i]), sc[i] = e8m0_half(__ldg(srow[i]));
    }
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 2, xk = (tid & 3) * 4;   // this thread's x: pick xp, k = xk .. xk + 3 and 16 further
    const uint2* xrow = xp < tl.n ? (const uint2*) (xin + (size_t) (UP ? rows[xp] / TK : rows[xp]) * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[8][8], hi[8][8];
    float sum[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = as_h2(0u);
            if (FL) sum[i][j] = 0.f;
            if (L2) hi[i][j] = as_h2(0u);
        }
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w4[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
            const __half2 sc2 = __float2half2_rn(sc[i]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid + 128 * i] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
        }
        {
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2M + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2M + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2M + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
#pragma unroll
            for (int i = 0; i < 2; ++i) q[i] = __ldg(qrow[i] + s + 1), sc[i] = e8m0_half(__ldg(srow[i] + s + 1));
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * 8], a1 = *(const uint4*) &xs[kk][pg * 8 + 4];
                const uint4 v0 = *(const uint4*) &ws[kk][rc], v1 = *(const uint4*) &ws[kk][rc + 4];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if (L2 && (s + 1) % (L2 ? L2 : 1) == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) hi[i][j] = __hadd2(hi[i][j], acc[i][j]), acc[i][j] = as_h2(0u);
            }
            if (FL && (s + 1) % (FL ? FL : 1) == 0 && s + 1 < NB) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float2 f = __half22float2(acc[i][j]);
                        sum[i][j] += f.x + f.y;
                        acc[i][j] = as_h2(0u);
                    }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        const size_t o = (size_t) pick * NOUT + n0 + rc;
        const float w = UP ? 1.f : wsel[pick];
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y + (FL ? sum[i][j] : 0.f);
            if (L2) { const float2 g = __half22float2(hi[i][j]); r[j] += g.x + g.y; }
        }
        if (UP) {
            uint4 h;
            *(__half2*) &h.x = __floats2half2_rn(relu2c(r[0]), relu2c(r[1]));
            *(__half2*) &h.y = __floats2half2_rn(relu2c(r[2]), relu2c(r[3]));
            *(__half2*) &h.z = __floats2half2_rn(relu2c(r[4]), relu2c(r[5]));
            *(__half2*) &h.w = __floats2half2_rn(relu2c(r[6]), relu2c(r[7]));
            *(uint4*) ((__half*) out + o) = h;
        } else {
            *(float4*) ((float*) out + o) = make_float4(r[0] * w, r[1] * w, r[2] * w, r[3] * w);
            *(float4*) ((float*) out + o + 4) = make_float4(r[4] * w, r[5] * w, r[6] * w, r[7] * w);
        }
    }
}

// 22 Dec, fast reading: k_moe_half2's DOWN without the zeros (as k_moe_dn0: a warp = 4 picks x all 256 rows, a pair of k whose 4 picks are
// all 0 costs the test). The same f16 chains: k_moe_half2's bits
__global__ void __launch_bounds__(256) k_moe_dnh0(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin,
                                                          const float* __restrict__ wsel, void* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32, WP = 4;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const int r0 = lane * 4, r1 = r0 + 128;
    const bool act = pg * WP < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const size_t r = (size_t) (n0 + tid);
    const uint4* qrow = (const uint4*) (base + r * NB * 16);
    const uint8_t* srow = base + DN_QS + r * NB;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    const int* rows = E.rows + tl.o0;
    const bool xt = tid < 128;
    const int xp = (tid & 127) >> 2, xk = (tid & 3) * 4;
    const uint2* xrow = xt && xp < tl.n ? (const uint2*) (xin + (size_t) rows[xp] * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[WP][8];
#pragma unroll
    for (int i = 0; i < WP; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
            const __half2 sc2 = __float2half2_rn(sc);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
        }
        if (xt) {
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2M + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2M + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2M + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            q = __ldg(qrow + s + 1), sc = e8m0_half(__ldg(srow + s + 1));
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * WP];
                if ((a0.x | a0.y | a0.z | a0.w) == 0) continue;
                const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
                const uint4 v0 = *(const uint4*) &ws[kk][r0], v1 = *(const uint4*) &ws[kk][r1];
                const uint32_t v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < WP; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < WP; ++i) {
        const int p = pg * WP + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        float o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 v = __half22float2(acc[i][j]);
            o[j] = v.x + v.y;
        }
        const float w = wsel[pick];
        float* at = (float*) out + (size_t) pick * LAT + n0;
        *(float4*) (at + r0) = make_float4(o[0] * w, o[1] * w, o[2] * w, o[3] * w);
        *(float4*) (at + r1) = make_float4(o[4] * w, o[5] * w, o[6] * w, o[7] * w);
    }
}
// 22 Dec evening: k_moe_dnh0 on the column layout of M5N_DNCOL, the same bits
template <int L2 = 0>
__global__ void __launch_bounds__(256) k_moe_dnh0c(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin,
                                                          const float* __restrict__ wsel, void* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32, WP = 4;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const int r0 = lane * 4, r1 = r0 + 128;
    const bool act = pg * WP < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const int part = lane, cg = tid >> 5;   // a thread the 8 rows 8 part .. 8 part + 7 of the column pairs (cg, cg + 16) and (cg + 8, cg + 24)
    const uint32_t* cq = (const uint32_t*) (base + n0 / 2) + part + (size_t) cg * DNW;
    const uint2* cs = (const uint2*) (base + DN_QS + n0) + part;
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = __ldg(cq + (size_t) (8 * j) * DNW);
    uint2 ev = __ldg(cs);
    const int* rows = E.rows + tl.o0;
    const bool xt = tid < 128;
    const int xp = (tid & 127) >> 2, xk = (tid & 3) * 4;
    const uint2* xrow = xt && xp < tl.n ? (const uint2*) (xin + (size_t) rows[xp] * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[WP][8], hi[WP][8];
#pragma unroll
    for (int i = 0; i < WP; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = as_h2(0u);
            if (L2) hi[i][j] = as_h2(0u);
        }
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
#pragma unroll
            for (int j = 0; j < 8; ++j) {   // row 8 part + j lies at 32 j + part
                const __half2 sc2 = __float2half2_rn(e8m0_half((uint8_t) ((j < 4 ? ev.x : ev.y) >> (8 * (j & 3)))));
                const int sh = 4 * j;
                ws[cg][32 * j + part] = __hmul2(lut[((q[0] >> sh) & 15) | (((q[2] >> sh) & 15) << 4)], sc2);
                ws[cg + 8][32 * j + part] = __hmul2(lut[((q[1] >> sh) & 15) | (((q[3] >> sh) & 15) << 4)], sc2);
            }
        }
        if (xt) {
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2M + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2M + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2M + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            const uint32_t* cn = cq + (size_t) (32 * (s + 1)) * DNW;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = __ldg(cn + (size_t) (8 * j) * DNW);
            ev = __ldg(cs + (size_t) (s + 1) * DNW);
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * WP];
                if ((a0.x | a0.y | a0.z | a0.w) == 0) continue;
                const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
                const uint4 v0 = *(const uint4*) &ws[kk][r0], v1 = *(const uint4*) &ws[kk][r1];
                const uint32_t v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < WP; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if (L2 && (s + 1) % (L2 ? L2 : 1) == 0) {
#pragma unroll
                for (int i = 0; i < WP; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) hi[i][j] = __hadd2(hi[i][j], acc[i][j]), acc[i][j] = as_h2(0u);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < WP; ++i) {
        const int p = pg * WP + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        float o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 v = __half22float2(acc[i][j]);
            o[j] = v.x + v.y;
            if (L2) { const float2 g = __half22float2(hi[i][j]); o[j] += g.x + g.y; }
        }
        const float w = wsel[pick];
        float* at = (float*) out + (size_t) pick * LAT + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) at[8 * (4 * (lane & 7) + j) + (lane >> 3)] = o[j] * w, at[8 * (4 * (lane & 7) + j) + (lane >> 3) + 4] = o[4 + j] * w;
    }
}
// 22 Dec (evening): k_moe_half2's UP over tiles of up to 64 picks, 256 threads: a decoded weight serves twice the picks. The same f16 chains: its bits
constexpr int G2W = 64;
__global__ void __launch_bounds__(256) k_moe_up64(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, void* __restrict__ out) {
    constexpr int K = LAT, NB = K / 32;
    __shared__ __align__(16) __half2 xs[G2K][G2W + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31, rc = lane * 8;
    const bool act = pg * 8 < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u];
    const size_t row = (size_t) (n0 + tid);
    const uint4* qrow = (const uint4*) (base + row * NB * 16);
    const uint8_t* srow = base + UP_QS + row * NB;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 2, xk = (tid & 3) * 4;
    const uint2* xrow = xp < tl.n ? (const uint2*) (xin + (size_t) (rows[xp] / TK) * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
            const __half2 sc2 = __float2half2_rn(sc);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2W + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2W + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2W + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            q = __ldg(qrow + s + 1), sc = e8m0_half(__ldg(srow + s + 1));
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act)
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * 8], a1 = *(const uint4*) &xs[kk][pg * 8 + 4];
                const uint4 v0 = *(const uint4*) &ws[kk][rc], v1 = *(const uint4*) &ws[kk][rc + 4];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int pk = pg * 8 + i;
        if (pk >= tl.n) break;
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y;
        }
        uint4 h;
        *(__half2*) &h.x = __floats2half2_rn(relu2c(r[0]), relu2c(r[1])), *(__half2*) &h.y = __floats2half2_rn(relu2c(r[2]), relu2c(r[3]));
        *(__half2*) &h.z = __floats2half2_rn(relu2c(r[4]), relu2c(r[5])), *(__half2*) &h.w = __floats2half2_rn(relu2c(r[6]), relu2c(r[7]));
        *(uint4*) ((__half*) out + (size_t) rows[pk] * FEC + n0 + rc) = h;
    }
}
// 22 Dec (evening): k_moe_dnh0c with a half2 as two neighbouring rows of one column (a byte of the column layout) instead of two columns of one
// row: a warp's 4 picks skip every single column whose 4 relu^2 values are 0 (54 % of them; of the column pairs only 29 %). x is one half of its
// pair, spread over both rows by HFMA2's operand selector. L2: every L2 steps (32 L2 columns) the f16 chains go to a second f16 level
__device__ __forceinline__ __half2 lo2(uint32_t u) { return __half2half2(__low2half(as_h2(u))); }
__device__ __forceinline__ __half2 hi2(uint32_t u) { return __half2half2(__high2half(as_h2(u))); }
template <int L2 = 8>
__global__ void __launch_bounds__(256) k_moe_dnr(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, const float* __restrict__ wsel,
                                                 void* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32, WP = 4;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[32][G2N / 2 + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const bool act = pg * WP < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const uint32_t* cq = (const uint32_t*) (base + n0 / 2) + lane + (size_t) pg * DNW;   // rows 8 lane .. + 7 of the columns pg, pg + 8, + 16, + 24
    const uint2* cs = (const uint2*) (base + DN_QS + n0) + lane;
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = __ldg(cq + (size_t) (8 * j) * DNW);
    uint2 ev = __ldg(cs);
    const int* rows = E.rows + tl.o0;
    const bool xt = tid < 128;
    const int xp = (tid & 127) >> 2, xk = (tid & 3) * 4;
    const uint2* xrow = xt && xp < tl.n ? (const uint2*) (xin + (size_t) rows[xp] * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[WP][4], hi[WP][4];
#pragma unroll
    for (int i = 0; i < WP; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = as_h2(0u);
            if (L2) hi[i][j] = as_h2(0u);
        }
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            __half2 sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t e = (j < 2 ? ev.x : ev.y) >> (16 * (j & 1));
                sc[j] = __floats2half2_rn(e8m0_half((uint8_t) e), e8m0_half((uint8_t) (e >> 8)));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 v;
                *(__half2*) &v.x = __hmul2(lut[q[j] & 255], sc[0]), *(__half2*) &v.y = __hmul2(lut[(q[j] >> 8) & 255], sc[1]);
                *(__half2*) &v.z = __hmul2(lut[(q[j] >> 16) & 255], sc[2]), *(__half2*) &v.w = __hmul2(lut[q[j] >> 24], sc[3]);
                *(uint4*) &ws[pg + 8 * j][lane * 4] = v;
            }
        }
        if (xt) {
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2M + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2M + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2M + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            const uint32_t* cn = cq + (size_t) (32 * (s + 1)) * DNW;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = __ldg(cn + (size_t) (8 * j) * DNW);
            ev = __ldg(cs + (size_t) (s + 1) * DNW);
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * WP];
                const uint32_t any = a0.x | a0.y | a0.z | a0.w;
                const uint32_t a[4] = {a0.x, a0.y, a0.z, a0.w};
                if (any & 0xffffu) {
                    const uint4 v = *(const uint4*) &ws[kk][lane * 4];
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < WP; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(lo2(a[i]), as_h2(w[j]), acc[i][j]);
                }
                if (any >> 16) {
                    const uint4 v = *(const uint4*) &ws[kk + 16][lane * 4];
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < WP; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(hi2(a[i]), as_h2(w[j]), acc[i][j]);
                }
            }
            if (L2 && (s + 1) % (L2 ? L2 : 1) == 0) {
#pragma unroll
                for (int i = 0; i < WP; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) hi[i][j] = __hadd2(hi[i][j], acc[i][j]), acc[i][j] = as_h2(0u);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < WP; ++i) {
        const int p = pg * WP + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        float o[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v = __half22float2(acc[i][j]);
            if (L2) { const float2 g = __half22float2(hi[i][j]); v.x += g.x, v.y += g.y; }
            o[2 * j] = v.x, o[2 * j + 1] = v.y;
        }
        const float w = wsel[pick];
        float4* at = (float4*) ((float*) out + (size_t) pick * LAT + n0 + lane * 8);
        at[0] = make_float4(o[0] * w, o[1] * w, o[2] * w, o[3] * w), at[1] = make_float4(o[4] * w, o[5] * w, o[6] * w, o[7] * w);
    }
}

#if M5N_P5000
// ================================================================== P5000 (sm_61) prompt DP4A (M5N_PF_DP4A=1, default 0, lossy)
// The dense Q8_0 GEMMs keep their Q8_0 weights and quantize each call's f32 activations once per 32 values to int8
// (q8, f32 scale) in P.w32, then run native DP4A.  The MXFP4 expert kernels quantize each 32-value activation block in
// shared memory and multiply it with the int8 e2m1 codes of the MXFP4 block, folding each block's int32 dot product
// into f32 with the product of the activation and E8M0 scales.  Both are lossy against the exact f32 path.
__device__ __forceinline__ int m5n_dp4a_i8(float v, float inv) {
    int q = __float_as_int(fmaf(v, inv, 12582912.0f)) - 0x4B400000;
    return q < -127 ? -127 : q > 127 ? 127 : q;
}
__device__ __forceinline__ uint32_t m5n_dp4a_dec(uint32_t w, const uint32_t* __restrict__ lut) {
    return lut[w & 255u] | (lut[(w >> 8) & 255u] << 8) | (lut[(w >> 16) & 255u] << 16) | (lut[w >> 24] << 24);
}

// rows f32 rows of cols values (stride ldx) quantized to int8 per 32 values (q rows stride cols, scales rows stride cols/32).
// Rows [C, rows) are zeroed (the dense GEMM's padded token tiles).
__global__ void k_m5n_q8_quant(const float* __restrict__ x, int rows, int C, int cols, int ldx, int8_t* __restrict__ xq,
                               float* __restrict__ xs) {
    const int nb = cols >> 5;
    const size_t total = (size_t) rows * nb, step = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int token = (int) (idx / nb), kb = (int) (idx - (size_t) token * nb);
        uint4* const dst = (uint4*) (xq + (size_t) token * cols + (size_t) kb * 32);
        if (token >= C) {
            dst[0] = make_uint4(0u, 0u, 0u, 0u), dst[1] = make_uint4(0u, 0u, 0u, 0u);
            xs[idx] = 0.f;
            continue;
        }
        const float* const xp = x + (size_t) token * ldx + (size_t) kb * 32;
        float f[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = __ldg((const float4*) xp + i);
            f[4 * i + 0] = v.x, f[4 * i + 1] = v.y, f[4 * i + 2] = v.z, f[4 * i + 3] = v.w;
        }
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(f[i]));
        float inv;
        asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(amax));
        if (amax <= 0.f) inv = 0.f;
        inv *= 127.f;
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q0 = (uint32_t) m5n_dp4a_i8(f[4 * j + 0], inv) & 255u;
            const uint32_t q1 = (uint32_t) m5n_dp4a_i8(f[4 * j + 1], inv) & 255u;
            const uint32_t q2 = (uint32_t) m5n_dp4a_i8(f[4 * j + 2], inv) & 255u;
            const uint32_t q3 = (uint32_t) m5n_dp4a_i8(f[4 * j + 3], inv) & 255u;
            w[j] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        xs[idx] = amax * (1.f / 127.f);
    }
}

template <int TM, int BN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB)
k_m5n_q8_dp4a(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols,
              const int8_t* __restrict__ xq, const float* __restrict__ xs, int C, float* __restrict__ out, int ldy,
              float beta) {
    constexpr int RG = 16, TG = 16;
    constexpr int RL = TM / RG, TL = BN / TG;
    constexpr int NCH = RL / 4;
    constexpr int AWS = TM + 4;
    constexpr int NW = TM * 8 / NT;
    constexpr int WPR = NT / TM;
    static_assert(NT == 256 && RG * TG == NT && TM % (4 * RG) == 0 && BN % (4 * TG) == 0, "m5n dense dp4a tile");
    static_assert(RL % 4 == 0 && (BN == 128 || BN == 256) && TM % 4 == 0 && (NW == 2 || NW == 4), "m5n dense dp4a tile");
    static_assert(NT % TM == 0 && NT / TM == WPR, "m5n dense dp4a load");
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * BN;
    const int nb = cols >> 5;

    __shared__ __align__(16) uint32_t Aw[8][AWS];
    __shared__ __align__(16) float Ws[TM];
    __shared__ __align__(16) uint32_t Bq[BN][12];

    float acc[RL][TL];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TL; ++t) acc[r][t] = 0.f;

    const int row_local = tid / WPR, wbase = (tid % WPR) * NW;
    const int grow_raw = r0 + row_local;
    const uint32_t woff = (uint32_t) ((size_t) (grow_raw < rows ? grow_raw : 0) * cols) + wbase * 4;
    const bool scale_thr = tid < TM;
    const int srow_raw = r0 + tid;
    const bool srow_ok = srow_raw < rows;
    const uint32_t doff = (uint32_t) ((size_t) (srow_ok ? srow_raw : 0) * nb);
    const int act_tok = BN == NT ? t0 + tid : t0 + (tid >> 1);
    const uint32_t xoff = (uint32_t) ((size_t) act_tok * cols);
    const uint32_t soff = (uint32_t) ((size_t) (BN == NT ? t0 + tid : t0 + (tid < BN ? tid : 0)) * nb);

    for (int k0 = 0, kb = 0; k0 < cols; k0 += 32, ++kb) {
        {
            const int8_t* const wp = q + woff + k0;
            if constexpr (NW == 4) {
                const uint4 v = __ldg((const uint4*) wp);
                Aw[wbase + 0][row_local] = v.x, Aw[wbase + 1][row_local] = v.y;
                Aw[wbase + 2][row_local] = v.z, Aw[wbase + 3][row_local] = v.w;
            } else {
                const uint2 v = __ldg((const uint2*) wp);
                Aw[wbase + 0][row_local] = v.x, Aw[wbase + 1][row_local] = v.y;
            }
        }
        if (scale_thr) {
            const float sc = __half2float(__ushort_as_half(__ldg(d + doff + kb)));
            Ws[tid] = srow_ok ? sc : 0.f;
        }
        {
            const uint4* const xp = (const uint4*) (xq + xoff + k0);
            if constexpr (BN == NT) {
                const uint4 v0 = __ldg(xp + 0), v1 = __ldg(xp + 1);
                *(uint4*) &Bq[tid][0] = v0, *(uint4*) &Bq[tid][4] = v1;
                Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            } else {
                const int t = tid >> 1, half = tid & 1;
                *(uint4*) &Bq[t][half * 4] = __ldg(xp + half);
                if (tid < BN) Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            }
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int rbase = 64 * c + 4 * ni;
            const float4 wsv = *(const float4*) &Ws[rbase];
            const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
            uint32_t ww[8][4];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint4 v = *(const uint4*) &Aw[w][rbase];
                ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const int t = 16 * i + ti;
                const uint4 xa = *(const uint4*) &Bq[t][0], xb = *(const uint4*) &Bq[t][4];
                const float dx = __uint_as_float(Bq[t][8]);
                const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int a = __dp4a((int) ww[0][r], (int) xw[0], 0);
                    a = __dp4a((int) ww[1][r], (int) xw[1], a);
                    a = __dp4a((int) ww[2][r], (int) xw[2], a);
                    a = __dp4a((int) ww[3][r], (int) xw[3], a);
                    a = __dp4a((int) ww[4][r], (int) xw[4], a);
                    a = __dp4a((int) ww[5][r], (int) xw[5], a);
                    a = __dp4a((int) ww[6][r], (int) xw[6], a);
                    a = __dp4a((int) ww[7][r], (int) xw[7], a);
                    acc[4 * c + r][i] = fmaf(ws[r] * dx, (float) a, acc[4 * c + r][i]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int token = t0 + 16 * i + ti;
        if (token >= C) continue;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int grow_e = r0 + 64 * c + 4 * ni;
            float* dst = out + (size_t) token * ldy + grow_e;
            if (grow_e + 4 <= rows && ((uintptr_t) dst & 15) == 0) {
                if (beta == 0.f) {
                    *(float4*) dst = make_float4(acc[4 * c + 0][i], acc[4 * c + 1][i], acc[4 * c + 2][i], acc[4 * c + 3][i]);
                } else {
                    const float4 o = *(float4*) dst;
                    *(float4*) dst = make_float4(fmaf(beta, o.x, acc[4 * c + 0][i]), fmaf(beta, o.y, acc[4 * c + 1][i]),
                                                 fmaf(beta, o.z, acc[4 * c + 2][i]), fmaf(beta, o.w, acc[4 * c + 3][i]));
                }
            } else {
                for (int r = 0; r < 4 && grow_e + r < rows; ++r) {
                    float& o = out[(size_t) token * ldy + grow_e + r];
                    o = beta == 0.f ? acc[4 * c + r][i] : fmaf(beta, o, acc[4 * c + r][i]);
                }
            }
        }
    }
}

struct M5nDp4aPlan {
    int tm, bn, minb;
};
inline bool m5n_dp4a_plan(int rows, int cols, int C, M5nDp4aPlan& plan) {
    if (cols <= 0 || cols % 32 != 0 || rows <= 0 || C < 64) return false;
    if ((long long) rows * cols >= (1LL << 32) || (long long) (C + 255) * cols >= (1LL << 32)) return false;
    auto blocks = [&](int tm, int bn) { return (long) ((rows + tm - 1) / tm) * ((C + bn - 1) / bn); };
    if (C <= 128) {
        if (blocks(64, 128) < 20) return false;
        plan = {64, 128, 2};
        return true;
    }
    if (blocks(64, 256) >= 20) {
        plan = {64, 256, 2};
        return true;
    }
    if (blocks(64, 128) >= 20) {
        plan = {64, 128, 2};
        return true;
    }
    return false;
}
template <int TM, int BN, int MINB>
inline void m5n_launch_dp4a(const int8_t* q, const uint16_t* d, int rows, int cols, const int8_t* xq, const float* xs,
                            int C, float* out, int ldy, float beta, cudaStream_t s) {
    const dim3 grid((unsigned) ((rows + TM - 1) / TM), (unsigned) ((C + BN - 1) / BN));
    k_m5n_q8_dp4a<TM, BN, MINB><<<grid, 256, 0, s>>>(q, d, rows, cols, xq, xs, C, out, ldy, beta);
}
inline void m5n_launch_dp4a_plan(const M5nDp4aPlan& p, const int8_t* q, const uint16_t* d, int rows, int cols,
                                 const int8_t* xq, const float* xs, int C, float* out, int ldy, float beta, cudaStream_t s) {
    if (p.bn == 256) m5n_launch_dp4a<64, 256, 2>(q, d, rows, cols, xq, xs, C, out, ldy, beta, s);
    else m5n_launch_dp4a<64, 128, 2>(q, d, rows, cols, xq, xs, C, out, ldy, beta, s);
}

// MXFP4 experts on DP4A: a tile = up to 32 picks x 256 output rows, one K block of 32 values a step.  The weight's
// e2m1 codes (int8) are decoded into shared word-major [word][row], the picks' activation block is quantized in shared,
// and each thread computes 8 picks x 4 rows (32 dp4a a pick and row over the block) into f32 with the block scales.
template <bool UP, bool DNCOL>
__global__ void __launch_bounds__(256, 2) k_m5n_moe_dp4a(PfExp E, const PfTile* __restrict__ tiles, int t0,
                                                         const float* __restrict__ xin, const float* __restrict__ wsel,
                                                         float* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) uint32_t wsq[8][G2N + 4];
    __shared__ __align__(16) float wss[G2N];
    __shared__ __align__(16) int8_t xsq[G2M][32];
    __shared__ float xss[G2M];
    __shared__ uint32_t lutLo[256], lutHi[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pg = warp & 3, rc = (warp >> 2) * 128 + lane * 4;
    const bool act = pg * 8 < tl.n;
    if (tid < 256) {
        lutLo[tid] = (uint32_t) (uint8_t) (int8_t) kMx[tid & 15];
        lutHi[tid] = (uint32_t) (uint8_t) (int8_t) kMx[tid >> 4];
    }
    __syncthreads();
    const uint8_t* const base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const uint8_t* const sbase = base + (UP ? UP_QS : DN_QS);
    const int* const rows = E.rows + tl.o0;
    float acc[8][4] = {};
    for (int kb = 0; kb < NB; ++kb) {
        if constexpr (UP || !DNCOL) {
            const size_t r = (size_t) (n0 + tid);
            const uint4 q = __ldg((const uint4*) (base + (r * NB + kb) * 16));
            const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wsq[j][tid] = m5n_dp4a_dec(w[j], lutLo);
                wsq[4 + j][tid] = m5n_dp4a_dec(w[j], lutHi);
            }
            wss[tid] = e8m0_half(__ldg(sbase + r * NB + kb));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kl = warp * 4 + j;
                const uint32_t w = __ldg((const uint32_t*) (base + (size_t) (kb * 32 + kl) * (LAT / 2) + n0 / 2) + lane);
                const int word = kl >> 2, bp = kl & 3, r0 = lane * 8;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (w >> (8 * b)) & 255u;
                    const int8_t c0 = (int8_t) kMx[byte & 15], c1 = (int8_t) kMx[byte >> 4];
                    *((int8_t*) &wsq[word][r0 + 2 * b] + bp) = c0;
                    *((int8_t*) &wsq[word][r0 + 2 * b + 1] + bp) = c1;
                }
            }
            wss[tid] = e8m0_half(__ldg(sbase + (size_t) kb * LAT + n0 + tid));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = warp * 4 + i;
            if (p < tl.n) {
                const int row = UP ? rows[p] / TK : rows[p];
                const float v = __ldg(xin + (size_t) row * K + kb * 32 + lane);
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                float inv;
                asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(amax));
                if (amax <= 0.f) inv = 0.f;
                inv *= 127.f;
                xsq[p][lane] = (int8_t) m5n_dp4a_i8(v, inv);
                if (lane == 0) xss[p] = amax * (1.f / 127.f);
            } else {
                xsq[p][lane] = 0;
                if (lane == 0) xss[p] = 0.f;
            }
        }
        __syncthreads();
        if (act) {
            uint32_t ww[8][4];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint4 v = *(const uint4*) &wsq[w][rc];
                ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
            }
            const float4 sw = *(const float4*) &wss[rc];
            const float swv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = pg * 8 + i;
                if (p >= tl.n) break;
                const uint4 xa = *(const uint4*) &xsq[p][0], xb = *(const uint4*) &xsq[p][16];
                const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d0 = __dp4a((int) ww[w][0], (int) xw[w], d0);
                    d1 = __dp4a((int) ww[w][1], (int) xw[w], d1);
                    d2 = __dp4a((int) ww[w][2], (int) xw[w], d2);
                    d3 = __dp4a((int) ww[w][3], (int) xw[w], d3);
                }
                const float sx = xss[p];
                acc[i][0] = fmaf(swv[0] * sx, (float) d0, acc[i][0]);
                acc[i][1] = fmaf(swv[1] * sx, (float) d1, acc[i][1]);
                acc[i][2] = fmaf(swv[2] * sx, (float) d2, acc[i][2]);
                acc[i][3] = fmaf(swv[3] * sx, (float) d3, acc[i][3]);
            }
        }
        __syncthreads();
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        float4 o;
        if constexpr (UP) {
            o = make_float4(relu2c(acc[i][0]), relu2c(acc[i][1]), relu2c(acc[i][2]), relu2c(acc[i][3]));
        } else {
            const float w = wsel[pick];
            o = make_float4(acc[i][0] * w, acc[i][1] * w, acc[i][2] * w, acc[i][3] * w);
        }
        *(float4*) (out + (size_t) pick * NOUT + n0 + rc) = o;
    }
}
#endif

}  // namespace m5n
