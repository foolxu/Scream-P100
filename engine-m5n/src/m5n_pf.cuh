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
                       const float* __restrict__ ikw, const float* __restrict__ ikb, float eps, int p0) {
    __shared__ float red[32];
    const int tok = blockIdx.x, i = threadIdx.x;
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
template <bool UP>
__global__ void __launch_bounds__(256, 3) k_moe_gemm2(PfExp E, const PfTile* __restrict__ tiles, int t0, const float* __restrict__ xin,
                                                      const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NS = 2 * NB, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) float xs[G2K][G2M + 4];
    __shared__ __align__(16) float ws[G2K][G2N + 4];
    __shared__ float lut[16];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pg = warp & 3, rc = (warp >> 2) * 128 + lane * 4;   // this thread's picks pg*8 .. +7, its rows rc .. rc+3 of the tile
    const bool act = pg * 8 < tl.n;
    if (tid < 16) lut[tid] = kMx[tid];
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const size_t r = (size_t) (n0 + tid);   // this thread's weight row (all 16 k of a step)
    const uint4* qrow = (const uint4*) (base + r * NB * 16);
    const uint8_t* srow = base + (UP ? UP_QS : DN_QS) + r * NB;
    const int* rows = E.rows + tl.o0;
    // this thread's x loads: pick tid / 8, k (tid % 8) * 2 .. +1 of the step
    const int xp = tid >> 3, xk = (tid & 7) * 2;
    const float* xrow = xp < tl.n ? xin + (size_t) (UP ? rows[xp] / TK : rows[xp]) * K + xk : nullptr;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    float2 xv = xrow ? __ldg((const float2*) xrow) : make_float2(0.f, 0.f);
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
            xs[xk][xp] = xv.x;
            xs[xk + 1][xp] = xv.y;
        }
        __syncthreads();
        if (s + 1 < NS) {
            if (s & 1) {
                q = __ldg(qrow + (s + 1) / 2);
                sc = e8m0_half(__ldg(srow + (s + 1) / 2));
            }
            if (xrow) xv = __ldg((const float2*) (xrow + (s + 1) * G2K));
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

}  // namespace m5n
