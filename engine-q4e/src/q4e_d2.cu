// q4e_d2.cu (21 Dec 2026): q4e_d2.hpp's kernels and host side. A translation unit of its own (q4e.cu takes minutes to compile).
// Kernels k_d2_rms .. k_d2_top16: Keoian's engine/src/dflash2.cu (after Megla's engine-inkling2/src/ink2_dflash2.cuh), as they are;
// k_d2_mm: f16 products over groups of 8 rows; k_d2_xchg: q4e's k_w_xchg.
#include "q4e_d2.hpp"

#ifdef Q4E_NO_D2   // builds for cards without the P100's fast f16 arithmetic (build.sh): the engine without the drafter
#include <stdexcept>
namespace q4e {
D2Drafter::D2Drafter(const std::string& gguf, const int*, const cudaStream_t*, bool, int) : g_(gguf) {
    throw std::runtime_error("Q4E_DFLASH2: the DFlash 2 drafter is in the P100 build (sm_60) only");
}
void D2Drafter::enqueue_tap(int, int, const float*, int, cudaStream_t) {}
void D2Drafter::keep(int, int, const std::vector<int>&) {}
void D2Drafter::prompt(int, const std::vector<int>&) {}
int D2Drafter::ctx(const std::vector<int>&) { return 0; }
void D2Drafter::inputs(int) {}
void D2Drafter::enqueue_body(int, cudaStream_t) {}
void D2Drafter::enqueue_tail(int, cudaStream_t, const float*, int) {}
void D2Drafter::results(int) {}
void D2Drafter::row(int, int, const std::vector<int>* const*, std::vector<std::pair<float, int>>&) const {}
}  // namespace q4e
#else

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda (d2): ") + cudaGetErrorString(e_) + " at " #x); \
    } while (0)

namespace q4e {
namespace {

constexpr int N = D2N;
inline unsigned grid(size_t n, int per = 256) { return (unsigned) ((n + per - 1) / per); }

__device__ __forceinline__ __half2 d2_u2h(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return h;
}
__device__ __forceinline__ float d2_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float d2_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}


// y[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w (N values a row, a block a row)
__global__ void __launch_bounds__(256) k_d2_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) t * N;
    float v[D2N / 256], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < D2N / 256; ++k) {
        v[k] = xr[tid + 256 * k];
        ss += v[k] * v[k];
    }
    ss = d2_wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float kk = 1.0f / sqrtf(tot / (float) D2N + eps);
#pragma unroll
    for (int k = 0; k < D2N / 256; ++k) y[(size_t) t * N + tid + 256 * k] = v[k] * kk * w[tid + 256 * k];
}


// the block's input rows: the anchor's embedding row, then the mask token's
__global__ void k_d2_block_in(const float* __restrict__ emb, float* __restrict__ x, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R * N) x[i] = emb[(i < N ? 0 : N) + i % N];
}


// the two-tap grouped dynamic convolution of R rows: out[t][e] = (b[0][e] + d[t][side][0][e / 16]) y[t][e] + (t >= 1: (b[1][e] +
// d[t][side][1][e / 16]) y[t - 1][e]); d = the rows' projections [R][2 sides][2 taps][N / 16], b = the base kernels [2 sides][2 taps][N]
// (llama.cpp build_dflash2_conv). acc: out += it (the residual stream) instead of out = it
__global__ void k_d2_conv(const float* __restrict__ y, const float* __restrict__ d, const float* __restrict__ b, int side, float* __restrict__ out,
                          int acc) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    const float* dt = d + (size_t) t * D2DYN + side * 2 * D2NG;
    const float* bs = b + (size_t) side * 2 * N;
    float o = (bs[e] + dt[e / D2G]) * y[(size_t) t * N + e];
    if (t > 0) o += (bs[N + e] + dt[D2NG + e / D2G]) * y[(size_t) (t - 1) * N + e];
    out[(size_t) t * N + e] = acc ? out[(size_t) t * N + e] + o : o;
}


// per head (D2HD values) of row t at x + t * ldx: rms * w, then NeoX RoPE at *pos0 + t (pairs i, i + 64), in place
__global__ void __launch_bounds__(D2HD) k_d2_headrope(float* x, int ldx, const float* __restrict__ w, float eps, const int* __restrict__ pos0,
                                                      float base) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    float* xr = x + (size_t) t * ldx + h * D2HD;
    float a = xr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * w[i];
    hv[i] = a;
    __syncthreads();
    const float p = (float) (pos0[0] + t);
    const int j = i & 63;
    const float th = p * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    xr[i] = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
}

// k | v rows of nl layers ([T] rows at kv + t * ldkv, layer il's k at il * 2 * D2KVD, its v D2KVD after) into the rings at
// (*pos0 + t) % D2RING: K = rope(rms_head(k) * k_norm), V as it is. A block per (layer, KV head, row)
__global__ void __launch_bounds__(D2HD) k_d2_kvstore(const float* __restrict__ kv, int ldkv, const float* __restrict__ kn, float eps,
                                                     const int* __restrict__ pos0, int posv, float base, __half* __restrict__ kc, __half* __restrict__ vc) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int il = blockIdx.x / D2KVH, h = blockIdx.x % D2KVH, t = blockIdx.y, i = threadIdx.x;
    const float* kr = kv + (size_t) t * ldkv + il * 2 * D2KVD + h * D2HD;
    float a = kr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * kn[il * D2HD + i];
    hv[i] = a;
    __syncthreads();
    const int pos = (pos0 ? pos0[0] : posv) + t;
    const int j = i & 63;
    const float th = (float) pos * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    const float o = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
    const size_t at = ((size_t) il * D2RING + pos % D2RING) * D2KVD + h * D2HD + i;
    kc[at] = __float2half(o);
    vc[at] = __float2half(kr[D2KVD + i]);
}


// the block's attention, a part of D2KC keys of one KV head for R rows x 4 of its 8 query heads (blockIdx.y = KV head * 2 + half):
// keys j in [j0, j0 + D2KC) of the ring; row t sees max(P - (D2WIN - 1) + t, vlo) <= j <= P + t (causal; P = ctl[0], vlo = ctl[1]: the
// oldest position the ring holds). q: row t's head h at q + t * ldq + h * D2HD. Out (m, l, acc[D2HD]) per (t, head, part). 21 Dec: q
// staged in f16 and the products in f16 (HFMA2): 29 KB of shared memory, two blocks an SM instead of one
__global__ void __launch_bounds__(256) k_d2_attn(const float* __restrict__ q, int ldq, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 const int* __restrict__ ctl, int R, float* __restrict__ part) {
    __shared__ uint2 qs[D2BLK * 4][D2HD / 4 + 1];
    __shared__ uint2 ks[D2KC][D2HD / 4 + 1];
    __shared__ uint2 vs[D2KC][D2HD / 4];
    __shared__ __align__(8) __half ps[D2BLK][D2KC + 1][4];
    const int p = blockIdx.x, g = blockIdx.y >> 1, hb = g * D2QPK + (blockIdx.y & 1) * 4, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int P = ctl[0], vlo = ctl[1], lo = P - (D2WIN - 1);
    const int jb = max(max(0, lo), vlo), j0 = jb + p * D2KC, hi = P + R, j1 = min(hi, j0 + D2KC), nq = R * 4;
    for (int i = tid; i < nq * D2HD / 4; i += 256) {   // query qi = t * 4 + k: row t, head hb + k
        const int qi = i / (D2HD / 4), dd = i % (D2HD / 4);
        const float4 f = *(const float4*) (q + (size_t) (qi >> 2) * ldq + (hb + (qi & 3)) * D2HD + 4 * dd);
        const __half2 h[2] = {__floats2half2_rn(f.x, f.y), __floats2half2_rn(f.z, f.w)};
        memcpy(&qs[qi][dd], h, 8);
    }
    for (int i = tid; i < D2KC * D2HD / 4; i += 256) {
        const int jj = i / (D2HD / 4), dd = i % (D2HD / 4), j = j0 + jj;
        uint2 kv = make_uint2(0u, 0u), vv = kv;
        if (j < j1) {
            const size_t r = (size_t) (j % D2RING) * D2KVD + g * D2HD + 4 * dd;
            kv = *(const uint2*) (kc + r);
            vv = *(const uint2*) (vc + r);
        }
        ks[jj][dd] = kv;
        vs[jj][dd] = vv;
    }
    __syncthreads();
    const float scl = 1.0f / sqrtf((float) D2HD);
    // a warp: queries 4 w .. 4 w + 3 (a row's 4 heads), a lane a key; the key's words loaded once for the four
    const int t = w, j = j0 + l;
    if (t < R) {
        __half2 a[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i][0] = a[i][1] = d2_u2h(0u);
#pragma unroll 8
        for (int dd = 0; dd < D2HD / 4; ++dd) {
            const uint2 kv = ks[l][dd];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 qv = qs[w * 4 + i][dd];
                a[i][0] = __hfma2(d2_u2h(qv.x), d2_u2h(kv.x), a[i][0]), a[i][1] = __hfma2(d2_u2h(qv.y), d2_u2h(kv.y), a[i][1]);
            }
        }
        const bool in = j < j1 && j >= lo + t && j <= P + t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(a[i][0]), f1 = __half22float2(a[i][1]);
            const float s = in ? (f.x + f.y + f1.x + f1.y) * scl : -INFINITY;
            const float m = d2_wmax(s);
            const float e = m == -INFINITY ? 0.0f : expf(s - m);
            const float sum = d2_wsum(e);
            ps[w][l][i] = __float2half_rn(e);
            float* o = part + (((size_t) t * D2H + hb + i) * D2NP + p) * (D2HD + 2);
            if (l == 0) o[0] = m, o[1] = sum;
        }
    }
    __syncthreads();
    if (t < R) {
        __half2 a[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i][0] = a[i][1] = d2_u2h(0u);
#pragma unroll 8
        for (int jj = 0; jj < D2KC; ++jj) {   // a lane 4 of the head's values
            const uint2 v = vs[jj][l], pw = *(const uint2*) &ps[w][jj][0];
            const uint32_t pq[4] = {(pw.x & 0xFFFFu) * 0x10001u, (pw.x >> 16) * 0x10001u, (pw.y & 0xFFFFu) * 0x10001u, (pw.y >> 16) * 0x10001u};
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i][0] = __hfma2(d2_u2h(pq[i]), d2_u2h(v.x), a[i][0]), a[i][1] = __hfma2(d2_u2h(pq[i]), d2_u2h(v.y), a[i][1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* o = part + (((size_t) t * D2H + hb + i) * D2NP + p) * (D2HD + 2) + 2 + l * 4;
            const float2 f = __half22float2(a[i][0]), f1 = __half22float2(a[i][1]);
            o[0] = f.x, o[1] = f.y, o[2] = f1.x, o[3] = f1.y;
        }
    }
}
__global__ void __launch_bounds__(D2HD) k_d2_comb(const float* __restrict__ part, float* __restrict__ out) {   // out [R][D2H][D2HD]
    __shared__ float fs[D2NP];
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const float* p = part + ((size_t) t * D2H + h) * D2NP * (D2HD + 2);
    float m = -INFINITY, ls = 0.f;   // part i's best score and its sum
    if (i < D2NP) m = p[(size_t) i * (D2HD + 2)], ls = p[(size_t) i * (D2HD + 2) + 1];
    __shared__ float r4[4], l4[4];
    const float mw = d2_wmax(m);
    if ((i & 31) == 0) r4[i >> 5] = mw;
    __syncthreads();
    const float M = fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3]));
    const float f = ls == 0.f ? 0.f : expf(m - M);
    if (i < D2NP) fs[i] = f;
    const float lw = d2_wsum(ls * f);
    if ((i & 31) == 0) l4[i >> 5] = lw;
    __syncthreads();
    const float L = l4[0] + l4[1] + l4[2] + l4[3];
    float acc = 0.f;
    static_assert(D2NP == 65, "k_d2_comb's steps");
    for (int k = 0; k < D2NP; k += 13) {   // 13 parts' values on their way at once
        float v[13];
#pragma unroll
        for (int j = 0; j < 13; ++j) v[j] = p[(size_t) (k + j) * (D2HD + 2) + 2 + i];
#pragma unroll
        for (int j = 0; j < 13; ++j) acc += v[j] * fs[k + j];
    }
    out[((size_t) t * D2H + h) * D2HD + i] = L > 0.0f ? acc / L : 0.0f;
}

// a top-D2K (values descending, ties: the smaller index first) of the entries [p * span, min(n, (p + 1) * span)) of row r (r =
// blockIdx.x, p = blockIdx.y; row r's entries at v + r * ldv); the ids are the entry's index, or ids_in[] at the same place.
// Out [rows][gridDim.y][D2K]. Two passes make a row's top D2K (D2TS parts, then the D2TS x D2K kept). After Megla's k_d2_top16
__device__ __forceinline__ bool d2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__global__ void __launch_bounds__(128) k_d2_top16(const float* __restrict__ v, const int* __restrict__ ids_in, int ldv, int n, int span,
                                                  float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float sv[128 * D2K];
    __shared__ int si[128 * D2K];
    __shared__ float rv[4];
    __shared__ int ri[4], rp[4];
    const int tid = threadIdx.x, row = blockIdx.x, p = blockIdx.y;
    const float* x = v + (size_t) row * ldv;
    const int* xi = ids_in ? ids_in + (size_t) row * ldv : nullptr;
    const int e0 = p * span, e1 = min(n, e0 + span);
    float tv[D2K];
    int ti[D2K];
#pragma unroll
    for (int k = 0; k < D2K; ++k) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = e0 + tid; i < e1; i += 128) {
        const float a = x[i];
        const int id = xi ? xi[i] : i;
        if (id >= 0 && d2_better(a, id, tv[D2K - 1], ti[D2K - 1])) {
            float ca = a;
            int ci = id;
#pragma unroll
            for (int k = 0; k < D2K; ++k)
                if (d2_better(ca, ci, tv[k], ti[k])) {
                    const float sa = tv[k];
                    const int sj = ti[k];
                    tv[k] = ca;
                    ti[k] = ci;
                    ca = sa;
                    ci = sj;
                }
        }
    }
#pragma unroll
    for (int k = 0; k < D2K; ++k) { sv[tid * D2K + k] = tv[k]; si[tid * D2K + k] = ti[k]; }
    __syncthreads();
    int head = 0;
    float* o = ov + ((size_t) row * gridDim.y + p) * D2K;
    int* oid = oi + ((size_t) row * gridDim.y + p) * D2K;
    for (int r = 0; r < D2K; ++r) {
        float bv = head < D2K ? sv[tid * D2K + head] : -INFINITY;
        int bi = head < D2K ? si[tid * D2K + head] : 0x7fffffff, bp = tid;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, s), p2 = __shfl_xor_sync(0xffffffffu, bp, s);
            if (d2_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bp = p2; }
        }
        if ((tid & 31) == 0) { rv[tid >> 5] = bv; ri[tid >> 5] = bi; rp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 4; ++k)
                if (d2_better(rv[k], ri[k], rv[0], ri[0])) { rv[0] = rv[k]; ri[0] = ri[k]; rp[0] = rp[k]; }
            o[r] = rv[0];
            oid[r] = ri[0] == 0x7fffffff ? -1 : ri[0];
        }
        __syncthreads();
        if (tid == rp[0]) ++head;
        __syncthreads();
    }
}

// h = silu(gate) * up over this card's D2FH units, gu: [R][gate | up]
__global__ void k_d2_swiglu(const float* __restrict__ gu, float* __restrict__ h, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * D2FH) return;
    const int t = i / D2FH, e = i % D2FH;
    const float g = gu[(size_t) t * 2 * D2FH + e];
    h[i] = g / (1.0f + expf(-g)) * gu[(size_t) t * 2 * D2FH + D2FH + e];
}

// Y [R][M] = X [R][512 NC] . W^T for Q8_0 rows, in f16 (HFMA2; the drafter only: its last bits do not matter). A block stages 8 rows of X
// (group blockIdx.y) as f16, a warp takes 4 rows of W at a time, a lane 16 columns of each 512 (its 8 rows of X loaded once for the 4 rows
// of W); f16 sums over a lane's columns (32 or 48 products a half), then f32 over the warp. Lanes 4 .. 7 of every 8 take their second
// 8 columns first, so a warp's 16-byte loads of X fall on different banks. The grid may be smaller than the rows (the warps loop)
// NP > 1: Y = sum over the pieces p of X_p . W_p^T, X_p = X + p xstep, W_p = the p-th [M][KK] matrix (fc's five taps in one launch)
template <int NC, int WPB, int NP = 1>
__global__ void __launch_bounds__(WPB * 32) k_d2_mm(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int M, const float* __restrict__ X, int ldx,
                                                    float* __restrict__ Y, int ldy, int R, size_t xstep = 0) {
    constexpr int KK = 512 * NC, TT = 8, RL = 4;
    __shared__ uint4 xs[TT * KK / 8];
    const int g0 = blockIdx.y * TT;
    float ac[NP > 1 ? RL : 1][NP > 1 ? TT : 1];
    if constexpr (NP > 1)
#pragma unroll
        for (int i = 0; i < RL * TT; ++i) ac[i / TT][i % TT] = 0.f;
  for (int np = 0; np < NP; ++np, q += (size_t) M * KK, d += (size_t) M * (KK >> 5), X += xstep) {
    if (np) __syncthreads();
    for (int e = threadIdx.x; e < TT * KK / 8; e += WPB * 32) {
        const int t = g0 + e / (KK / 8), c = 8 * (e % (KK / 8));
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t < R) {
            const float4 f = *(const float4*) (X + (size_t) t * ldx + c), g = *(const float4*) (X + (size_t) t * ldx + c + 4);
            const __half2 h[4] = {__floats2half2_rn(f.x, f.y), __floats2half2_rn(f.z, f.w), __floats2half2_rn(g.x, g.y), __floats2half2_rn(g.z, g.w)};
            memcpy(&v, h, 16);
        }
        xs[e] = v;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sw = (lane >> 2) & 1;
    const __half2 o = d2_u2h(0x64806480u);   // 1152 = 1024 + 128
    int4 w[RL];
    float sc[RL];
    auto fetch = [&](int r0, int j) {
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int r = min(r0 + i, M - 1);
            w[i] = __ldg((const int4*) (q + (size_t) r * KK + 512 * j + 16 * lane));
            sc[i] = __half2float(__ushort_as_half(__ldg(d + (size_t) r * (KK >> 5) + 16 * j + (lane >> 1))));
        }
    };
    int r0 = (blockIdx.x * WPB + warp) * RL;
    fetch(r0, 0);
    __syncthreads();
    for (; r0 < M; r0 += gridDim.x * WPB * RL, fetch(r0, 0)) {
        __half2 a[RL][TT];
#pragma unroll
        for (int i = 0; i < RL; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = d2_u2h(0u);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            __half2 wh[RL][8];
#pragma unroll
            for (int i = 0; i < RL; ++i) {   // d q in f16, the lane's first 8 columns to multiply first
                const __half2 dd = __float2half2_rn(sc[i]);
                const uint32_t u0 = (uint32_t) (sw ? w[i].z : w[i].x) ^ 0x80808080u, u1 = (uint32_t) (sw ? w[i].w : w[i].y) ^ 0x80808080u;
                const uint32_t u2 = (uint32_t) (sw ? w[i].x : w[i].z) ^ 0x80808080u, u3 = (uint32_t) (sw ? w[i].y : w[i].w) ^ 0x80808080u;
                const uint32_t u[4] = {u0, u1, u2, u3};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wh[i][2 * k] = __hmul2(__hsub2(d2_u2h(__byte_perm(u[k], 0x64646464u, 0x4140u)), o), dd);
                    wh[i][2 * k + 1] = __hmul2(__hsub2(d2_u2h(__byte_perm(u[k], 0x64646464u, 0x4342u)), o), dd);
                }
            }
            if (j + 1 < NC) fetch(r0, j + 1);
#pragma unroll
            for (int v = 0; v < 2; ++v)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const uint4 x = xs[t * (KK / 8) + 64 * j + 2 * lane + (v ^ sw)];
#pragma unroll
                    for (int i = 0; i < RL; ++i) {
                        a[i][t] = __hfma2(wh[i][4 * v], d2_u2h(x.x), a[i][t]);
                        a[i][t] = __hfma2(wh[i][4 * v + 1], d2_u2h(x.y), a[i][t]);
                        a[i][t] = __hfma2(wh[i][4 * v + 2], d2_u2h(x.z), a[i][t]);
                        a[i][t] = __hfma2(wh[i][4 * v + 3], d2_u2h(x.w), a[i][t]);
                    }
                }
        }
#pragma unroll
        for (int i = 0; i < RL; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float2 f = __half22float2(a[i][t]);
                float u = f.x + f.y;
                if constexpr (NP > 1) {   // (one group of rows a warp: the grid has a block for every 4 WPB rows)
                    u = ac[i][t] += u;
                    if (np < NP - 1) continue;
                }
                const float v = d2_wsum(u);
                if (lane == 0 && r0 + i < M && g0 + t < R) Y[(size_t) (g0 + t) * ldy + r0 + i] = v;
            }
    }
  }
}
void mm(const D2Mat& m, const float* X, int ldx, float* Y, int ldy, int R, cudaStream_t st) {
    const unsigned gy = grid(R, 8);
    if (m.cols == 2048) k_d2_mm<4, 8><<<dim3(gy > 1 ? grid(m.rows, 32) : std::min(grid(m.rows, 32), 112u), gy), 256, 0, st>>>(m.q, m.d, m.rows, X, ldx, Y, ldy, R);
    else if (m.cols == 3072) k_d2_mm<6, 10><<<dim3(grid(m.rows, 40), gy), 320, 0, st>>>(m.q, m.d, m.rows, X, ldx, Y, ldy, R);
    else throw std::runtime_error("dflash2: no product for " + std::to_string(m.cols) + " columns");
    CK(cudaPeekAtLastError());   // (a launch the card refuses)
}
__global__ void k_d2_copy(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i < n) ((float4*) y)[i] = ((const float4*) x)[i];
}
// the kept rows row0 .. row0 + n - 1 of a window's five taps behind the at rows that wait
__global__ void k_d2_pend(const float* __restrict__ taps, float* __restrict__ pend, int row0, int n, int at) {
    const int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i < n * N) ((float4*) (pend + ((size_t) k * D2PEND + at) * N))[i] = ((const float4*) (taps + ((size_t) k * D2T + row0) * N))[i];
}
// this card's partial sums out, the other card's in (k_w_xchg): both cards add card 0's first
__global__ void __launch_bounds__(1024) k_d2_xchg(const float* __restrict__ part, float* slot, volatile unsigned* flag, const float* other_slot,
                                                  volatile unsigned* other_flag, unsigned* cnt, float* __restrict__ full, int c, int n) {
    const unsigned k = cnt[0];
    float* s = slot + (size_t) (k & 1) * D2BLK * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag = k + 1;
        const long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0)
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: the drafter's exchange %u waits too long\n", k);
                __trap();
            }
        __threadfence_system();
    }
    __syncthreads();
    const float* o = other_slot + (size_t) (k & 1) * D2BLK * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float mine = part[i], theirs = __ldcv(o + i);
        full[i] = c == 0 ? mine + theirs : theirs + mine;
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}

float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return (s ? -1.f : 1.f) * (float) m * 0x1p-24f;
    const uint32_t u = s | (e == 31 ? 0x7F800000u : (e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

D2Drafter::D2Drafter(const std::string& gguf, const int dev[2], const cudaStream_t st[2], bool p2p, int vocab) : g_(gguf) {
    const auto num = [&](const char* key, long long want) {
        const long long v = (long long) g_.i(key);
        if (want >= 0 && v != want) throw std::runtime_error(std::string("dflash2: ") + key + " = " + std::to_string(v) + ", this build is for " + std::to_string(want));
        return v;
    };
    num("dflash.block_count", D2L), num("dflash.embedding_length", N), num("dflash.feed_forward_length", D2FF), num("dflash.attention.head_count", D2H);
    num("dflash.attention.head_count_kv", D2KVH), num("dflash.block_size", D2BLK), num("dflash.conv_kernel_size", 2), num("dflash.conv_group_size", D2G);
    num("dflash.selector_rank", D2RANK), num("dflash.selector_top_k", D2K), num("dflash.attention.sliding_window", D2WIN);
    mask_ = (int) num("tokenizer.ggml.mask_token_id", -1);
    if (mask_ < 0 || mask_ >= vocab) throw std::runtime_error("dflash2: the mask token is outside the model's vocabulary");
    if (g_.has("dflash.rope.freq_base")) base_ = (float) g_.f("dflash.rope.freq_base");
    if (g_.has("dflash.attention.layer_norm_rms_epsilon")) eps_ = (float) g_.f("dflash.attention.layer_norm_rms_epsilon");
    const std::vector<int64_t> tl = g_.ia("dflash.target_layers");
    if ((int) tl.size() != D2TAPS) throw std::runtime_error("dflash2: " + std::to_string(tl.size()) + " target layers");
    for (int k = 0; k < D2TAPS; ++k) {
        if (tl[(size_t) k] < 0 || tl[(size_t) k] > 1000 || (k && tl[(size_t) k] <= tl[(size_t) k - 1])) throw std::runtime_error("dflash2: target layers");
        tapk_.resize((size_t) tl[(size_t) k] + 1, -1);
        tapk_[(size_t) tl[(size_t) k]] = k;
    }
    for (const char* n : {"selector_predecessor.weight", "selector_successor.weight"}) {
        const GTensor& t = g_.t(n);
        if (t.type != G_Q8_0 || t.ne[0] != D2RANK || t.ne[1] != vocab) throw std::runtime_error(std::string("dflash2: ") + n + ": not [vocabulary][256] Q8_0");
    }
    const auto T = [&](int il, const char* name) -> const GTensor& { return g_.t("blk." + std::to_string(il) + "." + name); };
    for (int c = 0; c < 2; ++c) {
        D2Card& d = k_[c];
        d.dev = dev[c], d.c = c, d.st = st[c];
        CK(cudaSetDevice(d.dev));
        size_t used = 0;
        const auto mal = [&](size_t b) {
            void* p = nullptr;
            if (cudaMalloc(&p, b) != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error("dflash2: no room for " + std::to_string(b >> 20) + " MiB on card " + std::to_string(c) + " (" + std::to_string(used >> 20) + " MiB taken)");
            }
            CK(cudaMemset(p, 0, b));
            used += b;
            return p;
        };
        const auto fl = [&](size_t n) { return (float*) mal(n * 4); };
        // rows [r0, r1) of each tensor (r1 < 0: all), columns [c0, c0 + nc), stacked
        struct Part {
            const GTensor* t;
            int r0, r1;
        };
        const auto up = [&](const std::vector<Part>& ts, int c0, int nc, int8_t* qp = nullptr, uint16_t* dp = nullptr) {   // (qp, dp: where to)
            D2Mat m;
            m.cols = nc;
            std::vector<int8_t> q;
            std::vector<uint16_t> sc;
            for (const Part& p : ts) {
                if (p.t->type != G_Q8_0) throw std::runtime_error("dflash2: " + p.t->name + " is not Q8_0");
                if (c0 + nc > p.t->ne[0]) throw std::runtime_error("dflash2: " + p.t->name + ": columns");
                const int r1 = p.r1 < 0 ? (int) p.t->ne[1] : p.r1;
                const size_t rb = p.t->row_bytes();
                for (int r = p.r0; r < r1; ++r, ++m.rows) {
                    const uint8_t* row = p.t->data + (size_t) r * rb + (size_t) (c0 / 32) * 34;
                    for (int b = 0; b < nc / 32; ++b, row += 34) {
                        uint16_t s;
                        std::memcpy(&s, row, 2);
                        sc.push_back(s);
                        q.insert(q.end(), (const int8_t*) row + 2, (const int8_t*) row + 34);
                    }
                }
            }
            m.q = qp ? qp : (int8_t*) mal(q.size()), m.d = dp ? dp : (uint16_t*) mal(sc.size() * 2);
            CK(cudaMemcpy(m.q, q.data(), q.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(m.d, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
            return m;
        };
        const auto f32 = [&](const std::vector<const GTensor*>& ts, size_t each) {
            std::vector<float> v;
            for (const GTensor* t : ts) {
                if (t->type != G_F32 || t->nbytes != each * 4) throw std::runtime_error("dflash2: " + t->name + ": not " + std::to_string(each) + " f32 values");
                v.insert(v.end(), (const float*) t->data, (const float*) t->data + each);
            }
            float* p = fl(v.size());
            CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            return p;
        };
        {   // fc's five N-column blocks one after another (k_d2_mm's pieces)
            int8_t* q = (int8_t*) mal((size_t) D2TAPS * N * N);
            uint16_t* sc = (uint16_t*) mal((size_t) D2TAPS * N * (N / 32) * 2);
            for (int k = 0; k < D2TAPS; ++k) {
                d.fck[k] = up({{&g_.t("fc.weight"), 0, -1}}, k * N, N, q + (size_t) k * N * N, sc + (size_t) k * N * (N / 32));
                if (d.fck[k].rows != N) throw std::runtime_error("dflash2: fc.weight's rows");
            }
        }
        std::vector<Part> kv;
        std::vector<const GTensor*> kn;
        for (int il = 0; il < D2L; ++il) {
            const Part pk{&T(il, "attn_k.weight"), 0, -1}, pv{&T(il, "attn_v.weight"), 0, -1};
            kv.push_back(pk), kv.push_back(pv), kn.push_back(&T(il, "attn_k_norm.weight"));
            d.qkv[il] = up({{&T(il, "attn_q.weight"), 0, -1}, pk, pv}, 0, N);
            d.wo[il] = up({{&T(il, "attn_output.weight"), 0, -1}}, 0, D2Q);
            d.gu[il] = up({{&T(il, "ffn_gate.weight"), c * D2FH, (c + 1) * D2FH}, {&T(il, "ffn_up.weight"), c * D2FH, (c + 1) * D2FH}}, 0, N);
            d.down[il] = up({{&T(il, "ffn_down.weight"), 0, -1}}, c * D2FH, D2FH);
            d.aproj[il] = up({{&T(il, "attn_conv_proj.weight"), 0, -1}}, 0, N);
            d.mproj[il] = up({{&T(il, "ffn_conv_proj.weight"), 0, -1}}, 0, N);
            if (d.qkv[il].rows != D2QKV || d.wo[il].rows != N || d.gu[il].rows != D2FF || d.down[il].rows != N || d.aproj[il].rows != D2DYN || d.mproj[il].rows != D2DYN)
                throw std::runtime_error("dflash2: layer " + std::to_string(il) + ": shapes this build does not know");
            d.anorm[il] = f32({&T(il, "attn_norm.weight")}, N), d.fnorm[il] = f32({&T(il, "ffn_norm.weight")}, N);
            d.qn[il] = f32({&T(il, "attn_q_norm.weight")}, D2HD);
            d.abase[il] = f32({&T(il, "attn_conv_base")}, (size_t) 4 * N), d.mbase[il] = f32({&T(il, "ffn_conv_base")}, (size_t) 4 * N);
        }
        d.kv_all = up(kv, 0, N);
        d.kn_all = f32(kn, D2HD);
        d.selh = up({{&g_.t("selector_hidden.weight"), 0, -1}}, 0, N);
        d.hnorm = f32({&g_.t("enc.output_norm.weight")}, N), d.onorm = f32({&g_.t("output_norm.weight")}, N);
        d.kc = (uint16_t*) mal((size_t) D2L * D2RING * D2KVD * 2), d.vc = (uint16_t*) mal((size_t) D2L * D2RING * D2KVD * 2);
        d.taps = fl((size_t) D2TAPS * D2T * N), d.pend = fl((size_t) D2TAPS * D2PEND * N), d.pcx = fl((size_t) D2WIN * N);
        d.cx = fl((size_t) D2PEND * N), d.xin = fl((size_t) D2CH * N), d.kvb = fl((size_t) D2CH * D2L * 2 * D2KVD);
        d.emb = fl((size_t) 2 * N), d.x = fl((size_t) D2BLK * N), d.xn = fl((size_t) D2BLK * N), d.cv = fl((size_t) D2BLK * N), d.dyn = fl((size_t) D2BLK * D2DYN);
        d.qkvb = fl((size_t) D2BLK * D2QKV), d.ao = fl((size_t) D2BLK * D2Q), d.o = fl((size_t) D2BLK * N), d.op = fl((size_t) D2BLK * N);
        d.gub = fl((size_t) D2BLK * D2FF), d.h = fl((size_t) D2BLK * D2FH), d.part = fl((size_t) D2BLK * D2H * D2NP * (D2HD + 2)), d.hid = fl((size_t) D2BLK * N);
        d.gout = fl((size_t) D2BLK * D2RANK), d.tv1 = fl((size_t) D2BLK * D2TS * D2K), d.tv = fl((size_t) D2BLK * D2K);
        d.ti1 = (int*) mal((size_t) D2BLK * D2TS * D2K * 4), d.ti = (int*) mal((size_t) D2BLK * D2K * 4), d.ctl = (int*) mal(16), d.cnt = (unsigned*) mal(4);
        if (p2p) d.rs = fl((size_t) 2 * D2BLK * N), d.rf = (unsigned*) mal(256);
        bytes = std::max(bytes, used);
    }
    const auto hal = [&](size_t b) {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, b, cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(p, 0, b);
        return p;
    };
    for (int c = 0; c < 2; ++c) {   // card to card: a card writes into the other's memory and reads its own; else through page-locked memory
        D2Card &d = k_[c], &o = k_[1 - c];
        if (p2p) d.xs = o.rs, d.xf = o.rf;
        else d.xs = (float*) hal((size_t) 2 * D2BLK * N * 4), d.xf = (unsigned*) hal(256);
    }
    if (!p2p)
        for (int c = 0; c < 2; ++c) k_[c].rs = k_[1 - c].xs, k_[c].rf = k_[1 - c].xf;
    h_emb_ = (float*) hal((size_t) 2 * N * 4), h_tv_ = (float*) hal((size_t) 2 * D2BLK * D2K * 4), h_gate_ = (float*) hal((size_t) D2BLK * D2RANK * 4);
    h_ti_ = (int*) hal((size_t) 2 * D2BLK * D2K * 4), h_ctl_ = (int*) hal(16);
    rt_.assign(D2RING, -1);
}

void D2Drafter::enqueue_tap(int c, int k, const float* mixed, int T, cudaStream_t st) {
    k_d2_copy<<<grid((size_t) T * N / 4), 256, 0, st>>>(mixed, k_[c].taps + (size_t) k * D2T * N, T * N);
}

// blocks run lately: the kept rows go into the rings right after their window, while the host sends its tokens, not in front of the next
// block (in prose they wait until D2PEND are there)
static int d2_lately = 0;

void D2Drafter::keep(int row0, int n, const std::vector<int>& hist) {
    const int pos0 = (int) hist.size() - n;
    if (n < 1 || n > D2T || pos0 < 0) return;
    if (pos0 < lo_ || pos0 > hi_) lo_ = hi_ = pos0, npend_ = 0;   // nothing older joins up with them
    else npend_ = std::max(0, npend_ - (hi_ - pos0)), hi_ = pos0;   // (a rewound conversation goes on from there)
    if (npend_ + n > D2PEND) flush();
    for (D2Card& d : k_) {
        CK(cudaSetDevice(d.dev));
        k_d2_pend<<<dim3(grid((size_t) n * N / 4), D2TAPS), 256, 0, d.st>>>(d.taps, d.pend, row0, n, npend_);
    }
    for (int j = 0; j < n; ++j) rt_[(size_t) ((pos0 + j) % D2RING)] = hist[(size_t) (pos0 + j)];
    npend_ += n, hi_ = pos0 + n;
    lo_ = std::max(lo_, hi_ + D2BLK - D2RING);
    if (d2_lately > 0) --d2_lately, flush();
}

void D2Drafter::ingest(int c, const float* cx, int n, int pos0) {
    D2Card& d = k_[c];
    CK(cudaSetDevice(d.dev));
    for (int a = 0; a < n; a += D2CH) {
        const int m = std::min(D2CH, n - a);
        k_d2_rms<<<m, 256, 0, d.st>>>(cx + (size_t) a * N, d.hnorm, d.xin, eps_);
        mm(d.kv_all, d.xin, N, d.kvb, D2L * 2 * D2KVD, m, d.st);
        k_d2_kvstore<<<dim3(D2L * D2KVH, m), D2HD, 0, d.st>>>(d.kvb, D2L * 2 * D2KVD, d.kn_all, eps_, nullptr, pos0 + a, base_, (__half*) d.kc, (__half*) d.vc);
    }
}

void D2Drafter::flush() {
    if (npend_ == 0) return;
    for (int c = 0; c < 2; ++c) {
        D2Card& d = k_[c];
        CK(cudaSetDevice(d.dev));
        k_d2_mm<4, 8, D2TAPS><<<dim3(grid(N, 32), grid(npend_, 8)), 256, 0, d.st>>>(d.fck[0].q, d.fck[0].d, N, d.pend, N, d.cx, N, npend_, (size_t) D2PEND * N);
        ingest(c, d.cx, npend_, hi_ - npend_);
    }
    npend_ = 0;
}

void D2Drafter::prompt(int from, const std::vector<int>& hist) {
    const int to = (int) hist.size(), n = to - from;
    if (n < 1 || n > D2WIN || from < 0) return;
    if (from >= lo_ && from <= hi_) {   // it goes on from rows the drafter has (a short read)
        npend_ = std::max(0, npend_ - (hi_ - from)), hi_ = from;
        flush();
    } else {
        lo_ = from, npend_ = 0;
    }
    hi_ = to;
    lo_ = std::max(lo_, hi_ + D2BLK - D2RING);
    for (int c = 0; c < 2; ++c) ingest(c, k_[c].pcx, n, from);
    for (int p = from; p < to; ++p) rt_[(size_t) (p % D2RING)] = hist[(size_t) p];
}

int D2Drafter::ctx(const std::vector<int>& hist) {
    const int P = (int) hist.size();
    if (P < 1 || hi_ != P) return 0;
    int p = P;
    while (p > lo_ && P - p < D2WIN && rt_[(size_t) ((p - 1) % D2RING)] == hist[(size_t) (p - 1)]) --p;
    if (p > lo_ && P - p < D2WIN) lo_ = p;   // the rows before p are another conversation's
    return P - lo_;
}

void D2Drafter::inputs(int P) {
    d2_lately = 4;
    flush();
    h_ctl_[0] = P, h_ctl_[1] = lo_;
    for (D2Card& d : k_) {
        CK(cudaSetDevice(d.dev));
        CK(cudaMemcpyAsync(d.emb, h_emb_, (size_t) 2 * N * 4, cudaMemcpyHostToDevice, d.st));
        CK(cudaMemcpyAsync(d.ctl, h_ctl_, 8, cudaMemcpyHostToDevice, d.st));
    }
}

void D2Drafter::enqueue_body(int c, cudaStream_t st) { enqueue_layers(c, st, D2L); }

void D2Drafter::enqueue_layers(int c, cudaStream_t st, int layers) {
    const D2Card& d = k_[c];
    const int R = D2BLK;
    const dim3 cg(grid(N), R);
    k_d2_block_in<<<grid((size_t) R * N), 256, 0, st>>>(d.emb, d.x, R);
    for (int il = 0; il < layers; ++il) {
        k_d2_rms<<<R, 256, 0, st>>>(d.x, d.anorm[il], d.xn, eps_);
        mm(d.aproj[il], d.xn, N, d.dyn, D2DYN, R, st);
        k_d2_conv<<<cg, 256, 0, st>>>(d.xn, d.dyn, d.abase[il], 0, d.cv, 0);
        mm(d.qkv[il], d.cv, N, d.qkvb, D2QKV, R, st);
        k_d2_headrope<<<dim3(D2H, R), D2HD, 0, st>>>(d.qkvb, D2QKV, d.qn[il], eps_, d.ctl, base_);
        k_d2_kvstore<<<dim3(D2KVH, R), D2HD, 0, st>>>(d.qkvb + D2Q, D2QKV, d.kn_all + (size_t) il * D2HD, eps_, d.ctl, 0, base_,
                                                    (__half*) d.kc + (size_t) il * D2RING * D2KVD, (__half*) d.vc + (size_t) il * D2RING * D2KVD);
        k_d2_attn<<<dim3(D2NP, D2KVH * 2), 256, 0, st>>>(d.qkvb, D2QKV, (const __half*) d.kc + (size_t) il * D2RING * D2KVD,
                                                        (const __half*) d.vc + (size_t) il * D2RING * D2KVD, d.ctl, R, d.part);
        k_d2_comb<<<dim3(D2H, R), D2HD, 0, st>>>(d.part, d.ao);
        mm(d.wo[il], d.ao, D2Q, d.o, N, R, st);
        k_d2_conv<<<cg, 256, 0, st>>>(d.o, d.dyn, d.abase[il], 1, d.x, 1);
        k_d2_rms<<<R, 256, 0, st>>>(d.x, d.fnorm[il], d.xn, eps_);
        mm(d.mproj[il], d.xn, N, d.dyn, D2DYN, R, st);
        k_d2_conv<<<cg, 256, 0, st>>>(d.xn, d.dyn, d.mbase[il], 0, d.cv, 0);
        mm(d.gu[il], d.cv, N, d.gub, D2FF, R, st);
        k_d2_swiglu<<<grid((size_t) R * D2FH), 256, 0, st>>>(d.gub, d.h, R);
        mm(d.down[il], d.h, D2FH, d.op, N, R, st);
        k_d2_xchg<<<1, 1024, 0, st>>>(d.op, d.xs, d.xf, d.rs, d.rf, d.cnt, d.o, c, R * N);
        k_d2_conv<<<cg, 256, 0, st>>>(d.o, d.dyn, d.mbase[il], 1, d.x, 1);
    }
    k_d2_rms<<<D2DR, 256, 0, st>>>(d.x + N, d.onorm, d.hid, eps_);   // rows 1 .. : the head's input
}

void D2Drafter::enqueue_tail(int c, cudaStream_t st, const float* logits, int nv) {
    const D2Card& d = k_[c];
    k_d2_top16<<<dim3(D2DR, D2TS), 128, 0, st>>>(logits, nullptr, nv, nv, (nv + D2TS - 1) / D2TS, d.tv1, d.ti1);
    k_d2_top16<<<dim3(D2DR, 1), 128, 0, st>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, d.tv, d.ti);
    if (c == 0) mm(d.selh, d.hid, N, d.gout, D2RANK, D2DR, st);
}

void D2Drafter::results(int c) {
    const D2Card& d = k_[c];
    CK(cudaSetDevice(d.dev));
    CK(cudaMemcpyAsync(h_tv_ + (size_t) c * D2BLK * D2K, d.tv, (size_t) D2DR * D2K * 4, cudaMemcpyDeviceToHost, d.st));
    CK(cudaMemcpyAsync(h_ti_ + (size_t) c * D2BLK * D2K, d.ti, (size_t) D2DR * D2K * 4, cudaMemcpyDeviceToHost, d.st));
    if (c == 0) CK(cudaMemcpyAsync(h_gate_, d.gout, (size_t) D2DR * D2RANK * 4, cudaMemcpyDeviceToHost, d.st));
}

void D2Drafter::sel_row(const GTensor& t, int id, float* out) const {
    const uint8_t* row = t.data + (size_t) id * (D2RANK / 32 * 34);
    for (int b = 0; b < D2RANK / 32; ++b, row += 34) {
        uint16_t dh;
        std::memcpy(&dh, row, 2);
        const float d = h2f(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[2 + j];
    }
}

void D2Drafter::row(int e, int prev, const std::vector<int>* const ids[2], std::vector<std::pair<float, int>>& out) const {
    out.clear();
    if (e < 0 || e >= D2DR || prev < 0) return;
    static const GTensor &tp = g_.t("selector_predecessor.weight"), &tn = g_.t("selector_successor.weight");
    if (prev >= tp.ne[1]) return;   // (a picture's cell)
    float A[D2RANK], B[D2RANK];
    sel_row(tp, prev, A);
    for (int r = 0; r < D2RANK; ++r) A[r] *= h_gate_[(size_t) e * D2RANK + r];
    int at[2] = {0, 0};
    while ((int) out.size() < D2K) {   // the cards' lists merged (each sorted: values down)
        int best = -1;
        float bv = 0.f;
        for (int c = 0; c < 2; ++c) {
            if (at[c] >= D2K || h_ti_[((size_t) c * D2BLK + e) * D2K + at[c]] < 0) continue;
            const float v = h_tv_[((size_t) c * D2BLK + e) * D2K + at[c]];
            if (best < 0 || v > bv) best = c, bv = v;
        }
        if (best < 0) break;
        const int i = h_ti_[((size_t) best * D2BLK + e) * D2K + at[best]++];
        if (i >= (int) ids[best]->size()) continue;
        const int tok = (*ids[best])[(size_t) i];
        sel_row(tn, tok, B);
        float a = 0.f;
        for (int r = 0; r < D2RANK; ++r) a += A[r] * B[r];
        if (std::isfinite(bv + a)) out.emplace_back(bv + a, tok);
    }
    std::sort(out.begin(), out.end(), [](const std::pair<float, int>& x, const std::pair<float, int>& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
}

}  // namespace q4e
#endif   // Q4E_NO_D2
