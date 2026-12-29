// hy41_pf.cuh (24 Dec 2026): the kernels of the reading path of engine-hy41: a chunk of thousands of tokens at a time, FP16 products in tiles.
// The tile product comes from this repository's q4e / m5n engines (k_gemm3, k_hg3), the attention over listed rows from engine-ds4 (k_att_sm,
// k_att_vm). Inputs are FP16 rows whose largest value is in [0.5, 1) with a power of two a row; sums go to FP32 every 128 columns.
#pragma once
#include "hy41_kern.cuh"

// ------------------------------------------------------------------ rows into FP16
__device__ __forceinline__ float block_max(float v, float* red) {   // red: shared [32]
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float s = red[0];
    __syncthreads();
    return s;
}
__device__ __forceinline__ int up_exp(float mx) { return max(-100, min(100, (int) ((__float_as_uint(mx) >> 23) & 255) - 126)); }   // mx 2^-e in [0.5, 1)
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t) (127 + e) << 23); }
__device__ __forceinline__ uint32_t h2_of(float a, float b) { return h2_bits(__floats2half2_rn(a, b)); }
// eight values as four pairs: ORD 0 (c, c + 1), 1 (c, c + 4), the int4 kernels' order (x_at)
template <int ORD> __device__ __forceinline__ uint4 pairs8(float4 a, float4 b) {
    return ORD ? make_uint4(h2_of(a.x, b.x), h2_of(a.y, b.y), h2_of(a.z, b.z), h2_of(a.w, b.w)) : make_uint4(h2_of(a.x, a.y), h2_of(a.z, a.w), h2_of(b.x, b.y), h2_of(b.z, b.w));
}
__device__ __forceinline__ float4 mul4(float4 a, float k) { return make_float4(a.x * k, a.y * k, a.z * k, a.w * k); }
__device__ __forceinline__ float amax4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }
// GATE: x sigmoid(g) instead of x. One block a row, cols a multiple of 8
template <int ORD, bool GATE>
__global__ void __launch_bounds__(256) k_rows16(const float* __restrict__ x, const float* __restrict__ g, int ldx, int cols, __half* __restrict__ out, int ldo, float* __restrict__ xs) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const float4 *r = (const float4*) (x + t * ldx), *q = GATE ? (const float4*) (g + t * ldx) : nullptr;
    auto get = [&](int i) {
        float4 v = __ldg(r + i);
        if (GATE) { const float4 w = __ldg(q + i); v = make_float4(v.x * sigm(w.x), v.y * sigm(w.y), v.z * sigm(w.z), v.w * sigm(w.w)); }
        return v;
    };
    float mx = 0.f;
    for (int i = threadIdx.x; i < cols / 4; i += 256) mx = fmaxf(mx, amax4(get(i)));
    const int e = up_exp(block_max(mx, red));
    const float inv = pow2(-e);
    uint4* o = (uint4*) (out + t * ldo);
    for (int i = threadIdx.x; i < cols / 8; i += 256) o[i] = pairs8<ORD>(mul4(get(2 * i), inv), mul4(get(2 * i + 1), inv));
    if (threadIdx.x == 0) xs[t] = pow2(e);
}

// x + y ys (the other card's part, FP16) as FP16 rows in the int4 kernels' order or as they are. One block a row, cols a multiple of 8
__global__ void __launch_bounds__(256) k_sum16(const float* __restrict__ x, const __half* __restrict__ y, const float* __restrict__ ys, int cols, __half* __restrict__ out, float* __restrict__ xs) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const float4* r = (const float4*) (x + t * cols);
    const uint2* q = (const uint2*) (y + t * cols);
    const float f = ys[t];
    auto get = [&](int i) {
        const float4 v = __ldg(r + i);
        const uint2 w = __ldg(q + i);
        const float2 a = __half22float2(as_h2(w.x)), b = __half22float2(as_h2(w.y));
        return make_float4(fmaf(a.x, f, v.x), fmaf(a.y, f, v.y), fmaf(b.x, f, v.z), fmaf(b.y, f, v.w));
    };
    float mx = 0.f;
    for (int i = threadIdx.x; i < cols / 4; i += 256) mx = fmaxf(mx, amax4(get(i)));
    const int e = up_exp(block_max(mx, red));
    const float inv = pow2(-e);
    uint4* o = (uint4*) (out + t * cols);
    for (int i = threadIdx.x; i < cols / 8; i += 256) o[i] = pairs8<0>(mul4(get(2 * i), inv), mul4(get(2 * i + 1), inv));
    if (threadIdx.x == 0) xs[t] = pow2(e);
}

// ------------------------------------------------------------------ the tile product
// A block: 128 rows (a lane 8) x BT = NT / 16 TL tokens (a lane TL), 64 columns a step through shared memory as FP16 pairs, a uint4 = 8 columns
// of a row. A lane goes through the 8 column groups by xor from its own: no two lanes of eight read one bank, and the order of a sum's parts
// depends on its row only (the same bits whatever the chunk). Weights lie a quarter turn on in their uint4, so that no HFMA2 has two operands in
// one register bank. F: load(ks) this thread's weights of step ks, dec(o) into WO uint4s, at(j) where they go, end(ks, s, acc) sums into FP32
__device__ __forceinline__ uint4 turn4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return make_uint4(d, a, b, c); }
__device__ __forceinline__ int sw_at(int row, int g) { return row * 8 + (g ^ (row & 7)); }
#if HY41_P5000
// P5000 (GP104): HFMA2 runs at 1/64 of f32, so the tile product runs in f32: the 64 columns of a step go through shared memory as two 32-column
// The weight uint4s are stored rotated (component order w, x, y, z); these undo that rotation into 8 floats in the order the inputs use.
// halves of floats, and a lane accumulates TL x 8 sums in f32. F::get_f(j) decodes output uint4 j to 8 floats in column order, with the group's
// scale already applied; weights are swizzled by row group to keep the 16 lanes of a row apart.
template <int NT, int TL, class F, int BT>
__device__ __forceinline__ void tile(F& f, float (&sw)[128][32], float (&sx)[BT][33], int KN, bool idle, float (&s)[TL][8]) {
    constexpr int XU = TL / 2, WO = F::WO;
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4;
    float a[TL][8];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) s[i][r] = 0.f, a[i][r] = 0.f;
    uint4 xv[XU];
    auto fetch = [&](int ks) {
        f.load(ks);
#pragma unroll
        for (int j = 0; j < XU; ++j) xv[j] = __ldg(f.xp[j] + 8 * ks);
    };
    auto store_half = [&](int h) {
#pragma unroll
        for (int j = 0; j < WO; ++j) {
            const int idx = f.at(j), row = idx >> 3, g = (idx & 7) ^ (row & 7);
            if ((g >> 2) != h) continue;
            float v[8];
            f.get_f(j, v);
            const int fsw = (row >> 3) ^ (row & 3), base = 8 * (g & 3);
#pragma unroll
            for (int t = 0; t < 8; ++t) sw[row][(base + t) ^ fsw] = v[t];
        }
#pragma unroll
        for (int j = 0; j < XU; ++j) {
            const int v = tid + j * NT, tl = v >> 3, g = v & 7;
            if ((g >> 2) != h) continue;
            const float2 a0 = h2f(xv[j].x), b0 = h2f(xv[j].y), c0 = h2f(xv[j].z), d0 = h2f(xv[j].w);
            const float xf[8] = {a0.x, a0.y, b0.x, b0.y, c0.x, c0.y, d0.x, d0.y};
            const int base = 8 * (g & 3);
#pragma unroll
            for (int t = 0; t < 8; ++t) sx[tl][base + t] = xf[t];
        }
    };
    auto compute_half = [&]() {
#pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            float xv2[TL];
#pragma unroll
            for (int i = 0; i < TL; ++i) xv2[i] = sx[ti * TL + i][c];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float w = sw[ni * 8 + r][c ^ (ni ^ (r & 3))];
#pragma unroll
                for (int i = 0; i < TL; ++i) a[i][r] = fmaf(w, xv2[i], a[i][r]);
            }
        }
    };
    fetch(0);
    for (int ks = 0; ks < KN; ++ks) {
        __syncthreads();
        store_half(0);
        __syncthreads();
        if (!idle) compute_half();
        __syncthreads();
        store_half(1);
        if (ks + 1 < KN) fetch(ks + 1);
        __syncthreads();
        if (!idle) compute_half();
        if ((ks & 1) || ks + 1 == KN) {
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s[i][r] = fmaf(a[i][r], f.scale(r), s[i][r]);
                    a[i][r] = 0.f;
                }
        }
    }
}
#else
template <int NT, int TL, class F>
__device__ __forceinline__ void tile(F& f, uint4* sw, uint4* sx, int KN, bool idle, float (&s)[TL][8]) {
    constexpr int BT = NT / 16 * TL, XU = BT * 8 / NT;
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4;
    __half2 a[TL][8];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) s[i][r] = 0.f, a[i][r] = as_h2(0u);
    const uint4 *wa[8], *xa[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) wa[m] = sw + ((ni * 64 + (tid & 7)) ^ m), xa[m] = sx + ((ti * TL * 8 + (tid & 7)) ^ m);
    uint4 xv[XU];
    auto fetch = [&](int ks) {
        f.load(ks);
#pragma unroll
        for (int j = 0; j < XU; ++j) xv[j] = __ldg(f.xp[j] + 8 * ks);
    };
    fetch(0);
    for (int ks = 0; ks < KN; ++ks) {
        uint4 o[F::WO];
        f.dec(o);   // before the barrier: registers only
        __syncthreads();
#pragma unroll
        for (int j = 0; j < F::WO; ++j) sw[f.at(j)] = o[j];
#pragma unroll
        for (int j = 0; j < XU; ++j) {
            const int v = tid + j * NT, tl = v >> 3;
            sx[tl * 8 + ((v & 7) ^ (tl % TL))] = xv[j];
        }
        if (ks + 1 < KN) fetch(ks + 1);
        __syncthreads();
        if (idle) continue;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[8], xr[TL];
#pragma unroll
            for (int r = 0; r < 8; ++r) wr[r] = wa[st ^ r][r * 8];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = xa[st ^ i][i * 8];
#define HY41_MAC(A, B) \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < 8; ++r) a[i][r] = p5_hfma2(as_h2(wr[r].A), as_h2(xr[i].B), a[i][r]);
            HY41_MAC(y, x) HY41_MAC(z, y) HY41_MAC(w, z) HY41_MAC(x, w)
#undef HY41_MAC
        }
        if ((ks & 1) || ks + 1 == KN)
#pragma unroll
            for (int i = 0; i < TL; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s[i][r] = fmaf(__half2float(p5_hadd(__low2half(a[i][r]), __high2half(a[i][r]))), f.scale(r), s[i][r]);
                    a[i][r] = as_h2(0u);
                }
    }
}
#endif
// Y[t][r] = xs[t] W[r] . X[t] (+ Y): a Mat's rows (FP16 with a power of two a row, FP8 E4M3 with a scale a 128 x 128 block). Row group r / rg reads
// its inputs xg further on. Grid (T / BT, rows / 128); cols a multiple of 64 (E4M3: of 128)
struct Gm {
    const void* w;
    const uint16_t* sc;
    const float* rs;
    const __half* x;
    const float* xs;
    float* y;
    int rows, cols, ldx, ldy, rg, xg, T, add;
    float nrm = 1.f;   // FP8: a power of two that brings the largest weight below 1 (k_gm8)
};
template <int TY, int NT, int TL>
struct GmF {
    static constexpr int WO = 1024 / NT, RU = TY == W_F16 ? WO : WO / 2, XU = TL / 2;
    const uint4 *xp[XU], *wp[RU];
    const uint16_t* sp;
    uint4 raw[RU];
    float k;
    __device__ __forceinline__ GmF(const Gm& M, int t0, int r0) {
        const int tid = threadIdx.x, wl = TY == W_F16 ? M.cols / 8 : M.cols / 16;
        const __half* X = M.x + (size_t) (r0 / M.rg) * M.xg;
#pragma unroll
        for (int j = 0; j < XU; ++j) xp[j] = (const uint4*) (X + (size_t) min(t0 + ((tid + j * NT) >> 3), M.T - 1) * M.ldx) + (tid & 7);
#pragma unroll
        for (int j = 0; j < RU; ++j) {
            const int v = tid + j * NT, lr = TY == W_F16 ? v >> 3 : v >> 2, g = TY == W_F16 ? v & 7 : v & 3;
            wp[j] = (const uint4*) M.w + (size_t) min(r0 + lr, M.rows - 1) * wl + g;
        }
        sp = TY == W_F16 ? nullptr : M.sc + (size_t) (r0 >> 7) * (M.cols >> 7);
        k = 1.f;
    }
    __device__ __forceinline__ void load(int ks) {
#pragma unroll
        for (int j = 0; j < RU; ++j) raw[j] = __ldg(wp[j] + (TY == W_F16 ? 8 : 4) * ks);
        if (TY == W_E4M3 && (ks & 1)) k = bf2f(__ldg(sp + (ks >> 1))) * 256.f;   // (of the group that ends with step ks: the one before is added up by now)
    }
    __device__ static __forceinline__ uint32_t e2(uint32_t v) { return (v & 0x80008000u) | ((v >> 1) & 0x3F803F80u); }   // two E4M3 bytes at the top of two halves: value 2^-8
    __device__ __forceinline__ void dec(uint4 (&o)[WO]) const {
#pragma unroll
        for (int j = 0; j < RU; ++j) {
            const uint4 q = raw[j];
            if constexpr (TY == W_F16) o[j] = turn4(q.x, q.y, q.z, q.w);
            else {
                o[2 * j] = turn4(e2(__byte_perm(q.x, 0u, 0x1404u)), e2(__byte_perm(q.x, 0u, 0x3424u)), e2(__byte_perm(q.y, 0u, 0x1404u)), e2(__byte_perm(q.y, 0u, 0x3424u)));
                o[2 * j + 1] = turn4(e2(__byte_perm(q.z, 0u, 0x1404u)), e2(__byte_perm(q.z, 0u, 0x3424u)), e2(__byte_perm(q.w, 0u, 0x1404u)), e2(__byte_perm(q.w, 0u, 0x3424u)));
            }
        }
    }
    __device__ __forceinline__ int at(int j) const {
        if constexpr (TY == W_F16) { const int v = threadIdx.x + j * NT; return sw_at(v >> 3, v & 7); }
        else { const int v = threadIdx.x + (j >> 1) * NT; return sw_at(v >> 2, (v & 3) * 2 + (j & 1)); }
    }
#if HY41_P5000
    __device__ __forceinline__ void get_f(int j, float (&v)[8]) const {
        uint4 o;
        if constexpr (TY == W_F16) {
            const uint4 q = raw[j];
            o = turn4(q.x, q.y, q.z, q.w);
        } else {
            const uint4 q = raw[j >> 1];
            if ((j & 1) == 0) o = turn4(e2(__byte_perm(q.x, 0u, 0x1404u)), e2(__byte_perm(q.x, 0u, 0x3424u)), e2(__byte_perm(q.y, 0u, 0x1404u)), e2(__byte_perm(q.y, 0u, 0x3424u)));
            else o = turn4(e2(__byte_perm(q.z, 0u, 0x1404u)), e2(__byte_perm(q.z, 0u, 0x3424u)), e2(__byte_perm(q.w, 0u, 0x1404u)), e2(__byte_perm(q.w, 0u, 0x3424u)));
        }
        const float2 a = h2f(o.y), b = h2f(o.z), c = h2f(o.w), d = h2f(o.x);
        v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y, v[4] = c.x, v[5] = c.y, v[6] = d.x, v[7] = d.y;
    }
#endif
    __device__ __forceinline__ float scale(int) const { return k; }
};
template <int TY, int NT, int TL>
__global__ void __launch_bounds__(NT) k_gm(const Gm M) {
    constexpr int BT = NT / 16 * TL;
#if HY41_P5000
    __shared__ __align__(16) float sw[128][32];
    __shared__ __align__(16) float sx[BT][33];
#else
    __shared__ uint4 sw[1024], sx[BT * 8];
#endif
    const int t0 = blockIdx.x * BT, r0 = blockIdx.y * 128, tl = (threadIdx.x >> 4) * TL, rl = (threadIdx.x & 15) * 8;
    GmF<TY, NT, TL> f(M, t0, r0);
    float s[TL][8];
    tile<NT, TL>(f, sw, sx, M.cols / 64, t0 + tl >= M.T, s);
    float rs[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) rs[r] = TY == W_F16 && r0 + rl + r < M.rows ? M.rs[r0 + rl + r] : 1.f;
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + tl + i;
        if (t >= M.T) break;
        const float xs = M.xs[t];
        float* y = M.y + (size_t) t * M.ldy + r0 + rl;
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = s[i][r] * xs * rs[r];
        if (r0 + rl + 8 <= M.rows) {
            float4 a = make_float4(v[0], v[1], v[2], v[3]), b = make_float4(v[4], v[5], v[6], v[7]);
            if (M.add) {
                const float4 c = *(const float4*) y, d = *(const float4*) (y + 4);
                a = make_float4(a.x + c.x, a.y + c.y, a.z + c.z, a.w + c.w), b = make_float4(b.x + d.x, b.y + d.y, b.z + d.z, b.w + d.w);
            }
            *(float4*) y = a, *(float4*) (y + 4) = b;
        } else
#pragma unroll
            for (int r = 0; r < 8; ++r) if (r0 + rl + r < M.rows) y[r] = M.add ? y[r] + v[r] : v[r];
    }
}

// ------------------------------------------------------------------ the experts of a chunk
// A tile: up to BT picks of one expert: rows[o ..] are the picks (t * TK + k), o counted from the pass's first
struct ExTile { int e, o, n, pad; };
struct ExW {                          // a pass's inputs
    const uint8_t* const* base;       // [NE] where an expert's half lies
    const int* rows;                  // the pass's picks by expert
    const __half* x;                  // GU: the latents by token, else the hidden units by the pick's place in the pass
    const float *xs, *w;              // the latents' powers of two; the picks' weights
    void* out;                        // GU: FP16 [place][FEC] h / 2 in x_at's order; else FP32 [place][LAT]
};
template <bool GU, int NT, int TL>
struct ExF {
    static constexpr int WO = 1024 / NT, RU = WO / 4, XU = TL / 2, G = GU ? LAT / 128 : FEC / 128;
    const uint4 *xp[XU], *wp[RU];
    const uint2 *s0, *s1;
    uint4 raw[RU];
    uint2 a, b;
    __device__ __forceinline__ ExF(const ExW& P, const ExTile& T, int r0) {
        const int tid = threadIdx.x, ni = tid & 15;
        const uint8_t* E = P.base[T.e];
#pragma unroll
        for (int j = 0; j < XU; ++j) {
            const int p = T.o + min((tid + j * NT) >> 3, T.n - 1);
            xp[j] = (const uint4*) (P.x + (GU ? (size_t) (P.rows[p] / TK) * LAT : (size_t) p * FEC)) + (tid & 7);
        }
#pragma unroll
        for (int j = 0; j < RU; ++j) {   // four rows' 8 columns: a quad of the tile; GU: gate and up quads in turn
            const int v = tid + j * NT, q = v >> 3, row = GU ? r0 + (q >> 1) * 4 : r0 + q * 4;
            wp[j] = (const uint4*) (E + (GU ? ((q & 1) ? OFF_U : OFF_G) : OFF_D)) + (size_t) (row >> 4) * G * 64 + (v & 7) * 4 + ((row >> 2) & 3);
        }
        const int ra = GU ? r0 + ni * 4 : r0 + ni * 8, rb = GU ? ra : ra + 4;
        s0 = (const uint2*) (E + (GU ? OFF_GS : OFF_DS)) + (size_t) (ra >> 4) * G * 4 + ((ra >> 2) & 3);
        s1 = (const uint2*) (E + (GU ? OFF_US : OFF_DS)) + (size_t) (rb >> 4) * G * 4 + ((rb >> 2) & 3);
    }
    __device__ __forceinline__ void load(int ks) {
#pragma unroll
        for (int j = 0; j < RU; ++j) raw[j] = __ldg(wp[j] + 32 * ks);
        if (ks & 1) a = __ldg(s0 + (ks >> 1) * 4), b = __ldg(s1 + (ks >> 1) * 4);
    }
    __device__ static __forceinline__ uint4 word(uint32_t w) {   // 8 nibbles as pairs (c, c + 4) of q - 8
        const uint32_t v = w >> 8;
        const __half2 k0 = as_h2(0xE408E408u), k1 = as_h2(0xD480D480u);   // -1032, -72
        return turn4(h2_bits(p5_hadd2(as_h2((w & 0x000F000Fu) | 0x64006400u), k0)), h2_bits(p5_hadd2(as_h2((w & 0x00F000F0u) | 0x54005400u), k1)),
                     h2_bits(p5_hadd2(as_h2((v & 0x000F000Fu) | 0x64006400u), k0)), h2_bits(p5_hadd2(as_h2((v & 0x00F000F0u) | 0x54005400u), k1)));
    }
    __device__ __forceinline__ void dec(uint4 (&o)[WO]) const {
#pragma unroll
        for (int j = 0; j < RU; ++j) o[4 * j] = word(raw[j].x), o[4 * j + 1] = word(raw[j].y), o[4 * j + 2] = word(raw[j].z), o[4 * j + 3] = word(raw[j].w);
    }
    __device__ __forceinline__ int at(int j) const { const int v = threadIdx.x + (j >> 2) * NT; return sw_at((v >> 3) * 4 + (j & 3), v & 7); }
#if HY41_P5000
    __device__ __forceinline__ void get_f(int j, float (&v)[8]) const {
        const uint4 q = raw[j >> 2];
        const int sub = j & 3;
        const uint32_t w = sub == 0 ? q.x : sub == 1 ? q.y : sub == 2 ? q.z : q.w;
        // x_at order: columns (0, 4, 1, 5, 2, 6, 3, 7), each minus 8
        v[0] = (float) (int) (w & 15) - 8.f, v[1] = (float) (int) ((w >> 16) & 15) - 8.f;
        v[2] = (float) (int) ((w >> 4) & 15) - 8.f, v[3] = (float) (int) ((w >> 20) & 15) - 8.f;
        v[4] = (float) (int) ((w >> 8) & 15) - 8.f, v[5] = (float) (int) ((w >> 24) & 15) - 8.f;
        v[6] = (float) (int) ((w >> 12) & 15) - 8.f, v[7] = (float) (int) ((w >> 28) & 15) - 8.f;
    }
#endif
    __device__ __forceinline__ float scale(int r) const {
        const uint32_t u = r < 2 ? a.x : r < 4 ? a.y : r < 6 ? b.x : b.y;
        return r & 1 ? __uint_as_float(u & 0xffff0000u) : bf2f(u);
    }
};
template <bool GU, int NT, int TL>
__global__ void __launch_bounds__(NT) k_ex(const ExTile* __restrict__ tiles, const ExW P) {   // grid (12 blocks of rows, tiles)
#if HY41_P5000
    __shared__ __align__(16) float sw[128][32];
    __shared__ __align__(16) float sx[NT / 16 * TL][33];
#else
    __shared__ uint4 sw[1024], sx[NT / 16 * TL * 8];
#endif
    const ExTile T = tiles[blockIdx.y];
    const int tl = (threadIdx.x >> 4) * TL, ni = threadIdx.x & 15, r0 = blockIdx.x * (GU ? 64 : 128);
    ExF<GU, NT, TL> f(P, T, r0);
    float s[TL][8];
    tile<NT, TL>(f, sw, sx, (GU ? LAT : FEC) / 64, tl >= T.n, s);
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        if (tl + i >= T.n) break;
        const int p = T.o + tl + i, pick = P.rows[p];
        if (GU) {
            const float xs = P.xs[pick / TK];
            __half* o = (__half*) P.out + (size_t) p * FEC;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float g = fminf(s[i][r] * xs, CLAMP), u = fmaxf(fminf(s[i][4 + r] * xs, CLAMP), -CLAMP);
                o[x_at(r0 + ni * 4 + r)] = __float2half_rn(g * sigm(g) * u * 0.5f);
            }
        } else {
            const float w = P.w[pick] * 2.f;
            float4* o = (float4*) ((float*) P.out + (size_t) p * LAT + r0 + ni * 8);
            o[0] = make_float4(s[i][0] * w, s[i][1] * w, s[i][2] * w, s[i][3] * w), o[1] = make_float4(s[i][4] * w, s[i][5] * w, s[i][6] * w, s[i][7] * w);
        }
    }
}
// moe[t] += a pass's outputs of token t in the order of its picks. Grid (tokens of the pass)
struct SumRow { int t; uint16_t n, pos[TK]; };
__global__ void __launch_bounds__(384) k_ex_sum(const SumRow* __restrict__ r, const float* __restrict__ y, float* __restrict__ moe) {
    const SumRow R = r[blockIdx.x];
    float4* o = (float4*) (moe + (size_t) R.t * LAT) + threadIdx.x;
    float4 s = *o;
    for (int k = 0; k < R.n; ++k) {
        const float4 v = __ldg((const float4*) (y + (size_t) R.pos[k] * LAT) + threadIdx.x);
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    *o = s;
}

// o += a, a row of LAT a block
__global__ void __launch_bounds__(384) k_add_rows(const float* __restrict__ a, float* __restrict__ o) {
    const float4 v = ((const float4*) (a + (size_t) blockIdx.x * LAT))[threadIdx.x];
    float4& s = ((float4*) (o + (size_t) blockIdx.x * LAT))[threadIdx.x];
    s = make_float4(s.x + v.x, s.y + v.y, s.z + v.z, s.w + v.w);
}
// ------------------------------------------------------------------ attention of a chunk over the latent rows (engine-ds4's k_att_sm, k_att_vm)
// A layer's rows as a token sees them: window layers the last SWA positions, from a buffer that begins at position base; sparse layers the
// listed positions, or all of them while they are few (n[t] < 0)
struct Keys {
    const __half* rows;
    int base, window;
    const int *list, *n;              // [t][TOPPOOL], [t]
    __device__ __forceinline__ int count(int t, int p) const { return window ? min(p + 1, SWA) : n && n[t] >= 0 ? n[t] : p + 1; }
    __device__ __forceinline__ bool listed(int t) const { return !window && n && n[t] >= 0; }
};
__device__ __forceinline__ __half2 add_h(uint32_t a, uint32_t b, __half2 c) { return p5_hfma2(as_h2(a), as_h2(b), c); }
__device__ __forceinline__ float h2_sum(__half2 a) { return __half2float(p5_hadd(__low2half(a), __high2half(a))); }
// [ q_nope . K_b (512) | q_pe roped (64) ] / 16 as FP16 rows, a power of two a head in qs. A warp a head; grid (H / 8, T)
__global__ void __launch_bounds__(256) k_qrow(const float* __restrict__ qa, const float* __restrict__ q, int H, int p0, float base, __half* __restrict__ out, float* __restrict__ qs) {
    const int t = blockIdx.y, h = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const size_t at = (size_t) t * H + h;
    float v[KROW / 32], mx = 0.f;
#pragma unroll
    for (int k = 0; k < KVL / 32; k += 4) {
        const float4 a = __ldg((const float4*) (qa + at * KVL + 32 * k) + l);
        v[k] = a.x, v[k + 1] = a.y, v[k + 2] = a.z, v[k + 3] = a.w;
    }
    {
        const float2 a = __ldg((const float2*) (q + at * HD + NOPE) + l);
        v[16] = a.x, v[17] = a.y;
        rope_pair(v[16], v[17], rope_at(p0 + t, l), l, base);
    }
#pragma unroll
    for (int k = 0; k < KROW / 32; ++k) mx = fmaxf(mx, fabsf(v[k]));
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = up_exp(mx);
    const float inv = pow2(-e);
    __half* o = out + at * KROW;
#pragma unroll
    for (int k = 0; k < KVL / 32; k += 4) ((uint2*) (o + 32 * k))[l] = make_uint2(h2_of(v[k] * inv, v[k + 1] * inv), h2_of(v[k + 2] * inv, v[k + 3] * inv));
    ((uint32_t*) (o + KVL))[l] = h2_of(v[16] * inv, v[17] * inv);
    if (l == 0) qs[at] = pow2(e) * (1.f / 16.f);
}
// S[t][head][key] = q . row, a block all heads (HG groups of 8) x 128 WK keys; M[t][key tile][head]: the largest. Grid (key tiles, T)
template <int HG, int WK>
__global__ void __launch_bounds__(32 * HG * WK) k_att_s(const __half* __restrict__ q, const float* __restrict__ qs, Keys K, int p0, float* __restrict__ S, int ldS, float* __restrict__ M, int MS) {
    constexpr int LK = 4, KB = 128 * WK, TH = 32 * HG * WK, H = 8 * HG, LU = KB * 4 / TH;
#if HY41_P5000
    __shared__ __align__(16) float ks[32 * KB];
    __shared__ __align__(16) float qk[32 * H];
#else
    __shared__ __align__(16) uint32_t ks[16 * KB];
    __shared__ __align__(16) uint32_t qk[16 * H];
#endif
    __shared__ float mxs[WK][H];
    const int t = blockIdx.y, p = p0 + t, k0 = blockIdx.x * KB, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hg = wp % HG, wk = wp / HG;
    const int nk = K.count(t, p);
    if (k0 >= nk) {
        if (tid < H) M[((size_t) t * MS + blockIdx.x) * H + tid] = -INFINITY;
        return;
    }
    const bool li = K.listed(t);
    const uint4* r[LU];   // unit tid + TH i: a key, 8 of a step's 32 dimensions
#pragma unroll
    for (int i = 0; i < LU; ++i) {
        const int u = tid + TH * i, k = min(k0 + (u >> 2), nk - 1), at = li ? list_at(K.list + (size_t) t * TOPPOOL, p, k) : p - nk + 1 + k;
        r[i] = (const uint4*) (K.rows + (size_t) (at - K.base) * KROW) + (u & 3);
    }
    const uint4* qt = (const uint4*) (q + (size_t) t * H * KROW);
#if HY41_P5000
    float sum[8][LK];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LK; ++j) sum[h][j] = 0.f;
#else
    __half2 acc[8][LK];
    float sum[8][LK];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < LK; ++j) acc[h][j] = as_h2(0u), sum[h][j] = 0.f;
#endif
    const int kc = (wk * 32 + lane) * LK;
    uint4 v[LU], qw = make_uint4(0, 0, 0, 0);
    auto fetch = [&](int s) {
#pragma unroll
        for (int i = 0; i < LU; ++i) v[i] = __ldg(r[i] + 4 * s);
        if (tid < 4 * H) qw = __ldg(qt + (size_t) (tid >> 2) * (KROW / 8) + 4 * s + (tid & 3));
    };
    fetch(0);
    for (int s = 0; s < KROW / 32; ++s) {
        __syncthreads();
#if HY41_P5000
#pragma unroll
        for (int i = 0; i < LU; ++i) {
            const int u = tid + TH * i, k = u >> 2, c = (u & 3) * 4;
            const uint32_t wv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f = h2f(wv[w]);
                ks[(2 * (c + w)) * KB + k] = f.x, ks[(2 * (c + w) + 1) * KB + k] = f.y;
            }
        }
        if (tid < 4 * H) {
            const int c = (tid & 3) * 4, h = tid >> 2;
            const uint32_t wv[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f = h2f(wv[w]);
                qk[(2 * (c + w)) * H + h] = f.x, qk[(2 * (c + w) + 1) * H + h] = f.y;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < LU; ++i) {
            const int u = tid + TH * i, k = u >> 2, c = (u & 3) * 4;
            ks[c * KB + k] = v[i].x, ks[(c + 1) * KB + k] = v[i].y, ks[(c + 2) * KB + k] = v[i].z, ks[(c + 3) * KB + k] = v[i].w;
        }
        if (tid < 4 * H) {
            const int c = (tid & 3) * 4, h = tid >> 2;
            qk[c * H + h] = qw.x, qk[(c + 1) * H + h] = qw.y, qk[(c + 2) * H + h] = qw.z, qk[(c + 3) * H + h] = qw.w;
        }
#endif
        __syncthreads();
        if (s + 1 < KROW / 32) fetch(s + 1);
#if HY41_P5000
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const float4 q0 = *(const float4*) &qk[(2 * d) * H + hg * 8], q1 = *(const float4*) &qk[(2 * d) * H + hg * 8 + 4];
            const float4 q2 = *(const float4*) &qk[(2 * d + 1) * H + hg * 8], q3 = *(const float4*) &qk[(2 * d + 1) * H + hg * 8 + 4];
            const float4 k0 = *(const float4*) &ks[(2 * d) * KB + kc], k1 = *(const float4*) &ks[(2 * d + 1) * KB + kc];
            const float qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, qb[8] = {q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
            const float ka[4] = {k0.x, k0.y, k0.z, k0.w}, kb[4] = {k1.x, k1.y, k1.z, k1.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LK; ++j) sum[h][j] = fmaf(qa[h], ka[j], fmaf(qb[h], kb[j], sum[h][j]));
        }
#else
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            const uint4 a = *(const uint4*) &qk[d * H + hg * 8], b = *(const uint4*) &qk[d * H + hg * 8 + 4], c = *(const uint4*) &ks[d * KB + kc];
            const uint32_t qv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, kv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LK; ++j) acc[h][j] = add_h(qv[h], kv[j], acc[h][j]);
        }
        if ((s & 1) || s + 1 == KROW / 32)
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < LK; ++j) sum[h][j] += h2_sum(acc[h][j]), acc[h][j] = as_h2(0u);
#endif
    }
    float* o = S + ((size_t) t * H + hg * 8) * ldS + k0 + kc;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float mx = -INFINITY;
        const float f = qs[(size_t) t * H + hg * 8 + h];
#pragma unroll
        for (int j = 0; j < LK; ++j) sum[h][j] = k0 + kc + j < nk ? sum[h][j] * f : -INFINITY, mx = fmaxf(mx, sum[h][j]);
        *(float4*) (o + (size_t) h * ldS) = make_float4(sum[h][0], sum[h][1], sum[h][2], sum[h][3]);   // (ldS: a multiple of the block's keys)
        for (int x = 16; x; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
        if (lane == 0) mxs[wk][hg * 8 + h] = mx;
    }
    __syncthreads();
    if (tid < H) {
        float mx = mxs[0][tid];
#pragma unroll
        for (int i = 1; i < WK; ++i) mx = fmaxf(mx, mxs[i][tid]);
        M[((size_t) t * MS + blockIdx.x) * H + tid] = mx;
    }
}
// softmax(S with a head's sink) . the rows' first 512 values as FP16 rows of H x 512 with one power of two a token. A block a token, KS keys a step
// (HG 2: 16, for with 32 a block takes more than half of the cores' shared memory and runs there alone, still at every barrier)
constexpr float ESC = 8.f;   // exp(s - max) is held times this in FP16
template <int HG, int KS = 32>
__global__ void __launch_bounds__(128 * HG) k_att_v(const float* __restrict__ S, int ldS, const float* __restrict__ M, int MS, int nm, Keys K, int p0, const float* __restrict__ sink,
                                                    __half* __restrict__ out, float* __restrict__ xs) {
    constexpr int KP = KS / 2, UP = KVL / 8, TH = 128 * HG, UT = KP * UP / TH, H = 8 * HG;   // UT: units (a pair of keys, 8 dimensions) a thread
    __shared__ __align__(16) uint32_t vs[KP * KVL];
#if HY41_P5000
    __shared__ __align__(16) float2 ws2[KP * H];
#else
    __shared__ __align__(16) uint32_t ws[KP * H];
#endif
    __shared__ float red[32];
    const int t = blockIdx.x, p = p0 + t, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hg = wp % HG, dl = ((wp / HG) * 32 + lane) * 4;
    const int nk = K.count(t, p), hd = HG == 4 ? lane : lane & 15, kp = HG == 4 ? wp : wp * 2 + (lane >> 4);   // this thread's head and pair of the softmax
    const bool li = K.listed(t);
    const int* list = K.list + (size_t) t * TOPPOOL;
    const float* st = S + ((size_t) t * H + hd) * ldS;
    const float sk = __ldg(sink + hd);
    float mx = sk;
    for (int i = 0; i < nm; ++i) mx = fmaxf(mx, M[((size_t) t * MS + i) * H + hd]);
    const bool on = kp < KP;   // (steps of 16 keys: half of the threads have none of the softmax)
    float es = kp ? 0.f : __expf(sk - mx);
#if HY41_P5000
    float sum[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[h][j] = 0.f;
#else
    __half2 acc[8][4];
    float sum[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[h][j] = 0.f, acc[h][j] = as_h2(0u);
#endif
    const int pr = tid / UP, d8 = (tid % UP) * 8, PS = TH / UP;   // this thread's first pair of keys (the next one PS further), its 8 dimensions
    uint4 a[UT], b[UT];
    int l0[UT], l1[UT];
#pragma unroll
    for (int i = 0; i < UT; ++i) l0[i] = l1[i] = 0;
    auto names = [&](int k0) {   // the positions of a step's keys, loaded a step ahead
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            const int k = k0 + 2 * (pr + PS * i);
            if (li) l0[i] = k < nk ? list_at(list, p, k) : -1, l1[i] = k + 1 < nk ? list_at(list, p, k + 1) : -1;
            else l0[i] = k < nk ? p - nk + 1 + k : -1, l1[i] = k + 1 < nk ? p - nk + 2 + k : -1;
        }
    };
    float2 sc = make_float2(-INFINITY, -INFINITY);
    auto fetch = [&](int k0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            a[i] = l0[i] >= 0 ? __ldg((const uint4*) (K.rows + (size_t) (l0[i] - K.base) * KROW + d8)) : z;
            b[i] = l1[i] >= 0 ? __ldg((const uint4*) (K.rows + (size_t) (l1[i] - K.base) * KROW + d8)) : z;
        }
        const int j = k0 + 2 * kp;
        sc = on && j < nk ? __ldg((const float2*) (st + j)) : make_float2(-INFINITY, -INFINITY);
        names(k0 + KS);
    };
    names(0), fetch(0);
    for (int k0 = 0; k0 < nk; k0 += KS) {
        const float e0 = __expf(sc.x - mx), e1 = __expf(sc.y - mx);   // (behind the last key: -inf)
        es += e0 + e1;
#if HY41_P5000
        __syncthreads();
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            uint32_t* o = vs + (pr + PS * i) * KVL + d8;
            const uint4 u = a[i], v = b[i];
            *(uint4*) o = make_uint4((u.x & 0xffffu) | (v.x << 16), (u.x >> 16) | (v.x & 0xffff0000u), (u.y & 0xffffu) | (v.y << 16), (u.y >> 16) | (v.y & 0xffff0000u));
            *(uint4*) (o + 4) = make_uint4((u.z & 0xffffu) | (v.z << 16), (u.z >> 16) | (v.z & 0xffff0000u), (u.w & 0xffffu) | (v.w << 16), (u.w >> 16) | (v.w & 0xffff0000u));
        }
        if (on) ws2[kp * H + hd] = make_float2(e0, e1);
        __syncthreads();
        if (k0 + KS < nk) fetch(k0 + KS);
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            float2 wv[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) wv[h] = ws2[i * H + hg * 8 + h];
            const uint4 c = *(const uint4*) &vs[i * KVL + dl];
            const uint32_t vv[4] = {c.x, c.y, c.z, c.w};
            float2 vf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) vf[j] = h2f(vv[j]);
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[h][j] = fmaf(wv[h].x, vf[j].x, fmaf(wv[h].y, vf[j].y, sum[h][j]));
        }
#else
        const uint32_t w = h2_of(e0 * ESC, e1 * ESC);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < UT; ++i) {
            uint32_t* o = vs + (pr + PS * i) * KVL + d8;
            const uint4 u = a[i], v = b[i];
            *(uint4*) o = make_uint4((u.x & 0xffffu) | (v.x << 16), (u.x >> 16) | (v.x & 0xffff0000u), (u.y & 0xffffu) | (v.y << 16), (u.y >> 16) | (v.y & 0xffff0000u));
            *(uint4*) (o + 4) = make_uint4((u.z & 0xffffu) | (v.z << 16), (u.z >> 16) | (v.z & 0xffff0000u), (u.w & 0xffffu) | (v.w << 16), (u.w >> 16) | (v.w & 0xffff0000u));
        }
        if (on) ws[kp * H + hd] = w;
        __syncthreads();
        if (k0 + KS < nk) fetch(k0 + KS);
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const uint4 x = *(const uint4*) &ws[i * H + hg * 8], y = *(const uint4*) &ws[i * H + hg * 8 + 4], c = *(const uint4*) &vs[i * KVL + dl];
            const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, v[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[h][j] = add_h(wv[h], v[j], acc[h][j]);
        }
        if (KS == 32 || (k0 & KS) || k0 + KS >= nk)   // every 32 keys
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[h][j] += h2_sum(acc[h][j]), acc[h][j] = as_h2(0u);
#endif
    }
    __syncthreads();
#if HY41_P5000
    float* fs = (float*) vs;
#else
    float* fs = (float*) ws;
#endif
    if (on) fs[kp * H + hd] = es;
    __syncthreads();
    if (kp == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < KP; ++i) s += fs[i * H + hd];
#if HY41_P5000
        fs[hd] = 1.f / s;
#else
        fs[hd] = 1.f / (ESC * s);
#endif
    }
    __syncthreads();
    float mg = 0.f;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float inv = fs[hg * 8 + h];
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[h][j] *= inv, mg = fmaxf(mg, fabsf(sum[h][j]));
    }
    const int e = up_exp(block_max(mg, red));
    const float inv = pow2(-e);
    __half* o = out + ((size_t) t * H + hg * 8) * KVL + dl;
#pragma unroll
    for (int h = 0; h < 8; ++h) *(uint2*) (o + h * KVL) = make_uint2(h2_of(sum[h][0] * inv, sum[h][1] * inv), h2_of(sum[h][2] * inv, sum[h][3] * inv));
    if (tid == 0) xs[t] = pow2(e);
}

// ------------------------------------------------------------------ the front of a chunk's tokens
// block (t, 0): the query latent / its rms * w, in place; (t, 1): the row [rms(c) w | k_pe roped] into row t of `rows`. As k_mla_prep. Grid (n, 2)
__global__ void __launch_bounds__(256) k_prep_pf(float* qr, const float* qw, const float* kvr, const float* kw, __half* rows, int p0, float base) {
    __shared__ float red[32];
    const int t = blockIdx.x, th = threadIdx.x;
    float ss = 0;
    if (blockIdx.y == 0) {
        float* r = qr + (size_t) t * QLR;
        for (int i = th; i < QLR; i += 256) ss += r[i] * r[i];
        const float k = rsqrtf(block_sum(ss, red) / QLR + EPS);
        for (int i = th; i < QLR; i += 256) r[i] *= k * qw[i];
    } else {
        const float* r = kvr + (size_t) t * KROW;
        __half* o = rows + (size_t) t * KROW;
        for (int i = th; i < KVL; i += 256) ss += r[i] * r[i];
        const float k = rsqrtf(block_sum(ss, red) / KVL + EPS);
        for (int i = th; i < KVL; i += 256) o[i] = __float2half(r[i] * k * kw[i]);
        if (th < ROT / 2) {
            float a = r[KVL + 2 * th], b = r[KVL + 2 * th + 1];
            rope_pair(a, b, rope_at(p0 + t, th), th, base);
            o[KVL + 2 * th] = __float2half(a), o[KVL + 2 * th + 1] = __float2half(b);
        }
    }
}
// the indexer's rows of a chunk's tokens: ik / rms * w, then its value and gate rows [t][2][128]. Grid (n)
__global__ void __launch_bounds__(128) k_ix_vg(const float* ik, const float* ikw, IxW W, float* ivg) {
    __shared__ float red[32], x[IXD];
    const int t = blockIdx.x, i = threadIdx.x;
    const float v = ik[(size_t) t * IXD + i];
    x[i] = v * rsqrtf(block_sum(v * v, red) / IXD + EPS) * ikw[i];
    __syncthreads();
    float a = 0, b = 0;
    for (int j = 0; j < IXD; ++j) a = fmaf(W.cv[i * IXD + j], x[j], a), b = fmaf(W.cg[i * IXD + j], x[j], b);
    ivg[(size_t) t * 2 * IXD + i] = a, ivg[(size_t) t * 2 * IXD + IXD + i] = b;
}
// groups g0 .. of four positions pooled (as k_idx_put); positions before p0 from the ring. Grid (groups)
__global__ void __launch_bounds__(128) k_ix_pool(const float* ivg, const float* ring, IxW W, int g0, int p0, float base, __half* pooled) {
    __shared__ float red[32], v[IXD];
    const int g = g0 + blockIdx.x, i = threadIdx.x;
    float lg[KPOOL], y[KPOOL], mx = -INFINITY, s = 0, a = 0;
#pragma unroll
    for (int m = 0; m < KPOOL; ++m) {
        const int p = g * KPOOL + m;
        const float* r = p >= p0 ? ivg + (size_t) (p - p0) * 2 * IXD : ring + (size_t) (p % IVR) * 2 * IXD;
        lg[m] = r[IXD + i] + W.ape[m * IXD + i], y[m] = r[i], mx = fmaxf(mx, lg[m]);
    }
#pragma unroll
    for (int m = 0; m < KPOOL; ++m) {
        const float e = __expf(lg[m] - mx);
        s += e, a += e * y[m];
    }
    a /= s;
    v[i] = a * rsqrtf(block_sum(a * a, red) / IXD + EPS) * W.nrm[i];
    __syncthreads();
    if (i < ROT / 2) rope_pair(v[IXD - ROT + 2 * i], v[IXD - ROT + 2 * i + 1], rope_at(g * KPOOL, i), i, base);
    __syncthreads();
    pooled[(size_t) g * IXD + i] = __float2half(v[i]);
}
// the indexer's queries: rope on the last 64 of a head's 128, in place. Grid (n)
__global__ void __launch_bounds__(512) k_ix_rope(float* iq, int p0, float base) {
    const int t = blockIdx.x, h = threadIdx.x >> 5, l = threadIdx.x & 31;
    float2* o = (float2*) (iq + ((size_t) t * IXH + h) * IXD + IXD - ROT) + l;
    float2 v = *o;
    rope_pair(v.x, v.y, rope_at(p0 + t, l), l, base);
    *o = v;
}
// scores of the groups before each token's own, in FP16 pairs: acc[t][g] = sum_h w_h relu(q_h . pooled_g) / sqrt(2048). A block: a token's 16 heads
// x 256 groups, 8 x 8 a lane, 16 dimensions a step. Grid (groups / 256, T)
__global__ void __launch_bounds__(64) k_ix_score(const __half* __restrict__ q, const float* __restrict__ qs, const float* __restrict__ w, const __half* __restrict__ pooled, int p0, int ld,
                                                 float* __restrict__ acc) {
#if HY41_P5000
    __shared__ __align__(16) float ks[16][256];
    __shared__ __align__(16) float hs[16][16];
#else
    __shared__ __align__(16) uint32_t ks[8][256];
    __shared__ __align__(16) uint32_t hs[8][16];
#endif
    __shared__ float part[2][256];
    const int t = blockIdx.y, n = (p0 + t) / KPOOL, tid = threadIdx.x, hg = tid >> 5, kg = (tid & 31) * 8, b0 = blockIdx.x * 256;
    if (b0 >= n) return;
    float wt[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wt[i] = w[(size_t) t * IXH + hg * 8 + i] * qs[t] * 0.022097087f;
#if HY41_P5000
    float ac[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) ac[i][j] = 0.f;
#else
    __half2 ac[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) ac[i][j] = as_h2(0u);
#endif
    const uint4* qp = (const uint4*) (q + (size_t) t * IXH * IXD);
    uint4 k[8], x = make_uint4(0, 0, 0, 0);   // units: a group, 8 dimensions
    auto fetch = [&](int s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) k[i] = __ldg((const uint4*) (pooled + (size_t) min(b0 + ((tid + 64 * i) >> 1), n - 1) * IXD) + 2 * s + (tid & 1));
        if (tid < 32) x = __ldg(qp + (tid >> 1) * (IXD / 8) + 2 * s + (tid & 1));
    };
    fetch(0);
    for (int s = 0; s < IXD / 16; ++s) {
        __syncthreads();
        const int d = (tid & 1) * 4;
#if HY41_P5000
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int g = (tid + 64 * i) >> 1;
            const uint32_t wv[4] = {k[i].x, k[i].y, k[i].z, k[i].w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f = h2f(wv[w]);
                ks[2 * d + 2 * w][g] = f.x, ks[2 * d + 2 * w + 1][g] = f.y;
            }
        }
        if (tid < 32) {
            const uint32_t wv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f = h2f(wv[w]);
                hs[2 * d + 2 * w][tid >> 1] = f.x, hs[2 * d + 2 * w + 1][tid >> 1] = f.y;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int g = (tid + 64 * i) >> 1;
            ks[d][g] = k[i].x, ks[d + 1][g] = k[i].y, ks[d + 2][g] = k[i].z, ks[d + 3][g] = k[i].w;
        }
        if (tid < 32) hs[d][tid >> 1] = x.x, hs[d + 1][tid >> 1] = x.y, hs[d + 2][tid >> 1] = x.z, hs[d + 3][tid >> 1] = x.w;
#endif
        __syncthreads();
        if (s + 1 < IXD / 16) fetch(s + 1);
#if HY41_P5000
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float4 a0 = *(const float4*) &hs[2 * e][hg * 8], a1 = *(const float4*) &hs[2 * e][hg * 8 + 4];
            const float4 a2 = *(const float4*) &hs[2 * e + 1][hg * 8], a3 = *(const float4*) &hs[2 * e + 1][hg * 8 + 4];
            const float4 c0 = *(const float4*) &ks[2 * e][kg], c1 = *(const float4*) &ks[2 * e][kg + 4];
            const float4 c2 = *(const float4*) &ks[2 * e + 1][kg], c3 = *(const float4*) &ks[2 * e + 1][kg + 4];
            const float qa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, qb[8] = {a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
            const float ka[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}, kb[8] = {c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) ac[i][j] = fmaf(qa[i], ka[j], fmaf(qb[i], kb[j], ac[i][j]));
        }
#else
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint4 a0 = *(const uint4*) &hs[e][hg * 8], a1 = *(const uint4*) &hs[e][hg * 8 + 4], c0 = *(const uint4*) &ks[e][kg], c1 = *(const uint4*) &ks[e][kg + 4];
            const uint32_t qv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, kv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) ac[i][j] = add_h(qv[i], kv[j], ac[i][j]);
        }
#endif
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if HY41_P5000
            const float a = ac[i][j];
#else
            const float a = h2_sum(ac[i][j]);
#endif
            v = fmaf(fmaxf(a, 0.f), wt[i], v);
        }
        part[hg][kg + j] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int g = tid + 64 * i;
        if (b0 + g < n) acc[(size_t) t * ld + b0 + g] = part[0][g] + part[1][g];
    }
}

// ------------------------------------------------------------------ the feed-forward's inputs, the joins
// the picks of a chunk's tokens: as k_route, the experts' numbers in order of their score
__global__ void __launch_bounds__(512) k_route_pf(const float* __restrict__ logit, const float* __restrict__ bias, int* __restrict__ sel, float* __restrict__ wsel) {
    __shared__ float cv[256];
    __shared__ int ci[256], pick[TK];
    __shared__ float pw[TK];
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mine = sigm(logit[(size_t) b * NE + t]) + bias[t];
    warp_best(mine, t, w, lane, cv, ci);
    __syncthreads();
    if (t < 256) {
        const float v = cv[t];
        const int id = ci[t];
        const int rank = rank_of(v, id, cv, ci);
        if (rank < TK) pick[rank] = id;
    }
    __syncthreads();
    if (t < TK) pw[t] = sigm(logit[(size_t) b * NE + pick[t]]);
    __syncthreads();
    if (t < TK) {
        float s = 0.f;
        for (int k = 0; k < TK; ++k) s += pw[k];
        sel[(size_t) b * TK + t] = pick[t], wsel[(size_t) b * TK + t] = pw[t] * (WSCALE / fmaxf(s, 6.103515625e-5f));
    }
}
// silu(g) u as FP16 rows with a power of two a row. gu: [T][ldg], u at u0; a block a row, n a multiple of 8
__global__ void __launch_bounds__(256) k_swi16(const float* __restrict__ gu, int ldg, int u0, int n, __half* __restrict__ out, float* __restrict__ xs) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const float4 *g = (const float4*) (gu + t * ldg), *u = (const float4*) (gu + t * ldg + u0);
    auto get = [&](int i) {
        const float4 a = __ldg(g + i), b = __ldg(u + i);
        return make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
    };
    float mx = 0.f;
    for (int i = threadIdx.x; i < n / 4; i += 256) mx = fmaxf(mx, amax4(get(i)));
    const int e = up_exp(block_max(mx, red));
    const float inv = pow2(-e);
    uint4* o = (uint4*) (out + t * n);
    for (int i = threadIdx.x; i < n / 8; i += 256) o[i] = pairs8<0>(mul4(get(2 * i), inv), mul4(get(2 * i + 1), inv));
    if (threadIdx.x == 0) xs[t] = pow2(e);
}
// the other card's part (FP16 rows with a power of two) joins this card's: as k_join, for the tokens whose streams lie here
__global__ void __launch_bounds__(1024) k_join_pf(const float* __restrict__ part, const __half* __restrict__ other, const float* __restrict__ os, const float* __restrict__ w, float* __restrict__ R,
                                                  const float* __restrict__ post, float* dump) {
    __shared__ float red[32];
    const int t = blockIdx.x, th = threadIdx.x;
    const float f = os[t];
    float v[3], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const size_t i = (size_t) t * N + th + 1024 * j;
        v[j] = fmaf(__half2float(other[i]), f, part[i]), ss = fmaf(v[j], v[j], ss);
    }
    const float s = rsqrtf(block_sum(ss, red) / N + EPS);
    const float p0 = post[t * HC], p1 = post[t * HC + 1], p2 = post[t * HC + 2], p3 = post[t * HC + 3];
    float* r = R + (size_t) t * DR;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = th + 1024 * j;
        const float a = v[j] * s * w[i];
        if (dump) dump[(size_t) t * N + i] = a;
        r[i] += p0 * a, r[N + i] += p1 * a, r[2 * N + i] += p2 * a, r[3 * N + i] += p3 * a;
    }
}
__global__ void k_start_pf(const uint16_t* emb, float* R) {   // bf16 rows in mapped memory; grid (N / 256, n)
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float v = bf2f(emb[(size_t) t * N + i]);
#pragma unroll
    for (int c = 0; c < HC; ++c) R[(size_t) t * DR + c * N + i] = v;
}
// Engram rows as they lie in the file (three blocks of 32: an FP16 scale, 16 bytes of nibbles; 56 bytes a row) / their rms * w. Grid (n, 16) x 96
__global__ void k_engram_raw(const uint8_t* raw, const float* nw, float* out) {
    __shared__ float red[32];
    static const __device__ signed char nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int i = threadIdx.x, b = i >> 5, j = i & 31;
    const uint8_t* r = raw + ((size_t) blockIdx.x * ECOL + blockIdx.y) * 56 + b * 18;
    const uint16_t d = *(const uint16_t*) r;
    const uint8_t q = r[2 + (j & 15)];
    const float v = __half2float(*(const __half*) &d) * (float) nl[j < 16 ? q & 15 : q >> 4];
    out[((size_t) blockIdx.x * ECOL + blockIdx.y) * EDIM + i] = v * rsqrtf(block_sum(v * v, red) / EDIM + ENGRAM_EPS) * nw[blockIdx.y * EDIM + i];
}
// rows of w words between a ring (positions mod its length) and a buffer: row s0 + i of the one to row d0 + i of the other. Grid (rows)
__global__ void k_rows_cp(const uint32_t* s, int smod, int s0, uint32_t* d, int dmod, int d0, int w) {
    const uint32_t* a = s + (size_t) ((s0 + (int) blockIdx.x) % smod) * w;
    uint32_t* b = d + (size_t) ((d0 + (int) blockIdx.x) % dmod) * w;
    for (int i = threadIdx.x; i < w; i += blockDim.x) b[i] = a[i];
}
