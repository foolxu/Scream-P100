// m5n_wr3.cuh (23 Dec 2026): writing, the same bits with fewer memory requests and less waiting.
//   k_gdp_core4 / k_gdp_core_T4: k_gdp_core / k_gdp_core_T's arithmetic, the state and k / q read four values an instruction straight into
//     registers (those kernels fetched S one float at a time, 32 lines a warp each) and no shared memory or barrier
//   k_mv_bf16x4sT: a window's router product with x staged in shared memory
//   k_router3_T, k_exp_up_M, k_exp_dnc_M: M5N_MIRROR for a verify window: the picks already in VRAM run in the graph right behind the router
#pragma once
namespace m5n {

__device__ __forceinline__ void load32_4(float (&r)[32], const float* __restrict__ p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = __ldg((const float4*) p + i);
        r[4 * i] = v.x, r[4 * i + 1] = v.y, r[4 * i + 2] = v.z, r[4 * i + 3] = v.w;
    }
}
__device__ __forceinline__ void store32_4(float* __restrict__ p, const float (&r)[32]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) ((float4*) p)[i] = make_float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
}
__device__ __forceinline__ float dot32_4(const float (&r)[32], const float (&k)[32]) {   // k_gdp_core's sum: a lane's 32 in order, then its row's four lanes
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) s = fmaf(r[i], k[i], s);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    return s;
}
// one token's decay and steps on a lane's 32 columns of row j of head h
__device__ __forceinline__ float gdp_token4(float (&r)[32], const float* __restrict__ conv, const float* __restrict__ ba, float dt, float Ah, int h, int j, int part) {
    const float g = softplus(ba[GR * GHC + h] + dt) * Ah;
    const float dec = expf(g);
#pragma unroll
    for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll
    for (int s = 0; s < GR; ++s) {
        const float beta = sigm(ba[s * GHC + h]);
        float k[32];
        load32_4(k, conv + GQ_C + (size_t) (s * GHC + h) * GK + part * 32);
        const float sk = dot32_4(r, k);
        const float d = (conv[GQ_C + GKK_C + (s * GHC + h) * GV + j] - sk) * beta;
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
    }
    float q[32];
    load32_4(q, conv + (size_t) h * GK + part * 32);
    return dot32_4(r, q) * rsqrtf((float) GK);
}
// grid (12 heads, 256 / BT) x BT threads (a multiple of 32)
template <int BT>
__global__ void __launch_bounds__(BT) k_gdp_core4(float* __restrict__ S, const float* __restrict__ conv, const float* __restrict__ ba, const float* __restrict__ dtb,
                                                  const float* __restrict__ A, float* __restrict__ o) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * (BT / 4) + (t >> 2), part = t & 3;
    float* const Sh = S + ((size_t) h * GV + j) * GK + part * 32;
    float r[32];
    load32_4(r, Sh);
    const float v = gdp_token4(r, conv, ba, dtb[h], A[h], h, j, part);
    store32_4(Sh, r);
    if (part == 0) o[h * GV + j] = v;
}
// a window's tokens in order (gc, gy: [T][...]); save: S after each token
template <int BT>
__global__ void __launch_bounds__(BT) k_gdp_core_T4(float* __restrict__ S, const float* __restrict__ gc, const float* __restrict__ gy, const float* __restrict__ dtb,
                                                    const float* __restrict__ A, float* __restrict__ go, int T, float* __restrict__ save) {
    const int h = blockIdx.x, t = threadIdx.x, j = blockIdx.y * (BT / 4) + (t >> 2), part = t & 3;
    const size_t at = ((size_t) h * GV + j) * GK + part * 32;
    float r[32];
    load32_4(r, S + at);
    const float dt = dtb[h], Ah = A[h];
    for (int tok = 0; tok < T; ++tok) {
        const float v = gdp_token4(r, gc + (size_t) tok * GCH_C, gy + (size_t) tok * GROWS_C + GCH_C + GZ_C, dt, Ah, h, j, part);
        if (part == 0) go[(size_t) tok * GZ_C + h * GV + j] = v;
        if (save) store32_4(save + (size_t) tok * GHC * GV * GK + at, r);
    }
    store32_4(S + at, r);
}

// the router's product for a window's T rows, their x staged in shared memory (4 T ncols bytes) as k_mv_bf16x4s does for one: k_mv_bf16x4T's sums
template <int T>
__global__ void k_mv_bf16x4sT(const uint16_t* __restrict__ W, int ncols, int nrows, const float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float xs[];
    float4* xs4 = (float4*) xs;
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nc4 = ncols >> 2;
    for (int j = threadIdx.x; j < T * nc4; j += blockDim.x) xs4[j] = __ldg((const float4*) x + j);
    __syncthreads();
    if (row >= nrows) return;
    const uint2* w = (const uint2*) (W + (size_t) row * ncols);
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll 2
    for (int c = lane; c < nc4; c += 32) {
        const uint2 q = __ldg(w + c);
        const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xffff0000u), w2 = __uint_as_float(q.y << 16), w3 = __uint_as_float(q.y & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xx = xs4[t * nc4 + c];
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

// ------------------------------------------------------------------ a window's routed experts without the host (M5N_WMIR)
// k_router3 a token a block: picks, weights, the picks on the host, each pick's slot (or a miss)
__global__ void __launch_bounds__(NE) k_router3_T(const float* __restrict__ logit, const float* __restrict__ bias, float scale, int* __restrict__ sel,
                                                  float* __restrict__ wsel, int* hsel, const volatile int* tab, int* dslot, int* dmiss) {
    const int o = blockIdx.x * TK;
    router2_body(logit + (size_t) blockIdx.x * NE, bias, scale, sel + o, wsel + o, hsel + o, tab, dslot + o, dmiss + o);
}
// the window's picks (np <= 64) of the same expert as pick i, a bit each
__device__ __forceinline__ unsigned long long same_picks(const int* __restrict__ sel, int np, int i) {
    const int e = sel[i], l = threadIdx.x & 31;
    const uint32_t a = __ballot_sync(0xffffffffu, l < np && sel[l] == e), b = __ballot_sync(0xffffffffu, l + 32 < np && sel[l + 32] == e);
    return (unsigned long long) b << 32 | a;
}
template <int M, int RPW>
__device__ __forceinline__ void up_rows(const uint8_t* __restrict__ base, const int (&row)[M], const float* __restrict__ lat, float* __restrict__ eh, int r0) {   // k_exp_up_W's
    const int lane = threadIdx.x & 31;
    const bool on = lane < UPB;
    const int b = on ? lane : 0;
    float x[M][32];
#pragma unroll
    for (int m = 0; m < M; ++m) load_x32<2>(x[m], lat + (size_t) (row[m] / TK) * LAT + 32 * b);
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
// grid (FEC / (8 RPW), np) x 256: pick blockIdx.y and its next pick of the same expert together; the second of a pair and the misses return
template <int RPW>
__global__ void __launch_bounds__(256) k_exp_up_M(const int* __restrict__ sel, const int* __restrict__ dslot, const int* __restrict__ dmiss, int np,
                                                  const uint8_t* __restrict__ pool, const float* __restrict__ lat, float* __restrict__ eh) {
    const int i = blockIdx.y, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RPW;
    if (dmiss[i]) return;
    const unsigned long long m = same_picks(sel, np, i);
    if (__popcll(m & ((1ull << i) - 1)) & 1) return;
    const int nx = __ffsll(m & ~((2ull << i) - 1)) - 1;
    const uint8_t* base = pool + (size_t) dslot[i] * HALF_EXP;
    if (nx < 0) { const int row[1] = {i}; up_rows<1, RPW>(base, row, lat, eh, r0); }
    else { const int row[2] = {i, nx}; up_rows<2, RPW>(base, row, lat, eh, r0); }
}
// grid (LAT / 128, np) x 256
__global__ void __launch_bounds__(256, 2) k_exp_dnc_M(const int* __restrict__ sel, const int* __restrict__ dslot, const int* __restrict__ dmiss, int np,
                                                      const uint8_t* __restrict__ pool, const float* __restrict__ eh, const float* __restrict__ wsel, float* __restrict__ ey) {
    __shared__ float ps[2][16][128];
    const int i = blockIdx.y, g = blockIdx.x;
    if (dmiss[i]) return;
    const unsigned long long m = same_picks(sel, np, i);
    if (__popcll(m & ((1ull << i) - 1)) & 1) return;
    const int nx = __ffsll(m & ~((2ull << i) - 1)) - 1;
    const uint8_t* base = pool + (size_t) dslot[i] * HALF_EXP + UP_QS + UP_SC;
    if (nx < 0) {
        const float* hk[1] = {eh + (size_t) i * FEC};
        float r[1];
        dnc_core<1>(base, hk, g, ps, r);
        if (threadIdx.x < 128) ey[(size_t) i * LAT + 128 * g + threadIdx.x] = r[0] * wsel[i];
    } else {
        const float* hk[2] = {eh + (size_t) i * FEC, eh + (size_t) nx * FEC};
        float r[2];
        dnc_core<2>(base, hk, g, ps, r);
        if (threadIdx.x < 128) ey[(size_t) i * LAT + 128 * g + threadIdx.x] = r[0] * wsel[i], ey[(size_t) nx * LAT + 128 * g + threadIdx.x] = r[1] * wsel[nx];
    }
}

}  // namespace m5n
