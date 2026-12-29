// ink2_pf.cuh (2026-11-21, p3): the reading path of Inkling 2 Mini, prompt chunks of up to INK2_PF_CHUNK tokens. The same math as
// the writing kernels in f32: dense matrices dequantized to f32 and multiplied with cuBLAS SGEMM, experts grouped by expert
// (dequantized in groups, SGEMM each), attention as Q.K^T and P.V with cuBLAS around a softmax kernel that adds the relative
// bias from a table R.B (d = 0..EXT, the last column 0) and the sink.
#pragma once
#include "ink2_kern.cuh"

#include <algorithm>

namespace ink2 {

// Q8S rows -> f32 rows: a thread per 16 values
__global__ void k_q8s_f32(const int8_t* __restrict__ q, const __half* __restrict__ d, size_t rows, int cols, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n16 = rows * cols / 16;
    if (i >= n16) return;
    const size_t c0 = i * 16, r = c0 / cols;
    const int c = (int) (c0 % cols);
    const float sc = __half2float(d[r * (cols / 32) + c / 32]);
    const int4 w4 = __ldg((const int4*) (q + c0));
    const int8_t* w = (const int8_t*) &w4;
    float4* o = (float4*) (out + c0);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = make_float4(sc * w[4 * k], sc * w[4 * k + 1], sc * w[4 * k + 2], sc * w[4 * k + 3]);
}
// NVFP4 rows (cols / 64 blocks of 36 B a row) -> f32 rows: a thread per sub-block of 16 values
__global__ void k_fp4_f32(const uint8_t* __restrict__ W, size_t rows, int cols, float* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, nsub = rows * (cols / 16);
    if (i >= nsub) return;
    const size_t r = i / (cols / 16);
    const int s = (int) (i % (cols / 16));
    const uint8_t* blk = W + r * (size_t) (cols / 64) * 36 + (size_t) (s >> 2) * 36;
    const float d = ue4m3(blk[s & 3]);
    const uint8_t* qs = blk + 4 + (s & 3) * 8;
    float* o = out + r * cols + (size_t) s * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t b = qs[j];
        o[j] = c_fp4[b & 15] * d;
        o[j + 8] = c_fp4[b >> 4] * d;
    }
}
// p3b: NVFP4 rows -> f32 rows with one float4 store a thread (coalesced): thread u of a sub-block of 16 values writes values
// 4u..4u+3 = the low (u < 2) or high (u >= 2) nibbles of code bytes 4(u & 1)..4(u & 1)+3
__global__ void k_fp4_f32b(const uint8_t* __restrict__ W, size_t rows, int cols, float* out) {
    __shared__ float c_fp4s[16];   // lanes reading different entries of __constant__ memory serialize
    if (threadIdx.x < 16) c_fp4s[threadIdx.x] = c_fp4[threadIdx.x];
    __syncthreads();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n4 = rows * (cols / 4);
    if (i >= n4) return;
    const size_t r = i / (cols / 4);
    const int c4 = (int) (i % (cols / 4)), s = c4 >> 2, u = c4 & 3;
    const uint8_t* blk = W + r * (size_t) (cols / 64) * 36 + (size_t) (s >> 2) * 36;
    const float d = ue4m3(__ldg(blk + (s & 3)));
    const uint32_t q = __ldg((const uint32_t*) (blk + 4 + (s & 3) * 8 + (u & 1) * 4));
    const int sh = u >= 2 ? 4 : 0;
    float4 o;
    o.x = c_fp4s[(q >> sh) & 15] * d;
    o.y = c_fp4s[(q >> (8 + sh)) & 15] * d;
    o.z = c_fp4s[(q >> (16 + sh)) & 15] * d;
    o.w = c_fp4s[(q >> (24 + sh)) & 15] * d;
    ((float4*) out)[i] = o;
}
// p3b: the short convolution of T rows in parallel over rows (an output needs only the 3 inputs before it); the state is read for
// the first 3 rows and the last 3 inputs are written back by k_conv_state after all rows are done
__global__ void k_conv_par(const float* x, int C, const float* st, const float* w, const float* dyn, int hs, float k, float* y, int T) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    auto in = [&](int tt) { return tt >= 0 ? x[(size_t) tt * C + c] : st[(size_t) (3 + tt) * C + c]; };
    const float s0 = in(t - 3), s1 = in(t - 2), s2 = in(t - 1), xt = x[i];
    float o = 0.0f;
    o += s0 * w[c * 4 + 0];
    o += s1 * w[c * 4 + 1];
    o += s2 * w[c * 4 + 2];
    o += xt * w[c * 4 + 3];
    if (dyn) {
        const float* dt = dyn + ((size_t) t * (C / hs) + c / hs) * NCONV;
        o = o + dt[0] * xt;
        o = o + dt[1] * s2;
        o = o + dt[2] * s1;
        o = o + dt[3] * s0;
    }
    y[i] = (xt + o) * k;
}
__global__ void k_conv_state(const float* x, int C, float* st, int T) {   // the state = the last 3 inputs (rows before 0 from the state)
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int tt = T - 3 + k;
        v[k] = tt >= 0 ? x[(size_t) tt * C + c] : st[(size_t) (3 + tt) * C + c];
    }
    for (int k = 0; k < 3; ++k) st[(size_t) k * C + c] = v[k];
}
// the expert lists of a chunk: counts per expert, then each (t, k) its row in the expert-sorted order (cursor by atomics: the order
// within an expert does not change any row's result)
__global__ void k_exp_count(const int* topi, int n, int* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && topi[i] >= 0) atomicAdd(&cnt[topi[i]], 1);   // p84: a pick a lighter reading pass left out
}
__global__ void k_exp_fill(const int* topi, int n, const int* offs, int* cur, int* slotrow, int* rowtok, int* rowexp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (topi[i] < 0) {   // p84: a pick a lighter reading pass left out (no row; the sum skips it)
        slotrow[i] = 0;
        return;
    }
    const int e = topi[i], r = offs[e] + atomicAdd(&cur[e], 1);
    slotrow[i] = r;
    rowtok[r] = i / TOPK;
    rowexp[r] = e;
}
__global__ void k_gather_rows(const float* x, const int* rowtok, int nrows, float* out) {   // out[r] = x[rowtok[r]], N floats a row
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nrows * (N / 4)) return;
    const int r = (int) (i / (N / 4)), c = (int) (i % (N / 4));
    ((float4*) out)[(size_t) r * (N / 4) + c] = ((const float4*) x)[(size_t) rowtok[r] * (N / 4) + c];
}
// SITU on expert-sorted rows, with the row's expert's gate_up scale
__global__ void k_situ_s(const float* gu, float* h, int nrows, const int* rowexp, const float* gs, float beta, float lb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * FF_C) return;
    const int j = i / FF_C, c = i % FF_C;
    const float s = gs ? gs[rowexp[j]] : 1.0f;
    const float g = gu[(size_t) j * 2 * FF_C + c] * s, u = gu[(size_t) j * 2 * FF_C + FF_C + c] * s;
    const float act = (beta * tanhf(g / beta)) * sigm(g);
    const float up = lb > 0.0f ? lb * tanhf(u / lb) : u;
    h[i] = act * up;
}
// moe[t] = sum_k w[t][k] * (EY[row(t, k)] * down scale of its expert), k in order
__global__ void k_moe_comb(const float* ey, const int* slotrow, const int* topi, const float* topw, const float* ds, float* moe, int T) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const int t = (int) (i / N), c = (int) (i % N);
    float v = 0;
    for (int k = 0; k < TOPK; ++k) {
        const int s = t * TOPK + k;
        if (topw[s] == 0.0f) continue;   // p84: a pick a lighter reading pass left out
        const float y = ey[(size_t) slotrow[s] * N + c];
        v += (ds ? y * ds[topi[s]] : y) * topw[s];
    }
    moe[i] = v;
}
// K and V rows of positions [j0, j0 + n) of a slot's cache (ring for windows) as f32 rows of KVC
__global__ void k_kv_f32(const __half* kc, const __half* vc, int j0, int n, int ring, float* kf, float* vf, KV8 q8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * KVC) return;
    const int j = (int) (i / KVC), c = (int) (i % KVC);
    if (j0 + j < 0) {   // p3f: the rows before position 0 of a window block (masked; zero V adds nothing)
        kf[i] = 0.0f;
        vf[i] = 0.0f;
        return;
    }
    const size_t row = ring ? (size_t) ((j0 + j) % RING) : (size_t) (j0 + j);
    kf[i] = kv_get(q8, true, kc, row, c);   // p18: int8 rows of a full slot by q8
    vf[i] = kv_get(q8, false, vc, row, c);
}
// p14: rows j0..j0+n of KV head g as f32 [n][HD] (V only when kf is null): the long context's key blocks
__global__ void k_kv_f32g(const __half* kc, const __half* vc, int j0, int n, int g, float* kf, float* vf, KV8 q8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * HD) return;
    const size_t j = i / HD, c = i % HD, src = (size_t) (j0 + j) * KVC + g * HD + c;
    (void) src;
    if (kf) kf[i] = kv_get(q8, true, kc, j0 + j, (int) (g * HD + c));   // p18
    vf[i] = kv_get(q8, false, vc, j0 + j, (int) (g * HD + c));
}
// p14b: P.V split by keys: part[a][sb][i][HD] of key piece sb summed in order sb = 0..nsb-1 into ao (query i0 + i, head h0 + a)
__global__ void k_pv_sum(const float* part, int nsb, int nsbmax, int qs, float* ao, int i0, int h0) {
    const size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t) 3 * qs * HD) return;
    const int a = (int) (e / ((size_t) qs * HD)), r = (int) (e % ((size_t) qs * HD)), i = r / HD, d = r % HD;
    const float* p = part + ((size_t) a * nsbmax * qs + i) * HD + d;
    float v = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) v += p[(size_t) sb * qs * HD];
    ao[(size_t) (i0 + i) * QC + (h0 + a) * HD + d] = v;
}
// scores of query i (row of nk keys, positions j0..) of head h: s = S * scale + RB[i][h][min(d, EXT)] - sink[i][h], masked to the
// window / causal range; softmax with the zero sink logit (one more 1 in the sum when the max is below 0). In place. A block per row
__global__ void __launch_bounds__(256) k_pf_softmax(float* S, int nk, int j0, const int* pos, int i0, int h0, const float* RB, const float* sink,
                                                    int window, float scale) {
    __shared__ float red[32];
    const int i = blockIdx.x, hh = blockIdx.y, h = h0 + hh, QS = gridDim.x;
    float* row = S + ((size_t) hh * QS + i) * nk;
    const int P = pos[i0 + i];
    const int lo = window ? P - (SWA - 1) : 0;
    const float* rb = RB + ((size_t) (i0 + i) * NH_C + h) * (EXT + 1);
    const float t = sink[(i0 + i) * NH_C + h];
    // p3g: the score is computed again from the raw row in each pass instead of being written back twice (same values)
    auto score = [&](int j) {
        const int pj = j0 + j;
        return pj <= P && pj >= lo && pj >= 0 ? row[j] * scale + (rb[min(P - pj, EXT)] - t) : -INFINITY;
    };
    float m = 0.0f;   // the sink logit
    for (int j = threadIdx.x; j < nk; j += blockDim.x) m = fmaxf(m, score(j));
    m = block_max(m, red);
    float l = 0;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) l += expf(score(j) - m);
    l = block_sum(l, red) + expf(0.0f - m);
    const float inv = 1.0f / l;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) row[j] = expf(score(j) - m) * inv;
}
// p3f: k_pf_softmax for the window layers' query blocks of one batched call: block (i, h, b) is query b * QS + i of local head h,
// row idx = b * NH_C + h of S (nk = QS + SWA - 1 keys from position p0 + b * QS - (SWA - 1), negative ones masked). Same sums
__global__ void __launch_bounds__(256) k_pf_softmax_b(float* S, int nk, int p0, int QS, const int* pos, const float* RB, const float* sink,
                                                      float scale) {
    __shared__ float red[32];
    const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, ii = b * QS + i;
    float* row = S + ((size_t) (b * NH_C + h) * QS + i) * nk;
    const int P = pos[ii], j0 = p0 + b * QS - (SWA - 1);
    const int lo = max(P - (SWA - 1), 0);
    const float* rb = RB + ((size_t) ii * NH_C + h) * (EXT + 1);
    const float t = sink[ii * NH_C + h];
    auto score = [&](int j) {   // p3g as in k_pf_softmax
        const int pj = j0 + j;
        return pj <= P && pj >= lo ? row[j] * scale + (rb[min(P - pj, EXT)] - t) : -INFINITY;
    };
    float m = 0.0f;   // the sink logit
    for (int j = threadIdx.x; j < nk; j += blockDim.x) m = fmaxf(m, score(j));
    m = block_max(m, red);
    float l = 0;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) l += expf(score(j) - m);
    l = block_sum(l, red) + expf(0.0f - m);
    const float inv = 1.0f / l;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) row[j] = expf(score(j) - m) * inv;
}
// p3f: RB[n][d] = r[n] . B[d] for d = 0..EXT (cuBLAS ran this with an inner size of 16 at ~0.35 TFLOPS): 8 rows n a block, the
// 16 values of B[d] from the cache, sums in order k = 0..15
__global__ void __launch_bounds__(256) k_rb(const float* __restrict__ r, const float* __restrict__ Bpad, int nrows, float* RB) {
    __shared__ float rs[8][NREL];
    const int n0 = blockIdx.x * 8;
    if (threadIdx.x < 8 * NREL) {
        const int a = threadIdx.x / NREL, k = threadIdx.x % NREL;
        rs[a][k] = n0 + a < nrows ? r[(size_t) (n0 + a) * NREL + k] : 0.0f;
    }
    __syncthreads();
    for (int d = threadIdx.x; d <= EXT; d += blockDim.x) {
        float bb[NREL];
#pragma unroll
        for (int k4 = 0; k4 < NREL / 4; ++k4) {
            const float4 v = __ldg((const float4*) (Bpad + (size_t) d * NREL) + k4);
            bb[k4 * 4 + 0] = v.x;
            bb[k4 * 4 + 1] = v.y;
            bb[k4 * 4 + 2] = v.z;
            bb[k4 * 4 + 3] = v.w;
        }
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            if (n0 + a >= nrows) break;
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < NREL; ++k) acc += rs[a][k] * bb[k];
            RB[(size_t) (n0 + a) * (EXT + 1) + d] = acc;
        }
    }
}
__global__ void k_sigmul(float* a, const float* g, size_t n) {   // a *= sigmoid(g)
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= sigm(g[i]);
}
__global__ void k_add_ord(float* y, const float* other, size_t n, int card) {   // the cross-card sum, card 0's part first on both
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = card == 0 ? y[i] + other[i] : other[i] + y[i];
}

// p27: the attention's input projections of a piece by groups of rows with the same input into T [C][ldT], then each part
// (dst[g], its width ld[g], from column off[g] of T) to its own buffer
struct CatSegs { float* dst[8]; int ld[8], off[8], n; };
__global__ void k_cat_scatter(const float* __restrict__ T, int ldT, int C, CatSegs s) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) C * ldT) return;
    const int t = (int) (i / ldT), j = (int) (i % ldT);
    int g = 0;
    while (g + 1 < s.n && j >= s.off[g + 1]) ++g;
    s.dst[g][(size_t) t * s.ld[g] + j - s.off[g]] = T[i];
}

// p3c: NVFP4 experts of a chunk without an f32 copy (after Hy4's k_iq3_gemm3): a block = 128 rows of one expert by up to 64 of its
// tokens at a time (rows of x in the expert-sorted order: expert e's from offs[e] to offs[e + 1]), steps of 32 input values (two
// NVFP4 sub-blocks: thread (row dr, half dh) decodes one into shared memory), each thread an 8-row by 4-token tile, the next step's
// bytes and inputs loaded during this step's products. y[row of x][r] = W[e][r] . x (the expert scales are applied after)
constexpr int F4M = 128, F4N = 64, F4K = 32;
template <bool PLANAR>
__global__ void __launch_bounds__(256) k_fp4_gemm(const uint8_t* __restrict__ W, size_t estride, int rows, int cols, const int* offs,
                                                  const float* x, int ldx, float* y, int ldy) {
    __shared__ __align__(16) float ws[F4K][F4M];
    __shared__ __align__(16) float xs[F4K][F4N];
    __shared__ float tab[16];
    const int e = blockIdx.y, o0 = offs[e], ne = offs[e + 1] - o0;
    if (ne == 0) return;
    if (threadIdx.x < 16) tab[threadIdx.x] = c_fp4[threadIdx.x];
    const int r0 = blockIdx.x * F4M, ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 8;
    const int nblk = cols / 64, rb = nblk * 36, nsteps = cols / F4K;
    const uint8_t* rowp = W + (size_t) e * estride + (size_t) (r0 + dr) * rb;   // interleaved rows
    const uint8_t* pcodes = W + (size_t) e * estride + (size_t) (r0 + dr) * nblk * 32;   // p4d: planar (codes, then scales)
    const uint8_t* pscales = W + (size_t) e * estride + (size_t) rows * nblk * 32 + (size_t) (r0 + dr) * nblk * 4;
    for (int t0 = 0; t0 < ne; t0 += F4N) {
        const int nk = min(F4N, ne - t0);
        const float* xr = tok < nk ? x + (size_t) (o0 + t0 + tok) * ldx + seg : nullptr;
        uint8_t rd;
        uint32_t q0, q1;
        float4 v0, v1;
        auto load = [&](int ks) {   // step ks: block ks / 2, sub-block (ks & 1) * 2 + dh
            const int sb = (ks & 1) * 2 + dh;
            if (PLANAR) {
                const uint8_t* c = pcodes + (size_t) (ks >> 1) * 32 + sb * 8;
                rd = __ldg(pscales + (size_t) (ks >> 1) * 4 + sb);
                q0 = __ldg((const uint32_t*) c);
                q1 = __ldg((const uint32_t*) (c + 4));
            } else {
                const uint8_t* blk = rowp + (size_t) (ks >> 1) * 36;
                rd = __ldg(blk + sb);
                q0 = __ldg((const uint32_t*) (blk + 4 + sb * 8));
                q1 = __ldg((const uint32_t*) (blk + 8 + sb * 8));
            }
            v0 = v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (xr) {
                v0 = __ldg((const float4*) (xr + ks * F4K));
                v1 = __ldg((const float4*) (xr + ks * F4K + 4));
            }
        };
        load(0);
        float acc[8][4];
#pragma unroll
        for (int a = 0; a < 8; ++a)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[a][k] = 0.0f;
        for (int ks = 0; ks < nsteps; ++ks) {
            __syncthreads();
            {
                const float d = ue4m3(rd);
                const int k = dh * 16;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = (q0 >> (8 * j)) & 0xFFu, b1 = (q1 >> (8 * j)) & 0xFFu;
                    ws[k + j][dr] = tab[b0 & 15] * d;
                    ws[k + 4 + j][dr] = tab[b1 & 15] * d;
                    ws[k + 8 + j][dr] = tab[b0 >> 4] * d;
                    ws[k + 12 + j][dr] = tab[b1 >> 4] * d;
                }
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
            }
            __syncthreads();
            if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
            for (int k = 0; k < F4K; ++k) {
                const float4 w0 = *(const float4*) &ws[k][ty * 8], w1 = *(const float4*) &ws[k][ty * 8 + 4];
                const float4 xv = *(const float4*) &xs[k][tx * 4];
                const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int a = 0; a < 8; ++a)
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) acc[a][kk] += w[a] * xx[kk];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tk = tx * 4 + i;
            if (tk >= nk) continue;
            float* yr = y + (size_t) (o0 + t0 + tk) * ldy + r0 + ty * 8;
#pragma unroll
            for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
        }
        __syncthreads();
    }
}

// p19b: NVFP4 expert tiles of 64, 32 or 16 tokens, one block a tile from a list (k_fp4_gemm5): an expert's last tile takes the
// smallest size that holds its remaining tokens (64-token tiles were 80 % filled on a chunk's routing), each thread 8 rows by
// TN / 16 tokens. Every sum is the same chain of FMA in k order as in k_fp4_gemm, so y is the same to the bit. Planar weights
template <int TN>
__device__ __forceinline__ void fp4_tile(const uint8_t* __restrict__ pcodes, const uint8_t* __restrict__ pscales, int nsteps, const float* tab,
                                         float (*ws)[F4M], float* xsm, const float* __restrict__ x, int ldx, int row0, int nk, float* y,
                                         int ldy, int r0) {
    constexpr int TT = TN / 16;   // tokens a thread
    float (*xs)[TN] = (float (*)[TN]) xsm;
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 8;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + seg : nullptr;
    uint8_t rd;
    uint32_t q0, q1;
    float4 v0, v1;
    auto load = [&](int ks) {
        const int sb = (ks & 1) * 2 + dh;
        const uint8_t* c = pcodes + (size_t) (ks >> 1) * 32 + sb * 8;
        rd = __ldg(pscales + (size_t) (ks >> 1) * 4 + sb);
        q0 = __ldg((const uint32_t*) c);
        q1 = __ldg((const uint32_t*) (c + 4));
        v0 = v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xr) {
            v0 = __ldg((const float4*) (xr + ks * F4K));
            v1 = __ldg((const float4*) (xr + ks * F4K + 4));
        }
    };
    load(0);
    float acc[8][TT];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int k = 0; k < TT; ++k) acc[a][k] = 0.0f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        {
            const float d = ue4m3(rd);
            const int k = dh * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (q0 >> (8 * j)) & 0xFFu, b1 = (q1 >> (8 * j)) & 0xFFu;
                ws[k + j][dr] = tab[b0 & 15] * d;
                ws[k + 4 + j][dr] = tab[b1 & 15] * d;
                ws[k + 8 + j][dr] = tab[b0 >> 4] * d;
                ws[k + 12 + j][dr] = tab[b1 >> 4] * d;
            }
            if (tok < TN) {
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
        for (int k = 0; k < F4K; ++k) {
            const float4 w0 = *(const float4*) &ws[k][ty * 8], w1 = *(const float4*) &ws[k][ty * 8 + 4];
            const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float xx[TT];
            if constexpr (TT == 4) {
                const float4 xv = *(const float4*) &xs[k][tx * 4];
                xx[0] = xv.x; xx[1] = xv.y; xx[2] = xv.z; xx[3] = xv.w;
            } else if constexpr (TT == 2) {
                const float2 xv = *(const float2*) &xs[k][tx * 2];
                xx[0] = xv.x; xx[1] = xv.y;
            } else {
                xx[0] = xs[k][tx];
            }
#pragma unroll
            for (int a = 0; a < 8; ++a)
#pragma unroll
                for (int kk = 0; kk < TT; ++kk) acc[a][kk] += w[a] * xx[kk];
        }
    }
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int tk = tx * TT + i;
        if (tk >= nk) continue;
        float* yr = y + (size_t) (row0 + tk) * ldy + r0 + ty * 8;
#pragma unroll
        for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
    }
    __syncthreads();
}
// p24: tiles of TN = 8 or 4 tokens for an expert's last few tokens (short pieces of a prompt: ~8 or fewer tokens an expert): RT
// rows x 1 token a thread (RT 4 or 2; 128 / RT row groups x TN tokens = 256 threads). The same sums as fp4_tile, column by column
template <int TN, int RT>
__device__ __forceinline__ void fp4_tile_s(const uint8_t* __restrict__ pcodes, const uint8_t* __restrict__ pscales, int nsteps, const float* tab,
                                           float (*ws)[F4M], float* xsm, const float* __restrict__ x, int ldx, int row0, int nk, float* y,
                                           int ldy, int r0) {
    static_assert(F4M / RT * TN == 256, "a thread a row group and token");
    float (*xs)[TN] = (float (*)[TN]) xsm;
    const int ty = threadIdx.x / TN, tx = threadIdx.x % TN;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 8;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + seg : nullptr;
    uint8_t rd;
    uint32_t q0, q1;
    float4 v0, v1;
    auto load = [&](int ks) {
        const int sb = (ks & 1) * 2 + dh;
        const uint8_t* c = pcodes + (size_t) (ks >> 1) * 32 + sb * 8;
        rd = __ldg(pscales + (size_t) (ks >> 1) * 4 + sb);
        q0 = __ldg((const uint32_t*) c);
        q1 = __ldg((const uint32_t*) (c + 4));
        v0 = v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xr) {
            v0 = __ldg((const float4*) (xr + ks * F4K));
            v1 = __ldg((const float4*) (xr + ks * F4K + 4));
        }
    };
    load(0);
    float acc[RT];
#pragma unroll
    for (int a = 0; a < RT; ++a) acc[a] = 0.0f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        {
            const float d = ue4m3(rd);
            const int k = dh * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = (q0 >> (8 * j)) & 0xFFu, b1 = (q1 >> (8 * j)) & 0xFFu;
                ws[k + j][dr] = tab[b0 & 15] * d;
                ws[k + 4 + j][dr] = tab[b1 & 15] * d;
                ws[k + 8 + j][dr] = tab[b0 >> 4] * d;
                ws[k + 12 + j][dr] = tab[b1 >> 4] * d;
            }
            if (tok < TN) {
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
        for (int k = 0; k < F4K; ++k) {
            float w[RT];
            if constexpr (RT == 4) {
                const float4 w0 = *(const float4*) &ws[k][ty * 4];
                w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
            } else {
                const float2 w0 = *(const float2*) &ws[k][ty * 2];
                w[0] = w0.x; w[1] = w0.y;
            }
            const float xx = xs[k][tx];
#pragma unroll
            for (int a = 0; a < RT; ++a) acc[a] += w[a] * xx;
        }
    }
    if (tx < nk) {
        float* yr = y + (size_t) (row0 + tx) * ldy + r0 + ty * RT;
#pragma unroll
        for (int a = 0; a < RT; ++a) yr[a] = acc[a];
    }
    __syncthreads();
}
// p19b: one block a tile: the tiles (expert, first row of x, rows) from the host's routing counts, the 64-token ones first, so a
// big expert's tiles run side by side instead of one after the other in one block (2048 tokens: up to ~1,500 rows on one expert)
struct FTile { int e, row0, nk; };
__global__ void __launch_bounds__(256) k_fp4_gemm5(const uint8_t* __restrict__ W, size_t estride, int rows, int cols, const FTile* tiles,
                                                   const float* x, int ldx, float* y, int ldy, int small = 1,   // p24: small = tiles of 8 and 4 tokens
                                                   const uint8_t* const* ET = nullptr) {   // p30: expert bases
    __shared__ __align__(16) float ws[F4K][F4M];
    __shared__ __align__(16) float xs[F4K * F4N];
    __shared__ float tab[16];
    const FTile t = tiles[blockIdx.y];
    if (threadIdx.x < 16) tab[threadIdx.x] = c_fp4[threadIdx.x];
    const int r0 = blockIdx.x * F4M, dr = threadIdx.x & (F4M - 1);
    const int nblk = cols / 64, nsteps = cols / F4K;
    const uint8_t* EB = ET ? ET[t.e] : W + (size_t) t.e * estride;   // p30
    const uint8_t* pcodes = EB + (size_t) (r0 + dr) * nblk * 32;
    const uint8_t* pscales = EB + (size_t) rows * nblk * 32 + (size_t) (r0 + dr) * nblk * 4;
    if (t.nk > 32)
        fp4_tile<64>(pcodes, pscales, nsteps, tab, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 16)
        fp4_tile<32>(pcodes, pscales, nsteps, tab, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 8 || !small)
        fp4_tile<16>(pcodes, pscales, nsteps, tab, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 4)   // p24
        fp4_tile_s<8, 4>(pcodes, pscales, nsteps, tab, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else
        fp4_tile_s<4, 2>(pcodes, pscales, nsteps, tab, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
}
// p50: k_fp4_gemm5's 64-token tiles with 128 threads, 8 rows x 8 tokens a thread. A step is KS of k (32: two sub-blocks, as
// fp4_tile; 16: one). Thread i decodes row i's KS values (the same tab[code] * scale as fp4_tile) and loads KS / 2 of x (token
// i / 2, half i & 1); it computes rows ty * 8 .. +8 (ty = i / 8) for tokens tx * 8 .. +8 (tx = i % 8). Each output: the same FMA
// chain in k order as fp4_tile<64>, so the same bits
template <int KS, int MINB>
__global__ void __launch_bounds__(128, MINB) k_fp4_g6(const uint8_t* __restrict__ W, size_t estride, int rows, int cols, const FTile* tiles,
                                                      const float* x, int ldx, float* y, int ldy, const uint8_t* const* ET) {
    static_assert(KS == 32 || KS == 16, "a step is one or two sub-blocks");
    constexpr int XH = KS / 2;   // x values a thread loads a step
    __shared__ __align__(16) float ws[KS][F4M];
    __shared__ __align__(16) float xs[KS][64];
    __shared__ float tab[16];
    const FTile t = tiles[blockIdx.y];
    if (threadIdx.x < 16) tab[threadIdx.x] = c_fp4[threadIdx.x];
    const int r0 = blockIdx.x * F4M, dr = threadIdx.x;
    const int nblk = cols / 64, nsteps = cols / KS;
    const uint8_t* EB = ET ? ET[t.e] : W + (size_t) t.e * estride;
    const uint8_t* pcodes = EB + (size_t) (r0 + dr) * nblk * 32;
    const uint8_t* pscales = EB + (size_t) rows * nblk * 32 + (size_t) (r0 + dr) * nblk * 4;
    const int ty = threadIdx.x >> 3, tx = threadIdx.x & 7;
    const int tok = threadIdx.x >> 1, seg = (threadIdx.x & 1) * XH;
    const float* xr = tok < t.nk ? x + (size_t) (t.row0 + tok) * ldx + seg : nullptr;
    uint32_t rd;
    uint4 qq;
    float4 v[XH / 4];
    auto load = [&](int ks) {
        if constexpr (KS == 32) {
            rd = __ldg((const uint16_t*) (pscales + (size_t) (ks >> 1) * 4 + (ks & 1) * 2));
            qq = __ldg((const uint4*) (pcodes + (size_t) (ks >> 1) * 32 + (ks & 1) * 16));
        } else {
            const uint2 c2 = __ldg((const uint2*) (pcodes + (size_t) (ks >> 2) * 32 + (ks & 3) * 8));
            qq.x = c2.x;
            qq.y = c2.y;
            rd = __ldg(pscales + (size_t) (ks >> 2) * 4 + (ks & 3));
        }
#pragma unroll
        for (int i = 0; i < XH / 4; ++i) v[i] = xr ? __ldg((const float4*) (xr + ks * KS + 4 * i)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    load(0);
    __syncthreads();   // tab
    float acc[8][8];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[a][b] = 0.0f;
    for (int ks = 0; ks < nsteps; ++ks) {
        if (ks) __syncthreads();
        {
#pragma unroll
            for (int h = 0; h < KS / 16; ++h) {   // the step's sub-blocks (fp4_tile's dh = 0, 1)
                const float d = ue4m3((uint8_t) (rd >> (8 * h)));
                const uint32_t q0 = h ? qq.z : qq.x, q1 = h ? qq.w : qq.y;
                const int k = h * 16;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = (q0 >> (8 * j)) & 0xFFu, b1 = (q1 >> (8 * j)) & 0xFFu;
                    ws[k + j][dr] = tab[b0 & 15] * d;
                    ws[k + 4 + j][dr] = tab[b1 & 15] * d;
                    ws[k + 8 + j][dr] = tab[b0 >> 4] * d;
                    ws[k + 12 + j][dr] = tab[b1 >> 4] * d;
                }
            }
#pragma unroll
            for (int i = 0; i < XH / 4; ++i) {
                xs[seg + 4 * i + 0][tok] = v[i].x;
                xs[seg + 4 * i + 1][tok] = v[i].y;
                xs[seg + 4 * i + 2][tok] = v[i].z;
                xs[seg + 4 * i + 3][tok] = v[i].w;
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 4
        for (int k = 0; k < KS; ++k) {
            const float4 w0 = *(const float4*) &ws[k][ty * 8], w1 = *(const float4*) &ws[k][ty * 8 + 4];
            const float4 x0 = *(const float4*) &xs[k][tx * 8], x1 = *(const float4*) &xs[k][tx * 8 + 4];
            const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int a = 0; a < 8; ++a)
#pragma unroll
                for (int b = 0; b < 8; ++b) acc[a][b] += w[a] * xx[b];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tk = tx * 8 + i;
        if (tk >= t.nk) continue;
        float* yr = y + (size_t) (t.row0 + tk) * ldy + r0 + ty * 8;
        *(float4*) yr = make_float4(acc[0][i], acc[1][i], acc[2][i], acc[3][i]);
        *(float4*) (yr + 4) = make_float4(acc[4][i], acc[5][i], acc[6][i], acc[7][i]);
    }
}
// the tile list of k_fp4_gemm5 from the experts' row offsets (offs[e] .. offs[e + 1]): 64-token tiles, then the 32s, then the 16s
inline int fp4_tiles(const int* offs, FTile* out) {
    int n = 0;
    for (int pass = 0; pass < 3; ++pass)
        for (int e = 0; e < NE; ++e)
            for (int t0 = 0; t0 < offs[e + 1] - offs[e];) {
                const int left = offs[e + 1] - offs[e] - t0, tn = left > 32 ? 64 : left > 16 ? 32 : 16;
                if (tn == (pass == 0 ? 64 : pass == 1 ? 32 : 16)) out[n++] = FTile{e, offs[e] + t0, std::min(tn, left)};
                t0 += tn;
            }
    return n;
}

// p25: Q8 experts (int8 rows, a half scale for 32 values: the last 4 layers) by k_fp4_gemm5's tiles, straight from the bytes
// instead of k_q8s_f32 copies and a cublasSgemm an expert. Step of 32 values = one Q8 block a row: thread (row dr, half dh)
// decodes 16 of them (scale x int8 in f32, as k_q8s_f32) into shared memory; inputs, products and stores as fp4_tile
template <int TN>
__device__ __forceinline__ void q8_tile(const int8_t* __restrict__ qrow, const unsigned short* __restrict__ drow, int nsteps,
                                        float (*ws)[F4M], float* xsm, const float* __restrict__ x, int ldx, int row0, int nk, float* y,
                                        int ldy, int r0) {
    constexpr int TT = TN / 16;   // tokens a thread
    float (*xs)[TN] = (float (*)[TN]) xsm;
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 8;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + seg : nullptr;
    int4 q;
    unsigned short dq;
    float4 v0, v1;
    auto load = [&](int ks) {
        q = __ldg((const int4*) (qrow + (size_t) ks * F4K + dh * 16));
        dq = __ldg(drow + ks);
        v0 = v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xr) {
            v0 = __ldg((const float4*) (xr + ks * F4K));
            v1 = __ldg((const float4*) (xr + ks * F4K + 4));
        }
    };
    load(0);
    float acc[8][TT];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int k = 0; k < TT; ++k) acc[a][k] = 0.0f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        {
            const float sc = __half2float(__ushort_as_half(dq));
            const int8_t* w = (const int8_t*) &q;
            const int k = dh * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) ws[k + j][dr] = sc * w[j];
            if (tok < TN) {
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
        for (int k = 0; k < F4K; ++k) {
            const float4 w0 = *(const float4*) &ws[k][ty * 8], w1 = *(const float4*) &ws[k][ty * 8 + 4];
            const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float xx[TT];
            if constexpr (TT == 4) {
                const float4 xv = *(const float4*) &xs[k][tx * 4];
                xx[0] = xv.x; xx[1] = xv.y; xx[2] = xv.z; xx[3] = xv.w;
            } else if constexpr (TT == 2) {
                const float2 xv = *(const float2*) &xs[k][tx * 2];
                xx[0] = xv.x; xx[1] = xv.y;
            } else {
                xx[0] = xs[k][tx];
            }
#pragma unroll
            for (int a = 0; a < 8; ++a)
#pragma unroll
                for (int kk = 0; kk < TT; ++kk) acc[a][kk] += w[a] * xx[kk];
        }
    }
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int tk = tx * TT + i;
        if (tk >= nk) continue;
        float* yr = y + (size_t) (row0 + tk) * ldy + r0 + ty * 8;
#pragma unroll
        for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
    }
    __syncthreads();
}
// p26: p24's small tiles for the Q8 experts: q8_tile's decode, fp4_tile_s's products (RT rows x 1 token a thread)
template <int TN, int RT>
__device__ __forceinline__ void q8_tile_s(const int8_t* __restrict__ qrow, const unsigned short* __restrict__ drow, int nsteps,
                                          float (*ws)[F4M], float* xsm, const float* __restrict__ x, int ldx, int row0, int nk, float* y,
                                          int ldy, int r0) {
    static_assert(F4M / RT * TN == 256, "a thread a row group and token");
    float (*xs)[TN] = (float (*)[TN]) xsm;
    const int ty = threadIdx.x / TN, tx = threadIdx.x % TN;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 8;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + seg : nullptr;
    int4 q;
    unsigned short dq;
    float4 v0, v1;
    auto load = [&](int ks) {
        q = __ldg((const int4*) (qrow + (size_t) ks * F4K + dh * 16));
        dq = __ldg(drow + ks);
        v0 = v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xr) {
            v0 = __ldg((const float4*) (xr + ks * F4K));
            v1 = __ldg((const float4*) (xr + ks * F4K + 4));
        }
    };
    load(0);
    float acc[RT];
#pragma unroll
    for (int a = 0; a < RT; ++a) acc[a] = 0.0f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        {
            const float sc = __half2float(__ushort_as_half(dq));
            const int8_t* w = (const int8_t*) &q;
            const int k = dh * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) ws[k + j][dr] = sc * w[j];
            if (tok < TN) {
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
        for (int k = 0; k < F4K; ++k) {
            float w[RT];
            if constexpr (RT == 4) {
                const float4 w0 = *(const float4*) &ws[k][ty * 4];
                w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
            } else {
                const float2 w0 = *(const float2*) &ws[k][ty * 2];
                w[0] = w0.x; w[1] = w0.y;
            }
            const float xx = xs[k][tx];
#pragma unroll
            for (int a = 0; a < RT; ++a) acc[a] += w[a] * xx;
        }
    }
    if (tx < nk) {
        float* yr = y + (size_t) (row0 + tx) * ldy + r0 + ty * RT;
#pragma unroll
        for (int a = 0; a < RT; ++a) yr[a] = acc[a];
    }
    __syncthreads();
}
// Q: int8 [NE][rows][cols], D: half [NE][rows][cols / 32] (qstride / dstride an expert); rows a multiple of F4M, cols of F4K
__global__ void __launch_bounds__(256) k_q8_gemm5(const int8_t* __restrict__ Q, const __half* __restrict__ D, size_t qstride, size_t dstride,
                                                  int cols, const FTile* tiles, const float* x, int ldx, float* y, int ldy, int small = 1,
                                                  const uint8_t* const* ET = nullptr) {   // p30: expert bases (int8 rows, then the scales at + qstride)
    __shared__ __align__(16) float ws[F4K][F4M];
    __shared__ __align__(16) float xs[F4K * F4N];
    const FTile t = tiles[blockIdx.y];
    const int r0 = blockIdx.x * F4M, dr = threadIdx.x & (F4M - 1), nsteps = cols / F4K;
    const int8_t* qrow = (ET ? (const int8_t*) ET[t.e] : Q + (size_t) t.e * qstride) + (size_t) (r0 + dr) * cols;
    const unsigned short* drow = (ET ? (const unsigned short*) (ET[t.e] + qstride) : (const unsigned short*) D + (size_t) t.e * dstride)
                                 + (size_t) (r0 + dr) * (cols / 32);
    if (t.nk > 32)
        q8_tile<64>(qrow, drow, nsteps, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 16)
        q8_tile<32>(qrow, drow, nsteps, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 8 || !small)
        q8_tile<16>(qrow, drow, nsteps, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 4)   // p26
        q8_tile_s<8, 4>(qrow, drow, nsteps, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
    else
        q8_tile_s<4, 2>(qrow, drow, nsteps, ws, xs, x, ldx, t.row0, t.nk, y, ldy, r0);
}


#if INK2_P5000
// P5000-only prompt DP4A paths (INK2_PF_DP4A=1, default off, lossy): dense Q8S GEMMs quantize activations once per call
// into a padded workspace and dot them against the int8 Q8S rows with native sm_61 DP4A; Q8 and NVFP4 expert tiles keep
// the existing tile list but quantize each tile's activations in shared memory and decode the weights straight to int8
// words (NVFP4: exact 2 * E2M1 with half the UE4M3 scale).  The exact f32 paths above are untouched.
__constant__ int8_t c_fp4_i8[16] = {0, 2, 4, 6, 8, 12, 16, 24, 0, -2, -4, -6, -8, -12, -16, -24};
constexpr int XQS = 65;   // word-major shared activation tile [word][token], padded against bank conflicts

__device__ __forceinline__ int ink2_dp4a_q8(float v, float inv) {
    int q = __float_as_int(fmaf(v, inv, 12582912.0f)) - 0x4B400000;
    return q < -127 ? -127 : q > 127 ? 127 : q;
}
// 8 values of one 32-value activation block, quantized with the other three threads of the group (shfl xor 1, 2)
__device__ __forceinline__ void ink2_dp4a_quant8(const float4 v0, const float4 v1, uint32_t& q0, uint32_t& q1, float& dsc) {
    const float f[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float inv;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(amax));
    if (amax <= 0.f) inv = 0.f;
    inv *= 127.f;
    dsc = amax * (1.f / 127.f);
    auto pack = [inv](const float a, const float b, const float c, const float d) -> uint32_t {
        return ((uint32_t) ink2_dp4a_q8(a, inv) & 255u) | (((uint32_t) ink2_dp4a_q8(b, inv) & 255u) << 8) |
               (((uint32_t) ink2_dp4a_q8(c, inv) & 255u) << 16) | (((uint32_t) ink2_dp4a_q8(d, inv) & 255u) << 24);
    };
    q0 = pack(f[0], f[1], f[2], f[3]);
    q1 = pack(f[4], f[5], f[6], f[7]);
}

// rows f32 rows of cols values (stride ldx) quantized to int8 per 32 values; rows [C, rows) zeroed for padded token tiles
__global__ void k_q8_quant_pf(const float* __restrict__ x, int rows, int C, int cols, int ldx, int8_t* __restrict__ xq,
                              float* __restrict__ xs) {
    const int nb = cols >> 5;
    const size_t total = (size_t) rows * nb, step = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int token = (int) (idx / nb), kb = (int) (idx - (size_t) token * nb);
        uint4* const dst = reinterpret_cast<uint4*>(xq + (size_t) token * cols + (size_t) kb * 32);
        if (token >= C) {
            dst[0] = make_uint4(0u, 0u, 0u, 0u), dst[1] = make_uint4(0u, 0u, 0u, 0u);
            xs[idx] = 0.f;
            continue;
        }
        const float* const xp = x + (size_t) token * ldx + (size_t) kb * 32;
        float f[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(xp) + i);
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
            const uint32_t q0 = (uint32_t) ink2_dp4a_q8(f[4 * j + 0], inv) & 255u;
            const uint32_t q1 = (uint32_t) ink2_dp4a_q8(f[4 * j + 1], inv) & 255u;
            const uint32_t q2 = (uint32_t) ink2_dp4a_q8(f[4 * j + 2], inv) & 255u;
            const uint32_t q3 = (uint32_t) ink2_dp4a_q8(f[4 * j + 3], inv) & 255u;
            w[j] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        xs[idx] = amax * (1.f / 127.f);
    }
}

template <int TM, int BN, int MINB, int NT = 256>
__global__ void __launch_bounds__(NT, MINB)
k_q8_dp4a_pf(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols,
             const int8_t* __restrict__ xq, const float* __restrict__ xs, int C, float* __restrict__ out, int ldy) {
    constexpr int RG = 16, TG = 16;
    constexpr int RL = TM / RG, TL = BN / TG;
    constexpr int NCH = RL / 4;
    constexpr int AWS = TM + 4;
    constexpr int NW = TM * 8 / NT;
    constexpr int WPR = NT / TM;
    static_assert(NT == 256 && RG * TG == NT && TM % (4 * RG) == 0 && BN % (4 * TG) == 0, "ink2 dense dp4a tile");
    static_assert(RL % 4 == 0 && (BN == 128 || BN == 256) && TM % 4 == 0 && (NW == 2 || NW == 4), "ink2 dense dp4a tile");
    static_assert(NT % TM == 0 && NT / TM == WPR, "ink2 dense dp4a load");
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
    const uint32_t soff = (uint32_t) ((size_t) (BN == NT ? t0 + tid : (tid < BN ? t0 + tid : 0)) * nb);
    for (int k0 = 0, kb = 0; k0 < cols; k0 += 32, ++kb) {
        {
            const int8_t* const wp = q + woff + k0;
            if constexpr (NW == 4) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(wp));
                Aw[wbase + 0][row_local] = v.x, Aw[wbase + 1][row_local] = v.y;
                Aw[wbase + 2][row_local] = v.z, Aw[wbase + 3][row_local] = v.w;
            } else {
                const uint2 v = __ldg(reinterpret_cast<const uint2*>(wp));
                Aw[wbase + 0][row_local] = v.x, Aw[wbase + 1][row_local] = v.y;
            }
        }
        if (scale_thr) {
            const float sc = __half2float(__ushort_as_half(__ldg(d + doff + kb)));
            Ws[tid] = srow_ok ? sc : 0.f;
        }
        {
            const uint4* const xp = reinterpret_cast<const uint4*>(xq + xoff + k0);
            if constexpr (BN == NT) {
                const uint4 v0 = __ldg(xp + 0), v1 = __ldg(xp + 1);
                *reinterpret_cast<uint4*>(&Bq[tid][0]) = v0, *reinterpret_cast<uint4*>(&Bq[tid][4]) = v1;
                Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            } else {
                const int t = tid >> 1, half = tid & 1;
                *reinterpret_cast<uint4*>(&Bq[t][half * 4]) = __ldg(xp + half);
                if (tid < BN) Bq[tid][8] = __float_as_uint(__ldg(xs + soff + kb));
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const int rbase = 64 * c + 4 * ni;
            const float4 wsv = *reinterpret_cast<const float4*>(&Ws[rbase]);
            const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
            uint32_t ww[8][4];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint4 v = *reinterpret_cast<const uint4*>(&Aw[w][rbase]);
                ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TL; ++i) {
                const int t = 16 * i + ti;
                const uint4 xa = *reinterpret_cast<const uint4*>(&Bq[t][0]), xb = *reinterpret_cast<const uint4*>(&Bq[t][4]);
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
                *reinterpret_cast<float4*>(dst) = make_float4(acc[4 * c + 0][i], acc[4 * c + 1][i], acc[4 * c + 2][i], acc[4 * c + 3][i]);
            } else {
                for (int r = 0; r < 4 && grow_e + r < rows; ++r) out[(size_t) token * ldy + grow_e + r] = acc[4 * c + r][i];
            }
        }
    }
}

// Shared prefetch/decode of one 32-value Q8 expert step: thread (dr, dh) loads 16 weight bytes and the half scale,
// threads 4t..4t+3 quantize one of the up-to-64 activation rows.
struct Q8Dp4aPrefetch {
    int4 q;
    unsigned short dq;
    float4 v0, v1;
    uint32_t xw0, xw1;
    float dx;
};
__device__ __forceinline__ void q8_dp4a_load(const int8_t* qrow, const unsigned short* drow, const float* xr, int ks, int dh, int tok,
                                             int nk, Q8Dp4aPrefetch& r) {
    r.q = __ldg(reinterpret_cast<const int4*>(qrow + (size_t) ks * F4K + dh * 16));
    r.dq = __ldg(drow + ks);
    r.v0 = r.v1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (xr) {
        r.v0 = __ldg(reinterpret_cast<const float4*>(xr + ks * F4K));
        r.v1 = __ldg(reinterpret_cast<const float4*>(xr + ks * F4K + 4));
    }
    ink2_dp4a_quant8(r.v0, r.v1, r.xw0, r.xw1, r.dx);
    if (tok >= nk) r.xw0 = r.xw1 = 0u, r.dx = 0.f;
}

template <int TN>
__device__ __forceinline__ void q8_dp4a_tile(const int8_t* __restrict__ qrow, const unsigned short* __restrict__ drow, int nsteps,
                                             uint32_t (*wq)[F4M], float* wsc, uint32_t (*xq)[XQS], float* xsc,
                                             const float* __restrict__ x, int ldx, int row0, int nk, float* y, int ldy, int r0) {
    constexpr int TT = TN / 16;
    const int tid = threadIdx.x, dr = tid & (F4M - 1), dh = tid >> 7;
    const int tok = tid >> 2, qtr = tid & 3;
    const int ty = tid >> 4, tx = tid & 15;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + qtr * 8 : nullptr;
    Q8Dp4aPrefetch r;
    q8_dp4a_load(qrow, drow, xr, 0, dh, tok, nk, r);
    float acc[8][TT];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int i = 0; i < TT; ++i) acc[a][i] = 0.f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        wq[dh * 4 + 0][dr] = (uint32_t) r.q.x, wq[dh * 4 + 1][dr] = (uint32_t) r.q.y;
        wq[dh * 4 + 2][dr] = (uint32_t) r.q.z, wq[dh * 4 + 3][dr] = (uint32_t) r.q.w;
        if (dh == 0) wsc[dr] = __half2float(__ushort_as_half(r.dq));
        xq[qtr * 2 + 0][tok] = r.xw0, xq[qtr * 2 + 1][tok] = r.xw1;
        if (qtr == 0) xsc[tok] = r.dx;
        __syncthreads();
        if (ks + 1 < nsteps) q8_dp4a_load(qrow, drow, xr, ks + 1, dh, tok, nk, r);
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            const int rbase = ty * 8 + rg * 4;
            const float4 wsv = *reinterpret_cast<const float4*>(&wsc[rbase]);
            const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
            uint32_t ww[8][4];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint4 v = *reinterpret_cast<const uint4*>(&wq[w][rbase]);
                ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TT; ++i) {
                const int t = tx + i * 16;
                uint32_t xw[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) xw[w] = xq[w][t];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    d0 = __dp4a((int) ww[w][0], (int) xw[w], d0);
                    d1 = __dp4a((int) ww[w][1], (int) xw[w], d1);
                    d2 = __dp4a((int) ww[w][2], (int) xw[w], d2);
                    d3 = __dp4a((int) ww[w][3], (int) xw[w], d3);
                }
                const float sx = xsc[t];
                acc[rg * 4 + 0][i] = fmaf(ws[0] * sx, (float) d0, acc[rg * 4 + 0][i]);
                acc[rg * 4 + 1][i] = fmaf(ws[1] * sx, (float) d1, acc[rg * 4 + 1][i]);
                acc[rg * 4 + 2][i] = fmaf(ws[2] * sx, (float) d2, acc[rg * 4 + 2][i]);
                acc[rg * 4 + 3][i] = fmaf(ws[3] * sx, (float) d3, acc[rg * 4 + 3][i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int t = tx + i * 16;
        if (t >= nk) continue;
        float* yr = y + (size_t) (row0 + t) * ldy + r0 + ty * 8;
#pragma unroll
        for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
    }
}

template <int TN, int RT>
__device__ __forceinline__ void q8_dp4a_tile_s(const int8_t* __restrict__ qrow, const unsigned short* __restrict__ drow, int nsteps,
                                               uint32_t (*wq)[F4M], float* wsc, uint32_t (*xq)[XQS], float* xsc,
                                               const float* __restrict__ x, int ldx, int row0, int nk, float* y, int ldy, int r0) {
    static_assert(F4M / RT * TN == 256, "a thread a row group and token");
    const int tid = threadIdx.x, dr = tid & (F4M - 1), dh = tid >> 7;
    const int tok = tid >> 2, qtr = tid & 3;
    const int ty = tid / TN, tx = tid % TN;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + qtr * 8 : nullptr;
    Q8Dp4aPrefetch r;
    q8_dp4a_load(qrow, drow, xr, 0, dh, tok, nk, r);
    float acc[RT];
#pragma unroll
    for (int a = 0; a < RT; ++a) acc[a] = 0.f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
        wq[dh * 4 + 0][dr] = (uint32_t) r.q.x, wq[dh * 4 + 1][dr] = (uint32_t) r.q.y;
        wq[dh * 4 + 2][dr] = (uint32_t) r.q.z, wq[dh * 4 + 3][dr] = (uint32_t) r.q.w;
        if (dh == 0) wsc[dr] = __half2float(__ushort_as_half(r.dq));
        xq[qtr * 2 + 0][tok] = r.xw0, xq[qtr * 2 + 1][tok] = r.xw1;
        if (qtr == 0) xsc[tok] = r.dx;
        __syncthreads();
        if (ks + 1 < nsteps) q8_dp4a_load(qrow, drow, xr, ks + 1, dh, tok, nk, r);
        const int rbase = ty * RT;
        float ws[RT];
        if constexpr (RT == 4) {
            const float4 v = *reinterpret_cast<const float4*>(&wsc[rbase]);
            ws[0] = v.x, ws[1] = v.y, ws[2] = v.z, ws[3] = v.w;
        } else {
            const float2 v = *reinterpret_cast<const float2*>(&wsc[rbase]);
            ws[0] = v.x, ws[1] = v.y;
        }
        uint32_t ww[8][RT];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if constexpr (RT == 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(&wq[w][rbase]);
                ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(&wq[w][rbase]);
                ww[w][0] = v.x, ww[w][1] = v.y;
            }
        }
        uint32_t xw[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) xw[w] = xq[w][tx];
        int d[RT];
#pragma unroll
        for (int a = 0; a < RT; ++a) d[a] = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w)
#pragma unroll
            for (int a = 0; a < RT; ++a) d[a] = __dp4a((int) ww[w][a], (int) xw[w], d[a]);
        const float sx = xsc[tx];
#pragma unroll
        for (int a = 0; a < RT; ++a) acc[a] = fmaf(ws[a] * sx, (float) d[a], acc[a]);
    }
    if (tx < nk) {
        float* yr = y + (size_t) (row0 + tx) * ldy + r0 + ty * RT;
#pragma unroll
        for (int a = 0; a < RT; ++a) yr[a] = acc[a];
    }
}

__global__ void __launch_bounds__(256) k_q8_gemm5_dp4a(const int8_t* __restrict__ Q, const __half* __restrict__ D, size_t qstride,
                                                       size_t dstride, int cols, const FTile* tiles, const float* x, int ldx, float* y,
                                                       int ldy, int small = 1, const uint8_t* const* ET = nullptr) {
    __shared__ __align__(16) uint32_t wq[8][F4M];
    __shared__ __align__(16) float wsc[F4M];
    __shared__ __align__(16) uint32_t xq[8][XQS];
    __shared__ __align__(16) float xsc[64];
    const FTile t = tiles[blockIdx.y];
    const int r0 = blockIdx.x * F4M, dr = threadIdx.x & (F4M - 1), nsteps = cols / F4K;
    const int8_t* qrow = (ET ? (const int8_t*) ET[t.e] : Q + (size_t) t.e * qstride) + (size_t) (r0 + dr) * cols;
    const unsigned short* drow = (ET ? (const unsigned short*) (ET[t.e] + qstride) : (const unsigned short*) D + (size_t) t.e * dstride) +
                                 (size_t) (r0 + dr) * (cols / 32);
    if (t.nk > 32) q8_dp4a_tile<64>(qrow, drow, nsteps, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 16) q8_dp4a_tile<32>(qrow, drow, nsteps, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 8 || !small) q8_dp4a_tile<16>(qrow, drow, nsteps, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 4) q8_dp4a_tile_s<8, 4>(qrow, drow, nsteps, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else q8_dp4a_tile_s<4, 2>(qrow, drow, nsteps, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
}

// NVFP4 prefetch: decode one 16-value sub-block of E2M1 codes to four int8 words (2 * code; weight scale = ue4m3 / 2)
struct Fp4Dp4aPrefetch {
    uint32_t w[4];
    float ws;
    float4 v0, v1;
    uint32_t xw0, xw1;
    float dx;
};
__device__ __forceinline__ void fp4_dp4a_load(const uint8_t* pcodes, const uint8_t* pscales, const int8_t* ti, const float* xr,
                                              int ks, int dh, int tok, int nk, Fp4Dp4aPrefetch& r) {
    const int sb = (ks & 1) * 2 + dh;
    const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(pcodes + (size_t) (ks >> 1) * 32 + sb * 8));
    const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(pcodes + (size_t) (ks >> 1) * 32 + sb * 8 + 4));
    const uint8_t rd = __ldg(pscales + (size_t) (ks >> 1) * 4 + sb);
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (q0 >> (8 * j)) & 255u, b1 = (q1 >> (8 * j)) & 255u;
        w0 |= ((uint32_t) (uint8_t) ti[b0 & 15]) << (8 * j);
        w1 |= ((uint32_t) (uint8_t) ti[b1 & 15]) << (8 * j);
        w2 |= ((uint32_t) (uint8_t) ti[b0 >> 4]) << (8 * j);
        w3 |= ((uint32_t) (uint8_t) ti[b1 >> 4]) << (8 * j);
    }
    r.w[0] = w0, r.w[1] = w1, r.w[2] = w2, r.w[3] = w3;
    r.ws = ue4m3(rd) * 0.5f;
    r.v0 = r.v1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (xr) {
        r.v0 = __ldg(reinterpret_cast<const float4*>(xr + ks * F4K));
        r.v1 = __ldg(reinterpret_cast<const float4*>(xr + ks * F4K + 4));
    }
    ink2_dp4a_quant8(r.v0, r.v1, r.xw0, r.xw1, r.dx);
    if (tok >= nk) r.xw0 = r.xw1 = 0u, r.dx = 0.f;
}

template <int TN>
__device__ __forceinline__ void fp4_dp4a_tile(const uint8_t* __restrict__ pcodes, const uint8_t* __restrict__ pscales, int nsteps,
                                              const int8_t* __restrict__ ti, uint32_t (*wq)[F4M], float (*wsc)[F4M],
                                              uint32_t (*xq)[XQS], float* xsc, const float* __restrict__ x, int ldx, int row0, int nk,
                                              float* y, int ldy, int r0) {
    constexpr int TT = TN / 16;
    const int tid = threadIdx.x, dr = tid & (F4M - 1), dh = tid >> 7;
    const int tok = tid >> 2, qtr = tid & 3;
    const int ty = tid >> 4, tx = tid & 15;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + qtr * 8 : nullptr;
    Fp4Dp4aPrefetch r;
    fp4_dp4a_load(pcodes, pscales, ti, xr, 0, dh, tok, nk, r);
    float acc[8][TT];
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int i = 0; i < TT; ++i) acc[a][i] = 0.f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) wq[dh * 4 + w][dr] = r.w[w];
        wsc[dh][dr] = r.ws;
        xq[qtr * 2 + 0][tok] = r.xw0, xq[qtr * 2 + 1][tok] = r.xw1;
        if (qtr == 0) xsc[tok] = r.dx;
        __syncthreads();
        if (ks + 1 < nsteps) fp4_dp4a_load(pcodes, pscales, ti, xr, ks + 1, dh, tok, nk, r);
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            const int rbase = ty * 8 + rg * 4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4 wsv = *reinterpret_cast<const float4*>(&wsc[h][rbase]);
                const float ws[4] = {wsv.x, wsv.y, wsv.z, wsv.w};
                uint32_t ww[4][4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&wq[h * 4 + w][rbase]);
                    ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
                }
#pragma unroll
                for (int i = 0; i < TT; ++i) {
                    const int t = tx + i * 16;
                    uint32_t xw[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) xw[w] = xq[h * 4 + w][t];
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        d0 = __dp4a((int) ww[w][0], (int) xw[w], d0);
                        d1 = __dp4a((int) ww[w][1], (int) xw[w], d1);
                        d2 = __dp4a((int) ww[w][2], (int) xw[w], d2);
                        d3 = __dp4a((int) ww[w][3], (int) xw[w], d3);
                    }
                    const float sx = xsc[t];
                    acc[rg * 4 + 0][i] = fmaf(ws[0] * sx, (float) d0, acc[rg * 4 + 0][i]);
                    acc[rg * 4 + 1][i] = fmaf(ws[1] * sx, (float) d1, acc[rg * 4 + 1][i]);
                    acc[rg * 4 + 2][i] = fmaf(ws[2] * sx, (float) d2, acc[rg * 4 + 2][i]);
                    acc[rg * 4 + 3][i] = fmaf(ws[3] * sx, (float) d3, acc[rg * 4 + 3][i]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int t = tx + i * 16;
        if (t >= nk) continue;
        float* yr = y + (size_t) (row0 + t) * ldy + r0 + ty * 8;
#pragma unroll
        for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
    }
}

template <int TN, int RT>
__device__ __forceinline__ void fp4_dp4a_tile_s(const uint8_t* __restrict__ pcodes, const uint8_t* __restrict__ pscales, int nsteps,
                                                const int8_t* __restrict__ ti, uint32_t (*wq)[F4M], float (*wsc)[F4M],
                                                uint32_t (*xq)[XQS], float* xsc, const float* __restrict__ x, int ldx, int row0, int nk,
                                                float* y, int ldy, int r0) {
    static_assert(F4M / RT * TN == 256, "a thread a row group and token");
    const int tid = threadIdx.x, dr = tid & (F4M - 1), dh = tid >> 7;
    const int tok = tid >> 2, qtr = tid & 3;
    const int ty = tid / TN, tx = tid % TN;
    const float* xr = tok < nk ? x + (size_t) (row0 + tok) * ldx + qtr * 8 : nullptr;
    Fp4Dp4aPrefetch r;
    fp4_dp4a_load(pcodes, pscales, ti, xr, 0, dh, tok, nk, r);
    float acc[RT];
#pragma unroll
    for (int a = 0; a < RT; ++a) acc[a] = 0.f;
    for (int ks = 0; ks < nsteps; ++ks) {
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) wq[dh * 4 + w][dr] = r.w[w];
        wsc[dh][dr] = r.ws;
        xq[qtr * 2 + 0][tok] = r.xw0, xq[qtr * 2 + 1][tok] = r.xw1;
        if (qtr == 0) xsc[tok] = r.dx;
        __syncthreads();
        if (ks + 1 < nsteps) fp4_dp4a_load(pcodes, pscales, ti, xr, ks + 1, dh, tok, nk, r);
        const int rbase = ty * RT;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float ws[RT];
            if constexpr (RT == 4) {
                const float4 v = *reinterpret_cast<const float4*>(&wsc[h][rbase]);
                ws[0] = v.x, ws[1] = v.y, ws[2] = v.z, ws[3] = v.w;
            } else {
                const float2 v = *reinterpret_cast<const float2*>(&wsc[h][rbase]);
                ws[0] = v.x, ws[1] = v.y;
            }
            uint32_t ww[4][RT];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if constexpr (RT == 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&wq[h * 4 + w][rbase]);
                    ww[w][0] = v.x, ww[w][1] = v.y, ww[w][2] = v.z, ww[w][3] = v.w;
                } else {
                    const uint2 v = *reinterpret_cast<const uint2*>(&wq[h * 4 + w][rbase]);
                    ww[w][0] = v.x, ww[w][1] = v.y;
                }
            }
            uint32_t xw[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) xw[w] = xq[h * 4 + w][tx];
            int d[RT];
#pragma unroll
            for (int a = 0; a < RT; ++a) d[a] = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w)
#pragma unroll
                for (int a = 0; a < RT; ++a) d[a] = __dp4a((int) ww[w][a], (int) xw[w], d[a]);
            const float sx = xsc[tx];
#pragma unroll
            for (int a = 0; a < RT; ++a) acc[a] = fmaf(ws[a] * sx, (float) d[a], acc[a]);
        }
    }
    if (tx < nk) {
        float* yr = y + (size_t) (row0 + tx) * ldy + r0 + ty * RT;
#pragma unroll
        for (int a = 0; a < RT; ++a) yr[a] = acc[a];
    }
}

__global__ void __launch_bounds__(256) k_fp4_gemm5_dp4a(const uint8_t* __restrict__ W, size_t estride, int rows, int cols,
                                                        const FTile* tiles, const float* x, int ldx, float* y, int ldy,
                                                        int small = 1, const uint8_t* const* ET = nullptr) {
    __shared__ __align__(16) uint32_t wq[8][F4M];
    __shared__ __align__(16) float wsc[2][F4M];
    __shared__ __align__(16) uint32_t xq[8][XQS];
    __shared__ __align__(16) float xsc[64];
    __shared__ int8_t ti[16];
    if (threadIdx.x < 16) ti[threadIdx.x] = c_fp4_i8[threadIdx.x];
    __syncthreads();
    const FTile t = tiles[blockIdx.y];
    const int r0 = blockIdx.x * F4M, dr = threadIdx.x & (F4M - 1);
    const int nblk = cols / 64, nsteps = cols / F4K;
    const uint8_t* EB = ET ? ET[t.e] : W + (size_t) t.e * estride;
    const uint8_t* pcodes = EB + (size_t) (r0 + dr) * nblk * 32;
    const uint8_t* pscales = EB + (size_t) rows * nblk * 32 + (size_t) (r0 + dr) * nblk * 4;
    if (t.nk > 32) fp4_dp4a_tile<64>(pcodes, pscales, nsteps, ti, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 16) fp4_dp4a_tile<32>(pcodes, pscales, nsteps, ti, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 8 || !small) fp4_dp4a_tile<16>(pcodes, pscales, nsteps, ti, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else if (t.nk > 4) fp4_dp4a_tile_s<8, 4>(pcodes, pscales, nsteps, ti, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
    else fp4_dp4a_tile_s<4, 2>(pcodes, pscales, nsteps, ti, wq, wsc, xq, xsc, x, ldx, t.row0, t.nk, y, ldy, r0);
}

inline void ink2_q8_quant_launch(const float* x, int C, int Cpad, int cols, int ldx, int8_t* xq, float* xs, cudaStream_t s) {
    const int nb = cols >> 5;
    const size_t total = (size_t) Cpad * nb;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    k_q8_quant_pf<<<blocks, 256, 0, s>>>(x, Cpad, C, cols, ldx, xq, xs);
}
inline void ink2_dense_dp4a_launch(const int8_t* q, const uint16_t* d, int rows, int cols, const int8_t* xq, const float* xs, int C,
                                   int Cpad, float* out, int ldy, cudaStream_t s) {
    if (cols % 32 || rows <= 0 || C <= 0) return;
    if (C > 128)
        k_q8_dp4a_pf<64, 256, 2><<<dim3((rows + 63) / 64, (Cpad + 255) / 256), 256, 0, s>>>(q, d, rows, cols, xq, xs, C, out, ldy);
    else
        k_q8_dp4a_pf<64, 128, 2><<<dim3((rows + 63) / 64, (Cpad + 127) / 128), 256, 0, s>>>(q, d, rows, cols, xq, xs, C, out, ldy);
}
inline void ink2_launch_q8_gemm5_dp4a(const int8_t* Q, const __half* D, size_t qstride, size_t dstride, int cols, const FTile* tiles,
                                      const float* x, int ldx, float* y, int ldy, int small, const uint8_t* const* ET, dim3 grid,
                                      cudaStream_t s) {
    k_q8_gemm5_dp4a<<<grid, 256, 0, s>>>(Q, D, qstride, dstride, cols, tiles, x, ldx, y, ldy, small, ET);
}
inline void ink2_launch_fp4_gemm5_dp4a(const uint8_t* W, size_t estride, int rows, int cols, const FTile* tiles, const float* x, int ldx,
                                       float* y, int ldy, int small, const uint8_t* const* ET, dim3 grid, cudaStream_t s) {
    k_fp4_gemm5_dp4a<<<grid, 256, 0, s>>>(W, estride, rows, cols, tiles, x, ldx, y, ldy, small, ET);
}
#else
// stubs so the shared dispatch code compiles with INK2_P5000=0; pf_dp4a is false there and they are never reached
inline void ink2_q8_quant_launch(const float*, int, int, int, int, int8_t*, float*, cudaStream_t) {}
inline void ink2_dense_dp4a_launch(const int8_t*, const uint16_t*, int, int, const int8_t*, const float*, int, int, float*, int, cudaStream_t) {}
inline void ink2_launch_q8_gemm5_dp4a(const int8_t*, const __half*, size_t, size_t, int, const FTile*, const float*, int, float*, int, int,
                                      const uint8_t* const*, dim3, cudaStream_t) {}
inline void ink2_launch_fp4_gemm5_dp4a(const uint8_t*, size_t, int, int, const FTile*, const float*, int, float*, int, int,
                                       const uint8_t* const*, dim3, cudaStream_t) {}
#endif

constexpr int F4N2 = 128;   // p3e: 128 tokens a tile, 8 rows x 8 tokens a thread
template <bool PLANAR>
__global__ void __launch_bounds__(256) k_fp4_gemm2(const uint8_t* __restrict__ W, size_t estride, int rows, int cols, const int* offs,
                                                  const float* x, int ldx, float* y, int ldy) {
    __shared__ __align__(16) float ws[F4K][F4M];
    __shared__ __align__(16) float xs[F4K][F4N2];
    __shared__ float tab[16];
    const int e = blockIdx.y, o0 = offs[e], ne = offs[e + 1] - o0;
    if (ne == 0) return;
    if (threadIdx.x < 16) tab[threadIdx.x] = c_fp4[threadIdx.x];
    const int r0 = blockIdx.x * F4M, ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    const int dr = threadIdx.x & (F4M - 1), dh = threadIdx.x >> 7;
    const int tok = threadIdx.x >> 1, seg = (threadIdx.x & 1) * 16;   // 128 tokens, 16 inputs each
    const int nblk = cols / 64, rb = nblk * 36, nsteps = cols / F4K;
    const uint8_t* rowp = W + (size_t) e * estride + (size_t) (r0 + dr) * rb;   // interleaved rows
    const uint8_t* pcodes = W + (size_t) e * estride + (size_t) (r0 + dr) * nblk * 32;   // p4d: planar (codes, then scales)
    const uint8_t* pscales = W + (size_t) e * estride + (size_t) rows * nblk * 32 + (size_t) (r0 + dr) * nblk * 4;
    for (int t0 = 0; t0 < ne; t0 += F4N2) {
        const int nk = min(F4N2, ne - t0);
        const float* xr = tok < nk ? x + (size_t) (o0 + t0 + tok) * ldx + seg : nullptr;
        uint8_t rd;
        uint32_t q0, q1;
        float4 v0, v1, v2, v3;
        auto load = [&](int ks) {   // step ks: block ks / 2, sub-block (ks & 1) * 2 + dh
            const int sb = (ks & 1) * 2 + dh;
            if (PLANAR) {
                const uint8_t* c = pcodes + (size_t) (ks >> 1) * 32 + sb * 8;
                rd = __ldg(pscales + (size_t) (ks >> 1) * 4 + sb);
                q0 = __ldg((const uint32_t*) c);
                q1 = __ldg((const uint32_t*) (c + 4));
            } else {
                const uint8_t* blk = rowp + (size_t) (ks >> 1) * 36;
                rd = __ldg(blk + sb);
                q0 = __ldg((const uint32_t*) (blk + 4 + sb * 8));
                q1 = __ldg((const uint32_t*) (blk + 8 + sb * 8));
            }
            v0 = v1 = v2 = v3 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (xr) {
                v0 = __ldg((const float4*) (xr + ks * F4K));
                v1 = __ldg((const float4*) (xr + ks * F4K + 4));
                v2 = __ldg((const float4*) (xr + ks * F4K + 8));
                v3 = __ldg((const float4*) (xr + ks * F4K + 12));
            }
        };
        load(0);
        float acc[8][8];
#pragma unroll
        for (int a = 0; a < 8; ++a)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[a][k] = 0.0f;
        for (int ks = 0; ks < nsteps; ++ks) {
            __syncthreads();
            {
                const float d = ue4m3(rd);
                const int k = dh * 16;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = (q0 >> (8 * j)) & 0xFFu, b1 = (q1 >> (8 * j)) & 0xFFu;
                    ws[k + j][dr] = tab[b0 & 15] * d;
                    ws[k + 4 + j][dr] = tab[b1 & 15] * d;
                    ws[k + 8 + j][dr] = tab[b0 >> 4] * d;
                    ws[k + 12 + j][dr] = tab[b1 >> 4] * d;
                }
                xs[seg + 0][tok] = v0.x; xs[seg + 1][tok] = v0.y; xs[seg + 2][tok] = v0.z; xs[seg + 3][tok] = v0.w;
                xs[seg + 4][tok] = v1.x; xs[seg + 5][tok] = v1.y; xs[seg + 6][tok] = v1.z; xs[seg + 7][tok] = v1.w;
                xs[seg + 8][tok] = v2.x; xs[seg + 9][tok] = v2.y; xs[seg + 10][tok] = v2.z; xs[seg + 11][tok] = v2.w;
                xs[seg + 12][tok] = v3.x; xs[seg + 13][tok] = v3.y; xs[seg + 14][tok] = v3.z; xs[seg + 15][tok] = v3.w;
            }
            __syncthreads();
            if (ks + 1 < nsteps) load(ks + 1);
#pragma unroll 8
            for (int k = 0; k < F4K; ++k) {
                const float4 w0 = *(const float4*) &ws[k][ty * 8], w1 = *(const float4*) &ws[k][ty * 8 + 4];
                const float4 xa = *(const float4*) &xs[k][tx * 8], xb = *(const float4*) &xs[k][tx * 8 + 4];
                const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, xx[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int a = 0; a < 8; ++a)
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) acc[a][kk] += w[a] * xx[kk];
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tk = tx * 8 + i;
            if (tk >= nk) continue;
            float* yr = y + (size_t) (o0 + t0 + tk) * ldy + r0 + ty * 8;
#pragma unroll
            for (int a = 0; a < 8; ++a) yr[a] = acc[a][i];
        }
        __syncthreads();
    }
}

}  // namespace ink2
