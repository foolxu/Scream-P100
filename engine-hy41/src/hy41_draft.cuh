// hy41_draft.cuh (24 Dec 2026): the small kernels of the drafter (DFly 2.1, in the model's own weights): five dense layers over a block of the
// last token and mask tokens, which read the target's latent rows of layers 25, 29, .. 41, then a correction of the logits slot by slot
#pragma once
#include "hy41_kern.cuh"
#include "hy41_mw.cuh"
#include "hy41_pf.cuh"

constexpr int DL = 5, DK = 7, DFFC = 9216 / NC, LCF = 3072, LCR = 128, DMASK = 120009;   // layers, drafts at most, a card's hidden units, the correction's sizes
// [h / rms * wh | E(tok) / rms * we] or, with efirst, the two the other way round. Grid (2) x 1024; the embeddings (bf16) in mapped memory
__global__ void __launch_bounds__(1024) k_d_cat(const float* h, const float* wh, const uint16_t* emb, const int* tok, const float* we, int efirst, float* out) {
    __shared__ float red[32];
    const bool e = blockIdx.x == 1;
    const uint16_t* r = e ? emb + (size_t) *tok * N : nullptr;
    float v[3], ss = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = e ? bf2f(r[threadIdx.x + 1024 * j]) : h[threadIdx.x + 1024 * j], ss += v[j] * v[j];
    const float k = rsqrtf(block_sum(ss, red) / N + EPS);
    float* o = out + (e == (efirst != 0) ? 0 : N);
    const float* w = e ? we : wh;
#pragma unroll
    for (int j = 0; j < 3; ++j) o[threadIdx.x + 1024 * j] = v[j] * k * w[threadIdx.x + 1024 * j];
}
// the block's rows: slot 0 the last token's embedding, the others the mask's; the first three get the fused vector through their gates. Grid (T)
__global__ void k_d_block(const uint16_t* emb, const int* tok, const float* fused, const float* gates, float* x) {
    const uint16_t* r = emb + (size_t) (blockIdx.x ? DMASK : *tok) * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) x[(size_t) blockIdx.x * N + i] = bf2f(r[i]) + (blockIdx.x < 3 ? gates[blockIdx.x * N + i] * fused[i] : 0.f);
}
__global__ void __launch_bounds__(1024) k_d_norm(const float* x, const float* w, float* o) {   // rows / rms * w. Grid (T)
    __shared__ float red[32];
    x += (size_t) blockIdx.x * N, o += (size_t) blockIdx.x * N;
    float v[3], ss = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = x[threadIdx.x + 1024 * j], ss += v[j] * v[j];
    const float k = rsqrtf(block_sum(ss, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < 3; ++j) o[threadIdx.x + 1024 * j] = v[j] * k * w[threadIdx.x + 1024 * j];
}
// x += both cards' part, with w after a norm. Grid (T)
__global__ void __launch_bounds__(1024) k_d_join(const float* part, Xch X, unsigned k, int c, const float* w, float* x) {
    __shared__ float red[32];
    const int t = blockIdx.x, th = threadIdx.x;
    const size_t at = (size_t) (k % XR) * XS + (size_t) t * N;
    float v[3], ss = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = part[(size_t) t * N + th + 1024 * j], X.send[at + th + 1024 * j] = ((unsigned long long) k << 32) | __float_as_uint(v[j]);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float o = x_wait(X.recv + at, th + 1024 * j, k);
        v[j] = c ? o + v[j] : v[j] + o, ss += v[j] * v[j];
    }
    const float s = w ? rsqrtf(block_sum(ss, red) / N + EPS) : 1.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) x[(size_t) t * N + th + 1024 * j] += v[j] * s * (w ? w[th + 1024 * j] : 1.f);
}
// The correction's matrices stay as the checkpoint has them: int4 (eight columns a word), a scale a row and 128 columns.
// h = silu(gate . x) (up . x) of its 3072 hidden units, x of 2 N; a warp takes two of them. Grid (LCF / 16)
__global__ void __launch_bounds__(256) k_d_gu(const uint32_t* wg, const uint16_t* sg, const uint32_t* wu, const uint16_t* su, const float* x, float* h) {
    constexpr int SEG = 2 * N / 1024;
    __shared__ uint4 xs[SEG][4][32];   // eight columns each, as word_dot has them
    const int tid = threadIdx.x, lane = tid & 31, c0 = blockIdx.x * 16 + (tid >> 5) * 2;
#pragma unroll
    for (int j = 0; j < SEG / 2; ++j) {
        const int i = tid + 256 * j, m = i & 127;
        const float4 a = __ldg((const float4*) x + 2 * i), b = __ldg((const float4*) x + 2 * i + 1);
        xs[i >> 7][m & 3][m >> 2] = make_uint4(h2_of(a.x, b.x), h2_of(a.y, b.y), h2_of(a.z, b.z), h2_of(a.w, b.w));
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int s = 0; s < SEG; ++s) {
        const uint4 v[4] = {xs[s][0][lane], xs[s][1][lane], xs[s][2][lane], xs[s][3][lane]};
        uint4 q[4];
        float k[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const size_t row = c0 + (r & 1);
            q[r] = __ldg((const uint4*) ((r < 2 ? wg : wu) + row * (2 * N / 8)) + 32 * s + lane);
            k[r] = bf2f(__ldg((r < 2 ? sg : su) + row * (2 * N / 128) + 8 * s + (lane >> 2)));
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#if HY41_P5000
            const float d = word_dot_f(q[r].w, v[3], word_dot_f(q[r].z, v[2], word_dot_f(q[r].y, v[1], word_dot_f(q[r].x, v[0], 0.f))));
            acc[r] = fmaf(d, k[r], acc[r]);
#else
            const float2 f = __half22float2(word_dot(q[r].w, v[3], word_dot(q[r].z, v[2], word_dot(q[r].y, v[1], word_dot(q[r].x, v[0], __half2(), true), false), false), false));
            acc[r] = fmaf(f.x + f.y, k[r], acc[r]);
#endif
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (lane < 2) { const float g = lane ? acc[1] : acc[0], u = lane ? acc[3] : acc[2]; h[c0 + lane] = g * sigm(g) * u; }
}
// y += the correction of a card's half of the vocabulary from its 128 numbers: a warp takes 32 rows, a lane 32 columns of 4. Grid (rows / 256)
__global__ void __launch_bounds__(256) k_d_out(const uint32_t* w, const uint16_t* sc, const float* x, int rows, float* y) {
    __shared__ uint4 xs[LCR / 8];
    const int tid = threadIdx.x, lane = tid & 31, part = lane & 3;
    if (tid < LCR / 8) {
        const float4 a = ((const float4*) x)[2 * tid], b = ((const float4*) x)[2 * tid + 1];
        xs[tid] = make_uint4(h2_of(a.x, b.x), h2_of(a.y, b.y), h2_of(a.z, b.z), h2_of(a.w, b.w));
    }
    __syncthreads();
    const uint4 v[4] = {xs[4 * part], xs[4 * part + 1], xs[4 * part + 2], xs[4 * part + 3]};
    const int r0 = blockIdx.x * 256 + (tid >> 5) * 32 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = r0 + 8 * j;
        if (r >= rows) break;
        const uint4 q = __ldg((const uint4*) w + (size_t) r * 4 + part);
#if HY41_P5000
        float a = word_dot_f(q.w, v[3], word_dot_f(q.z, v[2], word_dot_f(q.y, v[1], word_dot_f(q.x, v[0], 0.f))));
#else
        const float2 f = __half22float2(word_dot(q.w, v[3], word_dot(q.z, v[2], word_dot(q.y, v[1], word_dot(q.x, v[0], __half2(), true), false), false), false));
        float a = f.x + f.y;
#endif
        a += __shfl_xor_sync(0xffffffffu, a, 1), a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (part == 0) y[r] += a * bf2f(__ldg(sc + r));
    }
}
// the correction's 128 numbers * the slot's scale; how sure the slot is (a logit) into mapped memory. One block of 1024
__global__ void __launch_bounds__(1024) k_d_low(float* low, float scale, const float* h, const float* cw, float cb, float* conf) {
    __shared__ float red[32];
    float s = 0;
    for (int i = threadIdx.x; i < N; i += 1024) s += h[i] * cw[i];
    if (threadIdx.x < LCR) low[threadIdx.x] *= scale, s += low[threadIdx.x] * cw[N + threadIdx.x];
    s = block_sum(s, red);
    if (threadIdx.x == 0) *conf = s + cb;
}
// the best token of both halves of the vocabulary: here for the next slot, in mapped memory for the host. One block of 1024
__global__ void __launch_bounds__(1024) k_d_pick(const float* l, Xch X, unsigned k, int c, int* tok, int* out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -INFINITY;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < NVC; i += 1024)
        if (l[i] > best) best = l[i], id = i;
    for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ob > best || (ob == best && oi < id)) best = ob, id = oi;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = best, bi[threadIdx.x >> 5] = id;
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 0; w < 32; ++w)
        if (bv[w] > best || (bv[w] == best && bi[w] < id)) best = bv[w], id = bi[w];
    const size_t at = (size_t) (k % XR) * XS;
    X.send[at] = ((unsigned long long) k << 32) | __float_as_uint(best), X.send[at + 1] = ((unsigned long long) k << 32) | (unsigned) id;
    const float ov = x_wait(X.recv + at, 0, k);
    const int oi = (int) __float_as_uint(x_wait(X.recv + at, 1, k));
    const bool mine = c ? best > ov : best >= ov;
    *tok = *out = mine ? id + c * NVC : oi + (1 - c) * NVC;
}
__global__ void k_d_pos(int* pos, int p, int T) { if ((int) threadIdx.x < T) pos[threadIdx.x] = p + threadIdx.x; }
