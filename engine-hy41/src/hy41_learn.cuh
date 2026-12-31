// hy41_learn.cuh (31 Dec 2026): what a better guess at a layer's picks is learned from (HY41_LEARN=1, `learn FILE` in the tests' shell, bench/learn.py): while a text is read in chunks, the
// sums x x^T and x y^T over its tokens, x: the streams as the layer's router would read them (0) before the experts of the layer before, (1) before the layer's own attention;
// y: the router's logits when its turn has come. A guess only says what is copied ahead, so a learned one changes no result
#pragma once
#include "hy41_kern.cuh"
// out[tile][i][j] += the sum over t < n of x[t][i] y[t][j], tiles of 128 x 128; tri: only those with j <= i (tile i (i + 1) / 2 + j), else nj tiles a row
__global__ void __launch_bounds__(128) k_xty(const float* x, int ldx, const float* y, int ldy, int nj, int n, bool tri, float* out) {
    __shared__ float4 sx[32][32], sy[32][32];
    int i = 0, j = blockIdx.x;
    if (tri) while (j > i) j -= ++i;
    else i = j / nj, j %= nj;
    const int th = threadIdx.x, gi = th & 15, gj = th >> 4;
    float a[8][16];
#pragma unroll
    for (int p = 0; p < 8; ++p)
#pragma unroll
        for (int q = 0; q < 16; ++q) a[p][q] = 0.f;
#pragma unroll 1
    for (int t0 = 0; t0 < n; t0 += 32) {
        const float4 no = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = th + 128 * k, t = e >> 5, c = e & 31;
            sx[t][c] = t0 + t < n ? __ldg((const float4*) (x + (size_t) (t0 + t) * ldx + 128 * i) + c) : no;
            sy[t][c] = t0 + t < n ? __ldg((const float4*) (y + (size_t) (t0 + t) * ldy + 128 * j) + c) : no;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < 32; ++t) {
            float u[8], v[16];
#pragma unroll
            for (int k = 0; k < 2; ++k) { const float4 f = sx[t][2 * gi + k]; u[4 * k] = f.x, u[4 * k + 1] = f.y, u[4 * k + 2] = f.z, u[4 * k + 3] = f.w; }
#pragma unroll
            for (int k = 0; k < 4; ++k) { const float4 f = sy[t][4 * gj + k]; v[4 * k] = f.x, v[4 * k + 1] = f.y, v[4 * k + 2] = f.z, v[4 * k + 3] = f.w; }
#pragma unroll
            for (int p = 0; p < 8; ++p)
#pragma unroll
                for (int q = 0; q < 16; ++q) a[p][q] = fmaf(u[p], v[q], a[p][q]);
        }
        __syncthreads();
    }
    float* o = out + (size_t) blockIdx.x * 16384 + gi * 8 * 128 + gj * 16;
#pragma unroll
    for (int p = 0; p < 8; ++p)
#pragma unroll
        for (int q = 0; q < 16; ++q) o[p * 128 + q] += a[p][q];
}
