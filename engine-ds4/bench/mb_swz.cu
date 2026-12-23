// mb_swz.cu (22 Dec 2026): a chunk's dense products once more. k_gemm_half's inner loop reads 12 words of shared memory for 32 FP16-pair
// products; an SM's 16 load / store units then allow two thirds of its peak. Here a sum's pair is two rows (not two columns), x is
// used half by half (HFMA2's .H0_H0 / .H1_H1): 16 words for 64 products. L2 1: the sums of 256 columns are added in f16 pairs too.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_swz bench/mb_swz.cu -lcublas && ./mb_swz [T=4096] [ROWS=4096] [COLS=4096]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
__device__ __forceinline__ __half2 lo2(__half2 a) { return __half2half2(__low2half(a)); }
__device__ __forceinline__ __half2 hi2(__half2 a) { return __half2half2(__high2half(a)); }

// TP tokens (8 a warp) x 256 rows (8 a lane); a thread decodes 2 rows x 32 / (NT / 128) columns a step
template <int NT, int L2, int ABL>
__global__ void __launch_bounds__(NT) k_swz(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int ncols, const __half* __restrict__ X, const float* __restrict__ xs,
                                            int T, float* __restrict__ Y, int ldy) {
    constexpr int TP = NT / 4, RP = 128, HT = 256 / NT;   // HT: halves of a step's 32 columns a thread decodes
    __shared__ __align__(16) uint32_t ws[32][RP + 4];
    __shared__ __align__(16) uint32_t xw[16][TP + 4];
    const int tt = blockIdx.x * TP, tid = threadIdx.x, rp = tid & 127, xp = tid >> 2, xk = tid & 3, pg = tid >> 5, rc = (tid & 31) * 4, ns = ncols >> 5;
    const int row = blockIdx.y * 256 + 2 * rp;
    const uint4* xr = tt + xp < T ? (const uint4*) (X + (size_t) (tt + xp) * ncols) + xk : nullptr;
    const uint4 *p0 = (const uint4*) (Q + (size_t) row * ncols), *p1 = (const uint4*) (Q + (size_t) (row + 1) * ncols);
    const uint16_t *s0 = S + (size_t) row * ns, *s1 = s0 + ns;
    const __half2 off = as_h2(0xe480e480u);
    uint4 q0[HT], q1[HT], x = make_uint4(0, 0, 0, 0);
    float d0 = 0, d1 = 0;
    __half2 acc[8][4], up[8][4];
    float sum[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = as_h2(0u);
            if (L2) up[i][j] = as_h2(0u); else sum[i][2 * j] = sum[i][2 * j + 1] = 0.f;
        }
    const bool act = tt + pg * 8 < T;
    auto fetch = [&](int s) {
        if ((ABL & 1) && s) return;
#pragma unroll
        for (int v = 0; v < HT; ++v) q0[v] = __ldg(p0 + 2 * s + (tid >> 7) + v), q1[v] = __ldg(p1 + 2 * s + (tid >> 7) + v);
        d0 = h16(s0 + s), d1 = h16(s1 + s);
        if (xr) x = __ldg(xr + 4 * s);
    };
    auto store = [&](int s) {
        if ((ABL & 1) && s) return;
        const __half2 e = __floats2half2_rn(d0 * GSC, d1 * GSC);
#pragma unroll
        for (int v = 0; v < HT; ++v) {
            const int h = (tid >> 7) + v;
            const uint32_t a[4] = {q0[v].x, q0[v].y, q0[v].z, q0[v].w}, b[4] = {q1[v].x, q1[v].y, q1[v].z, q1[v].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t t0 = (a[j] & 0x00ff00ffu) ^ 0x64806480u, u0 = (b[j] & 0x00ff00ffu) ^ 0x64806480u;
                const uint32_t t1 = ((a[j] >> 8) & 0x00ff00ffu) ^ 0x64806480u, u1 = ((b[j] >> 8) & 0x00ff00ffu) ^ 0x64806480u;
                uint32_t* o = &ws[16 * h + 4 * j][rp];
                o[0] = as_u32(__hmul2(__hadd2(as_h2((t0 & 0xffffu) | (u0 << 16)), off), e)), o[RP + 4] = as_u32(__hmul2(__hadd2(as_h2((t0 >> 16) | (u0 & 0xffff0000u)), off), e));
                o[2 * (RP + 4)] = as_u32(__hmul2(__hadd2(as_h2((t1 & 0xffffu) | (u1 << 16)), off), e));
                o[3 * (RP + 4)] = as_u32(__hmul2(__hadd2(as_h2((t1 >> 16) | (u1 & 0xffff0000u)), off), e));
            }
        }
        uint32_t* o = &xw[4 * xk][xp];
        o[0] = x.x, o[TP + 4] = x.y, o[2 * (TP + 4)] = x.z, o[3 * (TP + 4)] = x.w;
    };
    fetch(0);
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        store(s);
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        if (!act) continue;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 a0 = *(const uint4*) &xw[kk][pg * 8], a1 = *(const uint4*) &xw[kk][pg * 8 + 4];
            const uint4 v0 = *(const uint4*) &ws[2 * kk][rc], v1 = *(const uint4*) &ws[2 * kk + 1][rc];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b[4] = {v0.x, v0.y, v0.z, v0.w}, c[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(lo2(as_h2(a[i])), as_h2(b[j]), acc[i][j]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __hfma2(hi2(as_h2(a[i])), as_h2(c[j]), acc[i][j]);
        }
        if ((s & 7) == 7)
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (L2) up[i][j] = __hadd2(up[i][j], acc[i][j]);
                    else {
                        const float2 f = __half22float2(acc[i][j]);
                        sum[i][2 * j] += f.x, sum[i][2 * j + 1] += f.y;
                    }
                    acc[i][j] = as_h2(0u);
                }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = tt + pg * 8 + i;
        if (t >= T) break;
        const float f = xs[t] * (1.f / GSC);
        float4* o = (float4*) (Y + (size_t) t * ldy + blockIdx.y * 256 + 2 * rc);
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (L2) {
                const float2 w = __half22float2(up[i][j]);
                v[2 * j] = w.x * f, v[2 * j + 1] = w.y * f;
            } else v[2 * j] = sum[i][2 * j] * f, v[2 * j + 1] = sum[i][2 * j + 1] * f;
        }
        o[0] = make_float4(v[0], v[1], v[2], v[3]), o[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 4096, R = argc > 2 ? atoi(argv[2]) : 4096, C = argc > 3 ? atoi(argv[3]) : 4096;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    std::vector<int8_t> q((size_t) R * C);
    std::vector<uint16_t> s((size_t) R * C / 32);
    std::vector<float> x((size_t) T * C);
    for (auto& v : q) v = (int8_t) std::max(-127.f, std::min(127.f, nd(rng) * 45.f));
    for (auto& v : s) v = 0x1400 + (rng() & 1023);   // ~0.001 .. 0.002
    for (auto& v : x) v = nd(rng);
    int8_t* dq;
    uint16_t* ds;
    float *dx, *dy, *xs, *dw;
    __half* xh;
    CK(cudaMalloc(&dq, q.size())), CK(cudaMalloc(&ds, s.size() * 2)), CK(cudaMalloc(&dx, x.size() * 4)), CK(cudaMalloc(&dy, (size_t) T * R * 4)), CK(cudaMalloc(&xs, T * 4));
    CK(cudaMalloc(&xh, x.size() * 2)), CK(cudaMalloc(&dw, 4));
    CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice)), CK(cudaMemcpy(ds, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    k_rows_half<1><<<T, 256>>>(dx, C, C, xh, xs);
    CK(cudaDeviceSynchronize());
    // the true products of a few tokens
    const int NC = 6;
    std::vector<double> want((size_t) NC * R);
    for (int t = 0; t < NC; ++t)
        for (int r = 0; r < R; ++r) {
            double a = 0;
            for (int c = 0; c < C; ++c) {
                const uint16_t h = s[((size_t) r * C + c) / 32];
                a += (double) q[(size_t) r * C + c] * std::ldexp((double) ((h & 1023) | 1024), (h >> 10) - 25) * x[(size_t) t * 677 % T * C + c];
            }
            want[(size_t) t * R + r] = a;
        }
    std::vector<float> y((size_t) T * R);
    const double fl = 2.0 * T * R * C;
    auto go = [&](const char* n, auto f) {
        CK(cudaMemset(dy, 0, y.size() * 4));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)), CK(cudaEventCreate(&b));
        float best = 1e9f;
        for (int k = 0; k < 4; ++k) {
            CK(cudaEventRecord(a)), f(), CK(cudaEventRecord(b)), CK(cudaEventSynchronize(b)), CK(cudaGetLastError());
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b)), best = std::min(best, ms);
        }
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        double d = 0, w2 = 0;
        for (int t = 0; t < NC; ++t)
            for (int r = 0; r < R; ++r) {
                const double e = y[(size_t) t * 677 % T * R + r] - want[(size_t) t * R + r];
                d += e * e, w2 += want[(size_t) t * R + r] * want[(size_t) t * R + r];
            }
        printf("%-52s %8.3f ms  %5.2f TFLOPS  error %.1e\n", n, best, fl / best / 1e9, std::sqrt(d / w2));
    };
    printf("%d tokens x %d rows x %d columns\n", T, R, C);
    go("k_gemm_half (64 x 128, 8 x 4 a lane)", [&] { k_gemm_half<<<dim3((T + 63) / 64, R / 128), 256>>>(dq, ds, C, R, xh, xs, T, dy, R, 0); });
    go("rows in pairs, 8 x 8 a lane, 256 threads, f32 sums", [&] { k_swz<256, 0, 0><<<dim3((T + 63) / 64, R / 256), 256>>>(dq, ds, C, xh, xs, T, dy, R); });
    go("rows in pairs, 8 x 8 a lane, 256 threads, f16 sums", [&] { k_swz<256, 1, 0><<<dim3((T + 63) / 64, R / 256), 256>>>(dq, ds, C, xh, xs, T, dy, R); });
    go("  the same without loads and decode", [&] { k_swz<256, 1, 1><<<dim3((T + 63) / 64, R / 256), 256>>>(dq, ds, C, xh, xs, T, dy, R); });
    go("rows in pairs, 128 threads, f32 sums", [&] { k_swz<128, 0, 0><<<dim3((T + 31) / 32, R / 256), 128>>>(dq, ds, C, xh, xs, T, dy, R); });
    go("rows in pairs, 128 threads, f16 sums", [&] { k_swz<128, 1, 0><<<dim3((T + 31) / 32, R / 256), 128>>>(dq, ds, C, xh, xs, T, dy, R); });
}
