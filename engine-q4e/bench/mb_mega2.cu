// mb_mega2.cu (27 Dec 2026, 404 Engine, design/launches): bench/mb_mega.cu again, fairly. One persistent kernel against a graph of dependent kernels: a chain of S steps, each an
// int8 matrix of R x 2048 times the last step's output. WRITTEN ONLY: not compiled, not run.
// What was unfair in mb_mega: its graph arm has 1 row a warp, the persistent arms that win have 2 or 4 (at 1 row a warp the persistent kernel is 2 % faster at 1 MB a step, 6 % and
// 12 % slower at 2 and 4 MB); both arms stage x with 8 dependent loads (2.4-3.1 us a step), read it from shared memory with 16 lanes on the same bank, and the barrier has
// every block spinning on and adding to one address, then on a second one.
// Here: one step function, inlined in both arms: the same rows a warp, blocks, order of loads and sums. Only what stands between two steps differs: a launch or a barrier.
//   old      mb_mega's own step (scalar loads one after another), 1, 2 and 4 rows a warp in BOTH arms, its barrier
//   fast     x in 16-byte loads all in flight, padded in shared memory (no bank conflicts), the weights loaded when x is staged
//   w-first  fast, the weights right behind x's loads (they may not pass the block barrier: plain loads)
//   w-ahead  persistent only: the next step's weights right behind this step's x loads (twice the registers)
//   copies   w-first with 8 copies of the code, one a step in turn: code is fetched anew, as in a window of ~20 different kernels (in the persistent kernel: 8 copies inlined)
// Then the two prices alone: an empty launch in a graph and a barrier without work, 56 to 256 blocks. The persistent arm's lead must be about their difference; more than that is a
// difference in the arms, not in the idea.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -o mb_mega2 mb_mega2.cu      Run: ./mb_mega2 [steps, 80]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
constexpr int K = 2048, LPR = K / 16 / 32, NCOPY = 8;   // LPR: int4 a lane a row

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// x of step s: x0 for s = 0, else y[s - 1][k % R] / 4096 + this (a constant a copy of the code)
__device__ __forceinline__ float addc(int s) { return 0.5f + (float) (s & (NCOPY - 1)) * 0.0625f; }

// ---------------------------------------------------------------- mb_mega's step and barrier as they were
__device__ __forceinline__ float dot16(int4 w, const float* x) {
    const uint32_t u[4] = {(uint32_t) w.x, (uint32_t) w.y, (uint32_t) w.z, (uint32_t) w.w};
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int b = 0; b < 4; ++b) a = fmaf((float) (int8_t) (u[k] >> (8 * b)), x[4 * k + b], a);
    return a;
}
__device__ __forceinline__ void old_stage(float* xs, const float* x0, const float* yprev, int R, float add) {
    for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = yprev ? __ldcg(yprev + k % R) * (1.f / 4096.f) + add : x0[k];
}
__device__ __forceinline__ float old_dot(const int4 (&w)[LPR], const float* xs, int lane) {
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < LPR; ++j) a += dot16(w[j], xs + 16 * (32 * j + lane));
    return warp_sum(a);
}
__device__ __forceinline__ void old_row(int4 (&w)[LPR], const int8_t* W, int r, int lane) {
#pragma unroll
    for (int j = 0; j < LPR; ++j) w[j] = __ldg((const int4*) (W + (size_t) r * K) + 32 * j + lane);
}
template <int RPW>
__device__ __forceinline__ void old_step(float* xs, const int8_t* W, const float* x0, const float* yprev, float* y, int R, float add) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = gridDim.x * 8, gw = blockIdx.x * 8 + warp;
    int4 w[RPW][LPR];
    old_stage(xs, x0, yprev, R, add);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RPW; ++i) old_row(w[i], W, gw + i * nw, lane);
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const float v = old_dot(w[i], xs, lane);
        if (lane == 0) y[gw + i * nw] = v;
    }
}
__device__ __forceinline__ void old_bar(unsigned* count, volatile unsigned* gen, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(count, 1u) == nb - 1) {
            atomicExch(count, 0u);
            __threadfence();
            atomicAdd((unsigned*) gen, 1u);
        } else {
            while (*gen == g) {
            }
        }
        __threadfence();
    }
    __syncthreads();
}
template <int RPW>
__global__ void __launch_bounds__(256) k_old_step(const int8_t* W, const float* x0, const float* yprev, float* y, int R, float add) {
    __shared__ float xs[K];
    old_step<RPW>(xs, W, x0, yprev, y, R, add);
}
template <int RPW>
__global__ void __launch_bounds__(256) k_old_pers(const int8_t* W, const float* x0, float* y, int R, int S, unsigned* ctr) {
    __shared__ float xs[K];
    for (int s = 0; s < S; ++s) {
        old_step<RPW>(xs, W + (size_t) s * R * K, x0, s ? y + (size_t) (s - 1) * R : nullptr, y + (size_t) s * R, R, addc(s));
        if (s + 1 < S) old_bar(ctr, ctr + 32, gridDim.x);
    }
}

// ---------------------------------------------------------------- the step both arms share, and the barrier of q4e_chain.cuh (grid_meet)
// one counter that only grows: a block adds one, then waits until all have; no reset, no second word
__device__ __forceinline__ void meet(unsigned* ctr, unsigned to) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctr, 1u) + 1u != to) {
        const long long t0 = clock64();
        while ((int) (*(volatile unsigned*) ctr - to) < 0)
            if (clock64() - t0 > 3000000000LL) __trap();   // 2 s: a block is missing
    }
    __syncthreads();
}
__device__ __forceinline__ float4 s8f(uint32_t w) {   // 4 signed bytes to floats (q4e_kern.cuh s8x4)
    const uint32_t u = w ^ 0x80808080u;
    const float b = 8388608.f + 128.f;
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - b,
                       __int_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - b);
}
// rows r0 .. r0 + RPW - 1; W is no __restrict__ pointer and the load no __ldg, so the loads stay where they are written (not past a barrier)
template <int RPW>
__device__ __forceinline__ void rows(int4 (&w)[RPW][LPR], const int8_t* W, int r0, int R, int lane) {
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int4* p = (const int4*) (W + (size_t) min(r0 + i, R - 1) * K) + lane;
#pragma unroll
        for (int j = 0; j < LPR; ++j) w[i][j] = p[32 * j];
    }
}
// MODE 0: the weights once x is staged ("fast"); 1: right behind x's loads ("w-first"); 2: this step's are in w, the next step's (Wn) go right behind x's loads into nx ("w-ahead")
template <int WPB, int RPW, int MODE, bool TM>
__device__ __forceinline__ void step(float* xs, int4 (&w)[RPW][LPR], int4 (&nx)[RPW][LPR], const int8_t* Ws, const int8_t* Wn, const float* x0, const float* yp, float* ys, int R, float add,
                                     long long& staged) {
    constexpr int NT = WPB * 32, NI = (K / 4 + NT - 1) / NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = (blockIdx.x * WPB + warp) * RPW;
    float4 v[NI];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = threadIdx.x + j * NT;
        if (e < K / 4) v[j] = __ldcg(yp ? (const float4*) yp + (e & (R / 4 - 1)) : (const float4*) x0 + e);
    }
    if constexpr (MODE == 1) rows<RPW>(w, Ws, r0, R, lane);
    if constexpr (MODE == 2)
        if (Wn) rows<RPW>(nx, Wn, r0, R, lane);
    const float mul = yp ? 1.f / 4096.f : 1.f, ad = yp ? add : 0.f;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int e = threadIdx.x + j * NT;
        if (e < K / 4) *(float4*) (xs + 4 * e + 4 * (e >> 3)) = make_float4(v[j].x * mul + ad, v[j].y * mul + ad, v[j].z * mul + ad, v[j].w * mul + ad);
    }
    __syncthreads();
    if (TM) staged = clock64();
    if constexpr (MODE == 0) rows<RPW>(w, Ws, r0, R, lane);
    const float* xb = xs + 16 * lane + 4 * (lane >> 1);
    float a[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) a[i] = 0.f;
#pragma unroll
    for (int j = 0; j < LPR; ++j) {
        float acc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 x4 = *(const float4*) (xb + 576 * j + 4 * k);
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const float4 f = s8f((uint32_t) (k == 0 ? w[i][j].x : k == 1 ? w[i][j].y : k == 2 ? w[i][j].z : w[i][j].w));
                acc[i] = fmaf(f.x, x4.x, acc[i]);
                acc[i] = fmaf(f.y, x4.y, acc[i]);
                acc[i] = fmaf(f.z, x4.z, acc[i]);
                acc[i] = fmaf(f.w, x4.w, acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) a[i] += acc[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < RPW; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], o);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (r0 + i < R) ys[r0 + i] = a[i];
}
// the step's copy c of the code: its constant is in the code
template <int WPB, int RPW, int MODE, int C = 0>
__device__ __forceinline__ void step_copy(int c, float* xs, int4 (&w)[RPW][LPR], int4 (&nx)[RPW][LPR], const int8_t* Ws, const int8_t* Wn, const float* x0, const float* yp, float* ys, int R) {
    long long z = 0;
    if (c == C) step<WPB, RPW, MODE, false>(xs, w, nx, Ws, Wn, x0, yp, ys, R, 0.5f + C * 0.0625f, z);
    else if constexpr (C + 1 < NCOPY) step_copy<WPB, RPW, MODE, C + 1>(c, xs, w, nx, Ws, Wn, x0, yp, ys, R);
}
// C -1: the constant is an argument
template <int WPB, int RPW, int MODE, int C>
__global__ void __launch_bounds__(WPB * 32) k_step(const int8_t* Ws, const float* x0, const float* yp, float* ys, int R, float add) {
    static_assert(MODE < 2, "a kernel of the graph has only its own step's weights");
    __shared__ __align__(16) float xs[K + K / 8];
    int4 w[RPW][LPR], nx[RPW][LPR];
    long long z = 0;
    step<WPB, RPW, MODE, false>(xs, w, nx, Ws, nullptr, x0, yp, ys, R, C < 0 ? add : 0.5f + C * 0.0625f, z);
}
// ctr: [0] the meetings, [32] the launches made (all blocks read it before they come to the first meeting, block 0 raises it after the last). tm: 3 sums a block over the steps from
// 8 on (TM): barrier left -> x staged, -> rows written, -> the next barrier left
template <int WPB, int RPW, int MODE, bool COPIES, bool TM>
__global__ void __launch_bounds__(WPB * 32) k_pers(const int8_t* W, const float* x0, float* y, int R, int S, unsigned* ctr, long long* tm) {
    __shared__ __align__(16) float xs[K + K / 8];
    const unsigned NB = gridDim.x, n0 = ctr[32] * (unsigned) (S - 1);
    int4 w[RPW][LPR], nx[RPW][LPR];
    if constexpr (MODE == 2) rows<RPW>(w, W, (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW, R, threadIdx.x & 31);
    long long t0 = TM ? clock64() : 0, sum[3] = {0, 0, 0};
#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        const int8_t *Ws = W + (size_t) s * R * K, *Wn = s + 1 < S ? Ws + (size_t) R * K : nullptr;
        const float* yp = s ? y + (size_t) (s - 1) * R : nullptr;
        float* ys = y + (size_t) s * R;
        long long t1 = 0;
        if constexpr (COPIES) step_copy<WPB, RPW, MODE>(s & (NCOPY - 1), xs, w, nx, Ws, Wn, x0, yp, ys, R);
        else step<WPB, RPW, MODE, TM>(xs, w, nx, Ws, Wn, x0, yp, ys, R, addc(s), t1);
        const long long t2 = TM ? clock64() : 0;
        if (s + 1 < S) meet(ctr, (n0 + (unsigned) s + 1u) * NB);
        if (TM) {
            const long long t3 = clock64();
            if (s >= 8 && s + 1 < S) sum[0] += t1 - t0, sum[1] += t2 - t1, sum[2] += t3 - t2;
            t0 = t3;
        }
        if constexpr (MODE == 2)
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int j = 0; j < LPR; ++j) w[i][j] = nx[i][j];
    }
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) ctr[32] = ctr[32] + 1u;
        if (TM)
#pragma unroll
            for (int i = 0; i < 3; ++i) tm[(size_t) blockIdx.x * 3 + i] = sum[i];
    }
}

// ---------------------------------------------------------------- the two prices alone, and the ceiling
__global__ void k_nop() {}
__global__ void k_touch(float* p) {   // a load and a store that needs it
    if (threadIdx.x == 0) p[blockIdx.x] = __ldcg(p + blockIdx.x) + 1.f;
}
template <bool OLD>
__global__ void __launch_bounds__(256) k_bars(int S, unsigned* ctr) {
    const unsigned NB = gridDim.x, n0 = ctr[64] * (unsigned) S;
#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        if constexpr (OLD) old_bar(ctr, ctr + 32, NB);
        else meet(ctr, (n0 + (unsigned) s + 1u) * NB);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) ctr[64] = ctr[64] + 1u;
}
__global__ void k_spin(long long n) {
    const long long t = clock64();
    while (clock64() - t < n) {
    }
}
__global__ void __launch_bounds__(256) k_read(const int8_t* W, size_t n16, float* out) {   // every matrix read once by a big grid, no dependence
    float a = 0.f;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n16; i += (size_t) gridDim.x * 256) {
        const int4 v = __ldg((const int4*) W + i);
        a += (float) (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (a == 12345.f) out[0] = a;
}

struct Rig {
    cudaStream_t st; int nsm, S, R = 0; int8_t* W = nullptr; float *x0 = nullptr, *y = nullptr; unsigned* ctr; cudaEvent_t e0, e1; std::vector<float> ref, got;
    float bestg = 1e9f, bestp = 1e9f; std::string ng, np;
    template <class F> float timeit(F run, int per) {   // us a step, the best of 5 batches of 10
        run(); run(); CK(cudaStreamSynchronize(st)); float best = 1e9f;
        for (int k = 0; k < 5; ++k) { CK(cudaEventRecord(e0, st)); for (int r = 0; r < 10; ++r) run(); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, 1e3f * ms / 10 / per); }
        return best;
    }
    // one launch a step: f(s)
    template <class F> float graph(F f, int n) {
        cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); for (int s = 0; s < n; ++s) f(s); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        const float t = timeit([&] { CK(cudaGraphLaunch(ge, st)); }, n); CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); return t;
    }
    void clear() { CK(cudaMemset(y, 0, (size_t) S * R * 4)); CK(cudaMemset(ctr, 0, 128 * 4)); }
    void report(const char* arm, const char* name, int wpb, int rpw, int grid, float t, bool pers, bool best) {
        CK(cudaStreamSynchronize(st)); got.resize((size_t) S * R); CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost)); if (ref.empty()) ref = got;
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0; std::printf("  %-10s %-8s %2d warps of %d row%s, %3d blocks: %6.2f us a step (%3.0f GB/s)  %s\n", arm, name, wpb, rpw, rpw > 1 ? "s" : " ", grid, t, (double) R * K / t / 1e3, same ? "same bits" : "DIFFERENT"); std::fflush(stdout);
        if (best && !pers && t < bestg) bestg = t, ng = std::string(name) + " " + std::to_string(wpb) + " x " + std::to_string(rpw); if (best && pers && t < bestp) bestp = t, np = std::string(name) + " " + std::to_string(wpb) + " x " + std::to_string(rpw);
    }
    const int8_t* w(int s) const { return W + (size_t) s * R * K; }
    const float* yp(int s) const { return s ? y + (size_t) (s - 1) * R : nullptr; }
    float* ys(int s) const { return y + (size_t) s * R; }
    static float add(int s) { return 0.5f + (float) (s & (NCOPY - 1)) * 0.0625f; }
    // a persistent kernel; false: its blocks do not all fit at once
    template <class Kern> bool fits(Kern kern, int grid, int threads, const char* name, int wpb, int rpw) {
        int b = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, 0)); if (grid <= b * nsm) return true;
        std::printf("  %-10s %-8s %2d warps of %d row%s, %3d blocks: only %d fit at once, skipped\n", "persistent", name, wpb, rpw, rpw > 1 ? "s" : " ", grid, b * nsm); return false;
    }
    template <class Kern> float pers(Kern kern, int grid, int threads, void** args) { return timeit([&] { CK(cudaLaunchCooperativeKernel((const void*) kern, grid, threads, args, 0, st)); }, S); }
};
template <int RPW> static void old_arms(Rig& r) {
    const int grid = r.R / 8 / RPW; r.clear(); float t = r.graph([&](int s) { k_old_step<RPW><<<grid, 256, 0, r.st>>>(r.w(s), r.x0, r.yp(s), r.ys(s), r.R, Rig::add(s)); }, r.S); r.report("graph", "old", 8, RPW, grid, t, false, false);
    if (!r.fits(k_old_pers<RPW>, grid, 256, "old", 8, RPW)) return;
    void* a[] = {(void*) &r.W, (void*) &r.x0, (void*) &r.y, (void*) &r.R, (void*) &r.S, (void*) &r.ctr}; r.clear(); t = r.pers(k_old_pers<RPW>, grid, 256, a); r.report("persistent", "old", 8, RPW, grid, t, true, false);
}
template <int WPB, int RPW, int MODE> static void graph_arm(Rig& r, const char* name) {
    const int grid = (r.R + WPB * RPW - 1) / (WPB * RPW); r.clear(); const float t = r.graph([&](int s) { k_step<WPB, RPW, MODE, -1><<<grid, WPB * 32, 0, r.st>>>(r.w(s), r.x0, r.yp(s), r.ys(s), r.R, Rig::add(s)); }, r.S);
    r.report("graph", name, WPB, RPW, grid, t, false, true);
}
template <int WPB, int RPW, int MODE, bool COPIES> static void pers_arm(Rig& r, const char* name) {
    const int grid = (r.R + WPB * RPW - 1) / (WPB * RPW); if (!r.fits(k_pers<WPB, RPW, MODE, COPIES, false>, grid, WPB * 32, name, WPB, RPW)) return;
    long long* tm = nullptr; void* a[] = {(void*) &r.W, (void*) &r.x0, (void*) &r.y, (void*) &r.R, (void*) &r.S, (void*) &r.ctr, (void*) &tm};
    r.clear(); const float t = r.pers(k_pers<WPB, RPW, MODE, COPIES, false>, grid, WPB * 32, a); r.report("persistent", name, WPB, RPW, grid, t, true, !COPIES);
}
template <int WPB, int RPW, int C = 0> static void launch_copy(Rig& r, int s, int grid) {
    if ((s & (NCOPY - 1)) == C) k_step<WPB, RPW, 1, C><<<grid, WPB * 32, 0, r.st>>>(r.w(s), r.x0, r.yp(s), r.ys(s), r.R, 0.f);
    else if constexpr (C + 1 < NCOPY) launch_copy<WPB, RPW, C + 1>(r, s, grid);
}
// where a persistent step's time goes (w-first)
template <int WPB, int RPW> static void phases(Rig& r) {
    const int grid = (r.R + WPB * RPW - 1) / (WPB * RPW); if (!r.fits(k_pers<WPB, RPW, 1, false, true>, grid, WPB * 32, "phases", WPB, RPW)) return;
    long long* tm; CK(cudaMalloc(&tm, (size_t) grid * 3 * 8)); void* a[] = {(void*) &r.W, (void*) &r.x0, (void*) &r.y, (void*) &r.R, (void*) &r.S, (void*) &r.ctr, (void*) &tm};
    r.clear(); CK(cudaLaunchCooperativeKernel((const void*) k_pers<WPB, RPW, 1, false, true>, grid, WPB * 32, a, 0, r.st)); CK(cudaStreamSynchronize(r.st)); std::vector<long long> h((size_t) grid * 3); CK(cudaMemcpy(h.data(), tm, h.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(r.e0, r.st)); k_spin<<<1, 1, 0, r.st>>>(100000000LL); CK(cudaEventRecord(r.e1, r.st)); CK(cudaEventSynchronize(r.e1)); float ms; CK(cudaEventElapsedTime(&ms, r.e0, r.e1)); const double mhz = 1e8 / (1e3 * ms); double m[3] = {0, 0, 0}, mx[3] = {0, 0, 0};
    for (int b = 0; b < grid; ++b) for (int i = 0; i < 3; ++i) { const double v = (double) h[(size_t) b * 3 + i] / (r.S - 9) / mhz; m[i] += v / grid; mx[i] = std::max(mx[i], v); }
    std::printf("  phases of persistent w-first %d x %d (us a step, mean and slowest block, %.0f MHz): x staged %.2f (%.2f), rows done %.2f (%.2f), barrier %.2f (%.2f)\n", WPB, RPW, mhz, m[0], mx[0], m[1], mx[1], m[2], mx[2]); CK(cudaFree(tm));
}
template <int WPB, int RPW> static void shape(Rig& r) {
    graph_arm<WPB, RPW, 0>(r, "fast"); graph_arm<WPB, RPW, 1>(r, "w-first"); pers_arm<WPB, RPW, 0, false>(r, "fast"); pers_arm<WPB, RPW, 1, false>(r, "w-first"); pers_arm<WPB, RPW, 2, false>(r, "w-ahead");
}
template <int WPB, int RPW> static void copies(Rig& r) {   // code fetched anew every step
    const int grid = (r.R + WPB * RPW - 1) / (WPB * RPW); r.clear(); const float t = r.graph([&](int s) { launch_copy<WPB, RPW>(r, s, grid); }, r.S); r.report("graph", "copies", WPB, RPW, grid, t, false, false);
    pers_arm<WPB, RPW, 1, true>(r, "copies"); phases<WPB, RPW>(r);
}
int main(int argc, char** argv) {
    Rig r; r.S = argc > 1 ? std::atoi(argv[1]) : 80; if (r.S < 16) { std::fprintf(stderr, "16 steps or more\n"); return 1; }
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking)); CK(cudaDeviceGetAttribute(&r.nsm, cudaDevAttrMultiProcessorCount, 0)); CK(cudaEventCreate(&r.e0)); CK(cudaEventCreate(&r.e1)); CK(cudaMalloc(&r.ctr, 128 * 4));
    float *p, launch = 0.f, barrier = 0.f; CK(cudaMalloc(&p, 256 * 4)); CK(cudaMemset(p, 0, 256 * 4)); r.graph([&](int) { k_touch<<<56, 256, 0, r.st>>>(p); }, 400);   // (clocks up)
    for (int grid : {56, 64, 128, 256}) {
        const float a = r.graph([&](int) { k_nop<<<grid, 256, 0, r.st>>>(); }, 400), b = r.graph([&](int) { k_touch<<<grid, 256, 0, r.st>>>(p); }, 400); int n = 400; void* g[] = {(void*) &n, (void*) &r.ctr};
        CK(cudaMemset(r.ctr, 0, 128 * 4)); const float o = r.timeit([&] { CK(cudaLaunchCooperativeKernel((const void*) k_bars<true>, grid, 256, g, 0, r.st)); }, n);
        CK(cudaMemset(r.ctr, 0, 128 * 4)); const float m = r.timeit([&] { CK(cudaLaunchCooperativeKernel((const void*) k_bars<false>, grid, 256, g, 0, r.st)); }, n);
        std::printf("%3d blocks: a launch in a graph %.2f us empty, %.2f touching memory; a barrier alone %.2f us (mb_mega's), %.2f (one growing counter)\n", grid, a, b, o, m); if (grid == 56) launch = a, barrier = m;
    }
    for (int R : {512, 1024, 2048}) {
        r.R = R; r.ref.clear(); r.bestg = r.bestp = 1e9f; const size_t wb = (size_t) r.S * R * K; std::vector<int8_t> hw(wb); uint32_t z = 12345; for (auto& v : hw) z = z * 1664525u + 1013904223u, v = (int8_t) (z >> 24);
        std::vector<float> hx(K); for (auto& v : hx) z = z * 1664525u + 1013904223u, v = (float) (z >> 8) / (1u << 24) - 0.5f;
        CK(cudaMalloc(&r.W, wb)); CK(cudaMalloc(&r.x0, K * 4)); CK(cudaMalloc(&r.y, (size_t) r.S * R * 4)); CK(cudaMemcpy(r.W, hw.data(), wb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(r.x0, hx.data(), K * 4, cudaMemcpyHostToDevice));
        const float tr = r.timeit([&] { k_read<<<r.nsm * 8, 256, 0, r.st>>>(r.W, wb / 16, p); }, r.S); std::printf("R %d (%.1f MB a step; read alone %.2f us, %.0f GB/s)\n", R, R * K / 1e6, tr, R * K / tr / 1e3);
        old_arms<1>(r); old_arms<2>(r); old_arms<4>(r); shape<8, 1>(r); shape<8, 2>(r); shape<8, 4>(r);
        if (R == 512) shape<10, 1>(r), shape<5, 2>(r), copies<10, 1>(r);             // the rows spread over 52 .. 54 SMs, a block each
        if (R == 1024) shape<19, 1>(r), shape<10, 2>(r), shape<5, 4>(r), copies<10, 2>(r);
        if (R == 2048) shape<19, 2>(r), shape<10, 4>(r), copies<19, 2>(r);
        std::printf("  BEST: graph %.2f us (%s), persistent %.2f us (%s): %.2f us a step for the persistent kernel; a launch costs %.2f us more than a barrier\n", r.bestg, r.ng.c_str(), r.bestp, r.np.c_str(), r.bestg - r.bestp, launch - barrier);
        CK(cudaFree(r.W)); CK(cudaFree(r.x0)); CK(cudaFree(r.y));
    }
}
