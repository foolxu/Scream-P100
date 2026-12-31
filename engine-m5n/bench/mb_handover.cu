// mb_handover.cu (30 Dec 2026): what a hand-over between two steps inside one launch costs: 56 blocks (one an SM) of 640 threads make a vector, every block then stages all of it.
//   M meeting: a counter all blocks add to and look at (copies: how many copies of the counter, 56 / copies readers each); then plain loads of the vector
//   W words: a word holds NONE until its value lands; a reader asks again until all of its own have come; two buffers in turn, the other one is set back meanwhile
//   L launches: the same two steps as two launches of a graph (what the engine does now)
#include "../src/m5n_wr4.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr unsigned NONE = 0x7fc5a5a5u;
constexpr int NB = 56, NW = 20, NT = NW * 32;
__device__ __forceinline__ unsigned ldv(const unsigned* p) { return *(const volatile unsigned*) p; }
// meeting: every block adds one to each copy's group counter ... copies == 1: one word; else a word a group of blocks, 64 bytes apart, and the last block of a group tells all copies
template <int COPIES>
__device__ __forceinline__ void meet(unsigned* c, unsigned k) {   // k: 1, 2, ..
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (COPIES == 1) {
            atomicAdd(c, 1u);
            while (ldv(c) < k * NB) {}
        } else {
            const int per = NB / COPIES, g = blockIdx.x / per;
            if (atomicAdd(c + 64 * (1 + g), 1u) == k * per - 1)
                if (atomicAdd(c, 1u) == k * COPIES - 1)
                    for (int i = 0; i < COPIES; ++i) *(volatile unsigned*) (c + 64 * (17 + i)) = k;
            while (ldv(c + 64 * (17 + g)) < k) {}
        }
    }
    __syncthreads();
}
template <int COPIES> __global__ void k_meet(unsigned* c, int n) { for (int i = 1; i <= n; ++i) meet<COPIES>(c, i); }
// V values (floats) of a step are made by all warps (warp q of NB x NW: values 32 q ..), then staged by every block
template <int MODE, int V, int COPIES>
__global__ void k_hand(float* v0, float* v1, unsigned* c, int n) {
    __shared__ float4 xs[V / 4];
    const int q = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, lane = threadIdx.x & 31, NU = (V + 31) / 32;
    float acc = 1.f + lane;
#pragma unroll 1
    for (int i = 1; i <= n; ++i) {
        float *w = i & 1 ? v1 : v0, *o = i & 1 ? v0 : v1;
#pragma unroll 1
        for (int u = q; u < NU; u += NB * NW) {
            w[32 * u + lane] = acc;
            if (MODE == 1) ((unsigned*) o)[32 * u + lane] = NONE;   // (the buffer of the round before: read by everybody, or this block would not be here ... only if a meeting says so: see below)
        }
        if (MODE == 0) {
            meet<COPIES>(c, i);
#pragma unroll 1
            for (int j = threadIdx.x; j < V / 4; j += NT) xs[j] = __ldcg((const float4*) w + j);
        } else {
#pragma unroll 1
            for (int j = threadIdx.x; j < V / 4; j += NT) {
                uint4 a;
                do a = __ldcv((const uint4*) w + j); while (a.x == NONE || a.y == NONE || a.z == NONE || a.w == NONE);
                xs[j] = make_float4(__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z), __uint_as_float(a.w));
            }
        }
        __syncthreads();
        acc = 0.5f * acc + 0.25f * xs[(threadIdx.x * 7 + i) % (V / 4)].x;
        __syncthreads();
    }
    if (acc == 12345.f) c[1000] = 1;
}
// MODE 1 needs the other buffer read by all before it is set back: three buffers, the one two rounds back is set to NONE (a block in round i has seen all of round i - 1, so every block has made its part of i - 1
// and has therefore staged i - 2)
template <int V>
__global__ void k_hand3(float* b, unsigned* c, int n) {
    __shared__ float4 xs[V / 4];
    const int q = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, lane = threadIdx.x & 31, NU = (V + 31) / 32;
    float acc = 1.f + lane;
#pragma unroll 1
    for (int i = 1; i <= n; ++i) {
        float *w = b + (size_t) (i % 3) * V, *o = b + (size_t) ((i + 1) % 3) * V;   // i + 1 = i - 2 (mod 3)
#pragma unroll 1
        for (int u = q; u < NU; u += NB * NW) ((volatile unsigned*) o)[32 * u + lane] = NONE;
        // the next round writes into o: its NONE must be there first. The same thread writes both, in order
#pragma unroll 1
        for (int u = q; u < NU; u += NB * NW) ((volatile float*) w)[32 * u + lane] = acc;
#pragma unroll 1
        for (int j = threadIdx.x; j < V / 4; j += NT) {
            uint4 a;
            do a = __ldcv((const uint4*) w + j); while (a.x == NONE || a.y == NONE || a.z == NONE || a.w == NONE);
            xs[j] = make_float4(__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z), __uint_as_float(a.w));
        }
        __syncthreads();
        acc = 0.5f * acc + 0.25f * xs[(threadIdx.x * 7 + i) % (V / 4)].x;
        __syncthreads();
    }
    if (acc == 12345.f) c[1000] = 1;
}
template <int V> __global__ void k_make(float* v) {
    const int q = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, lane = threadIdx.x & 31;
    for (int u = q; u < (V + 31) / 32; u += NB * NW) v[32 * u + lane] = 1.f + lane;
}
template <int V> __global__ void k_take(const float* __restrict__ v, float* o) {
    __shared__ float4 xs[V / 4];
    for (int j = threadIdx.x; j < V / 4; j += blockDim.x) xs[j] = __ldg((const float4*) v + j);
    __syncthreads();
    const int q = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, lane = threadIdx.x & 31;
    const float a = xs[(threadIdx.x * 7) % (V / 4)].x;
    for (int u = q; u < (V + 31) / 32; u += NB * NW) o[32 * u + lane] = a;
}
static cudaStream_t S0;
static double med(const std::function<void()>& pre, const std::function<void()>& f, int n) {
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 9; ++k) { pre(); CK(cudaEventRecord(a, S0)); f(); CK(cudaEventRecord(b, S0)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(m * 1000 / n); }
    std::sort(t.begin(), t.end()); return t[4];
}
int main() {
    CK(cudaStreamCreate(&S0)); unsigned* c; float* b; CK(cudaMalloc(&c, 65536)); CK(cudaMalloc(&b, 3 * 65536));
    const int n = 200; const auto z = [&] { CK(cudaMemsetAsync(c, 0, 65536, S0)); };
    std::vector<unsigned> none(3 * 16384, NONE);
    const auto pre = [&] { z(); CK(cudaMemcpyAsync(b, none.data(), none.size() * 4, cudaMemcpyHostToDevice, S0)); CK(cudaStreamSynchronize(S0)); };
#define M(C) printf("meeting, %d copies: %.2f us\n", C, med(pre, [&] { k_meet<C><<<NB, NT, 0, S0>>>(c, n); }, n))
    M(1); M(2); M(4); M(7); M(8); M(14);
#define H(V) printf("%5d values: meeting + loads: 1 copy %.2f, 7 copies %.2f us; words %.2f us;", V, med(pre, [&] { k_hand<0, V, 1><<<NB, NT, 0, S0>>>(b, b + V, c, n); }, n), med(pre, [&] { k_hand<0, V, 7><<<NB, NT, 0, S0>>>(b, b + V, c, n); }, n), \
        med(pre, [&] { k_hand3<V><<<NB, NT, 0, S0>>>(b, c, n); }, n)); { cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(S0, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < 20; ++i) { k_make<V><<<NB, NT, 0, S0>>>(b); k_take<V><<<NB, NT, 0, S0>>>(b, b + V); } \
        CK(cudaStreamEndCapture(S0, &g)); CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0)); printf(" two launches %.2f us\n", med(pre, [&] { CK(cudaGraphLaunch(e, S0)); }, 20)); } fflush(stdout)
    H(768); H(2304); H(3072); H(6144); H(9216);
}
