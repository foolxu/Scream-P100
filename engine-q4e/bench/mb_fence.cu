// mb_fence.cu (28 Dec 2026, 404 Engine): what does a warp with loads in flight wait for? ptxas puts a MEMBAR.CTA behind every BAR.SYNC (2,145 of them in q4e), and a meeting of all
// blocks has a MEMBAR.GL. If those wait for the loads that are on their way, weights asked for early are no use across a barrier, in the engine's kernels as in ours.
// 56 blocks of 19 warps, each warp 8 loads of 512 bytes from memory that no cache holds (83 KB an SM: ~8 us at the full rate). Clocks from the first load: to behind the thing
// under test, to the loads' first use. Two binaries: this one, and the same with MEMBAR.CTA made NOP (bench/nomembar.py).
//   Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -o mb_fence mb_fence.cu      Run: ./mb_fence
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
constexpr int WP = 19, NT = WP * 32, K = 8, NB = 56;
__device__ __forceinline__ unsigned clk() { return (unsigned) clock64(); }
// V: 0 nothing in between, 1 a barrier, 2 a barrier with no loads in flight, 3 MEMBAR.GL, 4 MEMBAR.GL with no loads in flight, 5 a store of its own read back,
//    6 a store and MEMBAR.GL, no loads in flight, 7 a store read back, no loads in flight, 8 a store and a barrier, no loads in flight
template <int V>
__global__ void __launch_bounds__(NT) k_fence(const int4* w, unsigned* own, unsigned* t, int salt) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, me = blockIdx.x * NT + tid;
    const int4* p = w + ((size_t) blockIdx.x * WP + warp) * K * 32 + lane;
    constexpr bool L = V != 2 && V != 4 && V != 6 && V != 7 && V != 8;
    int4 a[K];
    __syncthreads();
    const unsigned t0 = clk();
    if (L)
#pragma unroll
        for (int k = 0; k < K; ++k) a[k] = p[32 * k];
    if (V == 1 || V == 2) __syncthreads();
    if (V == 3 || V == 4) __threadfence();
    if (V >= 5) *(volatile unsigned*) (own + me) = (unsigned) (salt + me);
    if (V == 5 || V == 7)
        while (*(const volatile unsigned*) (own + me) != (unsigned) (salt + me)) {}
    if (V == 6) __threadfence();
    if (V == 8) __syncthreads();
    const unsigned t1 = clk();
    int s = salt;
    if (L)
#pragma unroll
        for (int k = 0; k < K; ++k) s ^= a[k].x + a[k].y + a[k].z + a[k].w;
    if (s == 0x7654321) own[me] = 1u;   // (never: the loads are used)
    const unsigned t2 = clk();
    __syncthreads();
    if (lane == 0) t[2 * (blockIdx.x * WP + warp)] = t1 - t0, t[2 * (blockIdx.x * WP + warp) + 1] = t2 - t0;
}
// Do rows on their way hold up ANOTHER warp's small load? If an SM's loads come back in the order they went out, whatever warp asked, then nothing may be asked for behind rows that
// is needed before them (polls, flags, the next input). WHO asks for rows: 0 nobody, 1 all warps but the last, 2 those of the last warp's parity, 3 those of the other parity. ~300
// clocks later the last warp asks for one word that lies in the L2. HOW: 0 a load, 1 an atomic add, 2 a load behind 8 loads of rows of its own (t: its way there and back)
template <int WHO, int HOW>
__global__ void __launch_bounds__(NT) k_other(const int4* w, unsigned* own, unsigned* t, int salt) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, me = blockIdx.x * NT + tid;
    const int4* p = w + ((size_t) blockIdx.x * WP + warp) * K * 32 + lane;
    const bool last = warp == WP - 1, rows = last ? HOW == 2 : WHO == 1 || (WHO == 2 && ((warp ^ (WP - 1)) & 1) == 0) || (WHO == 3 && ((warp ^ (WP - 1)) & 1));
    volatile unsigned* mine = own + me;
    *mine = (unsigned) (salt + me);
    while (*mine != (unsigned) (salt + me)) {}   // my word is in the L2
    int4 a[K];
#pragma unroll
    for (int k = 0; k < K; ++k) a[k] = make_int4(0, 0, 0, 0);
    __syncthreads();
    const unsigned t0 = clk();
    if (rows)
#pragma unroll
        for (int k = 0; k < K; ++k) a[k] = p[32 * k];
    __syncwarp();
    unsigned u = 0, t1 = 0, t2 = 0;
    if (last) {
        while (clk() - t0 < 300u) {}
        t1 = clk();
        if (HOW == 1) u = atomicAdd(own + me, 0u);
        else u = *mine;
        if (u == 0x7654321u) own[me] = 2u;   // (its first use: the warp waits here)
        t2 = clk();
    }
    int s = salt;
#pragma unroll
    for (int k = 0; k < K; ++k) s ^= a[k].x + a[k].y + a[k].z + a[k].w;
    if (s == 0x7654321) own[me] = 1u;
    const unsigned t3 = clk();
    __syncthreads();
    if (lane == 0) t[2 * (blockIdx.x * WP + warp)] = last ? t2 - t1 : 0xFFFFFFFFu, t[2 * (blockIdx.x * WP + warp) + 1] = t3 - t0;
}
// meetings of all blocks, 32 in a row: how long is one? F: 0 a counter behind MEMBAR.GL, 1 a counter behind a store read back, 2 a counter alone, 3 no counter: a word a block with the
// meeting's number, every block looks at all 56
template <int F>
__global__ void __launch_bounds__(NT) k_meet(unsigned* ctr, unsigned* own, unsigned* t, unsigned base) {
    const int tid = threadIdx.x, me = blockIdx.x * NT + tid;
    unsigned t0 = 0;
#pragma unroll 1
    for (int r = 0; r < 33; ++r) {
        if (r == 1) t0 = clk();
        const unsigned v = base + r + 1;
        if (F == 3) {
            __syncthreads();
            if (tid == 0) *(volatile unsigned*) (ctr + 64 + blockIdx.x * 32) = v;
            if (tid < NB)
                while ((int) (*(const volatile unsigned*) (ctr + 64 + tid * 32) - v) < 0) {}
        } else {
            *(volatile unsigned*) (own + me) = v;
            if (F == 0) __threadfence();
            if (F == 1)
                while (*(const volatile unsigned*) (own + me) != v) {}
            __syncthreads();
            if (tid == 0 && atomicAdd(ctr, 1u) + 1u != v * NB)
                while ((int) (*(const volatile unsigned*) ctr - v * NB) < 0) {}
        }
        __syncthreads();
    }
    if (tid == 0) t[blockIdx.x] = (clk() - t0) / 32;
}
static unsigned med(std::vector<unsigned> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; }
int main() {
    int sms = 0, khz = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0)); CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    if (sms < NB) { std::printf("56 SMs needed, %d here\n", sms); return 1; }
    const size_t one = (size_t) NB * WP * K * 32, sets = 24;   // 4.65 MB a run, another 4.65 MB every run: nothing of it is in the L2
    int4* w; unsigned *own, *t, *ctr; CK(cudaMalloc(&w, one * sets * 16)); CK(cudaMemset(w, 1, one * sets * 16)); CK(cudaMalloc(&own, NB * NT * 4)); CK(cudaMalloc(&t, 2 * NB * WP * 4)); CK(cudaMalloc(&ctr, 4096 * 4));
    CK(cudaMemset(ctr, 0, 4096 * 4));
    std::printf("clocks at %d MHz (median of %d warps, 24 runs)\n%-52s %10s %10s\n", khz / 1000, NB * WP, "", "behind it", "loads used");
    auto run = [&](auto kern, const char* name) {
        std::vector<unsigned> a, b;
        for (size_t r = 0; r < sets; ++r) {
            CK(cudaMemset(own, 0, NB * NT * 4)); kern<<<NB, NT>>>(w + r * one, own, t, (int) r + 5); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            std::vector<unsigned> h(2 * NB * WP); CK(cudaMemcpy(h.data(), t, h.size() * 4, cudaMemcpyDeviceToHost));
            if (r) for (size_t i = 0; i < h.size(); i += 2) if (h[i] != 0xFFFFFFFFu) a.push_back(h[i]), b.push_back(h[i + 1]);
        }
        std::printf("%-52s %10u %10u\n", name, med(a), med(b));
    };
    run(k_fence<0>, "8 loads, nothing");
    run(k_fence<1>, "8 loads, a barrier"); run(k_fence<2>, "a barrier alone");
    run(k_fence<3>, "8 loads, MEMBAR.GL"); run(k_fence<4>, "MEMBAR.GL alone");
    run(k_fence<5>, "8 loads, a store read back"); run(k_fence<7>, "a store read back alone"); run(k_fence<6>, "a store, MEMBAR.GL"); run(k_fence<8>, "a store, a barrier");
    std::printf("one warp's small load while others wait for rows (first column: its way there and back; second: all its loads used)\n");
    run(k_other<0, 0>, "a load, no rows on their way"); run(k_other<1, 0>, "a load, 18 warps' rows on their way"); run(k_other<2, 0>, "a load, rows of the 9 warps of its half"); run(k_other<3, 0>, "a load, rows of the 9 other warps");
    run(k_other<0, 1>, "an atomic, no rows"); run(k_other<1, 1>, "an atomic, 18 warps' rows on their way");
    run(k_other<0, 2>, "a load behind 8 rows of its own, no others"); run(k_other<1, 2>, "a load behind 8 rows of its own and 18 warps'");
    unsigned base = 0; const char* nm[4] = {"a meeting: MEMBAR.GL, a counter", "a meeting: a store read back, a counter", "a meeting: a counter alone", "a meeting: a word a block, everybody reads 56"};
    auto meet = [&](auto kern, const char* name, bool words) {
        std::vector<unsigned> a;
        for (int r = 0; r < 8; ++r) {
            CK(cudaMemset(ctr, 0, 4096 * 4)); base = 0; kern<<<NB, NT>>>(ctr, own, t, base); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            std::vector<unsigned> h(NB); CK(cudaMemcpy(h.data(), t, NB * 4, cudaMemcpyDeviceToHost)); if (r) a.insert(a.end(), h.begin(), h.end());
        }
        (void) words; std::printf("%-52s %10u\n", name, med(a));
    };
    meet(k_meet<0>, nm[0], false); meet(k_meet<1>, nm[1], false); meet(k_meet<2>, nm[2], false); meet(k_meet<3>, nm[3], true);
}
