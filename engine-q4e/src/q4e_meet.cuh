// q4e_meet.cuh (28 Dec 2026, 404 Engine): how the blocks of a launch hand each other their results without ending the launch.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
namespace q4e {
// a 16-bit float as it lies in memory (its upper half: anything), one HADD2.F32
__device__ __forceinline__ float h2f(uint32_t u) { return __half22float2(*(const __half2*) &u).x; }
// a launch's own time line (bench/mb_leap.cu, -DQ4E_STAMP): when each warp of each block came by place i, in clocks of its SM. Nothing without the flag
#ifdef Q4E_STAMP
__device__ unsigned g_st[56][20][24];
__device__ __forceinline__ unsigned st_clock() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
__device__ __forceinline__ unsigned st_timer() { unsigned c; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(c)); return c; }
#define Q4E_ST(i) do { __syncwarp(); if ((threadIdx.x & 31) == 0) ((volatile unsigned*) g_st[blockIdx.y * gridDim.x + blockIdx.x][threadIdx.x >> 5])[i] = st_clock(); __syncwarp(); } while (0)
// at a kernel's end: the SM's clock at a step of the card's own timer (ns), so all SMs' stamps can be put on one clock. (An SM's clock stands still while the SM is empty)
#define Q4E_ST_SYNC() do { if (threadIdx.x == 0) { const unsigned t0 = st_timer(); unsigned t, c; do { t = st_timer(), c = st_clock(); } while (t == t0); \
    volatile unsigned* const st_p = (volatile unsigned*) g_st[blockIdx.y * gridDim.x + blockIdx.x][0]; st_p[22] = t, st_p[23] = c; } } while (0)
#else
#define Q4E_ST(i) ((void) 0)
#define Q4E_ST_SYNC() ((void) 0)
#endif

// ---------------------------------------------------------------- all blocks of a launch meet
// Every block adds one to *ctr when its threads are done; thread 0 reads it until `to` have come. The counter only grows (no reset, no second word to release the
// blocks: one trip less than mb_mega's gbar). All blocks must be on the card at once. What the others wrote is then read with __ldcg (the SM's L1 may hold old lines).
// That a block's words can be read there is not said by the counter but by the threads that wrote them: each reads its own back from the L2, which all SMs share, before the
// block's barrier (seen). A MEMBAR.GL would do it too, but by the manual it waits for all a thread has under way, the loads of the step after next too. Q4E_MEET=1: the MEMBAR
// (bench/mb_fence.cu measures both)
#ifndef Q4E_MEET
#define Q4E_MEET 0
#endif
// the K words v that this thread has stored at at(0) .. at(K - 1) are in the L2 when this returns (mine: whether it stored any)
template <int K, class P>
__device__ __forceinline__ void seen(bool mine, const float (&v)[K], P at) {
    if (Q4E_MEET == 0 && mine)
        for (;;) {
            unsigned u[K];
#pragma unroll
            for (int k = 0; k < K; ++k) u[k] = *(const volatile unsigned*) at(k);
            bool ok = true;
#pragma unroll
            for (int k = 0; k < K; ++k) ok = ok && u[k] == __float_as_uint(v[k]);
            if (ok) break;
        }
}
__device__ __forceinline__ void grid_meet(unsigned* ctr, unsigned to) {
    if (Q4E_MEET == 1) __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctr, 1u) + 1u != to) {
        const long long t0 = clock64();
        while ((int) (*(volatile unsigned*) ctr - to) < 0)
            if (clock64() - t0 > 30000000000LL) __trap();   // 22 s: a block is missing or the other card has stopped
    }
    __syncthreads();
}
}  // namespace q4e
