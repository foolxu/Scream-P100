// m5n_fast.cuh (30 Dec 2026): silu and 1 / max(|x|, eps) without branches. nvcc makes a / b, sqrtf and 1 / x with a check and a jump to a slow path each, so several of them in a row run one behind the other
// (113 clocks each); written out they run side by side. The same steps as its fast path, so the same bits wherever that is taken; bench/mb_exact.cu compares them for every float there is.
#pragma once
namespace m5n {
__device__ __forceinline__ float rcp_a(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rsq_a(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ bool silu_odd(float x) { return !(fabsf(x) < 80.f) || x == 0.f; }   // (NaN too)
__device__ __forceinline__ float silu_q(float x) {   // silu(x) unless silu_odd(x)
    const float b = 1.f + expf(-x), r0 = rcp_a(b), r = fmaf(r0, fmaf(b, -r0, 1.f), r0), q = x * r;
    return fmaf(r, fmaf(b, -q, x), q);
}
__device__ __forceinline__ float inv_norm(float s) {   // 1.f / fmaxf(sqrtf(s), 1e-6f) for s = 0 or s >= 1e-30
    const float y = rsq_a(s), q = s * y, m = fmaxf(fmaf(fmaf(q, -q, s), y * 0.5f, q), 1e-6f), r = rcp_a(m);
    return fmaf(r, -fmaf(m, r, -1.f), r);
}
// v = silu(a) for K values of a lane: together, or (an odd one in the warp: 0, NaN, beyond 80) one by one. sh: K x 32 floats of shared memory of this warp's own
template <int K>
__device__ __forceinline__ void silu_all(const float (&a)[K], float (&v)[K], float* sh) {
    bool odd = false;
#pragma unroll
    for (int i = 0; i < K; ++i) v[i] = silu_q(a[i]), odd |= silu_odd(a[i]);
    if (__any_sync(0xffffffffu, odd)) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < K; ++i) sh[32 * i + lane] = a[i];
        __syncwarp();
#pragma unroll 1
        for (int i = 0; i < K; ++i) ((volatile float*) sh)[32 * i + lane] = silu(((volatile float*) sh)[32 * i + lane]);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < K; ++i) v[i] = ((volatile float*) sh)[32 * i + lane];
    }
}
}  // namespace m5n
