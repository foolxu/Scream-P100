// q4e on Maxwell (Tesla M40, sm_52; 17 Dec 2026). Maxwell has no f16 arithmetic. CUDA 12.x's cuda_fp16.h emulates __hadd2,
// __hmul2 and __hsub2 there through f32, but not __hfma2, which the f16 prompt kernels of q4e_pf.cuh name. This gives them one,
// the same way (two f32 FMAs, rounded to f16 once each). An sm_52 build is always a Q4E_TITAN build (build.sh), so the prompt
// path runs in f32 and these f16 kernels are only compiled, not run. After plutext's report of q4e on two M40s
// (Megla123/Scream-P100#64), which used the same shim.
#pragma once
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
__device__ __forceinline__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c) {
    const float2 x = __half22float2(a), y = __half22float2(b), z = __half22float2(c);
    return __floats2half2_rn(fmaf(x.x, y.x, z.x), fmaf(x.y, y.y, z.y));
}

// Kepler (sm_35) on CUDA 11.8: cuda_fp16.h emulates no f16 arithmetic there at all
// (probe: __hadd2, __hmul2, __hsub2 and __hfma2 all missing), so provide the three
// the sm_52 header leaves to emulation, the same way. Guarded to pre-370 archs:
// CUDA 12 cannot build sm_35 at all, and sm_52 builds keep the header's own emulation.
#if __CUDA_ARCH__ < 370
__device__ __forceinline__ __half2 __hadd2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x + y.x, x.y + y.y);
}
__device__ __forceinline__ __half2 __hmul2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x * y.x, x.y * y.y);
}
__device__ __forceinline__ __half2 __hsub2(const __half2 a, const __half2 b) {
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(x.x - y.x, x.y - y.y);
}
#endif
#endif
