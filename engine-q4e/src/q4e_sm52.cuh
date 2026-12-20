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
#endif
