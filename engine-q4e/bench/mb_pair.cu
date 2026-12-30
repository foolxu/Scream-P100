// mb_pair.cu (28 Dec 2026, 404 Engine): what the experts' decoders cost an SM: groups of integer steps, conversions and FFMAs in the ratio the loops have them, 16 warps an SM, clocks of half an
// SM (one warp instruction each) a group against the group's instructions
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
constexpr int IT = 1024;
__device__ __forceinline__ float cvs8(uint32_t v, int k) { int t; float f; asm("bfe.s32 %0, %1, %2, 8;" : "=r"(t) : "r"(v), "n"(0)); (void) k; asm("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(t)); return f; }
template <int K> __device__ __forceinline__ float i2f(uint32_t v) { int t; float f; asm("bfe.s32 %0, %1, %2, 8;" : "=r"(t) : "r"(v), "n"(8 * K)); asm("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(t)); return f; }
// KIND 0: a word of 8 nibbles as xp_dec has it (4 masks, 1 shift, 8 HADD2.F32); 1: low nibbles by I2F.S8 (1 mask), high ones by HADD2.F32 (2 masks, 1 shift); 2: both by I2F (2 masks); 3: no decoding
// NF: FFMAs a value (1 or 2)
template <int KIND, int NF> __global__ void __launch_bounds__(512) k_pair(float* out, uint32_t seed, float m, uint32_t step) {
    uint32_t u[4]; float a[4][2][NF];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u[j] = seed * (threadIdx.x + 1) + j;
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int n = 0; n < NF; ++n) a[j][k][n] = (float) (threadIdx.x + j + k + n);
    }
#pragma unroll 1
    for (int i = 0; i < IT; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w = u[j]; u[j] = w + step; float4 l, h;
            if constexpr (KIND == 0) xp_dec<T_Q4_K, false>(w, 0u, 0, l, h);
            else if constexpr (KIND == 1) {
                const uint32_t v = w & 0x0F0F0F0Fu; l = make_float4(i2f<0>(v), i2f<1>(v), i2f<2>(v), i2f<3>(v));
                const float2 c = xp_h2(w & 0x00F000F0u), d = xp_h2((w >> 8) & 0x00F000F0u); h = make_float4(c.x, d.x, c.y, d.y);
            } else if constexpr (KIND == 2) {
                const uint32_t v = w & 0x0F0F0F0Fu, z = w & 0xF0F0F0F0u; l = make_float4(i2f<0>(v), i2f<1>(v), i2f<2>(v), i2f<3>(v)); h = make_float4(i2f<0>(z), i2f<1>(z), i2f<2>(z), i2f<3>(z));
            } else l = h = make_float4(m, m, m, m);
#pragma unroll
            for (int n = 0; n < NF; ++n) {
                a[j][0][n] = fmaf(l.x, m, a[j][0][n]), a[j][1][n] = fmaf(h.x, m, a[j][1][n]); a[j][0][n] = fmaf(l.y, m, a[j][0][n]), a[j][1][n] = fmaf(h.y, m, a[j][1][n]);
                a[j][0][n] = fmaf(l.z, m, a[j][0][n]), a[j][1][n] = fmaf(h.z, m, a[j][1][n]); a[j][0][n] = fmaf(l.w, m, a[j][0][n]), a[j][1][n] = fmaf(h.w, m, a[j][1][n]);
            }
        }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int n = 0; n < NF; ++n) s += a[j][k][n];
    if (s == 1.2345f) out[0] = s;
}
template <int KIND, int NF> static void one(Bench& B, float* o, const char* nm) {
    float w, c; B.time([&] { k_pair<KIND, NF><<<56, 512, 0, B.st>>>(o, 12345u, 0.999f, 0x01010101u); }, w, c);
    std::printf("%-52s %d FFMA a value: %6.2f clocks of half an SM a word of 8 nibbles\n", nm, NF, (w - 1.5) * 1328. / (IT * 4. * 8.));   // 8 warps a half
}
int main() {
    Bench B; B.init(); float* o = dz<float>(4);
    one<3, 1>(B, o, "no decoding"); one<0, 1>(B, o, "all by HADD2.F32"); one<1, 1>(B, o, "low nibbles by I2F.S8, high ones by HADD2.F32"); one<2, 1>(B, o, "all by I2F.S8");
    one<3, 2>(B, o, "no decoding"); one<0, 2>(B, o, "all by HADD2.F32"); one<1, 2>(B, o, "low nibbles by I2F.S8, high ones by HADD2.F32"); one<2, 2>(B, o, "all by I2F.S8");
}
