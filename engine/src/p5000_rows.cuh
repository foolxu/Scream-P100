// p5000_rows.cuh (2026-12-10): a decode window's routed experts on Quadro P5000 (sm_61), FNX_P5000_ROWS=1.
// p100_moe_rows.cuh's row kernels multiply weights and activations with __hfma2, i.e. in f16: on GP100 FP16 runs at half the f32 rate,
// on GP104 at 1/64 of it, so the same half2 products would make a decode token's expert rows cost tens of times their f32 work. Here
// (the design of the M40 port, m40_moe_rows.cuh on origin/m40-2x, adapted to the split engine's f16 activation rows):
//   - the job's token rows are converted to f32 once, a group's worth at a time, into shared memory, where every lane reads the same
//     address;
//   - the grids stay ggml's bytes (8 or 4 bytes an entry, in shared memory), a byte becomes a float with a byte permute into 2^23 and
//     one add, and a sign is a shift and an xor of the value's bit (no sign tables);
//   - a run's grid products are summed unscaled per token and its scale goes on once (twice for the types with a scale a half run);
//   - a lane owns a row and its TT tokens' sums, so a block is 128 rows of the expert by the job's 1 .. 16 tokens.
// Types: the IQ3_S set's gate|up IQ3_XXS and IQ2_S, its down IQ4_NL and Q4_0 (Q2_0 is repacked to Q4_0 at load, tensor_convert.hpp;
// the case stays for engines that read it raw), and the q4x_patch types Q4_K, Q5_K, Q6_KH and IQ4_XS (p5_dq, ggml's dequantize_row_*
// in f32) besides the other table types p100_moe_rows.cuh handles. Any other stays on its kernels.
#pragma once

#include "env.hpp"
#include "p5000_pf_gemm.cuh"

namespace fnx {
namespace {

constexpr int kP5RT = 128;   // threads (rows) a block

// the type's table in shared memory, in 16-byte units: ggml's grids as they are (8 bytes or 4 an entry), IQ4_NL's 16 values as floats
template <int TY> struct P5RTabU { static constexpr int n = 0; };
template <> struct P5RTabU<16> { static constexpr int n = 256 * 8 / 16; };
template <> struct P5RTabU<17> { static constexpr int n = 512 * 8 / 16; };
template <> struct P5RTabU<22> { static constexpr int n = 1024 * 8 / 16; };
template <> struct P5RTabU<18> { static constexpr int n = 256 * 4 / 16; };
template <> struct P5RTabU<21> { static constexpr int n = 512 * 4 / 16; };
template <> struct P5RTabU<20> { static constexpr int n = 4; };
template <> struct P5RTabU<23> { static constexpr int n = 4; };

template <int TY, int NT = kP5RT>
__device__ __forceinline__ void p5r_stage(uint4* tab, const int tid) {
    auto cp = [&](const void* from, int n) {   // 8 bytes a load: ggml's tables are 8-byte aligned, not 16
        for (int i = tid; i < 2 * n; i += NT) reinterpret_cast<uint2*>(tab)[i] = __ldg(reinterpret_cast<const uint2*>(from) + i);
    };
    if constexpr (TY == 16) cp(iq2xxs_grid, P5RTabU<16>::n);
    else if constexpr (TY == 17) cp(iq2xs_grid, P5RTabU<17>::n);
    else if constexpr (TY == 22) cp(iq2s_grid, P5RTabU<22>::n);
    else if constexpr (TY == 18) cp(iq3xxs_grid, P5RTabU<18>::n);
    else if constexpr (TY == 21) cp(iq3s_grid, P5RTabU<21>::n);
    else if constexpr (TY == 20 || TY == 23) {
        if (tid < 16) reinterpret_cast<float*>(tab)[tid] = float(kvalues_iq4nl[tid]);
    }
}

// byte k of w as a float: the byte into the mantissa of 2^23, then 2^23 off (a permute and an add; I2F is quarter rate)
__device__ __forceinline__ float p5r_byte(const uint32_t w, const int k) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440u | k)) - 8388608.0f; }
// a small integer as a float the same way
__device__ __forceinline__ float p5r_i(const uint32_t u) { return __uint_as_float(0x4B000000u | u) - 8388608.0f; }
// 8 grid bytes (g.x: values 0-3, g.y: 4-7) with value j negative where bit j of s8 is set
__device__ __forceinline__ void p5r_g8(const uint2 g, const uint32_t s8, float (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __uint_as_float(__float_as_uint(p5r_byte(g.x, i)) ^ ((s8 << (31 - i)) & 0x80000000u));
        v[4 + i] = __uint_as_float(__float_as_uint(p5r_byte(g.y, i)) ^ ((s8 << (27 - i)) & 0x80000000u));
    }
}
// ksigns_iq2xs: 7 sign bits and an eighth that makes their count even
__device__ __forceinline__ uint32_t p5r_s7(const uint32_t s7) { return s7 | ((__popc(s7) & 1u) << 7); }

// the staged rows (xs: [token][XS] floats) at value `at` of the chunk times v, into each token's partial sum
template <int TT, int XS>
__device__ __forceinline__ void p5r_mac(const float (&v)[8], const float* xs, const int at, const int n, float (&p)[TT]) {
#pragma unroll
    for (int k = 0; k < TT; ++k) {
        if (k >= n) continue;
        const float4 a = *reinterpret_cast<const float4*>(xs + k * XS + at), b = *reinterpret_cast<const float4*>(xs + k * XS + at + 4);
        float q0 = p[k], q1 = 0.0f;   // two chains: half the dependent adds
        q0 = fmaf(v[0], a.x, q0); q1 = fmaf(v[1], a.y, q1); q0 = fmaf(v[2], a.z, q0); q1 = fmaf(v[3], a.w, q1);
        q0 = fmaf(v[4], b.x, q0); q1 = fmaf(v[5], b.y, q1); q0 = fmaf(v[6], b.z, q0); q1 = fmaf(v[7], b.w, q1);
        p[k] = q0 + q1;
    }
}
template <int TT>
__device__ __forceinline__ void p5r_scale(const float d, float (&p)[TT], float (&s)[TT], const int n) {
#pragma unroll
    for (int k = 0; k < TT; ++k)
        if (k < n) s[k] = fmaf(d, p[k], s[k]), p[k] = 0.0f;
}

// run IB of the group W (its first byte at word 0): ggml's dequantize_row_* in f32, piece by piece of 8 values; xs holds the chunk
template <int TY, int TT, int XS, int IB>
__device__ __forceinline__ void p5r_run(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const float* xs, const int n, float (&s)[TT]) {
    float p[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) p[k] = 0.0f;
    constexpr int AT = 32 * IB;   // the run's first value in the chunk
    float v[8];
    if constexpr (TY == 16) {   // IQ2_XXS: 4 grid bytes, then 4 x 7 sign bits and the scale's 4
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t gi = g16<2 + 8 * IB>(W) | (g16<4 + 8 * IB>(W) << 16), aux = g16<6 + 8 * IB>(W) | (g16<8 + 8 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p5r_g8(grid[(gi >> (8 * j)) & 255], p5r_s7((aux >> (7 * j)) & 127), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.25f, p, s, n);
    } else if constexpr (TY == 17) {   // IQ2_XS: 4 x (9-bit grid index, 7 sign bits), a scale nibble a half run
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t q01 = g16<2 + 8 * IB>(W) | (g16<4 + 8 * IB>(W) << 16), q23 = g16<6 + 8 * IB>(W) | (g16<8 + 8 * IB>(W) << 16);
        const uint32_t sc = g8<66 + IB>(W);
        const float d = h2f(uint16_t(g16<0>(W))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ((j < 2 ? q01 : q23) >> (16 * (j & 1))) & 0xffff;
            p5r_g8(grid[q & 511], p5r_s7(q >> 9), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
            if (j == 1) p5r_scale<TT>(d * (0.5f + float(sc & 15)), p, s, n);
        }
        p5r_scale<TT>(d * (0.5f + float(sc >> 4)), p, s, n);
    } else if constexpr (TY == 22) {   // IQ2_S: grid low bytes, sign bytes, 2 high bits a piece in qh, a scale nibble a half run
        const uint2* grid = reinterpret_cast<const uint2*>(tab);
        const uint32_t lo = g16<2 + 4 * IB>(W) | (g16<4 + 4 * IB>(W) << 16), sb = g16<34 + 4 * IB>(W) | (g16<36 + 4 * IB>(W) << 16);
        const uint32_t qh = g8<66 + IB>(W), sc = g8<74 + IB>(W);
        const float d = h2f(uint16_t(g16<0>(W))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p5r_g8(grid[((lo >> (8 * j)) & 255) | ((qh << (8 - 2 * j)) & 0x300u)], (sb >> (8 * j)) & 255, v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
            if (j == 1) p5r_scale<TT>(d * (0.5f + float(sc & 15)), p, s, n);
        }
        p5r_scale<TT>(d * (0.5f + float(sc >> 4)), p, s, n);
    } else if constexpr (TY == 18) {   // IQ3_XXS: 8 grid bytes (4 values each), then the signs and scale word
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t aux = g16<66 + 4 * IB>(W) | (g16<68 + 4 * IB>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            p5r_g8(make_uint2(grid[wj & 255], grid[wj >> 8]), p5r_s7((aux >> (7 * j)) & 127), v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * (0.5f + float(aux >> 28)) * 0.5f, p, s, n);
    } else if constexpr (TY == 21) {   // IQ3_S: 8 grid bytes and a ninth bit each in qh, sign bytes, a scale nibble a run
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t w0 = g16<2 + 8 * IB>(W), w1 = g16<4 + 8 * IB>(W), w2 = g16<6 + 8 * IB>(W), w3 = g16<8 + 8 * IB>(W);
        const uint32_t sb = g16<74 + 4 * IB>(W) | (g16<76 + 4 * IB>(W) << 16), qh = g8<66 + IB>(W);
        const uint32_t sc = (g8<106 + IB / 2>(W) >> (4 * (IB & 1))) & 15;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
            const uint32_t i1 = (wj & 255) | ((qh << (8 - 2 * j)) & 256), i2 = (wj >> 8) | ((qh << (7 - 2 * j)) & 256);
            p5r_g8(make_uint2(grid[i1], grid[i2]), (sb >> (8 * j)) & 255, v);
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<0>(W))) * float(1 + 2 * sc), p, s, n);
    } else if constexpr (TY == 20 || TY == 2) {   // IQ4_NL (kvalues) or Q4_0 (nibble - 8): blocks of 32, value i low nibble of qs[i], 16 + i high
        constexpr int B = 18 * IB;
        const uint32_t q0 = g16<B + 2>(W) | (g16<B + 4>(W) << 16), q1 = g16<B + 6>(W) | (g16<B + 8>(W) << 16);
        const uint32_t q2 = g16<B + 10>(W) | (g16<B + 12>(W) << 16), q3 = g16<B + 14>(W) | (g16<B + 16>(W) << 16);
        const float* kv = reinterpret_cast<const float*>(tab);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = j & 1 ? q2 : q0, b = j & 1 ? q3 : q1, sh = j < 2 ? 0 : 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t na = (a >> (8 * i + sh)) & 15, nb = (b >> (8 * i + sh)) & 15;
                if constexpr (TY == 20) v[i] = kv[na], v[4 + i] = kv[nb];
                else v[i] = p5r_i(na) - 8.0f, v[4 + i] = p5r_i(nb) - 8.0f;
            }
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<B>(W))), p, s, n);
    } else if constexpr (TY == 12 || TY == 13 || TY == 46 || TY == 23) {   // q4x_patch.py: decoded to f32 weights, as the prompt path
        float w[32];
        p5_dq<TY, IB>(W, tab, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v[8] = {w[8 * j + 0], w[8 * j + 1], w[8 * j + 2], w[8 * j + 3],
                                w[8 * j + 4], w[8 * j + 5], w[8 * j + 6], w[8 * j + 7]};
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(1.0f, p, s, n);
    } else {   // Q2_0: blocks of 64, 2 bits a value (code - 1); run IB is half IB & 1 of block IB >> 1
        constexpr int B = 18 * (IB >> 1), H = 8 * (IB & 1);
        const uint32_t ql = g16<B + 2 + H>(W) | (g16<B + 4 + H>(W) << 16), qh = g16<B + 6 + H>(W) | (g16<B + 8 + H>(W) << 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = ((j < 2 ? ql : qh) >> (16 * (j & 1))) & 0xffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = p5r_i((c >> (2 * i)) & 3) - 1.0f;
            p5r_mac<TT, XS>(v, xs, AT + 8 * j, n, p);
        }
        p5r_scale<TT>(h2f(uint16_t(g16<B>(W))), p, s, n);
    }
}

template <int TY, int TT, int XS>
__device__ __forceinline__ void p5r_group(const uint32_t (&W)[kGrW<TY>], const uint4* tab, const float* xs, const int n, const int cw, float (&s)[TT]) {
    if constexpr (kRunsGr<TY> == 8) {
        p5r_run<TY, TT, XS, 0>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 1>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 2>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 3>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 4>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 5>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 6>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 7>(W, tab, xs, n, s);
    } else {
        p5r_run<TY, TT, XS, 0>(W, tab, xs, n, s);
        p5r_run<TY, TT, XS, 1>(W, tab, xs, n, s);
        if (cw > 64) p5r_run<TY, TT, XS, 2>(W, tab, xs, n, s);
        if (cw > 96) p5r_run<TY, TT, XS, 3>(W, tab, xs, n, s);
    }
}

// a row a lane, kP5RT rows a block; the K columns a group (one IQ super-block, or 4 IQ4_NL / Q4_0 blocks, or 2 Q2_0 blocks) at a time:
// the job's f16 rows for those columns become f32 in shared memory first, then each lane loads its row's group and runs it
template <int TY, int TT>
__global__ void __launch_bounds__(kP5RT) k_p5r_rows(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, XS = CH;
    __shared__ __align__(16) float xs[TT * XS];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage<TY>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5RT + tid, N = a.N, K = a.K;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    const int nch = (K + CH - 1) / CH;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * CH, cw = min(CH, K - c0);
        __syncthreads();   // the last chunk's rows are done with (the first time: the table and ys are in place)
        for (int i = tid; i < n * (cw / 8); i += kP5RT) {
            const int k = i / (cw / 8), c = i % (cw / 8);
            const uint4 v = __ldg(a.X + size_t(ys[k]) * a.ldx_u + (size_t) (c0 / 8 + c));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            float* const d = xs + k * XS + 8 * c;
            *reinterpret_cast<float4*>(d) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(d + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        if (row < N) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + ch * GB, int(a.row_bytes) - ch * GB, W, a.ldcg != 0);
            p5r_group<TY, TT, XS>(W, tab, xs, n, cw, s);
        }
    }
    if (row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k)
            if (k < n) a.Y[size_t(__ldg(&J->out[k])) * N + row] = s[k];
    }
}

// FNX_P5000_LPR=2, 4, 5, 8 or 10 (1: off): the rows of a window split into L lanes a row,
// lane l the row's chunks l, l + L, ...: a row a lane gives 640 rows 5 blocks, and at T = 1 the card runs 5 warps an SM and waits on
// its loads. A block is kP5LR rows; the rows' chunks of a round sit CH + 4 floats apart (the lanes' float4 reads in different banks).
// The window's shared memory caps the lane count (p5r_lsmem below), so a wide window runs fewer lanes than its rows have chunks.
// The lanes' sums meet in shared memory and lane 0 adds them in lane order, so a row's sum does not change from run to run.
// A row's chunks do not have to divide by 5. Qwen4-35B-A3B's gate|up rows have 2,048 values: eight chunks of 256, so five lanes
// leave three chunks stranded on two of them and the row keeps one lane. When the chunk count divides by 8 (2,048 values) or 4
// (1,024), that many lanes take one chunk each, and lane 0 adds them in chunk order. The order is the single-lane kernel's, but
// each lane rounds its own chunk before the add, so the row's sum differs from the single-lane one in the last bits. The four-run
// types count too: Qwen4-35B-A3B's down experts have 512 values split between the two cards, so a card's down row has 256,
// two chunks of 128: two lanes, one chunk each. On GP102 those two lanes measure faster at T = 1-6 and 1.4 ms slower at
// T = 16, so the automatic two-lane case is limited to windows of eight tokens or less.
constexpr int kP5LR = 32;
inline int p5r_lpr(int T, int K, int CH) {
    static const int lpr = (int) env_int("FNX_P5000_LPR", 5);
    if (lpr <= 1 || K % CH) return 1;
    const int nch = K / CH;
    if (lpr >= 10 && T <= 2 && nch % 10 == 0) return 10;
    if (lpr == 8) return nch % 8 == 0 ? 8 : 1;
    if (lpr == 4) return nch % 4 == 0 ? 4 : 1;
    if (lpr == 2) return nch % 2 == 0 ? 2 : 1;
    if (nch % 5 == 0) return 5;
    return nch % 8 == 0 ? 8 : (nch % 4 == 0 ? 4 : (nch % 2 == 0 && T <= 8 ? 2 : 1));
}

template <int TY, int TT, int L>
__global__ void __launch_bounds__(kP5LR * L) k_p5r_rows_l(RowArgs a) {
    constexpr int RUNS = kRunsGr<TY>, GB = kGrBytes<TY>, CH = 32 * RUNS, CS = CH + 4, XS = L * CS, NT = kP5LR * L;
    __shared__ __align__(16) float xs[TT * XS];
    __shared__ float red[kP5LR * L * TT];
    __shared__ int ys[TT];
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y), r = tid / L, l = tid - r * L;
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    if (a.phase == 2) {
        if (we_i >= 0) return;
        we_i = ~we_i;
        if (we_i >= JOB_CPU) return;   // FNX_CPU_SHARE: an expert on the CPU's list
        if (a.wdone && tid == 0) {   // split 2: this expert's part, by its place in the list (the __syncthreads below holds the block)
            const int n = min(a.wlist[0], MAXT * TOPK), g = a.wlayer * NEXP + we_i;
            int k = 0;
            while (k < n && a.wlist[1 + k] != g) ++k;
            const unsigned want = *(volatile const unsigned*) a.wwant;
            if (k < n && want) {
                const long long t0 = clock64();
                while ((int) (*(volatile const unsigned*) &a.wdone[k] - want) < 0)
                    if (clock64() - t0 > 4000000000LL) {
                        atomicOr(a.werr, 1u);
                        break;
                    }
                __threadfence();
            }
        }
    }
    p5r_stage<TY, NT>(tab, tid);
    const int n = min(TT, __ldg(&J->n));
    if (tid < n) ys[tid] = __ldg(&J->y[tid]);
    const int row = int(blockIdx.x) * kP5LR + r, N = a.N, K = a.K, nch = K / CH;
    const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
    const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row < N ? row : 0) * a.row_bytes;
    float s[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) s[k] = 0.0f;
    for (int c0 = 0; c0 < nch; c0 += L) {   // a round: chunks c0 .. c0 + L - 1, lane l's the chunk c0 + l
        const int nc = min(L, nch - c0), per = nc * (CH / 8);
        __syncthreads();   // the last round's rows are done with (the first time: the table and ys are in place)
        for (int i = tid; i < n * per; i += NT) {
            const int k = i / per, ci = (i % per) / (CH / 8), c = i % (CH / 8);
            const uint4 v = __ldg(a.X + size_t(ys[k]) * a.ldx_u + (size_t) ((c0 + ci) * (CH / 8) + c));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            float* const d = xs + k * XS + ci * CS + 8 * c;
            *reinterpret_cast<float4*>(d) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(d + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        if (row < N && l < nc) {
            uint32_t W[kGrW<TY>];
            group_load<TY>(rowp + (c0 + l) * GB, int(a.row_bytes) - (c0 + l) * GB, W, a.ldcg != 0);
            p5r_group<TY, TT, XS>(W, tab, xs + l * CS, n, CH, s);
        }
    }
#pragma unroll
    for (int k = 0; k < TT; ++k) red[(r * L + l) * TT + k] = s[k];
    __syncthreads();
    if (l == 0 && row < N) {
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            if (k >= n) continue;
            float t = red[r * L * TT + k];
#pragma unroll
            for (int j = 1; j < L; ++j) t += red[(r * L + j) * TT + k];
            a.Y[size_t(__ldg(&J->out[k])) * N + row] = t;
        }
    }
}

// Shared memory a lane block needs: the round's activation rows, the lanes' reduce array, the token indices, plus the table the
// block stages. A GP100 or GP102 block may use 48 KB (sharedMemPerBlock 49152; the SM has 96 KB), so a wide window cannot always
// keep as many lanes as its rows have chunks.
template <int TY, int TT, int L> constexpr size_t p5r_lsmem() {
    constexpr int CH = 32 * kRunsGr<TY>;
    return sizeof(float) * (size_t) TT * (L * (CH + 4) + kP5LR * L) + sizeof(int) * TT + size_t(P5RTabU<TY>::n) * 16;
}
constexpr size_t kP5SmemMax = 48 * 1024;

// L lanes a row, halved while the block stays under 48 KB (8 lanes become 4). Halving below four is not worth it: a
// two-lane block is 64 threads, and at T = 16 that measured 101.4 ms on a 2,048-value row against 62.7 ms single-lane.
template <int TY, int TT, int L>
void p5r_lane_l(const RowArgs& a, const dim3& g, size_t tab, cudaStream_t s) {
    if constexpr (p5r_lsmem<TY, TT, L>() > kP5SmemMax) {
        if constexpr (L == 10) p5r_lane_l<TY, TT, 5>(a, g, tab, s);
        else if constexpr (L == 8) p5r_lane_l<TY, TT, 4>(a, g, tab, s);
        else {
            const dim3 one((a.N + kP5RT - 1) / kP5RT, g.y);
            k_p5r_rows<TY, TT><<<one, kP5RT, tab, s>>>(a);
        }
    } else
        k_p5r_rows_l<TY, TT, L><<<g, kP5LR * L, tab, s>>>(a);
}

template <int TY, int L>
void p5r_lpr_launch(const RowArgs& a, const dim3& g, size_t tab, int T, cudaStream_t s) {
    if (T <= 1) p5r_lane_l<TY, 1, L>(a, g, tab, s);
    else if (T == 2) p5r_lane_l<TY, 2, L>(a, g, tab, s);
    else if (T == 3) p5r_lane_l<TY, 3, L>(a, g, tab, s);
    else if (T == 4) p5r_lane_l<TY, 4, L>(a, g, tab, s);
    else if (T <= 6) p5r_lane_l<TY, 6, L>(a, g, tab, s);
    else if (T <= 8) p5r_lane_l<TY, 8, L>(a, g, tab, s);
    else if (T <= 12) p5r_lane_l<TY, 12, L>(a, g, tab, s);
    else p5r_lane_l<TY, 16, L>(a, g, tab, s);
}

template <int TY>
void p5r_launch(const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    constexpr size_t smem = size_t(P5RTabU<TY>::n) * 16;
    const int lpr = p5r_lpr(T, a.K, 32 * kRunsGr<TY>);
    if (lpr > 1) {
        const dim3 g((a.N + kP5LR - 1) / kP5LR, njobs_cap);
        switch (lpr) {
            case 10: p5r_lpr_launch<TY, 10>(a, g, smem, T, s); break;
            case 8:  p5r_lpr_launch<TY, 8>(a, g, smem, T, s); break;
            case 5:  p5r_lpr_launch<TY, 5>(a, g, smem, T, s); break;
            case 4:  p5r_lpr_launch<TY, 4>(a, g, smem, T, s); break;
            default: p5r_lpr_launch<TY, 2>(a, g, smem, T, s); break;
        }
        return;
    }
    const dim3 grid((a.N + kP5RT - 1) / kP5RT, njobs_cap);
    if (T <= 1) k_p5r_rows<TY, 1><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 2) k_p5r_rows<TY, 2><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 3) k_p5r_rows<TY, 3><<<grid, kP5RT, smem, s>>>(a);
    else if (T == 4) k_p5r_rows<TY, 4><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 6) k_p5r_rows<TY, 6><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 8) k_p5r_rows<TY, 8><<<grid, kP5RT, smem, s>>>(a);
    else if (T <= 12) k_p5r_rows<TY, 12><<<grid, kP5RT, smem, s>>>(a);
    else k_p5r_rows<TY, 16><<<grid, kP5RT, smem, s>>>(a);
}

}  // namespace

// FNX_P5000_ROWS=1: the P5000's f32 row kernel (unset: on for sm_61, off from sm_70 where f16 is the faster path)
bool p5000_rows_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_P5000_ROWS");
        return e ? std::atoi(e) != 0 : FNX_ARCH < 70;
    }();
    return on;
}
// the rows of A's type on k_p5r_rows; false: not handled, p100_moe_rows' f16 kernels run
bool p5000_moe_rows_launch(const DW& A, const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    switch (A.type) {
        case T_IQ3_XXS: p5r_launch<18>(a, T, njobs_cap, s); break;
        case T_IQ3_S: p5r_launch<21>(a, T, njobs_cap, s); break;
        case T_IQ2_S: p5r_launch<22>(a, T, njobs_cap, s); break;
        case T_IQ4_NL: p5r_launch<20>(a, T, njobs_cap, s); break;
        case T_Q4_0: p5r_launch<2>(a, T, njobs_cap, s); break;
        case T_Q2_0: p5r_launch<42>(a, T, njobs_cap, s); break;
        case T_IQ2_XXS: p5r_launch<16>(a, T, njobs_cap, s); break;
        case T_Q4_K: p5r_launch<12>(a, T, njobs_cap, s); break;   // q4x_patch.py
        case T_Q5_K: p5r_launch<13>(a, T, njobs_cap, s); break;
        case T_Q6_KH: p5r_launch<46>(a, T, njobs_cap, s); break;   // Qwen4-35B (Q6_K half blocks)
        case T_IQ4_XS: p5r_launch<23>(a, T, njobs_cap, s); break;
        default:
            p5000_log_unsupported<1>("rows", A.type);
            return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p5000 moe rows: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace fnx
