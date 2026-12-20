// p100_moe_rows_k2560.cuh: FNX_ROWS_K2560=1 (off unless set): gate|up rows of 2560 values in Q4_K and Q5_K (Flash-Next's; a row is 10 blocks of
// 144 or 176 B) with a thread a pair of runs. FNX_ROWS_W's kernels do the same for Qwen4-35B's 2048 values and are fixed to its sizes.
// k_moe_rows gives a row 2 or 4 lanes of whole blocks: 10 blocks over 4 lanes is 2, 3, 2, 3, and each block is shifted into place word by
// word. Here a row is 40 threads: thread l loads 32 bytes of block l / 4 (the codes of runs 2l and 2l + 1) and the block's head, and the window's
// rows of x are in shared memory once a block of 8 rows. The sums are k_moe_rows's bit for bit, for the lanes a row it would
// have taken (FNX_ROW_G, or 4 with FNX_ROWS_G1=4): each run's half2 chain is the same, and a part's floats are added in run order.
// Phases 0 and 1; phase 2 (the copied experts) keeps its launch.
// Included by p100_moe_rows.cuh, inside its namespace
#pragma once

inline bool rows_k2560_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_ROWS_K2560");
        return e && std::atoi(e) != 0;
    }();
    return on;
}
inline constexpr int kK25R = 8;   // rows a block (4 and 16 were slower)
inline constexpr int kK25P = 40, kK25X = kK25P * 9;   // pairs of runs a row; a token's staged x in uint4: 8 a pair and one of padding

// run IB (half H of its pair) of a block: 32 weights d * scale * q - dmin * min as half2, in kq_finish<12/13>'s bits
template <int TY, int H>
__device__ __forceinline__ void k25_run(const uint32_t (&qw)[8], const uint32_t (&hw)[8], const uint4 hd, const int IB, uint4 (&o)[4]) {
    // get_scale_min_k4 for sub-block IB: bytes IB & 3 of the head's words 1, 2, 3
    const int sh = 8 * (IB & 3);
    const uint32_t A = (hd.y >> sh) & 255u, B = (hd.z >> sh) & 255u, C = (hd.w >> sh) & 255u;
    const uint32_t sc = IB < 4 ? A & 63u : (C & 15u) | ((A >> 6) << 4), mn = IB < 4 ? B & 63u : (C >> 4) | ((B >> 6) << 4);
    const half2 sa = dup_f(h2f(uint16_t(hd.x)) * float(sc)), sb = dup_f(-h2f(uint16_t(hd.x >> 16)) * float(mn));
    const half2 o1024 = as_half2(0x64006400u);
#define P100_K25(v, sel) as_u32(__hfma2(__hsub2(as_half2(__byte_perm((v), 0x64646464u, (sel))), o1024), sa, sb))
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a = (qw[2 * j] >> (4 * H)) & 0x0F0F0F0Fu, b = (qw[2 * j + 1] >> (4 * H)) & 0x0F0F0F0Fu;
        if constexpr (TY == 13) a |= ((hw[2 * j] >> IB) & 0x01010101u) << 4, b |= ((hw[2 * j + 1] >> IB) & 0x01010101u) << 4;
        o[j] = make_uint4(P100_K25(a, 0x4140u), P100_K25(a, 0x4342u), P100_K25(b, 0x4140u), P100_K25(b, 0x4342u));
    }
#undef P100_K25
}
__device__ __forceinline__ float k25_dot(const uint4 (&o)[4], const uint4* x) {
    half2 h = as_half2(0u);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 v = x[q];
        h = __hfma2(as_half2(o[q].x), as_half2(v.x), h);
        h = __hfma2(as_half2(o[q].y), as_half2(v.y), h);
        h = __hfma2(as_half2(o[q].z), as_half2(v.z), h);
        h = __hfma2(as_half2(o[q].w), as_half2(v.w), h);
    }
    const float2 f = __half22float2(h);
    return f.x + f.y;
}

// CH tokens at a time; MORE: the window may have more than CH (the decoded weights are kept). G: the parts k_moe_rows adds a row in
template <int TY, int CH, bool MORE, int G>
__global__ void __launch_bounds__(kK25R * kK25P) k_moe_rows_k25(RowArgs a) {
    constexpr int RB = kK25R, BT = RB * kK25P;
    constexpr unsigned GB = TY == 13 ? 176u : 144u, QS = TY == 13 ? 48u : 16u;   // block bytes, its codes' offset
    extern __shared__ uint4 sm[];
    uint4* const xs = sm;                                                // [CH][40][9]
    float2* const tb = reinterpret_cast<float2*>(sm + CH * kK25X);      // [CH][RB][40]: the sums of a pair's two runs
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;   // the block's, as the next one
    const Job* const J = a.jobs + ji;
    const int we_i = __ldg(&J->w);
    if (a.phase == 1 && we_i < 0) return;
    const int n = MORE ? min(MAXT, __ldg(&J->n)) : min(CH, __ldg(&J->n));
    const int r = tid / kK25P, l = tid - r * kK25P, c = l & 3, row0 = int(blockIdx.x) * RB;   // the launch checks N % RB == 0
    // offsets in 32 bits (Pascal multiplies 64-bit numbers in many XMADs; the launch checks sa * NEXP < 2^32)
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(a.ep ? a.ep[we_i] : a.wa + unsigned(we_i) * unsigned(a.sa)) + (unsigned(row0 + r) * (10u * GB) + unsigned(l >> 2) * GB);
    const uint4 hd = __ldg(reinterpret_cast<const uint4*>(bp));
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp + QS + 32 * c)), q1 = __ldg(reinterpret_cast<const uint4*>(bp + QS + 16 + 32 * c));
    const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    uint32_t hw[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if constexpr (TY == 13) {   // qh[32]: bit IB of byte j is value j's fifth bit in run IB
        const uint4 h0 = __ldg(reinterpret_cast<const uint4*>(bp + 16)), h1 = __ldg(reinterpret_cast<const uint4*>(bp + 32));
        hw[0] = h0.x, hw[1] = h0.y, hw[2] = h0.z, hw[3] = h0.w, hw[4] = h1.x, hw[5] = h1.y, hw[6] = h1.z, hw[7] = h1.w;
    }
    uint4 w0[4], w1[4];
    for (int c0 = 0; c0 < n; c0 += CH) {
        const int m = min(CH, n - c0);
        if (c0) __syncthreads();
        for (int e = tid; e < m * 320; e += BT) {
            const int k = e / 320, u = e - k * 320, q = u >> 2;
            xs[k * kK25X + (q >> 1) * 9 + (q & 1) * 4 + (u & 3)] = __ldg(a.X + (__ldg(&J->y[c0 + k]) * 320 + u));
        }
        __syncthreads();
        float v[2][CH];
        if (!MORE || c0 == 0) k25_run<TY, 0>(qw, hw, hd, 2 * c, w0);
#pragma unroll
        for (int k = 0; k < CH; ++k) v[0][k] = k < m ? k25_dot(w0, xs + k * kK25X + l * 9) : 0.0f;
        if (!MORE || c0 == 0) k25_run<TY, 1>(qw, hw, hd, 2 * c + 1, w1);
#pragma unroll
        for (int k = 0; k < CH; ++k) v[1][k] = k < m ? k25_dot(w1, xs + k * kK25X + l * 9 + 4) : 0.0f;
#pragma unroll
        for (int k = 0; k < CH; ++k) tb[k * BT + tid] = make_float2(v[0][k], v[1][k]);
        __syncthreads();
        // thread (row, token, part) adds its part's runs in order; the parts as k_moe_rows's xor 1, xor 2
        const int i = tid / G, part = tid % G, k = i % CH, rr = i / CH;
        float s = 0.0f;
        if (rr < RB && k < m) {
            const float4* t = reinterpret_cast<const float4*>(tb + k * BT + rr * kK25P);
            const int e1 = 2 * ((part + 1) * 10 / G);
            for (int e = 2 * (part * 10 / G); e < e1; ++e) {
                const float4 f = t[e];
                s += f.x, s += f.y, s += f.z, s += f.w;
            }
        }
#pragma unroll
        for (int o = 1; o < G; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (part == 0 && rr < RB && k < m) a.Y[__ldg(&J->out[c0 + k]) * a.N + row0 + rr] = s;
    }
}

template <int TY, int CH, bool MORE, int G>
void rows_k25_go(const RowArgs& a, int njobs_cap, cudaStream_t s) {
    static_assert(G * CH <= kK25P, "a thread a row, token and part");
    k_moe_rows_k25<TY, CH, MORE, G><<<dim3(a.N / kK25R, njobs_cap), kK25R * kK25P, size_t(CH) * (kK25X * 16 + kK25R * kK25P * 8), s>>>(a);
}
template <int TY, int G>
void rows_k25_t(const RowArgs& a, int T, int njobs_cap, cudaStream_t s) {
    if (T <= 1) rows_k25_go<TY, 1, false, G>(a, njobs_cap, s);
    else if (T == 2) rows_k25_go<TY, 2, false, G>(a, njobs_cap, s);
    else rows_k25_go<TY, 2, true, G>(a, njobs_cap, s);
}
// true: launched. g: the lanes k_moe_rows would give a row, whose order of adding is kept
template <int TY>
bool rows_k25_launch(const RowArgs& a, int T, int g, int njobs_cap, cudaStream_t s) {
    if (a.phase == 2 || a.tk_n || a.K != 2560 || a.row_bytes != (TY == 13 ? 1760u : 1440u) || a.ldx_u != 320 || a.N % kK25R || T > MAXT || (g != 2 && g != 4) ||
        (!a.ep && (reinterpret_cast<uintptr_t>(a.wa) & 15)) || (a.sa & 15) || a.sa * NEXP >= (size_t(1) << 32)) return false;
    if (g == 2) rows_k25_t<TY, 2>(a, T, njobs_cap, s);
    else rows_k25_t<TY, 4>(a, T, njobs_cap, s);
    return true;
}
