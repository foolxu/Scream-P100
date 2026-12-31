// m5n_sdj.cuh (30 Dec 2026): the end of a window's MoE block in one launch, the same bits as k_mvTp (sd), k_mvTp (lup) and k_join2: the shared FFN's DOWN and the latents' way back, both
// 3,072 rows for the same sum, the exchange with the other card and the next reads. Three launches, each with its x to stage and its last rows to wait for: ~44 us in the engine for 15 us of memory.
#pragma once
#include "m5n_chain.cuh"
namespace m5n {
// a load that is made only if on; else the registers hold anything
__device__ __forceinline__ void ldq_on(uint4& q, const uint4* p, bool on) {
    asm volatile("{ .reg .pred on; setp.ne.s32 on, %5, 0; @on ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4]; }" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(p), "r"((int) on));
}
__device__ __forceinline__ void ldh_on(uint32_t& e, const unsigned short* p, bool on) {
    asm volatile("{ .reg .pred on; setp.ne.s32 on, %2, 0; @on ld.global.nc.u16 %0, [%1]; }" : "=r"(e) : "l"(p), "r"((int) on));
}
// 56 blocks of 16 warps. Warps 2 .. 15 take the rows, two at a time: a chunk is 28 rows of a block, and the last warp to finish one hands it over (own). Warps 0 and 1
// of all blocks make the tokens' joins, a part of 96 columns each (k_join2's warp w: columns 32 w .. of each 1,024; an SM stores 16 to 20 B a clock, and one SM a token took 4.6 us for them).
// The parts of the norms' sums go round as words that carry the exchange's number (red); own's words are put back to X4_NONE by the join, as its inbox's
constexpr int SJ_NB = 56, SJ_NW = 16, SJ_JW = 2, SJ_PW = SJ_NW - SJ_JW, SJ_C = FSC, SJ_L = LATC, SJ_R = 2, SJ_CH = SJ_PW * SJ_R, SJ_NCH = (N + SJ_CH - 1) / SJ_CH;
static_assert(SJ_NCH <= 2 * SJ_NB, "k_sd_go: two chunks a block");
struct SjQ { uint4 q[SJ_R]; uint32_t d[SJ_R]; };
template <int T>
__device__ __forceinline__ void sj_mul(const SjQ& R, const float4* px, int nc16, float (&s)[SJ_R * T], bool on) {
    float e[SJ_R], f[SJ_R];
#pragma unroll
    for (int r = 0; r < SJ_R; ++r) { const float v = __half2float(__ushort_as_half((unsigned short) R.d[r])); e[r] = v * 0.00390625f, f[r] = v * -32896.f; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 xx[T];
#pragma unroll
        for (int t = 0; t < T; ++t) xx[t] = px[(t * 4 + i) * nc16];
#pragma unroll
        for (int r = 0; r < SJ_R; ++r) {
            const uint4 u = R.q[r];
            const uint32_t a = (i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w) ^ 0x80808080u;
            const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = s[r * T + t];
                v = fmaf(w0, xx[t].x, v), v = fmaf(w1, xx[t].y, v), v = fmaf(w2, xx[t].z, v), v = fmaf(w3, xx[t].w, v);
                s[r * T + t] = v;
            }
        }
    }
    if (!on)
#pragma unroll
        for (int j = 0; j < SJ_R * T; ++j) s[j] = 0.f;   // (a lane without columns of lup)
}
struct SjIn { const int8_t *Qd, *Ql; const uint16_t *Sd, *Sl; const float *sh, *latn; };   // sd and lup with their x
struct SjOut { float* st; const float *nw1, *nw2; float *y1, *y2; unsigned* own; unsigned long long* red; };
// have the words of a warp's one or two parts landed? (v: them)
template <int NU>
__device__ __forceinline__ bool sj_there(volatile unsigned* const (&p)[2], bool on0, bool on1, float (&v)[NU][3]) {
    static_assert(NU <= 2, "k_sd_go: two parts a warp");
    bool in = true;
#pragma unroll
    for (int m = 0; m < NU; ++m)
#pragma unroll
        for (int j = 0; j < 3; ++j) v[m][j] = __uint_as_float(p[m][1024 * j]);
#pragma unroll
    for (int m = 0; m < NU; ++m)
#pragma unroll
        for (int j = 0; j < 3; ++j) in = in && (!(m ? on1 : on0) || come(v[m][j]));
    return __all_sync(0xffffffffu, in);
}
template <int T>
__global__ void __launch_bounds__(SJ_NW * 32) k_sd_go(const SjIn I, const SjOut O, Xch X, int c, const JoinC q, float eps) {
    constexpr int XC = SJ_C / 16 + 32;
    __shared__ float4 xs[T][4][XC];   // sd's x, then lup's (24 lanes')
    __shared__ float sm[2][T][32];
    __shared__ unsigned fin[2];
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, bl = blockIdx.x;
    const unsigned k = X.cnt[0];
    if (wp < SJ_JW) {
        constexpr int NU = (32 * T + SJ_NB * SJ_JW - 1) / (SJ_NB * SJ_JW);   // parts a warp
        float a[NU][3], b[NU][3], cc[NU][3], n1[NU][3], n2[NU][3], mine[NU][3], theirs[NU][3], v1[NU][3], v2[NU][3], s[2 * NU];
        const auto un = [&](int m) { return (m * SJ_JW + wp) * SJ_NB + bl; };
        const auto on = [&](int m) { return un(m) < 32 * T; };
        const auto tk = [&](int m) { return on(m) ? un(m) >> 5 : 0; };
        const int i0[2] = {(un(0) & 31) * 32 + lane, (un(1) & 31) * 32 + lane};
#pragma unroll
        for (int m = 0; m < NU; ++m) {
            const float* const st = O.st + (size_t) tk(m) * HCS * N + i0[m];
#pragma unroll
            for (int j = 0; j < 3; ++j) a[m][j] = st[1024 * j], b[m][j] = st[N + 1024 * j], cc[m][j] = st[2 * N + 1024 * j], n1[m][j] = O.nw1[i0[m] + 1024 * j], n2[m][j] = O.y2 ? O.nw2[i0[m] + 1024 * j] : 0.f;
        }
        __syncthreads();
        __syncthreads();
        const long long t0 = clock64();
        const auto late = [&] { if (clock64() - t0 > 30000000000LL) __trap(); };
        const auto w4 = [&](int m) { return (volatile unsigned*) O.own + (size_t) tk(m) * N + i0[m]; };
        const auto o4 = [&](int m) { return (volatile unsigned*) X.recv4 + (size_t) (k % XR8) * XS + (size_t) tk(m) * N + i0[m]; };
        {
            volatile unsigned* const pw[2] = {w4(0), NU > 1 ? w4(NU - 1) : w4(0)};
            while (!sj_there<NU>(pw, on(0), on(NU - 1), mine)) late();
        }
#pragma unroll
        for (int m = 0; m < NU; ++m)
            if (on(m))
#pragma unroll
                for (int j = 0; j < 3; ++j) ((volatile unsigned*) X.send4)[(size_t) (k % XR8) * XS + (size_t) tk(m) * N + i0[m] + 1024 * j] = __float_as_uint(mine[m][j]);
        {
            volatile unsigned* const po[2] = {o4(0), NU > 1 ? o4(NU - 1) : o4(0)};
            while (!sj_there<NU>(po, on(0), on(NU - 1), theirs)) late();
        }
#pragma unroll
        for (int m = 0; m < NU; ++m) {
            s[2 * m] = s[2 * m + 1] = 0.f;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float full = c == 0 ? mine[m][j] + theirs[m][j] : theirs[m][j] + mine[m][j];
                const float s0 = fmaf(q.h[0], full, fmaf(q.m[2], cc[m][j], fmaf(q.m[1], b[m][j], q.m[0] * a[m][j])));
                const float s1 = fmaf(q.h[1], full, fmaf(q.m[5], cc[m][j], fmaf(q.m[4], b[m][j], q.m[3] * a[m][j])));
                const float s2 = fmaf(q.h[2], full, fmaf(q.m[8], cc[m][j], fmaf(q.m[7], b[m][j], q.m[6] * a[m][j])));
                v1[m][j] = fmaf(q.w1[2], s2, fmaf(q.w1[1], s1, q.w1[0] * s0)), s[2 * m] = fmaf(v1[m][j], v1[m][j], s[2 * m]);
                v2[m][j] = fmaf(q.w2[2], s2, fmaf(q.w2[1], s1, q.w2[0] * s0)), s[2 * m + 1] = fmaf(v2[m][j], v2[m][j], s[2 * m + 1]);
                a[m][j] = s0, b[m][j] = s1, cc[m][j] = s2;
            }
        }
        warp_sums(s);
        const unsigned long long tag = (unsigned long long) (k + 1) << 32;
        const auto rw = [&](int m) { return (volatile unsigned long long*) O.red + 64 * tk(m); };
#pragma unroll
        for (int m = 0; m < NU; ++m)
            if (on(m)) {
                if (lane == 0) rw(m)[un(m) & 31] = tag | __float_as_uint(s[2 * m]), rw(m)[32 + (un(m) & 31)] = tag | __float_as_uint(s[2 * m + 1]);
                float* const st = O.st + (size_t) tk(m) * HCS * N + i0[m];
#pragma unroll
                for (int j = 0; j < 3; ++j) st[1024 * j] = a[m][j], st[N + 1024 * j] = b[m][j], st[2 * N + 1024 * j] = cc[m][j];
#pragma unroll
                for (int j = 0; j < 3; ++j) w4(m)[1024 * j] = X4_NONE, o4(m)[1024 * j] = X4_NONE;
            }
        for (;;) {
            bool in = true;
#pragma unroll
            for (int m = 0; m < NU; ++m) {
                const unsigned long long x = rw(m)[lane], y = rw(m)[32 + lane];
                s[2 * m] = __uint_as_float((unsigned) x), s[2 * m + 1] = __uint_as_float((unsigned) y);
                in = in && (!on(m) || ((unsigned) (x >> 32) == k + 1 && (unsigned) (y >> 32) == k + 1));
            }
            if (__all_sync(0xffffffffu, in)) break;
            late();
        }
        warp_sums(s);
#pragma unroll
        for (int m = 0; m < NU; ++m)
            if (on(m)) {
                const float r1 = rsqrtf(s[2 * m] / N + eps), r2 = rsqrtf(s[2 * m + 1] / N + eps);
                const size_t o = (size_t) tk(m) * N + i0[m];
#pragma unroll
                for (int j = 0; j < 3; ++j) O.y1[o + 1024 * j] = v1[m][j] * r1 * n1[m][j];
                if (O.y2)
#pragma unroll
                    for (int j = 0; j < 3; ++j) O.y2[o + 1024 * j] = v2[m][j] * r2 * n2[m][j];
            }
        return;
    }
    // x of both products first (an SM has one queue to the memory), then the rows' first rounds. A thread takes quad pt of every token's x of sd, and below 160 a second one: the last 64 of sd's or lup's 96
    constexpr int PT = SJ_PW * 32;
    static_assert(PT == 448 && SJ_C / 4 == 512 && SJ_L / 4 == 96, "k_sd_go: who stages which quad");
    const int pt = th - SJ_JW * 32;
    float4 v[2 * T];
    {
        const float4* const p = keep((const float4*) I.sh + pt);
        const float4* p2 = pt < 64 ? p + PT : (const float4*) I.latn + (pt < 160 ? pt - 64 : 0);
        const int st2 = pt < 64 ? SJ_C / 4 : LAT / 4;
#pragma unroll
        for (int t = 0; t < T; ++t, p2 += st2) v[2 * t] = __ldg(p + t * (SJ_C / 4)), v[2 * t + 1] = __ldg(p2);
    }
    if (pt == 0) fin[0] = 0u, fin[1] = 0u;
    __syncthreads();   // (the loads above are in the queue)
    if (pt == 0) x_next(X, k);
    // a warp's two pairs of rows (chunks bl and bl + SJ_NB), ten rounds of 512 columns in five steps of two, the loads two rounds ahead: 0: both pairs' lup (384 columns, 24 lanes), 1, 2: the first
    // pair's sd, 3, 4: the second's. So the products are written twice and not five times (code: m5n_gwr.cuh)
    const bool lon = lane < SJ_L / 16;
    const auto row = [&](int n) { return (bl + n * SJ_NB) * SJ_CH + (wp - SJ_JW) * SJ_R; };
    SjQ R[2];
    const uint4* pq; const unsigned short* ps; bool on;
    const auto ask_l = [&](int n) {
        const bool o = lon && row(n) < N;
        const size_t g = o ? row(n) : 0;
        const uint4* const q = keep((const uint4*) (I.Ql + g * SJ_L) + lane);
        const unsigned short* const s = keep((const unsigned short*) I.Sl + g * (SJ_L / 32) + (lane >> 1));
        ldq_on(R[n].q[0], q, o), ldq_on(R[n].q[1], q + SJ_L / 16, o), ldh_on(R[n].d[0], s, o), ldh_on(R[n].d[1], s + SJ_L / 32, o);
    };
    ask_l(0);
    {
        float4* const p = &xs[0][pt & 3][pt >> 2];
#pragma unroll
        for (int t = 0; t < T; ++t) p[t * 4 * XC] = v[2 * t];
        if (pt < 160)
#pragma unroll
            for (int t = 0; t < T; ++t) p[t * 4 * XC + PT / 4] = v[2 * t + 1];
    }
    __syncthreads();
    ask_l(1);
    float s[SJ_R * T], p0[SJ_R * T], p1[SJ_R * T];
#pragma unroll
    for (int j = 0; j < SJ_R * T; ++j) s[j] = 0.f;
#pragma unroll 1
    for (int i = 0; i < 5; ++i) {
        {
            const int n = i >> 1;   // step i + 1's rows
            on = i < 4 && row(n) < N;
            const size_t g = on ? row(n) : 0;
            pq = (const uint4*) (I.Qd + g * SJ_C) + 64 * (i & 1) + lane, ps = (const unsigned short*) I.Sd + g * (SJ_C / 32) + 32 * (i & 1) + (lane >> 1);
        }
        const float4* const x0 = &xs[0][0][lane] + (i ? 64 * ((i - 1) & 1) : SJ_C / 16);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sj_mul<T>(R[j], x0 + (i ? 32 * j : 0), XC, s, true);
            ldq_on(R[j].q[0], pq + 32 * j, on), ldq_on(R[j].q[1], pq + 32 * j + SJ_C / 16, on);
            ldh_on(R[j].d[0], ps + 16 * j, on), ldh_on(R[j].d[1], ps + 16 * j + SJ_C / 32, on);
            if (i == 0)
#pragma unroll
                for (int m = 0; m < SJ_R * T; ++m) (j ? p1 : p0)[m] = lon ? s[m] : 0.f, s[m] = 0.f;
        }
        if (i == 0 || (i & 1)) continue;
        const int n = (i >> 1) - 1, r0 = row(n);
#pragma unroll
        for (int m = 0; m < SJ_R * T; ++m) p0[m] = n ? p1[m] : p0[m];
        pack_sums<16>(s), pack_sums<16>(p0);
        const int id = pack_id<16>(lane);
        if (id < SJ_R * T && r0 < N) ((volatile float*) sm[n][id % T])[(wp - SJ_JW) * SJ_R + id / T] = s[0] + p0[0];
        __threadfence_block();
        unsigned at = 0;
        if (lane == 0) at = atomicAdd(&fin[n], 1u);
        if (__shfl_sync(0xffffffffu, at, 0) == SJ_PW - 1) {
            const int i0 = (bl + n * SJ_NB) * SJ_CH + lane;
            if (lane < SJ_CH && i0 < N)
#pragma unroll
                for (int t = 0; t < T; ++t) ((volatile unsigned*) O.own)[t * N + i0] = __float_as_uint(((volatile float*) sm[n][t])[lane]);
        }
#pragma unroll
        for (int m = 0; m < SJ_R * T; ++m) s[m] = 0.f;
        if (n == 0 && bl + SJ_NB >= SJ_NCH) break;
    }
}
}  // namespace m5n
