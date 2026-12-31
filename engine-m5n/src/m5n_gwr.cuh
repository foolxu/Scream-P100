// m5n_gwr.cuh (30 Dec 2026): the first launch of a window's MoE block: the router, the latents' DOWN and the mixer's input product (gw, or an attention block's aw) in one, and the picks made inside
// it, the same bits as k_mv_bf16x4sT, k_mvTp (twice) and k_router4_T. The router had to wait until gw left the SMs, so the experts were known 87 us after a block's start; here it is ~20 us, and a
// missing expert's way from the RAM is hidden behind the rest of the product.
#pragma once
#include "m5n_sdj.cuh"
namespace m5n {
struct GwIn { const int8_t* Q; const uint16_t* S; int rows; const float* xa; const uint16_t* Rw; const int8_t* Ql; const uint16_t* Sl; const float* xr; };   // the product and its x; router, latents' DOWN and theirs
struct GwOut { float* y; int ldy; float* lat; unsigned* rl; unsigned *ctr, *ctr_old; float* hl; };   // rl: the router's sums on their way to the picks (TWMAX x NE words, X4_NONE: not there yet). ctr: the next pair of rows nobody has yet; ctr_old: the launch before's, set back here.
struct GwPick { const float* bias; float scale; int* sel; float* wsel; int* hsel; const volatile int* tab; int *dslot, *dmiss; };   // k_router4_T's
constexpr int GW_NB = 56, GW_NW = 16, GW_W = GW_NB * GW_NW;   // 896 warps: 512 with a row of the router, 384 with two of the latents' DOWN: 6 KB each. Then two rows of the product each
static_assert(NE + LAT / 2 == GW_W && N == 3072, "k_gwr: the first item of every warp");
__device__ __forceinline__ void ldd_on(uint32_t& a, uint32_t& b, const uint2* p, bool on) {
    asm volatile("{ .reg .pred on; setp.ne.s32 on, %3, 0; @on ld.global.nc.v2.u32 {%0, %1}, [%2]; }" : "=r"(a), "=r"(b) : "l"(p), "r"((int) on));
}
// an atomic whose answer is waited for only where it is used
__device__ __forceinline__ void ticket_on(uint32_t& a, unsigned* p, bool on) {
    asm volatile("{ .reg .pred on; setp.ne.s32 on, %2, 0; @on atom.global.add.u32 %0, [%1], 1; }" : "=r"(a) : "l"(p), "r"((int) on));
}
#ifndef GW_ST   // how many items of the product a warp has from the start (the others are handed out as the warps go: some SMs get 10 % less from the memory)
#define GW_ST 2
#endif
// k_router4_T for the block's token, its 512 sums in the threads
__device__ __forceinline__ void gw_pick(float logit, const GwPick& P, int at, unsigned long long (&cand)[NE / 32][16], float (&sg)[NE], float (&pw)[TK]) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float own = sigm(logit);
    sg[t] = own;
    unsigned long long k = (unsigned long long) ord_key(own + P.bias[t]) << 32 | (uint32_t) ~t;
#pragma unroll 1
    for (int b = 1, d = NE / 64; d;) {   // a warp sorts its 32 (b = 1 .. 16), then the warps' best 16 are merged by halves: k_router4_T's steps, each written once
        bool go = true;
        if (b <= 16) k = k_better(k, 2 * b - 1, b);
        else {
            if (w < 2 * d && lane < 16) cand[w][lane] = k;
            __syncthreads();
            go = w < d;
            if (go && lane < 16) { const unsigned long long o = cand[w + d][15 - lane]; if (o > k) k = o; }
        }
        if (go)
#pragma unroll 1
            for (int j = b < 16 ? b >> 1 : 8; j; j >>= 1) k = k_better(k, j, j);
        if (b <= 16) b <<= 1;
        else d >>= 1;
    }
    if (w) return;
    const int e = (int) ~(uint32_t) k;
    const bool mine = lane < TK;
    float p = 0.f;
    if (mine) {
        const int sl = P.tab[e];
        p = sg[e], pw[lane] = p;
        P.sel[at + lane] = e, P.dslot[at + lane] = sl < 0 ? 0 : sl, P.dmiss[at + lane] = sl < 0;
        ((volatile int*) P.hsel)[at + lane + (sl < -1)] = e;   // (sl < -1: never; the address waits for the table's word, for the host changes the table as soon as it sees the pick)
    }
    __syncwarp();
    float s = 0.f;
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < TK; ++i) s += pw[i];
        s = fmaxf(s, 6.103515625e-5f);
    }
    s = __shfl_sync(0xffffffffu, s, 0);
    if (mine) P.wsel[at + lane] = p / s * P.scale;
}
// The code is a budget of its own (30 Dec, mb_koda.cu): an SM keeps 128 KB of it, the kernels of a block go round, and a kernel that fell out waits for its code behind the data's loads: 0.5 to 0.8 us a KB.
// So this one has every body once: six rounds of 512 columns are three times two (the loads are two rounds ahead, and the registers' names come round after two), and the latents' DOWN and the product go
// through the same loop. 48 KB as straight code: 110 us in the engine, 83 in a bench that ran nothing else
template <int T>
__global__ void __launch_bounds__(GW_NW * 32) k_gwr(const GwIn I, const GwOut O, const GwPick P) {
    constexpr int NC = N / 16, NX = T == 1 ? 2 : 1, XT = NX * T;   // a token's two x stay in shared memory (a block may have 48 KB of it), else xa takes xr's place
    __shared__ float4 xs[NX][T][4][NC];
    constexpr int NP = NE / 2 + NE / 2 + TK / 2;   // the picks' room: four tokens' where x was, before the next one
    constexpr bool OV = T == 4;
    __shared__ unsigned long long room[OV ? 1 : NP];
    auto& cand = *(unsigned long long (*)[NE / 32][16]) (OV ? (unsigned long long*) xs : room);
    float (&sg)[NE] = *(float (*)[NE]) (&cand[0][0] + NE / 2);
    float (&pw)[TK] = *(float (*)[TK]) (&cand[0][0] + NE);
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, bl = blockIdx.x, w0 = wp * GW_NB + bl;
    const bool rt = w0 < NE;
    float4 v[2 * XT];   // a thread's quads of each x: th and, below 256, th + 512
    const auto ask_x = [&](bool next) {
        const float4* const p = keep((const float4*) (next ? I.xa : I.xr) + th);
        const float4* const p2 = keep(p + (th < N / 4 - 512 ? 512 : 0));
#pragma unroll
        for (int t = 0; t < T; ++t) v[2 * t] = __ldg(p + t * (N / 4)), v[2 * t + 1] = __ldg(p2 + t * (N / 4));
        if (NX == 2) v[2 * XT - 2] = __ldg((const float4*) I.xa + th), v[2 * XT - 1] = __ldg((const float4*) I.xa + th + (th < N / 4 - 512 ? 512 : 0));
    };
    const auto put_x = [&] {
        float4* const p = &xs[0][0][th & 3][th >> 2];
#pragma unroll
        for (int t = 0; t < XT; ++t) p[t * 4 * NC] = v[2 * t];
        if (th < N / 4 - 512)
#pragma unroll
            for (int t = 0; t < XT; ++t) p[t * 4 * NC + 128] = v[2 * t + 1];
    };
    ask_x(false);
    __syncthreads();   // (x is in the queue before the rows)
    // a warp's items: 0: its row of the router or its two of the latents' DOWN, then two rows of the product each: nst from the start, the others by ticket
    const int np = I.rows / 2, nst = np / GW_W < GW_ST ? np / GW_W : GW_ST;
    SjQ R[2];
    if (th == 0 && bl == GW_NB - 1) *(volatile unsigned*) O.ctr_old = 0u;
    const uint4* pq; const unsigned short* ps; bool on;   // where the next two rounds are: of two rows in Q8_0, or of the router's row (pq alone)
    const auto at = [&](bool lat, int pr) {
        on = pr < (lat ? LAT / 2 : np);
        const int g = on ? pr : 0;
        pq = (const uint4*) ((lat ? I.Ql : I.Q) + (size_t) g * (2 * N)) + lane, ps = (const unsigned short*) (lat ? I.Sl : I.S) + (size_t) g * (2 * N / 32) + (lane >> 1);
    };
    const auto ask = [&](int j) {
        ldq_on(R[j].q[0], pq + 32 * j, on), ldq_on(R[j].q[1], pq + 32 * j + NC, on);
        ldh_on(R[j].d[0], ps + 16 * j, on), ldh_on(R[j].d[1], ps + 16 * j + N / 32, on);
    };
    const auto ask_rt = [&](int j) {   // four times 128 columns (k_mv_bf16x4sT)
        const uint2* const p = (const uint2*) pq + 128 * j;
        const uint2 a = __ldg(p), b = __ldg(p + 32), c = __ldg(p + 64), d = __ldg(p + 96);
        R[j].q[0] = make_uint4(a.x, a.y, b.x, b.y), R[j].q[1] = make_uint4(c.x, c.y, d.x, d.y);
    };
    at(true, rt ? 0 : w0 - NE);
    if (rt) pq = (const uint4*) ((const uint2*) (I.Rw + (size_t) w0 * N) + lane), ask_rt(0);
    else ask(0);
    put_x();
    __syncthreads();
    if (rt) ask_rt(1);
    else ask(1);
#pragma unroll 1
    for (int n = 0, g = 0, gn; ; ++n, g = gn) {
        uint32_t tk;
        ticket_on(tk, O.ctr, lane == 0 && n >= nst);
        float s[2 * T];
#pragma unroll
        for (int j = 0; j < 2 * T; ++j) s[j] = 0.f;
        const bool first = n == 0;
#pragma unroll 1
        for (int h = 0; h < 3; ++h) {
            if (h < 2) pq += rt && first ? 128 : 64, ps += 32;   // this item's next two rounds
            else {
                if (NX == 1 && first) ask_x(true);
                gn = n < nst ? n * GW_W + w0 : nst * GW_W + (int) __shfl_sync(0xffffffffu, tk, 0);
                at(false, gn);
            }
            if (rt && first) {
                const float4* const x0 = &xs[0][0][lane & 3][lane >> 2] + 64 * h;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 u = R[j].q[k >> 1];
                        const uint32_t a = k & 1 ? u.z : u.x, b = k & 1 ? u.w : u.y;
                        const float f0 = __uint_as_float(a << 16), f1 = __uint_as_float(a & 0xffff0000u), f2 = __uint_as_float(b << 16), f3 = __uint_as_float(b & 0xffff0000u);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const float4 x = x0[t * 4 * NC + 8 * (4 * j + k)];
                            s[t] = fmaf(f0, x.x, s[t]), s[t] = fmaf(f1, x.y, s[t]), s[t] = fmaf(f2, x.z, s[t]), s[t] = fmaf(f3, x.w, s[t]);
                        }
                    }
                    if (h == 2) ask(j);
                    else ask_rt(j);
                }
            } else {
                const float4* const x0 = &xs[first ? 0 : NX - 1][0][0][lane] + 64 * h;
#pragma unroll
                for (int j = 0; j < 2; ++j) sj_mul<T>(R[j], x0 + 32 * j, NC, s, true), ask(j);
            }
        }
        pack_sums<16>(s);
        const int id = pack_id<16>(lane), i0 = first ? (rt ? w0 : 2 * (w0 - NE)) : 2 * g, ld = first ? (rt ? NE : LAT) : O.ldy;   // (the router's: one row, the first T sums)
        if (id < (rt && first ? T : 2 * T)) {
            const size_t to = (size_t) (id % T) * ld + i0 + id / T;
            ((volatile float*) (first ? (rt ? (float*) O.rl : O.lat) : O.y))[to] = s[0];
            if (first && !rt && O.hl) ((volatile float*) O.hl)[to] = s[0];   // M5N_CPU: the latents to the processor (each word says itself that it is there)
        }
        if (first) {
            const auto picks = [&] {   // this block's token's
                volatile unsigned* const w = O.rl + bl * NE + th;
                const long long t0 = clock64();
                float own;
                for (;;) {
                    own = __uint_as_float(*w);
                    if (__all_sync(0xffffffffu, come(own))) break;
                    if (clock64() - t0 > 30000000000LL) __trap();
                }
                *w = X4_NONE;
                gw_pick(own, P, bl * TK, cand, sg, pw);
            };
            if (NX == 1) {
                __syncthreads();
                if (OV && bl < T) { picks(); __syncthreads(); }
                put_x();
                __syncthreads();
            } else if (bl < T) __syncthreads();
            if (!OV && bl < T) picks();
        }
        if (gn >= np) break;
    }
}
}  // namespace m5n
