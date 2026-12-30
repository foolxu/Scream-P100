// q4e_exchange.cuh (27 Dec 2026, 404 Engine): what the two cards exchange after every token mixer and every MoE, and the router, made anew for the P100 for
// windows of 1 to 8 tokens and more. Every kernel here gives the bits of the ones it replaces: the same products, added in the same order.
//
// The exchange until now: the producer writes its rows to its own memory, a second kernel (one block) copies them to the other card and waits for the other
// card's, a third adds them to the residual. Here a row goes to the other card from the block that makes it, and the last blocks of that kernel's own grid go
// on as the combine. The three kernels and the two gaps between them are one launch.
//   A word is its own flag: an inbox holds XNIL (a NaN no f32 operation of the card makes) until a value lands in it, the reader puts XNIL back (engine-mg's
//   k_joinp, 21 Dec). No tag: 8 KB a token instead of 16, so 8 tokens fit one 64 KiB page of the other card (ds4: a kernel that writes two pages at once
//   takes 86-126 us instead of 13). No fence, no counter: the inbox slot is fixed when a graph is captured.
//   A block's rows leave as one store of its lanes side by side: PCIe packets of 32 (8 rows), 64 or 128 bytes, each on its own boundary. (Three engines dropped
//   "the producer sends": each row went out as a packet of 4 or 8 bytes, and a packet costs ~6 ns however small it is: ds4's 5,120 rows took 30 us.)
//   Why a slot is always clean: this card writes slot s again XR (4), at the least 2 exchanges later. It gets there only after it has had the other card's
//   rows of the exchange before, which a kernel sent that ran after the one that read slot s and put XNIL back.
#pragma once
#include "q4e_win.cuh"

namespace q4e {

constexpr unsigned XNIL = 0xFFFFFFFFu;
constexpr int XPAGE_T = 8;   // tokens a 64 KiB page of the other card holds (8 KB each): what one launch may send
// a value as the word that travels (a NaN with XNIL's bits becomes the card's own NaN: nobody waits for ever)
__device__ __forceinline__ unsigned x_bits(float v) {
    const unsigned u = __float_as_uint(v);
    return u == XNIL ? 0x7FFFFFFFu : u;
}
// the value of word p once it is there; u: what the first look gave. Leaves XNIL
__device__ __forceinline__ float x_take(unsigned* p, unsigned u) {
#pragma unroll 1
    for (unsigned n = 0; u == XNIL; ++n) {
        if (n == 1u << 27) __trap();   // half a minute and more: the other card is gone
        u = __ldcv(p);
    }
    *p = XNIL;
    return __uint_as_float(u);
}
// warp_sum(a) in lanes 0..15 and warp_sum(b) in lanes 16..31, in 5 shuffles instead of 10: every step adds the same two values, so the same bits
__device__ __forceinline__ float warp_sum2(float a, float b) {
    const bool h = threadIdx.x & 16;
    float s = h ? b : a;
    s += __shfl_xor_sync(0xffffffffu, h ? a : b, 16);
#pragma unroll
    for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// ---- one block's share of an exchange and its combine: NTH (256 or 512) columns from b NTH of token t, the four streams of the residual there.
// k_w_xchg's sum and k_w_combine's bits: r = fma(full * 2, sigmoid(inject), res); a chunk of 256 values' sum of squares as block_sum makes it (its second
// step adds the 8 warp sums as ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7))).
// OWN: this card's rows come through `own` as the other card's do through `in` (the producers of the same launch write both); else they are read from
// `part` and sent to `peer` here. ps: 4 NTH / 32 floats of shared memory, 16-byte aligned, nobody else's from here on.
// (No __restrict__ on what is read before the wait: the compiler must not move those loads behind it.)
template <int NTH, bool OWN>
__device__ __forceinline__ void xc_combine(int b, int t, const float* part, unsigned* own, unsigned* peer, unsigned* in, float* res, const float* li, float* sqp,
                                           float* ps) {
    static_assert(NTH == 256 || NTH == 512, "xc_combine: blocks of 256 or 512 threads");
    constexpr int HB = NTH / 256, NW = NTH / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = b * NTH + tid;
    const size_t at = (size_t) t * N + col;
    float* rp = res + (size_t) t * D + col;
    float r[HC], g[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) r[s] = rp[s * N];
    const float inj = li[t * (LR + HC) + LR + (lane & 3)];
    unsigned m;
    if constexpr (OWN) {
        m = __ldcv(own + at);
    } else {
        m = x_bits(part[at]);
        peer[at] = m;
    }
    const float gl = sigm(inj);   // stream (lane & 3)'s gate, then all four
#pragma unroll
    for (int s = 0; s < HC; ++s) g[s] = __shfl_sync(0xffffffffu, gl, s);
    const unsigned w = __ldcv(in + at);
    float mine;
    if constexpr (OWN) mine = x_take(own + at, m);
    else mine = __uint_as_float(m);
    const float f2 = (mine + x_take(in + at, w)) * 2.f;
    float q[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        r[s] = fmaf(f2, g[s], r[s]);
        rp[s * N] = r[s];
        q[s] = __fmul_rn(r[s], r[s]);   // (__fmul_rn: not fused into the first addition, as in k_w_combine)
    }
    // the four warp sums in one butterfly of 6 shuffles: stream s ends in lanes 8 s .. 8 s + 7
    const bool h16 = lane & 16, h8 = lane & 8;
    float a = h16 ? q[2] : q[0], c = h16 ? q[3] : q[1];
    a += __shfl_xor_sync(0xffffffffu, h16 ? q[0] : q[2], 16);
    c += __shfl_xor_sync(0xffffffffu, h16 ? q[1] : q[3], 16);
    float s = h8 ? c : a;
    s += __shfl_xor_sync(0xffffffffu, h8 ? a : c, 8);
#pragma unroll
    for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((lane & 7) == 0) ps[(lane >> 3) * NW + warp] = s;
    __syncthreads();
    if (tid < HC * HB) {   // thread 4 h + s: chunk h of the block, stream s
        const int st = tid & 3, h = tid >> 2;
        const float4* p = (const float4*) (ps + st * NW + 8 * h);
        const float4 x = p[0], y = p[1];
        sqp[t * 32 + 8 * st + b * HB + h] = ((x.x + y.x) + (x.z + y.z)) + ((x.y + y.y) + (x.w + y.w));
    }
}

// A: the exchange and the combine alone, after any producer that left its rows in `part`: k_w_xchg8 / k_w_xchg + k_w_combine in one launch.
// Grid (N / 256, tokens), at most XPAGE_T tokens a launch: a bigger window is two launches, a page each
__global__ void __launch_bounds__(256) k_w_xc(const float* part, unsigned* peer, unsigned* in, float* res, const float* li, float* sqp) {
    __shared__ __align__(16) float ps[HC * 8];
    xc_combine<256, false>(blockIdx.x, blockIdx.y, part, nullptr, peer, in, res, li, sqp, ps);
}

// B: the token mixer's last product (2048 x 2048 Q8_0: ssm_out, wo) with its exchange and combine. k_gq8's sums for NG groups of TT tokens.
// Grid (NG, gy), all of it on the card at once: block (z, y) makes rows of tokens z TT .. z TT + TT - 1, np times RB = WPB RPW rows, then rl of the rows that
// are left (gq8x_rl), spread over the SMs, 8 rows (a packet of 32 bytes) a block (k_gq8 gives them to the first few blocks in full, the other SMs idle: 256 of
// 2048 rows at 3 and 4 tokens are 16 blocks of 16).
// After each time the block's rows go out together, to this card's own words and to the other card's inbox. The last TT N / (32 WPB) blocks of a group go on
// with the combine of its tokens. Dynamic shared memory: TT (2048 + 256) floats
// the rows left over, a block (on the host, for the launch): as few as spread them over gy blocks, in whole groups of 8
inline int gq8x_rl(int rest, int gy) { return ((rest + gy - 1) / gy + 7) / 8 * 8; }
template <int RPW, int TT, int NG, int WPB>
__global__ void __launch_bounds__(WPB * 32, WPB == 16 ? (TT <= 3 ? 2 : 1) : TT == 1 ? 5 : TT == 2 ? 3 : 1)
k_gq8x(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X, int np, int rl, unsigned* own, unsigned* peer, unsigned* in,
       float* res, const float* li, float* sqp) {
    constexpr int KK = N, NC = KK / 512, KP = KK + KK / 8, NT = WPB * 32, RB = WPB * RPW, HX = KK / 4 / NT, HB = N / NT;
    extern __shared__ __align__(16) float xsx[];
    __shared__ __align__(16) unsigned ys[2][TT * RB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, z = blockIdx.x, y = blockIdx.y, gy = gridDim.y, k0 = warp * RPW;
    const size_t zo = (size_t) z * TT * N;
    {   // the group's x, 4 floats of padding after 32 (no bank conflicts), all loads of a thread in flight at once
        const float4* g = (const float4*) (X + zo) + tid;
        float4* sx = (float4*) (xsx + 4 * tid + 4 * (tid >> 3));
        float4 v[TT][HX];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int h = 0; h < HX; ++h) v[t][h] = g[t * (KK / 4) + h * NT];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int h = 0; h < HX; ++h) sx[t * (KP / 4) + h * (NT + NT / 8)] = v[t][h];
    }
    __syncthreads();
    const int8_t* ql = q + 16 * lane;
    const __half* dl = d + (lane >> 1);
    const float* xl = xsx + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
    for (int p = 0; p <= np; ++p) {
        const int nr = p < np ? RB : rl, b0 = p < np ? (p * gy + y) * RB : np * gy * RB + y * rl;   // this block's rows b0 .. b0 + nr - 1
        if (nr == 0 || b0 >= N) break;
        if (k0 < nr) {
            int4 w[RPW][NC];
            float sc[RPW][NC], a[RPW][TT];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int r = min(b0 + k0 + i, N - 1);
                const int4* wr = (const int4*) (ql + (size_t) r * KK);
                const __half* dr = dl + (size_t) r * (KK >> 5);
#pragma unroll
                for (int j = 0; j < NC; ++j) w[i][j] = __ldg(wr + 32 * j), sc[i][j] = __half2float(dr[16 * j]);
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float wf[RPW][16];
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    const uint32_t u[4] = {(uint32_t) w[i][j].x, (uint32_t) w[i][j].y, (uint32_t) w[i][j].z, (uint32_t) w[i][j].w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 f = s8x4d<dc_of(TT)>(u[k]);
                        wf[i][4 * k] = f.x, wf[i][4 * k + 1] = f.y, wf[i][4 * k + 2] = f.z, wf[i][4 * k + 3] = f.w;
                    }
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float xv[16];
#pragma unroll
                    for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xl + 576 * j + t * KP + v);
#pragma unroll
                    for (int i = 0; i < RPW; ++i) {
                        float s = 0.f;
#pragma unroll
                        for (int v = 0; v < 16; ++v) s += wf[i][v] * xv[v];
                        a[i][t] += sc[i][j] * s;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float s = warp_sum(a[i][t]);
                    if (lane == 0) ys[p & 1][t * RB + k0 + i] = x_bits(0.f + s);   // k_gq8's y (no gate, scale 1, nothing to add to)
                }
        }
        __syncthreads();
        if (tid < TT * RB) {   // the rows out, a packet a token (ys has two halves: the next time's sums go into the other one meanwhile)
            const int t = tid / RB, k = tid % RB;
            if (k < nr && b0 + k < N) {
                const unsigned v = ys[p & 1][tid];
                const size_t at = zo + (size_t) t * N + b0 + k;
                peer[at] = v;
                own[at] = v;
            }
        }
    }
    const int e = y - (gy - TT * HB);
    if (e >= 0) xc_combine<NT, true>(e % HB, z * TT + e / HB, nullptr, own, nullptr, in, res, li, sqp, xsx);
}

// B: the experts' down with the shared expert's, the exchange and the combine: k_w_moe_down3<TY, RPW, true>'s sums. Grid (tokens, row groups) as there; a
// block's 8 RPW rows go out together; the last 8 blocks of a token go on with its combine. (The gate's logit is loaded at the start, not after the sums.)
// 4 blocks an SM as k_w_moe_down3 (64 registers a thread)
template <int TY, int RPW>
__global__ void __launch_bounds__(256, 4) k_w_moe_down3x(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel,
                                                         const float* __restrict__ wsel, const float* __restrict__ h, const int8_t* __restrict__ shq,
                                                         const __half* __restrict__ shd, const float* __restrict__ shh, const float* __restrict__ gs, int gstride,
                                                         unsigned* own, unsigned* peer, unsigned* in, float* res, const float* li, float* sqp) {
    constexpr int RB = 8 * RPW;
    const int t = blockIdx.x, gy = gridDim.y;
    __shared__ __align__(16) float hs[32 * 68];
    __shared__ float sx[64];
    __shared__ __align__(16) unsigned ys[2][RB];
    const float gl = gs[t * gstride];
    stage68<q6t(TY)>(h + t * 8 * 256, hs, q6t(TY) ? nullptr : sx, 8 * 256);
    __syncthreads();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int k = lane >> 2, qq = lane & 3, pc = 4 * k + qq;
    const float* xq = hs + 68 * pc;
    const float s0 = q6t(TY) ? 0.f : sx[2 * pc], s1 = q6t(TY) ? 0.f : sx[2 * pc + 1];
    const float wk = wsel[t * 8 + k], g = sigm(gl);
    const size_t eoff = (size_t) sel[t * 8 + k] * ebytes;
    for (int yb = blockIdx.y, p = 0; yb < N / RB; yb += gy, p ^= 1) {
        KQ<TY> dq[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = (yb * RPW + i) * 8 + warp;
            kq_load<TY>(Dw + eoff + (size_t) r * rb, qq, dq[i], TY == T_Q6_KX ? q6x_ddn(Dw + eoff, r) : nullptr);
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = (yb * RPW + i) * 8 + warp;
            float v = wk * kq_dot<TY>(dq[i], qq, xq, s0, s1);
            v = warp_sum(v);
            const int2 w2 = __ldg((const int2*) (shq + (size_t) r * 256 + 8 * lane));
            const float4 f0 = s8x4d<2>((uint32_t) w2.x), f1 = s8x4d<2>((uint32_t) w2.y);
            const float wf[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            const float sc = __half2float(shd[(size_t) r * 8 + (lane >> 2)]);
            const float4 x0 = *(const float4*) (shh + t * 256 + 8 * lane), x1 = *(const float4*) (shh + t * 256 + 8 * lane + 4);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float sv = 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) sv += wf[u] * xv[u];
            float a = 0.f;
            a += sc * sv;
            a = warp_sum(a);
            if (lane == 0) {
                const float ym = 0.f + v;
                const float scale = 1.f;
                ys[p][i * 8 + warp] = x_bits(ym + g * scale * a);
            }
        }
        __syncthreads();
        if (tid < RB) {
            const unsigned v = ys[p][tid];
            const size_t at = (size_t) t * N + yb * RB + tid;
            peer[at] = v;
            own[at] = v;
        }
    }
    const int e = blockIdx.y - (gy - N / 256);
    if (e >= 0) xc_combine<256, true>(e, t, nullptr, own, nullptr, in, res, li, sqp, hs);
}

// ---- the router, its picks and the shared expert's gate | up + swiglu in one launch for windows of 1 to 8 tokens (k_router_sh stops at 3: it stages every
// token's x whole and has 65 blocks, so from 4 tokens on, one block an SM, 9 of them would wait for a second wave). Here RW_BLOCKS = 54 blocks of 256 threads,
// one an SM whatever the window:
//   blocks 0 .. RW_RB - 1: the router's 257 BF16 rows, 12 a block, two a warp (a token's x read once for both rows; k_router's sums);
//   the others: the shared expert's rows, a warp gate row i and up row 256 + i (k_gq8's sums), then silu(gate) up (k_router_sh's shared blocks);
//   the picks wait in warps of the last router block that have no rows: a logit is its own flag (XNIL, as the exchange's words), so no fence, no count and no
//   "last block". Until the logits come they go through the picks once on made-up numbers: then that code is in the SM's instruction cache when it counts
//   (straight code that runs once costs ~0.3 us a KB: bench/mb_icache.cu).
//   x: up to 5 tokens whole in shared memory (45 KB; a block may have 48), 6 to 8 in two halves, the second kept in registers while the first is used.
// lg: [tokens][256] words, XNIL before and after; gate: row 256's logit a token (the shared expert's gate), gstride apart
constexpr int RW_ROWS = 257, RW_WARPS = 6, RW_RB = (RW_ROWS + 2 * RW_WARPS - 1) / (2 * RW_WARPS), RW_FH = 256, RW_BLOCKS = RW_RB + RW_FH / 8;
template <int TT>
struct RwX {
    static constexpr int NS = TT <= 5 ? 1 : 2, SP = (N + N / 8) / NS;   // parts of x, floats a token in shared memory at a time
    static constexpr size_t SM = (size_t) TT * SP * 4;
};
// 1024 columns of every token's x (thread e: 4 e .. 4 e + 3) into shared memory, 4 floats of padding after 32; at: where the part starts (in float4s)
template <int TT, int SP>
__device__ __forceinline__ void rw_stage(float* xs, const float4 (&v)[TT], int at) {
    float4* sx = (float4*) (xs + 4 * threadIdx.x + 4 * (threadIdx.x >> 3)) + at;
#pragma unroll
    for (int t = 0; t < TT; ++t) sx[t * (SP / 4)] = v[t];
}
template <int TT, bool REH = true>
__global__ void __launch_bounds__(256) k_router_w(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ gate, int gstride, unsigned* lg,
                                                   int* __restrict__ sel, float* __restrict__ wsel, const int8_t* __restrict__ q, const __half* __restrict__ d,
                                                   float* __restrict__ hsh) {
    static_assert(TT >= 1 && TT <= 8, "k_router_w: 1 to 8 tokens");
    constexpr int KK = N, NC = KK / 512, NS = RwX<TT>::NS, SP = RwX<TT>::SP, CS = NC / NS, HALF = (1024 + 128) / 4;
    extern __shared__ __align__(16) float xsw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // everything from memory in flight first: both halves of x, then the rows' weights
    float4 xm[2][TT];
    {
        const float4* g = (const float4*) X + tid;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int t = 0; t < TT; ++t) xm[h][t] = g[t * (KK / 4) + h * 256];
    }
    float a[2][TT];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
    if ((int) blockIdx.x >= RW_RB) {   // ---------------------------------------------------------------- the shared expert's rows
        const int i = (blockIdx.x - RW_RB) * 8 + warp;
        int4 w[2][NC];
        float sc[2][NC];
        const int4* wq = (const int4*) (q + (size_t) i * KK) + lane;
        const __half* dq = d + (size_t) i * (KK >> 5) + (lane >> 1);
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int j = 0; j < NC; ++j) w[g][j] = __ldg(wq + g * (RW_FH * KK / 16) + 32 * j), sc[g][j] = __half2float(dq[g * RW_FH * (KK >> 5) + 16 * j]);
        rw_stage<TT, SP>(xsw, xm[0], 0);
        if (NS == 1) rw_stage<TT, SP>(xsw, xm[1], HALF);
        __syncthreads();
        const float* xb = xsw + 16 * lane + 4 * (lane >> 1);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (NS == 2 && j == CS) {
                __syncthreads();
                rw_stage<TT, SP>(xsw, xm[1], 0);
                __syncthreads();
            }
            float wf[2][16];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t u[4] = {(uint32_t) w[g][j].x, (uint32_t) w[g][j].y, (uint32_t) w[g][j].z, (uint32_t) w[g][j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4d<dc_of(TT)>(u[k]);
                    wf[g][4 * k] = f.x, wf[g][4 * k + 1] = f.y, wf[g][4 * k + 2] = f.z, wf[g][4 * k + 3] = f.w;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xv[16];
#pragma unroll
                for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + 576 * (j % CS) + t * SP + v);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; ++v) s += wf[g][v] * xv[v];
                    a[g][t] += sc[g][j] * s;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum2(a[0][t], a[1][t]), up = __shfl_sync(0xffffffffu, s, 16);
            if (lane == 0) {
                const float gv = 0.f + 1.f * 1.f * s, uv = 0.f + 1.f * 1.f * up;   // k_gq8's y (g 1, scale 1, no acc)
                hsh[t * RW_FH + i] = silu(gv) * uv;
            }
        }
        return;
    }
    // ------------------------------------------------------------------------------------------------ the router's rows r0, r0 + 1
    const int r0 = blockIdx.x * 2 * RW_WARPS + 2 * warp;
    const bool has = warp < RW_WARPS && r0 < RW_ROWS;
    uint2 wr[2][NC][4];
    if (has) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint2* wq = (const uint2*) W + (size_t) min(r0 + i, RW_ROWS - 1) * (KK / 4) + lane;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int u = 0; u < 4; ++u) wr[i][c][u] = __ldg(wq + 128 * c + 32 * u);
        }
    }
    rw_stage<TT, SP>(xsw, xm[0], 0);
    if (NS == 1) rw_stage<TT, SP>(xsw, xm[1], HALF);
    __syncthreads();
    const float* xb = xsw + 4 * lane + 4 * (lane >> 3);
#pragma unroll
    for (int hf = 0; hf < NS; ++hf) {
        if (hf) {
            __syncthreads();
            rw_stage<TT, SP>(xsw, xm[1], 0);
            __syncthreads();
        }
        if (has) {
#pragma unroll
            for (int c = 0; c < CS; ++c) {
                float4 wf[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int u = 0; u < 4; ++u) wf[i][u] = bf4(wr[i][hf * CS + c][u]);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float4 x0[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xb + t * SP + 576 * c + 144 * u);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float s = 0.f;
#pragma unroll
                        for (int u = 0; u < 4; ++u) s += wf[i][u].x * x0[u].x + wf[i][u].y * x0[u].y + wf[i][u].z * x0[u].z + wf[i][u].w * x0[u].w;
                        a[i][t] += s;
                    }
                }
            }
        }
    }
    if (has) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum2(a[0][t], a[1][t]);
            if ((lane & 15) == 0) {
                const int r = r0 + (lane >> 4);
                if (r < RW_ROWS - 1) lg[t * (RW_ROWS - 1) + r] = x_bits(s);
                else if (r == RW_ROWS - 1) gate[t * gstride] = s;
            }
        }
    }
    if ((int) blockIdx.x != RW_RB - 1 || warp < 8 - TT) return;
    // ------------------------------------------------------------------------------------------------ the picks: warp 8 - TT + t takes token t
    const int t = warp - (8 - TT);
    unsigned* lt = lg + t * (RW_ROWS - 1) + lane;
#pragma unroll 1
    for (int pass = REH ? 0 : 1; pass < 2; ++pass) {   // 0: on made-up numbers, nothing stored; 1: on the logits
        float v[8];
        if (pass) {
            unsigned u[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = __ldcv(lt + 32 * j);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = x_take(lt + 32 * j, u[j]);
        } else {
            const float f = 0.01f * (float) (lane + 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = f + (float) j;
        }
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        // k_route3's picks as k_router_t (q4e_turbo.cuh) makes them: eight times the largest, equal values: the lowest index
        float ws = 0.f, pv = 0.f;
        int pi = 0;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const float lm = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
            float m = lm;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            int id = 1024;   // this lane's lowest place of the maximum
#pragma unroll
            for (int j = 7; j >= 0; --j)
                if (v[j] == m) id = lane + 32 * j;
            const unsigned hit = __ballot_sync(0xffffffffu, lm == m);
            if (hit & (hit - 1)) {   // several lanes hold it
#pragma unroll 1
                for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
            } else {
                id = __shfl_sync(0xffffffffu, id, __ffs(hit) - 1);
            }
            ws += m;
            if (lane == k) pv = m, pi = id;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (id == lane + 32 * j) v[j] = -1.f;
        }
        if (pass && lane < 8) sel[t * 8 + lane] = pi & 255, wsel[t * 8 + lane] = pv / ws;
    }
}

}  // namespace q4e
