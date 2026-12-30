// q4e_gdnstate.cuh (27 Dec 2026, 404 Engine): the recurrence of the gated delta nets (k_w_gdn, q4e_win.cuh) made anew for the P100. The same sums in the same
// order: k_w_gdn's bits at every window size.
//   where: a head's 128 columns meet only in the norms of q and k (over the rows) and in the output's group norm, so 32 blocks of 320 threads, one an SM, take
//   half a head (64 columns) each: 32 SMs instead of 16. Warps 0 - 7 hold the state in registers, 32 rows (keys) x 32 columns a warp: 4 row groups x 2 warps;
//   warps 8 and 9 make v's convolution and the gates and write the log;
//   order: a column's sums run over rows 0 .. 127 one after another as before: a row group adds its 32 rows to what the group before it left in shared memory;
//   half the walks: pass p ends token p - 1 (its update of the state, q . S) and begins token p (its decay, k . S) in one walk over the rows: T + 1 walks a
//   window instead of 2 T;
//   little code: the loops over tokens, passes and row groups stay loops: a P100 fetches straight code that runs once at ~0.3 us a KB (bench/mb_icache.cu);
//   the group norm: every 32 columns' sum of squares goes to the head's other block as one 8-byte word with the launch's number in its upper half, all tokens
//   together at the end; no flag and no fence. THE 32 BLOCKS WAIT FOR EACH OTHER: only for cards where 32 SMs can hold one each (a P100 has 56);
//   LOG: a draft window keeps the state as it was at its start and 12 KB a token (g, k, dl) instead of the whole state (1 MB) after every token;
//   k_gdn_replay makes the state after token keep from them, step by step as the window did (the same bits), where k_commit copied it.
#pragma once
#include "q4e_win.cuh"
#include "q4e_meet.cuh"   // seen
namespace q4e {
constexpr int GS_BLOCKS = 32, GS_THREADS = 320;
#ifdef GS_REGS   // 10 warps: ptxas counts four register banks of 512 rows (3 warps in the fullest: 168 a thread); two banks of 1,024 allow 200
#define GS_BOUND __maxnreg__(GS_REGS)
#else
#define GS_BOUND __launch_bounds__(GS_THREADS)
#endif
constexpr int GS_NS = 16 * 128 * 128;             // a layer's state: [head][row][column]
constexpr int GS_LG = 16 + 8 * 128 + 16 * 128;    // the log's floats a token: g [16], k [8][128], dl [16][128]
constexpr int GS_XW = TMAX * 64;                  // the exchange's 8-byte words, [token][head][quarter of its columns]; beside them GS_BLOCKS counters. All 0 once

// a head's four words: are all of them launch k's? v: the four quarters' sums of squares
__device__ __forceinline__ bool gs_here(const volatile unsigned long long* w, unsigned k, float (&v)[4]) {
    unsigned long long a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = w[i];
    bool ok = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __uint_as_float((unsigned) a[i]);
        ok = ok && (unsigned) (a[i] >> 32) == k;
    }
    return ok;
}

// grid GS_BLOCKS, block GS_THREADS. snap: with psnap[0], LOG false: the state after every token t < TT - 1 (k_w_gdn's snapshots, k_commit's input);
// LOG true: the state at the window's start [GS_NS], then GS_LG floats a token t < TT - 1. csnap as in k_w_gdn. ORD: the state's rows are asked for in the order
// the walk needs them (false: all at once). What is only read has no __restrict__: ptxas moves a load through a const __restrict__ pointer (.nc) behind a
// barrier, to its first use; a plain one stays before the barrier. Inside one block of straight code ptxas still picks the order: in k_w_gdn<3, 96> the nine plain
// loads of the convolution state, first in the source, go out behind the state's 128. So look in the disassembly that here the small loads go out first
// (gdn_s_run: its body; done: called by every thread when the state's last walk is over and the block's sums of squares are on their way; k_w_gdn_out, q4e_leap.cuh, asks for the
// next matrix there)
// 28 Dec: with the log the state's 32 rows a thread are kept once, not twice (S1): the machine code spilled one of them, and the store to the stack waited for its load before the
// convolution could start. The state at the window's start goes out from pass 0's walk itself (its stores fit between the sums' waits), the last pass leaves S as it must be written
// (its decay is 1). sh: the block's shared arrays (k_w_gdn_out lays its product's input over them). SEEN: every word of o has been read back from the L2 at the end
template <int TT>
struct GdnSh {
    float cv[TT + 1][320];   // [1 + token][q 0 .. 127 | k 128 .. 255 | v 256 .. 319]: inputs, then convolved, then q and k normed. [0]: q 0, k 1
    float2 xs[TT + 1][64];   // pass p, a column: token p's k . S (x) and token p - 1's q . S (y) over the rows so far
    float4 cw[320];          // the convolution's weights, a channel a thread: here, so that the last small load is used up before the state's rows are asked for
    float cs[3][320];        // its state, before and after the window (in registers it lived to the kernel's end and ptxas put it on the stack, right behind its loads)
    unsigned s1[320];        // whether snapshots are wanted, a thread its own
    float gs[TT + 1], bt[TT];
    unsigned n1, sn;         // the launch's number, whether snapshots are wanted: read at the start, needed at the end (in registers: written to the stack, and the warp waited for them there)
};
// at(i): where word i of o goes
template <int TT, bool LOG, bool ORD, bool SEEN, class F, class O>
__device__ __forceinline__ void gdn_s_run(GdnSh<TT>& sh, const float* qkvz, const float* cw, float* __restrict__ cst, float* __restrict__ csnap, float* __restrict__ S_,
                                          const float* dt_bias, const float* ssm_a, const float* nw, O at, float eps,
                                          float* __restrict__ snap, const int* psnap, unsigned long long* xw, unsigned* xn, F done) {
    constexpr int LDQ = 6176;
    auto& cv = sh.cv;
    auto& xs = sh.xs;
    auto& gs = sh.gs;
    auto& bt = sh.bt;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = warp >> 1, jl = (warp & 1) * 32 + lane;
    const int h = blockIdx.x >> 1, hf = blockIdx.x & 1, kh = h & 7;
    const bool helper = tid >= 256, own = h < 8 && hf == 0;   // own: of the four blocks with this key head, the one that writes its q and k convolution state
    const int ch = helper ? 2048 + h * 128 + hf * 64 + (tid & 63) : (tid >> 7) * 1024 + kh * 128 + (tid & 127);   // the thread's channel of the convolution
    const int so = h * 128 * 128 + rg * 32 * 128 + hf * 64 + jl;                                                   // warps 0 - 7: its first element of the state
    Q4E_ST(0);
    const unsigned sn0 = TT > 1 ? psnap[0] != 0 : 0u;
    unsigned nx = 0u;
    if (tid == 0) nx = xn[blockIdx.x];
    // the loads: the convolution's and the gates' few; when they are in shared memory the state, its first rows first: 1 MB takes ~1.8 us from the card's memory, the walk over the rows
    // starts while the last ones are on their way. Rows 0 - 95 before the convolution, 96 - 127 behind it: the queue does not run dry. (28 Dec, from the machine code: a warp waits for its
    // loads by their count, and a small load used behind the state's meant waiting for the state too, before the convolution could begin)
    const float4 w4 = *(const float4*) (cw + 4 * ch);
    const float *c0 = cst + 3 * ch, *x0 = qkvz + ch;
    float s0 = c0[0], s1 = c0[1], s2 = c0[2], x[TT], be = 0.f, al = 0.f, dtb = 0.f, sa = 0.f;
#pragma unroll
    for (int t = 0; t < TT; ++t) x[t] = x0[t * LDQ];
    if (helper) {
        const float* q = qkvz + min(tid & 63, TT - 1) * LDQ + 6144 + h;
        be = q[0], al = q[16], dtb = dt_bias[h], sa = ssm_a[h];
    }
    float S[32];
    const auto get = [&] {
        const float* a = S_ + so;
#pragma unroll
        for (int m = 0; m < 32; ++m) S[m] = a[m * 128];
    };
    if (!helper) cv[0][tid] = tid < 128 ? 0.f : 1.f;   // pass 0's token before the window: k 1 and dl -0 leave the state as it is, to the bit
#pragma unroll
    for (int t = 0; t < TT; ++t) cv[t + 1][tid] = x[t];
    sh.cw[tid] = w4, sh.cs[0][tid] = s0, sh.cs[1][tid] = s1, sh.cs[2][tid] = s2, sh.s1[tid] = sn0;
    if (tid == 0) sh.n1 = nx + 1u, sh.sn = sn0;
    __syncwarp();
    if (ORD ? rg < 3 : !helper) get();
    __syncwarp();
    const float4 w = sh.cw[tid];
    const bool sn1 = TT > 1 && sh.s1[tid];
    s0 = sh.cs[0][tid], s1 = sh.cs[1][tid], s2 = sh.cs[2][tid];
    // the convolutions, a channel a thread (k_w_gdn's sum as nvcc fuses it, written out)
#pragma unroll 1
    for (int t = 0; t < TT; ++t) {
        const float v = cv[t + 1][tid];
        cv[t + 1][tid] = silu(fmaf(w.w, v, fmaf(w.z, s2, fmaf(w.x, s0, __fmul_rn(w.y, s1)))));
        s0 = s1, s1 = s2, s2 = v;
        if (sn1 && t < TT - 1 && (helper || own)) {
            float* p = csnap + (size_t) t * 3 * 4096 + 3 * ch;
            p[0] = s0, p[1] = s1, p[2] = s2;
        }
    }
    sh.cs[0][tid] = s0, sh.cs[1][tid] = s1, sh.cs[2][tid] = s2;
    Q4E_ST(1);
    __syncthreads();
    if (ORD && rg == 3) get();
    Q4E_ST(2);
    if (!helper) {   // e: (token e / 2, q or k); one warp adds a vector's 128 squares as k_w_gdn's four warps and block_sum do
#pragma unroll 1
        for (int e = warp; e < 2 * TT; e += 8) {
            float* a = cv[(e >> 1) + 1] + 128 * (e & 1) + lane;
            float c[4], s[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] = a[32 * i], s[i] = __fmul_rn(c[i], c[i]);
#pragma unroll
            for (int d = 16; d; d >>= 1)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, s[i], d));
            const float n = rsqrtf(__fadd_rn(__fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3])), eps));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                c[i] = __fmul_rn(c[i], n);
                a[32 * i] = c[i];
            }
            if (LOG && own && (e & 1) && e < 2 * TT - 2 && sh.sn) {
                float* p = snap + GS_NS + (e >> 1) * GS_LG + 16 + kh * 128 + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) p[32 * i] = c[i];
            }
        }
    } else if (tid - 256 <= TT) {   // the gates, a token a thread
        const int e = tid - 256;
        const float a = al + dtb, sp = a > 20.f ? a : log1pf(__expf(a)), g = __expf(sp * sa);
        gs[e] = e < TT ? g : 1.f;
        if (e < TT) bt[e] = sigm(be);
        if (LOG && hf == 0 && e < TT - 1 && sh.sn) snap[GS_NS + e * GS_LG + h] = g;
    }
    __syncthreads();
    Q4E_ST(3);
    float kp[32], qp[32], kc[32], S1[LOG ? 1 : 32];
    const auto rows = [&](int p) {   // pass p, this warp's 32 rows: q and k of token p - 1, k of token p (the last pass: any k)
        const float4 *a = (const float4*) (cv[p] + 32 * rg), *b = (const float4*) (cv[min(p, TT - 1) + 1] + 128 + 32 * rg);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float4 q = a[u], k = a[u + 32], n = b[u];
            qp[4 * u] = q.x, qp[4 * u + 1] = q.y, qp[4 * u + 2] = q.z, qp[4 * u + 3] = q.w;
            kp[4 * u] = k.x, kp[4 * u + 1] = k.y, kp[4 * u + 2] = k.z, kp[4 * u + 3] = k.w;
            kc[4 * u] = n.x, kc[4 * u + 1] = n.y, kc[4 * u + 2] = n.z, kc[4 * u + 3] = n.w;
        }
    };
    const auto put = [&](float* d) {   // the state after token p - 1
        d += so;
#pragma unroll
        for (int m = 0; m < 32; ++m) d[m * 128] = LOG ? S[m] : S1[LOG ? 0 : m];
    };
    if (!helper) rows(0);
    float dl = -0.f, g = gs[0], vp = cv[1][256 + jl], bp = bt[0];
#pragma unroll 1
    for (int p = 0;; ++p) {
        float2 y = make_float2(0.f, 0.f);
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            if (rg == r) {
                float sk = y.x, sq = y.y;
                const bool first = LOG && TT > 1 && p == 0 && sh.sn;
#pragma unroll
                for (int m = 0; m < 32; ++m) {
                    const float a = fmaf(kp[m], dl, S[m]), b = __fmul_rn(a, g);   // token p - 1's update, token p's decay
                    if (LOG && first) snap[so + m * 128] = a;                      // the state at the window's start
                    if (!LOG) S1[LOG ? 0 : m] = a;
                    S[m] = b;
                    sq = fmaf(a, qp[m], sq), sk = fmaf(b, kc[m], sk);
                }
                xs[p][jl] = make_float2(sk, sq);
            }
            __syncthreads();
            y = xs[p][jl];
            if (rg == r) {   // while the next rows are walked: what this pass leaves in memory (the last rows of the last pass: below), the next pass's q and k
                if (p == TT ? r < 3 : !LOG && p > 0 && sh.sn) put(p == TT ? S_ : snap + (size_t) (p - 1) * GS_NS);   // (p == TT: g is 1, S = the state after the last token)
                if (p < TT) rows(p + 1);
            }
        }
        if (p == 0) Q4E_ST(4);
        if (p == 1) Q4E_ST(5);
        if (p == TT) break;
        dl = __fmul_rn(__fadd_rn(vp, -y.x), bp);
        if (LOG && helper && p < TT - 1 && sh.sn) snap[GS_NS + p * GS_LG + 16 + 8 * 128 + h * 128 + hf * 64 + jl] = dl;
        const int t = min(p + 1, TT - 1);
        g = gs[p + 1], vp = cv[t + 1][256 + jl], bp = bt[t];
    }
    Q4E_ST(6);
    // the output, e: (token e / 2, this block's columns 0 .. 31 or 32 .. 63), warps 8 and 9 first, warps 6 and 7 (they still store the state) last.
    // First every quarter's word goes out, then the head's four are waited for
    const int e0 = helper ? warp - 8 : warp + 2;
#pragma unroll 1
    for (int e = e0; e < 2 * TT; e += 10) {
        const float ov = __fmul_rn(xs[(e >> 1) + 1][(e & 1) * 32 + lane].y, 0.08838834764831845f);
        float s = __fmul_rn(ov, ov);
#pragma unroll
        for (int d = 16; d; d >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, d));
        if (lane == 0) *(volatile unsigned long long*) (xw + (e >> 1) * 64 + 4 * h + 2 * hf + (e & 1)) = ((unsigned long long) sh.n1 << 32) | __float_as_uint(s);
    }
    Q4E_ST(7);
    if (rg == 3) put(S_);
    done();
    Q4E_ST(8);
    const unsigned n1 = sh.n1;
    constexpr int OW = (2 * TT + 9) / 10;   // the output pieces a warp makes at most
    float ow[OW];
#pragma unroll
    for (int i = 0; i < OW; ++i) ow[i] = 0.f;
#pragma unroll
    for (int i = 0; i < OW; ++i) {
        const int e = e0 + 10 * i;
        if (e >= 2 * TT) {
            ow[i] = ow[0];
            continue;
        }
        const int t = e >> 1, jq = hf * 64 + (e & 1) * 32 + lane;
        const float z = qkvz[t * LDQ + 4096 + h * 128 + jq], nj = nw[jq];
        const volatile unsigned long long* wd = xw + t * 64 + 4 * h;
        float P[4], Q[4];
        bool here = gs_here(wd, n1, P);
        if (own) here = gs_here(wd + 32, n1, Q) && here;   // head h + 8 too: its two blocks have then read the q and k convolution state this block writes below
        const float ov = __fmul_rn(xs[t + 1][(e & 1) * 32 + lane].y, 0.08838834764831845f), sg = sigm(z);
        const long long t0 = clock64();
        while (!here) {
            here = gs_here(wd, n1, P);
            if (own) here = gs_here(wd + 32, n1, Q) && here;
            if (clock64() - t0 > 30000000000LL) __trap();
        }
        const float ss = __fadd_rn(__fadd_rn(P[0], P[2]), __fadd_rn(P[1], P[3]));
        ow[i] = ov * rsqrtf(ss / 128.f + eps) * nj * sg;
        *at(t * 2048 + h * 128 + jq) = ow[i];
    }
    Q4E_ST(9);
    if constexpr (SEEN)
        seen(e0 < 2 * TT, ow, [&](int i) {   // (a warp without a second piece looks at its first again: below)
            const int e = e0 + 10 * i < 2 * TT ? e0 + 10 * i : e0;
            return at((e >> 1) * 2048 + h * 128 + hf * 64 + (e & 1) * 32 + lane);
        });
    __syncthreads();
    if (helper || own) {
        float* p = cst + 3 * ch;
        p[0] = sh.cs[0][tid], p[1] = sh.cs[1][tid], p[2] = sh.cs[2][tid];
    }
    if (tid == 0) xn[blockIdx.x] = sh.n1;
}
template <int TT, bool LOG = false, bool ORD = true>
__global__ void GS_BOUND k_w_gdn_s(const float* qkvz, const float* cw, float* __restrict__ cst, float* __restrict__ csnap, float* __restrict__ S_,
                                                        const float* dt_bias, const float* ssm_a, const float* nw, float* __restrict__ o, float eps,
                                                        float* __restrict__ snap, const int* psnap, unsigned long long* xw, unsigned* xn) {
    __shared__ __align__(16) GdnSh<TT> sh;
    gdn_s_run<TT, LOG, ORD, false>(sh, qkvz, cw, cst, csnap, S_, dt_bias, ssm_a, nw, [&](int i) { return o + i; }, eps, snap, psnap, xw, xn, [] {});
}

// a draft window's commit after k_w_gdn_s<TT, true>: the state after token keep (keep < TT - 1), from the state at the window's start and the log. Grid (16, the
// table's entries: snap as the window got it, dst the state), 256 threads; a row's update as the window made it: S = fma(k, dl, S g)
__global__ void __launch_bounds__(256) k_gdn_replay(const SnapCopy* __restrict__ tab, int keep) {
    __shared__ __align__(16) float dl[TMAX][128], ks[TMAX][128];
    __shared__ float gt[TMAX];
    const SnapCopy c = tab[blockIdx.y];
    const int tid = threadIdx.x, h = blockIdx.x, n = min(keep + 1, TMAX - 1);
    const float* lg = c.snap + GS_NS;
    for (int i = tid; i < n * 128; i += 256) {
        const int t = i >> 7, j = i & 127;
        const float* a = lg + t * GS_LG + 16;
        ks[t][j] = a[(h & 7) * 128 + j], dl[t][j] = a[8 * 128 + h * 128 + j];
    }
    if (tid < n) gt[tid] = lg[tid * GS_LG + h];
    __syncthreads();
    const float4* s = (const float4*) (c.snap + h * 128 * 128) + tid;   // rows tid / 32 + 8 m, columns 4 (tid % 32) .. + 3
    float4* d = (float4*) (c.dst + h * 128 * 128) + tid;
    for (int m = 0; m < 16; ++m) {
        float4 v = s[256 * m];
        for (int t = 0; t < n; ++t) {
            const float g = gt[t], k = ks[t][8 * m + (tid >> 5)];
            const float4 a = *(const float4*) (dl[t] + 4 * (tid & 31));
            v.x = fmaf(k, a.x, __fmul_rn(v.x, g)), v.y = fmaf(k, a.y, __fmul_rn(v.y, g));
            v.z = fmaf(k, a.z, __fmul_rn(v.z, g)), v.w = fmaf(k, a.w, __fmul_rn(v.w, g));
        }
        d[256 * m] = v;
    }
}
}  // namespace q4e
