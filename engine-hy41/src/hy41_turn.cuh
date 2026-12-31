// hy41_turn.cuh (31 Dec 2026): the two ways that lead past the host in a layer, a launch each (windows of up to 4 tokens). A layer's picks are known the sooner,
// and its experts' sum becomes the next layer's input the sooner, the fewer launches wait for the end of the one before. The way of waiting (blocks that stay on
// the card, weights in registers before the input is there) is that of Junk GPU Lab's 404 Engine, see hy41_chain.cuh. k_between is
//   behind the attention: the cards' join, the streams' mixes and their reading (k_step's) -> the router, the experts' inputs and the shared expert's gate and
//     up -> the picks, for the card and the host, and the list of the experts in VRAM
//   behind the experts:   the experts in VRAM and the processor's sum -> up, and the shared expert's down -> the join, the mixes and their reading for the next layer
// The products' blocks take whole rows into their registers first and only then ask for the inputs: while the cards join, or the processor still computes, the
// card's memory has nothing else to do, and 100 blocks hold 7 MB. The waiting is hy41_chain.cuh's (words that say themselves whether they have come). One kernel
// for both: they share the step's code, and an SM keeps no more than 128 KB of all that a layer launches
#pragma once
#include "hy41_chain.cuh"

// ------------------------------------------------------------------ the picks of a token: the TK best of 512 by sigmoid(logit) + bias, the best first, of equal ones the lower number
__device__ __forceinline__ bool better(float a, int i, float b, int j) { return a > b || (a == b && i < j); }
template <int FROM> __device__ __forceinline__ void sort_lanes(float& v, int& id, int lane) {   // FROM 2: a warp's 32 in order; 32: two halves that rise and fall into one order (of 16: in each half of the warp)
#pragma unroll
    for (int k = FROM; k <= 32; k <<= 1)
#pragma unroll
        for (int j = FROM == 32 ? 8 : k >> 1; j; j >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, j);
            const int i2 = __shfl_xor_sync(0xffffffffu, id, j);
            if (better(v2, i2, v, id) == (!(lane & k) == !(lane & j))) v = v2, id = i2;   // (the partner's is better, and this lane keeps the better one; or neither)
        }
}
struct RouteA {
    float *logit, *lat;        // [T][NE], [T][LAT]: NONE until their products have stored them, and NONE again behind the reading here
    const float* bias;
    const volatile int* tab;   // mapped: this layer's part of the table, at rest since the end of the layer before
    Route Q;
    unsigned *flag, seq;       // [T] mapped: a token's picks and latents are there
    ExpJobs J;                 // the hits of all tokens by expert (k_route_jobs)
    unsigned* ctr;             // 0 at rest: the tokens that are done
};
struct RouteS { float lg[NE], cv[8][TK], pw[TK], red[8]; int tb[NE], ci[8][TK], s[FT * TK], fs[FT * TK]; };
__device__ __forceinline__ int ask(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void route_run(const RouteA& A, const int t, const int T, RouteS& S) {
    constexpr unsigned ALL = 0xffffffffu;
    float (&lg)[NE] = S.lg, (&cv)[8][TK] = S.cv, (&pw)[TK] = S.pw, (&red)[8] = S.red;
    int (&tb)[NE] = S.tb, (&ci)[8][TK] = S.ci;
    const int th = threadIdx.x, lane = th & 31, w = th >> 5;
    const Route Q = A.Q;
    float *const L = A.logit + (size_t) t * NE + th, *const X = A.lat + (size_t) t * LAT;
    const float b0 = __ldg(A.bias + th), b1 = __ldg(A.bias + 256 + th);
    tb[th] = A.tab[th], tb[256 + th] = A.tab[256 + th];
    float l0 = ask(L), l1 = ask(L + 256);
#pragma unroll 1
    for (const long long t0 = clock64(); !all_here(come(l0) && come(l1)); l0 = ask(L), l1 = ask(L + 256)) too_long(t0);
    L[0] = L[256] = __uint_as_float(NONE);
    lg[th] = l0, lg[256 + th] = l1;
    float v = sigm(l0) + b0, v1 = sigm(l1) + b1;
    int id = th, i1 = 256 + th;
    sort_lanes<2>(v, id, lane), sort_lanes<2>(v1, i1, lane);
    {   // the best 16 of both
        const float o = __shfl_sync(ALL, v1, 15 - (lane & 15));
        const int oi = __shfl_sync(ALL, i1, 15 - (lane & 15));
        if (better(o, oi, v, id)) v = o, id = oi;
        sort_lanes<32>(v, id, lane);
    }
    if (lane < TK) cv[w][lane] = v, ci[w][lane] = id;
    __syncthreads();
#pragma unroll 1
    for (int d = 1; d < 8; d <<= 1) {   // 8 lists, 4, 2, 1
        if (w * 2 * d < 8) {
            const int a = w * 2 * d, j = lane & 15;
            v = cv[a][j], id = ci[a][j];
            const float o = cv[a + d][15 - j];
            const int oi = ci[a + d][15 - j];
            if (better(o, oi, v, id)) v = o, id = oi;
            sort_lanes<32>(v, id, lane);
            if (lane < TK) cv[a][lane] = v, ci[a][lane] = id;
        }
        __syncthreads();
    }
    if (th < TK) pw[th] = sigm(lg[ci[0][th]]);
    __syncthreads();
    if (th < TK) {
        float s = 0.f;
#pragma unroll 1
        for (int k = 0; k < TK; ++k) s += pw[k];
        const float x = pw[th] * (WSCALE / fmaxf(s, 6.103515625e-5f));
        const int e = ci[0][th], sl = tb[e], q = sl < 0 ? -1 - e : (sl & ((1 << SLOT_BITS) - 1)) << 9 | e;
        if (A.J.tick) A.J.tick[t * TK + th] = sl < 0 ? 0 : sl >> SLOT_BITS;
        Q.w[t * TK + th] = x, Q.sel[t * TK + th] = q, Q.hw[t * TK + th] = x, Q.hsel[t * TK + th] = q;
    }
    // the latents: their largest value goes to 16 .. 32 (a power of two), so that sums of products stay inside FP16 (k_route)
    const int at[2] = {th, 256 + (th & 127)};   // (of 384 fours)
    float4 x[2];
#pragma unroll 1
    for (const long long t0 = clock64();; too_long(t0)) {
        x[0] = ask((const float4*) X + at[0]), x[1] = ask((const float4*) X + at[1]);
        if (all_here(come(x[0]) && come(x[1]))) break;
    }
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x[j].x), fabsf(x[j].y)), fmaxf(fabsf(x[j].z), fabsf(x[j].w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, o));
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, red[j]);
    const float down = mx > 0 ? __uint_as_float(__float_as_uint(mx) & 0x7f800000u) * 0.0625f : 1.f, inv = 1.f / down;
#pragma unroll
    for (int j = 0; j < 2; ++j) if (j == 0 || th < 128) {
        __half* o = Q.x16 + (size_t) t * LAT;
        const int c = 4 * at[j];
        o[x_at(c)] = __float2half(x[j].x * inv), o[x_at(c + 1)] = __float2half(x[j].y * inv), o[x_at(c + 2)] = __float2half(x[j].z * inv), o[x_at(c + 3)] = __float2half(x[j].w * inv);
        *((float4*) (Q.hlat + (size_t) t * LAT) + at[j]) = x[j];
        const float no = __uint_as_float(NONE);
        *((float4*) X + at[j]) = make_float4(no, no, no, no);
    }
    if (th == 0) Q.xs[t] = down;
    __threadfence_system();   // this token's picks and latents are there: the host need not wait for another launch to hear it
    __syncthreads();
    if (th == 0) STAMP(8, t);
    if (th == 0) *(volatile unsigned*) (A.flag + t) = A.seq, S.s[0] = atomicInc(A.ctr, T - 1) == T - 1u;
    __syncthreads();
    if (!S.s[0]) return;
    // the last token to be done lists the hits by expert: the job of a pick is the number of distinct slots whose first pick lies before its slot's first
    __syncthreads();
    const int n = T * TK;
    if (th < n) S.s[th] = ask(Q.sel + th);
    __syncthreads();
    int f = th;
    if (th < n) {
        const int s = S.s[th];
#pragma unroll 1
        for (int j = th - 1; j >= 0; --j) if (S.s[j] == s) f = j;
        S.fs[th] = f = s >= 0 ? f : NE * TK;
    }
    __syncthreads();
    if (th < n) {
        int jobs = 0, job = 0, before = 0, hits = 0;
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const int g = S.fs[j];
            jobs += g == j, job += g == j && j < f, before += g < f || (g == f && j < th), hits += g < n;
        }
        if (f < n) {   // (place in the list: the picks of earlier jobs and the earlier ones of this)
            A.J.pick[before] = th;
            if (f == th) A.J.slot[job] = S.s[th] >> 9, A.J.first[job] = before;
        }
        if (th == 0) *A.J.n = jobs, A.J.first[jobs] = hits;
    }
}

// ------------------------------------------------------------------ behind the experts
struct BetA {
    int mode, RB;              // 0: behind the attention, 1: behind the experts; the rows' blocks
    StepA s;                   // 0: s.xn is NONE until the step has stored it; 1: s.part until up's rows have
    Clr clr;
    MvD l[4];                  // 0: router, the way down to the experts' width, the shared expert's gate and up, all over s.xn; 1: up (over the sums, NONE at rest), the shared expert's down
    int end[4];                // 0: their units of 16 rows, counted through; 1: [0] units of 16 rows
    RouteA r;
    const float* y;            // [T TK][LAT] the experts in VRAM
    const int* sel;
    const float* hsum;         // mapped: the processor's sum, there when its flag is seq
    const volatile unsigned* hflag;
    unsigned seq;
    const float* gu;           // [2][T][FEC] the shared expert's gate and up
};
// half h of a token's columns: the experts in VRAM in the order of the picks, then the processor's sum of the others (k_moe_sum)
__device__ __forceinline__ void sum_run(const BetA& A, const int t, const int h) {
    const int i = h * 256 + threadIdx.x;
    float a[3] = {0.f, 0.f, 0.f};
    bool miss = false;
#pragma unroll 1
    for (int k = 0; k < TK; k += 2) {
        int s[2];
        float v[2][3];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            s[e] = __ldg(A.sel + t * TK + k + e);
#pragma unroll
            for (int j = 0; j < 3; ++j) v[e][j] = __ldg(A.y + (size_t) (t * TK + k + e) * LAT + i + 512 * j);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            miss = miss || s[e] < 0;
#pragma unroll
            for (int j = 0; j < 3; ++j) if (s[e] >= 0) a[j] += v[e][j];
        }
    }
    if (miss) {
        if (threadIdx.x < 32) for (const long long t0 = clock64(); !all_here(*A.hflag == A.seq);) too_long(t0);
        if (threadIdx.x == 0) STAMP(17, h);
        __syncthreads();
        float v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) v[j] = ((const volatile float*) A.hsum)[(size_t) t * LAT + i + 512 * j];
#pragma unroll
        for (int j = 0; j < 3; ++j) a[j] += v[j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) ((float*) A.l[0].x)[(size_t) t * LAT + i + 512 * j] = a[j];
}
// ------------------------------------------------------------------ the rows
// 16 rows of 1536 columns (12 bits a weight), two a warp, are a piece. mode 0: units of 16 rows are counted through the four matrices, all times the same 3072
// inputs: two pieces each; 1: up's units over the sums, a piece each, and the shared expert's down over its 768 hidden units added. A block takes the units
// b, b + RB, ..; one piece is worked on while the next one's weights wait in the registers, the first two for the inputs. One code for both modes
template <int TM> __device__ __forceinline__ void run_long(const BetA& A, const int b, const int T, Xs (*xs)[TM]) {
    typedef Sums<2, TM> S;
    constexpr int SW = 192;
    const bool up = A.mode;
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, id = lane / S::D, rr = min(id / TM, 1), tt = id % TM, nu = A.end[up ? 0 : 3], ST = up ? 3 * SW : 6 * SW;
    if (b >= nu) return;
    const int np = ((nu - 1 - b) / A.RB + 1) << (up ? 0 : 1);   // this block's pieces
    if (up) {
#pragma unroll 1
        for (int e = th; e < TM * 256; e += 256) {   // the shared expert's hidden units, and nothing in the other quarter of the two segments
            const int t = e >> 8, q = e & 255;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T && q < FEC / 4) {
                const float4 g = __ldg((const float4*) (A.gu + (size_t) t * FEC) + q), v = __ldg((const float4*) (A.gu + (size_t) (T + t) * FEC) + q);
                f = make_float4(g.x * sigm(g.x) * v.x, g.y * sigm(g.y) * v.y, g.z * sigm(g.z) * v.z, g.w * sigm(g.w) * v.w);
            }
            put_quad(xs[3 + (q >> 7)], t, q & 127, f, false, 1.f);
        }
        __syncthreads();
    }
    Rows<false, 2> now[3], next[3];
    float rk = 0.f, rk1 = 0.f, add = 0.f, add1 = 0.f;
    float *y = nullptr, *y1 = nullptr;
    const uint32_t* W = nullptr;
    __half2 a[2][TM];
    S s;
    zero(a), s.clear();
#pragma unroll
    for (int g = 0; g < 3; ++g)
#pragma unroll
        for (int r = 0; r < 2; ++r) next[g].ab[r] = make_uint4(0, 0, 0, 0), next[g].c[r] = make_uint2(0, 0);
#pragma unroll 1
    for (int z = 0;; ++z) {   // piece z's weights go out, piece z - 1 is worked on
#pragma unroll
        for (int g = 0; g < 3; ++g) now[g] = next[g];
        rk = rk1, add = add1, y = y1;
        if (z < np) {
            if (up || !(z & 1)) {   // the next unit
                const int v = b + (up ? z : z >> 1) * A.RB;
                int j = 0, v0 = 0;
#pragma unroll 1
                while (!up && v >= A.end[j]) v0 = A.end[j++];
                const MvD& M = A.l[j];
                const int r = ((v - v0) * 8 + wp) * 2;
                W = (const uint32_t*) M.w + (size_t) r * ST, y1 = M.y + r + (size_t) tt * M.ldy + rr;
                if (up) {   // the shared expert's part of these rows (768 columns: a segment of 512 and half of one, whose words lie closer)
                    const MvD& D = A.l[1];
                    const uint32_t* V = (const uint32_t*) D.w + (size_t) r * 288;
                    Rows<false, 2> n[2];
                    n[0].load(V, 288, lane), n[1].load(V + SW, 288, lane & 15, 64);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        uint32_t w[2][8];
                        n[g].open(w), dots(w, xs[3 + g], lane, a);
                    }
                    s.fold(a);
                    add1 = sums_to_lanes<S::P>(s.s) * __ldg(D.rs + r + rr);
                    s.clear();
                }
                rk1 = __ldg(M.rs + r + rr);
            } else W += 3 * SW;
#pragma unroll
            for (int g = 0; g < 3; ++g) next[g].load(W + g * SW, ST, lane);
        }
        if (z == 0) continue;
        if (z == 1) {   // the inputs of all tokens, as they come
            const float* const X = A.l[0].x;
            const int ldx = A.l[0].ldx;
#pragma unroll 1
            for (int e0 = th; e0 < (up ? TM * 384 : TM * 768); e0 += 512) {
                float4 f[2];
                int t[2], q[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) { const int e = e0 + 256 * k; t[k] = e / 384 >> (up ? 0 : 1), q[k] = e - t[k] * (up ? 384 : 768); }
#pragma unroll 1
                for (const long long t0 = clock64();; too_long(t0)) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) f[k] = ask((const float4*) (X + (size_t) (t[k] < T ? t[k] : 0) * ldx) + q[k]);
                    if (all_here((t[0] >= T || come(f[0])) && (t[1] >= T || come(f[1])))) break;
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) if (t[k] < TM) put_quad(xs[q[k] >> 7], t[k], q[k] & 127, t[k] < T ? f[k] : make_float4(0.f, 0.f, 0.f, 0.f), false, 1.f);
            }
            __syncthreads();   // (the last meeting: every warp goes on by itself)
        }
        const bool second = !up && !(z & 1);   // the columns 1536 .. 3071 of a unit
        Xs (*const x)[TM] = xs + (second ? 3 : 0);
#pragma unroll
        for (int g = 0; g < 3; ++g) {   // (two segments of a row between the folds)
            uint32_t v[2][8];
            now[g].open(v), dots(v, x[g], lane, a);
            if (g == 0 ? second : g == 1 ? !second : up || second) s.fold(a);
        }
        if (up || second) {
            const float o = sums_to_lanes<S::P>(s.s) * rk + add;
            if (lane % S::D == 0 && id < S::Q && tt < T) *y = o;
            s.clear();
        }
        if (z == np) return;
    }
}
// Blocks. 0: SPB a token for the step, RB for the rows, one a token for the picks. 1: two a token for the sums, RB for the rows, SPB a token for the step
template <int TM> union BetS { StepS step; RouteS route; Xs xs[6][TM]; };
template <int TM> __global__ void __launch_bounds__(256) k_between(const BetA A, int T) {
    if (blockIdx.x + threadIdx.x == 0) STAMP(A.mode ? 16 : 7, T);
    __shared__ __align__(16) BetS<TM> S;
    const int b = blockIdx.x, b1 = (A.mode ? 2 : SPB) * T, b2 = b1 + A.RB, s = A.mode ? b - b2 : b;
    if (b >= b1 && b < b2) run_long<TM>(A, b - b1, T, S.xs);
    else if (A.mode ? b >= b2 : b < b1) step_run(A.s, s / SPB, s % SPB, A.mode, S.step);
    else if (A.mode) clr_run(A.clr, b, b1), sum_run(A, b >> 1, b & 1);
    else clr_run(A.clr, b - b2, T), route_run(A.r, b - b2, T, S.route);
}
