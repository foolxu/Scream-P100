// mg_at1.cuh (30 Dec 2026): a window's attention in one launch. It takes the place of k_qkw (norms, RoPE, the new K / V rows), k_wattn (the splits), k_attn_comb (the splits
// joined, the gate) and k_lrprep (the next product's vector). A block has one split of the positions for four of the card's 16 query heads and all of the window's tokens:
//   - it makes what it needs of q, k and v itself from the product's column parts, so nothing waits for a launch before it;
//   - a warp has 32 positions: a lane keeps one position's key (its scores need no reduction) and then four dims of the values of all 32;
//   - block z then waits for all splits of its four heads and joins them for token z: the gate, the heads' part of Wo's vector with a scale of its own.
// The splits lie at absolute positions and their size depends on a token's own position only, every sum has a fixed order: a token gets the same bits in every window.
// An SM runs five to eight warps of straight-line code here, so the number of instructions is the time: scores in units of log2 (exp2 takes two instructions), one
// address a warp (a ring has a multiple of 32 rows), no limits checked where a weight of 0 does (the K / V memory holds finite numbers only: zeros at first).
// All blocks must be on the card at once (they wait for each other): splits x 4 <= its SMs.
#pragma once
#include "mg_wattn.cuh"
#include "mg_xq.cuh"
#ifndef AT1_STOP
#define AT1_STOP(n, e)   // (tools: how long the kernel takes up to here)
#endif

namespace mg {

constexpr int AMS = 14;   // splits at most: 14 x 4 head groups = the card's 56 SMs
struct At1Lv { int wpb, G; };
// a split has wpb G tiles of 32 positions; window layers and short contexts: 5 tiles (160 positions)
__host__ __device__ inline At1Lv at1_level(int pos, int win) { return win > 0 || pos < AMS * 160 ? At1Lv{5, 1} : At1Lv{8, pos / (AMS * 256) + 1}; }
struct At1 {
    const float* qkvg;    // the window's q | k | v | gate rows, column parts ss floats apart
    size_t ss;
    int stride;
    const float *qn, *kn;
    const float4* rot;    // [token][32]: two (cos, sin); a layer without RoPE: (1, 0)
    __half *K, *V;
    int cap;              // a ring of cap rows, a multiple of 32
    int pw, Tw;           // the window's first position, its tokens (their K / V rows are made and kept here)
    int t0, T;            // this launch's tokens
    int win, zb, S, G;    // splits zb .. zb + S - 1
    float scale;
    float* part;          // the splits' (m, l) and sums, AT1P floats; only finite numbers ever (zeros at first)
    unsigned* cnt;        // [4]: splits that have come since the start, ..
    unsigned goal;        // .. and how many of them with this launch
    LrX P;
    int nb;
    // the drafter's block (mg_df2.cuh) is another arrangement of the same work: a KV head for each four query heads, all rows see each other, no gate
    int vcol = HD;        // columns from the rows' k to their v ..
    int hcol = 0;         // .. and from a KV head to the next (0: one for all query heads)
    size_t hkv = 0;       // K and V from a KV head's ring to the next one's
    int from = 0;         // no position below it
    bool all = false;     // every token sees the whole window; no gate; the window's rows are not kept in the ring
};
constexpr size_t AT1P = 4 * 32 * 4 * WMAXB * 2 + 4 * AMS * 4 * WMAXB * 32 * 4;
// (cos, sin) of the window's places, as k_qkw makes them; one block of 64 threads a token
__global__ void __launch_bounds__(64) k_wrot(int pos0, float base, float2* rot) {
    const float ts = powf(base, -2.0f / HD);
    float th = (float) (pos0 + blockIdx.x);
    for (int i = 0; i < threadIdx.x; ++i) th *= ts;
    rot[blockIdx.x * 64 + threadIdx.x] = make_float2(cosf(th), sinf(th));
}
__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg((const float4*) p); }
template <int NP>
__device__ __forceinline__ void at1_fetch(float4 (&a)[NP], const float* p, size_t ss) {   // a lane's four dims of a row, its column parts
#pragma unroll
    for (int s = 0; s < NP; ++s) a[s] = ldg4(p + (size_t) s * ss);
}
template <int NP>
__device__ __forceinline__ float4 at1_sum(const float4 (&a)[NP]) {
    float4 r = a[0];
#pragma unroll
    for (int s = 1; s < NP; ++s) r = f4add(r, a[s]);
    return r;
}
__device__ __forceinline__ float4 at1_rot(float4 a, float4 r) { return make_float4(a.x * r.x - a.y * r.y, a.x * r.y + a.y * r.x, a.z * r.z - a.w * r.w, a.z * r.w + a.w * r.z); }
// M rows' lanes: the RMS norm over 128 dims, its weights, the rotation; all rows side by side (their waits overlap)
template <int M>
__device__ __forceinline__ void at1_norms(float4 (&a)[M], const float4& w, const float4 (&r)[M]) {
    float n[M];
#pragma unroll
    for (int i = 0; i < M; ++i) n[i] = f4sq(a[i], 0.f);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < M; ++i) n[i] += __shfl_xor_sync(0xffffffffu, n[i], o);
#pragma unroll
    for (int i = 0; i < M; ++i) n[i] = rsqa(n[i] * (1.f / HD) + EPS);
#pragma unroll
    for (int i = 0; i < M; ++i) a[i] = at1_rot(make_float4(a[i].x * n[i] * w.x, a[i].y * n[i] * w.y, a[i].z * n[i] * w.z, a[i].w * n[i] * w.w), r[i]);
}
__device__ __forceinline__ float2 widen2(half2 a, half2 b) { return make_float2(__half2float(__hadd(__low2half(a), __low2half(b))), __half2float(__hadd(__high2half(a), __high2half(b)))); }
__device__ __forceinline__ uint32_t h2_u(half2 a) { return *(const uint32_t*) &a; }
__host__ __device__ constexpr int p2ceil(int n) { int p = 1; while (p < n) p *= 2; return p; }
__device__ __forceinline__ void at1_wait(const unsigned* cnt, unsigned goal) {
    if ((int) (*(const volatile unsigned*) cnt - goal) >= 0) return;
    const long long t0 = clock64();
    while ((int) (*(const volatile unsigned*) cnt - goal) < 0)
        if (clock64() - t0 > 30000000000LL) {
            printf("mg: attention: a split is missing\n");
            __trap();
        }
}
// TT tokens, NP column parts of q | k | v | gate. Grid (S, 4), WPB warps. ONE: a split is one tile a warp (G = 1)
#ifndef AT1_LOOPS
#define AT1_LOOPS(TT, ONE) ((TT) > 4 || (!(ONE) && (TT) > 2))
#endif
template <int TT, int WPB, int NP, bool ONE>
__global__ void __launch_bounds__(WPB * 32) k_at1(const At1 A) {
    constexpr int NQ = 4 * TT, NR = p2ceil(NQ), NT = WPB * 32, PQ = (NQ + 7) / 8, WQ = (NR + 3) / 4, RN = (NQ + WPB - 1) / WPB, KN = (2 * WMAXB + WPB - 1) / WPB;
    constexpr int QS = (RN * WPB) | 1;                                           // (odd: a warp's stores meet in no bank)
    constexpr int KV0 = 16 * QS, PS0 = KV0 + 2 * WMAXB * 16, HS0 = PS0 + NT * PQ;   // (uint4s)
    constexpr int HW = ONE ? NQ * 16 : NQ * 32;                                  // a warp's sums: f16 pairs (ONE) or f32
    // An SM keeps about 128 KB of code near; the kernels of one window must fit in there together (8 tokens, all unrolled: 77 KB here, and every launch fetched them anew,
    // 95 us instead of 37). LOOPS: the scores in two rounds of 64 dims, the values in four of 8 rows
    constexpr bool LOOPS = AT1_LOOPS(TT, ONE);
    constexpr int VB = LOOPS ? 8 : 32, SU = LOOPS ? 1 : 2, VU = LOOPS ? 1 : 1;
    constexpr int CH0 = ONE ? WPB : 2304 / HW, CH = CH0 < WPB ? CH0 : WPB;       // warps whose sums lie in shared memory at a time
    constexpr bool OVER = (HS0 + CH * HW) * 16 > 45056;                          // (a block has 48 KB: the sums then take the place of the rows and weights)
    constexpr int HS = OVER ? 0 : HS0;
    __shared__ __align__(16) uint4 sm[HS + CH * HW > HS0 ? HS + CH * HW : HS0];
    __shared__ __align__(16) float4 ws[WPB * WQ], mm[WQ], cc[ONE ? 1 : WQ], ls[WPB * WQ];
    __shared__ int chg;
    uint4* const qs = sm;                                                      // [8 dims][query]
    __half *const kw = (__half*) (sm + KV0), *const vw = kw + WMAXB * HD;    // the window's own K / V rows
    uint4* const ps = sm + PS0;                                                // [position][query]: the weights
    uint4* const hs = sm + HS;
    AT1_STOP(1, 0u)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, hg = blockIdx.y, z = blockIdx.x, U = NT * A.G;
    const int first = A.pw + A.t0, last = first + A.T - 1, pa = (A.zb + z) * U;
    const unsigned W0 = A.win > 0 ? A.win : 0x7fffffff;
    const bool fresh = pa + U > A.pw;                                          // the window's own rows are among this split's
    const int r0 = pa % A.cap;                                                 // the ring's row of the split's first position
    int rb = r0 + 32 * warp;                                                   // ... of this warp's
    if (rb >= A.cap) rb -= A.cap;
    __half *const Kh = A.K + hg * A.hkv, *const Vh = A.V + hg * A.hkv;
    uint4 kp[16];
    uint2 vp[VB];
    auto load_k = [&](int r) {
        const uint4* k = (const uint4*) (Kh + (size_t) (r + lane) * HD);
#pragma unroll
        for (int c = 0; c < 16; ++c) kp[c] = __ldg(k + c);
    };
    uint2 vn[LOOPS ? VB : 1];                                                  // the next VB rows, on their way
    auto load_v = [&](int r) {
        const uint2* v = (const uint2*) (Vh + (size_t) r * HD + 4 * lane);
#pragma unroll
        for (int i = 0; i < VB; ++i) vp[i] = __ldg(v + i * (HD / 4));
        if (LOOPS)
#pragma unroll
            for (int i = 0; i < VB; ++i) vn[LOOPS ? i : 0] = __ldg(v + (VB + i) * (HD / 4));
    };
    auto row_of = [&](int t, int col) { return A.qkvg + (t * A.stride + col + 4 * lane); };
    {   // the rows, all of them in flight at first: this warp's of q, then of the window's k and v
        float4 qr[RN][NP], kr[KN][NP], rt[RN];
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int j = warp + i * WPB, t = A.t0 + min(j >> 2, A.T - 1);     // (tokens this launch has not: the last one again)
            at1_fetch<NP>(qr[i], row_of(t, (4 * hg + (j & 3)) * HD), A.ss);
            rt[i] = __ldg(A.rot + t * 32 + lane);
        }
        if (TT <= 4) load_k(rb);
        if (fresh)
#pragma unroll
            for (int i = 0; i < KN; ++i) {
                const int j = warp + i * WPB;
                if (j < 2 * A.Tw) at1_fetch<NP>(kr[i], row_of(j >> 1, QC + (j & 1) * A.vcol + hg * A.hcol), A.ss);
            }
        const float sk = A.scale * LOG2E;
        const float4 wq = f4scale(ldg4(A.qn + 4 * lane), sk);
        float4 a[RN];
#pragma unroll
        for (int i = 0; i < RN; ++i) a[i] = at1_sum<NP>(qr[i]);
        at1_norms<RN>(a, wq, rt);
        // two uint4 halves of a piece of 8 dims, a quarter turn on (the register banks): (y, z, w, x)
        uint32_t* const o = (uint32_t*) (qs + (lane >> 1) * QS + warp) + (lane & 1 ? 1 : 0);
        uint32_t u[RN][2];
#pragma unroll
        for (int i = 0; i < RN; ++i) u[i][0] = pk_h2(a[i].x, a[i].y), u[i][1] = pk_h2(a[i].z, a[i].w);
#pragma unroll
        for (int i = 0; i < RN; ++i) {                                         // even lanes: words 3 and 0, odd ones: 1 and 2
            o[4 * i * WPB + (lane & 1 ? 0 : 3)] = u[i][0];
            o[4 * i * WPB + (lane & 1 ? 1 : 0)] = u[i][1];
        }
        if (fresh) {
            const float4 wk = ldg4(A.kn + 4 * lane);
#pragma unroll
            for (int i = 0; i < KN; ++i) {
                const int j = warp + i * WPB, t = j >> 1;
                if (j < 2 * A.Tw) {
                    float4 b[1] = {at1_sum<NP>(kr[i])};
                    if (!(j & 1)) {
                        const float4 r1[1] = {__ldg(A.rot + t * 32 + lane)};
                        at1_norms<1>(b, wk, r1);
                    }
                    const uint2 v = make_uint2(pk_h2(b[0].x, b[0].y), pk_h2(b[0].z, b[0].w));
                    *(uint2*) ((j & 1 ? vw : kw) + t * HD + 4 * lane) = v;
                    const int p = A.pw + t, q = r0 + (p - pa);
                    if (hg == 0 && !A.all && p >= pa && p < pa + U) *(uint2*) ((j & 1 ? A.V : A.K) + (size_t) (q >= A.cap ? q - A.cap : q) * HD + 4 * lane) = v;
                }
            }
        }
    }
    if (TT > 4) load_k(rb);
    if (ONE) load_v(rb);
    float acc[ONE ? 1 : NQ][4], lsum = 0.f, mown = -1e30f;                      // lsum: of query many_index<NR>(lane); mown: the largest score of query tid
    half2 h[NQ][2];
    if (!ONE)
#pragma unroll
        for (int j = 0; j < NQ; ++j) acc[ONE ? 0 : j][0] = acc[ONE ? 0 : j][1] = acc[ONE ? 0 : j][2] = acc[ONE ? 0 : j][3] = 0.f;
    if (!ONE && tid == 0) chg = -1;
    __syncthreads();
    AT1_STOP(2, 0u)
    for (int g = 0; g < (ONE ? 1 : A.G); ++g) {
        const int vb = pa + g * NT + 32 * warp, p = vb + lane;                 // this warp's positions vb .. vb + 31
        const bool own = vb + 31 >= A.pw && vb < A.pw + A.Tw;                  // some of the window's own rows among them: not in the ring yet
        if (own && (unsigned) (p - A.pw) < (unsigned) A.Tw)
#pragma unroll
            for (int c = 0; c < 16; ++c) kp[c] = *(const uint4*) (kw + (p - A.pw) * HD + 8 * c);
        float s[NR];
#pragma unroll
        for (int j = NQ; j < NR; ++j) s[j] = -INFINITY;
#pragma unroll SU
        for (int half = 0; half < 2; ++half) {
            half2 a[NQ];
            const uint4* const qh = qs + half * 8 * QS;
            constexpr int KH = LOOPS ? 0 : 8;                                  // (looped: the second half's registers move to the first's)
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const uint4 q = qh[c * QS + j], k = kp[half * KH + c];
                    a[j] = c == 0 ? __hmul2(as_h2(q.w), as_h2(k.x)) : __hfma2(as_h2(q.w), as_h2(k.x), a[j]);
                    a[j] = __hfma2(as_h2(q.x), as_h2(k.y), a[j]);
                    a[j] = __hfma2(as_h2(q.y), as_h2(k.z), a[j]);
                    a[j] = __hfma2(as_h2(q.z), as_h2(k.w), a[j]);
                }
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const float f = __half2float(__hadd(__low2half(a[j]), __high2half(a[j])));
                s[j] = half ? s[j] + f : f;
            }
            if (LOOPS && half == 0)
#pragma unroll
                for (int c = 0; c < 8; ++c) kp[c] = kp[8 + c];
        }
        AT1_STOP(3, at1_any(s))
        if (!ONE) load_v(rb);
#pragma unroll
        for (int t = 0; t < TT; ++t) {                                         // the positions a token sees
            const int hi = A.all ? last : first + t, lo = max(first + t - (int) W0 + 1, A.from);
            const bool on = p >= lo && p <= hi;
#pragma unroll
            for (int j = 4 * t; j < 4 * t + 4; ++j) s[j] = on ? s[j] : -INFINITY;
        }
        // the block's largest score of every query
        {
            const float r = warp_max_many<NR>(s, lane);
            if ((lane & (32 / NR - 1)) == 0) ((float*) (ws + warp * WQ))[many_index<NR>(lane)] = r;
            __syncthreads();
            if (tid < NQ) {
                float a = mown;
#pragma unroll
                for (int w = 0; w < WPB; ++w) a = fmaxf(a, ((const float*) (ws + w * WQ))[tid]);
                ((float*) mm)[tid] = a;
                if (!ONE && g > 0 && a != mown) chg = g;
                if (!ONE) ((float*) cc)[tid] = ex2a(mown - a);
                mown = a;
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NQ; j += 4) {
            const float4 a = mm[j >> 2];
            s[j] = ex2a(s[j] - a.x), s[j + 1] = ex2a(s[j + 1] - a.y), s[j + 2] = ex2a(s[j + 2] - a.z), s[j + 3] = ex2a(s[j + 3] - a.w);
        }
#pragma unroll
        for (int j = NQ; j < NR; ++j) s[j] = 0.f;
        uint4* const pw = ps + warp * 32 * PQ;                                 // (a warp reads only its own weights: no barrier)
#pragma unroll
        for (int q = 0; q < PQ; ++q) {
            auto w2 = [&](int j) { return j < NQ ? pk_h2(s[j < NQ ? j : 0], s[j + 1 < NQ ? j + 1 : 0]) : 0u; };
            pw[lane * PQ + q] = make_uint4(w2(8 * q), w2(8 * q + 2), w2(8 * q + 4), w2(8 * q + 6));
        }
        {
            const float r = warp_sum_many<NR>(s, lane);
            if (!ONE && chg == g) {                                            // the sums so far to the new largest score
                lsum *= many_index<NR>(lane) < NQ ? ((const float*) cc)[many_index<NR>(lane)] : 0.f;
#pragma unroll
                for (int j = 0; j < NQ; j += 4) {
                    const float4 a = cc[ONE ? 0 : j >> 2];
                    const float c4[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k)
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[ONE ? 0 : j + k][d] *= c4[k];
                }
            }
            lsum = ONE ? r : lsum + r;
        }
        AT1_STOP(4, at1_any(s) ^ __float_as_uint(lsum))
        if (LOOPS)
#pragma unroll
            for (int j = 0; j < NQ; ++j) h[j][0] = h[j][1] = as_h2(0u);
        const int d = vb - A.pw;
        const uint2* const vo = (const uint2*) (vw + 4 * lane) + d * (HD / 4);     // the window's own rows, in shared memory
        const uint2* const vr = (const uint2*) (Vh + (size_t) rb * HD + 4 * lane);
        __syncwarp();
#pragma unroll VU
        for (int i0 = 0; i0 < 32; i0 += VB) {
        if (LOOPS && i0 > 0) {
#pragma unroll
            for (int i = 0; i < VB; ++i) vp[i] = vn[LOOPS ? i : 0];
            if (i0 + VB < 32)
#pragma unroll
                for (int i = 0; i < VB; ++i) vn[LOOPS ? i : 0] = __ldg(vr + (i0 + VB + i) * (HD / 4));
        }
        if (own)
#pragma unroll
            for (int i = 0; i < VB; ++i)
                if ((unsigned) (d + i0 + i) < (unsigned) A.Tw) vp[i] = vo[(i0 + i) * (HD / 4)];
        const uint4* const pi = pw + i0 * PQ;
#pragma unroll
        for (int i = 0; i < VB; ++i) {
            const half2 va = as_h2(vp[i].x), vc = as_h2(vp[i].y);
#pragma unroll
            for (int q = 0; q < PQ; ++q) {
                const uint4 w = pi[i * PQ + q];
                const uint32_t w4[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = 8 * q + 2 * k;
                    if (j >= NQ) break;
                    const half2 a = as_h2(w4[k]);
                    if (!LOOPS && i == 0) {
                        h[j][0] = __hmul2(__low2half2(a), va), h[j][1] = __hmul2(__low2half2(a), vc);
                        h[j + 1][0] = __hmul2(__high2half2(a), va), h[j + 1][1] = __hmul2(__high2half2(a), vc);
                    } else {
                        h[j][0] = __hfma2(__low2half2(a), va, h[j][0]), h[j][1] = __hfma2(__low2half2(a), vc, h[j][1]);
                        h[j + 1][0] = __hfma2(__high2half2(a), va, h[j + 1][0]), h[j + 1][1] = __hfma2(__high2half2(a), vc, h[j + 1][1]);
                    }
                }
            }
        }
        }
        if (!ONE) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const float2 a = __half22float2(h[j][0]), b = __half22float2(h[j][1]);
                float(&c)[4] = acc[ONE ? 0 : j];
                c[0] += a.x, c[1] += a.y, c[2] += b.x, c[3] += b.y;
            }
            if (g + 1 < A.G) {
                rb += NT;
                if (rb >= A.cap) rb -= A.cap;
                load_k(rb);
                __syncthreads();                                               // ws is written again
            }
        }
    }
    AT1_STOP(5, at1_any(h))
    // the warps' sums one after another, then the split's part: [hg][place in a ring of 32][query]: (m, l); [hg][split][query][32]: float4
    float2* const ml = (float2*) A.part + hg * 32 * NQ;
    float4* const ac = (float4*) ((float2*) A.part + 4 * 32 * 4 * WMAXB) + hg * AMS * NQ * 32 + lane;
    const int zr = (A.zb + z) & 31;                                            // a split's place in the ring: the same in every window
    // what this block joins: tokens z, z + S, ..; the gate's row of the first one is on its way
    const bool joins = z < A.T && warp < 4;
    float4 gt[NP];
    if (joins && !A.all) at1_fetch<NP>(gt, row_of(A.t0 + z, QC + 2 * HD + (4 * hg + warp) * HD), A.ss);
    if ((lane & (32 / NR - 1)) == 0) ((float*) (ls + warp * WQ))[many_index<NR>(lane)] = lsum;
    if (OVER) __syncthreads();
    if (ONE) {
#pragma unroll
        for (int j = 0; j < NQ; j += 2) hs[(warp * NQ + j) * 16 + lane] = make_uint4(h2_u(h[j][0]), h2_u(h[j][1]), h2_u(h[j + 1][0]), h2_u(h[j + 1][1]));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int j = warp + i * WPB;
            if (j < NQ) {
                const uint2* const f = (const uint2*) (hs + (j >> 1) * 32 + lane) + (j & 1);
                float4 r;
#pragma unroll
                for (int w = 0; w < WPB; w += 2) {                              // two warps' sums at a time: one instruction widens and adds them
                    const uint2 a = f[w * NQ * 32], b = w + 1 < WPB ? f[(w + 1 < WPB ? w + 1 : 0) * NQ * 32] : make_uint2(0u, 0u);
                    const float2 u = widen2(as_h2(a.x), as_h2(b.x)), v = widen2(as_h2(a.y), as_h2(b.y));
                    const float4 e = make_float4(u.x, u.y, v.x, v.y);
                    r = w == 0 ? e : f4add(r, e);
                }
                ac[(z * NQ + j) * 32] = r;
            }
        }
    } else {
        float4 r[RN];
#pragma unroll
        for (int i = 0; i < RN; ++i) r[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < WPB; c += CH) {
            if (warp >= c && warp < c + CH)
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const float(&a)[4] = acc[ONE ? 0 : j];
                    ((float4*) hs)[((warp - c) * NQ + j) * 32 + lane] = make_float4(a[0], a[1], a[2], a[3]);
                }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < RN; ++i) {
                const int j = warp + i * WPB;
                if (j < NQ)
#pragma unroll
                    for (int w = 0; w < CH; ++w)
                        if (c + w < WPB) r[i] = f4add(r[i], ((const float4*) hs)[(w * NQ + j) * 32 + lane]);
            }
            if (c + CH < WPB) __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < RN; ++i)
            if (warp + i * WPB < NQ) ac[(z * NQ + warp + i * WPB) * 32] = r[i];
    }
    if (tid < NQ) {
        float l = ((const float*) ls)[tid];
#pragma unroll
        for (int w = 1; w < WPB; ++w) l += ((const float*) (ls + w * WQ))[tid];
        ml[zr * NQ + tid] = make_float2(mown, l);
    }
    AT1_STOP(6, 0u)
    __threadfence();
    __syncthreads();
    AT1_STOP(7, 0u)
    if (tid == 0) atomicAdd(A.cnt + hg, 1u);
    if (!joins) {
        if (z < A.T)
            for (int t = z; t < A.T; t += A.S) __syncthreads(), __syncthreads();   // (the barriers of the warps that join)
        return;
    }
    at1_wait(A.cnt + hg, A.goal);
    const int z0 = A.zb & 31, zl = (lane - z0) & 31;                           // lane = a split's place in the ring; zl: its number in this launch
    const int hd = 4 * hg + warp, lp = 16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1);
    const bool in = zl < A.S;
    float* const wz = (float*) (sm + warp * 8);
    for (int t = z; t < A.T; t += A.S) {
        const int j = 4 * t + warp, tw = A.t0 + t;
        if (t != z && !A.all) at1_fetch<NP>(gt, row_of(tw, QC + 2 * HD + hd * HD), A.ss);
        float4 b[AMS], a, wv[4];
#pragma unroll
        for (int y = 0; y < AMS; ++y) b[y] = __ldcg(ac + j * 32 + y * NQ * 32);   // (behind the last split: an earlier window's numbers, times 0)
        const float2 mz = __ldcg(ml + lane * NQ + j);
        const float ms = in ? mz.x : -1e30f;
        float M = ms;
#pragma unroll
        for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float w = in ? ex2a(ms - M) : 0.f, iL = rcpa(warp_sum(w * (in ? mz.y : 0.f)));
        wz[zl] = w;
        __syncwarp();
#pragma unroll
        for (int y = 0; y < 4; ++y) wv[y] = ((const float4*) wz)[y];
#pragma unroll
        for (int y = 0; y < AMS; ++y) {
            const float4 v = wv[y >> 2];
            const float c = (y & 3) == 0 ? v.x : (y & 3) == 1 ? v.y : (y & 3) == 2 ? v.z : v.w;
            a = y == 0 ? f4scale(b[y], c) : make_float4(fmaf(c, b[y].x, a.x), fmaf(c, b[y].y, a.y), fmaf(c, b[y].z, a.z), fmaf(c, b[y].w, a.w));
        }
        a = f4scale(a, iL);
        if (!A.all) {
            const float4 g = at1_sum<NP>(gt);
            a = make_float4(a.x * sigma(g.x), a.y * sigma(g.y), a.z * sigma(g.z), a.w * sigma(g.w));
        }
        // the token's scale over these four heads and the vector's part (k_lrprep's layout)
        float mx = f4max(a);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) ((float*) ws)[warp] = mx;
        __syncthreads();
        const float4 q = ws[0];
        const int Sx = lr_exp(fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
        const float sc = two(Sx);
        float sl = a.x + a.y + a.z + a.w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) sl += __shfl_xor_sync(0xffffffffu, sl, o);
        if ((lane & 7) == 0) A.P.ssn[tw * A.nb * 8 + 4 * hd + (lane >> 3)] = sl * two(Sx - 24);
        if (tid == 0) A.P.un[hg * WMAXB + tw] = two(24 - Sx);
        ((uint2*) A.P.xh)[(tw * A.nb * 32 + hd * 16) * 2 + lp] = make_uint2(pk_h2(a.x * sc, a.z * sc), pk_h2(a.y * sc, a.w * sc));
        __syncthreads();                                                       // ws is written again
    }
}
#ifndef MG_DEVICE_ONLY   // (prevod.sh: single kernels)
template <int TT, int WPB, bool ONE>
void at1_go(const At1& A, cudaStream_t st) { k_at1<TT, WPB, LWP, ONE><<<dim3(A.S, 4), WPB * 32, 0, st>>>(A); }
// the window's attention (A without t0, T, zb, S, G, goal): tokens on both sides of a change of the splits' size go in two launches. come: the splits so far (the host's side of cnt)
inline void at1_launch(At1 A, unsigned& come, cudaStream_t st) {
    for (int a = 0; a < A.Tw;) {
        const At1Lv v = at1_level(A.pw + a, A.win);
        const bool one = v.wpb == 5;
        int b = a + 1;
        while (b < A.Tw && b - a < (one ? 8 : 4) && at1_level(A.pw + b, A.win).G == v.G && at1_level(A.pw + b, A.win).wpb == v.wpb) ++b;
        const int U = v.wpb * 32 * v.G, lo = std::max(A.win > 0 && A.pw + a >= A.win ? A.pw + a - A.win + 1 : 0, A.from);
        A.t0 = a, A.T = b - a, A.zb = lo / U, A.S = (A.pw + b - 1) / U - A.zb + 1, A.G = v.G, A.goal = come += (unsigned) A.S;
        if (A.S > AMS) {
            std::fprintf(stderr, "mg: at1: %d splits\n", A.S);
            std::exit(2);
        }
        if (one) switch (A.T) {
            case 1: at1_go<1, 5, true>(A, st); break;
            case 2: at1_go<2, 5, true>(A, st); break;
            case 3: at1_go<3, 5, true>(A, st); break;
            case 4: at1_go<4, 5, true>(A, st); break;
            case 5: case 6: at1_go<6, 5, true>(A, st); break;
            default: at1_go<8, 5, true>(A, st); break;
        } else if (A.T == 1) at1_go<1, 8, false>(A, st);
        else if (A.T == 2) at1_go<2, 8, false>(A, st);
        else at1_go<4, 8, false>(A, st);
        a = b;
    }
}
#endif

// the down product's vector silu(g) u from the gate | up rows (NP column parts ss floats apart, n = nb 256 columns each), scaled for every column part of the product by its
// own largest value. Grid (tokens, LWP) blocks of up to 320 threads with 8 columns each
template <int NP>
__global__ void __launch_bounds__(320) k_silup(const float* __restrict__ gu, int stride, size_t ss, int nb, LrX P) {
    __shared__ float redm[32];
    const int t = blockIdx.x, k = blockIdx.y, u0 = lw_b(nb, k) * 32, nu = lw_b(nb, k + 1) * 32 - u0, n = nb * QK, tid = threadIdx.x;
    const bool on = tid < nu;
    const int u = u0 + (on ? tid : 0), base = 64 * (u >> 3) + 4 * (u & 7);
    F8 g[NP], w[NP];
    const float* const x = gu + (size_t) t * stride;
#pragma unroll
    for (int s = 0; s < NP; ++s) g[s] = f8ld(x + (size_t) s * ss, base), w[s] = f8ld(x + (size_t) s * ss, n + base);
#pragma unroll
    for (int s = 1; s < NP; ++s) g[0].lo = f4add(g[0].lo, g[s].lo), g[0].hi = f4add(g[0].hi, g[s].hi), w[0].lo = f4add(w[0].lo, w[s].lo), w[0].hi = f4add(w[0].hi, w[s].hi);
    float a[8], b[8], mx = 0.f;
    f8_to(g[0], a), f8_to(w[0], b);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = a[i] * sigma(a[i]) * b[i], mx = fmaxf(mx, fabsf(a[i]));
    lr_part(P, t, nb, k, u, on, a, block_max1(on ? mx : 0.f, redm));
}

}  // namespace mg
