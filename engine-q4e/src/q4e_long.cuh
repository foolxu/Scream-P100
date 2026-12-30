// q4e_long.cuh (28 Dec 2026, 404 Engine; Q4E_ON=lqsa): the attention of a long context (QSA: the 512 blocks of 4 positions with the best scores, and the tail) in three launches made for a P100, one
// chat, one tier, windows of 1 to 5 rows, contexts up to 64K. Stock (nvprof, 3 rows, 4K / 32K): k_w_attn_prep 8 beside k_idx_kpq 8, k_idx_score_p 11 / 21, k_idx_selq 25, k_sel_bound 3, k_sel_fin 3,
// then k_w_attn3p 51 / 54 us a layer. Here, the same bits, the same lists, the same parts:
//   k_l_score  every norm and turn of the layer (the attention's q and new K / V rows, the index's q and new keys) and the scores: a warp a tile of 32 keys, a key widened once for all heads and tokens
//   k_l_top    a token's 512 best: a histogram of 2,048 bins between the smallest and the largest score still open, again inside the bin the 512th falls into, until it is settled (mostly twice)
//   k_l_att    the parts of k_w_attn3c: an SM the same share of every token; two warps a tile score 16 positions each, two add up half of the values' columns each, the rows asked for ahead
#pragma once
#include "q4e_attn1.cuh"
#include "q4e_meet.cuh"
namespace q4e {
constexpr int LQ_T = 5, LQ_NB = 56, LQ_NV = 16384;   // rows a window, blocks, visible blocks at most

// ---- the 512 largest of a token's scores (ties: the lower block first), as k_idx_selq: positions ascending, the tail behind them. Blocks (T) of 1024; key 1024 i + thread is thread's i-th
constexpr int LT_BINS = 2048, LT_PER = LQ_NV / 1024;
__device__ __forceinline__ int lt_up(int v, int lane) {   // the sum of the lanes up to this one
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
}
struct LtShared {
    int hb[LT_BINS], cw[LT_PER][32], ws[32], bs, nd, fu;
    float wr[32][2];
};
#ifdef Q4E_STAMP
#define LT_ST(i) do { if (threadIdx.x < 640) Q4E_ST(i); } while (0)
#else
#define LT_ST(i) ((void) 0)
#endif
template <int PER>   // keys a thread
__device__ __forceinline__ void lt_body(LtShared& S, const float* st, int nv, int* out) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float s[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        s[i] = 0.f;   // (past the last block: a score of 0 behind all others, never taken)
        if (1024 * i + tid < nv) s[i] = st[1024 * i];
    }
    LT_ST(1);
    int it = 2; (void) it;
    int k[PER];   // a key's bin; -1 - what became of it: -1 out, -2 taken
#pragma unroll
    for (int i = 0; i < PER; ++i) k[i] = 0;
    int need = QSA_TOP, B = 0;
    bool ties = false;
#pragma unroll 1
    for (;;) {   // the open keys are those of bin B: the smallest and the largest of them
        float mx = -1.f, mn = INFINITY;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const bool o = k[i] == B;
            if (!o && k[i] >= 0) k[i] = k[i] > B ? -2 : -1;
            mx = o ? fmaxf(mx, s[i]) : mx, mn = o ? fminf(mn, s[i]) : mn;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o)), mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        if (lane == 0) S.wr[w][0] = mx, S.wr[w][1] = mn;
        __syncthreads();   // (the bins are 0 again too)
        mx = S.wr[lane][0], mn = S.wr[lane][1];
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o)), mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        ties = mx == mn;
        LT_ST(it); ++it;
        if (ties) break;
        const float f = (LT_BINS - 1) / (mx - mn);
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (k[i] >= 0) {
                k[i] = min(max((int) ((s[i] - mn) * f), 0), LT_BINS - 1);   // (never falls when s grows, and mx is in another bin than mn)
                atomicAdd(&S.hb[k[i]], 1);
            }
        __syncthreads();
        LT_ST(it); ++it;
        const int b1 = LT_BINS - 1 - 2 * tid, c1 = S.hb[b1], c0 = S.hb[b1 - 1], c = c1 + c0;   // (from the top)
        const int up = lt_up(c, lane);
        if (lane == 31) S.ws[w] = up;
        __syncthreads();
        const int all = lt_up(S.ws[lane], lane), before = (w ? __shfl_sync(0xffffffffu, all, w - 1) : 0) + up - c;
        if (before < need && before + c >= need) {
            const bool hi = before + c1 >= need;
            const int n = need - before - (hi ? 0 : c1);
            S.bs = hi ? b1 : b1 - 1, S.nd = n, S.fu = n == (hi ? c1 : c0);
        }
        __syncthreads();
        LT_ST(it); ++it;
        B = S.bs, need = S.nd;
        S.hb[b1] = 0, S.hb[b1 - 1] = 0;
        if (S.fu) {   // all of the bin
#pragma unroll
            for (int i = 0; i < PER; ++i) k[i] = k[i] >= B ? -2 : k[i] >= 0 ? -1 : k[i];
            break;
        }
    }
    LT_ST(17);
    // places in block order: of the equal ones first, if the line runs through them (its first `need` are taken), then of the taken
#pragma unroll 1
    for (int pass = ties ? 0 : 1; pass < 2; ++pass) {
        unsigned b[PER];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            b[i] = __ballot_sync(0xffffffffu, pass ? k[i] == -2 : k[i] >= 0);
            if (lane == 0) S.cw[i][w] = __popc(b[i]);
        }
        __syncthreads();
        if (w < PER) {   // (warp i: row i)
            const int v = S.cw[w][lane], up = lt_up(v, lane);
            S.cw[w][lane] = up - v;
            if (lane == 31) S.ws[w] = up;
        }
        __syncthreads();
        LT_ST(18);
        const int rows = PER == 1 ? 0 : lt_up(lane < PER ? S.ws[lane] : 0, lane);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int at = (i ? __shfl_sync(0xffffffffu, rows, i - 1) : 0) + S.cw[i][w] + __popc(b[i] & ((1u << lane) - 1u));
            if (b[i] >> lane & 1u) {
                if (pass) {
                    const int p = 4 * (1024 * i + tid);
                    *(int4*) (out + 4 * at) = make_int4(p, p + 1, p + 2, p + 3);
                } else k[i] = at < need ? -2 : -1;
            }
        }
    }
}
__global__ void __launch_bounds__(1024) k_l_top(const float* sc, int scs, const int* ppos, int* pl, int* pln) {
    __shared__ LtShared S;
    const int t = blockIdx.x, tid = threadIdx.x, r = ppos[0] + t, nv = (r + 1) >> 2;
    LT_ST(0);
    S.hb[tid] = 0, S.hb[tid + 1024] = 0;
    if (nv <= QSA_TOP) {
        if (tid == 0) pln[t] = 0;
        return;
    }
    const float* const st = sc + (size_t) t * scs + tid;
    int* const out = pl + (size_t) t * QSA_PL;
    const int ntail = (r + 1) & 3;
    if (tid < ntail) out[4 * QSA_TOP + tid] = r - ntail + 1 + tid;
    if (tid == 0) pln[t] = 4 * QSA_TOP + ntail;
    if (nv <= 1024) lt_body<1>(S, st, nv, out);   // (a body for each size: a thread's keys are in its registers, and none it does not have cost it anything)
    else if (nv <= 2048) lt_body<2>(S, st, nv, out);
    else if (nv <= 4096) lt_body<4>(S, st, nv, out);
    else if (nv <= 8192) lt_body<8>(S, st, nv, out);
    else lt_body<16>(S, st, nv, out);
    LT_ST(19);
    Q4E_ST_SYNC();
}

// a lane's 4 values (columns lane + 32 i of a vector of 128): idx_prep_head's norm, weight and turn
__device__ __forceinline__ void lq_norm4(float (&v)[4], const float (&wn)[4], float2 r, float eps) {
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = __fmul_rn(v[i], v[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, s[i], o));
    const float n = rsqrtf(fmaf(__fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3])), 1.f / 128.f, eps));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], n), wn[i]);
    const float x = v[0], y = v[1];
    v[0] = fmaf(x, r.x, -__fmul_rn(r.y, y));
    v[1] = fmaf(r.y, x, __fmul_rn(y, r.x));
}

// ---- the layer's norms and the scores. iqk [t][640]: the index's projection (q 4 x 128, k 128); qkv [t][4608]: the attention's (its q are turned in place). Blocks (LQ_NB) of LS_W warps:
// warps 0 .. LS_S - 1 score 16 keys at a time (lanes 0 - 15 heads 0 and 1, 16 - 31 heads 2 and 3), warp LS_S makes the window's new keys, the last one the attention's q (or its K / V row)
constexpr int LS_S = 12, LS_W = LS_S + 2, LS_KR = 68, LS_QR = 132;   // scoring warps, warps, halves a staged row of 64 columns, floats a q
struct LongBuf {   // the layer's caches and norms
    const float *iqn, *ikn, *aqn, *akn;
    __half *Kraw, *Kpool, *K, *V;
};
template <int TT>
__global__ void __launch_bounds__(LS_W * 32, 1) k_l_score(const float* iqk, float* qkv, LongBuf L, const float2* rot, const int* ppos, float eps, float* sc, int scs) {
    constexpr int NN = (TT + 3) / 4;   // new keys at most
    __shared__ __align__(16) float qs[TT * 4 * LS_QR];
    __shared__ __align__(16) __half ks[LS_S][16 * LS_KR];
    __shared__ __align__(16) __half nk[NN][128];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, b = blockIdx.x, pos0 = ppos[0], nold = pos0 >> 2, nvl = (pos0 + TT) >> 2;
    Q4E_ST(0);
    const bool score = w < LS_S;
    int unit = b + LQ_NB * w;   // 16 keys
    uint4 kr[2][4];
    auto ask = [&](int h) {   // half h of the unit's columns: 4 keys a load, 8 lanes a key
        const uint4* const p = (const uint4*) (L.Kpool + (size_t) unit * 16 * 128 + (lane >> 3) * 128 + 64 * h + 8 * (lane & 7));
#pragma unroll
        for (int u = 0; u < 4; ++u) kr[h][u] = p[64 * u];   // (4 keys of 256 bytes further)
    };
    bool go = score && 16 * unit < nvl;
    if (go) ask(0), ask(1);
    // the index's q: every block norms all of them
#pragma unroll 1
    for (int n = w; n < 4 * TT; n += LS_W) {
        const float* const p = iqk + (size_t) (n >> 2) * 640 + (n & 3) * 128 + lane;
        float v[4], wn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[32 * i], wn[i] = L.iqn[32 * i + lane];
        lq_norm4(v, wn, rot[((n >> 2) + 3) * 32 + lane], eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) qs[n * LS_QR + 32 * i + lane] = v[i];
    }
    Q4E_ST(1);
    if (w == LS_S) {   // the blocks of positions that this window completes, and its raw keys
#pragma unroll 1
        for (int j = nold; j < nvl; ++j) {
            float k4[4][4], v[4], wn[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int p = 4 * j + m;
                const bool mine = p >= pos0;
                const float* const pf = iqk + (size_t) (mine ? p - pos0 : 0) * 640 + 512 + lane;
                const __half* const ph = L.Kraw + (size_t) p * 128 + lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) k4[m][i] = mine ? f16r(pf[32 * i]) : __half2float(ph[32 * i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (((k4[0][i] + k4[1][i]) + k4[2][i]) + k4[3][i]) * 0.25f, wn[i] = L.ikn[32 * i + lane];
            lq_norm4(v, wn, rot[(4 * j - pos0 + 3) * 32 + lane], eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half a = __float2half_rn(v[i]);
                nk[j - nold][32 * i + lane] = a;
                if (b == 0) L.Kpool[(size_t) j * 128 + 32 * i + lane] = a;
            }
        }
        if (b == 0)
#pragma unroll 1
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) L.Kraw[(size_t) (pos0 + t) * 128 + 32 * i + lane] = __float2half_rn(iqk[(size_t) t * 640 + 512 + 32 * i + lane]);
    }
    Q4E_ST(2);
    __syncthreads();
    Q4E_ST(3);
    if (score) {
        const int j16 = lane & 15, hg = lane >> 4;
        __half* const st = ks[w];
#pragma unroll 1
        while (go) {
            const int mine = unit;
            unit += LQ_NB * LS_S;
            const bool more = 16 * unit < nvl;
            float d[TT][2];
#pragma unroll
            for (int t = 0; t < TT; ++t) d[t][0] = d[t][1] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int row = 4 * u + (lane >> 3), j = mine * 16 + row;
                    uint4 v = kr[h][u];
                    if (j >= nold && j < nvl) v = *(const uint4*) (nk[j - nold] + 64 * h + 8 * (lane & 7));
                    uint2* const o = (uint2*) (st + row * LS_KR + 8 * (lane & 7));
                    o[0] = make_uint2(v.x, v.y), o[1] = make_uint2(v.z, v.w);
                }
                if (more) ask(h);
                __syncwarp();
#pragma unroll 1
                for (int c = 0; c < 16; c += 2) {   // (all loads of a step before its products: ptxas would do head after head, each waiting for its own load)
                    const uint2* const kp = (const uint2*) (st + j16 * LS_KR + 4 * c);
                    const uint2 r0 = kp[0], r1 = kp[1];
                    float4 q[2][TT][2];
                    float a[2][TT][2];
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int t = 0; t < TT; ++t)
#pragma unroll
                            for (int e = 0; e < 2; ++e) q[z][t][e] = *(const float4*) (qs + (t * 4 + 2 * hg + e) * LS_QR + 64 * h + 4 * (c + z));
                    const float4 kk[2] = {h4f(r0), h4f(r1)};
#pragma unroll
                    for (int y = 0; y < 4; ++y)   // the products in the stock's order: y, x, z, w
#pragma unroll
                        for (int z = 0; z < 2; ++z)
#pragma unroll
                            for (int t = 0; t < TT; ++t)
#pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    const float4 u = q[z][t][e];
                                    float& g = a[z][t][e];
                                    g = y == 0 ? __fmul_rn(u.y, kk[z].y) : y == 1 ? fmaf(u.x, kk[z].x, g) : y == 2 ? fmaf(u.z, kk[z].z, g) : fmaf(u.w, kk[z].w, g);
                                }
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int t = 0; t < TT; ++t)
#pragma unroll
                            for (int e = 0; e < 2; ++e) d[t][e] = __fadd_rn(d[t][e], a[z][t][e]);
                }
                __syncwarp();
            }
            const int j = mine * 16 + j16;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                constexpr float C = 0.08838834764831845f;
                const float lo = fmaf(fmaxf(d[t][1], 0.f), C, fmaf(fmaxf(d[t][0], 0.f), C, 0.f)), z = __shfl_xor_sync(0xffffffffu, lo, 16);
                if (hg && j < (pos0 + t + 1) >> 2) sc[(size_t) t * scs + j] = fmaf(fmaxf(d[t][1], 0.f), C, fmaf(fmaxf(d[t][0], 0.f), C, z));
            }
            go = more;
            Q4E_ST(4);
        }
        Q4E_ST(5);
    } else if (w == LS_W - 1)
#pragma unroll 1
        for (int n = b; n < 9 * TT; n += LQ_NB) {   // k_w_attn_prep
            const int t = n / 9, h = n - 9 * t;
            float* const p = qkv + (size_t) t * 4608 + 512 * h + lane;
            const float* const pn = (h == 8 ? L.akn : L.aqn) + lane;
            float v[8], wn[8], x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = p[32 * i], wn[i] = pn[32 * i], x[i] = p[256 + 32 * i];   // (a head's: its gate, not needed)
            a1_norm(v, wn, rot[(t + 3) * 32 + lane], eps);
            if (h < 8)
#pragma unroll
                for (int i = 0; i < 8; ++i) p[32 * i] = v[i];
            else
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const size_t o = (size_t) (pos0 + t) * 256 + 32 * i + lane;
                    L.K[o] = __float2half_rn(v[i]), L.V[o] = __float2half_rn(x[i]);
                }
            Q4E_ST(6);
        }
    Q4E_ST_SYNC();
}

// ---- the parts of the attention, as k_w_attn3p's: [t][LQ_NB][8 heads][m, l, 256]. Grid (LQ_NB, LA::NG): a block has tiles s and s + LQ_NB of each of its up to three tokens (s another one for
// each: 9 of a token's shares have two tiles). A token's four warps: 0, 1 score 16 positions of the tile each (a lane a position and four heads), 2, 3 add up the values of 128 columns each
// (a lane 8 columns and four heads); each of these two makes the softmax for itself, so nobody waits for it
template <int TT>
struct LA {
    static constexpr int NG = TT <= 3 ? 1 : 2, TB = (TT + NG - 1) / NG, NW = 4 * TB, NT = 32 * NW, SR = 36;   // token groups, tokens and warps a block, halves a staged row of 32 columns
};
template <int TT>
__global__ void __launch_bounds__(LA<TT>::NT, 1) k_l_att(const float* qkv, const __half* K, const __half* V, const int* ppos, const int* pl, const int* pln, float scale, float* part) {
    constexpr int TB = LA<TT>::TB, SR = LA<TT>::SR;
    __shared__ __align__(16) float qs[TB][8][256];
    __shared__ float sv[TB][2][8][32];               // a tile's scores
    __shared__ __align__(16) float es[TB][2][32][8];   // a warp's own softmax
    __shared__ __align__(16) __half ks[TB][2][16 * SR];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, k = w & 3, tb = w >> 2, t = blockIdx.y * TB + tb;
    const bool mine = t < TT, val = k >= 2;
    const int s = (blockIdx.x + 9 * t) % LQ_NB, half = k & 1, hg = lane >> 4, l16 = lane & 15;
    Q4E_ST(0);
    int n = 0, two = 0;   // the token's list, whether anybody here has a second tile
    const int* list = nullptr;
    {
        const int p0 = ppos[0];
#pragma unroll
        for (int i = 0; i < TB; ++i) {
            const int u = blockIdx.y * TB + i;
            if (u >= TT) continue;
            const int c = pln[u], m = c > 0 ? c : p0 + u + 1;
            two |= (blockIdx.x + 9 * u) % LQ_NB + LQ_NB < (m + 31) >> 5;
            if (i == tb) n = m, list = c > 0 ? pl + (size_t) u * QSA_PL : nullptr;
        }
    }
    const int nt = (n + 31) >> 5;   // tiles of the token
    Q4E_ST(1);
    auto place = [&](int i) { return list ? list[min(i, n - 1)] : min(i, n - 1); };
    float4 q4[4];
    const float4* const q0 = (const float4*) (qkv + (size_t) t * 4608) + 128 * 2 * k;   // heads 2 k, 2 k + 1
#pragma unroll
    for (int i = 0; i < 4; ++i) q4[i] = mine ? q0[128 * (i >> 1) + 32 * (i & 1) + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    // K: a unit is 32 columns of 16 positions (two loads); four are under way
    uint4 kr[4][2];
    size_t kp[2] = {0, 0};
    auto rows = [&](int tile) {
#pragma unroll
        for (int u = 0; u < 2; ++u) kp[u] = (size_t) place(32 * tile + 16 * half + 8 * u + (lane >> 2)) * 256 + 8 * (lane & 3);
    };
    auto askk = [&](int u) {
#pragma unroll
        for (int i = 0; i < 2; ++i) kr[u & 3][i] = *(const uint4*) (K + kp[i] + 32 * u);
    };
    // V: a row's 128 columns a load; eight rows are under way
    uint4 vr[8];
    int vp[8];
    auto vrows = [&](int tile) {
#pragma unroll
        for (int g = 0; g < 8; ++g) vp[g] = place(32 * tile + 4 * g);
    };
    auto askv = [&](int j) { vr[j & 7] = *(const uint4*) (V + (size_t) (vp[j >> 2] + (j & 3)) * 256 + 128 * half + 8 * l16); };
    const bool any = mine && s < nt;
    if (any && !val) {
        rows(s);
#pragma unroll
        for (int u = 0; u < 4; ++u) askk(u);
    } else if (any) {
        vrows(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) askv(j);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) *(float4*) &qs[tb][2 * k + (i >> 1)][128 * (i & 1) + 4 * lane] = q4[i];
    __syncthreads();
    Q4E_ST(2);
    float m[8], l[8], acc[4][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) m[h] = -INFINITY, l[h] = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
    auto score = [&](int tile, int nx) {   // the tile's scores into sv[nx]
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        __half* const st = ks[tb][half];
        const float* const q = qs[tb][4 * hg];
#pragma unroll 1
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint2* const o = (uint2*) (st + (8 * i + (lane >> 2)) * SR + 8 * (lane & 3));
                    o[0] = make_uint2(kr[u][i].x, kr[u][i].y), o[1] = make_uint2(kr[u][i].z, kr[u][i].w);
                }
                if (h == 0) askk(4 + u);
                __syncwarp();
                const int d0 = 32 * (4 * h + u);
#pragma unroll
                for (int d = 0; d < 32; d += 8) {   // (the loads of a step before its products)
                    const uint2* const kp = (const uint2*) (st + l16 * SR + d);
                    const uint2 r0 = kp[0], r1 = kp[1];
                    float4 y[2][4];
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int e = 0; e < 4; ++e) y[z][e] = *(const float4*) (q + 256 * e + d0 + d + 4 * z);
                    const float4 x[2] = {h4f(r0), h4f(r1)};
#pragma unroll
                    for (int z = 0; z < 2; ++z)
#pragma unroll
                        for (int c = 0; c < 4; ++c)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                v[e] = c == 0 ? fmaf(y[z][e].x, x[z].x, v[e]) : c == 1 ? fmaf(y[z][e].y, x[z].y, v[e]) : c == 2 ? fmaf(y[z][e].z, x[z].z, v[e]) : fmaf(y[z][e].w, x[z].w, v[e]);
                }
                __syncwarp();
            }
        const int j = 16 * half + l16;
        const bool in = 32 * tile + j < n;
#pragma unroll
        for (int e = 0; e < 4; ++e) sv[tb][nx][4 * hg + e][j] = in ? __fmul_rn(v[e], scale) : -INFINITY;
    };
    auto sum = [&](int tile, int nx) {   // the softmax of the scores in sv[nx], merged with what the token's first tile left, and the values
        const int jn = min(32, n - 32 * tile);
        const bool in = lane < jn;
        float a[8], mt[8], lt[8], fo[8];
        float* const eo = es[tb][half][lane];
#pragma unroll
        for (int h = 0; h < 8; ++h) mt[h] = a[h] = sv[tb][nx][h][lane];
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int h = 0; h < 8; ++h) mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], o));
#pragma unroll
        for (int h = 0; h < 8; ++h) lt[h] = a[h] = in ? __expf(a[h] - mt[h]) : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int h = 0; h < 8; ++h) lt[h] = __fadd_rn(lt[h], __shfl_xor_sync(0xffffffffu, lt[h], o));
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float nm = fmaxf(m[h], mt[h]), fc = __expf(mt[h] - nm);
            fo[h] = __expf(m[h] - nm);
            l[h] = fmaf(l[h], fo[h], __fmul_rn(lt[h], fc));
            m[h] = nm;
            eo[h] = __fmul_rn(a[h], fc);
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float f = hg ? fo[4 + h] : fo[h];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = __fmul_rn(acc[h][i], f);
        }
        Q4E_ST(5 + 2 * nx);
        const float4* const ep = (const float4*) es[tb][half][0] + hg;
#pragma unroll 1
        for (int j0 = 0; j0 < 32; j0 += 8)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 r = vr[j];
                if (j0 < 24) askv(j0 + 8 + j);
                if (j0 + j >= jn) continue;
                const float4 e4 = ep[2 * (j0 + j)], x = h4f(make_uint2(r.x, r.y)), y = h4f(make_uint2(r.z, r.w));
                const float v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, e[4] = {e4.x, e4.y, e4.z, e4.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 4; ++h) acc[h][i] = fmaf(e[h], v[i], acc[h][i]);
            }
        __syncwarp();   // (nobody reads es any more when the next tile's come)
        Q4E_ST(6 + 2 * nx);
    };
    if (any && !val) score(s, 0);
    if (!val) Q4E_ST(3);
    __syncthreads();
    Q4E_ST(4);
    const bool b2 = any && s + LQ_NB < nt;
    if (val) {
        if (any) sum(s, 0);
        if (b2) {
            vrows(s + LQ_NB);
#pragma unroll
            for (int j = 0; j < 8; ++j) askv(j);
        }
    } else if (b2) {
        rows(s + LQ_NB);
#pragma unroll
        for (int u = 0; u < 4; ++u) askk(u);
        score(s + LQ_NB, 1);
    }
    if (two) {
        __syncthreads();
        if (b2 && val) sum(s + LQ_NB, 1);
    }
    if (any && val) {
        float* const pp = part + ((size_t) t * LQ_NB + s) * 8 * 258 + 4 * hg * 258;
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 8; i += 2) *(float2*) (pp + 258 * h + 2 + 128 * half + 8 * l16 + i) = make_float2(acc[h][i], acc[h][i + 1]);
        if (half == 0 && l16 == 0)
#pragma unroll
            for (int h = 0; h < 4; ++h) *(float2*) (pp + 258 * h) = hg ? make_float2(m[4 + h], l[4 + h]) : make_float2(m[h], l[h]);
    }
    Q4E_ST(9);
    Q4E_ST_SYNC();
}
}  // namespace q4e
