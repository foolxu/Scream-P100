// hy41_chain.cuh (31 Dec 2026): a window's attention (up to 4 tokens) in three launches and one beside them instead of nine in a row.
// The idea is that of Junk GPU Lab's 404 Engine (Michel Willemse, MIT; https://zenodo.org/records/25764960, CC-BY 4.0): blocks that stay on the card, the next
// step's weights in registers before its input is there, and words that say themselves whether their value has come. What this file does with it is ours:
//   k_att1   q_a, kv_a, the router's guess (and the indexer's inputs) -> each block norms the query latents itself -> q_b -> k_b; the K/V rows beside them
//   k_gate   the gate's product in a second stream while the first one goes on: few loads under way, so that the short steps' loads do not queue behind them
//   k_att2   scores, softmax and sums (hy41_att.cuh)
//   k_att3   v_b with the gate -> o
// The products run as in k_mp (hy41_p12.cuh): the same numbers bit by bit. A buffer somebody waits for holds NONE at rest: who used it last puts that back
#pragma once
#include "hy41_p12.cuh"
constexpr int FT = 4;                    // the longest window these launches take
#ifndef HY41_WAITS
#define HY41_WAITS (1u << 25)             // (half a minute of asking: a block is missing)
#endif
constexpr unsigned WAITS = HY41_WAITS;
#ifdef HY41_STUCK                       // (tests: count who waited in vain and go on)
__device__ unsigned g_stuck[16];
__device__ __forceinline__ bool stuck(unsigned w, int who) { breathe(); if (w <= WAITS) return false; atomicAdd(&g_stuck[who], 1u); return true; }
#else
__device__ __forceinline__ bool stuck(unsigned w, int) { if (w > WAITS) __trap(); breathe(); return false; }
#endif

// ranges that go back to NONE, by the blocks b < B of a launch behind their last reader
struct Clr {
    unsigned* p[4];
    int n[4];        // words, a multiple of 4
};
__device__ __forceinline__ void clr_run(const Clr& C, int b, int B) {
    const uint4 no = make_uint4(NONE, NONE, NONE, NONE);
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int n = C.n[j] >> 2;
        uint4* p = (uint4*) C.p[j];
#pragma unroll 1
        for (int i = b * (int) blockDim.x + (int) threadIdx.x; i < n; i += B * (int) blockDim.x) p[i] = no;
    }
}
__global__ void k_none(unsigned* p, size_t n) {   // the first time
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = NONE;
}

// ------------------------------------------------------------------ 512 columns of RPW rows in a warp's registers
template <bool E8, int RPW> struct Rows {
    static constexpr int SW = E8 ? 128 : 192;   // words of 512 columns
    uint4 ab[RPW];
    uint2 c[E8 ? 1 : RPW];
    __device__ __forceinline__ void load(const uint32_t* p, size_t step, int lane, int third = 128) {   // p: where they begin in the first row; step: words from row to row
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            ab[r] = __ldg((const uint4*) (p + r * step) + lane);
            if (!E8) c[r] = __ldg((const uint2*) (p + r * step + third) + lane);
        }
    }
    __device__ __forceinline__ void open(uint32_t (&v)[RPW][8]) const {   // as FP16 pairs
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (E8) {
                const uint4 b = ab[r];
                v[r][0] = e4h(b.x << 8), v[r][1] = e4h(b.x), v[r][2] = e4h(b.y << 8), v[r][3] = e4h(b.y);
                v[r][4] = e4h(b.z << 8), v[r][5] = e4h(b.z), v[r][6] = e4h(b.w << 8), v[r][7] = e4h(b.w);
            } else {
                const uint4 l = p12(ab[r].x, ab[r].y, c[r].x), h = p12(ab[r].z, ab[r].w, c[r].y);
                v[r][0] = l.x, v[r][1] = l.y, v[r][2] = l.z, v[r][3] = l.w, v[r][4] = h.x, v[r][5] = h.y, v[r][6] = h.z, v[r][7] = h.w;
            }
        }
    }
};
// 512 columns of the inputs in shared memory: xs[token][half][lane], 4 pairs each
typedef uint4 Xs[2][32];
__device__ __forceinline__ void put_quad(Xs* xs, int t, int i, float4 f, bool e8, float k) {   // four numbers (quad i of the 128); an FP8 matrix's bytes come out as the pairs 0 2 and 1 3, and the 128 columns' scale goes into x
    if (e8) f = make_float4(f.x * k, f.z * k, f.y * k, f.w * k);
    ((uint2*) &xs[t][(i >> 1) & 1][i >> 2])[i & 1] = make_uint2(h2_bits(__floats2half2_rn(f.x, f.y)), h2_bits(__floats2half2_rn(f.z, f.w)));
}
template <int RPW, int TM> __device__ __forceinline__ void dots(const uint32_t (&v)[RPW][8], const Xs* xs, int lane, __half2 (&a)[RPW][TM]) {
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 x = xs[t][h][lane];
#pragma unroll
            for (int r = 0; r < RPW; ++r)
                a[r][t] = __hfma2(as_h2(v[r][4 * h + 3]), as_h2(x.w), __hfma2(as_h2(v[r][4 * h + 2]), as_h2(x.z), __hfma2(as_h2(v[r][4 * h + 1]), as_h2(x.y), __hfma2(as_h2(v[r][4 * h]), as_h2(x.x), a[r][t]))));
        }
}
template <int RPW, int TM> struct Sums {
    static constexpr int Q = RPW * TM, P = Q <= 2 ? 2 : Q <= 4 ? 4 : Q <= 8 ? 8 : Q <= 16 ? 16 : 32, D = 32 / P;
    float s[P];
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < P; ++i) s[i] = 0.f;
    }
    __device__ __forceinline__ void fold(__half2 (&a)[RPW][TM]) {   // (16 products a half at most in FP16)
#pragma unroll
        for (int r = 0; r < RPW; ++r)
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const float2 f = __half22float2(a[r][t]);
                s[r * TM + t] += f.x + f.y, a[r][t] = as_h2(0u);
            }
    }
};
template <int RPW, int TM> __device__ __forceinline__ void zero(__half2 (&a)[RPW][TM]) {
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < TM; ++t) a[r][t] = as_h2(0u);
}

// ------------------------------------------------------------------ rows of a matrix of many columns (a multiple of 512), a segment of 512 a round
// The block takes units u, u + du, .. < nu of NT / 32 x RPW rows. The next round's weights and inputs are asked for while this round's products run.
// CV: the inputs may not be there yet (NONE)
template <bool E8, bool CV, int RPW, int TM, int NT>
__device__ __forceinline__ void run_rows(const MvD& M, int u, const int du, const int nu, const int T, Xs* xs) {
    constexpr int WB = NT / 32, UR = WB * RPW, SW = Rows<E8, RPW>::SW, XQ = (TM * 128 + NT - 1) / NT;
    typedef Sums<RPW, TM> S;
    if (u >= nu) return;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nc = M.cols >> 9, id = lane / S::D, rr = min(id / TM, RPW - 1), tt = id % TM;
    const size_t step = (size_t) nc * SW;
    const uint32_t* const W = (const uint32_t*) M.w;
    auto row = [&](int v) { return min((v * WB + wp) * RPW, M.rows - RPW); };
    float4 f[XQ];
    uint32_t k[XQ];
    auto xload = [&](int c, int v) {   // (first: what is asked for behind the weights comes behind them)
        const uint16_t* sc = M.sc + (size_t) (v * UR >> 7) * (M.cols >> 7);
#pragma unroll
        for (int z = 0; z < XQ; ++z) {
            const int e = threadIdx.x + NT * z, q = e < TM * 128 ? e : 0, at = 128 * c + (q & 127);
            const float4* p = (const float4*) (M.x + (size_t) (q >> 7) * M.ldx) + at;
            f[z] = CV ? ask(p) : __ldg(p);
            if (E8) k[z] = __ldg(sc + (at >> 5));
        }
    };
    int r0 = row(u), c = 0;
    Rows<E8, RPW> n;
    float rk = 0.f;
    xload(0, u);
    if (!E8) rk = __ldg(M.rs + r0 + rr);
    n.load(W + r0 * step, step, lane);
    __half2 a[RPW][TM];
    S s;
    zero(a), s.clear();
#pragma unroll 1
    for (;;) {
        uint32_t v[RPW][8];
        n.open(v);
        if (CV) {
#pragma unroll 1
            for (unsigned w = 0;; ++w) {
                bool ok = true;
#pragma unroll
                for (int z = 0; z < XQ; ++z) { const int e = threadIdx.x + NT * z; ok = ok && (e >= T * 128 || come(f[z])); }
                if (all_here(ok) || stuck(w, 0)) break;
                xload(c, u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int z = 0; z < XQ; ++z) {
            const int e = threadIdx.x + NT * z, t = e >> 7;
            if (t < TM) put_quad(xs, t, e & 127, t < T ? f[z] : make_float4(0.f, 0.f, 0.f, 0.f), E8, E8 ? bf2f(k[z]) * 256.f * M.nrm : 1.f);
        }
        __syncthreads();
        const bool last = c + 1 >= nc;
        const int u1 = last && u + du < nu ? u + du : u, c1 = !last ? c + 1 : u1 != u ? 0 : c, r1 = row(u1);   // (at the end: this round's once more, nobody uses them)
        const float rk0 = rk;
        xload(c1, u1);
        if (!E8) rk = __ldg(M.rs + r1 + rr);
        n.load(W + r1 * step + c1 * SW, step, lane);
        dots(v, xs, lane, a);
        if ((c & 1) || last) s.fold(a);
        if (last) {
            const float o = sums_to_lanes<S::P>(s.s) * (E8 ? 1.f / M.nrm : rk0);
            if (lane % S::D == 0 && id < S::Q && tt < T && (u * WB + wp) * RPW < M.rows) M.y[(size_t) tt * M.ldy + r0 + rr] = o;
            if (u1 == u) return;
            s.clear();
        }
        u = u1, c = c1, r0 = r1;
    }
}

// ------------------------------------------------------------------ the first launch
constexpr int A1J = 5;
struct Att1 {
    MvD l[A1J];               // 3072 columns in 12 bits: q_a first (what the others wait for), then the guess, kv_a, the indexer's two
    int end[A1J], nl;         // their units of 32 rows, counted through
    MvD qb, iqb, kb;          // iqb.rows == 0: none
    const float* qr;          // q_a's results as they come (NONE at rest), and the norm's weights
    const float* qw;
    const float *kvr, *kw;    // kv_a's, the same
    __half* cache;
    int ring, B, sp;          // B: blocks that go through the chain; behind them T for the K/V rows (and with sp T for the indexer's keys)
    const float *ikr, *ikw;
    float* ik;
    const int* pos;
    const float2* rope;       // this kind of layer's table
    Clr clr;
};
// q_b's kind: rows of 1024 columns (two segments at once, asked for a unit ahead) times the block's own normed latents xf
template <bool E8, int TM> struct Two {
    static constexpr int RPW = 4, WB = 8, SW = Rows<E8, RPW>::SW;
    typedef Sums<RPW, TM> S;
    Rows<E8, RPW> n[2];
    float rk;
    uint32_t k;
    __device__ __forceinline__ void load(const MvD& M, int u) {
        const int th = threadIdx.x, lane = th & 31, wp = th >> 5, r = (u * WB + wp) * RPW;
        const uint32_t* W = (const uint32_t*) M.w + (size_t) r * 2 * SW;
        if (E8) k = __ldg(M.sc + (u >> 2) * 8 + wp), rk = 0.f;
        else rk = __ldg(M.rs + r + min(lane / S::D / TM, RPW - 1)), k = 0;
        n[0].load(W, 2 * SW, lane), n[1].load(W + SW, 2 * SW, lane);
    }
    __device__ __forceinline__ void run(const MvD& M, int u, const int du, const int T, const float4* xf, Xs (*xs)[TM]) {   // (load(M, u) has gone out)
        const int nu = M.rows >> 5, th = threadIdx.x, lane = th & 31, wp = th >> 5, id = lane / S::D, rr = min(id / TM, RPW - 1), tt = id % TM;
        if (u >= nu) return;
#pragma unroll 1
        for (;;) {
            __syncthreads();
#pragma unroll
            for (int t = 0; t < TM; ++t) put_quad(xs[th >> 7], t, th & 127, t < T ? xf[t * 256 + th] : make_float4(0.f, 0.f, 0.f, 0.f), E8, E8 ? bf2f(k) * 256.f * M.nrm : 1.f);
            __syncthreads();
            const Rows<E8, RPW> m0 = n[0], m1 = n[1];
            const float rk0 = rk;
            const int u1 = u + du < nu ? u + du : u;
            load(M, u1);
            __half2 a[RPW][TM];
            S s;
            zero(a), s.clear();
            uint32_t v[RPW][8];
            m0.open(v), dots(v, xs[0], lane, a);
            m1.open(v), dots(v, xs[1], lane, a);
            s.fold(a);
            const float o = sums_to_lanes<S::P>(s.s) * (E8 ? 1.f / M.nrm : rk0);
            if (lane % S::D == 0 && id < S::Q && tt < T) M.y[(size_t) tt * M.ldy + (u * WB + wp) * RPW + rr] = o;
            if (u1 == u) return;
            u = u1;
        }
    }
};
// k_b: a head's 512 rows of 192 columns times its q. k_mp used 12 of a warp's 32 lanes for them; here 4 lanes share a row, 8 rows a warp, and add up in the
// same order: (g + g8) + g4 in a lane, then lanes 2 and 1 apart. A unit: 128 rows, two sets of 8 a warp
template <int TM> __device__ __forceinline__ void run_kb(const MvD& M, int u, const int du, const int T, Xs* xs) {
    constexpr int GW = 12 * 6;   // words a row
    const int nu = M.rows >> 7;
    if (u >= nu) return;
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, g = lane & 3, qt = th / 48, qi = th % 48;
    const uint32_t* const W = (const uint32_t*) M.w;
    const int tt = TM == 4 ? g : TM == 2 ? g >> 1 : 0;   // whose sum this lane ends with
    const bool out = (TM == 4 || (TM == 2 ? !(g & 1) : g == 0)) && tt < T;
    uint4 ab[2][3];
    uint2 cc[2][3];
    float rk[2];
    float4 f;
    auto xload = [&](int v) { f = ask((const float4*) (M.x + (size_t) (qt < TM ? qt : 0) * M.ldx + (size_t) (v >> 2) * M.xg) + (qt < TM ? qi : 0)); };
    auto rows = [&](int v, int s) { return v * 128 + s * 64 + wp * 8 + (lane >> 2); };
    auto load = [&](int v) {
        xload(v);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = rows(v, s);
            const uint32_t* p = W + (size_t) r * GW;
            rk[s] = __ldg(M.rs + r);
#pragma unroll
            for (int i = 0; i < 3; ++i) ab[s][i] = __ldg((const uint4*) p + g + 4 * i), cc[s][i] = __ldg((const uint2*) (p + 48) + g + 4 * i);
        }
    };
    load(u);
#pragma unroll 1
    for (;;) {
#pragma unroll 1
        for (unsigned w = 0; !all_here(qt >= T || come(f)); ++w) {
            if (stuck(w, 1)) break;
            xload(u);
        }
        __syncthreads();
        if (qt < TM) put_quad(xs, qt, qi, qt < T ? f : make_float4(0.f, 0.f, 0.f, 0.f), false, 1.f);
        __syncthreads();
        uint4 A[2][3];
        uint2 C[2][3];
        float K[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            K[s] = rk[s];
#pragma unroll
            for (int i = 0; i < 3; ++i) A[s][i] = ab[s][i], C[s][i] = cc[s][i];
        }
        const int u1 = u + du < nu ? u + du : u;
        load(u1);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float m[3][TM];
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const uint4 v[2] = {p12(A[s][i].x, A[s][i].y, C[s][i].x), p12(A[s][i].z, A[s][i].w, C[s][i].y)};
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    __half2 a = as_h2(0u);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 x = xs[t][h][g + 4 * i];
                        a = __hfma2(as_h2(v[h].w), as_h2(x.w), __hfma2(as_h2(v[h].z), as_h2(x.z), __hfma2(as_h2(v[h].y), as_h2(x.y), __hfma2(as_h2(v[h].x), as_h2(x.x), a))));
                    }
                    const float2 e = __half22float2(a);
                    m[i][t] = e.x + e.y;
                }
            }
            float b[TM];
#pragma unroll
            for (int t = 0; t < TM; ++t) b[t] = m[0][t] + m[2][t] + m[1][t];
            if (TM == 4) {
                const bool up = g & 2;
#pragma unroll
                for (int j = 0; j < 2; ++j) b[j] = (up ? b[j + 2] : b[j]) + __shfl_xor_sync(0xffffffffu, up ? b[j] : b[j + 2], 2);
                b[0] = (g & 1 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, g & 1 ? b[0] : b[1], 1);
            } else if (TM == 2) {
                const bool up = g & 2;
                b[0] = (up ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, up ? b[0] : b[1], 2);
                b[0] += __shfl_xor_sync(0xffffffffu, b[0], 1);
            } else b[0] += __shfl_xor_sync(0xffffffffu, b[0], 2), b[0] += __shfl_xor_sync(0xffffffffu, b[0], 1);
            if (out) M.y[(size_t) tt * M.ldy + rows(u, s)] = b[0] * K[s];
        }
        if (u1 == u) return;
        u = u1;
    }
}
// the T sums of squares of a block's 256 threads, in block_sum's order; k[t] = 1 / rms. After it everybody may read k
template <int TM> __device__ __forceinline__ void rms_of(float (&ss)[TM], float (*red)[8], float* k, int n) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < TM; ++t) ss[t] = warp_sum(ss[t]);
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < TM; ++t) red[t][wp] = ss[t];
    __syncthreads();
    if (wp < TM) {
        const float s = warp_sum(lane < 8 ? red[wp][lane] : 0.f);
        if (lane == 0) k[wp] = rsqrtf(s / n + EPS);
    }
    __syncthreads();
}
template <int TM> __global__ void __launch_bounds__(256) k_att1(const Att1 A, int T) {
    STAMP0(1);
    __shared__ __align__(16) Xs xs[2][TM];
    __shared__ __align__(16) float xf[TM][QLR];
    __shared__ float red[TM][8], kk[TM];
    const int b = blockIdx.x, th = threadIdx.x, B = A.B;
    if (b >= B) {   // a K/V row [rms(c) w (512) | k_pe roped (64)] into the cache; the indexer's key / rms * w
        const int t = (b - B) % T, what = (b - B) / T;
        const float* r = what == 0 ? A.kvr + (size_t) t * KROW : A.ikr + (size_t) t * IXD;
        float v[3], ss[1] = {0.f}, w[2];
        const int at[3] = {what == 0 ? th : min(th, IXD - 1), what == 0 ? th + 256 : 0, what == 0 ? KVL + min(th, ROT - 1) : 0};
#pragma unroll
        for (int j = 0; j < 2; ++j) w[j] = what == 0 ? __ldg(A.kw + th + 256 * j) : __ldg(A.ikw + min(th, IXD - 1));
#pragma unroll 1
        for (unsigned z = 0;; ++z) {
#pragma unroll
            for (int j = 0; j < 3; ++j) v[j] = ask(r + at[j]);
            if (all_here(come(v[0]) && come(v[1]) && come(v[2])) || stuck(z, 2)) break;
        }
        if (what == 0) ss[0] = fmaf(v[1], v[1], v[0] * v[0]);
        else if (th < IXD) ss[0] = v[0] * v[0];
        rms_of<1>(ss, red, kk, what == 0 ? KVL : IXD);
        if (what) {
            if (th < IXD) A.ik[(size_t) t * IXD + th] = v[0] * (kk[0] * w[0]);
            return;
        }
        __half* o = A.cache + (size_t) (A.ring ? A.pos[t] % A.ring : A.pos[t]) * KROW;
        o[th] = __float2half(v[0] * kk[0] * w[0]), o[th + 256] = __float2half(v[1] * kk[0] * w[1]);
        if (th < ROT) xf[0][th] = v[2];
        __syncthreads();
        if (th < ROT / 2) {
            float x = xf[0][2 * th], y = xf[0][2 * th + 1];
            rope_by(x, y, A.rope[t * (ROT / 2) + th]);
            o[KVL + 2 * th] = __float2half(x), o[KVL + 2 * th + 1] = __float2half(y);
        }
        return;
    }
    clr_run(A.clr, b, B);
    // the units of 32 rows are counted through all the matrices: unit k is block k % B's
    auto first = [&](int k0) { const int d = (b - k0) % B; return d < 0 ? d + B : d; };
    int k0 = 0;
#pragma unroll 1
    for (int j = 0; j < A.nl; ++j) {
        const MvD M = A.l[j];
        run_rows<false, false, 4, TM, 256>(M, first(k0), B, A.end[j] - k0, T, xs[0]);
        k0 = A.end[j];
    }
    Two<true, TM> qb;
    const int uq = first(k0);
    qb.load(A.qb, min(uq, (A.qb.rows >> 5) - 1));   // on their way while the latents come together
    {   // the latents / their rms * w, for this block alone
        float v[TM][4], q[4], ss[TM];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = __ldg(A.qw + th + 256 * j);
#pragma unroll 1
        for (unsigned z = 0;; ++z) {
            bool ok = true;
#pragma unroll
            for (int t = 0; t < TM; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) v[t][j] = ask(A.qr + (size_t) (t < T ? t : 0) * QLR + th + 256 * j);
#pragma unroll
            for (int t = 0; t < TM; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) ok = ok && come(v[t][j]);
            if (all_here(ok) || stuck(z, 3)) break;
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) ss[t] = fmaf(v[t][3], v[t][3], fmaf(v[t][2], v[t][2], fmaf(v[t][1], v[t][1], v[t][0] * v[t][0])));
        rms_of<TM>(ss, red, kk, QLR);
#pragma unroll
        for (int t = 0; t < TM; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) xf[t][th + 256 * j] = v[t][j] * (kk[t] * q[j]);
    }
    qb.run(A.qb, uq, B, T, (const float4*) xf, xs);
    k0 += A.qb.rows >> 5;
    if (A.iqb.rows) {
        Two<false, TM> iq;
        const int u = first(k0);
        if (u < A.iqb.rows >> 5) iq.load(A.iqb, u), iq.run(A.iqb, u, B, T, (const float4*) xf, xs);
        k0 += A.iqb.rows >> 5;
    }
    run_kb<TM>(A.kb, first(k0), B, T, xs[0]);
}
// ------------------------------------------------------------------ the gate, beside the others: grid B x NT
template <int TM, int NT> __global__ void __launch_bounds__(NT) k_gate(const MvD M, int T) {
    STAMP0(18);
    __shared__ __align__(16) Xs xs[TM];
    run_rows<true, false, 4, TM, NT>(M, blockIdx.x, gridDim.x, (M.rows + NT / 8 - 1) / (NT / 8), T, xs);
}
// ------------------------------------------------------------------ the last launch: v_b (rows of 512 columns, a head's 256 rows read its own sums), times sigmoid(gate) when that has
// come, -> o over them as they come. Blocks b < B take v_b's units; o's units of 32 rows are shared by all the grid's blocks
struct Att3 {
    MvD vb, o;   // vb.gate: NONE until k_gate has stored it; o.x = vb.y: NONE at rest
    int B;
    Clr clr;
};
template <int TM> __global__ void __launch_bounds__(256) k_att3(const Att3 A, int T) {
    STAMP0(3);
    __shared__ __align__(16) Xs xs[TM];
    constexpr int RPW = 4, WB = 8, XQ = (TM + 1) / 2;
    typedef Sums<RPW, TM> S;
    const int b = blockIdx.x, th = threadIdx.x, lane = th & 31, wp = th >> 5, id = lane / S::D, rr = min(id / TM, RPW - 1), tt = id % TM, nu = A.vb.rows >> 5;
    if (b < A.B) {
        clr_run(A.clr, b, A.B);
        const MvD M = A.vb;
        const uint32_t* const W = (const uint32_t*) M.w;
        const bool out = lane % S::D == 0 && id < S::Q && tt < T;
        Rows<false, RPW> n;
        float4 f[XQ];
        float rk, gv;
        auto gload = [&](int r) { gv = ask(M.gate + (size_t) (out ? tt : 0) * M.ldy + r + (out ? rr : 0)); };
        auto load = [&](int v, int r) {
#pragma unroll
            for (int z = 0; z < XQ; ++z) {
                const int e = th + 256 * z, q = e < TM * 128 ? e : 0;
                f[z] = __ldg((const float4*) (M.x + (size_t) (q >> 7) * M.ldx + (size_t) (v >> 3) * M.xg) + (q & 127));
            }
            gload(r), rk = __ldg(M.rs + r + rr);
            n.load(W + (size_t) r * 192, 192, lane);
        };
        int u = b;
        if (u < nu) {
            int r0 = (u * WB + wp) * RPW;
            load(u, r0);
#pragma unroll 1
            for (;;) {
#pragma unroll 1
                for (unsigned w = 0; !all_here(come(gv)); ++w) {
                    if (stuck(w, 4)) break;
                    gload(r0);
                }
                __syncthreads();
#pragma unroll
                for (int z = 0; z < XQ; ++z) {
                    const int e = th + 256 * z, t = e >> 7;
                    if (t < TM) put_quad(xs, t, e & 127, t < T ? f[z] : make_float4(0.f, 0.f, 0.f, 0.f), false, 1.f);
                }
                __syncthreads();
                uint32_t v[RPW][8];
                n.open(v);
                const float rk0 = rk, g0 = gv;
                const int u1 = u + A.B < nu ? u + A.B : u, r1 = (u1 * WB + wp) * RPW;
                load(u1, r1);
                __half2 a[RPW][TM];
                S s;
                zero(a), s.clear();
                dots(v, xs, lane, a), s.fold(a);
                const float o = sums_to_lanes<S::P>(s.s) * rk0 * sigm(g0);
                if (out) M.y[(size_t) tt * M.ldy + r0 + rr] = o;
                if (u1 == u) break;
                u = u1, r0 = r1;
            }
        }
        __syncthreads();
    }
    run_rows<true, true, RPW, TM, 256>(A.o, b, gridDim.x, A.o.rows >> 5, T, xs);
}
