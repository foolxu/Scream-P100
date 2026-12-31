// m5n_chain.cuh (30 Dec 2026): steps of a window that follow each other, joined in one launch, the same bits.
// Between two launches of a graph the card does nothing for 3.6 to 5.3 us (the first one's last rows, the start, the input staged, the way of the first weights from the memory), and a block of
// a verify window has 8 to 13 of them. Inside one launch of a block an SM the next step's weights are asked for while the step before still runs, and a value says for itself that it has come: its
// word holds X4_NONE until then (bench/mb_handover.cu: 1.0 to 2.3 us from one step to the next). The idea is Junk GPU Lab's (404 Engine, https://github.com/junkgpulab/404-engine, MIT).
//   k_gdp_go   a GDP block's recurrence (k_gdp_step), its outputs' norm and its output product (k_gwo_n)
// Rules: whoever reads a word of a hand-over asks past the L1 (volatile); a buffer of words is set back to X4_NONE by the launch after the next hand-over, when nobody can still be reading it, so the
// buffers go round (two of them, and an even number of launches a window). ALL BLOCKS OF A LAUNCH WAIT FOR EACH OTHER: none may wait for another card's kernel unless nothing else that waits for a card
// can hold an SM meanwhile.
#pragma once
#include "m5n_fast.cuh"

namespace m5n {
__device__ __forceinline__ bool come(float v) { return __float_as_uint(v) != X4_NONE; }
constexpr unsigned long long CH_WAIT = 30000000000ull;   // (clocks: a block is missing)

template <int K>
__device__ __forceinline__ void warp_sums(float (&s)[K]) {   // warp_sum of K values side by side
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
        for (int k = 0; k < K; ++k) s[k] += __shfl_xor_sync(0xffffffffu, s[k], d);
}
// The rest of warp_sum's tree (distances D .. 1) for K values with a fraction of the shuffles: at a step a pair of values shares one, half of the lanes goes on with the first, the other half with
// the second. The same additions, so the same bits. Behind it lane l holds value pack_id<D>(l) in s[0]; where that is not below K: nothing
template <int D, int K>
__device__ __forceinline__ void pack_sums(float (&s)[K]) {
    if constexpr (D > 0) {
        const bool up = threadIdx.x & D;
        float o[(K + 1) / 2];
#pragma unroll
        for (int k = 0; k < K; k += 2) {
            if (k + 1 < K) o[k / 2] = (up ? s[k + 1] : s[k]) + __shfl_xor_sync(0xffffffffu, up ? s[k] : s[k + 1], D);
            else o[k / 2] = s[k] + __shfl_xor_sync(0xffffffffu, s[k], D);
        }
        pack_sums<D / 2>(o);
        s[0] = o[0];
    }
}
template <int D>
__device__ __forceinline__ int pack_id(int lane) { int v = 0;
#pragma unroll
    for (int d = D, b = 1; d; d >>= 1, b <<= 1) v |= lane & d ? b : 0;
    return v; }

// RP pairs of rows of a Q8_0 matrix whose rows are F rounds of 512 columns and half a round (768: F = 1) in a warp's registers from the start, and their dots with T tokens: mvTp_body's sums.
// There lanes 16 .. 31 had nothing to do in a row's last round; here they take the pair's second row's (its lanes 0 .. 15 hand them their sums so far). Plain loads: a barrier holds them where they stand
template <int RP, int C>
struct RowsHalf {
    static constexpr int F = C / 512, NC16 = C / 16, NB = C / 32;
    static_assert(C % 512 == 256, "RowsHalf: half a round is left over");
    uint4 q[F][2 * RP], qh[RP];
    unsigned short d[F][2 * RP], dh[RP];
    __device__ __forceinline__ void ask(const int8_t* Q, const uint16_t* S, int row, bool on) {   // rows row .. row + 2 RP - 1
        const int lane = threadIdx.x & 31, l = lane & 15, hi = lane >> 4;
        const uint4 z = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        const uint4* const pw = (const uint4*) (Q + (size_t) row * C);
        const unsigned short* const ps = (const unsigned short*) S + (size_t) row * NB;
#pragma unroll
        for (int k = 0; k < F; ++k)
#pragma unroll
            for (int r = 0; r < 2 * RP; ++r) q[k][r] = on ? pw[r * NC16 + 32 * k + lane] : z;
#pragma unroll
        for (int p = 0; p < RP; ++p) qh[p] = on ? pw[(2 * p + hi) * NC16 + 32 * F + l] : z;
#pragma unroll
        for (int k = 0; k < F; ++k)
#pragma unroll
            for (int r = 0; r < 2 * RP; ++r) d[k][r] = on ? ps[r * NB + 16 * k + (lane >> 1)] : (unsigned short) 0;
#pragma unroll
        for (int p = 0; p < RP; ++p) dh[p] = on ? ps[(2 * p + hi) * NB + 16 * F + (l >> 1)] : (unsigned short) 0;
    }
    // y[t * ldy + row + r]
    template <int T>
    __device__ __forceinline__ void dots(const float4 (&xs4)[T][4][NC16], float* y, int ldy, int row, bool on) const {
        const int lane = threadIdx.x & 31, l = lane & 15;
        const bool hi = lane & 16;
        float s[2 * RP][T], c[RP * T];
#pragma unroll
        for (int r = 0; r < 2 * RP; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) s[r][t] = 0.f;
        const auto term = [&](const uint4& u, int i, float e, float f, const float4 (&xx)[T], float* a, int step) {
            const uint32_t w = (i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w) ^ 0x80808080u;
            const float w0 = q8w(w, 0, e, f), w1 = q8w(w, 1, e, f), w2 = q8w(w, 2, e, f), w3 = q8w(w, 3, e, f);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = a[t * step];
                v = fmaf(w0, xx[t].x, v), v = fmaf(w1, xx[t].y, v), v = fmaf(w2, xx[t].z, v), v = fmaf(w3, xx[t].w, v);
                a[t * step] = v;
            }
        };
#pragma unroll
        for (int k = 0; k < F; ++k) {
            float e[2 * RP], f[2 * RP];
#pragma unroll
            for (int r = 0; r < 2 * RP; ++r) { const float v = __half2float(__ushort_as_half(d[k][r])); e[r] = v * 0.00390625f, f[r] = v * -32896.f; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 xx[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xx[t] = xs4[t][i][32 * k + lane];
#pragma unroll
                for (int r = 0; r < 2 * RP; ++r) term(q[k][r], i, e[r], f[r], xx, &s[r][0], 1);
            }
        }
#pragma unroll
        for (int p = 0; p < RP; ++p)
#pragma unroll
            for (int t = 0; t < T; ++t) { const float o = __shfl_xor_sync(0xffffffffu, s[2 * p + 1][t], 16); c[p * T + t] = hi ? o : s[2 * p][t]; }
        float e[RP], f[RP];
#pragma unroll
        for (int p = 0; p < RP; ++p) { const float v = __half2float(__ushort_as_half(dh[p])); e[p] = v * 0.00390625f, f[p] = v * -32896.f; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 xx[T];
#pragma unroll
            for (int t = 0; t < T; ++t) xx[t] = xs4[t][i][32 * F + l];
#pragma unroll
            for (int p = 0; p < RP; ++p) term(qh[p], i, e[p], f[p], xx, &c[p * T], 1);
        }
        // warp_sum's first step: lanes 0 .. 15 for the pair's first row, 16 .. 31 (whose lanes 16 .. 31 they are) for its second
#pragma unroll
        for (int p = 0; p < RP; ++p)
#pragma unroll
            for (int t = 0; t < T; ++t) { const float o = __shfl_xor_sync(0xffffffffu, s[2 * p][t], 16); c[p * T + t] += hi ? s[2 * p + 1][t] : o; }
        pack_sums<8>(c);
        const int id = pack_id<8>(lane);
        if (on && id < RP * T) y[(size_t) (id % T) * ldy + row + 2 * (id / T) + (lane >> 4)] = c[0];
    }
};

// ------------------------------------------------------------------ k_gdp_step and k_gwo_n in one launch. 56 blocks of 16 warps. Blocks 0 .. 47 hold a quarter of a head each (k_gdp_step's block):
// warps 0 and 1 the delta steps, 2 - 4 k's rows, 5 q's, 6 and half of 7 this quarter's v's, the other half of 7 decay and betas. Warps 2 .. 15 of every block hold four rows of the output
// matrix each (all 3,072 of them), asked for behind the first barrier: the recurrence's few loads go out first (an SM has one queue to the memory, and behind the rows they came 9 us later); so do
// the window's saved conv states, in the time the others wait for the outputs.
// go: the outputs' words (goc: the buffer of the launch before, set back here). The conv state moves on when every output has come: then every block has long read the old one.
// A pass over a row's 32 values makes the last step's update and the next step's dot: the dot's sums wait for each other anyway (four passes a token instead of eight)
constexpr int GO_NB = 56, GO_NW = 16, GO_R = 4;
static_assert(GO_NB * (GO_NW - 2) * GO_R >= N, "k_gdp_go: every row of the output matrix needs a warp");
__device__ __forceinline__ void kq_load(float (&k)[32], const float4* p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float4 u = p[i]; k[4 * i] = u.x, k[4 * i + 1] = u.y, k[4 * i + 2] = u.z, k[4 * i + 3] = u.w; }
}
__device__ __forceinline__ float row4(float s) { s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2); return s; }   // dot32_4's last two sums
// T tokens' decay and delta steps on a lane's 32 columns of row jb (gdp's quarter); out(t, v): the read-out; save(t): the state after token t
template <int T, class O, class V>
__device__ __forceinline__ void gdp_passes(float (&r)[32], const float4 (&kq)[T][GR + 1][GK / 4], const float (&vv)[T][GR][GV / 4], const float (&gb)[T][GR + 1], int jb, int part, O out, V save) {
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        float a[32], b[32];
        kq_load(a, &kq[t][0][part * 8]);
        const float dec = gb[t][GR];
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] *= dec, s = fmaf(r[i], a[i], s);
#pragma unroll
        for (int p = 1; p <= GR; ++p) {
            float (&k0)[32] = p & 1 ? a : b;
            float (&k1)[32] = p & 1 ? b : a;
            kq_load(k1, &kq[t][p][part * 8]);
            const float v = vv[t][p - 1][jb], g = gb[t][p - 1], d = (v - row4(s)) * g;
            s = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = fmaf(k0[i], d, r[i]), s = fmaf(r[i], k1[i], s);
        }
        out(t, row4(s) * rsqrtf((float) GK));
        save(t);
    }
}
template <int T>
__global__ void __launch_bounds__(GO_NW * 32) k_gdp_go(float* S, const float* gy, const float* w, float* cst, const float* dtb, const float* A, float* go, float* goc, float* csave, float* ssave,
                                                       const int8_t* Q, const uint16_t* Qs, const float* nw, float eps, float* __restrict__ y, int ldy) {
    __shared__ float4 kq[T][GR + 1][GK / 4], xs4[T][4][GZ_C / 16];
    __shared__ float vv[T][GR][GV / 4], gb[T][GR + 1];
    constexpr int NU = (T * GHC + GO_NW - 3) / (GO_NW - 2);   // heads of tokens a warp makes the output product's x of
    const int th = threadIdx.x, lane = th & 31, wp = th >> 5, bl = blockIdx.x, h = bl >> 2, b = bl & 3, cw = wp - 2;
    const bool has = bl < 4 * GHC;
    const int jb = th >> 2, part = th & 3;   // (warps 0, 1)
    const size_t at = ((size_t) h * GV + b * (GV / 4) + jb) * GK + part * 32;
    if (wp < 2) {
        if (has) {
            float r[32];
            {
                const float4* const p = keep((const float4*) (S + at));
                float4 v[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = p[i];
#pragma unroll
                for (int i = 0; i < 8; ++i) r[4 * i] = v[i].x, r[4 * i + 1] = v[i].y, r[4 * i + 2] = v[i].z, r[4 * i + 3] = v[i].w;
            }
            __syncthreads();
            __syncthreads();
            gdp_passes<T>(r, kq, vv, gb, jb, part, [&](int t, float v) { if (part == 0) ((volatile float*) go)[(size_t) t * GZ_C + h * GV + b * (GV / 4) + jb] = v; },
                          [&](int t) { store32_4((t + 1 < T ? ssave + (size_t) t * GHC * GV * GK : S) + at, r); });
        } else {
            __syncthreads();
            __syncthreads();
        }
        __syncthreads();
        __syncthreads();
        return;
    }
    // the conv: four channels a lane of warps 2 - 5, one of a v lane
    const int vi = th - 192, bu = vi - GR * GV / 4;   // (warp 7's upper half: decay and betas)
    const bool four = has && wp < 6, conv = four || (has && vi >= 0 && vi < GR * GV / 4), wr = conv && (!four || cw == b), beta = has && wp == 7 && bu >= 0 && bu < T * (GR + 1);
    const int base = cw < 3 ? GQ_C + (cw * GHC + h) * GK + lane : cw == 3 ? h * GK + lane : GQ_C + GKK_C + ((vi >> 4) * GHC + h) * GV + b * (GV / 4) + (vi & 15);
    float seq[4][3 + T];   // a channel's state and its new values
    float4 wc[4];
    float ba = 0.f, bd = 0.f, bA = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i == 0 ? conv : four) {
            const int ch = base + 32 * i;
            wc[i] = *(const float4*) (w + 4 * ch);
            seq[i][0] = cst[3 * ch], seq[i][1] = cst[3 * ch + 1], seq[i][2] = cst[3 * ch + 2];
#pragma unroll
            for (int t = 0; t < T; ++t) seq[i][3 + t] = gy[(size_t) t * GROWS_C + ch];
        }
    if (beta) ba = gy[(size_t) (bu / (GR + 1)) * GROWS_C + GCH_C + GZ_C + (bu % (GR + 1)) * GHC + h], bd = dtb[h], bA = A[h];
    __syncthreads();   // (the loads above are in the queue)
    // the output matrix's rows: they are on their way while the recurrence runs
    RowsHalf<GO_R / 2, GZ_C> R;
    const int g = cw * GO_NB + bl;
    const bool rows = g < N / GO_R;
    if (wp >= 8 || !has) R.ask(Q, Qs, rows ? g * GO_R : 0, rows);
    if (has && wp < 8) {
        float a[4 * T], v[4 * T], ss[T];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float u = seq[i][t] * wc[i].x;
                u = fmaf(seq[i][t + 1], wc[i].y, u);
                u = fmaf(seq[i][t + 2], wc[i].z, u);
                u = fmaf(seq[i][t + 3], wc[i].w, u);
                a[i * T + t] = (i == 0 ? conv : four) ? u : 1.f;
            }
        silu_all<4 * T>(a, v, (float*) xs4 + cw * 4 * T * 32);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            ss[t] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss[t] = fmaf(v[i * T + t], v[i * T + t], ss[t]);
        }
        warp_sums(ss);
        if (four) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float sc = inv_norm(ss[t]);
#pragma unroll
                for (int i = 0; i < 4; ++i) ((float*) kq[t][cw])[lane + 32 * i] = v[i * T + t] * sc;
            }
        } else if (conv) {
#pragma unroll
            for (int t = 0; t < T; ++t) vv[t][vi >> 4][vi & 15] = v[t];
        }
        if (beta) gb[bu / (GR + 1)][bu % (GR + 1)] = bu % (GR + 1) < GR ? sigm(ba) : expf(softplus(ba + bd) * bA);
    }
    __syncthreads();
    if (wr)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (i == 0 || four)
#pragma unroll
                for (int t = 0; t + 1 < T; ++t) {
                    float* const sv = csave + (size_t) t * GCH_C * 3 + 3 * (base + 32 * i);
                    sv[0] = seq[i][t + 1], sv[1] = seq[i][t + 2], sv[2] = seq[i][t + 3];
                }
    if (wp < 8 && has) R.ask(Q, Qs, rows ? g * GO_R : 0, rows);
    if (g * 32 + lane < TWMAX * GZ_C) ((volatile unsigned*) goc)[g * 32 + lane] = X4_NONE;
    // x of the output product: a warp a head of a token (k_gwo_n); the gates and the norm's weights wait for the outputs
    float z[2 * NU], gt[2 * NU], nn[2 * NU], o[2 * NU], sc[NU];
#pragma unroll
    for (int j = 0; j < NU; ++j) {
        const int u = cw + j * (GO_NW - 2), t = u / GHC, i0 = (u % GHC) * GV + lane;
        const bool on = u < T * GHC;
        const float* const p = gy + (size_t) t * GROWS_C + GCH_C + i0;
        z[2 * j] = on ? p[0] : 1.f, z[2 * j + 1] = on ? p[32] : 1.f, nn[2 * j] = on ? nw[i0] : 0.f, nn[2 * j + 1] = on ? nw[i0 + 32] : 0.f;
    }
    {
        bool odd = false;
#pragma unroll
        for (int j = 0; j < 2 * NU; ++j) gt[j] = silu_q(z[j]), odd |= silu_odd(z[j]);
        if (__any_sync(0xffffffffu, odd))
#pragma unroll
            for (int j = 0; j < 2 * NU; ++j) gt[j] = silu(z[j]);
    }
    __syncthreads();   // (this block's own steps are done: until then nobody asks)
    const long long tw = clock64();
    for (;;) {
        bool in = true;
#pragma unroll
        for (int j = 0; j < NU; ++j) {
            const int u = cw + j * (GO_NW - 2);
            const volatile float* const p = go + (size_t) (u / GHC) * GZ_C + (u % GHC) * GV + lane;
            const bool on = u < T * GHC;
            o[2 * j] = on ? p[0] : 0.f, o[2 * j + 1] = on ? p[32] : 0.f;
        }
#pragma unroll
        for (int j = 0; j < 2 * NU; ++j) in = in && come(o[j]);
        if (__all_sync(0xffffffffu, in)) break;
        if (clock64() - tw > 30000000000LL) __trap();   // (25 s: it will never come)
    }
#pragma unroll
    for (int j = 0; j < NU; ++j) {
        o[2 * j] *= gt[2 * j], o[2 * j + 1] *= gt[2 * j + 1];
        sc[j] = fmaf(o[2 * j + 1], o[2 * j + 1], o[2 * j] * o[2 * j]);
    }
    warp_sums(sc);
#pragma unroll
    for (int j = 0; j < NU; ++j) {
        const int u = cw + j * (GO_NW - 2), t = u / GHC, i0 = (u % GHC) * GV + lane;
        const float r = rsqrtf(sc[j] / GV + eps);
        const auto put = [&](int i, float v) { ((float*) &xs4[t][(i >> 2) & 3][i >> 4])[i & 3] = v; };
        if (u < T * GHC) put(i0, o[2 * j] * r * nn[2 * j]), put(i0 + 32, o[2 * j + 1] * r * nn[2 * j + 1]);
    }
    __syncthreads();
    if (wr)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (i == 0 || four) { const int ch = base + 32 * i; cst[3 * ch] = seq[i][T], cst[3 * ch + 1] = seq[i][T + 1], cst[3 * ch + 2] = seq[i][T + 2]; }
    if (rows) R.template dots<T>(xs4, y, ldy, g * GO_R, true);
}
// a buffer of words back to X4_NONE (behind an odd number of launches that hand over by them)
__global__ void k_words_none(unsigned* p, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = X4_NONE; }
}  // namespace m5n
