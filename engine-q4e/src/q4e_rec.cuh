// q4e_rec.cuh (28 Dec 2026, 404 Engine; Q4E_ON=rec): the recurrence and its output matrix in one launch, windows of 1 to 5 rows: k_w_gdn_out's sums, words and bits, made anew around its time line
//   - THE STATE IS DOUBLE: a launch reads S_ and writes Sn, the next one the other way round. S_ stays what the log behind it starts from (k_gdn_replay's snap); nothing is copied, 1 MB less goes to memory.
//     29 Dec 2026: which way round is psnap[1], a word the host writes with the window's inputs (1: read Sn, write S_), so that one window graph does for both
//   - 32 blocks have half a head each (64 columns; 32 KB in four warps) and 30 rows of the matrix, 24 blocks 45 or 46 rows: so each SM takes in about 100 KB, and all rows lie in registers when x comes.
//     A row warp has two loads of 512 bytes under way: more would only stand in the queue in front of the walk's and x's words.
//   - A column's sums go through its 128 rows one after another: 64 rows a warp, two turns a pass. A barrier takes 300 clocks (bench/mb_hand.cu), looking for the number in shared memory 140.
//   - A turn's code is 4 KB: the card fetches what the 8 KB next to an SM hold at an instruction a clock, everything else at one in 4 to 5 (bench/mb_ifetch.cu).
//   - x is taken by two warps, a token after the other, while the rows come and the walk goes on; the last token's x lies over the recurrence's arrays.
#pragma once
#include "q4e_mix5.cuh"
namespace q4e {
constexpr int RC_W = 12, RC_P = 5, RC_T = 5, RC_SR = 30;                           // warps; rows a warp; the largest window; rows of a block with a part of the state
constexpr int RC_FB = GO_BLOCKS - GS_BLOCKS, RC_FN = N - GS_BLOCKS * RC_SR, RC_RB = (RC_FN + RC_FB - 1) / RC_FB;   // the other blocks, their rows together, those of one at most
constexpr int RC_CP = 7, RC_OW = RC_T * N * RC_CP;                                 // o in copies, one for each 8 blocks: words that all 56 ask for again and again come 2 - 3 us late (E38); a buffer's words
constexpr int RC_KP = N + N / 8;                                                   // a token's x in shared memory, with room between
static_assert(GO_BLOCKS == 56 && GS_BLOCKS == 32 && RC_RB <= 10 * RC_P && RC_SR == 6 * RC_P, "k_w_rec: the blocks' rows");
#ifndef RC_WAIT   // clocks before the blocks without a part of the state ask for rows
#define RC_WAIT 1500
#endif
#ifndef RC_S0     // of the first half's 64 rows of the state those asked for before the convolution
#define RC_S0 32
#endif
#ifndef RC_PACE
#define RC_PACE 2
#endif
template <int TT>
struct RecSh {                                // (where the last token's x goes: that comes when all heads are through)
    float cv[TT][320];                        // [token][q | k | v, half]
    __align__(16) float2 on[2][32], back[2][32];   // k . S and q . S behind the first 64 rows, for the warp with the others; from there what the token changes the state by
    float gs[TT + 1], bt[TT + 1];             // the gates
};
static_assert(sizeof(RecSh<RC_T>) <= RC_KP * 4, "k_w_rec: the last token's x");
template <int TT> constexpr size_t REC_SM = (size_t) TT * RC_KP * 4;
// four numbers of shared memory at a (rc_at), at this place of the code and no other
__device__ __forceinline__ unsigned rc_at(const void* p) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (unsigned) a;
}
template <int OFF>
__device__ __forceinline__ float4 rc_s4(unsigned a) {
    float4 v;
    asm volatile("ld.volatile.shared.v4.f32 {%0, %1, %2, %3}, [%4 + %5];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a), "n"(OFF));
    return v;
}
// two numbers a thread that another warp puts to a: looks until all have come, and leaves the place empty
__device__ __forceinline__ float2 rc_take(unsigned a) {
    unsigned x, y, go;
#pragma unroll 1
    do {
        asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "r"(a));
        asm volatile("{\n\t.reg .pred p, q;\n\t.reg .u32 m;\n\tmax.u32 m, %1, %2;\n\tsetp.eq.u32 p, m, 0xFFFFFFFF;\n\tvote.any.pred q, p;\n\tselp.u32 %0, 1, 0, q;\n\t}" : "=r"(go) : "r"(x), "r"(y));
    } while (go);
    asm volatile("st.volatile.shared.v2.u32 [%0], {%1, %1};" :: "r"(a), "r"(XNONE) : "memory");
    return make_float2(__uint_as_float(x), __uint_as_float(y));
}
__device__ __forceinline__ void rc_give(unsigned a, float x, float y) { asm volatile("st.volatile.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
// waits until the four words at a are 1
__device__ __forceinline__ void rc_till(unsigned a) {
    unsigned x, y, z, w, go;
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a));
        asm volatile("{\n\t.reg .pred p, q;\n\t.reg .b32 m;\n\tand.b32 m, %1, %2;\n\tand.b32 m, m, %3;\n\tand.b32 m, m, %4;\n\tsetp.eq.u32 p, m, 0;\n\tvote.any.pred q, p;\n\tselp.u32 %0, 1, 0, q;\n\t}" : "=r"(go) : "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
        if (!go) break;
        if (n == FLOW_TRIES) __trap();
    }
}
__device__ __forceinline__ void rc_set(unsigned* p) { asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(rc_at(p)), "r"(1) : "memory"); }
// four numbers a thread, looked for until all have come
template <int WAIT>
__device__ __forceinline__ void rc_look(const float* p, float (&v)[4]) {
    const unsigned a = rc_at(p);
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
        unsigned u[4];
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(u[0]) : "r"(a));
        asm volatile("ld.volatile.shared.u32 %0, [%1 + 128];" : "=r"(u[1]) : "r"(a));
        asm volatile("ld.volatile.shared.u32 %0, [%1 + 256];" : "=r"(u[2]) : "r"(a));
        asm volatile("ld.volatile.shared.u32 %0, [%1 + 384];" : "=r"(u[3]) : "r"(a));
        if (__all_sync(0xffffffffu, u[0] != XNONE && u[1] != XNONE && u[2] != XNONE && u[3] != XNONE)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(u[i]);
            return;
        }
        if (n == FLOW_TRIES) __trap();
        if constexpr (WAIT) m2_pause(WAIT);
    }
}
template <int TT>
struct RecConv {   // a channel's convolution over the window
    int4 wi;
    uint32_t x[TT + 3];   // three from before the window, then the window's
    __device__ __forceinline__ void ask(const float* cw, const float* cst, const float* qkvz, int ch) {
        wi = m2_ld4<0>(cw + 4 * ch);
        const float* const c = cst + 3 * ch;
        x[0] = m5_ld1<0>(c), x[1] = m5_ld1<4>(c), x[2] = m5_ld1<8>(c);
        m2_each<TT>([&](auto a) { constexpr int U = decltype(a)::value; x[3 + U] = m5_ld1<4 * 6176 * U>(qkvz + ch); });
    }
    __device__ __forceinline__ void make(float (&y)[TT]) const {
        const float4 wt = f4i(wi);
        float f[TT];
#pragma unroll
        for (int i = 0; i < TT; ++i) f[i] = fmaf(wt.w, __uint_as_float(x[i + 3]), fmaf(wt.z, __uint_as_float(x[i + 2]), fmaf(wt.x, __uint_as_float(x[i]), __fmul_rn(wt.y, __uint_as_float(x[i + 1])))));
        m5_silu(f, y);
    }
    __device__ __forceinline__ void log(float* csnap, int ch) const {   // the three behind every token but the last
#pragma unroll
        for (int i = 0; i < TT - 1; ++i) {
            float* const p = csnap + (size_t) i * 3 * 4096 + 3 * ch;
            p[0] = __uint_as_float(x[i + 1]), p[1] = __uint_as_float(x[i + 2]), p[2] = __uint_as_float(x[i + 3]);
        }
    }
    __device__ __forceinline__ void keep(float* cst, int ch) const {
        float* const p = cst + 3 * ch;
        p[0] = __uint_as_float(x[TT]), p[1] = __uint_as_float(x[TT + 1]), p[2] = __uint_as_float(x[TT + 2]);
    }
};
// the sums of up to 8 rows over the warp, the pairs warp_sum makes: row r's at the lane with r's lowest bit as 16, the next as 8 and 4. Rows from K on: nothing of use
template <int K, int TT>
__device__ __forceinline__ void rc_sums(const float (&a)[K][TT], int lane, float (&v)[TT]) {
    const bool b0 = lane & 16, b1 = lane & 8, b2 = lane & 4;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float z[4], y[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (2 * i >= K) z[i] = z[i - 1];
            else if (2 * i + 1 >= K) z[i] = a[2 * i][t] + __shfl_xor_sync(0xffffffffu, a[2 * i][t], 16);
            else z[i] = (b0 ? a[2 * i + 1][t] : a[2 * i][t]) + __shfl_xor_sync(0xffffffffu, b0 ? a[2 * i][t] : a[2 * i + 1][t], 16);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) y[i] = 4 * i + 2 >= K ? (i && 4 * i >= K ? y[0] : z[2 * i] + __shfl_xor_sync(0xffffffffu, z[2 * i], 8)) : (b1 ? z[2 * i + 1] : z[2 * i]) + __shfl_xor_sync(0xffffffffu, b1 ? z[2 * i] : z[2 * i + 1], 8);
        v[t] = K > 4 ? (b2 ? y[1] : y[0]) + __shfl_xor_sync(0xffffffffu, b2 ? y[0] : y[1], 4) : y[0] + __shfl_xor_sync(0xffffffffu, y[0], 4);
    }
#pragma unroll
    for (int l = 2; l; l >>= 1)
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t] += __shfl_xor_sync(0xffffffffu, v[t], l);
}

template <int TT, int DC = dc_of(TT)>
__global__ void __launch_bounds__(RC_W * 32, 1) k_w_rec(const float* qkvz, const float* cw, float* cst, float* csnap, float* S_, const float* dt_bias, const float* ssm_a, const float* nw, float* o, float eps,
                                                         float* Sn, const int* psnap, unsigned long long* xw, unsigned* xn, const int8_t* q, const __half* d, float* Y, int ldy, float* xout, unsigned* gb,
                                                         unsigned zero) {
    static_assert(TT >= 1 && TT <= RC_T, "k_w_rec: windows of 1 to 5 tokens");
    constexpr int LDQ = 6176, KP = RC_KP;
    extern __shared__ __align__(16) float xs[];
    __shared__ __align__(16) unsigned rdy[12], fre[4], xr[12], pre[4];   // norms and gates made, a word a warp; [0], [1]: the last o is out, [2]: the convolutions' state may be written over; x is there, a word a warp; [0]: all tokens but the last have their o
    __shared__ float ys[TT][RC_RB], qs[TT][64];                 // the rows' sums; q . S
    RecSh<TT>& sh = *(RecSh<TT>*) (xs + (TT - 1) * KP);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, bk = blockIdx.x;
    const bool head = bk < GS_BLOCKS;
    const int h = bk >> 1, hf = bk & 1, kh = h & 7, rg = w >> 1, wc = w & 1, jl = wc * 32 + lane;   // the head, its half, its key head; of the state's warps (0 - 3): the rows' half, the columns' quarter, the column
    const bool own = h < 8 && hf == 0;   // of the four blocks with this key head the one that writes its q and k convolution state
    const int ch = w >= 4 ? ((w - 4) >> 2) * 1024 + kh * 128 + ((w - 4) & 3) * 32 + lane : 2048 + h * 128 + hf * 64 + jl;   // a channel of q or k, of v a thread
    Q4E_ST(0);
    const uint32_t g0 = m5_ld1<0>(gb + bk);
    uint32_t sd = 0u;
    if (head) sd = m5_ld1<4>(psnap);
    if (w == 0) {
        if (lane < 12) rdy[lane] = lane == 2 || (lane >= 4 && lane < 4 + 2 * TT) ? 0u : 1u;
        if (lane < 12) xr[lane] = head && lane < 4 ? 1u : 0u;
        if (lane < 4) fre[lane] = lane == 3 ? 1u : 0u, pre[lane] = lane ? 1u : 0u;
    }
    uint32_t zi[2 * TT], n0 = 0u, n2 = 0u, ni = 0u;
    if (head && w == 4) ni = m5_ld1<0>(xn + bk);
    if (head && w == 5) {   // (what the block's o needs besides the walk's sums: before anything stands in the queues)
        const float* const zp = qkvz + 4096 + h * 128 + hf * 64 + lane;
        m2_each<2 * TT>([&](auto i) { constexpr int I = decltype(i)::value; zi[I] = m5_ld1<(I >> 1) * LDQ * 4 + (I & 1) * 128>(zp); });
        ni = m5_ld1<0>(xn + bk), n0 = m5_ld1<0>(nw + hf * 64 + lane), n2 = m5_ld1<128>(nw + hf * 64 + lane);
    }
    if (head) {
        RecConv<TT> c1;
        const bool cv = rg != 1;
        if (cv) c1.ask(cw, cst, qkvz, ch);
        const uint32_t si = m5_ld1<0>(psnap);
        float *const S0 = sd ? Sn : S_, *const S1 = sd ? S_ : Sn, *const lg0 = S0 + GS_NS;   // where the state is, where it goes; the log
        uint32_t al, be, db, sa;
        if (rg == 1) {   // the gates, a token a thread
            const float* const qt = qkvz + min(lane, TT - 1) * LDQ + 6144 + h;
            be = m5_ld1<0>(qt), al = m5_ld1<64>(qt), db = m5_ld1<0>(dt_bias + h), sa = m5_ld1<0>(ssm_a + h);
        }
        float S[64];
        const float* const sp = S0 + h * 128 * 128 + (rg & 1) * 64 * 128 + hf * 64 + jl;
        auto rows = [&](auto from, auto to) {
            m2_each<decltype(to)::value, decltype(from)::value>([&](auto m) { constexpr int M = decltype(m)::value; S[M] = __uint_as_float(m5_ld1<512 * M>(sp)); });
        };
        using C0 = std::integral_constant<int, 0>; using CS = std::integral_constant<int, RC_S0>; using CE = std::integral_constant<int, 64>;
        if (w < 4) {
            rc_give(rc_at(sh.on[wc] + lane) + (rg ? 0u : (unsigned) sizeof(sh.on)), __uint_as_float(rg ? XNONE : 0x80000000u), __uint_as_float(rg ? XNONE : 0u));   // (nothing has come; the first token begins with dl -0)
            if (rg == 0)
#pragma unroll
                for (int t = 0; t < TT; ++t) qs[t][jl] = __uint_as_float(XNONE);
        }
        float* const cm = &sh.cv[0][w >= 4 ? (w - 4) * 32 + lane : 256 + jl];
        if (cv)
#pragma unroll
            for (int t = 0; t < TT; ++t) cm[320 * t] = __uint_as_float(XNONE);
        if (rg == 0) rows(C0{}, CS{});
        __syncthreads();   // the places are empty
        const bool lg = TT > 1 && si;
        if (cv) {
            float y[TT];
            c1.make(y);
#pragma unroll
            for (int t = 0; t < TT; ++t) *(volatile float*) (cm + 320 * t) = y[t];
        }
        Q4E_ST(1);
        if (w < 4) {   // ---- the state: 64 rows of a column a thread
            float* const lp = lg0 + 16 + 8 * 128 + h * 128 + hf * 64 + jl;
            if (rg) {
                if (wc == 0) {
                    if (lane <= TT) {
                        const float a = __uint_as_float(al) + __uint_as_float(db), v = a > 20.f ? a : log1pf(__expf(a)), g = __expf(v * __uint_as_float(sa));
                        *(volatile float*) &sh.gs[lane] = lane < TT ? g : 1.f;
                        *(volatile float*) &sh.bt[lane] = sigm(__uint_as_float(be));
                        if (lane < TT - 1 && lg && hf == 0) lg0[lane * GS_LG + h] = g;
                    }
                    rc_set(rdy + 2);
                }
                rows(C0{}, CS{});
            }
            rows(CS{}, CE{});
            Q4E_ST(2);
            if (rg == 0) {   // (nobody else has these channels)
                if (lg) c1.log(csnap, ch);
                c1.keep(cst, ch);
            }
            rc_till(rc_at(rdy)), rc_till(rc_at(rdy + 4)), rc_till(rc_at(rdy + 8));
            Q4E_ST(12);
            // Pass p ends token p - 1 (its update of the state, then q . S) and begins token p (the decay, then k . S). The first 64 rows go ahead, the others behind them. The numbers k and q are asked for
            // two groups of four rows ahead, the update runs one ahead
            const unsigned in = rc_at((rg ? sh.on : sh.back)[wc] + lane), out = rc_at((rg ? sh.back : sh.on)[wc] + lane);
            float dl = -0.f;
#pragma unroll 1
            for (int p = 0;; ++p) {
                const int t0 = max(p - 1, 0), t1 = min(p, TT - 1);
                const unsigned k0 = rc_at(sh.cv[t0] + 128 + 64 * rg), k1 = rc_at(sh.cv[t1] + 128 + 64 * rg);   // (q lies 512 bytes ahead of k)
                const float g = sh.gs[p], bp = sh.bt[t1];
                float sq = 0.f, sk = 0.f, m[64];
                float4 a4[16], b4[16], c4[16];
                auto step = [&](auto ii) {
                    constexpr int I = decltype(ii)::value;
                    if constexpr (I < 16) a4[I] = rc_s4<16 * I>(k0);
                    if constexpr (I >= 1 && I <= 16) b4[I - 1] = rc_s4<16 * (I - 1) - 512>(k0), c4[I - 1] = rc_s4<16 * (I - 1)>(k1);
                    if constexpr (I >= 2 && I < 18) {
                        constexpr int i = I - 2;
                        const float a[4] = {a4[i].x, a4[i].y, a4[i].z, a4[i].w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) S[4 * i + j] = fmaf(a[j], dl, S[4 * i + j]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) m[4 * i + j] = __fmul_rn(S[4 * i + j], g);
                    }
                    if constexpr (I >= 3) {
                        constexpr int i = I - 3;
                        const float b[4] = {b4[i].x, b4[i].y, b4[i].z, b4[i].w}, c[4] = {c4[i].x, c4[i].y, c4[i].z, c4[i].w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) sq = fmaf(S[4 * i + j], b[j], sq), sk = fmaf(m[4 * i + j], c[j], sk), S[4 * i + j] = m[4 * i + j];
                    }
                };
                m2_each<2>(step);
                const float2 r = rc_take(in);
                const float vp = *(const volatile float*) &sh.cv[t1][256 + jl];   // (from the warp with the first rows, before its sums)
                if (rg) sk = r.x, sq = r.y;
                else dl = r.x;
                m2_each<19, 2>(step);
                if (rg == 0) rc_give(out, sk, sq);
                else {
                    if (p) *(volatile float*) &qs[p - 1][jl] = sq;
                    dl = __fmul_rn(__fadd_rn(vp, -sk), bp);
                    if (p < TT) rc_give(out, dl, 0.f);
                }
                if (p == 0) Q4E_ST(3);
                if (p == TT) break;
                if (rg && p < TT - 1 && lg) lp[p * GS_LG] = dl;
            }
            Q4E_ST(4);
            rc_till(rc_at(fre));   // 32 KB of stores would stand in front of the last o
            float* const sn = S1 + (sp - S0);
#pragma unroll
            for (int m = 0; m < 64; ++m) sn[128 * m] = S[m];
        } else {   // ---- the norms
#pragma unroll 1
            for (int e = w - 4; e < 2 * TT; e += 8) {   // vector e: token e / 2's q or k
                float* const a = sh.cv[e >> 1] + 128 * (e & 1) + lane;
                float v[4], s[4];
                rc_look<0>(a, v);
#pragma unroll
                for (int i = 0; i < 4; ++i) s[i] = __fmul_rn(v[i], v[i]);
#pragma unroll
                for (int j = 16; j; j >>= 1)
#pragma unroll
                    for (int i = 0; i < 4; ++i) s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, s[i], j));
                const float n = rsqrtf(__fadd_rn(__fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3])), eps));
                float* const p = lg0 + (e >> 1) * GS_LG + 16 + kh * 128 + lane;
                const bool l1 = own && (e & 1) && e < 2 * TT - 2 && lg;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] = __fmul_rn(v[i], n), *(volatile float*) &a[32 * i] = v[i];
                    if (l1) p[32 * i] = v[i];
                }
            }
            rc_set(rdy + w);
            if (own && lg) c1.log(csnap, ch);
            Q4E_ST(3);
        }
    } else {
        __syncthreads();
    }
    const int rw = w >= 6 ? w - 6 : 6 + w;   // the warps with rows in their order (4 and 5 have none, in the blocks with a part of the state 0 - 3 neither)
    const int fb = bk - GS_BLOCKS, rb = head ? bk * RC_SR : GS_BLOCKS * RC_SR + fb * RC_FN / RC_FB, nb = head ? RC_SR : (fb + 1) * RC_FN / RC_FB - fb * RC_FN / RC_FB, br = min(RC_P * rw, nb - RC_P);
    if (w == 4 || w == 5) {   // ---- 4: the block's o. 5: x, a token after the other; the last one's together
        const float* const ob = o + (g0 & 1u ? 0 : RC_OW) + (bk >> 3) * RC_T * N;
        const uint32_t n1 = ni + 1u;
        if (w == 4) {
            if (head)
#pragma unroll 1
                for (int t = 0; t < TT; ++t) {   // the squares of the block's two quarters, for the head's other block
                    unsigned u[2];
#pragma unroll 1
                    for (unsigned n = 0;; ++n) {
                        u[0] = *(const volatile unsigned*) &qs[t][lane], u[1] = *(const volatile unsigned*) &qs[t][32 + lane];
                        if (__all_sync(0xffffffffu, u[0] != XNONE && u[1] != XNONE)) break;
                        if (n == FLOW_TRIES) __trap();
                        m2_pause(40u);
                    }
                    float s[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float ov = __fmul_rn(__uint_as_float(u[i]), 0.08838834764831845f);
                        s[i] = __fmul_rn(ov, ov);
                    }
#pragma unroll
                    for (int j = 16; j; j >>= 1) s[0] = __fadd_rn(s[0], __shfl_xor_sync(0xffffffffu, s[0], j)), s[1] = __fadd_rn(s[1], __shfl_xor_sync(0xffffffffu, s[1], j));
                    if (lane < 2) *(volatile unsigned long long*) (xw + t * 64 + 4 * h + 2 * hf + lane) = ((unsigned long long) n1 << 32) | __float_as_uint(s[lane & 1]);
                    if (t == 0) Q4E_ST(13);
                    if (t == TT - 1) Q4E_ST(14);
                }
        } else if (head) {
            float zf[2 * TT], sa[2 * TT];
#pragma unroll
            for (int i = 0; i < 2 * TT; ++i) zf[i] = __uint_as_float(zi[i]);
            m5_sigm(zf, sa);
#pragma unroll 1
            for (int t = 0; t < TT; ++t) {
                const unsigned long long* const wd = xw + t * 64 + 4 * h;
                float P[4], Q[4];   // the head's four quarters; the last token's of head h + 8 too: its two blocks have then read the q and k convolution state this block writes below
                const bool two = own && t == TT - 1;
#pragma unroll 1
                for (unsigned n = 0;; ++n) {
                    bool here = gs_here(wd, n1, P);
                    if (two) here = gs_here(wd + 32, n1, Q) && here;
                    if (__all_sync(0xffffffffu, here)) break;
                    if (n == FLOW_TRIES) __trap();
                }
                if (t == 0) Q4E_ST(15);
                const float ov[2] = {__fmul_rn(*(const volatile float*) &qs[t][lane], 0.08838834764831845f), __fmul_rn(*(const volatile float*) &qs[t][32 + lane], 0.08838834764831845f)};
                const float ss = __fadd_rn(__fadd_rn(P[0], P[2]), __fadd_rn(P[1], P[3])), f = rsqrtf(ss / 128.f + eps);
                float* const op = o + (g0 & 1u ? 0 : RC_OW) + t * N + h * 128 + hf * 64 + lane;
                const float o0 = ov[0] * f * __uint_as_float(n0) * sa[0], o1 = ov[1] * f * __uint_as_float(n2) * sa[1];
#pragma unroll
                for (int c = 0; c < RC_CP; ++c) op[c * RC_T * N] = o0, op[c * RC_T * N + 32] = o1;
#pragma unroll
                for (int i = 0; i < 2 * TT - 2; ++i) sa[i] = sa[i + 2];   // (the next token's in front: no index into registers)
            }
            rc_set(fre), rc_set(fre + 1), rc_set(fre + 2);   // (the walk is over: the last token's x may lie over its arrays)
            Q4E_ST(5);
        }
        if (head && w == 5) rc_till(rc_at(fre));
        if (TT > 1) {   // the token before the last has come: a word of each piece of 64 columns; from here on the last one is looked for
            const unsigned* const f = (const unsigned*) (ob + (TT - 2) * N) + 64 * lane + 31;
#pragma unroll 1
            for (unsigned n = 0; !__all_sync(0xffffffffu, come(__ldcv(f))); ++n) {
                if (n == FLOW_TRIES) __trap();
                m2_pause(100u);
            }
            if (w == 4) rc_set(pre);
        }
        if (head) rc_till(rc_at(fre));
        {
            const int q1 = w - 4;
            const uint4* const p = (const uint4*) (ob + (TT - 1) * N) + 256 * q1 + lane;
            uint4 v[8];
#pragma unroll 1
            for (unsigned n = 0;; ++n) {
                m2_each<8>([&](auto i) { constexpr int I = decltype(i)::value; v[I] = m2_cv(p + 32 * I); });
                bool ok = true;
#pragma unroll
                for (int i = 0; i < 8; ++i) ok = ok && come(v[i]);
                if (__all_sync(0xffffffffu, ok)) break;
                if (n == FLOW_TRIES) __trap();
                m2_pause(100u);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) *(uint4*) (xs + (TT - 1) * KP + 144 * (8 * q1 + i) + 4 * (lane + (lane >> 3))) = v[i];
        }
        rc_set(xr + w);
        Q4E_ST(8);
    } else if (!(head && w < 4)) {   // ---- the rows
        int4 R[RC_P][4];
        uint32_t sc[RC_P];
        if (!head) m2_pause(RC_WAIT);
        {
            const uint32_t* const s = (const uint32_t*) d + (size_t) (rb + br) * (N >> 6) + lane;
            const int4* const p = (const int4*) q + (size_t) (rb + br) * (N / 16) + lane;
            m2_each<RC_P>([&](auto i) { constexpr int I = decltype(i)::value; sc[I] = m5_ld1<I * (N >> 6) * 4>(s); });
            m2_each<4 * RC_P>([&](auto n) {
                constexpr int M = decltype(n)::value, I = M % RC_P, J = M / RC_P, B = M - RC_PACE;
                const int4* a = p;
                if constexpr (B >= 0) a = m2_after(p, R[B % RC_P][B / RC_P].x, zero);
                R[I][J] = m2_ld4<512 * J + N * I>(a);
            });
        }
        Q4E_ST(6);
        if constexpr (TT > 1) {   // the other tokens' x: piece n is token n / 16's columns 128 (n % 16) ..
            constexpr int NP = 16 * (TT - 1), K = (NP + 5) / 6;
            const float* const ob = o + (g0 & 1u ? 0 : RC_OW) + (bk >> 3) * RC_T * N;
            auto at = [&](int k) { const int n = min(rw + (head ? 6 : 10) * k, NP - 1); return n; };
            uint4 v[K];
            rc_till(rc_at(pre));
#pragma unroll 1
            for (unsigned n = 0;; ++n) {
#pragma unroll
                for (int k = 0; k < K; ++k) v[k] = m2_cv((const uint4*) (ob + (at(k) >> 4) * N) + 32 * (at(k) & 15) + lane);
                bool ok = true;
#pragma unroll
                for (int k = 0; k < K; ++k) ok = ok && come(v[k]);
                if (__all_sync(0xffffffffu, ok)) break;
                if (n == FLOW_TRIES) __trap();
                m2_pause(200u);
            }
#pragma unroll
            for (int k = 0; k < K; ++k) *(uint4*) (xs + (at(k) >> 4) * KP + 144 * (at(k) & 15) + 4 * (lane + (lane >> 3))) = v[k];
        }
        rc_set(xr + w);
        Q4E_ST(7);
        rc_till(rc_at(xr)), rc_till(rc_at(xr + 4)), rc_till(rc_at(xr + 8));
        Q4E_ST(9);
        const float* const xb = xs + 16 * lane + 4 * (lane >> 1);
        float a[RC_P][TT], v[TT];
#pragma unroll
        for (int i = 0; i < RC_P; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {   // (a loop: 4 KB instead of 15; the next quarter's words move to the front)
            const uint32_t f0 = m5_here(R[0][0].x | R[1][0].x | R[2][0].x | R[3][0].x | R[4][0].x | (int) (sc[0] | sc[1] | sc[2] | sc[3] | sc[4]), zero);
            const float* const xj = xb + (int) f0;
            float acc[RC_P][TT];
#pragma unroll
            for (int i = 0; i < RC_P; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 fl[RC_P];
#pragma unroll
                for (int i = 0; i < RC_P; ++i) {
                    const int4 c = R[i][0];
                    fl[i] = s8x4d<DC>((uint32_t) (k == 0 ? c.x : k == 1 ? c.y : k == 2 ? c.z : c.w));
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 x4 = *(const float4*) (xj + 576 * j + t * KP + 4 * k);
#pragma unroll
                    for (int i = 0; i < RC_P; ++i) fma4(acc[i][t], fl[i], x4);
                }
            }
#pragma unroll
            for (int i = 0; i < RC_P; ++i) {
                const float sf = h2f(__shfl_sync(0xffffffffu, sc[i], 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf, acc[i][t], a[i][t]);
            }
#pragma unroll
            for (int i = 0; i < RC_P; ++i) R[i][0] = R[i][1], R[i][1] = R[i][2], R[i][2] = R[i][3];
        }
        rc_sums<RC_P, TT>(a, lane, v);
        const int r1 = (lane >> 4) + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1) * 4;
        if ((lane & 3) == 0 && r1 < RC_P)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = 0.f + v[t];
                Y[(size_t) t * ldy + rb + br + r1] = s, ys[t][br + r1] = s;
            }
    }
    Q4E_ST(10);
    __syncthreads();
    if (xout && tid < TT * RC_RB && tid % RC_RB < nb) xout[(tid / RC_RB) * N + rb + tid % RC_RB] = ys[tid / RC_RB][tid % RC_RB];
    if (head && own && w >= 4) {   // the convolutions' state behind the window
        rc_till(rc_at(fre));
        RecConv<TT> c1;
        c1.ask(cw, cst, qkvz, ch);
        c1.keep(cst, ch);
    }
    // the other buffer of o is for the next launch, whatever window it serves
    static_assert(RC_OW / 4 <= GO_BLOCKS * RC_W * 32, "k_w_rec: a thread clears four words");
    if (const int e = bk * RC_W * 32 + tid; e < RC_OW / 4) ((uint4*) (o + (g0 & 1u ? RC_OW : 0)))[e] = make_uint4(XNONE, XNONE, XNONE, XNONE);
    if (tid == 4 * 32) {
        gb[bk] = g0 + 1u;
        if (head) xn[bk] = xn[bk] + 1u;
    }
    Q4E_ST(11);
    Q4E_ST_SYNC();
}
}  // namespace q4e
