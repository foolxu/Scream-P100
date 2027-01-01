// q4e_moe_t.cuh (27 Dec 2026, 404 Engine): the window's experts made anew for the P100. DESIGN: neither compiled nor run yet.
//   k_moe_gu_t    k_w_moe_gu3's values   (gate | up, Q4_K and Q5_K)
//   k_moe_down_t  k_w_moe_down3's values (down, Q6_KX and Q5_K, with the shared expert's down row)
// The same bits, for every window of 1 to 16 tokens with one code. What held the old kernels back is instruction issue, not memory (gate | up Q4_K: 1,477
// issue slots run a warp for two rows, 8 warps a block, 2 blocks an SM: 8.9 us of the 11.4 us a wave of blocks takes, ~78 % of an SM's slots, at ~310 GB/s. The
// function's size is 1,585 slots, but a division's slow path in it never runs and only 2 of 8 warps sum x). So here:
//   - a block an SM, 512 threads, all blocks on the card at once: no waves, x staged once an SM instead of 2 to 11 times (Q5_K 5 to 23);
//   - a block serves one token (blocks b, b + T, ... serve token b % T): 8.5 KB staged whatever the window, one token's experts (few memory pages) an SM;
//   - a warp takes its next row from a counter: no warp waits for another. CARD (default): a counter a token on the card, so an SM that starts late or runs slowly
//     simply does fewer rows; every row draws one ticket, a launch leaves the counters multiples of its rows and nothing ever resets them. Else: a counter a block;
//   - gate row r and up row r (down: two rows) by one warp: the 64 inputs of a lane read once for both, their warp sums made together;
//   - a decoder without PRMT and FADD pairs: the nibbles are cut out two at a time as f16 integers and widened by one HADD2.F32 each; Q4_K's high nibbles stay
//     where they are (16 times too large, their inputs staged 16 times smaller). All these factors are powers of two: every product and sum has the old bits;
//   - the header's scales and mins cut out as four bytes in six instructions, no branches; strides known at compile time;
//   - (ROLL, no longer the default: slower on the card, 28 Dec: 38.9 instead of 31.4 us gate | up of three rows, Q4_K; a row's loads now go out together, behind the last row's products)
//     a row's loads go out while the last row's products are made: each quarter of its words as soon as the old ones are used up. The token's picks are in shared memory,
//     so they wait for nothing. __syncwarp() behind a load or a ticket makes no instruction on a P100, but ptxas leaves the load in front of it; without it (seen in the machine
//     code of 28 Dec, 02:29) the ticket went behind the products too, and every row waited for the way to the L2 and back and then for its words.
#pragma once
#include "q4e_win.cuh"
#include "q4e_meet.cuh"   // Q4E_ST

namespace q4e {

// b / T = b * xp_inv(T) >> 16 for b < 1024, T <= 16 (a division by a variable is ~25 instructions on the card)
__host__ __device__ inline int xp_inv(int T) { return (65536 + T - 1) / T; }

// two integers below 1024, in v's halves, as floats times 2^-24 (f16 subnormals; an HADD2.F32 each)
__device__ __forceinline__ float2 xp_h2(uint32_t v) { return __half22float2(*(const __half2*) &v); }
// the same with bias's low half added first (0x8020: -32, 0x8080: -128), exact: an f16 add that ptxas can put into the widening HADD2.F32 (as q4e_g3.cuh's)
__device__ __forceinline__ float2 xp_h2b(uint32_t v, uint32_t bias) {
#if defined(Q4E_TITAN) || (defined(Q4E_P5000) && Q4E_P5000)   // 31 Dec (#131): GP102 and GP104 run f16 arithmetic at 1/64 of the f32 rate, and Q6_K's down has one such sum a weight. There the f32 sum, as exact
    const float2 w = xp_h2(v);
    const float c = xp_h2(bias).x;
    return make_float2(w.x + c, w.y + c);
#else
    const __half2 a = *(const __half2*) &v;
    const __half b = __low2half(*(const __half2*) &bias);
    return make_float2(__half2float(__hadd(__low2half(a), b)), __half2float(__hadd(__high2half(a), b)));
#endif
}
// four signed bytes as floats by I2F (a quarter of the rate, but it can go out in the same clock as an FFMA)
__device__ __forceinline__ float4 xp_i4(uint32_t v) {
    const uint32_t w = v >> 16;
    return make_float4((float) (int8_t) (v & 0xFF), (float) (int8_t) ((v >> 8) & 0xFF), (float) (int8_t) (w & 0xFF), (float) (int8_t) ((w >> 8) & 0xFF));
}
// (a & 0x0F0F0F0F) | (b & 0xF0F0F0F0), one LOP3
__device__ __forceinline__ uint32_t xp_sel(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 500   // Kepler has no LOP3
    return (a & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
#else
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(0x0F0F0F0Fu));
    return r;
#endif
}
// four more products of a sum, in order
__device__ __forceinline__ float xp_mac(float a, const float4& w, const float4& x) {
    a = fmaf(w.x, x.x, a);
    a = fmaf(w.y, x.y, a);
    a = fmaf(w.z, x.z, a);
    return fmaf(w.w, x.w, a);
}
// eight values of a lane's quarter q from a word u of low bits and its word hb of high bits (q2 = 2 q, Q6_K 2 (q & 1)), in kq_dot's order: l from the low
// nibbles (times 2^-24; I2: as they are, through I2F), h from the high nibbles (times 2^-24, Q4_K 2^-20)
template <int TY, bool I2>
__device__ __forceinline__ void xp_dec(uint32_t u, uint32_t hb, int q2, float4& l, float4& h) {
    if constexpr (TY == T_Q4_K) {
        const uint32_t v = u >> 8;
        if constexpr (I2) {
            l = xp_i4(u & 0x0F0F0F0Fu);
        } else {
            const float2 a = xp_h2(u & 0x000F000Fu), b = xp_h2(v & 0x000F000Fu);
            l = make_float4(a.x, b.x, a.y, b.y);
        }
        const float2 c = xp_h2(u & 0x00F000F0u), d = xp_h2(v & 0x00F000F0u);
        h = make_float4(c.x, d.x, c.y, d.y);
    } else if constexpr (TY == T_Q5_K) {   // bit 2 q of every high byte is the low nibble's fifth, 2 q + 1 the high nibble's
        const uint32_t p = hb >> q2, t = xp_sel(u >> 4, p << 3);
        if constexpr (I2) {
            l = xp_i4((u & 0x0F0F0F0Fu) | ((p << 4) & 0x10101010u));
        } else {
            const uint32_t s = xp_sel(u, p << 4);
            const float2 a = xp_h2(s & 0x001F001Fu), b = xp_h2((s >> 8) & 0x001F001Fu);
            l = make_float4(a.x, b.x, a.y, b.y);
        }
        const float2 c = xp_h2(t & 0x001F001Fu), d = xp_h2((t >> 8) & 0x001F001Fu);
        h = make_float4(c.x, d.x, c.y, d.y);
    } else {                               // Q6_K: bits q2, q2 + 1 and q2 + 4, q2 + 5 on top of the nibbles, less 32
        static_assert(TY == T_Q6_KX, "Q4_K, Q5_K or Q6_KX");
        const uint32_t p = hb >> q2, t = xp_sel(u >> 4, p);
        if constexpr (I2) {
            l = xp_i4((((u & 0x0F0F0F0Fu) | ((p << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        } else {
            const uint32_t s = xp_sel(u, p << 4);
            const float2 a = xp_h2b(s & 0x003F003Fu, 0x80208020u), b = xp_h2b((s >> 8) & 0x003F003Fu, 0x80208020u);
            l = make_float4(a.x, b.x, a.y, b.y);
        }
        const float2 c = xp_h2b(t & 0x003F003Fu, 0x80208020u), d = xp_h2b((t >> 8) & 0x003F003Fu, 0x80208020u);
        h = make_float4(c.x, d.x, c.y, d.y);
    }
}
// what a lane (quarter q) needs to cut its scales out of a header: pk the bytes 2 q', 2 q' + 1 (q' = q & 1) of two words; q >= 2: 4 + 2 bits, q < 2: 6 bits
struct XpCut {
    uint32_t pk, ma, mb;
    int sh;
};
__device__ __forceinline__ XpCut xp_cut(int q) {
    XpCut c;
    c.pk = q & 1 ? 0x7632u : 0x5410u, c.ma = q & 2 ? 0x0F0F0F0Fu : 0u, c.mb = q & 2 ? 0x30303030u : 0x3F3F3F3Fu, c.sh = q & 2;
    return c;
}
// a Q4_K / Q5_K quarter put together: d (sc0 a0 + sc1 a1) - dm (m0 s0 + m1 s1), fused as nvcc fuses kq_dot's (read from its SASS). a0, a1: the low and high
// nibbles' sums, s0, s1: the input's, all times 2^24
__device__ __forceinline__ float xp_end(const uint4& hd, const XpCut& c, float a0, float a1, float s0, float s1) {
    const uint32_t y = __byte_perm(hd.y, hd.z, c.pk), w = __byte_perm(hd.w, hd.w >> 4, c.pk);
    const uint32_t v = (w & c.ma) | ((y >> c.sh) & c.mb);   // bytes: sc0 sc1 m0 m1
    const float2 e = xp_h2(v & 0x00FF00FFu), f = xp_h2((v >> 8) & 0x00FF00FFu), d = xp_h2(hd.x);   // (sc0, m0), (sc1, m1), (d, dm)
    const float sa = fmaf(e.x, a0, __fmul_rn(f.x, a1)), sm = fmaf(e.y, s0, __fmul_rn(f.y, s1));   // (__fmul_rn: a product nvcc may not fuse into a later sum)
    return fmaf(d.x, sa, -__fmul_rn(d.y, sm));
}
// a lane's quarter of a Q4_K / Q5_K row: bh the superblock's header (Q5_K: and its 32 bytes of high bits behind it), bn the quarter's low bits
// EARLY: plain loads (ptxas keeps them in front of a barrier; an __ldg goes down to its first use)
template <bool EARLY, class V>
__device__ __forceinline__ V xp_ld(const V* p) {
    if constexpr (EARLY) return *p;
    else return __ldg(p);
}
// the same in three parts, as a row's words are used up: P 0 / 1 the first / last four words of low bits (with their high bits), 2 the header
template <int TY, int P>
__device__ __forceinline__ void xp_part(const uint8_t* bh, const uint8_t* bn, KQ<TY>& r) {
    if constexpr (P == 2) {
        r.hd = *(const uint4*) bh;
    } else {
        *(uint4*) &r.w[4 * P] = *(const uint4*) (bn + 16 * P);
        if constexpr (TY == T_Q5_K) *(uint4*) &r.hh[4 * P] = *(const uint4*) (bh + 16 + 16 * P);
    }
}
template <int TY, bool EARLY = false>
__device__ __forceinline__ void xp_get(const uint8_t* bh, const uint8_t* bn, KQ<TY>& r) {
    r.hd = xp_ld<EARLY>((const uint4*) bh);
    if constexpr (TY == T_Q5_K) {
        *(uint4*) &r.hh[0] = xp_ld<EARLY>((const uint4*) (bh + 16));
        *(uint4*) &r.hh[4] = xp_ld<EARLY>((const uint4*) (bh + 32));
    }
    *(uint4*) &r.w[0] = xp_ld<EARLY>((const uint4*) bn);
    *(uint4*) &r.w[4] = xp_ld<EARLY>((const uint4*) (bn + 16));
}
// a ticket from a counter on the card. Not an atomic add: ptxas gathers the lanes' adds to one address (VOTE, ATOM, SHFL.IDX; also from an inline atom.add), and that shuffle waits for
// the counter's way to the L2 and back. An inc up to 2^31 - 1, then 0, it leaves alone (up to 2^32 - 1 it makes an add of)
__device__ __forceinline__ int xp_ticket(unsigned* c) {
    unsigned r;
    asm volatile("atom.global.inc.u32 %0, [%1], 0x7FFFFFFF;" : "=r"(r) : "l"(c));
    return (int) r;
}
// a warp's next row, the same for its lanes. The first 16 rows of block j of a token's nb are j + nb warp. CARD: ticket k of the token's counter is row 16 nb + k (every
// row done draws one ticket, so a launch draws NR, a power of two: the counter is a multiple of NR again); else the block's own rows j + 16 nb, j + 17 nb, ...
// sum: a sum that must be done before the ticket is looked at. (ptxas moves the shuffle up to right behind the atomic, across a __syncwarp, and the warp stands there until the counter's
// answer is back: 28 Dec, k_moe_x's down. So the lane it reads from, always 0, is made from that sum: no FFMA gives this pattern)
template <bool CARD, int NR>
__device__ __forceinline__ int xp_next(int* taken, int tk, float sum, int lane, int j, int nb) {
    static_assert((NR & (NR - 1)) == 0, "a power of two");
    if constexpr (CARD) {
        return 16 * nb + (__shfl_sync(0xffffffffu, tk, __float_as_uint(sum) == 0xFFFFFFFFu ? 1 : 0) & (NR - 1));
    } else {
        int i = 0;
        if (lane == 0) i = atomicAdd(taken, 1);
        return j + __shfl_sync(0xffffffffu, i, 0) * nb;
    }
}
constexpr float XP_24 = 16777216.f, XP_44 = 17592186044416.f, XP_48 = 281474976710656.f;   // 2^24, 2^44, 2^48

// gate | up: h[t][k][r] = silu(gate row r of pick k . x[t]) (up row r . x[t]). Blocks (the card's SMs, one each; at least T), 512 threads. inv = xp_inv(T).
// cnt: 32 words on the card (0..15 gate | up's, 16..31 down's), zeroed once when they are made; not read without CARD.
// Row n of a token: pick n >> 8, row n & 255. A lane: superblock lane >> 2, quarter lane & 3, its 64 inputs the piece xs + 68 lane, their two sums behind them
// ps: the block's shared copy of its token's picks (k_moe_x hands it on to down)
template <int TY, bool CARD, bool I2, bool ROLL = true>
__device__ __forceinline__ void moe_gu_run(int (&ps)[8], const uint8_t* G, const uint8_t* U, const int* __restrict__ sel,
                                           const float* __restrict__ x, float* __restrict__ h, int T, int inv, unsigned* cnt) {
    static_assert(TY == T_Q4_K || TY == T_Q5_K, "gate | up of Q4_K or Q5_K");
    constexpr int NR = 8 * 256, B = KSB<TY>::B, RB = (N / 256) * B, QO = B - 128;   // a token's rows; bytes a superblock, a row; the low bits' place
    constexpr float XL = I2 ? XP_24 : XP_48, XH = TY == T_Q4_K ? XP_44 : XP_48;
    __shared__ __align__(16) float xs[32 * 68];
    __shared__ int taken;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sb = lane >> 2, q = lane & 3;
    const int b = blockIdx.x, j = (b * inv) >> 16, t = b - j * T, nb = (((int) gridDim.x + T - 1 - t) * inv) >> 16;   // block j of the token's nb
    const uint8_t *gh = G + sb * B, *gn = gh + QO + 32 * q, *uh = U + sb * B, *un = uh + QO + 32 * q;
    KQ<TY> g, u;
    auto load = [&](int n, int e) {   // row n, of expert e
        const uint32_t o = (uint32_t) (uint16_t) (e * 256 + (n & 255)) * (uint32_t) RB;
        xp_get<TY>(gh + o, gn + o, g);
        xp_get<TY>(uh + o, un + o, u);
    };
    // x and the first rows asked for together; x staged as stage68<false> does, times the powers of two that the weights lack
    const float4 v4 = *(const float4*) (x + (size_t) t * N + 4 * tid);
    int n = j + warp * nb;
    const int e8 = sel[8 * t + (tid & 7)], e0 = __shfl_sync(0xffffffffu, e8, min(n >> 8, 7));   // (lanes 0 .. 7 have all eight; a load of its own ptxas put into the `if`, behind all that must come before)
    Q4E_ST(0);
    if (n < NR) load(n, e0);
    Q4E_ST(1);
    {
        const float s = tid & 8 ? XH : XL;   // a piece's values 0..31 meet low nibbles, 32..63 high ones
        *(float4*) (xs + 68 * (tid >> 4) + 4 * (tid & 15)) = make_float4(v4.x * s, v4.y * s, v4.z * s, v4.w * s);
        if (tid < 8) ps[tid] = e8;
        if (tid == 0) taken = 16;
    }
    __syncthreads();
    if (tid < 64) {   // the sums of 32 values each, in order (the mins'), times 2^24
        const float* p = xs + 68 * (tid >> 1) + 32 * (tid & 1);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
            const float4 z = *(const float4*) (p + l);
            a += z.x;
            a += z.y;
            a += z.z;
            a += z.w;
        }
        xs[68 * (tid >> 1) + 64 + (tid & 1)] = a * (tid & 1 ? XP_24 / XH : XP_24 / XL);
    }
    __syncthreads();
    Q4E_ST(2);
    const float* xq = xs + 68 * lane;
    const float s0 = xq[64], s1 = xq[65];
    const XpCut cut = xp_cut(q);
    const int q2 = 2 * q;
    const bool up = lane >= 16;
    while (n < NR) {
        int tk = 0;
        if (CARD && lane == 0) tk = xp_ticket(cnt + t);   // the next row's ticket, used halfway through the dots: its way to the L2 and back is not waited for
        if (ROLL) __syncwarp();
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
        const int row = n;
        uint32_t at = 0;   // where the next row begins
        bool more = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (ROLL && i == 4) {
                __syncwarp();
                n = xp_next<CARD, NR>(&taken, tk, a0, lane, j, nb);
                more = n < NR;
                if (more) {
                    at = (uint32_t) (uint16_t) (ps[n >> 8] * 256 + (n & 255)) * (uint32_t) RB;
                    xp_part<TY, 0>(gh + at, gn + at, g), xp_part<TY, 0>(uh + at, un + at, u);
                }
                __syncwarp();
            }
            const float4 xa = *(const float4*) (xq + 4 * i), xb = *(const float4*) (xq + 32 + 4 * i);
            float4 l, m;
            xp_dec<TY, I2>(g.w[i], TY == T_Q5_K ? g.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
            a0 = xp_mac(a0, l, xa), a1 = xp_mac(a1, m, xb);
            xp_dec<TY, I2>(u.w[i], TY == T_Q5_K ? u.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
            b0 = xp_mac(b0, l, xa), b1 = xp_mac(b1, m, xb);
        }
        if (ROLL) {
            if (more) xp_part<TY, 1>(gh + at, gn + at, g), xp_part<TY, 1>(uh + at, un + at, u);
            __syncwarp();
        }
        const float ga = xp_end(g.hd, cut, a0, a1, s0, s1), ua = xp_end(u.hd, cut, b0, b1, s0, s1);
        if (ROLL) {
            if (more) xp_part<TY, 2>(gh + at, gn + at, g), xp_part<TY, 2>(uh + at, un + at, u);
            __syncwarp();
        } else {
            n = xp_next<CARD, NR>(&taken, tk, a0, lane, j, nb);
            if (n < NR) load(n, ps[n >> 8]);
        }
        // warp_sum's tree for both at once: lanes 0..15 end with the gate's sum, 16..31 with up's
        float v = up ? ua : ga;
        v += __shfl_xor_sync(0xffffffffu, up ? ga : ua, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float o = __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane == 0) h[(size_t) t * NR + row] = silu(v) * o;
#ifdef Q4E_STAMP
        if (row == j + warp * nb) Q4E_ST(3);
#endif
    }
    Q4E_ST(4);
}
template <int TY, bool CARD = true, bool I2 = false, bool ROLL = false>
__global__ void __launch_bounds__(512) k_moe_gu_t(const uint8_t* G, const uint8_t* U, const int* __restrict__ sel,
                                                  const float* __restrict__ x, float* __restrict__ h, int T, int inv, unsigned* cnt) {
    __shared__ int ps[8];
    moe_gu_run<TY, CARD, I2, ROLL>(ps, G, U, sel, x, h, T, inv, cnt);
}

// gate | up for several tokens at once (28 Dec; k_moe_m): an expert that more than one of the window's tokens have picked comes out of the memory once. The tokens go in one group (up to 5)
// or two (0 .. n0 - 1 on the first nb0 blocks, the rest on the others). A block stages x of all its group's tokens; the group's different experts are its jobs, in the order token by token,
// pick by pick, so jobs 0 .. 7 are its first token's picks and a warp can ask for its first row at once. Row n: job n >> 8, row n & 255. A warp makes a row's dots with one user's x
// after the other and asks for its next row's words during the last one's. The values are moe_gu_run's, bit for bit.
// xs: 2176 floats a token of the group; pk: all tokens' picks. wd: 4 words, all 0 at first: [g] group g's tickets, [2 + g] their number before this launch (a launch draws one a row)
template <int TY>
__device__ __forceinline__ void moe_gum_run(float* xs, uint8_t* pk, const uint8_t* G, const uint8_t* U, const int* __restrict__ sel, const float* __restrict__ x,
                                            float* __restrict__ h, int T, int n0, int nb0, unsigned* wd, uint32_t& c0, int& nr) {
    static_assert(TY == T_Q4_K || TY == T_Q5_K, "gate | up of Q4_K or Q5_K");
    constexpr int NR = 8 * 256, B = KSB<TY>::B, RB = (N / 256) * B, QO = B - 128, GT = 5, XT = 32 * 68;
    constexpr float XL = XP_48, XH = TY == T_Q4_K ? XP_44 : XP_48;
    __shared__ __align__(16) uint32_t ju[8 * GT];   // a job's users, 4 bits a token of the group: 0, or 1 + the place among its picks
    __shared__ uint8_t je[8 * GT];                  // its expert
    __shared__ int nj;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sb = lane >> 2, q = lane & 3, b = blockIdx.x;
    const int gp = b >= nb0, t0 = gp ? n0 : 0, nt = gp ? T - n0 : n0, j = gp ? b - nb0 : b, nb = gp ? (int) gridDim.x - nb0 : nb0;
    const uint8_t *gh = G + sb * B, *gn = gh + QO + 32 * q, *uh = U + sb * B, *un = uh + QO + 32 * q;
    KQ<TY> g, u;
    float4 v[GT];
    // the picks, the first row (jobs 0 .. 3 are the first token's first picks), then x
    int e1 = 0;
    if (tid < 8 * T) e1 = sel[tid];
    int n = j + warp * nb;   // below 16 nb <= 896
    const int e8 = sel[8 * t0 + (tid & 7)], e0 = __shfl_sync(0xffffffffu, e8, n >> 8);
    c0 = wd[2 + gp];
    {
        const uint32_t o = (uint32_t) (uint16_t) (e0 * 256 + (n & 255)) * (uint32_t) RB;
        xp_get<TY>(gh + o, gn + o, g);
        xp_get<TY>(uh + o, un + o, u);
    }
#pragma unroll
    for (int i = 0; i < GT; ++i)
        if (i < nt) v[i] = *(const float4*) (x + (size_t) (t0 + i) * N + 4 * tid);
    {
        const float s = tid & 8 ? XH : XL;   // (as moe_gu_run)
#pragma unroll
        for (int i = 0; i < GT; ++i)
            if (i < nt) *(float4*) (xs + XT * i + 68 * (tid >> 4) + 4 * (tid & 15)) = make_float4(v[i].x * s, v[i].y * s, v[i].z * s, v[i].w * s);
        if (tid < 8 * T) pk[tid] = (uint8_t) e1;
    }
    __syncthreads();
    if (tid < 64 * nt) {   // the sums of 32 values each
        float* p = xs + XT * (tid >> 6) + 68 * ((tid & 63) >> 1);
        const float* a4 = p + 32 * (tid & 1);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
            const float4 z = *(const float4*) (a4 + l);
            a += z.x;
            a += z.y;
            a += z.z;
            a += z.w;
        }
        p[64 + (tid & 1)] = a * (tid & 1 ? XP_24 / XH : XP_24 / XL);
    }
    if (warp == 15) {   // the jobs: a lane a pick (a fifth token's: in a second turn). A token's picks are all different, so an expert has at most one place a token
        uint32_t lead[2] = {0u, 0u}, us[2];
        int ex[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int at = 32 * c + lane;   // pick at & 7 of token at >> 3
            const bool on = at < 8 * nt;
            const uint32_t e = on ? pk[8 * t0 + at] : 0u, e4 = e * 0x01010101u;
            uint32_t w = 0u;
#pragma unroll
            for (int i = 0; i < GT; ++i)
                if (i < nt) {
                    const uint2 z = *(const uint2*) (pk + 8 * (t0 + i));
                    const uint32_t zl = z.x ^ e4, zh = z.y ^ e4;
                    const uint32_t fl = (zl - 0x01010101u) & ~zl & 0x80808080u, fh = (zh - 0x01010101u) & ~zh & 0x80808080u;   // (the lowest one set is the place; none: not there)
                    if (fl | fh) w |= (uint32_t) (fl ? __ffs(fl) >> 3 : 4 + (__ffs(fh) >> 3)) << (4 * i);
                }
            us[c] = w, ex[c] = (int) e;
            const int first = (__ffs(w) - 1) >> 2;   // the first token that has it
            lead[c] = __ballot_sync(0xffffffffu, on && first == (at >> 3));
        }
        const int n1 = __popc(lead[0]);
#pragma unroll
        for (int c = 0; c < 2; ++c)
            if (lead[c] >> lane & 1u) {
                const int i = (c ? n1 : 0) + __popc(lead[c] & ((1u << lane) - 1u));
                ju[i] = us[c], je[i] = (uint8_t) ex[c];
            }
        if (lane == 0) nj = n1 + __popc(lead[1]);
    }
    __syncthreads();
    nr = nj * 256;
    const XpCut cut = xp_cut(q);
    const int q2 = 2 * q;
    const bool up = lane >= 16;
    while (n < nr) {
        uint32_t us = ju[n >> 8];
        const int row = n & 255;
        bool last;
        do {
            const int i4 = (__ffs(us) - 1) & 28, k = (int) ((us >> i4) & 15u) - 1, p = i4 >> 2;   // the group's token p, its pick k
            us &= ~(15u << i4);
            last = us == 0u;
            const float* xq = xs + XT * p + 68 * lane;
            const float s0 = xq[64], s1 = xq[65];
            unsigned tk = 0u;
            if (last && lane == 0) tk = (unsigned) xp_ticket(wd + gp);
            __syncwarp();
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
            uint32_t at = 0;
            bool more = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == 4) {
                    __syncwarp();
                    if (last) {
                        n = 16 * nb + (int) ((__shfl_sync(0xffffffffu, tk, __float_as_uint(a0) == 0xFFFFFFFFu ? 1 : 0) - c0) & 0x7FFFFFFFu);   // (xp_next: why the lane comes from a sum)
                        more = n < nr;
                    }
                    if (more) {
                        at = (uint32_t) (uint16_t) ((int) je[n >> 8] * 256 + (n & 255)) * (uint32_t) RB;
                        xp_part<TY, 0>(gh + at, gn + at, g), xp_part<TY, 0>(uh + at, un + at, u);
                    }
                    __syncwarp();
                }
                const float4 xa = *(const float4*) (xq + 4 * i), xb = *(const float4*) (xq + 32 + 4 * i);
                float4 l, m;
                xp_dec<TY, false>(g.w[i], TY == T_Q5_K ? g.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
                a0 = xp_mac(a0, l, xa), a1 = xp_mac(a1, m, xb);
                xp_dec<TY, false>(u.w[i], TY == T_Q5_K ? u.hh[TY == T_Q5_K ? i : 0] : 0u, q2, l, m);
                b0 = xp_mac(b0, l, xa), b1 = xp_mac(b1, m, xb);
            }
            if (more) xp_part<TY, 1>(gh + at, gn + at, g), xp_part<TY, 1>(uh + at, un + at, u);
            __syncwarp();
            const float ga = xp_end(g.hd, cut, a0, a1, s0, s1), ua = xp_end(u.hd, cut, b0, b1, s0, s1);
            if (more) xp_part<TY, 2>(gh + at, gn + at, g), xp_part<TY, 2>(uh + at, un + at, u);
            __syncwarp();
            float z = up ? ua : ga;   // (as moe_gu_run)
            z += __shfl_xor_sync(0xffffffffu, up ? ga : ua, 16);
            z += __shfl_xor_sync(0xffffffffu, z, 8);
            z += __shfl_xor_sync(0xffffffffu, z, 4);
            z += __shfl_xor_sync(0xffffffffu, z, 2);
            z += __shfl_xor_sync(0xffffffffu, z, 1);
            const float o = __shfl_xor_sync(0xffffffffu, z, 16);
            if (lane == 0) h[(size_t) (t0 + p) * NR + 256 * k + row] = silu(z) * o;
        } while (!last);
    }
}

// a row of a down expert as a lane loads it: Q5_K as gate | up's; Q6_KX: the low bits, the high bits, the two words with its four scales (d apart)
template <int TY>
struct XpRow : KQ<TY> {};
template <>
struct XpRow<T_Q6_KX> {
    alignas(16) uint32_t w[8];
    alignas(16) uint32_t hh[8];
    uint2 sv;
};
// lo: the quarter's low bits; hi: Q6_KX its half's high bits, Q5_K the superblock's header; sv: Q6_KX the two words of scales
template <int TY, bool EARLY = false>
__device__ __forceinline__ void xp_row(const uint8_t* lo, const uint8_t* hi, const uint8_t* sv, XpRow<TY>& c) {
    if constexpr (TY == T_Q6_KX) {
        *(uint4*) &c.w[0] = xp_ld<EARLY>((const uint4*) lo);
        *(uint4*) &c.w[4] = xp_ld<EARLY>((const uint4*) (lo + 16));
        *(uint4*) &c.hh[0] = xp_ld<EARLY>((const uint4*) hi);
        *(uint4*) &c.hh[4] = xp_ld<EARLY>((const uint4*) (hi + 16));
        c.sv = xp_ld<EARLY>((const uint2*) sv);
    } else {
        xp_get<TY, EARLY>(hi, lo, c);
    }
}
// down: y[t][r] = sum over the picks k of wsel[t][k] (row r of pick k . h[t][k]), plus (SH) sigmoid(gs[t gstride]) (the shared expert's row r . shh[t]).
// Blocks, threads and cnt as k_moe_gu_t's. Pair m of a token: rows 2 m and 2 m + 1. A lane: pick lane >> 2, quarter lane & 3 (one superblock a row)
// FUSED (k_moe_x): gate | up's blocks made h in the same launch: a warp with no row left asks for its first pair's weights, then get(p) gives the four values at p when they are there.
// 1: get() lets all blocks meet, so a warp first waits until its own words of h are in the L2 (it has nothing else under way then: a MEMBAR.GL may wait for its loads too). 2: h's words say
// for themselves that they have come. 3 (k_moe_m): as 2, and h is staged where gate | up had its x (hx): when all warps of the block are through with that
// ROLL: the next pair's words are asked for as this pair's are used up (as in moe_gu_run). pick(k): expert of the token's pick k (FUSED: from shared memory, no way to the L2 first)
template <int TY, bool SH, bool CARD, bool I2, int FUSED, bool ROLL = true, class PK, class F>
__device__ __forceinline__ void moe_down_run(const uint8_t* Dw, PK pick, const float* wsel, const float* h, float* __restrict__ y, const int8_t* shq,
                                             const __half* shd, const float* shh, const float* gs, int gstride, int T, int inv, unsigned* cnt, F get, float* hx = nullptr) {
    static_assert(TY == T_Q6_KX || TY == T_Q5_K, "down of Q6_KX or Q5_K");
    constexpr bool Q6 = TY == T_Q6_KX;
    constexpr int NP = N / 2, RB = KSB<TY>::B;                          // a token's pairs of rows; bytes a row
    constexpr uint32_t EB = Q6 ? (uint32_t) N * 210 : (uint32_t) N * RB;   // bytes an expert (q4e.cu: d_eb)
    constexpr float XL = I2 ? XP_24 : XP_48, XH = XP_48;
    __shared__ __align__(16) float hw[FUSED == 3 ? 4 : 32 * 68];
    float* const hs = FUSED == 3 ? hx : hw;
    __shared__ __align__(16) float ss[SH ? 288 : 4];
    __shared__ int taken;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, k = lane >> 2, q = lane & 3;
    const int b = blockIdx.x, j = (b * inv) >> 16, t = b - j * T, nb = (((int) gridDim.x + T - 1 - t) * inv) >> 16;
    if constexpr (FUSED == 1) __threadfence();
    // everything the start needs, asked for at once
    float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (FUSED == 0) v4 = *(const float4*) (h + (size_t) t * N + 4 * tid);
    float4 u4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float g = 0.f;
    if constexpr (SH) {
        u4 = *(const float4*) (shh + (size_t) t * 256 + 4 * (tid & 63));
        g = gs[(size_t) t * gstride];
    }
    const float wk = wsel[8 * t + k];
    const uint8_t* ex = Dw + (size_t) ((uint32_t) pick(8 * t + k) * EB);   // the lane's expert
    const uint8_t *pl = ex + (Q6 ? 0 : 48) + 32 * q, *ph = ex + (Q6 ? 128 + 16 * (q & 2) : 0), *ps = ex + 192 + 4 * (q & 2), *pd = ex + (size_t) N * Q6X_SB;
    const int2* qs = (const int2*) (shq + 8 * lane);
    const unsigned short* ds = (const unsigned short*) shd + k;
    XpRow<TY> c[2];
    uint32_t dd = 0, sd[2] = {0, 0};
    int2 sw[2] = {make_int2(0, 0), make_int2(0, 0)};
    auto load = [&](int m) {
        const uint32_t o = (uint32_t) (uint16_t) m * (uint32_t) (2 * RB);
        const uint8_t *lo = pl + o, *hi = ph + o, *sv = ps + o;
        xp_row<TY, FUSED != 0>(lo, hi, sv, c[0]);
        xp_row<TY, FUSED != 0>(lo + RB, hi + RB, sv + RB, c[1]);
        if (Q6) dd = xp_ld<FUSED != 0>((const uint32_t*) (pd + 4 * m));   // both rows' d
        if (SH) {
            sw[0] = xp_ld<FUSED != 0>(qs + 64 * m), sw[1] = xp_ld<FUSED != 0>(qs + 64 * m + 32);
            sd[0] = xp_ld<FUSED != 0>(ds + 16 * m), sd[1] = xp_ld<FUSED != 0>(ds + 16 * m + 8);
        }
    };
    int m = j + warp * nb;
    if (m < NP) load(m);
    Q4E_ST(5);
    if constexpr (FUSED != 0) v4 = get((const float4*) (h + (size_t) t * N + 4 * tid));
    Q4E_ST(6);
    if constexpr (FUSED == 3) __syncthreads();
    {   // h staged as stage68 does (Q6_K in its own order), shh with 4 floats of padding after 32
        const int i = 4 * tid;
        int piece, half;   // the piece (a lane's), its half: 0 for the low nibbles, 1 for the high ones
        if constexpr (Q6) piece = 4 * (i >> 8) + 2 * ((i >> 7) & 1) + ((i >> 5) & 1), half = (i >> 6) & 1;
        else piece = i >> 6, half = (i >> 5) & 1;
        const int at = 68 * piece + 32 * half + (i & 31);
        const float s = half ? XH : XL;
        *(float4*) (hs + at) = make_float4(v4.x * s, v4.y * s, v4.z * s, v4.w * s);
        if constexpr (SH)
            if (tid < 64) *(float4*) (ss + 4 * tid + 4 * (tid >> 3)) = make_float4(u4.x * XP_24, u4.y * XP_24, u4.z * XP_24, u4.w * XP_24);
        if (tid == 0) taken = 16;
    }
    __syncthreads();
    if constexpr (!Q6) {   // Q5_K's mins: the sums of 32 values each, in order, times 2^24
        if (tid < 64) {
            const float* p = hs + 68 * (tid >> 1) + 32 * (tid & 1);
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 z = *(const float4*) (p + l);
                a += z.x;
                a += z.y;
                a += z.z;
                a += z.w;
            }
            hs[68 * (tid >> 1) + 64 + (tid & 1)] = a * (tid & 1 ? XP_24 / XH : XP_24 / XL);
        }
        __syncthreads();
    }
    const float *xq = hs + 68 * lane, *sp = ss + (SH ? 8 * lane + 4 * k : 0);
    const float s0 = Q6 ? 0.f : xq[64], s1 = Q6 ? 0.f : xq[65];
    const XpCut cut = xp_cut(q);
    const int q2 = Q6 ? 2 * (q & 1) : 2 * q;
    const bool odd = lane >= 16, sh8 = (lane & 8) != 0;   // odd: the half of the warp that ends with row 2 m + 1
    if constexpr (SH) g = sigm(g);
    Q4E_ST(7);
    while (m < NP) {
        int tk = 0;
        if (CARD && lane == 0) tk = xp_ticket(cnt + 16 + t);
        if (ROLL) __syncwarp();
        const int pair = m;
        const uint8_t *lo = pl, *hi = ph;   // where the next pair's words are
        bool more = false;
        auto words = [&](auto part) {   // the first (0) or last (1) four words of low bits and of high bits, both rows
            constexpr int P = decltype(part)::value;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                *(uint4*) &c[r].w[4 * P] = *(const uint4*) (lo + r * RB + 16 * P);
                *(uint4*) &c[r].hh[4 * P] = *(const uint4*) (hi + r * RB + (Q6 ? 0 : 16) + 16 * P);
            }
        };
        float a[2][4], v[2], s[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) a[r][0] = 0.f, a[r][1] = 0.f, a[r][2] = 0.f, a[r][3] = 0.f, s[r] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (ROLL && i == 4) {
                __syncwarp();
                m = xp_next<CARD, NP>(&taken, tk, a[0][0], lane, j, nb);
                more = m < NP;
                if (more) {
                    const uint32_t o = (uint32_t) (uint16_t) m * (uint32_t) (2 * RB);
                    lo = pl + o, hi = ph + o;
                    words(std::integral_constant<int, 0>{});
                }
                __syncwarp();
            }
            const float4 xa = *(const float4*) (xq + 4 * i), xb = *(const float4*) (xq + 32 + 4 * i);
            const int z = Q6 ? i >> 2 : 0;   // Q6_K: 16 values a scale
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float4 l, f;
                xp_dec<TY, I2>(c[r].w[i], c[r].hh[i], q2, l, f);
                a[r][z] = xp_mac(a[r][z], l, xa);
                a[r][2 + z] = xp_mac(a[r][2 + z], f, xb);
            }
        }
        if (ROLL) {
            if (more) words(std::integral_constant<int, 1>{});
            __syncwarp();
        }
        float2 d2 = make_float2(0.f, 0.f);
        if constexpr (Q6) d2 = xp_h2(dd);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (Q6) {   // d (c0 a00 + c1 a01 + c2 a10 + c3 a11), fused as kq_dot's is: the bytes c0 c1 c2 c3 are bytes 2 o, 2 o + 1 (o = q & 1) of two words
                const uint32_t e = __byte_perm(c[r].sv.x, c[r].sv.y, cut.pk) ^ 0x80808080u;
                const float2 p = xp_h2b(e & 0x00FF00FFu, 0x80808080u), n = xp_h2b((e >> 8) & 0x00FF00FFu, 0x80808080u);   // (c0, c2), (c1, c3)
                const float f = fmaf(n.y, a[r][3], fmaf(p.y, a[r][2], fmaf(p.x, a[r][0], __fmul_rn(n.x, a[r][1]))));
                v[r] = __fmul_rn(wk, __fmul_rn(r ? d2.y : d2.x, f));
            } else {
                v[r] = __fmul_rn(wk, xp_end(c[r].hd, cut, a[r][0], a[r][2], s0, s1));
            }
        }
        if constexpr (SH) {   // the lane's 8 int8 of the shared expert's rows
            const float4 x0 = *(const float4*) sp, x1 = *(const float4*) (sp + 4);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t e = (uint32_t) sw[r].x ^ 0x80808080u, f = (uint32_t) sw[r].y ^ 0x80808080u;
                const float2 e0 = xp_h2b(e & 0x00FF00FFu, 0x80808080u), e1 = xp_h2b((e >> 8) & 0x00FF00FFu, 0x80808080u);
                const float2 f0 = xp_h2b(f & 0x00FF00FFu, 0x80808080u), f1 = xp_h2b((f >> 8) & 0x00FF00FFu, 0x80808080u);
                float z = xp_mac(0.f, make_float4(e0.x, e1.x, e0.y, e1.y), x0);
                z = xp_mac(z, make_float4(f0.x, f1.x, f0.y, f1.y), x1);
                s[r] = fmaf(xp_h2(sd[r]).x, z, 0.f);
            }
        }
        if (ROLL) {   // the few words of scales, the shared expert's two rows
            if (more) {
                if constexpr (Q6) {
                    const uint8_t* sv = ps + (uint32_t) (uint16_t) m * (uint32_t) (2 * RB);
                    c[0].sv = *(const uint2*) sv, c[1].sv = *(const uint2*) (sv + RB), dd = *(const uint32_t*) (pd + 4 * m);
                } else {
                    c[0].hd = *(const uint4*) hi, c[1].hd = *(const uint4*) (hi + RB);
                }
                if (SH) sw[0] = qs[64 * m], sw[1] = qs[64 * m + 32], sd[0] = ds[16 * m], sd[1] = ds[16 * m + 8];
            }
            __syncwarp();
        } else {
            m = xp_next<CARD, NP>(&taken, tk, a[0][0], lane, j, nb);
            if (m < NP) load(m);
        }
        // warp_sum's tree for all at once: lanes 0..7 end with row 2 m's experts, 8..15 with its shared expert, 16..23 and 24..31 with row 2 m + 1's
        float p = odd ? v[1] : v[0];
        p += __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 16);
        if constexpr (SH) {
            float e = odd ? s[1] : s[0];
            e += __shfl_xor_sync(0xffffffffu, odd ? s[0] : s[1], 16);
            const float give = sh8 ? p : e;
            p = sh8 ? e : p;
            p += __shfl_xor_sync(0xffffffffu, give, 8);
        } else {
            p += __shfl_xor_sync(0xffffffffu, p, 8);
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        float r = 0.f + p;
        if constexpr (SH) r = fmaf(g, __shfl_xor_sync(0xffffffffu, p, 8), r);
        if ((lane & 15) == 0) y[(size_t) t * N + 2 * pair + (lane >> 4)] = r;
#ifdef Q4E_STAMP
        if (pair == j + warp * nb) Q4E_ST(8);
#endif
    }
    Q4E_ST(9);
}
template <int TY, bool SH, bool CARD = true, bool I2 = false, bool ROLL = false>
__global__ void __launch_bounds__(512) k_moe_down_t(const uint8_t* Dw, const int* __restrict__ sel, const float* __restrict__ wsel,
                                                    const float* __restrict__ h, float* __restrict__ y, const int8_t* shq,
                                                    const __half* shd, const float* __restrict__ shh, const float* __restrict__ gs, int gstride,
                                                    int T, int inv, unsigned* cnt) {
    moe_down_run<TY, SH, CARD, I2, 0, ROLL>(Dw, [&](int i) { return sel[i]; }, wsel, h, y, shq, shd, shh, gs, gstride, T, inv, cnt, [](const float4* p) { return *p; });
}

}  // namespace q4e
