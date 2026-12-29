// m5n_short.cuh (27 Dec 2026): the products of a SHORT read (a next turn of an agent: 20-300 tokens) with the whole card at work.
// k_hg3 takes 128 tokens x 128 rows a block; with 17 tokens a block runs as long as with 128 (0.36 ms): HFMA2 goes through the six scoreboards of a
// warp on the P100, so one warp issues about one of them in 4 cycles, and an SM is busy only with 8 warps that all have work. Two of k_hg3's eight
// have it at 17 tokens, and a matrix of 3,072 rows has 24 blocks for 56 SMs. All dense products of a chunk: 78 ms for 17 tokens, 72 ms for 100
// Here a block is 32 tokens x 64 rows and each of its 8 warps takes another part of the columns: k_hg3's f16 chains start anew every 128 columns
// anyway, so the parts can run side by side; their sums are then added in the parts' order. The same operations on the same values: k_hg3's bits
#pragma once
namespace m5n {

#define M5N_MAC4(WF, XF)            \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) _Pragma("unroll") for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(xr[i].XF), as_h2(wr[j].WF), acc[i][j]);

// Y[T][rows] = X16[T][cols] . W^T, W in Q8_0 (q int8 [rows][cols], s f16 a 32 columns): k_hg3<1, OUT, SD>'s bits. cols a multiple of 128, rows and ldy of 8.
// grid ((T + 31) / 32, (rows + 63) / 64) x 256 threads. Warp w works on part 8 r + w (128 columns) in round r, 32 columns a step; a lane has 8 tokens x 8 rows
template <class OUT, int SD>
__global__ void __launch_bounds__(256) k_hgs(const int8_t* __restrict__ q, const uint16_t* __restrict__ sc, int rows, int cols, const __half* __restrict__ x, int T,
                                             OUT* __restrict__ y, int ldy) {
    __shared__ __align__(16) uint4 sh[8 * 384];   // a warp: 256 for the weights [row of the lane][column group][lane & 7], 128 for x [token of the lane][column group][lane >> 3]
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, ti = lane >> 3, ri = lane & 7;
    const int t0 = blockIdx.x * 32, r0 = blockIdx.y * 64, NP = cols / 128;
    uint4 *const W = sh + w * 384, *const X = W + 256;
    // what this lane stages: rows 2 lane, 2 lane + 1 and token lane of the tile
    const size_t ra = (size_t) min(r0 + 2 * lane, rows - 1), rb = (size_t) min(r0 + 2 * lane + 1, rows - 1);
    const uint4 *qa = (const uint4*) (q + ra * cols) + w * 8, *qb = (const uint4*) (q + rb * cols) + w * 8;
    const uint2 *sa = (const uint2*) (sc + ra * (cols / 32)) + w, *sb = (const uint2*) (sc + rb * (cols / 32)) + w;
    const uint4* xp = (const uint4*) (x + (size_t) min(t0 + lane, T - 1) * cols) + w * 16;
    uint4* const wa = W + ((2 * lane) & 7) * 32 + (lane >> 2);         // (+ 8 a column group; the second row: + 32)
    uint4* const xo = X + (lane & 7) * 16 + (lane >> 3);               // (+ 4 a column group)
    __half2 acc[8][8], hi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) hi[j] = as_h2(0u);
    uint4 qv[4], xv[4];
    uint2 sv[2];
    bool on = w < NP;
    if (on) {
        qv[0] = __ldg(qa), qv[1] = __ldg(qa + 1), qv[2] = __ldg(qb), qv[3] = __ldg(qb + 1), sv[0] = __ldg(sa), sv[1] = __ldg(sb);
#pragma unroll
        for (int g = 0; g < 4; ++g) xv[g] = __ldg(xp + g);
    }
    for (int p0 = 0; p0 < NP; p0 += 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
        const bool more = p0 + 8 + w < NP;   // this warp has a part in the next round
        for (int s = 0; s < 4; ++s) {
            uint4 o[8];
            if (on) {   // decoded before the barrier: registers only
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint32_t e = (s & 2 ? sv[b].y : sv[b].x) >> (16 * (s & 1)) & 0xffffu;
                    const __half2 d = as_h2(e | e << 16);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 v = qv[2 * b + h];
                        const uint32_t u[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
                        __half2 p[8];
                        if constexpr (SD) {
                            const __half2 a = __hmul2(__hmul2(d, as_h2(0x6C006C00u)), as_h2(0x6C006C00u)), m = __hmul2(d, as_h2(0xD800D800u));   // 2^24 d, -128 d
#pragma unroll
                            for (int j = 0; j < 4; ++j) p[2 * j] = __hfma2(as_h2(__byte_perm(u[j], 0u, 0x4140u)), a, m), p[2 * j + 1] = __hfma2(as_h2(__byte_perm(u[j], 0u, 0x4342u)), a, m);
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {   // k_hgc's: the f16 256 + u, - 384, times d
                                const uint32_t f = u[j], a = 0x5C005C00u | (f & 0xffu) << 2 | (f & 0xff00u) << 10, c = 0x5C005C00u | ((f >> 14) & 0x3fcu) | ((f >> 6) & 0x3fc0000u);
                                p[2 * j] = __hmul2(__hadd2(as_h2(a), as_h2(0xDE00DE00u)), d), p[2 * j + 1] = __hmul2(__hadd2(as_h2(c), as_h2(0xDE00DE00u)), d);
                            }
                        }
                        o[4 * b + 2 * h] = turn4(p[0], p[1], p[2], p[3]), o[4 * b + 2 * h + 1] = turn4(p[4], p[5], p[6], p[7]);
                    }
                }
            }
            __syncthreads();
            if (on) {
#pragma unroll
                for (int g = 0; g < 4; ++g) wa[8 * g] = o[g], wa[32 + 8 * g] = o[4 + g], xo[4 * g] = xv[g];
            }
            if (s < 3 ? on : more) {   // the next step's: 32 columns on, or the part of the next round
                const int c = s < 3 ? 2 : 7 * 8 + 2;
                qa += c, qb += c, xp += 2 * c;
                qv[0] = __ldg(qa), qv[1] = __ldg(qa + 1), qv[2] = __ldg(qb), qv[3] = __ldg(qb + 1);
                if (s == 3) sa += 8, sb += 8, sv[0] = __ldg(sa), sv[1] = __ldg(sb);
#pragma unroll
                for (int g = 0; g < 4; ++g) xv[g] = __ldg(xp + g);
            }
            __syncthreads();
            if (!on) continue;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 wr[8], xr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) wr[j] = W[j * 32 + g * 8 + ri];
#pragma unroll
                for (int i = 0; i < 8; ++i) xr[i] = X[i * 16 + g * 4 + ti];
                M5N_MAC4(y, x) M5N_MAC4(z, y) M5N_MAC4(w, z) M5N_MAC4(x, w)
            }
        }
        // the round's 8 parts, added in their order: warp v adds up token v of each lane's eight
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            __syncthreads();
            if (on) {
                uint4* const ex = sh + w * 256 + lane;   // [part][token, half of the rows][lane]
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const __half2* a = acc[4 * e + (k >> 1)] + 4 * (k & 1);
                    ex[k * 32] = make_uint4(h2_bits(a[0]), h2_bits(a[1]), h2_bits(a[2]), h2_bits(a[3]));
                }
            }
            __syncthreads();
            if ((w >> 2) == e) {
                const uint4* const in = sh + (w & 3) * 64 + lane;
                const int n = min(8, NP - p0);
                for (int v = 0; v < n; ++v) {
                    const uint4 a = in[v * 256], b = in[v * 256 + 32];
                    hi[0] = __hadd2(hi[0], as_h2(a.x)), hi[1] = __hadd2(hi[1], as_h2(a.y)), hi[2] = __hadd2(hi[2], as_h2(a.z)), hi[3] = __hadd2(hi[3], as_h2(a.w));
                    hi[4] = __hadd2(hi[4], as_h2(b.x)), hi[5] = __hadd2(hi[5], as_h2(b.y)), hi[6] = __hadd2(hi[6], as_h2(b.z)), hi[7] = __hadd2(hi[7], as_h2(b.w));
                }
            }
        }
        on = more;
    }
    const int t = t0 + ti * 8 + w, rc = r0 + ri * 8;
    if (t >= T || rc >= rows) return;
    float r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 g = __half22float2(hi[j]);
        r[j] = 0.f + (g.x + g.y);
    }
    OUT* o = y + (size_t) t * ldy + rc;
    if constexpr (sizeof(OUT) == 4) *(float4*) o = make_float4(r[0], r[1], r[2], r[3]), *(float4*) (o + 4) = make_float4(r[4], r[5], r[6], r[7]);
    else {
        uint4 v;
        *(__half2*) &v.x = __floats2half2_rn(r[0], r[1]), *(__half2*) &v.y = __floats2half2_rn(r[2], r[3]);
        *(__half2*) &v.z = __floats2half2_rn(r[4], r[5]), *(__half2*) &v.w = __floats2half2_rn(r[6], r[7]);
        *(uint4*) o = v;
    }
}

// ------------------------------------------------------------------ the routed experts of a short read
// Of its 10 T picks most fall on experts of their own: tiles of one or two picks. k_moe_half2 / k_moe_dnr give a tile 4 / 8 warps of which one then has
// products to do, while all of them decode (the nibble table's shared loads hit the same bank 3-4 times over). Here a tile has up to 8 picks and every
// warp has work: UP a lane two rows, one after the other, and its own copy of the nibble table (no bank conflicts), 128 B of a row at a time and the next
// ones already on their way (VRAM is what it waits for: 32 B at a time took 1.25x as long); DOWN only the columns whose relu^2 is not 0 (14 % for one
// pick) are read at all, which is what lets it take them straight from RAM (E.base = a mapped half) while the half's DOWN is not in VRAM yet.
// The f16 chains of k_moe_half2<true> and k_moe_dnr<16>: their bits
constexpr int FEW = 8;   // the most picks a tile
template <int M>
__device__ __forceinline__ void up_few(const PfTile& tl, const uint8_t* base, const int* rows, int r0, int lane, const __half2* lut, const uint4* xs, __half* out) {
    constexpr int NB = LAT / 32, BB = 8;
    const uint4* qp = (const uint4*) (base + (size_t) r0 * NB * 16);
    const uint2* sp = (const uint2*) (base + UP_QS + (size_t) r0 * NB);
    const char* const lt = (const char*) lut;
    const uint32_t l4 = lane * 4;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        __half2 acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = as_h2(0u);
        uint4 q[BB];
        uint2 e;
        const auto burst = [&](int g) {
#pragma unroll
            for (int d = 0; d < BB; ++d) q[d] = __ldg(qp + r * NB + g * BB + d);
            e = __ldg(sp + r * (NB / BB) + g);
        };
        burst(0);
        for (int g = 0; g < NB / BB; ++g) {
            uint4 c[BB];
#pragma unroll
            for (int d = 0; d < BB; ++d) c[d] = q[d];
            const uint2 f = e;
            if (g + 1 < NB / BB) burst(g + 1);
#pragma unroll
            for (int d = 0; d < BB; ++d) {
                const __half2 sc = __float2half2_rn(e8m0_half((uint8_t) ((d < 4 ? f.x : f.y) >> (8 * (d & 3)))));
                const uint32_t w4[4] = {c[d].x, c[d].y, c[d].z, c[d].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 x[M];
#pragma unroll
                    for (int m = 0; m < M; ++m) x[m] = xs[(m * NB + g * BB + d) * 4 + j];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t a = (b == 0 ? w4[j] << 7 : w4[j] >> (8 * b - 7)) & 0x7F80u | l4;
                        const __half2 v = __hmul2(*(const __half2*) (lt + a), sc);
#pragma unroll
                        for (int m = 0; m < M; ++m) acc[m] = __hfma2(as_h2(b == 0 ? x[m].x : b == 1 ? x[m].y : b == 2 ? x[m].z : x[m].w), v, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m >= tl.n) break;
            const float2 f0 = __half22float2(acc[m]);
            out[(size_t) rows[m] * FEC + r0 + r] = __float2half_rn(relu2c(f0.x + f0.y));
        }
    }
}
// UP: grid (tiles, FEC / 1024) x 512
__global__ void __launch_bounds__(512) k_up_few(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, __half* __restrict__ out) {
    constexpr int NB = LAT / 32;
    __shared__ __half2 lut[256 * 32];                              // [byte][lane]
    __shared__ __align__(16) uint4 xs[FEW * NB * 4];               // [pick][step][4]: x pairs (k, k + 16), four a uint4
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int tid = threadIdx.x, lane = tid & 31, r0 = (blockIdx.y * 512 + tid) * 2, nx = tl.n * NB * 4;
    const uint8_t* base = E.base[tl.u];
    const int* rows = E.rows + tl.o0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int b = (tid >> 5) * 16 + i;
        lut[b * 32 + lane] = __floats2half2_rn(kMx[b & 15], kMx[b >> 4]);
    }
    for (int i = tid; i < nx; i += 512) {
        const int m = i / (NB * 4), s = (i % (NB * 4)) >> 2, j = i & 3;
        const uint2* xp = (const uint2*) (xin + (size_t) (rows[m] / TK) * LAT + 32 * s + 4 * j);
        const uint2 x0 = __ldg(xp), x1 = __ldg(xp + 4);
        xs[i] = make_uint4((x0.x & 0xffffu) | (x1.x << 16), (x0.x >> 16) | (x1.x & 0xffff0000u), (x0.y & 0xffffu) | (x1.y << 16), (x0.y >> 16) | (x1.y & 0xffff0000u));
    }
    __syncthreads();
    // (picks past tl.n: sums of what is left in xs, not written)
    if (tl.n == 1) up_few<1>(tl, base, rows, r0, lane, lut, xs, out);
    else if (tl.n == 2) up_few<2>(tl, base, rows, r0, lane, lut, xs, out);
    else if (tl.n <= 4) up_few<4>(tl, base, rows, r0, lane, lut, xs, out);
    else up_few<FEW>(tl, base, rows, r0, lane, lut, xs, out);
}
// DOWN: grid (tiles, LAT / 256) x 128. A warp: 512 columns (k_moe_dnr<16>'s f16 chains start anew there) x 256 rows, a lane 8 rows; the parts' sums then in order
template <int M>
__device__ __forceinline__ void dn_few(const PfTile& tl, const uint8_t* base, const int* rows, int n0, const __half2* lut, uint4* ps, const __half* __restrict__ xin,
                                       const float* __restrict__ wsel, float* __restrict__ out) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const uint32_t* cq = (const uint32_t*) (base + n0 / 2) + lane + (size_t) (w * 512) * DNW;   // rows 8 lane .. + 7 of the part's first column
    const uint2* cs = (const uint2*) (base + DN_QS + n0) + lane + (size_t) (w * 16) * DNW;      // their scales in its first 32 columns
    const int cl = (lane >> 1) + 16 * (lane & 1);     // a step's columns in the chain's order: 0, 16, 1, 17, ...
    const __half* xp[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xp[m] = xin + (size_t) (m < tl.n ? rows[m] : rows[0]) * FEC + w * 512 + cl;
    const auto ldx = [](const __half* p) { return (uint32_t) __ldg((const uint16_t*) p); };
    uint32_t xn[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xn[m] = ldx(xp[m]);
    uint2 en = __ldg(cs);
    __half2 acc[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[m][j] = as_h2(0u);
    __syncthreads();
    for (int st = 0; st < 16; ++st) {
        const uint2 ev = en;
        uint32_t xv[M], any = 0;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            xv[m] = m < tl.n ? xn[m] : 0u, any |= xv[m];
            if (st < 15) xn[m] = ldx(xp[m] + 32 * (st + 1));
        }
        if (st < 15) en = __ldg(cs + (size_t) (st + 1) * DNW);
        uint32_t left = __ballot_sync(0xffffffffu, any != 0u);
        if (!left) continue;
        __half2 sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t t = (j < 2 ? ev.x : ev.y) >> (16 * (j & 1));
            sc[j] = __floats2half2_rn(e8m0_half((uint8_t) t), e8m0_half((uint8_t) (t >> 8)));
        }
        const uint32_t* cc = cq + (size_t) (32 * st) * DNW;
        while (left) {
            uint32_t q[4];
            __half2 x[M][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const bool on = left != 0u;
                const int p = on ? __ffs(left) - 1 : 0;
                left &= left - 1u;
                q[u] = on ? __ldg(cc + (size_t) ((p >> 1) + 16 * (p & 1)) * DNW) : 0u;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint32_t h = on ? __shfl_sync(0xffffffffu, xv[m], p) : 0u;
                    x[m][u] = as_h2(h | h << 16);
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 v = __hmul2(lut[(q[u] >> (8 * j)) & 255u], sc[j]);
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m][j] = __hfma2(x[m][u], v, acc[m][j]);
                }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) ps[(w * M + m) * 32 + lane] = make_uint4(h2_bits(acc[m][0]), h2_bits(acc[m][1]), h2_bits(acc[m][2]), h2_bits(acc[m][3]));
    __syncthreads();
    for (int m = w; m < M; m += 4) {   // warp w adds up picks w, w + 4
        if (m >= tl.n) break;
        __half2 h[4] = {as_h2(0u), as_h2(0u), as_h2(0u), as_h2(0u)};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 a = ps[(g * M + m) * 32 + lane];
            h[0] = __hadd2(h[0], as_h2(a.x)), h[1] = __hadd2(h[1], as_h2(a.y)), h[2] = __hadd2(h[2], as_h2(a.z)), h[3] = __hadd2(h[3], as_h2(a.w));
        }
        const float wk = wsel[rows[m]];
        float o[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 g = __half22float2(h[j]);
            o[2 * j] = (0.f + g.x) * wk, o[2 * j + 1] = (0.f + g.y) * wk;
        }
        float4* at = (float4*) (out + (size_t) rows[m] * LAT + n0 + lane * 8);
        at[0] = make_float4(o[0], o[1], o[2], o[3]), at[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
}
__global__ void __launch_bounds__(128) k_dn_few(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, const float* __restrict__ wsel,
                                                float* __restrict__ out) {
    __shared__ __half2 lut[256];
    __shared__ __align__(16) uint4 ps[4 * FEW * 32];   // [part][pick][lane]
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int tid = threadIdx.x, n0 = blockIdx.y * 256;
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const int* rows = E.rows + tl.o0;
#pragma unroll
    for (int i = 0; i < 2; ++i) lut[tid + 128 * i] = __floats2half2_rn(kMx[(tid + 128 * i) & 15], kMx[(tid + 128 * i) >> 4]);
    if (tl.n == 1) dn_few<1>(tl, base, rows, n0, lut, ps, xin, wsel, out);
    else if (tl.n == 2) dn_few<2>(tl, base, rows, n0, lut, ps, xin, wsel, out);
    else if (tl.n <= 4) dn_few<4>(tl, base, rows, n0, lut, ps, xin, wsel, out);
    else dn_few<FEW>(tl, base, rows, n0, lut, ps, xin, wsel, out);
}

}  // namespace m5n
