// m5n_pf4.cuh (28 Dec 2026): the fast read's experts along lists (M5N_LISTS). Behind relu^2 only 14 % of a pick's 2,048 hidden units are on. k_moe_dnr takes 4 picks
// a warp and skips a unit that is off in all four: it still multiplies 46 % of them. Here UP's kernels write each pick's units as a list (emit_list) and a warp of
// DOWN walks along a pick's list alone: three times fewer products. The f16 sums of 512 columns as before; within 32 columns the units come in their own
// order (k_moe_dnr: 0, 16, 1, 17 ...), so other last bits, as exact.
// A pick's lists: 8 segments of 256 units x 256 entries of 4 bytes, unit's block of 32 << 25 | (unit % 32) * 3 << 16 | value (f16); an even count a block of 32 (value 0
// fills up), ~0 closes a segment
#pragma once
namespace m5n {
// n values of f32 rows without gaps -> f16, 8 a thread (k_rows_f16 divides an index for every value); RELU: relu2c on the way
template <bool RELU>
__global__ void k_rows_v(const float4* __restrict__ x, size_t n8, uint4* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        float4 a = x[2 * i], b = x[2 * i + 1];
        if (RELU) a = make_float4(relu2c(a.x), relu2c(a.y), relu2c(a.z), relu2c(a.w)), b = make_float4(relu2c(b.x), relu2c(b.y), relu2c(b.z), relu2c(b.w));
        out[i] = make_uint4(h2_bits(__floats2half2_rn(a.x, a.y)), h2_bits(__floats2half2_rn(a.z, a.w)), h2_bits(__floats2half2_rn(b.x, b.y)), h2_bits(__floats2half2_rn(b.z, b.w)));
    }
}
// a pick's 256 hidden units of UP (a lane 8 of them, h) as a list, a warp together. row: the segment's 256 entries
__device__ __forceinline__ void emit_list(uint32_t* row, const uint4 h, int lane, int sg) {
    const uint32_t w[4] = {h.x, h.y, h.z, h.w};   // relu^2: every half from 0 to 0x7C00
    const uint32_t t = ((w[0] + 0x7FFF7FFFu) & 0x80008000u) | ((w[1] + 0x7FFF7FFFu) & 0x80008000u) >> 1 | ((w[2] + 0x7FFF7FFFu) & 0x80008000u) >> 2 | ((w[3] + 0x7FFF7FFFu) & 0x80008000u) >> 3;
    const int c = __popc(t);
    int st = c + __shfl_xor_sync(0xffffffffu, c, 1);   // a step's 32 columns are 4 lanes'
    st += __shfl_xor_sync(0xffffffffu, st, 2);
    const bool pad = (st & 1) && (lane & 3) == 3;
    int v = c + pad;
    const int own = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int p = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += p; }
    const int n = __shfl_sync(0xffffffffu, v, 31);
    uint32_t* at = row + (v - own);
    const uint32_t b = (uint32_t) (sg * 8 + (lane >> 2)) << 25, e0 = b + ((uint32_t) (lane & 3) * 24 << 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t x = j & 1 ? w[j >> 1] >> 16 : w[j >> 1] & 0xffffu;
        if (x) *at++ = (e0 + ((uint32_t) j * 3 << 16)) | x;
    }
    if (pad) *at = b;
    if (lane == 0 && n < 256) row[n] = ~0u;
}
__global__ void __launch_bounds__(256) k_moe_up64l(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, uint32_t* __restrict__ lists) {
    constexpr int K = LAT, NB = K / 32;
    __shared__ __align__(16) __half2 xs[G2K][G2W + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N, tid = threadIdx.x, pg = tid >> 5, lane = tid & 31, rc = lane * 8;
    const bool act = pg * 8 < tl.n;
    lut[tid] = __floats2half2_rn(kMx[tid & 15], kMx[tid >> 4]);
    const uint8_t* base = E.base[tl.u];
    const size_t row = (size_t) (n0 + tid);
    const uint4* qrow = (const uint4*) (base + row * NB * 16);
    const uint8_t* srow = base + UP_QS + row * NB;
    uint4 q = __ldg(qrow);
    float sc = e8m0_half(__ldg(srow));
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 2, xk = (tid & 3) * 4;
    const uint2* xrow = xp < tl.n ? (const uint2*) (xin + (size_t) (rows[xp] / TK) * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = as_h2(0u);
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
        {
            const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
            const __half2 sc2 = __float2half2_rn(sc);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2W + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2W + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2W + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
            q = __ldg(qrow + s + 1), sc = e8m0_half(__ldg(srow + s + 1));
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act)
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * 8], a1 = *(const uint4*) &xs[kk][pg * 8 + 4];
                const uint4 v0 = *(const uint4*) &ws[kk][rc], v1 = *(const uint4*) &ws[kk][rc + 4];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int pk = pg * 8 + i;
        if (pk >= tl.n) break;
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y;
        }
        uint4 h;
        *(__half2*) &h.x = __floats2half2_rn(relu2c(r[0]), relu2c(r[1])), *(__half2*) &h.y = __floats2half2_rn(relu2c(r[2]), relu2c(r[3]));
        *(__half2*) &h.z = __floats2half2_rn(relu2c(r[4]), relu2c(r[5])), *(__half2*) &h.w = __floats2half2_rn(relu2c(r[6]), relu2c(r[7]));
        emit_list(lists + (size_t) rows[pk] * FEC + n0, h, lane, blockIdx.y);
    }
}
constexpr bool UP = true; constexpr int FL = 0, L2 = 0;
__global__ void __launch_bounds__(128) k_moe_half2l(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin,
                                                   uint32_t* __restrict__ lists) {
    constexpr int K = UP ? LAT : FEC, NB = K / 32, NOUT = UP ? FEC : LAT;
    __shared__ __align__(16) __half2 xs[G2K][G2M + 4];
    __shared__ __align__(16) __half2 ws[G2K][G2N + 4];
    __shared__ __half2 lut[256];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * G2N;
    const int tid = threadIdx.x, pg = tid >> 5, lane = tid & 31, rc = lane * 8;   // picks pg*8 .. +7, rows rc .. rc+7 of the tile
    const bool act = pg * 8 < tl.n;
#pragma unroll
    for (int i = 0; i < 2; ++i) lut[tid + 128 * i] = __floats2half2_rn(kMx[(tid + 128 * i) & 15], kMx[(tid + 128 * i) >> 4]);
    const uint8_t* base = E.base[tl.u] + (UP ? 0 : UP_QS + UP_SC);
    const uint4* qrow[2];
    const uint8_t* srow[2];
    uint4 q[2];
    float sc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const size_t r = (size_t) (n0 + tid + 128 * i);
        qrow[i] = (const uint4*) (base + r * NB * 16), srow[i] = base + (UP ? UP_QS : DN_QS) + r * NB;
        q[i] = __ldg(qrow[i]), sc[i] = e8m0_half(__ldg(srow[i]));
    }
    const int* rows = E.rows + tl.o0;
    const int xp = tid >> 2, xk = (tid & 3) * 4;   // this thread's x: pick xp, k = xk .. xk + 3 and 16 further
    const uint2* xrow = xp < tl.n ? (const uint2*) (xin + (size_t) (UP ? rows[xp] / TK : rows[xp]) * K + xk) : nullptr;
    uint2 x0 = make_uint2(0, 0), x1 = make_uint2(0, 0);
    if (xrow) x0 = __ldg(xrow), x1 = __ldg(xrow + 4);
    __half2 acc[8][8], hi[8][8];
    float sum[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = as_h2(0u);
            if (FL) sum[i][j] = 0.f;
            if (L2) hi[i][j] = as_h2(0u);
        }
    for (int s = 0; s < NB; ++s) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w4[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
            const __half2 sc2 = __float2half2_rn(sc[i]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) ws[4 * j + b][tid + 128 * i] = __hmul2(lut[(w4[j] >> (8 * b)) & 255], sc2);
        }
        {
            uint32_t* xw = (uint32_t*) &xs[xk][xp];
            xw[0] = (x0.x & 0xffff) | (x1.x << 16);
            xw[G2M + 4] = (x0.x >> 16) | (x1.x & 0xffff0000u);
            xw[2 * (G2M + 4)] = (x0.y & 0xffff) | (x1.y << 16);
            xw[3 * (G2M + 4)] = (x0.y >> 16) | (x1.y & 0xffff0000u);
        }
        __syncthreads();
        if (s + 1 < NB) {
#pragma unroll
            for (int i = 0; i < 2; ++i) q[i] = __ldg(qrow[i] + s + 1), sc[i] = e8m0_half(__ldg(srow[i] + s + 1));
            if (xrow) x0 = __ldg(xrow + (s + 1) * 8), x1 = __ldg(xrow + (s + 1) * 8 + 4);
        }
        if (act) {
#pragma unroll
            for (int kk = 0; kk < G2K; ++kk) {
                const uint4 a0 = *(const uint4*) &xs[kk][pg * 8], a1 = *(const uint4*) &xs[kk][pg * 8 + 4];
                const uint4 v0 = *(const uint4*) &ws[kk][rc], v1 = *(const uint4*) &ws[kk][rc + 4];
                const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if (L2 && (s + 1) % (L2 ? L2 : 1) == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) hi[i][j] = __hadd2(hi[i][j], acc[i][j]), acc[i][j] = as_h2(0u);
            }
            if (FL && (s + 1) % (FL ? FL : 1) == 0 && s + 1 < NB) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float2 f = __half22float2(acc[i][j]);
                        sum[i][j] += f.x + f.y;
                        acc[i][j] = as_h2(0u);
                    }
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = pg * 8 + i;
        if (p >= tl.n) break;
        const int pick = rows[p];
        const size_t o = (size_t) pick * NOUT + n0 + rc;
        float r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(acc[i][j]);
            r[j] = f.x + f.y + (FL ? sum[i][j] : 0.f);
            if (L2) { const float2 g = __half22float2(hi[i][j]); r[j] += g.x + g.y; }
        }
        if (UP) {
            uint4 h;
            *(__half2*) &h.x = __floats2half2_rn(relu2c(r[0]), relu2c(r[1]));
            *(__half2*) &h.y = __floats2half2_rn(relu2c(r[2]), relu2c(r[3]));
            *(__half2*) &h.z = __floats2half2_rn(relu2c(r[4]), relu2c(r[5]));
            *(__half2*) &h.w = __floats2half2_rn(relu2c(r[6]), relu2c(r[7]));
            emit_list(lists + (size_t) pick * FEC + n0, h, lane, blockIdx.y);
        }
    }
}
constexpr int DS_W = 16, DS_P = 4, DS_ROW = 96;   // warps a block, picks a warp, row words (8 rows) a column
__global__ void __launch_bounds__(DS_W * 32) k_moe_dns(PfExp E, const PfTile* __restrict__ tiles, int t0, const uint32_t* __restrict__ lists, const float* __restrict__ wsel,
                                                float* __restrict__ out) {
    constexpr int NS = FEC / 32;
    __shared__ uint4 ws[32 * DS_ROW];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int tid = threadIdx.x, pg = tid >> 5, lane = tid & 31;
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const uint32_t* cq = (const uint32_t*) base + lane + (size_t) pg * DNW;
    const uint2* cs = (const uint2*) (base + DN_QS) + lane;
    const uint32_t la = lane * 16;
    uint32_t q[6], buf[DS_P], nxt[DS_P];
    uint2 ev[3];
    uint4 o[6];
    int at[DS_P], pick[DS_P];
    __half2 acc[DS_P][12];
#pragma unroll
    for (int i = 0; i < DS_P; ++i) {
        const int p = pg + DS_W * i;
        pick[i] = p < tl.n ? E.rows[tl.o0 + p] : -1, at[i] = 0, buf[i] = nxt[i] = ~0u;
#pragma unroll
        for (int j = 0; j < 12; ++j) acc[i][j] = as_h2(0u);
    }
    auto fetch = [&](int s) {
#pragma unroll
        for (int j = 0; j < 3; ++j) q[j] = __ldg(cq + (size_t) (s * 32) * DNW + 32 * j), q[3 + j] = __ldg(cq + (size_t) (s * 32 + DS_W) * DNW + 32 * j), ev[j] = __ldg(cs + (size_t) s * DNW + 32 * j);
    };
    auto decode = [&] {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            uint32_t sc[4], es[2] = {ev[j].x + 0x1E1E1E1Eu, ev[j].y + 0x1E1E1E1Eu};   // bytes e - 98, 0 for a smaller e (e < 128: checked at load)
#pragma unroll
            for (int b = 0; b < 2; ++b) { const uint32_t m = es[b] & 0x80808080u; es[b] &= m - (m >> 7); }
#pragma unroll
            for (int b = 0; b < 4; ++b) {   // 2^(e - 113) in f16, two rows'; the patterns below are the weights 2^-14
                const uint32_t e = es[b >> 1] >> (16 * (b & 1));
                sc[b] = ((e & 0xffu) | ((e & 0xff00u) << 8)) << 10;
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = q[3 * c + j];
                const uint32_t a = ((v << 4) & 0x80808080u) | ((v << 1) & 0x0E0E0E0Eu), b = (v & 0x80808080u) | ((v >> 3) & 0x0E0E0E0Eu);
                uint4& r = o[3 * c + j];
                r.x = h2_bits(__hmul2(as_h2(__byte_perm(a, b, 0x4400u) & 0xFF00FF00u), as_h2(sc[0])));
                r.y = h2_bits(__hmul2(as_h2(__byte_perm(a, b, 0x5511u) & 0xFF00FF00u), as_h2(sc[1])));
                r.z = h2_bits(__hmul2(as_h2(__byte_perm(a, b, 0x6622u) & 0xFF00FF00u), as_h2(sc[2])));
                r.w = h2_bits(__hmul2(as_h2(__byte_perm(a, b, 0x7733u) & 0xFF00FF00u), as_h2(sc[3])));
            }
        }
    };
    auto load = [&](int i, int sg, int c) -> uint32_t {   // entries 32 c .. of segment sg of pick i's list
        return sg < 8 && c < 8 ? __ldg(lists + (size_t) pick[i] * FEC + sg * 256 + c * 32 + lane) : ~0u;
    };
#pragma unroll
    for (int i = 0; i < DS_P; ++i)
        if (pick[i] >= 0) nxt[i] = load(i, 0, 0);
    fetch(0);
    decode();
    for (int s = 0; s < NS; ++s) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int j = 0; j < 3; ++j) ws[(pg + c * DS_W) * DS_ROW + 32 * j + lane] = o[3 * c + j];
        __syncthreads();
        if (s + 1 < NS) fetch(s + 1);
        const uint32_t lim = (uint32_t) (s + 1) << 25;
        const int sg = s >> 3;
#pragma unroll
        for (int i = 0; i < DS_P; ++i) {
            if (pick[i] < 0) break;
            if ((s & 7) == 0) at[i] = 0, buf[i] = nxt[i], nxt[i] = load(i, sg, 1);
            if ((s & 7) == 7) nxt[i] = load(i, sg + 1, 0);
            for (;;) {
                const uint32_t e0 = __shfl_sync(0xffffffffu, buf[i], at[i]);
                if (e0 >= lim) break;
                const uint4* w0 = (const uint4*) ((const char*) ws + (((e0 >> 7) & 0xFE00u) | la));
                const __half2 x0 = lo2(e0);
                const uint32_t e1 = __shfl_sync(0xffffffffu, buf[i], at[i] + 1);
                const uint4* w1 = (const uint4*) ((const char*) ws + (((e1 >> 7) & 0xFE00u) | la));
                const __half2 x1 = lo2(e1);
                const uint4 v0 = w0[0], v1 = w0[32], v2 = w0[64], u0 = w1[0], u1 = w1[32], u2 = w1[64];
                const uint32_t v[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
                const uint32_t u[12] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w, u2.x, u2.y, u2.z, u2.w};
#pragma unroll
                for (int j = 0; j < 12; ++j) acc[i][j] = __hfma2(x0, as_h2(v[j]), acc[i][j]);
#pragma unroll
                for (int j = 0; j < 12; ++j) acc[i][j] = __hfma2(x1, as_h2(u[j]), acc[i][j]);
                at[i] += 2;
                if ((at[i] & 31) == 0) {
                    const int c = at[i] >> 5;
                    if ((s & 7) == 7) buf[i] = load(i, sg, c);
                    else buf[i] = nxt[i], nxt[i] = load(i, sg, c + 1);
                }
            }
            if ((s & 15) == 15) {   // every 512 columns the chains go to a second f16 level, kept in out's place
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    float* y = out + (size_t) pick[i] * LAT + 256 * j + lane * 8;
                    __half2 h[4];
                    const uint4 v = s > 15 ? *(const uint4*) y : make_uint4(0, 0, 0, 0);
                    h[0] = __hadd2(as_h2(v.x), acc[i][4 * j]), h[1] = __hadd2(as_h2(v.y), acc[i][4 * j + 1]), h[2] = __hadd2(as_h2(v.z), acc[i][4 * j + 2]), h[3] = __hadd2(as_h2(v.w), acc[i][4 * j + 3]);
                    if (s + 1 < NS) *(uint4*) y = make_uint4(h2_bits(h[0]), h2_bits(h[1]), h2_bits(h[2]), h2_bits(h[3]));
                    else {
                        const float w = wsel[pick[i]];
                        const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]);
                        *(float4*) y = make_float4(a.x * w, a.y * w, b.x * w, b.y * w), *(float4*) (y + 4) = make_float4(c.x * w, c.y * w, d.x * w, d.y * w);
                    }
#pragma unroll
                    for (int b = 0; b < 4; ++b) acc[i][4 * j + b] = as_h2(0u);
                }
            }
        }
        decode();
    }
}
}  // namespace m5n
