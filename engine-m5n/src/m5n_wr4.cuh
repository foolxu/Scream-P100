// m5n_wr4.cuh (29 Dec 2026): writing's kernels once more, the same bits (bench/mb_wr4.cu).
// Many of the ideas are Junk GPU Lab's: the next round's weights asked for before this round's are multiplied, launches that belong together joined, no more code a layer than an SM
// keeps (128 KB), a sort instead of a search in the router. They are from 404 Engine (https://github.com/junkgpulab/404-engine, MIT, commits 1035490 and 373bc23) and its paper
// (https://zenodo.org/records/25764960); the kernels here are written anew for this model. Thank you!
//
// The experts' UP: k_exp_up2 / k_exp_up_M spent ~117 instructions a row on the weights and ~50 on what follows them (5 shuffles and adds, tanh and
// square, a store: for one lane's value), and 8 of the 32 lanes had no block (768 columns = 24 blocks). Here a warp takes 32 rows at once:
//   - 4 rows are 96 blocks = 3 for each lane: lane 8 o + c takes block c of row o, block 16 + c of row o ^ 2 and block 8 + c of row o ^ 1, so
//     that the shuffle tree's first two rounds (xor 16, xor 8) are one shuffle each for the four rows;
//   - the last three rounds halve the rows a lane keeps (8 groups of 4 rows -> 4 -> 2 -> 1): a lane ends with one row's sum, and tanh, square and
//     the store run once for 32 rows.
// The chains, the scales and the tree are k_exp_up2's: the same bits.
#pragma once
#include "m5n_kern.cuh"
#include "m5n_pf.cuh"
#include "m5n_win.cuh"
#include "m5n_wr3.cuh"

namespace m5n {

// x of M picks' tokens for a block of threads: xs[m][24 blocks][9 float4] (padded: 8 neighbour blocks hit different banks), scaled by 2^100
constexpr int XQ = XP / 4;
template <int M>
__device__ __forceinline__ void up4_x(float4 (&xs)[M][UPB * XQ], const float* const (&lat)[M]) {
    for (int i = threadIdx.x; i < UPB * 8; i += blockDim.x)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 v = __ldg((const float4*) lat[m] + i);
            xs[m][(i >> 3) * XQ + (i & 7)] = make_float4(v.x * 0x1p100f, v.y * 0x1p100f, v.z * 0x1p100f, v.w * 0x1p100f);
        }
    __syncthreads();
}

// R of the 8 groups' blocks are worked on together (a warp then has R independent chains and waits less for itself), the loads' addresses
// kept (ptxas computed them anew for each load: 22 instructions a block) and nib8_f32's bit selects as one LOP3 each
__device__ __forceinline__ uint32_t mux3(uint32_t m, uint32_t a, uint32_t b) {   // (a & m) | (b & ~m)
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(m)); return r;
}
template <class T>
__device__ __forceinline__ T keep(T p) { T r; asm volatile("mov.u64 %0, %1;" : "=l"(r) : "l"(p)); return r; }
__device__ __forceinline__ void nib8_g(uint32_t w, float (&v)[8]) {   // nib8_f32
    constexpr uint32_t KM = 0x81C00000u;
    const uint32_t t = w << 6, a = mux3(0x22002200u, t, w), b = mux3(0x00220000u, t, w);
    v[0] = __uint_as_float((a << 22) & KM), v[1] = __uint_as_float((a << 18) & KM);
    v[2] = __uint_as_float((b << 14) & KM), v[3] = __uint_as_float((b << 10) & KM);
    v[4] = __uint_as_float((a << 6) & KM), v[5] = __uint_as_float((a << 2) & KM);
    v[6] = __uint_as_float((uint32_t) ((int) (w << 4) >> 6) & KM), v[7] = __uint_as_float((uint32_t) ((int) w >> 6) & KM);
}
template <int M, int R>
__device__ __forceinline__ void mx_dot_r(const uint4* q, const uint32_t* e, const float (&x)[M][32], float (&s)[R][M]) {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) s[r][m] = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float v[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) nib8_g(b == 0 ? q[r].x : b == 1 ? q[r].y : b == 2 ? q[r].z : q[r].w, v[r]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) s[r][m] = fmaf(v[r][2 * i], x[m][4 * b + i], s[r][m]);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) s[r][m] = fmaf(v[r][2 * i + 1], x[m][4 * b + i + 16], s[r][m]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float sc = __uint_as_float((e[r] + 26u) << 23);
#pragma unroll
        for (int m = 0; m < M; ++m) s[r][m] *= sc;
    }
}
// L: the 8 groups as a loop of 8 / R rounds (little code), else straight
template <int M, int R, bool L>
__device__ __forceinline__ void up5_rows(const uint8_t* __restrict__ base, const float4 (&xs)[M][UPB * XQ], float* const (&out)[M], int r0) {
    const int lane = threadIdx.x & 31, o = lane >> 3, c = lane & 7;
    float S[M][8];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int g = 0; g < 8; ++g) S[m][g] = 0.f;
    uint4 q[8];
    uint32_t e[8];
    const uint8_t* const sb = base + UP_QS;
    {
        const int a = (r0 + o) * UPB + c;
        const uint4* const pq = keep((const uint4*) base + a);
        const uint8_t* const pe = keep(sb + a);
#pragma unroll
        for (int g = 0; g < 8; ++g) q[g] = __ldg(pq + g * 4 * UPB), e[g] = __ldg(pe + g * 4 * UPB);
    }
    for (int i = 0; i < 3; ++i) {
        const int d = i == 0 ? 0 : i == 1 ? 16 : 8, b = c + d;
        float x[M][32];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = xs[m][b * XQ + j];
                x[m][4 * j] = v.x, x[m][4 * j + 1] = v.y, x[m][4 * j + 2] = v.z, x[m][4 * j + 3] = v.w;
            }
        const int an = i == 0 ? (r0 + (o ^ 2)) * UPB + 16 + c : (r0 + (o ^ 1)) * UPB + 8 + c;
        const uint4* pq = keep((const uint4*) base + an);
        const uint8_t* pe = keep(sb + an);
        const auto round = [&](int g, const uint4* fq, const uint8_t* fe) {
            float s[R][M];
            mx_dot_r<M, R>(q + g, e + g, x, s);
            if (i < 2)
#pragma unroll
                for (int r = 0; r < R; ++r) q[g + r] = __ldg(fq + r * 4 * UPB), e[g + r] = __ldg(fe + r * 4 * UPB);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) S[m][g + r] += __shfl_xor_sync(0xffffffffu, s[r][m], d);
        };
        if (!L) {
#pragma unroll
            for (int g = 0; g < 8; g += R) round(g, pq + g * 4 * UPB, pe + g * 4 * UPB);
        } else
#pragma unroll 1
            for (int g = 0; g < 8; g += R) {   // always the first R registers; the others move up behind them
                round(0, pq, pe);
                pq += R * 4 * UPB, pe += R * 4 * UPB;
                uint4 tq[R]; uint32_t te[R]; float ts[M][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    tq[r] = q[r], te[r] = e[r];
#pragma unroll
                    for (int m = 0; m < M; ++m) ts[m][r] = S[m][r];
                }
#pragma unroll
                for (int k = 0; k + R < 8; ++k) {
                    q[k] = q[k + R], e[k] = e[k + R];
#pragma unroll
                    for (int m = 0; m < M; ++m) S[m][k] = S[m][k + R];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q[8 - R + r] = tq[r], e[8 - R + r] = te[r];
#pragma unroll
                    for (int m = 0; m < M; ++m) S[m][8 - R + r] = ts[m][r];
                }
            }
    }
    const bool b2 = c & 4, b1 = c & 2, b0 = c & 1;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float C[4], D[2];
#pragma unroll
        for (int j = 0; j < 4; ++j) C[j] = (b2 ? S[m][j + 4] : S[m][j]) + __shfl_xor_sync(0xffffffffu, b2 ? S[m][j] : S[m][j + 4], 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) D[j] = (b1 ? C[j + 2] : C[j]) + __shfl_xor_sync(0xffffffffu, b1 ? C[j] : C[j + 2], 2);
        const float E = (b0 ? D[1] : D[0]) + __shfl_xor_sync(0xffffffffu, b0 ? D[0] : D[1], 1);
        out[m][r0 + 4 * c + o] = relu2c(E);
    }
}
template <int BT, int R1, int R2, bool L>
__global__ void __launch_bounds__(BT) k_exp_up5_M(const int* __restrict__ sel, const int* __restrict__ dslot, const int* __restrict__ dmiss, int np,
                                                  const uint8_t* __restrict__ pool, const float* __restrict__ lat, float* __restrict__ eh) {
    __shared__ float4 xs[2][UPB * XQ];
    const int i = blockIdx.y, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (dmiss[i]) return;
    const unsigned long long m = same_picks(sel, np, i);
    if (__popcll(m & ((1ull << i) - 1)) & 1) return;
    const int nx = __ffsll(m & ~((2ull << i) - 1)) - 1;
    const uint8_t* base = pool + (size_t) dslot[i] * HALF_EXP;
    if (nx < 0) {
        const float* const l[1] = {lat + (size_t) (i / TK) * LAT};
        float* const h[1] = {eh + (size_t) i * FEC};
        float4 (&x1)[1][UPB * XQ] = *(float4 (*)[1][UPB * XQ]) xs;
        up4_x<1>(x1, l);
        up5_rows<1, R1, L>(base, x1, h, r0);
    } else {
        const float* const l[2] = {lat + (size_t) (i / TK) * LAT, lat + (size_t) (nx / TK) * LAT};
        float* const h[2] = {eh + (size_t) i * FEC, eh + (size_t) nx * FEC};
        up4_x<2>(xs, l);
        up5_rows<2, R2, L>(base, xs, h, r0);
    }
}
template <int BT, int R, bool L>
__global__ void __launch_bounds__(BT) k_exp_up5(ExpSet P, const float* __restrict__ lat, float* __restrict__ h) {
    __shared__ float4 xs[1][UPB * XQ];
    const int k = (int) ((P.km >> (4 * blockIdx.y)) & 15ull), r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (P.dslot && P.dmiss[k] != P.pass) return;
    const uint8_t* base = P.dslot ? P.pool + (size_t) P.dslot[k] * HALF_EXP : pick(P, k);
    const float* const l[1] = {lat};
    float* const o[1] = {h + (size_t) k * FEC};
    up4_x<1>(xs, l);
    up5_rows<1, R, L>(base, xs, o, r0);
}


// ------------------------------------------------------------------ DOWN by columns (m5n_kern.cuh: dnc_core), the same sums in the same order, but R of a
// half warp's 32-column blocks in lockstep and the next round's words loaded behind the current ones: dnc_core waits for one load in each
// of ~22 rounds. HW half warps a block of threads (16 or 8): each takes 64 / HW column blocks, the lanes l = u, u + 16 (, u + 8, u + 24) of
// k_exp_down2's tree with their blocks l and l + 32
template <int M, int R, int HW>
__device__ __forceinline__ void dnc5_core(const uint8_t* base, const float* const (&hk)[M], int g, float (*__restrict__ ps)[HW][128], float (&res)[M]) {
    static_assert((R == 2 || R == 4) && (HW == 16 || HW == 8), "R 2 or 4, HW 16 or 8");
    constexpr int NB = 64 / HW;
    const int tid = threadIdx.x, lane = tid & 31, u = tid >> 4, p = tid & 15, hs = lane & 16;
    const uint8_t* const cs = keep(base + DN_QS + (size_t) g * 128 + p * 8);
    const uint32_t* const cq = keep((const uint32_t*) (base + (size_t) g * 64) + p + (size_t) u * 32 * DNW);
    float t[M][NB / 2][8];
#pragma unroll
    for (int a = 0; a < NB; a += R) {
        float x0[M][R], x1[M][R];
        uint2 e[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int k = a + i, b = u + 16 * (k >> 1 & 1) + 8 * (k >> 2) + 32 * (k & 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* hb = hk[m] + 32 * b + 16 * (p & 1) + (p >> 1);   // the chain's units p and p + 16
                x0[m][i] = __ldg(hb) * 0x1p100f, x1[m][i] = __ldg(hb + 8) * 0x1p100f;
            }
            e[i] = __ldg((const uint2*) (cs + (size_t) b * LAT));
        }
        uint32_t left[R];
        int nm = 0;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            bool o0 = false, o1 = false;
#pragma unroll
            for (int m = 0; m < M; ++m) o0 |= x0[m][i] != 0.f, o1 |= x1[m][i] != 0.f;
            const uint32_t b0 = __ballot_sync(0xffffffffu, o0), b1 = __ballot_sync(0xffffffffu, o1);
            const uint32_t mlo = (b0 & 0xffffu) | (b1 << 16), mhi = (b0 >> 16) | (b1 & 0xffff0000u);
            left[i] = hs ? mhi : mlo;
            const int c0 = __popc(mlo), c1 = __popc(mhi);
            nm = max(nm, max(c0, c1));   // rounds: the fullest block's units, both halves
        }
        float s[M][R][8], x[M][R];
        uint32_t q[R];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) s[m][i][r] = 0.f;
        const auto next = [&]() {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int k = a + i, db = 16 * (k >> 1 & 1) + 8 * (k >> 2) + 32 * (k & 1);
                const int f = __ffs(left[i]), c = f ? f - 1 : 0;
                left[i] &= left[i] - 1;
                q[i] = __ldg(cq + 32 * db * DNW + ((c >> 1) + 16 * (c & 1)) * DNW);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float v = __shfl_sync(0xffffffffu, c & 16 ? x1[m][i] : x0[m][i], hs + (c & 15));
                    x[m][i] = f ? v : 0.f;
                }
            }
        };
        if (nm) next();
#pragma unroll 1
        for (int n = nm; n > 0; --n) {
            uint32_t w[R]; float y[M][R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                w[i] = q[i];
#pragma unroll
                for (int m = 0; m < M; ++m) y[m][i] = x[m][i];
            }
            if (n > 1) next();
#pragma unroll
            for (int i = 0; i < R; ++i) {
                float v[8];
                nib8_g(w[i], v);
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int r = 0; r < 8; ++r) s[m][i][r] = fmaf(v[r], y[m][i], s[m][i][r]);
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sc = __uint_as_float(((((r < 4 ? e[i].x : e[i].y) >> (8 * (r & 3))) & 0xff) + 26u) << 23);
#pragma unroll
                for (int m = 0; m < M; ++m)
                    if (i & 1) t[m][(a + i) >> 1][r] += s[m][i][r] * sc; else t[m][(a + i) >> 1][r] = s[m][i][r] * sc;
            }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r)
            if (NB == 4) ps[m][u][p * 8 + r] = t[m][0][r] + t[m][1][r];
            else ps[m][u][p * 8 + r] = (t[m][0][r] + t[m][1][r]) + (t[m][NB / 2 - 2][r] + t[m][NB / 2 - 1][r]);
    __syncthreads();
    if (tid >= 128) return;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a[2];
#pragma unroll
        for (int o = 0; o < 2; ++o)
            if (HW == 16) a[o] = ((ps[m][o][tid] + ps[m][8 + o][tid]) + (ps[m][4 + o][tid] + ps[m][12 + o][tid])) + ((ps[m][2 + o][tid] + ps[m][10 + o][tid]) + (ps[m][6 + o][tid] + ps[m][14 + o][tid]));
            else a[o] = (ps[m][o][tid] + ps[m][4 + o][tid]) + (ps[m][2 + o][tid] + ps[m][6 + o][tid]);
        res[m] = a[0] + a[1];
    }
}
// a window's experts that were not in VRAM (tiles of M picks): k_exp_up_W's and k_exp_dnc_W's arguments; the DOWN may lie in page-locked RAM
// (M5N_DN_DIRECT), where a round trip takes > 1 us: the lockstep counts most there. grids (tiles, FEC / 128) x 128 and (tiles, LAT / 128) x 256
template <int M>
__global__ void __launch_bounds__(128) k_exp_up5_W(PfExp E, const PfTile* __restrict__ tiles, const float* __restrict__ lat, float* __restrict__ eh) {
    __shared__ float4 xs[M][UPB * XQ];
    const PfTile tl = tiles[blockIdx.x];
    const int r0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * 32;
    const float* l[M];
    float* h[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int row = E.rows[tl.o0 + m];
        l[m] = lat + (size_t) (row / TK) * LAT, h[m] = eh + (size_t) row * FEC;
    }
    up4_x<M>(xs, l);
    up5_rows<M, M == 1 ? 2 : 1, false>(E.base[tl.u], xs, h, r0);
}
template <int M>
__global__ void __launch_bounds__(256) k_exp_dnc5_W(PfExp E, const PfTile* __restrict__ tiles, const float* __restrict__ eh, const float* __restrict__ wsel, float* __restrict__ ey) {
    __shared__ float ps[M][16][128];
    const PfTile tl = tiles[blockIdx.x];
    const int g = blockIdx.y;
    const float* hk[M];
    int row[M];
#pragma unroll
    for (int m = 0; m < M; ++m) row[m] = E.rows[tl.o0 + m], hk[m] = eh + (size_t) row[m] * FEC;
    float r[M];
    dnc5_core<M, 4, 16>(E.base[tl.u] + UP_QS + UP_SC, hk, g, ps, r);
    if (threadIdx.x < 128)
#pragma unroll
        for (int m = 0; m < M; ++m) ey[(size_t) row[m] * LAT + 128 * g + threadIdx.x] = r[m] * wsel[row[m]];
}


// ------------------------------------------------------------------ DOWN by columns with full warps: a lane 8 rows, a warp 256 rows of ONE lane l of k_exp_down2's
// tree (its column blocks l and l + 32 in lockstep), so every lane needs the same columns: no lane waits for another half warp's fuller
// block, and a unit costs 33 instead of 50 instructions. 32 warps a block of threads, then 256 threads add the 32 lanes' parts in the
// tree's order: the same bits. grid (LAT / 256, picks) x 1024
template <int M>
__device__ __forceinline__ void dnc6_core(const uint8_t* base, const float* const (&hk)[M], int g, float (*__restrict__ ps)[32][256], float (&res)[M]) {
    const int tid = threadIdx.x, p = tid & 31, l = tid >> 5;
    const uint32_t* const cq = keep((const uint32_t*) (base + (size_t) g * 128) + p + (size_t) l * 32 * DNW);
    float x[M][2];
    uint2 e[2];
    uint32_t left[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = l + 32 * i;
#pragma unroll
        for (int m = 0; m < M; ++m) x[m][i] = __ldg(hk[m] + 32 * b + 16 * (p & 1) + (p >> 1)) * 0x1p100f;   // lane p: the chain's p-th unit
        e[i] = __ldg((const uint2*) (base + DN_QS + (size_t) b * LAT + (size_t) g * 256) + p);
    }
    int n = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        bool o = false;
#pragma unroll
        for (int m = 0; m < M; ++m) o |= x[m][i] != 0.f;
        left[i] = __ballot_sync(0xffffffffu, o);
        n = max(n, (int) __popc(left[i]));
    }
    float s[M][2][8], y[M][2];
    uint32_t q[2];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) s[m][i][r] = 0.f;
    const auto next = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int f = __ffs(left[i]), c = f ? f - 1 : 0;
            left[i] &= left[i] - 1;
            q[i] = __ldg(cq + 32 * 32 * i * DNW + ((c >> 1) + 16 * (c & 1)) * DNW);
#pragma unroll
            for (int m = 0; m < M; ++m) { const float v = __shfl_sync(0xffffffffu, x[m][i], c); y[m][i] = f ? v : 0.f; }
        }
    };
    if (n) next();
#pragma unroll 1
    for (; n > 0; --n) {
        uint32_t w[2]; float z[M][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = q[i];
#pragma unroll
            for (int m = 0; m < M; ++m) z[m][i] = y[m][i];
        }
        if (n > 1) next();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float v[8];
            nib8_g(w[i], v);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) s[m][i][r] = fmaf(v[r], z[m][i], s[m][i][r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sc[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) sc[i] = __uint_as_float(((((r < 4 ? e[i].x : e[i].y) >> (8 * (r & 3))) & 0xff) + 26u) << 23);
#pragma unroll
        for (int m = 0; m < M; ++m) ps[m][l][p * 8 + r] = fmaf(s[m][1][r], sc[1], s[m][0][r] * sc[0]);   // (a scale is a power of two: the products are exact)
    }
    __syncthreads();
    if (tid >= 256) return;
#pragma unroll
    for (int m = 0; m < M; ++m) {   // warp_sum's order: 16, 8, 4, 2, 1 apart
        float a[2];
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            float b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float c[2];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int u = o + 2 * j + 4 * k;
                    c[k] = (ps[m][u][tid] + ps[m][u + 16][tid]) + (ps[m][u + 8][tid] + ps[m][u + 24][tid]);
                }
                b[j] = c[0] + c[1];
            }
            a[o] = b[0] + b[1];
        }
        res[m] = a[0] + a[1];
    }
}
__global__ void __launch_bounds__(1024) k_exp_dnc6(ExpSet P, const float* __restrict__ h, const float* __restrict__ wsel, float* __restrict__ y) {
    __shared__ float ps[1][32][256];
    const int k = (int) ((P.km >> (4 * blockIdx.y)) & 15ull), g = blockIdx.x;
    if (P.dslot && P.dmiss[k] != P.pass) return;
    const uint8_t* base = (P.dslot ? P.pool + (size_t) P.dslot[k] * HALF_EXP : pick(P, k)) + UP_QS + UP_SC;
    const float* const hk[1] = {h + (size_t) k * FEC};
    float r[1];
    dnc6_core<1>(base, hk, g, ps, r);
    if (threadIdx.x < 256) y[(size_t) k * LAT + 256 * g + threadIdx.x] = r[0] * wsel[k];
}
// k_exp_dnc_M's arguments. P2: 0: the picks with an expert of their own; 1: the pairs (32 KB of shared memory a pick)
template <int M>
__global__ void __launch_bounds__(1024) k_exp_dnc6_M(const int* __restrict__ sel, const int* __restrict__ dslot, const int* __restrict__ dmiss, int np,
                                                    const uint8_t* __restrict__ pool, const float* __restrict__ eh, const float* __restrict__ wsel, float* __restrict__ ey) {
    __shared__ float ps[1][32][256];
    const int i = blockIdx.y, g = blockIdx.x;
    if (dmiss[i]) return;
    const uint8_t* base = pool + (size_t) dslot[i] * HALF_EXP + UP_QS + UP_SC;
    const float* const hk[1] = {eh + (size_t) i * FEC};
    float r[1];
    dnc6_core<1>(base, hk, g, ps, r);
    if (threadIdx.x < 256) ey[(size_t) i * LAT + 256 * g + threadIdx.x] = r[0] * wsel[i];
}

// ------------------------------------------------------------------ the dense products (Q8_0) with their loads a round ahead: k_mvTg loads a round of
// weights (16 columns of R rows a lane), waits and multiplies, so the memory rests while the SM computes and the other way round. Here the next round is
// asked for before this one is multiplied, the first one before x is staged; C columns known to the compiler: every address inside a group of rows is an
// immediate offset (k_mvTg spent a fifth of its instructions on them). k_mvTg's order of sums: the same bits. nrows a multiple of R
template <int T, int R, int C, class X>
__device__ __forceinline__ void mvTp_body(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int nrows, const X& stage, float4 (&xs4)[T][4][C / 16],
                                          float* __restrict__ y, int ldy, int act, int acc) {
    constexpr int NC16 = C / 16, NB = C / 32, NR = (NC16 + 31) / 32;
    constexpr bool PART = (NC16 & 31) != 0;   // (gwo, latent up: the last round is not all lanes')
    const int lane = threadIdx.x & 31, gs = (int) (gridDim.x * (blockDim.x >> 5)), g0 = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, G = (nrows + R - 1) / R;
    int n = g0 < G ? (G - 1 - g0) / gs + 1 : 0;   // this warp's groups of R rows
    const uint4* pw = keep((const uint4*) (Q + (size_t) g0 * (R * C)) + lane);
    const unsigned short* ps = keep((const unsigned short*) S + (size_t) g0 * (R * NB) + (lane >> 1));
    const size_t jw = (size_t) gs * (R * NC16), js = (size_t) gs * (R * NB);
    const bool lon = !PART || lane < (NC16 & 31);   // this lane has columns in the last round
    uint4 q1[R];
    unsigned short d1[R];   // (as loaded: a conversion here would wait for the load)
    const auto fetch = [&](int k) {   // round k of the group at pw, ps
        const bool on = !PART || k + 1 < NR || lon;
#pragma unroll
        for (int r = 0; r < R; ++r) q1[r] = on ? __ldg(pw + 32 * k + r * NC16) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int r = 0; r < R; ++r) d1[r] = on ? __ldg(ps + 16 * k + r * NB) : (unsigned short) 0;
    };
    if (n) fetch(0);
    stage();
    __syncthreads();
    int r0 = g0 * R;
#pragma unroll 1
    for (; n > 0; --n) {
        float s[R][T];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) s[r][t] = 0.f;
#pragma unroll
        for (int k = 0; k < NR; ++k) {
            uint4 q[R];
            unsigned short h[R];
            float e[R], f[R];
#pragma unroll
            for (int r = 0; r < R; ++r) q[r] = q1[r], h[r] = d1[r];
            if (k + 1 < NR) fetch(k + 1);
            else if (n > 1) pw += jw, ps += js, fetch(0);
#pragma unroll
            for (int r = 0; r < R; ++r) { const float d = __half2float(__ushort_as_half(h[r])); e[r] = d * 0.00390625f, f[r] = d * -32896.f; }
            const bool on = !PART || k + 1 < NR || lon;
            const float4* px = &xs4[0][0][lane + 32 * k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 xx[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xx[t] = on ? px[(t * 4 + i) * NC16] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                    const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        s[r][t] = fmaf(w0, xx[t].x, s[r][t]);
                        s[r][t] = fmaf(w1, xx[t].y, s[r][t]);
                        s[r][t] = fmaf(w2, xx[t].z, s[r][t]);
                        s[r][t] = fmaf(w3, xx[t].w, s[r][t]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(s[r][t]);
                if (lane == 0) {
                    if (act == 1) v = relu2c(v);
                    float* o = y + (size_t) t * ldy + r0 + r;
                    *o = acc ? *o + v : v;
                }
            }
        r0 += gs * R;
    }
}
template <int T, int R, int C>
__global__ void k_mvTp(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int nrows, const float* __restrict__ x, int ldx, float* __restrict__ y,
                       int ldy, int act, int acc) {
    __shared__ float4 xs4[T][4][C / 16];
    mvTp_body<T, R, C>(Q, S, nrows, [&] {
        for (int j = threadIdx.x; j < C / 4; j += blockDim.x)   // j = 4 c + i -> [i][c]
#pragma unroll
            for (int t = 0; t < T; ++t) xs4[t][j & 3][j >> 2] = __ldg((const float4*) (x + (size_t) t * ldx) + j);
    }, xs4, y, ldy, act, acc);
}

// k_mvTp for x too long for the shared memory (the dense FFN's DOWN, 6144 columns, windows of 3 and 4): every row of a warp over x's first half, then over its
// second; the sums wait in registers meanwhile. nrows <= G groups of R rows x the grid's warps
template <int T, int R, int C, int G>
__global__ void k_mvTp2(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int nrows, const float* __restrict__ x, int ldx, float* __restrict__ y,
                        int ldy, int act, int acc) {
    constexpr int NC16 = C / 16, NB = C / 32, HR = NC16 / 64, HC = NC16 / 2;   // HR rounds of 32 chunks a half
    static_assert(NC16 % 64 == 0, "whole rounds in both halves");
    __shared__ float4 xs4[T][4][HC];
    const int lane = threadIdx.x & 31, gs = (int) (gridDim.x * (blockDim.x >> 5)), g0 = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, NG = (nrows + R - 1) / R;
    const int n = g0 < NG ? (NG - 1 - g0) / gs + 1 : 0;
    const uint4* const pw = keep((const uint4*) (Q + (size_t) g0 * (R * C)) + lane);
    const unsigned short* const ps = keep((const unsigned short*) S + (size_t) g0 * (R * NB) + (lane >> 1));
    const size_t jw = (size_t) gs * (R * NC16), js = (size_t) gs * (R * NB);
    uint4 q1[R];
    unsigned short d1[R];
    const uint4* wa = pw;
    const unsigned short* sa = ps;
    const auto fetch = [&] {
#pragma unroll
        for (int r = 0; r < R; ++r) q1[r] = __ldg(wa + r * NC16);
#pragma unroll
        for (int r = 0; r < R; ++r) d1[r] = __ldg(sa + r * NB);
    };
    if (n) fetch();
    float s[G][R][T];
#pragma unroll
    for (int i = 0; i < G * R * T; ++i) s[0][0][i] = 0.f;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
        if (h2) __syncthreads();
        for (int j = threadIdx.x; j < 4 * HC; j += blockDim.x)
#pragma unroll
            for (int t = 0; t < T; ++t) xs4[t][j & 3][j >> 2] = __ldg((const float4*) (x + (size_t) t * ldx) + 4 * HC * h2 + j);
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= n) break;
#pragma unroll 1
            for (int k = 0; k < HR; ++k) {
                uint4 q[R];
                unsigned short h[R];
                float e[R], f[R];
#pragma unroll
                for (int r = 0; r < R; ++r) q[r] = q1[r], h[r] = d1[r];
                if (k + 1 < HR) wa += 32, sa += 16;
                else if (g + 1 < n) wa += jw - 32 * (HR - 1), sa += js - 16 * (HR - 1);
                else wa = pw + 32 * HR, sa = ps + 16 * HR;   // (the second half's first round; after it a load nobody reads)
                fetch();
#pragma unroll
                for (int r = 0; r < R; ++r) { const float d = __half2float(__ushort_as_half(h[r])); e[r] = d * 0.00390625f, f[r] = d * -32896.f; }
                const float4* const px = &xs4[0][0][lane + 32 * k];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 xx[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) xx[t] = px[(t * 4 + i) * HC];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t a = (i == 0 ? q[r].x : i == 1 ? q[r].y : i == 2 ? q[r].z : q[r].w) ^ 0x80808080u;
                        const float w0 = q8w(a, 0, e[r], f[r]), w1 = q8w(a, 1, e[r], f[r]), w2 = q8w(a, 2, e[r], f[r]), w3 = q8w(a, 3, e[r], f[r]);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            float& v = s[g][r][t];
                            v = fmaf(w0, xx[t].x, v);
                            v = fmaf(w1, xx[t].y, v);
                            v = fmaf(w2, xx[t].z, v);
                            v = fmaf(w3, xx[t].w, v);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= n) break;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = warp_sum(s[g][r][t]);
                const int row = (g0 + g * gs) * R + r;
                if (lane == 0 && row < nrows) {
                    if (act == 1) v = relu2c(v);
                    float* o = y + (size_t) t * ldy + row;
                    *o = acc ? *o + v : v;
                }
            }
    }
}

// ------------------------------------------------------------------ a head's whole recurrence in one launch: the conv, its l2 norms and the delta steps of T tokens. They
// were three launches (k_gdp_conv_T, k_l2n_T, k_gdp_core_T4), and in the last every one of a head's 64 rows read the same k and q from VRAM again; here they are in shared memory. The
// same operations in the same order: the same bits. csave / ssave: the states after each token but the last (window_keep never asks for that one). A head has four blocks (16 of its
// rows each), each with all of k and q; the outputs' norm goes to the output product (k_gwo_n), whose weights come meanwhile. Warps 0 - 2: k's rows, 3: q's, 4 and half of 5: this block's v's, the other half: decay and
// betas; 6 and 7: the delta steps. A block writes the conv state of one row of the four and of its v's, into cnew: the other blocks may still read the old one, k_gwo_n moves it. Grid (GHC, 4) x 256 threads
template <int T, bool L = false>   // L: the tokens and the steps as loops (little code)
__global__ void __launch_bounds__(256) k_gdp_step(float* __restrict__ S, const float* __restrict__ gy, const float* __restrict__ w, const float* __restrict__ cst,
                                                  float* __restrict__ cnew, const float* __restrict__ dtb, const float* __restrict__ A, float* __restrict__ go, float* __restrict__ csave,
                                                  float* __restrict__ ssave) {
    __shared__ float4 kq[T][GR + 1][GK / 4];
    __shared__ float vv[T][GR][GV / 4], gb[T][GR + 1];
    const int h = blockIdx.x, b = blockIdx.y, th = threadIdx.x, lane = th & 31, wp = th >> 5, jb = (th - 192) >> 2, part = th & 3;
    const size_t at = ((size_t) h * GV + b * (GV / 4) + jb) * GK + part * 32;
    float r[32];
    if (wp >= 6) load32_4(r, S + at);
    else if (wp < 4 || th < 128 + GR * GV / 4) {
        const int vi = th - 128, n = wp < 4 ? 4 : 1;   // (a v lane: one channel)
        const int base = wp < 3 ? GQ_C + (wp * GHC + h) * GK + lane : wp == 3 ? h * GK + lane : GQ_C + GKK_C + ((vi >> 4) * GHC + h) * GV + b * (GV / 4) + (vi & 15);
        const bool wr = wp >= 4 || wp == b;
        float v[4][T];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= n) break;
            const int ch = base + 32 * i;
            float s0 = cst[3 * ch], s1 = cst[3 * ch + 1], s2 = cst[3 * ch + 2];
            const float w0 = __ldg(w + 4 * ch), w1 = __ldg(w + 4 * ch + 1), w2 = __ldg(w + 4 * ch + 2), w3 = __ldg(w + 4 * ch + 3);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float xi = __ldg(gy + (size_t) t * GROWS_C + ch);
                float a = s0 * w0;
                a = fmaf(s1, w1, a);
                a = fmaf(s2, w2, a);
                a = fmaf(xi, w3, a);
                s0 = s1, s1 = s2, s2 = xi;
                v[i][t] = silu(a);
                if (t + 1 < T && wr) {
                    float* const sv = csave + (size_t) t * GCH_C * 3 + 3 * ch;
                    sv[0] = s0, sv[1] = s1, sv[2] = s2;
                }
            }
            if (wr) cnew[3 * ch] = s0, cnew[3 * ch + 1] = s1, cnew[3 * ch + 2] = s2;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (wp < 4) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = fmaf(v[i][t], v[i][t], ss);
                const float sc = 1.f / fmaxf(sqrtf(warp_sum(ss)), 1e-6f);
#pragma unroll
                for (int i = 0; i < 4; ++i) ((float*) kq[t][wp])[lane + 32 * i] = v[i][t] * sc;
            } else vv[t][vi >> 4][vi & 15] = v[0][t];
        }
    } else if (th - 176 < T * (GR + 1)) {
        const int t = (th - 176) / (GR + 1), s = (th - 176) % (GR + 1);
        const float x = gy[(size_t) t * GROWS_C + GCH_C + GZ_C + s * GHC + h];
        gb[t][s] = s < GR ? sigm(x) : expf(softplus(x + dtb[h]) * A[h]);
    }
    __syncthreads();
    if (wp < 6) return;
#pragma unroll (L ? 1 : T)
    for (int t = 0; t < T; ++t) {
        const float dec = gb[t][GR];
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] *= dec;
#pragma unroll (L ? 1 : GR + 1)
        for (int s = 0; s < GR + 1; ++s) {
            float k[32];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 u = kq[t][s][part * 8 + i];
                k[4 * i] = u.x, k[4 * i + 1] = u.y, k[4 * i + 2] = u.z, k[4 * i + 3] = u.w;
            }
            const float sk = dot32_4(r, k);
            if (s == GR) {
                if (part == 0) go[(size_t) t * GZ_C + h * GV + b * (GV / 4) + jb] = sk * rsqrtf((float) GK);
                break;
            }
            const float d = (vv[t][s][jb] - sk) * gb[t][s];
#pragma unroll
            for (int i = 0; i < 32; ++i) r[i] = fmaf(k[i], d, r[i]);
        }
        store32_4((t + 1 < T ? ssave + (size_t) t * GHC * GV * GK : S) + at, r);
    }
}
// the outputs' gate and norm (k_gdp_out_T) while the output product's first weights are on their way, then the product (k_mvTp)
template <int T, int R>
__global__ void k_gwo_n(const int8_t* __restrict__ Q, const uint16_t* __restrict__ S, int nrows, const float* __restrict__ go, const float* __restrict__ gy,
                        const float* __restrict__ nw, float eps, float* __restrict__ y, int ldy, float* __restrict__ cst, const float* __restrict__ cnew) {
    __shared__ float4 xs4[T][4][GZ_C / 16];
    const int me = blockIdx.x * blockDim.x + threadIdx.x;
    if (me < GCH_C * 3 / 4) ((float4*) cst)[me] = __ldg((const float4*) cnew + me);   // (the conv state of k_gdp_step)
    mvTp_body<T, R, GZ_C>(Q, S, nrows, [&] {
        const int lane = threadIdx.x & 31;
        for (int q = threadIdx.x >> 5; q < T * GHC; q += blockDim.x >> 5) {   // a warp a head of a token
            const int t = q / GHC, i0 = (q % GHC) * GV + lane;
            const float *o = go + (size_t) t * GZ_C + i0, *z = gy + (size_t) t * GROWS_C + GCH_C + i0;
            const float a = __ldg(o) * silu(__ldg(z)), b = __ldg(o + 32) * silu(__ldg(z + 32));
            const float sc = rsqrtf(warp_sum(fmaf(b, b, a * a)) / GV + eps);
            const auto put = [&](int i, float v) { ((float*) &xs4[t][(i >> 2) & 3][i >> 4])[i & 3] = v; };
            put(i0, a * sc * __ldg(nw + i0));
            put(i0 + 32, b * sc * __ldg(nw + i0 + 32));
        }
    }, xs4, y, ldy, 0, 0);
}

// ------------------------------------------------------------------ the largest logit of each of a window's rows: k_argmax_p and k_argmax_f for all of them at once
__global__ void __launch_bounds__(256) k_argmax_pT(const float* __restrict__ l, int n, float* __restrict__ part) {   // grid (AMB, T)
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int per = (n + AMB - 1) / AMB, i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float* const p = l + (size_t) blockIdx.y * n;
    float v = -INFINITY;
    int idx = i0;
    for (int i = i0 + (int) threadIdx.x; i < i1; i += blockDim.x) {
        const float u = __ldg(p + i);
        if (u > v) v = u, idx = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i)
            if (bv[i] > v || (bv[i] == v && bi[i] < idx)) v = bv[i], idx = bi[i];
        float* const o = part + 2 * (blockIdx.y * AMB + blockIdx.x);
        o[0] = v, o[1] = __int_as_float(idx);
    }
}
__global__ void k_argmax_fT(const float* __restrict__ part, int base, float* __restrict__ out) {   // grid T x 32 threads
    const int lane = threadIdx.x;
    part += 2 * blockIdx.x * AMB;
    float v = part[2 * lane];
    int idx = __float_as_int(part[2 * lane + 1]);
    for (int j = lane + 32; j < AMB; j += 32) {
        const float v2 = part[2 * j];
        const int i2 = __float_as_int(part[2 * j + 1]);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    if (lane == 0) out[2 * blockIdx.x] = v, out[2 * blockIdx.x + 1] = __int_as_float(base + idx);
}
// ------------------------------------------------------------------ k_router3's picks, weights and slots of T tokens with a sort instead of ten rounds: a warp
// sorts its 32 values (the larger first, then the lower index), then four times half of the warps take the better 16 of their own and another's. Grid T x NE
__device__ __forceinline__ unsigned long long k_better(unsigned long long k, int m, int top) {   // lanes whose bit `top` is clear keep the better of a pair (l, l ^ m)
    const unsigned long long o = __shfl_xor_sync(0xffffffffu, k, m);
    return ((threadIdx.x & top) == 0) == (k > o) ? k : o;
}
__global__ void __launch_bounds__(NE) k_router4_T(const float* __restrict__ logit, const float* __restrict__ bias, float scale, int* __restrict__ sel,
                                                  float* __restrict__ wsel, int* hsel, const volatile int* tab, int* dslot, int* dmiss) {
    __shared__ unsigned long long cand[NE / 32][16];
    __shared__ float sg[NE], pw[TK];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, at = blockIdx.x * TK;
    const float own = sigm(logit[(size_t) blockIdx.x * NE + t]);
    sg[t] = own;
    unsigned long long k = (unsigned long long) ord_key(own + bias[t]) << 32 | (uint32_t) ~t;
#pragma unroll
    for (int b = 1; b <= 16; b <<= 1) {
        k = k_better(k, 2 * b - 1, b);
#pragma unroll
        for (int j = b >> 1; j; j >>= 1) k = k_better(k, j, j);
    }
#pragma unroll
    for (int d = NE / 64; d; d >>= 1) {   // 8, 4, 2, 1: warps d .. 2 d - 1 give theirs away
        if (w < 2 * d && lane < 16) cand[w][lane] = k;
        __syncthreads();
        if (w < d) {
            const unsigned long long o = lane < 16 ? cand[w + d][15 - lane] : 0ull;
            if (lane < 16 && o > k) k = o;
#pragma unroll
            for (int j = 8; j; j >>= 1) k = k_better(k, j, j);
        }
    }
    if (w) return;
    const int e = (int) ~(uint32_t) k;
    const bool mine = lane < TK;
    float p = 0.f;
    if (mine) {
        const int sl = tab[e];
        p = sg[e], pw[lane] = p;
        hsel[at + lane] = e, sel[at + lane] = e;
        dslot[at + lane] = sl < 0 ? 0 : sl, dmiss[at + lane] = sl < 0;
    }
    __syncwarp();
    float s = 0.f;
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < TK; ++i) s += pw[i];
        s = fmaxf(s, 6.103515625e-5f);
    }
    s = __shfl_sync(0xffffffffu, s, 0);
    if (mine) wsel[at + lane] = p / s * scale;
}

// ------------------------------------------------------------------ less code (M5N_LC). An SM keeps 128 KB of code. A verify window's MoE block with missing experts had 148 KB of it, and
// then every launch fetches its code anew: su, sd and lup of a block 52.5 -> 71.5 us (bench/mb_cold.cu). So the recurrence's tokens and steps are loops (k_gdp_step<T, true>) and one kernel
// does the picks in VRAM and the host's tiles: the same operations in the same order, the same bits. (The dense products as one kernel with loops: 2 to 8 us slower each, not kept)
// k_exp_up5_M for the picks in VRAM (the graph: sel, dslot, dmiss, np) and for the host's tiles (the others, their halves at E.base): the same code. grid (FEC / 128, picks or tiles) x 128
struct ExpArg {
    const int *sel = nullptr, *dslot = nullptr, *dmiss = nullptr;
    const uint8_t* pool = nullptr;
    PfExp E{};
    const PfTile* tiles = nullptr;
    int np = 0;
};
template <int R1, int R2, bool L>
__global__ void __launch_bounds__(128) k_exp_up6(const ExpArg a, const float* __restrict__ lat, float* __restrict__ eh) {
    __shared__ float4 xs[2][UPB * XQ];
    const int i = blockIdx.y, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    const uint8_t* base;
    int p0 = i, p1 = -1;
    if (a.tiles) {
        const PfTile tl = a.tiles[i];
        base = a.E.base[tl.u], p0 = a.E.rows[tl.o0];
        if (tl.n > 1) p1 = a.E.rows[tl.o0 + 1];
    } else {
        if (a.dmiss[i]) return;
        const unsigned long long m = same_picks(a.sel, a.np, i);
        if (__popcll(m & ((1ull << i) - 1)) & 1) return;
        p1 = __ffsll(m & ~((2ull << i) - 1)) - 1;
        base = a.pool + (size_t) a.dslot[i] * HALF_EXP;
    }
    if (p1 < 0) {
        const float* const l[1] = {lat + (size_t) (p0 / TK) * LAT};
        float* const h[1] = {eh + (size_t) p0 * FEC};
        float4 (&x1)[1][UPB * XQ] = *(float4 (*)[1][UPB * XQ]) xs;
        up4_x<1>(x1, l);
        up5_rows<1, R1, L>(base, x1, h, r0);
    } else {
        const float* const l[2] = {lat + (size_t) (p0 / TK) * LAT, lat + (size_t) (p1 / TK) * LAT};
        float* const h[2] = {eh + (size_t) p0 * FEC, eh + (size_t) p1 * FEC};
        up4_x<2>(xs, l);
        up5_rows<2, R2, L>(base, xs, h, r0);
    }
}
// k_exp_dnc6_M the same way, a pick a block row (tiles of one pick; the host's pairs, whose DOWN may come from RAM and is read once, stay with k_exp_dnc5_W<2>: 64 KB of shared memory here). grid (LAT / 256, picks or tiles) x 1024
__global__ void __launch_bounds__(1024) k_exp_dnc7(const ExpArg a, const float* __restrict__ eh, const float* __restrict__ wsel, float* __restrict__ ey) {
    __shared__ float ps[1][32][256];
    const int i = blockIdx.y, g = blockIdx.x;
    int row = i;
    const uint8_t* base;
    if (a.tiles) {
        const PfTile tl = a.tiles[i];
        base = a.E.base[tl.u], row = a.E.rows[tl.o0];
    } else {
        if (a.dmiss[i]) return;
        base = a.pool + (size_t) a.dslot[i] * HALF_EXP;
    }
    const float* const hk[1] = {eh + (size_t) row * FEC};
    float r[1];
    dnc6_core<1>(base + UP_QS + UP_SC, hk, g, ps, r);
    if (threadIdx.x < 256) ey[(size_t) row * LAT + 256 * g + threadIdx.x] = r[0] * wsel[row];
}

}  // namespace m5n
