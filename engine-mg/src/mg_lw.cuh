// mg_lw.cuh (30 Dec 2026): writing's product once more, for 1..8 tokens. k_lr's idea stays ("a lane is a row", IL32 weights, x broadcast from shared memory); what
// is new:
//   - the next quarter's weights are asked for before this quarter's are multiplied (the idea is Junk GPU Lab's: 404 Engine, https://github.com/junkgpulab/404-engine,
//     MIT, and its paper https://zenodo.org/records/25764960; the code here is written anew for this model. Thank you!);
//   - fewer instructions beside the HFMA2: one f16 chain of 16 a sub-block of 32 weights (k_lr: two of 8 and an f16 add), its halves added and widened in one
//     HADD2.F32, the header's scales and mins cut out four at a time and widened as f16 subnormals;
//   - a block an SM, all blocks on the card at once: an SM keeps one column part of x and goes through its rows.
// A token's bits do not depend on the window's size: the chains, the parts and their order are fixed.
#pragma once
#include "mg_lr.cuh"

namespace mg {

// the SMs of column part k (lw_b, mg_lr.cuh) begin at lw_s(nsm, nb, k): as many as its share of the columns
__host__ __device__ constexpr int lw_s(int nsm, int nb, int k) { return (2 * nsm * lw_b(nb, k) + nb) / (2 * nb); }

__device__ __forceinline__ uint4 ldnc(const uint4* p) {   // a weight's 16 bytes
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float lw_wide(half2 a) { return __half2float(__hadd(__low2half(a), __high2half(a))); }   // one HADD2.F32
// the factors of a superblock's two quarters 2 h, 2 h + 1 (h = 0, 1) from its header: D (scale of a sub-block's sum), E (minus its min), in the units of the
// f16 chains: low nibbles q 2^-24, high ones q 2^-20, x 2^S; the end's 2^(24 - S) (un) puts them right
struct LwF { float D[4], E[4]; };
__device__ __forceinline__ void lw_head(int h, const uint4& hd, LwF& f) {
    uint32_t sc, mn;
    if (h == 0) {
        sc = hd.y & 0x3F3F3F3Fu, mn = hd.z & 0x3F3F3F3Fu;
    } else {
        sc = (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u), mn = ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u);
    }
    const float2 dd = __half22float2(as_h2(hd.x));
    const float d = dd.x * 16777216.f, d16 = dd.x * 1048576.f, m = dd.y * -16777216.f;
    const float2 s02 = __half22float2(as_h2(sc & 0x00FF00FFu)), s13 = __half22float2(as_h2((sc >> 8) & 0x00FF00FFu));
    const float2 m02 = __half22float2(as_h2(mn & 0x00FF00FFu)), m13 = __half22float2(as_h2((mn >> 8) & 0x00FF00FFu));
    f.D[0] = d * s02.x, f.D[1] = d16 * s13.x, f.D[2] = d * s02.y, f.D[3] = d16 * s13.y;
    f.E[0] = m * m02.x, f.E[1] = m * m13.x, f.E[2] = m * m02.y, f.E[3] = m * m13.y;
}
// a quarter (64 columns) of RL rows a lane against TT tokens: w its words, xq its x (8 words of TT uint4), sv the 32-value sums, D / E its factors at [2 qq]
template <int TT, int RL>
__device__ __forceinline__ void lw_quarter(const uint4 (&w)[RL][2], const uint4* xq, const float2* sq, const LwF (&f)[RL], int qq, float (&s)[RL][TT]) {
    half2 h[RL][TT][2];
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        uint4 xv[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) xv[t] = xq[wi * TT + t];
        half2 v[RL][4];
#pragma unroll
        for (int r = 0; r < RL; ++r) {
            const uint4& a = w[r][wi >> 2];
            const uint32_t u = (wi & 3) == 0 ? a.x : (wi & 3) == 1 ? a.y : (wi & 3) == 2 ? a.z : a.w, z = u >> 8;
            v[r][0] = as_h2(u & 0x000F000Fu), v[r][1] = as_h2(z & 0x000F000Fu), v[r][2] = as_h2(u & 0x00F000F0u), v[r][3] = as_h2(z & 0x00F000F0u);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int r = 0; r < RL; ++r)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const half2 a = as_h2(k ? xv[t].y : xv[t].x), b = as_h2(k ? xv[t].w : xv[t].z);
                    h[r][t][0] = wi == 0 && k == 0 ? __hmul2(v[r][k], a) : __hfma2(v[r][k], a, h[r][t][0]);
                    h[r][t][1] = wi == 0 && k == 0 ? __hmul2(v[r][2 + k], b) : __hfma2(v[r][2 + k], b, h[r][t][1]);
                }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float2 sv = sq[t];
#pragma unroll
        for (int r = 0; r < RL; ++r) {
            float a = s[r][t];
            a = fmaf(f[r].D[2 * qq], lw_wide(h[r][t][0]), a);
            a = fmaf(f[r].D[2 * qq + 1], lw_wide(h[r][t][1]), a);
            a = fmaf(f[r].E[2 * qq], sv.x, a);
            s[r][t] = fmaf(f[r].E[2 * qq + 1], sv.y, a);
        }
    }
}
// one product: grid nsm blocks (an SM each) of WPB warps; y: [part][t][row] as k_lr's. Shared memory: lw_smem
inline size_t lw_smem(int nb, int TT) { return (size_t) ((nb + LWP - 1) / LWP) * TT * (32 * 16 + 4 * 8); }
template <int TT, int RL, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_lw(const uint4* __restrict__ W, int nrows, int nb, const uint4* __restrict__ xh, const float* __restrict__ ssn,
                                                 const float* __restrict__ un, float* __restrict__ y, int ldy, size_t segstride) {
    extern __shared__ __align__(16) uint4 lwsm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, me = blockIdx.x, nsm = gridDim.x;
    int k = 0;
#pragma unroll
    for (int i = 1; i < LWP; ++i) k += me >= lw_s(nsm, nb, i);
    const int bb = lw_b(nb, k), nbp = lw_b(nb, k + 1) - bb, s0 = lw_s(nsm, nb, k), M = lw_s(nsm, nb, k + 1) - s0;
    uint4* const xs = lwsm;                                   // [superblock][8 q + wi][token]
    float2* const s2 = (float2*) (xs + (size_t) nbp * TT * 32);   // [superblock][quarter][token]
    for (int i = tid; i < nbp * TT * 32; i += WPB * 32) xs[i] = __ldg(xh + ((size_t) (i % TT) * nb + bb) * 32 + i / TT);
    for (int i = tid; i < nbp * TT * 4; i += WPB * 32) s2[i] = __ldg((const float2*) ssn + ((size_t) (i % TT) * nb + bb) * 4 + i / TT);
    // this warp's units: RL groups of 32 rows each; unit u of the part: rows u RL .. of its SM u % M
    const int ng = nrows >> 5, nu = (ng + RL - 1) / RL, du = M * WPB;
    int u = me - s0 + M * warp;
    if (u >= nu) {
        __syncthreads();
        return;
    }
    const size_t gs = (size_t) nb * 9 * 32;   // a group's uint4s
    auto unit = [&](int v) { return W + (size_t) v * RL * gs + (size_t) bb * 9 * 32 + lane; };
    // a unit's groups; the last unit of a number of groups that RL does not divide: its first group in the place of those it has not (written twice, the same bits)
    uint32_t og[RL];
    auto groups = [&](int v) {
#pragma unroll
        for (int r = 0; r < RL; ++r) og[r] = r && v * RL + r < ng ? r * (uint32_t) gs : 0u;
    };
    auto row = [&](const uint4* p, int r) { return r ? p + og[r] : p; };
    groups(u);
    const uint4* p = unit(u);
    uint4 hd[RL], wa[RL][2], wb[RL][2];
#pragma unroll
    for (int r = 0; r < RL; ++r) hd[r] = ldnc(row(p, r)), wa[r][0] = ldnc(row(p, r) + 32), wa[r][1] = ldnc(row(p, r) + 64);
    __syncthreads();
    float s[RL][TT];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.f;
    int b = 0;
    for (;;) {
        // where the superblock after this one lies
        const bool last = b + 1 == nbp, more = u + du < nu;
        const uint4* const pn = !last ? p + 9 * 32 : unit(more ? u + du : u);
        const uint4* const xb = xs + (size_t) b * 32 * TT;
        const float2* const sb = s2 + (size_t) b * 4 * TT;
        LwF f[RL];
        uint4 hn[RL];
        // the superblock's halves; a loop from 5 tokens on: the code of a window's kernels has to fit near the SMs (mg_at1.cuh)
#pragma unroll (TT > 4 ? 1 : 2)
        for (int h = 0; h < 2; ++h) {
            const uint4 *const q = p + 128 * h, *const qn = h ? pn : p + 128;
#pragma unroll
            for (int r = 0; r < RL; ++r) lw_head(h, hd[r], f[r]);
#pragma unroll
            for (int r = 0; r < RL; ++r) wb[r][0] = ldnc(row(q, r) + 96), wb[r][1] = ldnc(row(q, r) + 128);
            if (RL > 1 && h && last && more) groups(u + du);   // (this unit's last weights are asked for)
            __syncwarp();
            lw_quarter<TT, RL>(wa, xb + 16 * TT * h, sb + 2 * TT * h, f, 0, s);
            if (h)
#pragma unroll
                for (int r = 0; r < RL; ++r) hn[r] = ldnc(row(pn, r));
#pragma unroll
            for (int r = 0; r < RL; ++r) wa[r][0] = ldnc(row(qn, r) + 32), wa[r][1] = ldnc(row(qn, r) + 64);
            __syncwarp();
            lw_quarter<TT, RL>(wb, xb + 8 * TT + 16 * TT * h, sb + TT + 2 * TT * h, f, 1, s);
        }
#pragma unroll
        for (int r = 0; r < RL; ++r) hd[r] = hn[r];
        p = pn, ++b;
        if (last) {
#pragma unroll
            for (int r = 0; r < RL; ++r)
#pragma unroll
                for (int t = 0; t < TT; ++t) y[(size_t) k * segstride + (size_t) t * ldy + (u * RL + (u * RL + r < ng ? r : 0)) * 32 + lane] = s[r][t] * un[k * WMAXB + t], s[r][t] = 0.f;
            if (!more) break;
            u += du, b = 0;
        }
    }
}

}  // namespace mg
