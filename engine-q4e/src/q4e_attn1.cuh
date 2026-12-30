// q4e_attn1.cuh (28 Dec 2026, 404 Engine; Q4E_ON=att1): the attention of a short context (every key read, no list, one tier) in one launch, made for a P100.
// k_w_attn_prep (q and k normed and turned, the new K / V rows written) and k_w_attn3p (the parts: a tile of 32 keys, 8 heads) took 6 + 22 us a layer at any window size. The new launch gives
// their bits: the same parts for k_w_attn3c / k_w_att_out, the same K / V rows. What is different:
//   - no wait between the two: every block norms the q it needs itself, and the block with the newest keys makes them itself; one block writes them for the windows to come;
//   - a tile is staged once for up to three tokens, not once a token; a warp has four heads of a token, so a key's value is widened once for four products, not once for each, and the
//     values V are read 8 a lane, 16 bytes at a time, not 2;
//   - fewer tiles than SMs: G blocks share a tile's heads and tokens (G as large as fits), so a short chat's 5 to 20 tiles keep the card busy.
// The rotations are the same in all layers of a graph: k_w_rot makes them once
#pragma once
#include "q4e_win.cuh"
namespace q4e {
// [t][32]: (cos, sin) of the window's places pos0 + t, as k_w_attn_prep makes them; one block of T x 32 threads
__global__ void k_w_rot(const int* ppos, float base, float2* rot) {
    const int t = threadIdx.x >> 5, p = threadIdx.x & 31;
    const float th = (float) rot_pos(ppos[0] + t, p, rot_tab()) * powf(base, -(float) (2 * p) / 64.f);
    float sn, cs;
    sincosf(th, &sn, &cs);
    rot[t * 32 + p] = make_float2(cs, sn);
}
// [t][32]: the turns of the places pos0 - 3 .. (a block of (T + 3) x 32 threads), for q4e_long.cuh: a new key of the index is turned at its block's first position, up to 3 before the window
__global__ void k_l_rot(const int* ppos, float base, float2* rot) {
    const int t = threadIdx.x >> 5, p = threadIdx.x & 31;
    const float th = (float) rot_pos(ppos[0] + t - 3, p, rot_tab()) * powf(base, -(float) (2 * p) / 64.f);
    float sn, cs;
    sincosf(th, &sn, &cs);
    rot[t * 32 + p] = make_float2(cs, sn);
}
template <int TT>
struct A1 {
    static constexpr int NG = (TT + 2) / 3, TB = (TT + NG - 1) / NG, NW = 2 * TB, NT = 32 * NW, U = (1024 + NT - 1) / NT;   // token groups, tokens and warps a block, 16-byte pieces of a tile a thread
};
// a lane's 8 values v (columns lane + 32 i of a vector of 256): k_w_attn_prep's norm (block_sum's order), weight and rotation
__device__ __forceinline__ void a1_norm(float (&v)[8], const float (&wn)[8], float2 r, float eps) {
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = __fmul_rn(v[i], v[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = __fadd_rn(s[i], __shfl_xor_sync(0xffffffffu, s[i], o));
    const float a = __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[4]), __fadd_rn(s[2], s[6])), __fadd_rn(__fadd_rn(s[1], s[5]), __fadd_rn(s[3], s[7])));
    const float n = rsqrtf(fmaf(a, 1.f / 256.f, eps));
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], n), wn[i]);
    const float x = v[0], y = v[1];
    v[0] = fmaf(x, r.x, -__fmul_rn(r.y, y));
    v[1] = fmaf(r.y, x, __fmul_rn(y, r.x));
}
// grid (ATT_G, A1::NG), block A1::NT
template <int TT>
__global__ void __launch_bounds__(A1<TT>::NT, 1) k_w_att1(const float* __restrict__ qkv, const float* __restrict__ qn, const float* __restrict__ kn, const float2* __restrict__ rot, __half* K, __half* V,
                                                          const int* __restrict__ ppos, float eps, float scale, float* __restrict__ part) {
    constexpr int NG = A1<TT>::NG, TB = A1<TT>::TB, NW = A1<TT>::NW, NT = A1<TT>::NT, U = A1<TT>::U, NK = (TT + NW - 1) / NW, KS = 260, VS = 264;   // KS, VS: halves a staged row (8- and 16-byte pieces, few bank conflicts)
    __shared__ __align__(16) uint32_t kvs[32 * VS / 2];
    __shared__ __align__(16) float qs[NW][4][256];
    __shared__ __align__(16) float4 es[NW][32];
    __half* const ks = (__half*) kvs;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, b = blockIdx.x, t0 = blockIdx.y * TB, t = t0 + (w >> 1), pos0 = ppos[0], nt = (pos0 + min(t0 + TB, TT) + 31) >> 5;   // nt: the tiles of the group's last token
    // which share of a tile's work: block b has tile b (and b + ATT_G ..); or, when there are fewer tiles, share g of G
    int tile = b, g = 0, G = 1;
    if (nt <= ATT_G) {
#pragma unroll
        for (int i = 2; i <= NW; ++i) G += nt * i <= ATT_G;                      // min(ATT_G / nt, NW)
#pragma unroll
        for (int i = 1; i <= NW; ++i) g += b >= nt * i;
        tile = b - g * nt;
    }
    if (g >= G) return;
    int wg = w;
    while (wg >= G) wg -= G;
    const bool mine = t < TT && wg == g, writer = blockIdx.y == NG - 1 && g == 0;
    const int nn = pos0 + t + 1;                                                 // the keys token t reads
    const float4* const q0 = (const float4*) (qkv + (size_t) t * 4608 + (w & 1) * 2048) + lane;
    float4 qr[8];
    float wn[8], m[4], l[4], acc[4][8];
    float2 rq = make_float2(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = make_float4(0.f, 0.f, 0.f, 0.f), wn[i] = 0.f;
    if (mine) {
#pragma unroll
        for (int i = 0; i < 8; ++i) qr[i] = q0[128 * (i >> 1) + 32 * (i & 1)], wn[i] = qn[32 * i + lane];
        rq = rot[t * 32 + lane];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        m[u] = -INFINITY, l[u] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[u][i] = 0.f;
    }
    int tl = tile;
    do {
        // the tile's rows: thread tid has pieces tid + NT m of its 1,024 (rows from pos0 on are what the last windows left there: not staged)
        uint4 kr[U], vr[U];
        const uint4 *kp = (const uint4*) (K + (size_t) tl * 8192) + tid, *vp = (const uint4*) (V + (size_t) tl * 8192) + tid;
        const bool last = NT * U == 1024 || tid < 1024 - NT * (U - 1);
#pragma unroll
        for (int i = 0; i < U; ++i) {
            kr[i] = vr[i] = make_uint4(0u, 0u, 0u, 0u);
            if (i < U - 1 || last) kr[i] = kp[NT * i], vr[i] = vp[NT * i];
        }
        __syncwarp();
        if (tl == tile && mine) {
            float4* o = (float4*) qs[w] + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[32 * i] = qr[i];
            __syncwarp();
            float* z = qs[w][0] + lane;
#pragma unroll 1
            for (int u = 0; u < 4; ++u, z += 256) {
                float v[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = z[32 * i];
                a1_norm(v, wn, rq, eps);
#pragma unroll
                for (int i = 0; i < 8; ++i) z[32 * i] = v[i];
            }
        }
        const int old = pos0 - 32 * tl - w, c = lane * 8;                        // the rows w + NW i below pos0 are staged
#pragma unroll
        for (int i = 0; i < U; ++i)
            if ((i < U - 1 || last) && old > NW * i) {
                __half* o = ks + (w + NW * i) * KS + c;
                *(uint2*) o = make_uint2(kr[i].x, kr[i].y), *(uint2*) (o + 4) = make_uint2(kr[i].z, kr[i].w);
            }
        // the window's own keys and values, by the block whose tile has them; one block writes them for the windows to come
        __half vh[NK][8];
#pragma unroll 1
        for (int n = 0; n < NK; ++n) {
            const int cc = n * NW + w, j = pos0 + cc - 32 * tl;
            if (cc >= TT || (unsigned) j >= 32u) continue;
            const float* p = qkv + (size_t) cc * 4608 + 4096 + lane;
            float kv[8], vv[8], wk[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) kv[i] = p[32 * i], vv[i] = p[256 + 32 * i], wk[i] = kn[32 * i + lane];
            a1_norm(kv, wk, rot[cc * 32 + lane], eps);
            __half *ko = K + (size_t) (pos0 + cc) * 256 + lane, *vo = V + (size_t) (pos0 + cc) * 256 + lane, *so = ks + j * KS + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half a = __float2half_rn(kv[i]), z = __float2half_rn(vv[i]);
                so[32 * i] = a;
                if (NK == 1 || n == 0) vh[0][i] = z;
                else vh[NK - 1][i] = z;
                if (writer) ko[32 * i] = a, vo[32 * i] = z;
            }
        }
        __syncthreads();
        const int jn = min(32, nn - 32 * tl);
        const bool go = mine && jn > 0;
        float fo[4] = {1.f, 1.f, 1.f, 1.f};
        if (go) {
            float sv[4] = {0.f, 0.f, 0.f, 0.f}, e4[4], mt[4], lt[4];
            const uint2* kq = (const uint2*) (ks + lane * KS);
            const float4* qp = (const float4*) qs[w];
#pragma unroll 2
            for (int d = 0; d < 64; ++d) {
                const float4 k = h4f(kq[d]);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float4 x = qp[64 * u + d];
                    sv[u] = fmaf(x.w, k.w, fmaf(x.z, k.z, fmaf(x.y, k.y, fmaf(x.x, k.x, sv[u]))));
                }
            }
            const bool in = lane < jn;
#pragma unroll
            for (int u = 0; u < 4; ++u) mt[u] = sv[u] = in ? __fmul_rn(sv[u], scale) : -INFINITY;
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int u = 0; u < 4; ++u) mt[u] = fmaxf(mt[u], __shfl_xor_sync(0xffffffffu, mt[u], o));
#pragma unroll
            for (int u = 0; u < 4; ++u) lt[u] = e4[u] = in ? __expf(sv[u] - mt[u]) : 0.f;
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int u = 0; u < 4; ++u) lt[u] = __fadd_rn(lt[u], __shfl_xor_sync(0xffffffffu, lt[u], o));
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float nm = fmaxf(m[u], mt[u]), fc = __expf(mt[u] - nm);
                fo[u] = __expf(m[u] - nm);
                l[u] = fmaf(l[u], fo[u], __fmul_rn(lt[u], fc));
                m[u] = nm;
                e4[u] = __fmul_rn(e4[u], fc);
            }
            es[w][lane] = make_float4(e4[0], e4[1], e4[2], e4[3]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < U; ++i)
            if ((i < U - 1 || last) && old > NW * i) *(uint4*) (ks + (w + NW * i) * VS + c) = vr[i];
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            const int cc = n * NW + w, j = pos0 + cc - 32 * tl;
            if (cc >= TT || (unsigned) j >= 32u) continue;
            __half* so = ks + j * VS + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) so[32 * i] = vh[n][i];
        }
        __syncthreads();
        if (go) {
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[u][i] = __fmul_rn(acc[u][i], fo[u]);
            const __half* vq = ks + 8 * lane;
            const float4* ep = es[w];
#pragma unroll 1
            for (int j = 0; j < jn; ++j, vq += VS, ++ep) {
                const float4 e = *ep;
                const uint4 r = *(const uint4*) vq;
                const float4 x = h4f(make_uint2(r.x, r.y)), y = h4f(make_uint2(r.z, r.w));
                const float v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, ee[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int u = 0; u < 4; ++u) acc[u][i] = fmaf(ee[u], v[i], acc[u][i]);
            }
        }
        tl += ATT_G;
        __syncthreads();
    } while (tl < nt);
    if (mine && 32 * tile < nn) {
        float* pp = part + (((size_t) t * ATT_G + tile) * 8 + 4 * (w & 1)) * 258;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float* o = pp + 258 * u;
#pragma unroll
            for (int i = 0; i < 8; i += 2) *(float2*) (o + 2 + 8 * lane + i) = make_float2(acc[u][i], acc[u][i + 1]);
            if (lane == 0) *(float2*) o = make_float2(m[u], l[u]);
        }
    }
}
}  // namespace q4e
