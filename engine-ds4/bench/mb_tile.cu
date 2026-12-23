// mb_tile.cu (22 Dec 2026): what limits a chunk's tiled f16 products (k_gemm_half, k_moe) on one P100, and faster ways to run them.
// One tile kernel over the experts' formats with switches: PRE: the next step's global loads are issued before this step's products;
// DBL: two shared buffers, one barrier a step instead of two; ABL leaves one piece out (timing only, wrong answers): 1 products (their
// shared loads kept), 2 shared loads, 4 global loads, 8 decode and shared stores. Prints ms, TFLOPS and, for the whole ones, the
// largest difference from the first. FMT: 17 IQ2_XS, 18 IQ3_XXS, 39 MXFP4.
//   nvcc -O3 -std=c++17 -arch=sm_60 -DTY=39 -I../src -o mb_tile_39 mb_tile.cu && ./mb_tile_39 [PICKS=85] [NU=128]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
#ifndef FMT
#define FMT 39
#endif
struct Raw { uint4 c, a; float d; };
struct Tl { int u, o0, n, pad; };

template <int T_, int NT, int TP, int ROWS, int PRE, int DBL, int ABL>
__global__ void __launch_bounds__(NT) k_tile(const Tl* __restrict__ tiles, const uint8_t* const* __restrict__ base, ExpMat M, ExpTab X,
                                             const __half* __restrict__ xin, float* __restrict__ out, unsigned* sink) {
    constexpr int NS = N / 32, RT = ROWS > NT ? ROWS / NT : 1, FL = 8, WP = NT / 32, TL = TP / WP * 1, RL = ROWS / 32;   // a warp: TL tokens, a lane: RL rows
    __shared__ __align__(16) uint32_t ws[DBL + 1][16][ROWS + 4];
    __shared__ __align__(16) uint32_t xw[DBL + 1][16][TP + 4];
    __shared__ uint4 cb[TabW<T_>::CB], sg[TabW<T_>::SG + 1];
    tab_load<T_>(X, cb, sg);
    __syncthreads();
    const Tl tl = tiles[blockIdx.x];
    const uint8_t* half = base[tl.u];
    const int n0 = blockIdx.y * ROWS, tid = threadIdx.x, pg = tid >> 5, rc = (tid & 31) * 4;
    constexpr int XT = TP * 4 > NT ? TP * 4 / NT : 1;
    const bool minex = tid < TP * 4;
    const bool act = pg * TL < tl.n;
    const uint2* xr[XT];
#pragma unroll
    for (int j = 0; j < XT; ++j) {
        const int v = tid + j * NT, xp = v >> 2;
        xr[j] = xp < tl.n ? (const uint2*) (xin + (size_t) (tl.o0 + xp) * N) : nullptr;
    }
    const bool mine = tid < ROWS;   // a thread with weights to load
    Raw raw[RT];
    uint2 x0[XT], x1[XT];
    auto fetch = [&](int s) {
        const int j = s & 7;
        if (mine)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const size_t k = (size_t) (n0 + tid + r * NT) * M.sb + (s >> 3);
            if (T_ == TY_MXFP4) {
                raw[r].c = __ldg((const uint4*) (half + M.code + k * 128) + j);
                if (j == 0) *(uint2*) &raw[r].a = __ldg((const uint2*) (half + M.aux) + k);
            } else {
                *(uint2*) &raw[r].c = __ldg((const uint2*) (half + M.code + k * 64) + j);
                if (T_ == TY_IQ3XXS) raw[r].a.x = __ldg((const uint32_t*) (half + M.aux + k * 32) + j);
                if (j == 0) {
                    if (T_ == TY_IQ2XS) *(uint2*) &raw[r].a = __ldg((const uint2*) (half + M.aux) + k);
                    raw[r].d = h16((const uint16_t*) (half + M.d) + k);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < XT; ++v) {
            const int xk = (tid + v * NT) & 3;
            if (!xr[v]) x0[v] = x1[v] = make_uint2(0, 0);
            else if (T_ == TY_MXFP4) x0[v] = __ldg(xr[v] + 8 * s + xk), x1[v] = __ldg(xr[v] + 8 * s + 4 + xk);
            else {
                const uint4 q = __ldg((const uint4*) (xr[v] + 8 * s) + xk);
                x0[v] = make_uint2(q.x, q.y), x1[v] = make_uint2(q.z, q.w);
            }
        }
    };
    auto store = [&](int s) {   // the fetched step s into its buffer
        const int b = DBL ? s & 1 : 0, j = s & 7;
        if (mine)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            Unit<T_> q;
            q.c = raw[r].c;
            if (T_ == TY_IQ3XXS) q.a = raw[r].a.x, q.d = raw[r].d;
            else q.a = ((j < 4 ? raw[r].a.x : raw[r].a.y) >> (8 * (j & 3))) & 255, q.d = T_ == TY_MXFP4 ? 1.f : raw[r].d;
            uint32_t w[16];
            float s0, s1;
            q.decode(cb, sg, w, s0, s1);
            const __half2 h0 = __float2half2_rn(s0 * WSC), h1 = __float2half2_rn(s1 * WSC);
#pragma unroll
            for (int i = 0; i < 16; ++i) ws[b][i][tid + r * NT] = as_u32(__hmul2(as_h2(w[i]), i < 8 ? h0 : h1));
        }
        if (minex)
#pragma unroll
        for (int v = 0; v < XT; ++v) {
            const int xp = (tid + v * NT) >> 2, xk = (tid + v * NT) & 3;
            const uint2 a = x0[v], c = x1[v];
            uint32_t* o = &xw[b][4 * xk][xp];
            constexpr int ST = TP + 4;
            if (T_ == TY_MXFP4) {
                o[0] = (a.x & 0xffffu) | (c.x << 16), o[ST] = (a.x >> 16) | (c.x & 0xffff0000u);
                o[2 * ST] = (a.y & 0xffffu) | (c.y << 16), o[3 * ST] = (a.y >> 16) | (c.y & 0xffff0000u);
            } else o[0] = a.x, o[ST] = a.y, o[2 * ST] = c.x, o[3 * ST] = c.y;
        }
    };
    __half2 acc[TL][RL];
    float sum[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int j = 0; j < RL; ++j) acc[i][j] = as_h2(0u), sum[i][j] = 0.f;
    unsigned xs = 0;
    uint32_t ka[TL], kv[RL];
#pragma unroll
    for (int i = 0; i < TL; ++i) ka[i] = 0x30003000u + tid + i;
#pragma unroll
    for (int i = 0; i < RL; ++i) kv[i] = 0x34003000u + tid + i;
    fetch(0);
    if (DBL) store(0);
    for (int s = 0; s < NS; ++s) {
        const int b = DBL ? s & 1 : 0;
        const bool more = s + 1 < NS;
        __syncthreads();
        if (!DBL) {
            if (!(ABL & 8)) store(s);
            __syncthreads();
        }
        if (PRE && more && !(ABL & 4)) fetch(s + 1);
        if (act) {
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                uint32_t a[TL], v[RL];
                if (ABL & 2) {
#pragma unroll
                    for (int i = 0; i < TL; ++i) a[i] = ka[i];
#pragma unroll
                    for (int i = 0; i < RL; ++i) v[i] = kv[(i + kk) % RL];
                } else {
#pragma unroll
                    for (int i = 0; i < TL; i += 4) {
                        const uint4 q = *(const uint4*) &xw[b][kk][pg * TL + i];
                        a[i] = q.x, a[i + 1] = q.y, a[i + 2] = q.z, a[i + 3] = q.w;
                    }
#pragma unroll
                    for (int i = 0; i < RL; i += 4) {
                        const uint4 q = *(const uint4*) &ws[b][kk][rc + 32 * i];
                        v[i] = q.x, v[i + 1] = q.y, v[i + 2] = q.z, v[i + 3] = q.w;
                    }
                }
                if (ABL & 1) {
#pragma unroll
                    for (int i = 0; i < TL; ++i) xs ^= a[i];
#pragma unroll
                    for (int i = 0; i < RL; ++i) xs ^= v[i];
                } else
#pragma unroll
                    for (int i = 0; i < TL; ++i)
#pragma unroll
                        for (int j = 0; j < RL; ++j) acc[i][j] = __hfma2(as_h2(a[i]), as_h2(v[j]), acc[i][j]);
            }
            if ((s + 1) % FL == 0)
#pragma unroll
                for (int i = 0; i < TL; ++i)
#pragma unroll
                    for (int j = 0; j < RL; ++j) sum[i][j] += h2sum(acc[i][j]), acc[i][j] = as_h2(0u);
        }
        if (!PRE && more && !(ABL & 4)) fetch(s + 1);
        if (DBL && more && !(ABL & 8)) store(s + 1);
    }
    if (xs == 0x12345678u) sink[0] = xs;
    if (!act) return;
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int p = pg * TL + i;
        if (p >= tl.n) break;
        float4* o = (float4*) (out + (size_t) (tl.o0 + p) * FEC + n0 + rc);
#pragma unroll
        for (int j = 0; j < RL; j += 4) o[8 * j] = make_float4(sum[i][j], sum[i][j + 1], sum[i][j + 2], sum[i][j + 3]);
    }
}

int main(int argc, char** argv) {
    const int PK = argc > 1 ? atoi(argv[1]) : 85, NU = argc > 2 ? atoi(argv[2]) : 128;
    std::mt19937 rng(5);
    ExpMat M;
    M.sb = N / 256;
    const size_t sbs = (size_t) FEC * M.sb;
    M.code = 0;
    const size_t cw = sbs * (FMT == 39 ? 128 : 64), aw = sbs * (FMT == 18 ? 32 : 8);
    M.aux = cw, M.d = cw + aw;
    const size_t hb = (cw + aw + sbs * 2 + 255) / 256 * 256;
    std::vector<uint8_t> h(hb * NU);
    for (size_t i = 0; i < h.size(); i += 4) *(uint32_t*) &h[i] = rng();
    for (int u = 0; u < NU; ++u) {
        if (FMT == 39) for (size_t i = 0; i < aw; ++i) h[u * hb + M.aux + i] = 120 + (h[u * hb + M.aux + i] & 3);
        for (size_t i = 0; i < sbs; ++i) *(uint16_t*) &h[u * hb + M.d + 2 * i] = 0x1400 + (rng() & 1023);
    }
    uint8_t* dh;
    CK(cudaMalloc(&dh, h.size())), CK(cudaMemcpy(dh, h.data(), h.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> bp(NU);
    for (int u = 0; u < NU; ++u) bp[u] = dh + u * hb;
    const uint8_t** db;
    CK(cudaMalloc(&db, NU * 8)), CK(cudaMemcpy(db, bp.data(), NU * 8, cudaMemcpyHostToDevice));
    ExpTab X;
    std::vector<uint16_t> tb(8 * 512);
    for (auto& v : tb) v = 0x3c00 + (rng() & 1023);
    CK(cudaMalloc(&X.iq2, 8192)), CK(cudaMemcpy(X.iq2, tb.data(), 8192, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&X.iq3, 2048)), CK(cudaMemcpy(X.iq3, tb.data(), 2048, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&X.mx, 1024)), CK(cudaMemcpy(X.mx, tb.data(), 1024, cudaMemcpyHostToDevice));
    std::vector<uint32_t> sn(512);
    for (auto& v : sn) v = rng() & 0x80008000u;
    CK(cudaMalloc(&X.sgn, 2048)), CK(cudaMemcpy(X.sgn, sn.data(), 2048, cudaMemcpyHostToDevice));
    const size_t np = (size_t) PK * NU;
    std::vector<uint16_t> x(np * N);
    for (auto& v : x) v = (rng() & 0x83ff) | 0x3000;
    __half* dx;
    CK(cudaMalloc(&dx, x.size() * 2)), CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    float* out;
    unsigned* sink;
    CK(cudaMalloc(&out, np * FEC * 4)), CK(cudaMalloc(&sink, 4));
    Tl* dt;
    CK(cudaMalloc(&dt, np * sizeof(Tl)));
    std::vector<float> ref, got(np * FEC);
    const double gf = 2.0 * np * N * FEC / 1e9;
    printf("type %d: %d picks x %d experts, %.0f GFLOP\n", FMT, PK, NU, gf);
    auto run = [&](const char* name, int tp, int rows, int nt, auto fn, bool whole) {
        std::vector<Tl> t;
        for (int u = 0; u < NU; ++u)
            for (int o = 0; o < PK; o += tp) t.push_back({u, u * PK + o, std::min(tp, PK - o), 0});
        CK(cudaMemcpy(dt, t.data(), t.size() * sizeof(Tl), cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0, np * FEC * 4));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)), CK(cudaEventCreate(&b));
        float best = 1e9f;
        for (int r = 0; r < 4; ++r) {
            CK(cudaEventRecord(a));
            fn(dim3((unsigned) t.size(), FEC / rows), nt);
            CK(cudaEventRecord(b)), CK(cudaEventSynchronize(b)), CK(cudaGetLastError());
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            best = std::min(best, ms);
        }
        double d = 0, m = 0;
        if (whole) {
            CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
            if (ref.empty()) ref = got;
            for (size_t i = 0; i < got.size(); ++i) d = std::max(d, (double) fabsf(got[i] - ref[i])), m = std::max(m, (double) fabsf(ref[i]));
        }
        printf("%-44s %8.3f ms %6.2f TFLOPS", name, best, gf / best);
        whole ? printf("   diff %.1e of %.1e\n", d, m) : printf("\n");
    };
#define V(name, NT, TP, ROWS, PRE, DBL, ABL) \
    run(name, TP, ROWS, NT, [&](dim3 g, int nt) { k_tile<FMT, NT, TP, ROWS, PRE, DBL, ABL><<<g, nt>>>(dt, db, M, X, dx, out, sink); }, !(ABL));
#if SET == 2
    V("256 thr, 64 x 128 (8 tokens x 4 rows), PRE", 256, 64, 128, 1, 0, 0)
    V("  no products", 256, 64, 128, 1, 0, 1)
    V("  no shared loads", 256, 64, 128, 1, 0, 2)
    V("  no global loads", 256, 64, 128, 1, 0, 4)
    V("  no decode, no stores", 256, 64, 128, 1, 0, 12)
    V("128 thr, 32 x 128 (8 x 4), PRE", 128, 32, 128, 1, 0, 0)
    V("256 thr, 32 x 256 (4 x 8), PRE", 256, 32, 256, 1, 0, 0)
    V("128 thr, 16 x 256 (4 x 8), PRE", 128, 16, 256, 1, 0, 0)
    V("128 thr, 64 x 128 (16 x 4), PRE", 128, 64, 128, 1, 0, 0)
    V("512 thr, 128 x 128 (8 x 4), PRE", 512, 128, 128, 1, 0, 0)
    V("512 thr, 64 x 256 (4 x 8), PRE", 512, 64, 256, 1, 0, 0)
    return 0;
#endif
    V("256 thr, 64 x 256 (now)", 256, 64, 256, 0, 0, 0)
    V("  no products", 256, 64, 256, 0, 0, 1)
    V("  no shared loads", 256, 64, 256, 0, 0, 2)
    V("  no global loads", 256, 64, 256, 0, 0, 4)
    V("  no decode, no stores", 256, 64, 256, 0, 0, 12)
    V("256 thr, 64 x 256, PRE", 256, 64, 256, 1, 0, 0)
    V("128 thr, 32 x 256", 128, 32, 256, 0, 0, 0)
    V("128 thr, 32 x 256, PRE", 128, 32, 256, 1, 0, 0)
    V("256 thr, 64 x 128 (4 rows a lane), PRE", 256, 64, 128, 1, 0, 0)
#if FMT != 17
    V("256 thr, 64 x 256, PRE, DBL", 256, 64, 256, 1, 1, 0)
#endif
    V("128 thr, 32 x 256, PRE, DBL", 128, 32, 256, 1, 1, 0)
    V("256 thr, 64 x 128, PRE, DBL", 256, 64, 128, 1, 1, 0)
    return 0;
}
