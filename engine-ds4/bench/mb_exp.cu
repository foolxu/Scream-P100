// mb_exp.cu (22 Dec 2026): the experts of one written token on one P100: k_exp_gu / k_exp_dn (many small blocks, each loading its tables)
// against one wave of big blocks that walk the rows of all picks. us a launch from 200 launches in a row; the largest difference.
//   nvcc -O3 -std=c++17 -arch=sm_60 -Isrc -o mb_exp bench/mb_exp.cu && ./mb_exp [PICKS=6]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ds4_kern.cuh"
using namespace ds4;
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)

// the 8 signs of a 7-bit code (bit 7: their parity) as sign bits of 4 f16 pairs
template <int SG> __device__ __forceinline__ uint4 signs(const uint4* sg, uint32_t c) {
    if (SG == 0) return sg[c];
    const uint32_t p = c | ((__popc(c) & 1) << 7);
    return make_uint4(((p << 15) & 0x8000u) | ((p << 30) & 0x80000000u), ((p << 13) & 0x8000u) | ((p << 28) & 0x80000000u),
                      ((p << 11) & 0x8000u) | ((p << 26) & 0x80000000u), ((p << 9) & 0x8000u) | ((p << 24) & 0x80000000u));
}
template <int TY, int SG> __device__ __forceinline__ float unit_dot(const uint4* cb, const uint4* sg, uint2 q, uint32_t a, float d, const __half2* x) {
    if (TY == TY_IQ2XS) {
        const uint32_t c[2] = {q.x, q.y};
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 m0 = cb[c[i] & 511], m1 = cb[(c[i] >> 16) & 511], g0 = signs<SG>(sg, (c[i] >> 9) & 127), g1 = signs<SG>(sg, c[i] >> 25);
            __half2 h = __hmul2(as_h2(m0.x ^ g0.x), x[8 * i]);
            h = __hfma2(as_h2(m0.y ^ g0.y), x[8 * i + 1], h), h = __hfma2(as_h2(m0.z ^ g0.z), x[8 * i + 2], h), h = __hfma2(as_h2(m0.w ^ g0.w), x[8 * i + 3], h);
            h = __hfma2(as_h2(m1.x ^ g1.x), x[8 * i + 4], h), h = __hfma2(as_h2(m1.y ^ g1.y), x[8 * i + 5], h);
            h = __hfma2(as_h2(m1.z ^ g1.z), x[8 * i + 6], h), h = __hfma2(as_h2(m1.w ^ g1.w), x[8 * i + 7], h);
            r = fmaf(h2sum(h), (float) (2 * ((a >> (4 * i)) & 15) + 1), r);
        }
        return r * (d * 0.125f);
    } else {
        const uint2* cb2 = (const uint2*) cb;
        const uint32_t c[2] = {q.x, q.y};
        __half2 h = as_h2(0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = c[i >> 1] >> (16 * (i & 1));
            const uint2 m0 = cb2[b & 255], m1 = cb2[(b >> 8) & 255];
            const uint4 g = signs<SG>(sg, (a >> (7 * i)) & 127);
            h = i ? __hfma2(as_h2(m0.x ^ g.x), x[4 * i], h) : __hmul2(as_h2(m0.x ^ g.x), x[0]);
            h = __hfma2(as_h2(m0.y ^ g.y), x[4 * i + 1], h), h = __hfma2(as_h2(m1.x ^ g.z), x[4 * i + 2], h), h = __hfma2(as_h2(m1.y ^ g.w), x[4 * i + 3], h);
        }
        return h2sum(h) * (d * 0.25f) * (float) (2 * (a >> 28) + 1);
    }
}
template <int TY> __device__ __forceinline__ void unit_load(const uint8_t* half, const ExpMat& m, size_t row, int u, uint2& c, uint32_t& a, float& d) {
    const size_t k = row * m.sb + (u >> 3);
    const int j = u & 7;
    c = __ldg((const uint2*) (half + m.code + k * 64) + j);
    a = TY == TY_IQ2XS ? __ldg(half + m.aux + k * 8 + j) : __ldg((const uint32_t*) (half + m.aux + k * 32) + j);
    d = h16((const uint16_t*) (half + m.d) + k);
}
// a warp: row w, w + W, w + 2 W .. of the n x 1024 rows of all picks (W warps in all), gate and up side by side, 4 units a lane
template <int TY, int SG, int NT>
__global__ void __launch_bounds__(NT) k_gu2(const Job* __restrict__ jobs, int n, ExpMat G, ExpMat U, ExpTab X, const __half* __restrict__ xh,
                                            const float* __restrict__ xs, __half* __restrict__ h) {
    __shared__ uint4 cb[TabW<TY>::CB], sg[SG ? 1 : TabW<TY>::SG];
    const uint4* src = TY == TY_IQ2XS ? X.iq2 : (const uint4*) X.iq3;
    for (int i = threadIdx.x; i < TabW<TY>::CB; i += NT) cb[i] = __ldg(src + i);
    if (!SG) for (int i = threadIdx.x; i < TabW<TY>::SG; i += NT) sg[i] = __ldg(X.sgn + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * (NT / 32);
    int job = -1, tok = -1;
    Job J{};
    __half2 x[4][16];
    float sc = 0.f;
    for (int w = blockIdx.x * (NT / 32) + (threadIdx.x >> 5); w < n * FEC; w += W) {
        if (w / FEC != job) {
            job = w / FEC, J = jobs[job];
            if (J.t != tok) {
                tok = J.t, sc = xs[tok];
#pragma unroll
                for (int k = 0; k < 4; ++k) x_unit<TY>(xh + (size_t) tok * N + 32 * (lane + 32 * k), x[k]);
            }
        }
        const int r = w % FEC;
        uint2 c[8];
        uint32_t a[8];
        float d[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) unit_load<TY>(J.half, G, r, lane + 32 * k, c[2 * k], a[2 * k], d[2 * k]), unit_load<TY>(J.half, U, r, lane + 32 * k, c[2 * k + 1], a[2 * k + 1], d[2 * k + 1]);
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            g += unit_dot<TY, SG>(cb, sg, c[2 * k], a[2 * k], d[2 * k], x[k]), u += unit_dot<TY, SG>(cb, sg, c[2 * k + 1], a[2 * k + 1], d[2 * k + 1], x[k]);
#pragma unroll
        for (int o = 16; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o), u += __shfl_xor_sync(0xffffffffu, u, o);
        if (lane == 0) h[(size_t) J.pick * FEC + r] = __float2half_rn(swiglu(g * sc, u * sc) * HSC);
    }
}
// a warp: RP rows from RP w on, then RP W further ..; a lane one unit a row
template <int TY, int SG, int NT, int RP>
__global__ void __launch_bounds__(NT) k_dn2(const Job* __restrict__ jobs, int n, ExpMat D, ExpTab X, const __half* __restrict__ h, const float* __restrict__ wsel,
                                            float* __restrict__ y) {
    __shared__ uint4 cb[TabW<TY>::CB], sg[SG ? 1 : TabW<TY>::SG];
    const uint4* src = TY == TY_IQ2XS ? X.iq2 : (const uint4*) X.iq3;
    for (int i = threadIdx.x; i < TabW<TY>::CB; i += NT) cb[i] = __ldg(src + i);
    if (!SG) for (int i = threadIdx.x; i < TabW<TY>::SG; i += NT) sg[i] = __ldg(X.sgn + i);
    __syncthreads();
    const int lane = threadIdx.x & 31, W = gridDim.x * (NT / 32);
    int job = -1;
    Job J{};
    __half2 x[16];
    float wt = 0.f;
    for (int w = blockIdx.x * (NT / 32) + (threadIdx.x >> 5); w < n * (N / RP); w += W) {
        if (w / (N / RP) != job) job = w / (N / RP), J = jobs[job], wt = wsel[J.pick] * (1.f / HSC), x_unit<TY>(h + (size_t) J.pick * FEC + 32 * lane, x);
        const int r = w % (N / RP) * RP;
        uint2 c[RP];
        uint32_t a[RP];
        float d[RP], s[RP];
#pragma unroll
        for (int i = 0; i < RP; ++i) unit_load<TY>(J.half, D, r + i, lane, c[i], a[i], d[i]);
#pragma unroll
        for (int i = 0; i < RP; ++i) s[i] = unit_dot<TY, SG>(cb, sg, c[i], a[i], d[i], x);
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < RP; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], o);
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < RP; ++i) y[(size_t) J.pick * N + r + i] = s[i] * wt;
    }
}
int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 6, NE = argc > 2 ? atoi(argv[2]) : 64;   // experts in VRAM: 2400 lie over ~10 GB, as in the engine
    std::mt19937 rng(5);
    auto mat = [](size_t& at, int rows, int cols, bool iq3) {
        ExpMat m;
        m.sb = cols / 256;
        const size_t s = (size_t) rows * m.sb;
        m.code = at, m.aux = at + s * 64, m.d = m.aux + s * (iq3 ? 32 : 8), at = (m.d + s * 2 + 255) / 256 * 256;
        return m;
    };
    size_t hb = 0;
    const ExpMat G = mat(hb, FEC, N, false), U = mat(hb, FEC, N, false), D = mat(hb, N, FEC, true);
    std::vector<uint8_t> hh(hb * 4);   // four different ones, copied
    for (size_t i = 0; i < hh.size(); i += 4) *(uint32_t*) &hh[i] = rng();
    for (int e = 0; e < 4; ++e)
        for (const ExpMat* m : {&G, &U, &D})
            for (size_t i = 0; i < (size_t) (m == &D ? N : FEC) * m->sb; ++i) *(uint16_t*) &hh[e * hb + m->d + 2 * i] = 0x1400 + (rng() & 1023);
    uint8_t* dh;
    CK(cudaMalloc(&dh, hb * NE));
    for (int e = 0; e < NE; ++e) CK(cudaMemcpy(dh + e * hb, hh.data() + (e & 3) * hb, hb, cudaMemcpyHostToDevice));
    ExpTab X{};
    std::vector<uint16_t> tb(4096);
    for (auto& v : tb) v = 0x3c00 + (rng() & 1023);
    CK(cudaMalloc(&X.iq2, 8192)), CK(cudaMemcpy(X.iq2, tb.data(), 8192, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&X.iq3, 2048)), CK(cudaMemcpy(X.iq3, tb.data(), 2048, cudaMemcpyHostToDevice));
    std::vector<uint32_t> sn(512);
    for (uint32_t c = 0; c < 128; ++c) {
        const uint32_t p = c | ((uint32_t) (__builtin_popcount(c) & 1) << 7);
        for (int k = 0; k < 4; ++k) sn[4 * c + k] = ((p >> (2 * k) & 1) << 15) | ((p >> (2 * k + 1) & 1) << 31);
    }
    CK(cudaMalloc(&X.sgn, 2048)), CK(cudaMemcpy(X.sgn, sn.data(), 2048, cudaMemcpyHostToDevice));
    std::vector<uint16_t> x(N);
    for (auto& v : x) v = (rng() & 0x83ff) | 0x3000;
    __half *xh, *h;
    float *xs, *w, *y;
    Job* jb;
    CK(cudaMalloc(&xh, N * 2)), CK(cudaMemcpy(xh, x.data(), N * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xs, 4)), CK(cudaMalloc(&w, 4 * n)), CK(cudaMalloc(&h, (size_t) n * FEC * 2)), CK(cudaMalloc(&y, (size_t) n * N * 4));
    const float one = 0.02f;
    CK(cudaMemcpy(xs, &one, 4, cudaMemcpyHostToDevice));
    std::vector<float> ws(n, 0.2f);
    CK(cudaMemcpy(w, ws.data(), 4 * n, cudaMemcpyHostToDevice));
    std::vector<Job> js;
    for (int r = 0; r < 200; ++r)
        for (int i = 0; i < n; ++i) js.push_back({dh + (size_t) (r ? rng() % NE : i) * hb, i, 0});
    CK(cudaMalloc(&jb, js.size() * sizeof(Job))), CK(cudaMemcpy(jb, js.data(), js.size() * sizeof(Job), cudaMemcpyHostToDevice));
    auto byv = [&](Job* j) { Jobs v; for (int i = 0; i < n; ++i) v.j[i] = js[(size_t) (j - jb) + i]; return v; };
    std::vector<uint16_t> rh, gh((size_t) n * FEC);
    std::vector<float> ry, gy((size_t) n * N);
    auto run = [&](const char* name, bool gu, auto fn) {
        fn(jb), CK(cudaDeviceSynchronize()), CK(cudaGetLastError());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) fn(jb + (argc > 3 ? 1 : i) * n);   // a third argument: the same picks every time
        CK(cudaDeviceSynchronize());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        fn(jb), CK(cudaDeviceSynchronize());
        double df = 0, mx = 0;
        if (gu) {
            CK(cudaMemcpy(gh.data(), h, gh.size() * 2, cudaMemcpyDeviceToHost));
            if (rh.empty()) rh = gh;
            for (size_t i = 0; i < gh.size(); ++i) {
                const float a = __half2float(*(__half*) &gh[i]), b = __half2float(*(__half*) &rh[i]);
                df = std::max(df, (double) fabsf(a - b)), mx = std::max(mx, (double) fabsf(b));
            }
        } else {
            CK(cudaMemcpy(gy.data(), y, gy.size() * 4, cudaMemcpyDeviceToHost));
            if (ry.empty()) ry = gy;
            for (size_t i = 0; i < gy.size(); ++i) df = std::max(df, (double) fabsf(gy[i] - ry[i])), mx = std::max(mx, (double) fabsf(ry[i]));
        }
        printf("%-52s %7.1f us   diff %.1e of %.1e\n", name, us, df, mx);
    };
    printf("%d picks; gate + up %.1f MB, down %.1f MB\n", n, n * (double) D.code / 1e6, n * (double) (hb - D.code) / 1e6);
    run("gate, up: now", true, [&](Job* j) { k_exp_gu<TY_IQ2XS><<<dim3(FEC / 16, n), 256>>>(byv(j), G, U, X, xh, xs, h); });
    char nm[80];
    for (int B : {56, 112, 168, 224}) {
        sprintf(nm, "gate, up: %d blocks of 256, sign table", B), run(nm, true, [&](Job* j) { k_gu2<TY_IQ2XS, 0, 256><<<B, 256>>>(j, n, G, U, X, xh, xs, h); });
        sprintf(nm, "gate, up: %d blocks of 256, signs by arithmetic", B), run(nm, true, [&](Job* j) { k_gu2<TY_IQ2XS, 1, 256><<<B, 256>>>(j, n, G, U, X, xh, xs, h); });
    }
    for (int B : {56, 112}) sprintf(nm, "gate, up: %d blocks of 512, sign table", B), run(nm, true, [&](Job* j) { k_gu2<TY_IQ2XS, 0, 512><<<B, 512>>>(j, n, G, U, X, xh, xs, h); });
    run("gate, up: 56 blocks of 384, arithmetic", true, [&](Job* j) { k_gu2<TY_IQ2XS, 1, 384><<<56, 384>>>(j, n, G, U, X, xh, xs, h); });
    run("gate, up: 56 blocks of 512, arithmetic", true, [&](Job* j) { k_gu2<TY_IQ2XS, 1, 512><<<56, 512>>>(j, n, G, U, X, xh, xs, h); });
    run("gate, up: 56 blocks of 640, arithmetic", true, [&](Job* j) { k_gu2<TY_IQ2XS, 1, 640><<<56, 640>>>(j, n, G, U, X, xh, xs, h); });
    run("gate, up: 56 blocks of 768, arithmetic", true, [&](Job* j) { k_gu2<TY_IQ2XS, 1, 768><<<56, 768>>>(j, n, G, U, X, xh, xs, h); });
    run("down: 224 blocks of 256, 8 rows, arithmetic", false, [&](Job* j) { k_dn2<TY_IQ3XXS, 1, 256, 8><<<224, 256>>>(j, n, D, X, h, w, y); });
    run("down: 112 blocks of 512, 8 rows, arithmetic", false, [&](Job* j) { k_dn2<TY_IQ3XXS, 1, 512, 8><<<112, 512>>>(j, n, D, X, h, w, y); });
    run("down: 112 blocks of 512, 8 rows, sign table", false, [&](Job* j) { k_dn2<TY_IQ3XXS, 0, 512, 8><<<112, 512>>>(j, n, D, X, h, w, y); });
    run("down: now", false, [&](Job* j) { k_exp_dn<TY_IQ3XXS><<<dim3(N / 64, n), 256>>>(byv(j), D, X, h, w, y); });
    for (int B : {56, 112, 168, 224}) {
        sprintf(nm, "down: %d blocks of 256, 4 rows, sign table", B), run(nm, false, [&](Job* j) { k_dn2<TY_IQ3XXS, 0, 256, 4><<<B, 256>>>(j, n, D, X, h, w, y); });
        sprintf(nm, "down: %d blocks of 256, 4 rows, arithmetic", B), run(nm, false, [&](Job* j) { k_dn2<TY_IQ3XXS, 1, 256, 4><<<B, 256>>>(j, n, D, X, h, w, y); });
        sprintf(nm, "down: %d blocks of 256, 8 rows, sign table", B), run(nm, false, [&](Job* j) { k_dn2<TY_IQ3XXS, 0, 256, 8><<<B, 256>>>(j, n, D, X, h, w, y); });
    }
    return 0;
}
