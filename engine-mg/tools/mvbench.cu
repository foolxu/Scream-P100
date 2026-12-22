// mvbench.cu (20 Dec 2026): times engine-mg's Q4_K mat-vec kernels alone on card 0, on random Q4_K matrices of the engine's shapes,
// and checks the candidates against k_mv2.
//   nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mvbench mvbench.cu ; ./mvbench [reps]
// k_mv3 (the candidate): a nibble goes straight into a float's mantissa with one LOP3 (w & mask | exponent), after a shift that puts the
// low nibbles at bits 16..19 (128 + q) and the high nibbles at bits 12..15 (2048 + q); sum (base + q) x by FMA and take base * sum(x)
// off at the end (the sums of x are made once a block). No byte_perm and no subtraction a value. x is staged with a pad of 4 floats
// after every 64 (16-byte aligned chunks), read as float4.
#include "mg_kern.cuh"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace mg;

namespace mg {
constexpr int PADC = 68;   // floats a padded 64-value chunk (k_mv3)

__device__ __forceinline__ float dot_q4k3(const uint8_t* __restrict__ b, int q, const float* xc, const float* ss) {
    const uint4 hd = __ldg((const uint4*) b);
    int sc0, m0, sc1, m1;
    q4k_scales(hd, q, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (hd.x & 0xFFFF);
    r1.x = (unsigned short) (hd.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    uint32_t w[8];
    *(uint4*) &w[0] = __ldg((const uint4*) (b + 16 + 32 * q));
    *(uint4*) &w[4] = __ldg((const uint4*) (b + 32 + 32 * q));
    const float* x0 = xc + PADC * q;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const uint32_t v = w[wi], l8 = v << 8, r8 = v >> 8, l16 = v << 16, r16 = v >> 16;
        const float4 xl = *(const float4*) (x0 + 4 * wi), xh = *(const float4*) (x0 + 32 + 4 * wi);
        // low nibbles (values 4wi + k): bits 0, 8, 16, 24 -> 16..19 of l16, l8, v, r8: 128 + q
        a0 = fmaf(__int_as_float((l16 & 0x000F0000u) | 0x43000000u), xl.x, a0);
        a0 = fmaf(__int_as_float((l8 & 0x000F0000u) | 0x43000000u), xl.y, a0);
        a0 = fmaf(__int_as_float((v & 0x000F0000u) | 0x43000000u), xl.z, a0);
        a0 = fmaf(__int_as_float((r8 & 0x000F0000u) | 0x43000000u), xl.w, a0);
        // high nibbles (values 32 + 4wi + k): bits 4, 12, 20, 28 -> 12..15 of l8, v, r8, r16: 2048 + q
        a1 = fmaf(__int_as_float((l8 & 0x0000F000u) | 0x45000000u), xh.x, a1);
        a1 = fmaf(__int_as_float((v & 0x0000F000u) | 0x45000000u), xh.y, a1);
        a1 = fmaf(__int_as_float((r8 & 0x0000F000u) | 0x45000000u), xh.z, a1);
        a1 = fmaf(__int_as_float((r16 & 0x0000F000u) | 0x45000000u), xh.w, a1);
    }
    const float s0 = ss[2 * q], s1 = ss[2 * q + 1];
    a0 = fmaf(-128.f, s0, a0);
    a1 = fmaf(-2048.f, s1, a1);
    return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
}
template <int WPB>
__global__ void __launch_bounds__(WPB * 32) k_mv3(const uint8_t* __restrict__ W, int nrows, int nb, const float* __restrict__ x,
                                                  float* __restrict__ y, int rpw) {
    extern __shared__ float sm[];
    float* xs = sm;                     // nb x 4 chunks of 68
    float* ss = sm + nb * 4 * PADC;     // nb x 8 sums
    const int n = nb * QK;
    for (int j = threadIdx.x; j < n / 4; j += blockDim.x) {
        const float4 v = __ldg((const float4*) x + j);
        const int i = 4 * j, o = i + 4 * (i >> 6);
        *(float4*) (xs + o) = v;
    }
    __syncthreads();
    for (int s = threadIdx.x; s < nb * 8; s += blockDim.x) {
        const float* p = xs + PADC * (s >> 1) + 32 * (s & 1);
        float a = 0.f;
#pragma unroll 8
        for (int l = 0; l < 32; ++l) a += p[l];
        ss[s] = a;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * WPB + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * nb * QB;
        float a = 0.f;
        for (int b = lane >> 2; b < nb; b += 8) a += dot_q4k3(row + (size_t) b * QB, q, xs + 4 * PADC * b, ss + 8 * b);
        a = warp_sum(a);
        if (lane == 0) y[r] = a;
    }
}
// k_mv4: k_mv2's math and order, but a lane's UNR superblocks' bytes are all loaded before any is used (more loads in flight a warp);
// XR (cross-row) 1: the next row's first superblocks are loaded while this row is computed
struct Q4L {
    uint4 h, w0, w1;
};
__device__ __forceinline__ Q4L q4_load(const uint8_t* __restrict__ b, int q) {
    Q4L L;
    L.h = __ldg((const uint4*) b);
    L.w0 = __ldg((const uint4*) (b + 16 + 32 * q));
    L.w1 = __ldg((const uint4*) (b + 32 + 32 * q));
    return L;
}
__device__ __forceinline__ float q4_dot(const Q4L& L, int q, const float* xc, const float* ss) {
    int sc0, m0, sc1, m1;
    q4k_scales(L.h, q, sc0, m0, sc1, m1);
    __half_raw r0, r1;
    r0.x = (unsigned short) (L.h.x & 0xFFFF);
    r1.x = (unsigned short) (L.h.x >> 16);
    const float d = __half2float(__half(r0)), dm = __half2float(__half(r1));
    const uint32_t w[8] = {L.w0.x, L.w0.y, L.w0.z, L.w0.w, L.w1.x, L.w1.y, L.w1.z, L.w1.w};
    const float* x0 = xc + 65 * q;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const float4 fl = u8x4(w[wi] & 0x0F0F0F0Fu), fh = u8x4((w[wi] >> 4) & 0x0F0F0F0Fu);
        const float lv[4] = {fl.x, fl.y, fl.z, fl.w}, hv[4] = {fh.x, fh.y, fh.z, fh.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a0 = fmaf(lv[j], x0[4 * wi + j], a0);
            a1 = fmaf(hv[j], x0[32 + 4 * wi + j], a1);
        }
    }
    return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * ss[2 * q] + m1 * ss[2 * q + 1]);
}
template <int WPB, int UNR>
__global__ void __launch_bounds__(WPB * 32) k_mv4(const uint8_t* __restrict__ W, int nrows, int nb, const float* __restrict__ x,
                                                  float* __restrict__ y, int rpw) {
    extern __shared__ float sm[];
    float* xs = sm;
    float* ss = sm + nb * 260;
    const int n = nb * QK;
    for (int j = threadIdx.x; j < n / 4; j += blockDim.x) {
        const float4 v = __ldg((const float4*) x + j);
        const int i = 4 * j, o = i + (i >> 6);
        xs[o] = v.x, xs[o + 1] = v.y, xs[o + 2] = v.z, xs[o + 3] = v.w;
    }
    __syncthreads();
    for (int s = threadIdx.x; s < nb * 8; s += blockDim.x) {
        const float* p = xs + 65 * (s >> 1) + 32 * (s & 1);
        float a = 0.f;
#pragma unroll 8
        for (int l = 0; l < 32; ++l) a += p[l];
        ss[s] = a;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * WPB + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * nb * QB;
        float a = 0.f;
        for (int b0 = lane >> 2; b0 < nb; b0 += 8 * UNR) {
            Q4L L[UNR];
#pragma unroll
            for (int u = 0; u < UNR; ++u)
                if (b0 + 8 * u < nb) L[u] = q4_load(row + (size_t) (b0 + 8 * u) * QB, q);
#pragma unroll
            for (int u = 0; u < UNR; ++u)
                if (b0 + 8 * u < nb) a += q4_dot(L[u], q, xs + 260 * (b0 + 8 * u), ss + 8 * (b0 + 8 * u));
        }
        a = warp_sum(a);
        if (lane == 0) y[r] = a;
    }
}
// the memory side alone: the same loads, the bytes xor-ed
template <int WPB>
__global__ void __launch_bounds__(WPB * 32) k_mvmem(const uint8_t* __restrict__ W, int nrows, int nb, float* __restrict__ y, int rpw) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.x * rpw + rr) * WPB + warp;
        if (r >= nrows) return;
        const uint8_t* row = W + (size_t) r * nb * QB;
        uint32_t a = 0;
        for (int b = lane >> 2; b < nb; b += 8) {
            const uint8_t* bb = row + (size_t) b * QB;
            const uint4 h = __ldg((const uint4*) bb), w0 = __ldg((const uint4*) (bb + 16 + 32 * q)), w1 = __ldg((const uint4*) (bb + 32 + 32 * q));
            a ^= h.x ^ h.y ^ w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w;
        }
        for (int o = 16; o; o >>= 1) a ^= __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) y[r] = (float) a;
    }
}
}  // namespace mg

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    CK(cudaSetDevice(0));
    struct Shape {
        const char* name;
        int rows, nb, wpb, rpw;
    } shapes[] = {{"qkvg", 2 * QC + 2 * HD, NBN, 8, 2}, {"o", N, NBO, 8, 4}, {"gu", 2 * FFC, NBN, 8, 4}, {"down", N, NBD, 32, 1}, {"head", VH, NBN, 8, 8}};
    uint64_t st = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() { st = st * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (st >> 33); };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (auto& s : shapes) {
        const size_t bytes = (size_t) s.rows * s.nb * QB;
        std::vector<uint8_t> h(bytes);
        for (size_t i = 0; i < bytes; i += 4) {
            const uint32_t v = rnd();
            std::memcpy(&h[i], &v, 4);
        }
        for (size_t b = 0; b < bytes; b += QB) {   // d, dmin: small positive halves
            const uint16_t d = 0x1C00 + (rnd() & 0x3FF), dm = 0x1800 + (rnd() & 0x3FF);
            std::memcpy(&h[b], &d, 2);
            std::memcpy(&h[b + 2], &dm, 2);
        }
        uint8_t* W;
        CK(cudaMalloc(&W, bytes));
        CK(cudaMemcpy(W, h.data(), bytes, cudaMemcpyHostToDevice));
        const int n = s.nb * QK;
        std::vector<float> hx(n);
        for (auto& v : hx) v = ((int) (rnd() % 20001) - 10000) / 5000.f;
        float *x, *y0, *y1;
        CK(cudaMalloc(&x, n * 4));
        CK(cudaMalloc(&y0, s.rows * 4));
        CK(cudaMalloc(&y1, s.rows * 4));
        CK(cudaMemcpy(x, hx.data(), n * 4, cudaMemcpyHostToDevice));
        auto time = [&](auto launch) {
            launch();
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) launch();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / reps;
        };
        auto grid = [&](int wpb, int rpw) { return (s.rows + wpb * rpw - 1) / (wpb * rpw); };
        const size_t sm2 = (size_t) s.nb * 1072, sm3 = (size_t) s.nb * (4 * PADC + 8) * 4;
        auto launch = [&](int k, int wpb, int g, int rpw) {
            auto go = [&](auto wc) {
                constexpr int WB = decltype(wc)::value;
                switch (k) {
                    case 0: k_mv2<WB, 0, 0><<<g, WB * 32, mv_smem(s.nb, 0)>>>(W, s.rows, s.nb, x, y0, rpw, nullptr, 0u); break;
                    case 1: k_mv16<WB, 0><<<g, WB * 32, mv16_smem(s.nb)>>>(W, s.rows, s.nb, x, y1, rpw); break;
                    case 2: k_mv2<WB, 0, 1><<<g, WB * 32, mv_smem(s.nb, 1)>>>(W, s.rows, s.nb, x, y1, rpw, nullptr, 0u); break;
                    default: k_mvmem<WB><<<g, WB * 32>>>(W, s.rows, s.nb, y1, rpw); break;
                }
            };
            if (wpb == 8) go(std::integral_constant<int, 8>{});
            else if (wpb == 16) go(std::integral_constant<int, 16>{});
            else go(std::integral_constant<int, 32>{});
        };
        std::printf("%-5s %6d x %2d (%.1f MB)\n", s.name, s.rows, s.nb, bytes / 1e6);
        for (int wpb : {8, 16, 32})
            for (int rpw : {1, 2, 4, 8}) {
                if ((size_t) wpb * rpw * 4 > (size_t) s.rows) continue;
                const int g = grid(wpb, rpw);
                const char* names[] = {"mv2", "mv16", "mv5", "loads"};
                float t[4];
                for (int k = 0; k < 4; ++k) t[k] = time([&]() { launch(k, wpb, g, rpw); });
                // mv3 and mv5 against mv2: relative rms of the rows
                std::vector<float> a(s.rows), b(s.rows);
                launch(0, wpb, g, rpw);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(a.data(), y0, s.rows * 4, cudaMemcpyDeviceToHost));
                double rr[2];
                for (int k = 1; k <= 2; ++k) {
                    launch(k, wpb, g, rpw);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(b.data(), y1, s.rows * 4, cudaMemcpyDeviceToHost));
                    double num = 0, den = 0;
                    for (int i = 0; i < s.rows; ++i) num += (double) (a[i] - b[i]) * (a[i] - b[i]), den += (double) a[i] * a[i];
                    rr[k - 1] = std::sqrt(num / den);
                }
                std::printf("  wpb %2d rpw %d:", wpb, rpw);
                for (int k = 0; k < 4; ++k) std::printf(" %s %6.1f us %4.0f GB/s |", names[k], t[k] * 1e3, bytes / t[k] / 1e6);
                std::printf(" rel rms mv16 %.1e mv5 %.1e\n", rr[0], rr[1]);
            }
        CK(cudaFree(W));
        CK(cudaFree(x));
        CK(cudaFree(y0));
        CK(cudaFree(y1));
    }
    return 0;
}
