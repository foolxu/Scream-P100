// mb_sector.cu (28 Dec 2026, 404 Engine): what a load costs that takes half of every 32-byte sector it touches. The experts' rows as the file has them (Q4_K: 8 superblocks of 144 bytes, a lane reads
// 2 x 16 bytes of its quarter; Q6_KX: 8 experts' pairs of rows of 208 bytes) against the same bytes laid out so that the 32 lanes of a load read 512 bytes in a row. 56 blocks of 16 warps, every
// warp takes random rows one after another; WORK: that many FFMAs a row pair behind the loads (0: loads only). Bytes: the weights, not the traffic.
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
__device__ __forceinline__ uint32_t mix32(uint32_t a) { a ^= a >> 15; a *= 0x2c1b3c6du; a ^= a >> 12; a *= 0x297a2d39u; a ^= a >> 15; return a; }
template <int K> __device__ __forceinline__ float eat(const int4 (&v)[K], float s) {
#pragma unroll
    for (int i = 0; i < K; ++i) s = fmaf(s, 1.0001f, __int_as_float(v[i].x)), s = fmaf(s, 1.0001f, __int_as_float(v[i].w));
    return s;
}
// PAT 0: Q4_K as it is, 1: whole sectors; 2: Q6_KX as it is, 3: whole sectors (the scales of both rows in one load)
template <int PAT, int WORK> __global__ void __launch_bounds__(512) k_sector(const char* q, unsigned* out, uint32_t rows, int its, uint32_t seed, unsigned z) {
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, k = ln >> 2, u = ln & 3;
    float s = 0.f;
#pragma unroll 1
    for (int i = 0; i < its; ++i) {
        if constexpr (PAT < 2) {
            const uint32_t r = mix32(seed + (uint32_t) (blockIdx.x * 16 + w) * 4096u + i) % (rows / 2);
            const char *a = q + (size_t) r * 1152, *b = a + (size_t) (rows / 2) * 1152;
            const char *ha = a + (PAT ? 16 * k : 144 * k), *hb = b + (PAT ? 16 * k : 144 * k), *la = a + (PAT ? 128 + 16 * ln : 144 * k + 16 + 32 * u), *lb = b + (PAT ? 128 + 16 * ln : 144 * k + 16 + 32 * u);
            constexpr int S = PAT ? 512 : 16;
            const int4 v[6] = {m2_ld4<0>(ha), m2_ld4<0>(la), m2_ld4<S>(la), m2_ld4<0>(hb), m2_ld4<0>(lb), m2_ld4<S>(lb)};
            s = eat(v, s);
        } else {
            const uint32_t r = mix32(seed + (uint32_t) (blockIdx.x * 16 + w) * 4096u + i) % 1024u, e = mix32(seed * 7u + (uint32_t) blockIdx.x * 8u + k + 977u * (i >> 5)) % (rows / 2048u);   // a pair of rows of eight experts
            const char* a = q + (size_t) e * (2048 * 208) + (size_t) r * 416;
            if constexpr (PAT == 2) {
                const char *lo = a + 32 * u, *hi = a + 128 + 16 * (u & 2), *sv = a + 192 + 4 * (u & 2);
                const int4 v[8] = {m2_ld4<0>(lo), m2_ld4<16>(lo), m2_ld4<0>(hi), m2_ld4<16>(hi), m2_ld4<208>(lo), m2_ld4<224>(lo), m2_ld4<208>(hi), m2_ld4<224>(hi)};
                const uint2 t = m2_ld2<0>(sv), t2 = m2_ld2<208>(sv);
                s = eat(v, s), s = fmaf(s, 1.0001f, __uint_as_float(t.x ^ t2.y));
            } else {
                const char *lo = a + 16 * u, *hi = a + 256 + 8 * (u & 2), *sv = a + 384 + 8 * (u & 2);
                const int4 v[9] = {m2_ld4<0>(lo), m2_ld4<64>(lo), m2_ld4<0>(hi), m2_ld4<32>(hi), m2_ld4<128>(lo), m2_ld4<192>(lo), m2_ld4<64>(hi), m2_ld4<96>(hi), m2_ld4<0>(sv)};
                s = eat(v, s);
            }
        }
#pragma unroll 64
        for (int j = 0; j < WORK; ++j) s = fmaf(s, 1.0001f, 0.5f);
    }
    if (__float_as_uint(s) == z) out[0] = 1;
}
template <int PAT, int WORK> static void one(Bench& B, const char* q, unsigned* o, uint32_t rows, const char* name) {
    constexpr int its = 60, R = 24; const double bytes = 56. * 16 * its * (PAT < 2 ? 2304. : 8 * 416.); std::vector<double> t;
    for (int r = 0; r < R; ++r) { const auto a = std::chrono::steady_clock::now(); k_sector<PAT, WORK><<<56, 512, 0, B.st>>>(q, o, rows, its, 1000003u * r + 17u, 0x7u); CK(cudaStreamSynchronize(B.st)); t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(t.begin(), t.end()); std::printf("%-34s work %3d: %7.1f us  %6.1f GB/s of weights\n", name, WORK, t[R / 2], bytes / (t[R / 2] - 6.) / 1e3);
}
int main() {
    Bench B; B.init(); unsigned* o = dz<unsigned>(64); const uint32_t rows = 256u * 256 * 8; const size_t n = std::max((size_t) rows * 1152, (size_t) (rows / 2048u) * 2048 * 208) + 4096; char* q = dz<char>(n);
    one<0, 0>(B, q, o, rows, "Q4_K rows as in the file"); one<1, 0>(B, q, o, rows, "Q4_K rows in whole sectors"); one<2, 0>(B, q, o, 256u * 2048 * 2, "Q6_KX rows as they are"); one<3, 0>(B, q, o, 256u * 2048 * 2, "Q6_KX rows in whole sectors");
    one<0, 384>(B, q, o, rows, "Q4_K rows as in the file"); one<1, 384>(B, q, o, rows, "Q4_K rows in whole sectors"); one<2, 512>(B, q, o, 256u * 2048 * 2, "Q6_KX rows as they are"); one<3, 512>(B, q, o, 256u * 2048 * 2, "Q6_KX rows in whole sectors");
}
