// mb_same.cu (28 Dec 2026, 404 Engine): 8 KB that every SM needs (a token's x, h): 16 warps a block, a load of 512 bytes each. All SMs in the same order, or each beginning at another place (ROT), or
// with copies for groups of SMs (GRP readers a copy). Clocks from a common start (globaltimer) until the block's last word is there: median, 90 %, last SM. Then the same behind K rows of 1 KB a warp
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
__device__ __forceinline__ unsigned gt() { unsigned c; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(c)); return c; }
__device__ __forceinline__ unsigned ck() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
template <int KIB> __global__ void __launch_bounds__(512) k_same(const char* q, unsigned* out, volatile unsigned* meet, unsigned want, int rot, int grp, unsigned z) {
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, b = blockIdx.x; __shared__ unsigned t0, t1[16];
    const char* const base = q + (size_t) (grp ? b / grp : 0) * 65536;
    if (threadIdx.x == 0) { atomicAdd((unsigned*) meet, 1u); while (*meet < want) {} }   // (all SMs are there)
    __syncthreads();
    if (threadIdx.x == 0) t0 = ck();
    __syncthreads();
    int4 v[KIB / 8]; const int pc = rot ? (w + rot * b) & 15 : w;
    m2_each<KIB / 8>([&](auto k) { v[decltype(k)::value] = m2_ld4<8192 * decltype(k)::value>(base + 512 * pc + 16 * ln); });
    unsigned s = 0;
#pragma unroll
    for (int k = 0; k < KIB / 8; ++k) s |= v[k].x;
    const uint32_t f = m5_here((int) s, z); __syncwarp();
    if (ln == 0) t1[w] = ck() + f;
    __syncthreads();
    if (threadIdx.x == 0) { unsigned m = 0; for (int i = 0; i < 16; ++i) m = max(m, t1[i] - t0); out[b] = m; }
}
template <int KIB> static void one(Bench& B, const char* q, unsigned* o, unsigned* meet, const char* nm, int blocks, int rot, int grp) {
    std::vector<unsigned> med, p90, last;
    for (int r = 0; r < 21; ++r) {
        CK(cudaMemset(meet, 0, 4)); CK(cudaDeviceSynchronize()); k_same<KIB><<<blocks, 512, 0, B.st>>>(q, o, meet, blocks, rot, grp, 0u); CK(cudaStreamSynchronize(B.st)); auto v = down(o, blocks); std::sort(v.begin(), v.end());
        med.push_back(v[blocks / 2]), p90.push_back(v[blocks * 9 / 10]), last.push_back(v.back());
    }
    auto m = [](std::vector<unsigned>& a) { std::sort(a.begin(), a.end()); return a[a.size() / 2]; };
    std::printf("%2d KB, %2d SMs, %-34s clocks until all is there: median %5u  90 %% %5u  last %5u  (%.2f us)\n", KIB, blocks, nm, m(med), m(p90), m(last), m(last) / 1328.);
}
int main() {
    Bench B; B.init(); unsigned *o = dz<unsigned>(64), *meet = dz<unsigned>(1); char* q = dz<char>((size_t) 64 << 16);
    auto all = [&](auto kb) { constexpr int K = decltype(kb)::value;
        for (int n : {1, 8, 19, 28, 56}) one<K>(B, q, o, meet, "same words, same order", n, 0, 0);
        for (int rot : {1, 3, 5, 7}) one<K>(B, q, o, meet, ("same words, order + " + std::to_string(rot) + " b").c_str(), 56, rot, 0);
        for (int g : {28, 14, 7, 1}) one<K>(B, q, o, meet, ("a copy for " + std::to_string(g) + " SMs").c_str(), 56, 0, g);
        for (int g : {28, 14, 7}) one<K>(B, q, o, meet, ("a copy for " + std::to_string(g) + " SMs, order + 5 b").c_str(), 56, 5, g); };
    all(std::integral_constant<int, 8>{}); all(std::integral_constant<int, 16>{}); all(std::integral_constant<int, 32>{});
}
