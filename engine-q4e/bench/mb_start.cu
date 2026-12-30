// mb_start.cu (28 Dec 2026, 404 Engine): what the first microsecond of a launch goes into: the lines of the launch's parameters (constant memory, new with every launch), the first load of a page, the
// next loads of the same and of other pages; behind a launch that streams 12 MB of rows, as in the engine. One warp a block (the others end at once), a block an SM; clocks since the block's entry.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 --no-compress -I../src -o mb_start mb_start.cu
#include "mb_leap_fw.hpp"
__device__ __forceinline__ unsigned ck() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c)); return c; }
__device__ __forceinline__ unsigned ld1(const unsigned* p, unsigned dep) { unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"((const unsigned*) ((const char*) p + (dep & 0u))) : "memory"); return v; }
struct P28 { unsigned long long a[28]; };
__global__ void k_rows(const int4* q, int rows, unsigned* sink) {   // rows of 2 KB, 20 warps a block
    int4 s = make_int4(0, 0, 0, 0); for (int r = blockIdx.x * 20 + (threadIdx.x >> 5); r < rows; r += gridDim.x * 20) for (int j = 0; j < 4; ++j) { const int4 v = __ldg(q + (size_t) r * 128 + 32 * j + (threadIdx.x & 31)); s.x ^= v.x, s.y ^= v.y, s.z ^= v.z, s.w ^= v.w; }
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345678) *sink = 1;
}
// MODE 0: one warp reads parameter lines one after another; 1: four sleeping warps have touched a line each at the same time
template <int MODE> __global__ void __launch_bounds__(640) k_start(P28 p, unsigned* out, const unsigned* l0, const unsigned* l1, const unsigned* l2, const unsigned* l3, unsigned z) {
    const unsigned c0 = ck(); const int w = threadIdx.x >> 5; unsigned x = c0;
    if (MODE == 1 && w >= 4) {
        const int i = w & 3; unsigned long long v = 0;
        if (i == 0) asm volatile("" :: "l"(p.a[1])); else if (i == 1) asm volatile("" :: "l"(p.a[9])); else if (i == 2) asm volatile("" :: "l"(p.a[17])); else asm volatile("" :: "l"(p.a[25])); (void) v;
    }
    if (w) return;
    unsigned c[12]; c[0] = c0;
    x ^= (unsigned) p.a[2] & (x | 1u); asm volatile("" : "+r"(x)); __syncwarp(); c[1] = ck();
    x ^= (unsigned) p.a[10] & (x | 1u); asm volatile("" : "+r"(x)); __syncwarp(); c[2] = ck();
    x ^= (unsigned) p.a[18] & (x | 1u); asm volatile("" : "+r"(x)); __syncwarp(); c[3] = ck();
    x ^= (unsigned) p.a[26] & (x | 1u); asm volatile("" : "+r"(x)); __syncwarp(); c[4] = ck();
    const int ln = threadIdx.x & 31, b = blockIdx.x;
    unsigned v = ld1(l0 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[5] = ck();   // page 0, first
    v = ld1(l0 + 4096 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[6] = ck();       // page 0 again
    v = ld1(l1 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[7] = ck();              // another page
    v = ld1(l2 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[8] = ck();
    v = ld1(l3 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[9] = ck();
    v = ld1(l3 + 4096 + ln + 32 * b, x); x ^= v; asm volatile("" : "+r"(x)); __syncwarp(); c[10] = ck();
    if (ln == 0) for (int i = 1; i < 11; ++i) out[b * 16 + i] = c[i] - c[0];
    if (x == z) out[0] = 0;
}
__global__ void k_touch(unsigned* a, unsigned* b, unsigned* c, unsigned* d) { const int i = blockIdx.x * 256 + threadIdx.x; a[i] = i, b[i] = i, c[i] = i, d[i] = i; }   // leaves the words in the L2
int main() {
    Bench B; B.init(); unsigned* o = dz<unsigned>(56 * 16 + 16); int4* q = (int4*) up(i8s((size_t) 6176 * 2048)); constexpr size_t PG = 2 << 20; char* big = (char*) dz<char>(PG * 12); big = (char*) (((uintptr_t) big + PG - 1) & ~(uintptr_t) (PG - 1));
    unsigned* l[4]; for (int i = 0; i < 4; ++i) l[i] = (unsigned*) (big + 2 * i * PG);
    P28 p{}; for (int i = 0; i < 28; ++i) p.a[i] = 0x1111111111111111ull * i; static const char* nm[11] = {"", "param line 1", "param line 2", "param line 3", "param line 4", "first load, page 0", "page 0 again", "page 1", "page 2", "page 3", "page 3 again"};
    auto run = [&](const char* s, int flood, auto kern) {
        std::vector<unsigned> all[11];
        for (int r = 0; r < 9; ++r) {
            for (int k = 0; k < 6; ++k) { if (flood) k_rows<<<56, 640, 0, B.st>>>(q, 6176, o + 56 * 16); k_touch<<<56, 256, 0, B.st>>>(l[0], l[1], l[2], l[3]); if (flood == 2) k_rows<<<56, 640, 0, B.st>>>(q, 700, o + 56 * 16); kern(); }
            CK(cudaStreamSynchronize(B.st)); const auto v = down(o, 56 * 16); for (int b = 0; b < 56; ++b) for (int i = 1; i < 11; ++i) all[i].push_back(v[b * 16 + i]);
        }
        std::printf("%s\n", s); unsigned pm = 0; for (int i = 1; i < 11; ++i) { std::sort(all[i].begin(), all[i].end()); const unsigned m = all[i][all[i].size() / 2]; std::printf("   %-20s at %5u clocks (+%4u), last %5u\n", nm[i], m, m - pm, all[i].back()); pm = m; }
    };
    auto k0 = [&] { k_start<0><<<56, 640, 0, B.st>>>(p, o, l[0], l[1], l[2], l[3], 0x7u); }; auto k1 = [&] { k_start<1><<<56, 640, 0, B.st>>>(p, o, l[0], l[1], l[2], l[3], 0x7u); };
    run("alone, one warp reads the lines in turn", 0, k0); run("behind 12 MB of rows, in turn", 1, k0); run("rows, the words written, 1.4 MB of rows, in turn", 2, k0); run("the same, four other warps touch the lines at the start", 2, k1);
}
