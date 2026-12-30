// mb_icache.cu (27 Dec 2026, 404 Engine): what straight-line code costs when it is run once. The same FFMA count (8 independent chains
// a thread) as straight code of KB kilobytes and as a loop over a 1 KB body, in cycles a block from clock() inside the kernel:
// warm (the same kernel again and again) and cold (a 96 KB kernel run in between, which empties the instruction caches).
// A one-off kernel whose cold cycles sit far above the loop's is limited by instruction fetch, not by its arithmetic.
#include <algorithm>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

constexpr int IPK = 96;   // instructions a KB (32 bytes: 3 and their control word)

template <int KB, bool LOOP, int V>
__global__ void k_code(unsigned* cyc, float* out, float c, float d) {
    __shared__ unsigned lo, hi;
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = threadIdx.x + j + V;
    if (threadIdx.x == 0) lo = 0xffffffffu, hi = 0;
    __syncthreads();
    const unsigned t0 = clock();
    if constexpr (LOOP) {
#pragma unroll 1
        for (int k = 0; k < KB; ++k)
#pragma unroll
            for (int i = 0; i < IPK; ++i) f[i & 7] = fmaf(f[i & 7], c, d);
    } else {
#pragma unroll
        for (int i = 0; i < IPK * KB; ++i) f[i & 7] = fmaf(f[i & 7], c, d);
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += f[j];
    if (s == 1.2345f) out[0] = s;
    __syncthreads();
    const unsigned t1 = clock();
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

template <int KB, bool LOOP>
static int one(unsigned* cyc, float* out, int nb, int th, bool cold, float* med) {
    std::vector<unsigned> h((size_t) nb);
    std::vector<float> v;
    for (int r = 0; r < 24; ++r) {
        if (cold) k_code<96, false, 7><<<nb, 128>>>(cyc, out, 0.999f, 1e-3f);
        k_code<KB, LOOP, 0><<<nb, th>>>(cyc, out, 0.999f, 1e-3f);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h.data(), cyc, (size_t) nb * 4, cudaMemcpyDeviceToHost));
        std::sort(h.begin(), h.end());
        if (r >= 4) v.push_back((float) h[(size_t) nb / 2]);
    }
    std::sort(v.begin(), v.end());
    *med = v[v.size() / 2];
    return 0;
}

template <int KB>
static int row(unsigned* cyc, float* out, int nb, int th) {
    float m[4];
    if (one<KB, true>(cyc, out, nb, th, false, m) || one<KB, true>(cyc, out, nb, th, true, m + 1) ||
        one<KB, false>(cyc, out, nb, th, false, m + 2) || one<KB, false>(cyc, out, nb, th, true, m + 3)) return 1;
    std::printf("%3d threads %3d KB (%5d FFMA a thread): loop warm %7.0f cold %7.0f | straight warm %7.0f cold %7.0f cycles | cold straight - loop %+7.0f\n",
                th, KB, KB * IPK, m[0], m[1], m[2], m[3], m[3] - m[1]);
    return 0;
}

int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    const int nb = p.multiProcessorCount;
    unsigned* cyc;
    float* out;
    CK(cudaMalloc(&cyc, (size_t) nb * 4));
    CK(cudaMalloc(&out, 4));
    std::printf("%s, %d SMs, a block an SM\n", p.name, nb);
    for (int th : {32, 128, 256, 512})
        if (row<1>(cyc, out, nb, th) || row<2>(cyc, out, nb, th) || row<4>(cyc, out, nb, th) || row<8>(cyc, out, nb, th) ||
            row<16>(cyc, out, nb, th) || row<24>(cyc, out, nb, th) || row<32>(cyc, out, nb, th)) return 1;
    return 0;
}
