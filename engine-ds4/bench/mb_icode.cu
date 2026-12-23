// mb_icode.cu (22 Dec 2026): what straight code that runs once costs: a window's small kernels take 10 to 20 us for a few hundred
// instructions a warp. The same number of instructions as one straight line and as a loop, launched again and again or between other kernels.
//   nvcc -O3 -std=c++17 -arch=sm_60 -o mb_icode bench/mb_icode.cu && ./mb_icode
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <functional>
#include <vector>
static void ck(cudaError_t e, int line) { if (e != cudaSuccess) fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(e)), exit(1); }
#define CK(x) ck(x, __LINE__)
template <int U, int R, int ID>   // U x 8 FMAs in a line, R times
__global__ void k_line(float* o, float a, float b) {
    float v[8];
    for (int i = 0; i < 8; ++i) v[i] = threadIdx.x * (i + 1 + ID);
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = fmaf(v[i], a, b);
    }
    float s = 0;
    for (int i = 0; i < 8; ++i) s += v[i];
    if (s == 1.2345f) o[threadIdx.x] = s;
}
float* O;
int G = 56, NT = 256;
template <int U, int R, int ID> void go() { k_line<U, R, ID><<<G, NT>>>(O, 0.5f, 0.25f); }
double us(const std::vector<std::function<void()>>& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)), CK(cudaEventCreate(&b));
    float best = 1e9;
    for (int k = 0; k < 6; ++k) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < 50; ++i) for (auto& g : f) g();
        CK(cudaEventRecord(b)), CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b)), best = std::min(best, ms);
    }
    return best * 1000 / 50 / f.size();
}
template <int U, int R> void row() {
    const std::vector<std::function<void()>> one{go<U, R, 0>}, many{go<U, R, 0>, go<U, R, 1>, go<U, R, 2>, go<U, R, 3>, go<U, R, 4>, go<U, R, 5>, go<U, R, 6>, go<U, R, 7>};
    printf("%6d instructions in a line x %4d: ", U * 8, R);
    for (int nt : {32, 256, 1024}) NT = nt, printf("  %4d threads: again %6.2f us, among 8 kernels %6.2f us", nt, us(one), us(many));
    printf("\n");
}
int main() {
    CK(cudaMalloc(&O, 4096 * 4));
    row<1, 1>(), row<8, 1>(), row<32, 1>(), row<128, 1>(), row<256, 1>(), row<512, 1>();
    row<144, 1>(), row<160, 1>(), row<176, 1>(), row<192, 1>(), row<208, 1>(), row<224, 1>();
    row<8, 4>(), row<8, 16>(), row<8, 32>(), row<8, 64>();
}
