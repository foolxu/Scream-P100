// mb_ld.cu (29 Dec 2026): how fast an expert's halves come out of VRAM with the writing kernels' load patterns and nothing computed (an xor), one card
#include "bench_race.cuh"
// UP: the loads of up5_rows. SC 0: the weights alone; 1: a byte load a scale as well; 2: the scales in 8-byte words (each once). A: loads ahead of their use
template <int BT, int SC, int A>
__global__ void __launch_bounds__(BT) k_lu(const uint8_t* pool, const int* slot, uint32_t* out) {
    const int lane = threadIdx.x & 31, o = lane >> 3, c = lane & 7, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    const uint8_t* base = pool + (size_t) slot[blockIdx.y] * HALF_EXP; const uint8_t* sb = base + UP_QS;
    uint32_t acc = 0; uint4 q[A]; uint32_t e[A];
    for (int k = 0; k < 24; k += A) {
#pragma unroll
        for (int j = 0; j < A; ++j) {
            const int g = (k + j) & 7, i = (k + j) >> 3, a = (r0 + 4 * g + o) * UPB + 8 * i + c;
            q[j] = __ldg((const uint4*) base + a);
            if (SC == 1) e[j] = __ldg(sb + a);
        }
#pragma unroll
        for (int j = 0; j < A; ++j) acc += q[j].x ^ q[j].y ^ q[j].z ^ q[j].w ^ (SC == 1 ? e[j] : 0u);
    }
    if (SC == 2)
#pragma unroll
        for (int j = 0; j < 3; ++j) { const uint2 v = __ldg((const uint2*) (sb + (size_t) r0 * UPB) + lane + 32 * j); acc += v.x ^ v.y; }
    out[(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = acc;
}
// a plain walk through the same bytes: every warp 128-byte lines in a row
template <int BT, int A>
__global__ void __launch_bounds__(BT) k_seq(const uint8_t* pool, const int* slot, size_t len, uint32_t* out) {
    const uint4* p = (const uint4*) (pool + (size_t) slot[blockIdx.y] * HALF_EXP); const int nw = gridDim.x * (blockDim.x >> 5), me = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t n = len / 512; uint32_t acc = 0;
    for (size_t l = me; l < n; l += (size_t) nw * A) {
        uint4 q[A];
#pragma unroll
        for (int j = 0; j < A; ++j) q[j] = __ldg(p + (l + (size_t) j * nw < n ? l + (size_t) j * nw : l) * 32 + lane);
#pragma unroll
        for (int j = 0; j < A; ++j) acc += q[j].x ^ q[j].y ^ q[j].z ^ q[j].w;
    }
    out[(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = acc;
}
__global__ void k_none(uint32_t* out) { if (threadIdx.x == 0) out[blockIdx.y * gridDim.x + blockIdx.x] = 1; }
int main() {
    std::mt19937 g(3); uint8_t* pool = put(experts(g, 64)); uint32_t* out; const size_t no = 1 << 20; CK(cudaMalloc(&out, no * 4));
    for (const int ne : {10, 22}) {
        std::vector<int> s(ne); for (int i = 0; i < ne; ++i) s[i] = (i * 29 + 5) & 63; int* sl = put(s);
        printf("%d experts, UP %.2f MB of weights + %.2f MB of scales\n", ne, ne * (double) UP_QS / 1e6, ne * (double) UP_SC / 1e6);
        const auto t = [&](const char* n, const std::function<void()>& f, double mb) {
            std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            for (int k = 0; k < 40; ++k) { CK(cudaEventRecord(a)); for (int j = 0; j < 50; ++j) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms * 20); }
            std::sort(v.begin(), v.end()); printf("  %-34s %6.1f us  %4.0f GB/s\n", n, v[20], mb / v[20] * 1000); fflush(stdout);
        };
        const double w = ne * (double) UP_QS / 1e6, ws = w + ne * (double) UP_SC / 1e6;
#define LU(BT, SC, A) t("up5's loads<" #BT ", " #SC ", " #A ">", [&] { k_lu<BT, SC, A><<<dim3(FEC / BT, ne), BT>>>(pool, sl, out); }, SC ? ws : w)
        t("an empty launch", [&] { k_none<<<dim3(FEC / 128, ne), 128>>>(out); }, 0);
        LU(128, 0, 8); LU(128, 1, 8); LU(128, 2, 8); LU(256, 0, 8); LU(256, 1, 8); LU(128, 0, 4); LU(128, 1, 4); LU(128, 0, 12); LU(128, 1, 12); LU(64, 0, 8); LU(64, 1, 8);
        t("in a row <128, 8>, 16 blocks", [&] { k_seq<128, 8><<<dim3(16, ne), 128>>>(pool, sl, UP_QS, out); }, w);
        t("in a row <256, 8>, 8 blocks", [&] { k_seq<256, 8><<<dim3(8, ne), 256>>>(pool, sl, UP_QS, out); }, w);
        cudaFree(sl);
    }
    size_t big = (size_t) HALF_EXP * 60; std::vector<int> z(1, 0); int* sl = put(z); std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int k = 0; k < 20; ++k) { CK(cudaEventRecord(a)); for (int j = 0; j < 5; ++j) k_seq<256, 8><<<dim3(224, 1), 256>>>(pool, sl, big, out); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms / 5); }
    std::sort(v.begin(), v.end()); printf("100 MB in one launch: %.0f GB/s\n", big / 1e6 / v[10]);
    return 0;
}
