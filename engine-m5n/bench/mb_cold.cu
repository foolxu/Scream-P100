// mb_cold.cu (29 Dec 2026): what a short product costs inside a block instead of in a loop of itself: su, sd, lup of a window of three behind each other,
// always the same matrices or 28 of them in turn (cold pages and L2), with a kernel of 0 .. 192 KB of code before each group (cold instruction caches)
//   mb_cold [GROUPS]
#include "bench_race.cuh"
#include <unistd.h>
// N8 x 8 KB of code: about 700 multiply-adds each (an 8-byte control word after three instructions)
template <int N8> __global__ void k_fill(float* o, float a, float b) {
    float x = o[threadIdx.x];
#pragma unroll
    for (int i = 0; i < N8; ++i)
#pragma unroll
        for (int j = 0; j < 768; ++j) x = fmaf(x, a, b);
    if (x == 1.2345f) o[threadIdx.x] = x;
}
int main(int argc, char** argv) {
    const int G = argc > 1 ? atoi(argv[1]) : 28;   // blocks
    std::mt19937 g(7);
    constexpr int T = 3;
    const size_t bsu = (size_t) FSC * N, bsd = (size_t) N * FSC, blu = (size_t) N * LATC;   // bytes of weights; scales: 2 bytes for 32
    std::vector<int8_t> q(bsu * G); for (size_t i = 0; i < q.size(); i += 4) { const uint32_t v = g(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> sc(bsu / 32 * G); for (auto& v : sc) v = (uint16_t) (0x1400 + g() % 0x0c00);
    std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> x(4 * 8192); for (auto& v : x) v = nd(g);
    const int8_t *q1 = put(q), *q2 = put(q); q.resize(blu * G); const int8_t* q3 = put(q);
    const uint16_t *s1 = put(sc), *s2 = put(sc); sc.resize(blu / 32 * G); const uint16_t* s3 = put(sc);
    const float* dx = put(x); float *y, *z; CK(cudaMalloc(&y, 1 << 20)); CK(cudaMalloc(&z, 1 << 20)); CK(cudaMemset(z, 0, 1 << 20));
    std::vector<cudaEvent_t> e(4 * G); for (auto& v : e) CK(cudaEventCreate(&v));
    const auto fill = [&](int kb) {
        switch (kb) {
            case 32: k_fill<4><<<56, 256>>>(z, .5f, .25f); break;
            case 64: k_fill<8><<<56, 256>>>(z, .5f, .25f); break;
            case 96: k_fill<12><<<56, 256>>>(z, .5f, .25f); break;
            case 128: k_fill<16><<<56, 256>>>(z, .5f, .25f); break;
            case 192: k_fill<24><<<56, 256>>>(z, .5f, .25f); break;
            default: break;
        }
    };
    printf("a window of 3: su, sd, lup of %d blocks (us, the medians; an event between them)\n", G);
    for (int rot = 0; rot < 2; ++rot)
        for (int kb : {0, 32, 64, 96, 128, 192}) {
            std::vector<float> t[3];
            for (int rep = 0; rep < 12; ++rep) {
                usleep(3000);
                for (int b = 0; b < G; ++b) {
                    const size_t i = rot ? b : 0;
                    fill(kb);
                    CK(cudaEventRecord(e[4 * b]));
                    k_mvTp<T, 1, N><<<56, 640>>>(q1 + i * bsu, s1 + i * bsu / 32, FSC, dx, N, y, FSC, 1, 0);
                    CK(cudaEventRecord(e[4 * b + 1]));
                    k_mvTp<T, 1, FSC><<<56, 640>>>(q2 + i * bsd, s2 + i * bsd / 32, N, dx, FSC, y, N, 0, 0);
                    CK(cudaEventRecord(e[4 * b + 2]));
                    k_mvTp<T, 1, LATC><<<56, 640>>>(q3 + i * blu, s3 + i * blu / 32, N, dx, LATC, y, N, 0, 0);
                    CK(cudaEventRecord(e[4 * b + 3]));
                }
                CK(cudaDeviceSynchronize());
                if (rep) for (int b = 2; b < G; ++b) for (int j = 0; j < 3; ++j) { float m; CK(cudaEventElapsedTime(&m, e[4 * b + j], e[4 * b + j + 1])); t[j].push_back(1000 * m); }
            }
            float s = 0; printf("  %-26s code before %3d KB:", rot ? "28 matrices in turn," : "the same matrices,", kb);
            for (int j = 0; j < 3; ++j) { std::sort(t[j].begin(), t[j].end()); const float m = t[j][t[j].size() / 2]; s += m; printf(" %5.1f", m); }
            printf("  = %.1f\n", s); fflush(stdout);
        }
}
