// p2pbench.cu (21 Dec 2026): the exchange of T rows of 6656 floats between the two cards inside a kernel, by the way the words are stored
//   nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -o p2pbench p2pbench.cu -lpthread
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)
constexpr int N = 6656, WM = 8;
constexpr unsigned NIL = 0xFFFFFFFFu;
using ull = unsigned long long;
// 0: 8-byte words value | count (k_join); 1: 8-byte words of two floats, contiguous lanes, NIL reset; 2: 16-byte, contiguous lanes, NIL reset;
// 3: 16-byte, k_joinp's units; 4: as 1 with k_joinp's units (two 8-byte stores); 5: 4-byte floats contiguous
template <int V>
__global__ void __launch_bounds__(1024) kx(const float* part, void* send, void* recv, unsigned k, float* out) {
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t slot = (size_t) (k & 1) * WM * N + (size_t) t * N;
    if (V == 0) {
        ull* s = (ull*) send + slot;
        volatile ull* r = (volatile ull*) recv + slot;
        for (int i = u; i < N; i += 1024) s[i] = ((ull) (k + 1) << 32) | __float_as_uint(part[(size_t) t * N + i]);
        for (int i = u; i < N; i += 1024) {
            ull w;
            do w = r[i]; while ((unsigned) (w >> 32) != k + 1);
            out[(size_t) t * N + i] = part[(size_t) t * N + i] + __uint_as_float((unsigned) w);
        }
        return;
    }
    float* s = (float*) send + slot;
    float* r = (float*) recv + slot;
    const float* p = part + (size_t) t * N;
    float* o = out + (size_t) t * N;
    auto nil = [](ull v) { return (unsigned) v == NIL || (unsigned) (v >> 32) == NIL; };
    if (V == 1 || V == 4) {
        const int M = V == 1 ? 4 : 4;
        auto at = [&](int j) { return V == 1 ? 2 * (u + 1024 * j) : (u < 832 ? 64 * (u >> 3) + 4 * (u & 7) + 32 * (j >> 1) + 2 * (j & 1) : N); };
        for (int j = 0; j < M; ++j)
            if (at(j) < N) *(float2*) (s + at(j)) = *(const float2*) (p + at(j));
        for (int j = 0; j < M; ++j)
            if (at(j) < N) {
                volatile ull* q = (volatile ull*) (r + at(j));
                ull w;
                do w = *q; while (nil(w));
                *q = ~0ull;
                *(float2*) (o + at(j)) = make_float2(p[at(j)] + __uint_as_float((unsigned) w), p[at(j) + 1] + __uint_as_float((unsigned) (w >> 32)));
            }
    } else if (V == 2 || V == 3) {
        auto at = [&](int j) { return V == 2 ? 4 * (u + 1024 * j) : (u < 832 ? 64 * (u >> 3) + 4 * (u & 7) + 32 * j : N); };
        for (int j = 0; j < 2; ++j)
            if (at(j) < N) *(float4*) (s + at(j)) = *(const float4*) (p + at(j));
        for (int j = 0; j < 2; ++j)
            if (at(j) < N) {
                volatile ull* q = (volatile ull*) (r + at(j));
                ull a, b;
                do a = q[0], b = q[1]; while (nil(a) || nil(b));
                *(uint4*) (r + at(j)) = make_uint4(NIL, NIL, NIL, NIL);
                const float4 v = *(const float4*) (p + at(j));
                *(float4*) (o + at(j)) = make_float4(v.x + __uint_as_float((unsigned) a), v.y + __uint_as_float((unsigned) (a >> 32)), v.z + __uint_as_float((unsigned) b), v.w + __uint_as_float((unsigned) (b >> 32)));
            }
    } else {
        for (int i = u; i < N; i += 1024) s[i] = p[i];
        for (int i = u; i < N; i += 1024) {
            volatile unsigned* q = (volatile unsigned*) (r + i);
            unsigned w;
            do w = *q; while (w == NIL);
            *q = NIL;
            o[i] = p[i] + __uint_as_float(w);
        }
    }
}
// 6: data by 16-byte stores in one kernel, a flag by the next one, plain loads after the flag
__global__ void __launch_bounds__(1024) ksend(const float* part, float* send, unsigned k) {
    const int t = blockIdx.x;
    const size_t slot = (size_t) (k & 1) * WM * N + (size_t) t * N;
    for (int i = 4 * threadIdx.x; i < N; i += 4096) *(float4*) (send + slot + i) = *(const float4*) (part + (size_t) t * N + i);
}
__global__ void __launch_bounds__(1024) krecv(const float* part, unsigned* fsend, volatile unsigned* frecv, const float* recv, unsigned k, float* out) {
    const int t = blockIdx.x;
    const size_t slot = (size_t) (k & 1) * WM * N + (size_t) t * N;
    if (threadIdx.x == 0) {
        fsend[t] = k + 1;
        while (frecv[t] != k + 1) {}
    }
    __syncthreads();
    for (int i = 4 * threadIdx.x; i < N; i += 4096) {
        const float4 a = *(const float4*) (part + (size_t) t * N + i), b = *(const float4*) (recv + slot + i);
        *(float4*) (out + (size_t) t * N + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
__global__ void busy(float* x, int n, int it) {   // keeps the card at work between two exchanges
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = x[i % n];
    for (int k = 0; k < it; ++k) a = a * 0.999f + 0.5f;
    if (a == 1234.5f) x[i % n] = a;
}
int main(int argc, char** argv) {   // p2pbench [GiB allocated first] [MiB of the inbox] [busy iterations card 0] [card 1]
    const double pre = argc > 1 ? atof(argv[1]) : 0;
    const size_t inb = argc > 2 ? (size_t) (atof(argv[2]) * 1048576) : 0;
    const int bz[2] = {argc > 3 ? atoi(argv[3]) : 0, argc > 4 ? atoi(argv[4]) : 0};
    float *part[2], *out[2];
    void* in[2];
    unsigned* fl[2];
    cudaStream_t st[2];
    const size_t bytes = (size_t) 2 * WM * N * 8;
    const size_t inbytes = inb > bytes ? inb : bytes;
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaDeviceEnablePeerAccess(1 - c, 0));
        for (double g = 0; g < pre; g += 0.14) {
            void* q;
            CK(cudaMalloc(&q, (size_t) (0.14 * 1073741824)));
        }
        CK(cudaMalloc((void**) &part[c], WM * N * 4));
        std::vector<float> h(WM * N);
        for (size_t i = 0; i < h.size(); ++i) h[i] = (float) i * (c ? 0.5f : 1.f);
        CK(cudaMemcpy(part[c], h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**) &out[c], WM * N * 4));
        CK(cudaMalloc((void**) &in[c], inbytes));
        CK(cudaMalloc((void**) &fl[c], 64 * 4));
        CK(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking));
    }
    const char* nm[] = {"0  8 B value|count (k_join)", "1  8 B two floats, contiguous", "2  16 B contiguous", "3  16 B units (k_joinp)", "4  8 B units", "5  4 B contiguous", "6  16 B, flag by the next kernel"};
    for (int v = 0; v < 4; ++v) {
        std::printf("%-34s", nm[v]);
        for (int T : {1, 2, 4, 8}) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemset(in[c], v == 0 ? 0 : 0xFF, bytes));
                CK(cudaMemset(fl[c], 0, 64 * 4));
                CK(cudaDeviceSynchronize());
            }
            const int reps = 400;
            std::atomic<int> go{0};
            double dt[2];
            auto run = [&](int c) {
                CK(cudaSetDevice(c));
                ++go;
                while (go < 2) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) {
                    if (bz[c]) busy<<<224, 256, 0, st[c]>>>(part[c], 1024, bz[c]);
                    switch (v) {
                    case 0: kx<0><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    case 1: kx<1><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    case 2: kx<2><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    case 3: kx<3><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    case 4: kx<4><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    case 5: kx<5><<<T, 1024, 0, st[c]>>>(part[c], in[1 - c], in[c], k, out[c]); break;
                    default:
                        ksend<<<T, 1024, 0, st[c]>>>(part[c], (float*) in[1 - c], k);
                        krecv<<<T, 1024, 0, st[c]>>>(part[c], fl[1 - c], fl[c], (const float*) in[c], k, out[c]);
                }
                }
                CK(cudaStreamSynchronize(st[c]));
                dt[c] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps * 1e6;
            };
            std::thread t1(run, 1);
            run(0);
            t1.join();
            std::vector<float> a((size_t) T * N);
            CK(cudaSetDevice(0));
            CK(cudaMemcpy(a.data(), out[0], a.size() * 4, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (size_t i = 0; i < a.size(); ++i) ok = ok && a[i] == (float) i + (float) i * 0.5f;
            std::printf("  T=%d %6.1f us%s", T, dt[0], ok ? "" : " WRONG");
        }
        std::printf("\n");
        std::fflush(stdout);
    }
}
