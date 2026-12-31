// mb_util.cuh: what the benchmarks of the engine's launches share: memory on the card, random matrices in the model's types, the engine's products (hy41.cu's mv())
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "../src/hy41_chain_run.cuh"
static void ck(cudaError_t e, int l) { if (e) std::printf("CUDA, line %d: %s\n", l, cudaGetErrorString(e)), std::fflush(stdout), std::_Exit(1); }
#define CK(x) ck(x, __LINE__)
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Mat { const void* w = nullptr; const uint16_t* sc = nullptr; const float* rs = nullptr; int rows = 0, cols = 0, type = 0; float nrm = 1.f; };
struct MvB {
    MvG g{};
    void add(const Mat& m, const float* x, int ldx, float* y, int ldy, int add = 0, int rg = 1 << 30, int xg = 0, const float* gate = nullptr) { g.d[g.n++] = MvD{m.w, m.sc, m.rs, x, y, m.rows, m.cols, ldx, ldy, rg, xg, m.type, add, gate, m.nrm}; }
};
static uint64_t seed = 88172645463325252ull;
static uint64_t rnd() { seed ^= seed << 13, seed ^= seed >> 7; return seed ^= seed << 17; }
static std::mt19937 gen(5);
static std::vector<float> normal(size_t n, float s = 1.f, float m = 0.f) { std::normal_distribution<float> d(m, s); std::vector<float> v(n); for (auto& x : v) x = d(gen); return v; }
static Mat mat(int rows, int cols, bool e8) {
    Mat m;
    m.rows = rows, m.cols = cols;
    if (e8) {
        std::vector<uint64_t> w((size_t) rows * cols / 8);
        for (auto& v : w) v = rnd() & 0xBFBFBFBFBFBFBFBFull;
        std::vector<uint16_t> sc((size_t) (rows / 128) * (cols / 128));
        for (auto& v : sc) v = 0x3c00 + rnd() % 200;
        m.w = up(w), m.sc = up(sc), m.type = W_E4M3, m.nrm = 0.25f;
        return m;
    }
    const int nq = cols / 16;
    std::vector<uint32_t> o((size_t) rows * nq * 6);
    for (int a = 0; a < rows; ++a) for (int q = 0; q < nq; ++q) {
        const int g = q & ~31, l = q & 31, n = std::min(32, nq - g);
        uint32_t* p = &o[((size_t) a * nq + g) * 6];
        uint64_t r[4];
        for (auto& v : r) v = rnd() & 0xBFF8BFF8BFF8BFF8ull;
        for (int i = 0; i < 2; ++i) {
            const uint32_t *u = (const uint32_t*) r + 4 * i, x = u[3];
            p[4 * l + 2 * i] = u[0] | (x >> 3 & 0x00070007u) | (x >> 1 & 0x40004000u);
            p[4 * l + 2 * i + 1] = u[1] | (x >> 6 & 0x00070007u) | (x << 1 & 0x40004000u);
            p[4 * n + 2 * l + i] = u[2] | (x >> 9 & 0x00070007u) | (x << 2 & 0x40004000u);
        }
    }
    std::vector<float> rs(rows);
    for (auto& v : rs) v = std::ldexp(1.f, -3 - (int) (rnd() % 3));
    m.w = up(o), m.rs = up(rs), m.type = W_P12;
    return m;
}
// ---------------------------------------------------------------- the launches of the engine (hy41.cu's mv() and attention())
static cudaStream_t S0;
static void mv(MvB& b, int T, bool ref) {   // ref: one shape for all, whose bits the chain's have to be
    int np = 0, n = 0;
    for (int i = 0; i < b.g.n; ++i) np += b.g.d[i].type == W_P12;
    const MvD& d = b.g.d[0];
    const bool sq = b.g.n == 1 && d.rows == N;
    if (ref || !(T == 2 && sq && !np)) {
        const bool big = b.g.n == 1 && ((sq && d.cols >= 4096) || d.rows > 32768), small = np == b.g.n && b.g.n > 1, slim = T == 1 && b.g.n == 1 && d.cols <= 1024 && d.rows >= 4096;
        const int per = ref ? 32 : slim ? 16 : T == 1 ? 32 : small ? 16 : big && T > 2 ? 64 : 32;
        for (int i = 0; i < b.g.n; ++i) b.g.end[i] = n += (b.g.d[i].rows + per - 1) / per;
        if (ref) T == 1 ? k_mp<4, 1, 256><<<n, 256, 0, S0>>>(b.g, T) : T == 2 ? k_mp<4, 2, 256><<<n, 256, 0, S0>>>(b.g, T) : k_mp<4, 4, 256><<<n, 256, 0, S0>>>(b.g, T);
        else if (slim) k_mv1p<4, 128><<<n, 128, 0, S0>>>(b.g);
        else if (T == 1) k_mv1p<4><<<n, 256, 0, S0>>>(b.g);
        else if (T == 2) small ? k_mp<2, 2, 256><<<n, 256, 0, S0>>>(b.g, T) : k_mp<4, 2, 256><<<n, 256, 0, S0>>>(b.g, T);
        else small ? k_mp<2, 4, 256><<<n, 256, 0, S0>>>(b.g, T) : big ? k_mp<4, 4, 512><<<n, 512, 0, S0>>>(b.g, T) : k_mp<4, 4, 256><<<n, 256, 0, S0>>>(b.g, T);
    } else {
        for (int i = 0; i < b.g.n; ++i) b.g.end[i] = n += (b.g.d[i].rows + 31) / 32;
        k_mh<4, 2, 256><<<n, 256, 0, S0>>>(b.g, T);
    }
    b.g = MvG{};
}
__global__ void k_diff(const unsigned* a, const unsigned* b, int n, unsigned* bad) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) if (a[i] != b[i]) atomicAdd(bad, 1u); }
static double usec(cudaEvent_t a, cudaEvent_t b) { float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms * 1e3; }

// copies of expert halves from RAM into the card, two always on their way, beside what is measured
struct Copies {
    std::thread th;
    std::atomic<bool> quit{false};
    std::atomic<long> n{0};
    double t0 = 0;
    void start(int dev) {
        constexpr size_t H = 1824768;
        quit = false, n = 0;
        th = std::thread([this, dev] {
            CK(cudaSetDevice(dev));
            static uint8_t *h = nullptr, *d = nullptr;
            static unsigned *ht = nullptr, *tick = nullptr;
            static cudaStream_t c = nullptr;
            if (!h) { CK(cudaMallocHost(&h, 64 * H)), std::memset(h, 1, 64 * H), CK(cudaMalloc(&d, 8 * H)), CK(cudaMallocHost(&ht, 4)), CK(cudaMalloc(&tick, 4)), CK(cudaStreamCreate(&c)); }
            static cudaEvent_t e[2] = {};
            for (auto& x : e) if (!x) CK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
            auto one = [&](long i) { CK(cudaMemcpyAsync(d + i % 8 * H, h + i % 64 * H, H, cudaMemcpyHostToDevice, c)), CK(cudaMemcpyAsync(tick, ht, 4, cudaMemcpyHostToDevice, c)), CK(cudaEventRecord(e[i & 1], c)); };
            one(0), one(1);
            t0 = now();
            for (long i = 2; !quit; ++i) { while (cudaEventQuery(e[i & 1]) == cudaErrorNotReady) {} n = i - 1; one(i); }
            CK(cudaStreamSynchronize(c));
        });
        while (n < 2) std::this_thread::yield();
        n = 0, t0 = now();
    }
    double stop() { const double us = (now() - t0) * 1e6 / std::max(1L, n.load()); quit = true, th.join(); return us; }   // us a copy
};
#ifdef HY41_BACK_VAR
static void rest(int cycles) { CK(cudaMemcpyToSymbol(g_back, &cycles, 4)); }
#endif
