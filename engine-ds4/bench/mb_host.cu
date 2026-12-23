// mb_host.cu (22 Dec 2026): what a launch costs the host and the card: chains of small kernels launched one by one, with events between
// them, as a graph; one card or both at once (a thread each), beside W spinning threads (the CPU's experts), threads pinned or not
//   nvcc -O3 -std=c++17 -arch=sm_60 -o mb_host mb_host.cu -lpthread
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <pthread.h>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct A { float* p[8]; int v[8]; };
__global__ void k(A a, int i) { if (i < 0) a.p[0][threadIdx.x] = (float) a.v[0]; }
struct Big { float* p[24]; };
__global__ void k_big(Big a, int i) { if (i < 0) a.p[0][threadIdx.x] = 0.f; }
static void pin(int c) { if (c < 0) return; cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
int main() {
    A a{};
    Big b{};
    constexpr int N = 400;
    for (int pinned = 0; pinned < 2; ++pinned)
        for (int W : {0, 7, 8, 14}) {
            std::atomic<bool> stop{false};
            std::vector<std::thread> w;
            for (int i = 0; i < W; ++i) w.emplace_back([&, i] { if (pinned) pin(2 + i % 8 + 10 * (i / 8)); while (!stop) _mm_pause(); });
            for (int both = 1; both < 3; ++both) {
                double r[2][5] = {};
                std::atomic<int> at{0};
                auto run = [&](int c) {
                    if (pinned) pin(c);
                    CK(cudaSetDevice(c));
                    cudaStream_t s;
                    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                    cudaEvent_t ev[8];
                    for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    cudaGraph_t g;
                    cudaGraphExec_t ex;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    for (int i = 0; i < 25; ++i) k<<<dim3(56, 1), 256, 0, s>>>(a, i);
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ex, g, 0));
                    for (int rep = 0; rep < 3; ++rep) {
                        ++at;
                        while (at < both * (rep + 1)) _mm_pause();
                        CK(cudaStreamSynchronize(s));
                        double t0 = now();
                        for (int i = 0; i < N; ++i) k<<<dim3(56, 1), 256, 0, s>>>(a, i);
                        const double t1 = now();
                        CK(cudaStreamSynchronize(s));
                        const double t2 = now();
                        for (int i = 0; i < N; ++i) { k<<<dim3(56, 1), 256, 0, s>>>(a, i); CK(cudaEventRecord(ev[i & 7], s)); CK(cudaStreamWaitEvent(s, ev[(i + 5) & 7], 0)); }
                        const double t3 = now();
                        CK(cudaStreamSynchronize(s));
                        const double t4 = now();
                        for (int i = 0; i < N / 25; ++i) CK(cudaGraphLaunch(ex, s));
                        const double t5 = now();
                        CK(cudaStreamSynchronize(s));
                        const double t6 = now();
                        for (int i = 0; i < N; ++i) k_big<<<dim3(56, 1), 256, 0, s>>>(b, i);
                        const double t7 = now();
                        CK(cudaStreamSynchronize(s));
                        r[c][0] = (t1 - t0) / N, r[c][1] = (t2 - t0) / N, r[c][2] = (t3 - t2) / N, r[c][3] = (t5 - t4) / (N / 25), r[c][4] = (t6 - t4) / (N / 25);
                        if (rep == 2 && c == 0) std::printf("  big args: %.2f us a launch\n", (t7 - t6) / N * 1e6);
                    }
                };
                if (both == 1) std::thread(run, 0).join();
                else { std::thread t(run, 1); std::thread u(run, 0); t.join(), u.join(); }
                std::printf("%s, %2d spinning, %d card(s): launch %.2f us (host), %.2f us to the end; + event + wait %.2f us; graph of 25: %.1f us (host), %.1f us to the end\n",
                            pinned ? "pinned" : "free  ", W, both, r[0][0] * 1e6, r[0][1] * 1e6, r[0][2] * 1e6, r[0][3] * 1e6, r[0][4] * 1e6);
            }
            stop = true;
            for (auto& t : w) t.join();
        }
}
