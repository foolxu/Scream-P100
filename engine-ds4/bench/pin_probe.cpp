// pin_probe.cpp (22 Dec 2026): page-locks GB in blocks of MB with pauses, as the engine does, and gives them back (or just exits: how = exit),
// so that watch_smi.sh beside it can tell how long the driver keeps others waiting.   pin_probe GB MB PAUSE_MS free|exit
//   g++ -O2 -I$CUDA/include pin_probe.cpp -o pin_probe -L$CUDA/lib64 -lcudart -lpthread
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
int main(int c, char** v) {
    if (c < 5) return 1;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const size_t mb = (size_t) std::atoi(v[2]) << 20, n = ((size_t) (std::atof(v[1]) * 1e9) + mb - 1) / mb;
    const auto ps = std::chrono::milliseconds(std::atoi(v[3]));
    std::vector<void*> b;
    double slow = 0, t0 = now();
    for (size_t i = 0; i < n; ++i) {
        void* p;
        const double t = now();
        if (cudaHostAlloc(&p, mb, cudaHostAllocPortable) != cudaSuccess) { std::printf("no more after %zu blocks\n", i); break; }
        b.push_back(p), slow = std::max(slow, now() - t);
        std::this_thread::sleep_for(ps);
    }
    std::printf("%zu blocks of %zu MiB locked in %.2f s, the slowest %.0f ms\n", b.size(), mb >> 20, now() - t0, slow * 1e3), std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (std::string(v[4]) == "exit") std::_Exit(0);
    t0 = now(), slow = 0;
    for (void* p : b) {
        const double t = now();
        cudaFreeHost(p), slow = std::max(slow, now() - t);
        std::this_thread::sleep_for(ps);
    }
    std::printf("given back in %.2f s, the slowest %.0f ms\n", now() - t0, slow * 1e3);
}
