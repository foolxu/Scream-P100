// joinbench.cu (21 Dec 2026): k_join / k_joinp<1, 2, 4> themselves between the two cards, T = 1, 8, four column parts
#include "mg_df2.cuh"
#include <atomic>
#include <thread>
#include <vector>
using namespace mg;
int main() {
    struct D { float *part, *x, *w, *xa; Xch X; XchF F; LrX P; cudaStream_t st; } d[2];
    unsigned long long* in[2];
    float* fin[2];
    const size_t slot = 1024 * N;
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaDeviceEnablePeerAccess(1 - c, 0));
        CK(cudaMalloc((void**) &in[c], XSLOTS * slot * 8));
        CK(cudaMalloc((void**) &fin[c], XSLOTS * WMAXB * N * 4));
        CK(cudaMalloc((void**) &d[c].part, 8 * 4 * N * 4));
        CK(cudaMalloc((void**) &d[c].x, 8 * N * 4));
        CK(cudaMalloc((void**) &d[c].xa, 8 * N * 4));
        CK(cudaMalloc((void**) &d[c].w, N * 4));
        CK(cudaMalloc((void**) &d[c].P.xh, 8 * NBN * 32 * 16));
        CK(cudaMalloc((void**) &d[c].P.ssn, 8 * NBN * 8 * 4));
        CK(cudaMalloc((void**) &d[c].P.un, 32));
        std::vector<float> h(8 * 4 * N, 0.01f);
        for (size_t i = 0; i < h.size(); ++i) h[i] = 0.001f * (float) ((i * 7919) % 2003) - 1.f;
        CK(cudaMemcpy(d[c].part, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d[c].x, h.data(), 8 * N * 4, cudaMemcpyHostToDevice));
        std::vector<float> o(N, 1e-3f);
        CK(cudaMemcpy(d[c].w, o.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaStreamCreateWithFlags(&d[c].st, cudaStreamNonBlocking));
    }
    for (int c = 0; c < 2; ++c) d[c].X = Xch{in[1 - c], in[c], slot}, d[c].F = XchF{fin[1 - c], fin[c]};
    for (int v = 0; v < 4; ++v)
        for (int T : {1, 4, 8}) {
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemset(in[c], 0, XSLOTS * slot * 8));
                CK(cudaMemset(fin[c], 0xFF, XSLOTS * WMAXB * N * 4));
                CK(cudaDeviceSynchronize());
            }
            std::atomic<int> go{0};
            double us[2];
            auto run = [&](int c) {
                CK(cudaSetDevice(c));
                D& K = d[c];
                ++go;
                while (go < 2) {}
                const double t0 = now_s();
                const int reps = 200;
                for (int k = 0; k < reps; ++k) {
                    if (v == 0) k_join<<<T, 1024, 0, K.st>>>(K.part, K.X, k, c, K.x, K.w, K.w, K.xa, nullptr, 0, nullptr, 0u, 4, (size_t) T * N);
                    if (v == 1) k_joinp<1><<<T, 1024, 0, K.st>>>(K.part, 4, (size_t) T * N, K.F, K.X, k, c, K.x, K.w, K.w, K.P);
                    if (v == 2) k_joinp<2><<<T, 1024, 0, K.st>>>(K.part, 4, (size_t) T * N, K.F, K.X, k, c, K.x, K.w, K.w, K.P);
                    if (v == 3) k_joinp<4><<<T, 1024, 0, K.st>>>(K.part, 4, (size_t) T * N, K.F, K.X, k, c, K.x, K.w, K.w, K.P);
                }
                CK(cudaStreamSynchronize(K.st));
                us[c] = (now_s() - t0) / reps * 1e6;
            };
            std::thread t(run, 1);
            run(0);
            t.join();
            std::printf("%s T=%d: %.1f us\n", v == 0 ? "k_join    " : v == 1 ? "k_joinp<1>" : v == 2 ? "k_joinp<2>" : "k_joinp<4>", T, us[0]);
        }
}
