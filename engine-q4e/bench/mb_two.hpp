// mb_two.hpp (28 Dec 2026, 404 Engine): launches that wait for the other card, on both cards at once: what mb_chain.cu (two) and mb_two.cu share
#pragma once
#include <functional>
#include "mb_chain_fw.hpp"
// a card held up, so the other one has to wait for it in the middle of its chain
__global__ void k_hold(int clocks) { const long long t0 = clock64(); while (clock64() - t0 < clocks); }
// f(card, i): launch i of a card's chain; reps a multiple of XR, so a graph run again goes on with the right slot. in_a_row: runs of the graph queued one behind the other
template <class F> static float graph2(Chain* b, F f, int reps, int in_a_row = 1) {
    cudaGraph_t g[2]; cudaGraphExec_t ge[2]; cudaEvent_t e0, e1; float best = 1e9f;
    for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); CK(cudaStreamBeginCapture(b[c].st, cudaStreamCaptureModeThreadLocal)); for (int i = 0; i < reps; ++i) f(c, i); CK(cudaStreamEndCapture(b[c].st, &g[c])); CK(cudaGraphInstantiate(&ge[c], g[c], 0)); }
    CK(cudaSetDevice(b[0].dev)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int k = 0; k < 6; ++k) {   // a host thread a card: neither card's launch may wait for the other's
        std::thread other([&] { CK(cudaSetDevice(b[1].dev)); for (int q = 0; q < in_a_row; ++q) CK(cudaGraphLaunch(ge[1], b[1].st)); CK(cudaStreamSynchronize(b[1].st)); });
        CK(cudaEventRecord(e0, b[0].st)); for (int q = 0; q < in_a_row; ++q) CK(cudaGraphLaunch(ge[0], b[0].st)); CK(cudaEventRecord(e1, b[0].st)); CK(cudaEventSynchronize(e1)); other.join();
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (k) best = std::min(best, ms);
    }
    for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); CK(cudaGraphExecDestroy(ge[c])); CK(cudaGraphDestroy(g[c])); }
    CK(cudaSetDevice(b[0].dev)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); return 1e3f * best / (reps * in_a_row);
}
// a window's 80 exchanges with a mixer behind them and the draft layer's two, as the engine takes them with Q4E_ON=joint (q4e.cu: enqueue_wpart, enqueue_mtp): the second (PLE's layer
// comes next) and the last are stock launches, the draft layer's first one takes slot 1 again
constexpr int R2 = 82;
static bool joint_at(int i) { return i != 1 && i != R2 - 1; }
static int slot_at(int i) { return i < 80 ? i + 1 : 1; }
struct Two {
    Chain* b; float** sink; float ev; int T; std::function<void(int)> reset; std::function<std::vector<unsigned>(int)> outs; std::vector<std::vector<unsigned>> ref[2] = {};   // ref: what the stock launches (the first candidate) left at each of the comparisons
    // f(card, i, kind): a launch of the chain; w(card, i, kind): of the window with the stock ones in it
    template <class F, class W> void one(const char* nm, F f, W w) {
        size_t at = 0, bad = 0, apart = 0;
        auto check = [&] {
            std::vector<unsigned> r[2];
            for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); CK(cudaStreamSynchronize(b[c].st)); r[c] = outs(c); if (ref[c].size() == at) ref[c].push_back(r[c]); bad += differ(r[c], ref[c][at]); }
            apart += differ(r[0], r[1]), ++at;
        };
        auto start = [&] { for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); reset(c); CK(cudaDeviceSynchronize()); } };
        start(); for (int i = 0; i < 20; ++i) { for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(b[c].dev)); f(c, i, b[c].pt(i)); } check(); }
        start(); const float a = graph2(b, [&](int c, int i) { f(c, i, b[c].pt(i)); }, 100); check();
        start(); const float d = graph2(b, [&](int c, int i) { k_evict<96><<<56, 32, 0, b[c].st>>>(sink[c], 0.999f, 1e-3f); f(c, i, b[c].pt(i)); }, 100) - ev; check();
        start(); graph2(b, [&](int c, int i) { if (i % 10 == 3 + 4 * c) k_hold<<<1, 1, 0, b[c].st>>>(40000); w(c, i, b[c].pt(i)); }, R2, 3); check();
        CK(cudaSetDevice(b[0].dev)); std::printf("T %d two cards: %-40s warm %7.2f cold %7.2f us  %s, the cards %s\n", T, nm, a, d, bad ? "DIFFERENT" : "same bits", apart ? "DISAGREE" : "agree"); std::fflush(stdout);
    }
};
