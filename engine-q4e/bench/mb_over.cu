// mb_over.cu (28 Dec 2026, 404 Engine): what is lost between two launches of a stream (the last blocks' tail, the hand-over, the first loads), and what two chains of launches side by side get back:
// launch n + 1 waits for launch n - 1 only, so its blocks move in as soon as launch n's leave an SM. The two chains here do not need each other's results.
#include "mb_chain_fw.hpp"
#include "q4e_moe_z.cuh"
#include "mb_exp_data.hpp"
template <int K> __global__ void k_nop(float* out) { if (threadIdx.x == 9999) out[0] = K; }
#ifndef T_ONLY
#define T_ONLY 3
#endif
int main() {
    constexpr int T = T_ONLY; constexpr int ONE = T <= 4 ? T : (T + 1) / 2; Bench B; B.init(); cudaStream_t s2; CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)); cudaEvent_t e1, e2; CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    Exp m = exp_data(); const MoezPlan pn = moez_plan(T, 56); float *hx2 = dz<float>((size_t) 16 * N, 0xFF), *y2 = dz<float>((size_t) 8 * N); unsigned* mf2 = dz<unsigned>(64);
    auto two = [&](auto a, auto b, int n) {   // us a pair: a's on one stream, b's on the other
        return B.graph([&] { CK(cudaEventRecord(e1, B.st)); CK(cudaStreamWaitEvent(s2, e1)); for (int i = 0; i < n; ++i) a(B.st), b(s2); CK(cudaEventRecord(e2, s2)); CK(cudaStreamWaitEvent(B.st, e2)); }, 1) / n; };
    auto one = [&](auto a, auto b, int n) { return B.graph([&] { a(B.st), b(B.st); }, n); };
    auto say = [&](const char* nm, auto a, auto b) { const float s = one(a, b, 100), t = two(a, b, 100); std::printf("%-44s a pair of launches: one stream %7.2f us, two chains %7.2f us\n", nm, s, t); std::fflush(stdout); };
    say("empty, 56 blocks of 544 threads", [&](cudaStream_t s) { k_nop<0><<<56, 544, 0, s>>>(B.sink); }, [&](cudaStream_t s) { k_nop<1><<<56, 544, 0, s>>>(B.sink); });
    say("96 KB of code each", [&](cudaStream_t s) { k_evict<96><<<56, 32, 0, s>>>(B.sink, 0.999f, 1e-3f); }, [&](cudaStream_t s) { k_evict<95><<<56, 32, 0, s>>>(B.sink, 0.999f, 1e-3f); });
    int i = 0; std::vector<unsigned> ref; auto check = [&](const char* w) { std::vector<unsigned> o; put_bits(o, m.y, (size_t) T * N); put_bits(o, y2, (size_t) T * N); if (ref.empty()) ref = o; std::printf("   %s: %s\n", w, differ(o, ref) ? "DIFFERENT" : "same bits"); };
    auto run = [&](auto tg, auto td, const char* nm) {
        constexpr int G_ = decltype(tg)::value, D_ = decltype(td)::value; m.weights<G_, D_>(); ref.clear();
        auto a = [&](cudaStream_t s) { k_moe_z<G_, D_, ONE><<<56, 17 * 32, moez_sm(pn), s>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, m.hx, m.y, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, pn, 0u, m.mf); };
        auto b = [&](cudaStream_t s) { k_moe_z<G_, D_, ONE><<<56, 17 * 32, moez_sm(pn), s>>>(m.G, m.U, m.D, m.sel + 64 * (i++ % 16), m.wsel, m.x, hx2, y2, m.shq, m.shd, m.shh, m.rlog + 256, 257, T, pn, 0u, mf2); };
        i = 0; const float s = one(a, b, 96); check("one stream"); i = 0; const float t = two(a, b, 96); check("two chains"); std::printf("%-44s a pair of launches: one stream %7.2f us, two chains %7.2f us\n", nm, s, t); std::fflush(stdout);
    };
    run(std::integral_constant<int, T_Q4_K>{}, std::integral_constant<int, T_Q6_KX>{}, "experts Q4_K Q6_KX"); run(std::integral_constant<int, T_Q5_K>{}, std::integral_constant<int, T_Q5_K>{}, "experts Q5_K Q5_K");
}
