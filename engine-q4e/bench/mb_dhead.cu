// mb_dhead.cu (28 Dec 2026, 404 Engine): the draft layer's head over a list of 24,573 words a card: k_bk + k_w_argmax_p (now) against k_d_head, warm and cold, on card 0. The
// largest logit and its row must be the same bits, the sum of exp(l - largest) within 1e-5 of the stock's (relative). Second data: rows that repeat after 1000 (the lowest wins).
#include <algorithm>
#include <cstdio>
#include <cuda_fp16.h>
#include <string>
#include <type_traits>
#include "q4e_win.cuh"
#include "q4e_draft.cuh"
#include "mb_cold.hpp"
using namespace q4e;
constexpr int M = 24573;
int main() {
    Bench B;
    B.init();
    std::mt19937 rng(5);
    std::vector<uint8_t> w((size_t) M * 8 * Q6K_SB);
    std::vector<float> x((size_t) TMAX * N);
    for (auto& v : x) v = ((int) (rng() % 2001) - 1000) / 400.f;
    for (int rep = 0; rep < 2; ++rep) {
        for (int r = 0; r < M; ++r)
            for (int s = 0; s < 8; ++s) {
                uint8_t* b = w.data() + ((size_t) r * 8 + s) * Q6K_SB;
                if (rep && r >= 1000) {
                    std::memcpy(b, b - (size_t) 1000 * 8 * Q6K_SB, Q6K_SB);
                    continue;
                }
                for (int i = 0; i < 208; ++i) b[i] = (uint8_t) rng();
                const __half d = __float2half(4e-6f * (float) (1 + rng() % 100));
                std::memcpy(b + 208, &d, 2);
            }
        uint8_t* W = up(w);
        float *X = up(x), *Y, *tab = up(std::vector<float>(TMAX * DH_BLOCKS * 4 + 32)), *o1 = up(std::vector<float>(3 * TMAX)), *o2 = up(std::vector<float>(3 * TMAX));
        CK(cudaMalloc(&Y, (size_t) TMAX * M * 4));
        auto run = [&](auto tt) {
            constexpr int T = decltype(tt)::value, TT = T <= 2 ? 8 : T, NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG;
            int* pT = up(std::vector<int>{T});
            auto now = [&] {
                k_bk<T_Q6_K, 4, TT><<<(M + 127) / 128, 256, 0, B.st>>>(W, (size_t) 8 * Q6K_SB, N, X, N, Y, M, M, pT);
                k_w_argmax_p<<<TMAX, 1024, 0, B.st>>>(Y, M, M, o1, pT);
            };
            auto neu = [&] {
                k_d_head<TN><<<dim3(DH_BLOCKS / NG, NG), 640, (size_t) TN * (N / 64) * 68 * 4, B.st>>>(W, X, N, M, o2, tab, (unsigned*) (tab + TMAX * DH_BLOCKS * 4));
            };
            now(), neu();
            CK(cudaDeviceSynchronize());
            float a[2] = {0, 0}, b[2] = {0, 0};
            if (!rep) B.time(now, a[0], a[1]), B.time(neu, b[0], b[1]);
            now(), neu();
            CK(cudaDeviceSynchronize());
            const auto u = down(o1, 3 * T), v = down(o2, 3 * T);
            bool same = true;
            float worst = 0.f;
            for (int t = 0; t < T; ++t) {
                same = same && !std::memcmp(&u[3 * t], &v[3 * t], 8);
                worst = std::max(worst, std::fabs(u[3 * t + 2] - v[3 * t + 2]) / u[3 * t + 2]);
            }
            std::printf("%s T %d: now warm %6.1f cold %6.1f us | k_d_head %6.1f %6.1f us | %s, sums within %.1e, count left %u\n", rep ? "repeating" : "random   ", T, a[0], a[1], b[0], b[1],
                        same ? "same bits" : "DIFFERENT", worst, *(unsigned*) down(tab + TMAX * DH_BLOCKS * 4, 1).data());
        };
        run(std::integral_constant<int, 1>{}), run(std::integral_constant<int, 2>{}), run(std::integral_constant<int, 3>{}), run(std::integral_constant<int, 4>{});
        run(std::integral_constant<int, 5>{}), run(std::integral_constant<int, 6>{}), run(std::integral_constant<int, 7>{}), run(std::integral_constant<int, 8>{});
        CK(cudaFree(W));
    }
    cudaFuncAttributes f;
    CK(cudaFuncGetAttributes(&f, k_d_head<3>));
    std::printf("k_d_head<3>: %d registers, %d B spilled\n", f.numRegs, (int) f.localSizeBytes);
    return 0;
}
