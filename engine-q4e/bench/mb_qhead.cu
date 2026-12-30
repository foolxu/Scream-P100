// mb_qhead.cu OUT.BIN X.BIN VOCAB.BIN [ROWS] (28 Dec 2026, 404 Engine): q4e_head.cuh against k_w_head and k_d_head, on the file's own output matrix and the inputs of a real run (Q4E_XDUMP): the winner and
// its logit bit for bit over all windows, the rows left over, the draft's probability, times. X.BIN: records of T, x [T][2048], the draft head's x [T][2048]
#include <algorithm>
#include <cuda_fp16.h>
#include <string>
#include <type_traits>
#ifndef T_ONLY
#define T_ONLY 3
#endif
#define QH_COUNT
#include "mb_chain_fw.hpp"
#include "q4e_head.cuh"
static std::vector<char> rd(const char* p) { FILE* f = std::fopen(p, "rb"); if (!f) { std::perror(p); std::exit(1); } std::fseek(f, 0, SEEK_END); std::vector<char> v(std::ftell(f)); std::rewind(f); if (std::fread(v.data(), 1, v.size(), f) != v.size()) std::exit(1); std::fclose(f); return v; }
template <int BITS> static void pack(const uint8_t* W, int M, const int* ids, uint32_t*& P, float4*& se, cudaStream_t st) {
    const size_t n = (size_t) (M + QH_G - 1) / QH_G * QH_G * 256 * BITS; CK(cudaMalloc(&P, n)); CK(cudaMalloc(&se, (size_t) M * 16)); CK(cudaMemset(P, 0, n)); k_qh_pack<BITS><<<M, 64, 0, st>>>(W, M, P, se, ids, 0, -1); CK(cudaStreamSynchronize(st));
}
int main(int argc, char** argv) {
    constexpr int T = T_ONLY, V = 248320, M = V / 2; Bench B; B.init(); const auto o = rd(argv[1]), xb = rd(argv[2]), vb = rd(argv[3]); constexpr size_t RB = 8 * Q6K_SB;
    auto rows = [&](const std::vector<int>& id) { std::vector<uint8_t> r(id.size() * RB); for (size_t i = 0; i < id.size(); ++i) for (int s = 0; s < 8; ++s) std::memcpy(&r[i * RB + s * Q6K_SB], &o[((size_t) id[i] * 8 + s) * 210], 210); return up(r); };
    std::vector<int> first(M); for (int i = 0; i < M; ++i) first[i] = i; const uint8_t* W = rows(first);
    std::vector<int> dl((const int*) vb.data(), (const int*) vb.data() + vb.size() / 4); dl.resize((dl.size() + 1) / 2); const int ND = dl.size(); const uint8_t* DW = rows(dl); const int* ids = up(dl);
    uint32_t *P, *DP; float4 *se, *dse; pack<4>(W, M, nullptr, P, se, B.st); pack<2>(DW, ND, ids, DP, dse, B.st);
    { const auto a = down(se, M), d = down(dse, ND); double e = 0, f = 0; for (auto& q : a) e += q.y; for (auto& q : d) f += q.y; std::printf("|w - copy|: 4 bits %.4f, 2 bits %.4f on average; %d draft rows a card\n", e / M, f / ND, ND); }
    std::vector<float> x[2]; for (size_t p = 0; p < xb.size();) { int t; std::memcpy(&t, &xb[p], 4); const float* f = (const float*) &xb[p + 4]; for (int k = 0; k < 2; ++k) x[k].insert(x[k].end(), f + (size_t) k * t * N, f + (size_t) (k + 1) * t * N); p += 4 + (size_t) 8 * t * N; }
    const int nw = x[0].size() / N / T; const float *X[2] = {up(x[0]), up(x[1])}; float *Y = dz<float>((size_t) T * M), *o1 = dz<float>(48), *o2 = dz<float>(48), *hx = dz<float>(T * N), *tab = dz<float>(TMAX * DH_BLOCKS * 4 + 32);
    unsigned long long *b1 = dz<unsigned long long>(16), *b2 = dz<unsigned long long>(16); unsigned *d1 = dz<unsigned>(1), *d2 = dz<unsigned>(1); const int* pos = up(std::vector<int>{100});
    for (float temp : {0.f, 0.7f}) {
        NoiseKey key{temp, 12345u, 678u, 0u}; const NoiseKey* nk = up(std::vector<NoiseKey>{key});
        for (int dr = 0; dr < 2; ++dr) {
            unsigned* w = dz<unsigned>(2 * QH_GR * QH_T * QH_NB, 0xFF); unsigned* mf = dz<unsigned>(64); float* sm = dz<float>(16); unsigned* mn = dz<unsigned>(2 * QH_GR * QH_T, 0xFF); const QhWords ws{w, mf, mf + 60, sm, 0u, mn, mn}; const dim3 g(56, 1);
            auto now = [&](int i) { const float* q = X[dr] + (size_t) i * T * N; if (dr) k_d_head_n<T><<<g, 640, (size_t) T * (N / 64) * 68 * 4, B.st>>>(DW, q, N, ND, o1, tab, (unsigned*) (tab + TMAX * DH_BLOCKS * 4), ids, pos, nk); else k_w_head_n<T><<<g, 640, (size_t) T * (N / 64) * 68 * 4, B.st>>>(W, q, N, Y, M, M, 0, o1, b1, d1, pos, nk); };
            auto neu = [&](int i) { const float* q = X[dr] + (size_t) i * T * N; if (dr) k_q_head<T, true><<<g, QH_W * 32, QhShape<T, true>::SM, B.st>>>(DP, dse, DW, ND, 0, q, o2, hx, ws, b2, d2, pos, nk); else k_q_head<T, false><<<g, QH_W * 32, QhShape<T, false>::SM, B.st>>>(P, se, W, M, 0, q, o2, hx, ws, b2, d2, pos, nk); };
            int bad = 0; double far = 0, worst = 0; std::vector<unsigned> left; unsigned was = 0; const int step = std::max(1, nw / 1500), F = dr ? 3 : 2;
            for (int i = 0; i < nw; i += step) {
                now(i), neu(i); CK(cudaStreamSynchronize(B.st)); const auto a = down(o1, 48), b = down(o2, 48); for (int t = 0; t < T; ++t) { const bool same = !std::memcmp(&a[F * t], &b[F * t], 8); bad += !same; if (dr) { const double r = std::fabs(b[3 * t + 2] / a[3 * t + 2] - 1); far += r, worst = std::max(worst, r); } }
                const unsigned n = down(mf + 56, 1)[0]; left.push_back(n - was); was = n;
            }
            std::sort(left.begin(), left.end()); auto pc = [&](double p) { return left[(size_t) (p * (left.size() - 1))]; };
            std::printf("T %d %s temperature %.1f: %zu windows, %d tokens DIFFERENT; rows left over a card: median %u, 90 %% %u, 99 %% %u, most %u%s", T, dr ? "draft head " : "output head", temp, left.size(), bad, pc(.5), pc(.9), pc(.99), pc(1), dr ? "; " : "\n");
            if (dr) std::printf("the sum: off by %.3f on average, %.2f at most\n", far / left.size() / T, worst);
            float a[2], b[2]; int i = 0, j = 0; B.time([&] { now((i += 7) % nw); }, a[0], a[1]); B.time([&] { neu((j += 7) % nw); }, b[0], b[1]);
            std::printf("    now warm %.1f cold %.1f us, two steps warm %.1f cold %.1f us\n", a[0], a[1], b[0], b[1]); std::fflush(stdout);
#ifdef Q4E_STAMP
            Cmp C{B, T, {}}; C.lines([&] { neu((j += 7) % nw); });
#endif
        }
    }
    cudaFuncAttributes f; CK(cudaFuncGetAttributes(&f, k_q_head<T, false>)); std::printf("k_q_head<%d>: %d registers, %d B spilled; ", T, f.numRegs, (int) f.localSizeBytes); CK(cudaFuncGetAttributes(&f, k_q_head<T, true>)); std::printf("draft %d, %d B\n", f.numRegs, (int) f.localSizeBytes);
}
