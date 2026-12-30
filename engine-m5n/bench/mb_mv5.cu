// mb_mv5.cu (29 Dec 2026): the Q8_0 products of a token and of a verify window: the kernel the engine picks now (k_mvTg / k_mvTs) against the
// ones with their loads a round ahead (k_mvTp). mb_mv5 [T,..] [SHAPES,]
#include "bench_race.cuh"
#include <unistd.h>
struct Sh { const char* name; int rows, cols, n; };
static const Sh sh[] = {{"gw", GROWS_C, N, 32}, {"gwo", N, GZ_C, 32}, {"aw", AROWS_C, N, 8}, {"awo", N, QHC * HD, 8}, {"fu", FDC, N, 4}, {"fd", N, FDC, 4},
                        {"su", FSC, N, 28}, {"sd", N, FSC, 28}, {"ldown", LAT, N, 28}, {"lup", N, LATC, 28}};
// short bursts with rests between them: the card stays at its full clock, as in the engine (a long run of these meets the 125 W limit and its clock falls)
static double ms(const std::function<void()>& f, int reps = 12) {
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 9; ++k) { usleep(3000); f(); CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(1000 * m / reps); }
    std::sort(t.begin(), t.end()); return t[4];
}
template <int T, int CC> static void go(const Sh& s, const int8_t* q, const uint16_t* d, const float* x, float* y1, float* y2, double& now, double& best) {
    const int M = s.rows, C = s.cols; const size_t sh = (size_t) 4 * T * C; if (sh > 49152) return;
    auto g = [&](int r, int b) { return (M + b / 32 * r - 1) / (b / 32 * r); };
    std::vector<float> a((size_t) T * M), b((size_t) T * M);
    auto old = [&] {   // mvs_run's choice (M5N_MVS=6), k_mv3q's where it has none
        if (T == 1 ? M == GROWS_C || M == FDC || (M == FSC && C == N) || (M == N && C == GZ_C) : M >= 2048 && C <= N) {
            if (T <= 2) k_mvTg<T, 2><<<112, 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0); else k_mvTg<T, 4><<<56, 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0);
        } else if (T == 1 && C < 2048) k_mv3q<4, 1><<<(M + 31) / 32, 256>>>(q, d, C, M, x, y1, 0, 0);
        else if (T == 1) { if (C == N) k_mvTs<T, 1><<<g(1, 512), 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0); else k_mvTs<T, 2><<<g(2, 512), 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0); }
        else if (M < 1024) k_mvTs<T, 1><<<g(1, 512), 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0);
        else k_mvTs<T, 4><<<g(4, 512), 512, sh>>>(q, d, C, M, x, C, y1, M, 0, 0);
    };
    const double o = ms(old); CK(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
    printf("%-5s T%d now %6.1f |", s.name, T, o); double bst = 1e9;
    auto neu = [&](const char* nm, const std::function<void()>& f) {
        CK(cudaMemset(y2, 0, b.size() * 4)); const double t = ms(f); CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
        const bool df = memcmp(a.data(), b.data(), a.size() * 4) != 0; printf(" %s %.1f%s", nm, t, df ? "!DIFF" : ""); bst = std::min(bst, t);
    };
#define P(R, B, G) neu("p" #R "/" #B "x" #G, [&] { k_mvTp<T, R, CC><<<56 * G, B>>>(q, d, M, x, C, y2, M, 0, 0); })
    P(1, 640, 1); P(2, 448, 1);
    printf(" | %.2f\n", bst / o); fflush(stdout); now += o * s.n, best += std::min(bst, o) * s.n;
}
template <int T> static void go_fd(const int8_t* q, const uint16_t* d, const float* x, float* y1, float* y2, double& now, double& best) {   // x does not fit into 48 KB
    constexpr int M = N, C = FDC;
    std::vector<float> a((size_t) T * M), b((size_t) T * M);
    const auto old = [&] { k_mvTq<T, 4><<<96, 256>>>(q, d, C, M, x, C, y1, M, 0, 0); };
    const double o = ms(old); CK(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
    printf("fd    T%d now %6.1f |", T, o); double bst = 1e9;
    const auto neu = [&](const char* nm, const std::function<void()>& f) {
        CK(cudaMemset(y2, 0, b.size() * 4)); const double t = ms(f); CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
        printf(" %s %.1f%s", nm, t, memcmp(a.data(), b.data(), a.size() * 4) ? "!DIFF" : ""); bst = std::min(bst, t);
    };
#define H(R, G, B) neu("h" #R "/" #G "/" #B, [&] { k_mvTp2<T, R, C, G><<<56, B>>>(q, d, M, x, C, y2, M, 0, 0); })
    H(1, 2, 896); H(1, 3, 608); H(1, 4, 448); H(1, 5, 352); H(2, 1, 896); H(2, 2, 448); H(2, 3, 320); H(4, 1, 448);
    printf(" | %.2f\n", bst / o); fflush(stdout); now += o * 4, best += std::min(bst, o) * 4;
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1,3", only = argc > 2 ? std::string(",") + argv[2] + "," : "";
    std::mt19937 g(7); const size_t MX = (size_t) GROWS_C * N;
    std::vector<int8_t> q(MX); for (size_t i = 0; i < MX; i += 4) { const uint32_t v = g(); memcpy(&q[i], &v, 4); }
    std::vector<uint16_t> sc(MX / 32); for (auto& v : sc) v = (uint16_t) (0x1400 + g() % 0x0c00);
    std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> x(4 * 8192); for (auto& v : x) v = nd(g);
    const int8_t* dq = put(q); const uint16_t* ds = put(sc); const float* dx = put(x); float *y1, *y2;
    CK(cudaMalloc(&y1, (size_t) 16 * GROWS_C)); CK(cudaMalloc(&y2, (size_t) 16 * GROWS_C));
    double now[5] = {}, best[5] = {};
    for (const Sh& s : sh) {
        if (!only.empty() && only.find("," + std::string(s.name) + ",") == std::string::npos) continue;
#define GO(CC) { if (ts.find('1') != std::string::npos) go<1, CC>(s, dq, ds, dx, y1, y2, now[1], best[1]); if (ts.find('3') != std::string::npos) { if constexpr (CC <= 4096) go<3, CC>(s, dq, ds, dx, y1, y2, now[3], best[3]); } }
        switch (s.cols) { case 384: GO(384) break; case 768: GO(768) break; case 2048: GO(2048) break; case 3072: GO(3072) break; case 6144: GO(6144) if (ts.find('3') != std::string::npos) go_fd<3>(dq, ds, dx, y1, y2, now[3], best[3]); if (ts.find('4') != std::string::npos) go_fd<4>(dq, ds, dx, y1, y2, now[4], best[4]); break; default: printf("%d columns?\n", s.cols); }
    }
    for (int T = 1; T <= 4; ++T) if (now[T] > 0) printf("T%d: a card's products a window %.0f -> %.0f us\n", T, now[T], best[T]);
}
