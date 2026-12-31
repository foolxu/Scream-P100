// learn_guess.cu (31 Dec 2026): how well a layer's experts can be told before its router has run, from what HY41_GRAB=NAME wrote, and how much a matrix learned
// for that purpose tells better than the router itself. The learned one is the router plus a ridge regression of what it gets wrong (the logits).
//   learn_guess NAME.il [tokens to learn from, the rest is the test] [ridge]
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
constexpr int N = 3072, NE = 512, TK = 16, REC = 2 * N + 3 * NE;
static void ck(int e, int l) { if (e) { std::fprintf(stderr, "learn_guess.cu:%d: error %d\n", l, e); std::exit(1); } }
#define CK(x) ck((int) (x), __LINE__)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int> best(const float* l, const float* b, int k) {   // the k best of sigmoid(logit) + bias, the best first
    std::vector<float> s(NE);
    std::vector<int> o(NE);
    for (int e = 0; e < NE; ++e) s[e] = 1.f / (1.f + std::exp(-l[e])) + b[e], o[e] = e;
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) { return s[x] > s[y]; });
    o.resize(k);
    return o;
}
// a guess's logits against the real ones: picks met; and of the experts that are seldom picked (outside of those that cover 3/4 of the picks: the ones a card would
// have to fetch): how often the first, second .. of them that the guess names (among its 16 best) is picked, and how many of those needed are among the first 9
static void judge(const char* what, const std::vector<float>& g, const std::vector<float>& y, const float* bias, size_t n, const std::vector<char>& seldom) {
    double met = 0, need = 0, got9 = 0, at[9] = {}, of[9] = {};
    for (size_t t = 0; t < n; ++t) {
        const auto a = best(&g[t * NE], bias, TK), b = best(&y[t * NE], bias, TK);
        std::vector<char> p(NE, 0);
        for (int e : b) p[e] = 1, need += seldom[e];
        int k = 0;
        for (int e : a) {
            met += p[e];
            if (seldom[e] && k < 9) at[k] += p[e], ++of[k], got9 += p[e], ++k;
        }
    }
    std::printf("%-34s %5.1f %% of the picks; seldom ones: %.2f a token, the guess's first ones right:", what, 100 * met / (TK * n), need / n);
    for (int k = 0; k < 6; ++k) std::printf(" %.0f", 100 * at[k] / std::max(1., of[k]));
    std::printf(" %%, %.0f %% of them all found, %.0f %% of the named right\n", 100 * got9 / need, 100 * got9 / std::max(1., of[0] + of[1] + of[2] + of[3] + of[4] + of[5] + of[6] + of[7] + of[8]));
}
int main(int argc, char** argv) {
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 1;
    std::fseek(f, 0, SEEK_END);
    const size_t n = ((size_t) std::ftell(f) / 4 - NE) / REC, nl = argc > 2 ? std::min(n, (size_t) std::atol(argv[2])) : n * 85 / 100, nt = n - nl;
    std::rewind(f);
    std::vector<float> bias(NE), rec(REC), y(n * NE), g[2] = {std::vector<float>(n * NE), std::vector<float>(n * NE)}, x[2] = {std::vector<float>(n * N), std::vector<float>(n * N)};
    if (std::fread(bias.data(), 4, NE, f) != NE) return 1;
    for (size_t t = 0; t < n; ++t) {
        if (std::fread(rec.data(), 4, REC, f) != REC) return 1;
        for (int k = 0; k < 2; ++k) std::memcpy(&x[k][t * N], &rec[k * N], N * 4), std::memcpy(&g[k][t * NE], &rec[2 * N + k * NE], NE * 4);
        std::memcpy(&y[t * NE], &rec[2 * N + 2 * NE], NE * 4);
    }
    std::vector<double> use(NE, 0);
    for (size_t t = 0; t < n; ++t) for (int e : best(&y[t * NE], bias.data(), TK)) ++use[e];
    std::vector<int> o(NE);
    for (int e = 0; e < NE; ++e) o[e] = e;
    std::sort(o.begin(), o.end(), [&](int a, int b) { return use[a] > use[b]; });
    std::vector<char> seldom(NE, 1);
    double c = 0;
    int often = 0;
    for (int e : o) { if (c >= 0.75 * TK * n) break; c += use[e], seldom[e] = 0, ++often; }
    std::printf("%zu tokens, %zu to learn from; %d experts cover 3/4 of the picks\n", n, nl, often);
    const std::vector<float> yt(y.begin() + nl * NE, y.end());
    cublasHandle_t h;
    CK(cublasCreate(&h));
    for (int k = 1; k >= 0; --k) {
        const char* from = k ? "before the attention" : "before the experts of the layer before";
        std::printf("read %s\n", from);
        judge("  the router", std::vector<float>(g[k].begin() + nl * NE, g[k].end()), yt, bias.data(), nt, seldom);
        double *A, *B, *X, *Y;
        const int M = 2048;
        CK(cudaMalloc(&A, (size_t) N * N * 8)), CK(cudaMalloc(&B, (size_t) N * NE * 8)), CK(cudaMalloc(&X, (size_t) M * N * 8)), CK(cudaMalloc(&Y, (size_t) M * NE * 8));
        CK(cudaMemset(A, 0, (size_t) N * N * 8)), CK(cudaMemset(B, 0, (size_t) N * NE * 8));
        const double one = 1, t0 = now();
        std::vector<double> dx((size_t) M * N), dy((size_t) M * NE);
        double tr = 0;
        for (size_t t = 0; t < nl; t += M) {
            const int m = (int) std::min((size_t) M, nl - t);
            for (size_t i = 0; i < (size_t) m * N; ++i) dx[i] = x[k][t * N + i], tr += dx[i] * dx[i];
            for (size_t i = 0; i < (size_t) m * NE; ++i) dy[i] = (double) y[t * NE + i] - g[k][t * NE + i];
            CK(cudaMemcpy(X, dx.data(), (size_t) m * N * 8, cudaMemcpyHostToDevice)), CK(cudaMemcpy(Y, dy.data(), (size_t) m * NE * 8, cudaMemcpyHostToDevice));
            CK(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, m, &one, X, N, &one, A, N));                      // (a token is a column)
            CK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, N, NE, m, &one, X, N, Y, NE, &one, B, N));                    // X Y^T
        }
        std::vector<double> a0((size_t) N * N), b0((size_t) N * NE);
        CK(cudaMemcpy(a0.data(), A, a0.size() * 8, cudaMemcpyDeviceToHost)), CK(cudaMemcpy(b0.data(), B, b0.size() * 8, cudaMemcpyDeviceToHost));
        for (double lam : argc > 3 ? std::vector<double>{std::atof(argv[3])} : std::vector<double>{0.03, 0.3, 3.}) {
            CK(cudaMemcpy(A, a0.data(), a0.size() * 8, cudaMemcpyHostToDevice)), CK(cudaMemcpy(B, b0.data(), b0.size() * 8, cudaMemcpyHostToDevice));
            const double ridge = lam * tr / N, m1 = -1;   // (the inputs' mean square, times lam)
            // A = L L^T in blocks: the diagonal ones here, the rest on the card
            constexpr int Q = 128;
            std::vector<double> d(Q * Q);
            for (int j = 0; j < N; j += Q) {
                double* D = A + (size_t) j * N + j;
                CK(cudaMemcpy2D(d.data(), Q * 8, D, (size_t) N * 8, Q * 8, Q, cudaMemcpyDeviceToHost));
                for (int i = 0; i < Q; ++i) d[(size_t) i * Q + i] += ridge;
                for (int p = 0; p < Q; ++p) {
                    for (int q = 0; q < p; ++q) for (int i = p; i < Q; ++i) d[(size_t) p * Q + i] -= d[(size_t) q * Q + i] * d[(size_t) q * Q + p];
                    const double s = std::sqrt(d[(size_t) p * Q + p]);
                    for (int i = p; i < Q; ++i) d[(size_t) p * Q + i] /= s;
                }
                CK(cudaMemcpy2D(D, (size_t) N * 8, d.data(), Q * 8, Q * 8, Q, cudaMemcpyHostToDevice));
                const int r = N - j - Q;
                if (r <= 0) break;
                CK(cublasDtrsm(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, r, Q, &one, D, N, D + Q, N));
                CK(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, r, Q, &m1, D + Q, N, &one, D + Q + (size_t) Q * N, N));
            }
            CK(cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, N, NE, &one, A, N, B, N));
            CK(cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, N, NE, &one, A, N, B, N));
            std::vector<double> w((size_t) N * NE);
            CK(cudaMemcpy(w.data(), B, w.size() * 8, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (double v : w) ok &= std::isfinite(v);
            // the test's logits: the router's own plus the learned part
            std::vector<float> p(nt * NE);
            const double zero = 0;
            for (size_t t = 0; t < nt; t += M) {
                const int m = (int) std::min((size_t) M, nt - t);
                for (size_t i = 0; i < (size_t) m * N; ++i) dx[i] = x[k][(nl + t) * N + i];
                CK(cudaMemcpy(X, dx.data(), (size_t) m * N * 8, cudaMemcpyHostToDevice));
                CK(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, NE, m, N, &one, B, N, X, N, &zero, Y, NE));
                CK(cudaMemcpy(dy.data(), Y, (size_t) m * NE * 8, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < (size_t) m * NE; ++i) p[t * NE + i] = g[k][(nl + t) * NE + i] + (float) dy[i];
            }
            char s[80];
            std::snprintf(s, sizeof s, "  learned, ridge %g%s", lam, ok ? "" : " (NOT FINITE)");
            judge(s, p, yt, bias.data(), nt, seldom), std::fflush(stdout);
        }
        CK(cudaFree(A)), CK(cudaFree(B)), CK(cudaFree(X)), CK(cudaFree(Y));
        std::printf("  (%.1f s)\n", now() - t0);
    }
}
