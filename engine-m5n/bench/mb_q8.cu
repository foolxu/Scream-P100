// mb_q8.cu (21 Dec 2026): the Q8_0 dense kernels (k_mv3q, k_mvTq, k_q8_f32) on one P100, for every dense matrix shape a card holds.
// Checks, bit for bit, with power-of-two scales (A) and random f16 scales (B):
//   k_mv3q (plain, act + acc, unroll 8) == a host emulation of the Q8_0 order (a lane's 16-column chunks in order, fmaf of d * q in
//   column order, warp_sum's xor tree); k_mvTq[t] == k_mv3q(x[t]) for T = 1..4; k_q8_f32 == d * q on the host
// and times k_mv3 (BF16, the 5b23cec upload's matrices) against k_mv3q (Q8_0) with the engine's rows a warp.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_q8 bench/mb_q8.cu && ./mb_q8 [REPS]
#include "../src/m5n_win.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace m5n;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

struct Shape { const char* name; int rows, cols; };

// host: the Q8_0 order for one row; act 1: relu2c-free check (act is checked on the card against acc == 0 below)
static float host_dot(const std::vector<float>& w, size_t off, const float* x, int cols) {
    float v[32];
    for (int l = 0; l < 32; ++l) {
        float s = 0.f;
        for (int c = l; c < cols / 16; c += 32)
            for (int j = 0; j < 16; ++j) s = std::fmaf(w[off + 16 * c + j], x[16 * c + j], s);
        v[l] = s;
    }
    for (int o = 16; o; o >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ o];
        memcpy(v, n, sizeof v);
    }
    return v[0];
}

static int rpw_of(int rows) { return rows >= 32768 ? 4 : rows >= 4096 ? 2 : 1; }
static void mv_bf(const uint16_t* W, int cols, int rows, const float* x, float* y) {
    const int r = rpw_of(rows), g = (rows + 8 * r - 1) / (8 * r);
    if (r == 4) k_mv3<4, 4><<<g, 256>>>(W, cols, rows, x, y, 0, 0);
    else if (r == 2) k_mv3<2, 4><<<g, 256>>>(W, cols, rows, x, y, 0, 0);
    else k_mv3<1, 4><<<g, 256>>>(W, cols, rows, x, y, 0, 0);
}
static void mv_q8(const int8_t* Q, const uint16_t* S, int cols, int rows, const float* x, float* y, int act = 0, int acc = 0, int unr = 4) {
    (void) unr;   // the engine's rule (mvq): 4 rows a warp from 1024 rows, else 2
    if (rows >= 1024) k_mv3q<4, 1><<<(rows + 31) / 32, 256>>>(Q, S, cols, rows, x, y, act, acc);
    else k_mv3q<2, 1><<<(rows + 15) / 16, 256>>>(Q, S, cols, rows, x, y, act, acc);
}
// a window's T vectors (x rows ldx = cols, y rows ldy = rows), R rows a warp
template <int T, int R>
static void mvTq_tr(const int8_t* Q, const uint16_t* S, int cols, int rows, const float* x, float* y) {
    k_mvTq<T, R><<<(rows + 8 * R - 1) / (8 * R), 256>>>(Q, S, cols, rows, x, cols, y, rows, 0, 0);
}
// any RPW x G (timing and bits against the default)
template <int R, int G>
static void mvq_rg(const int8_t* Q, const uint16_t* S, int cols, int rows, const float* x, float* y) {
    k_mv3q<R, G><<<(rows + 8 * R - 1) / (8 * R), 256>>>(Q, S, cols, rows, x, y, 0, 0);
}
template <int T>
static void mvTq(const int8_t* Q, const uint16_t* S, int cols, int rows, const float* x, float* y) {
    const int r = rpw_of(rows), g = (rows + 8 * r - 1) / (8 * r);
    if (r == 4) k_mvTq<T, 4><<<g, 256>>>(Q, S, cols, rows, x, cols, y, rows, 0, 0);
    else if (r == 2) k_mvTq<T, 2><<<g, 256>>>(Q, S, cols, rows, x, cols, y, rows, 0, 0);
    else k_mvTq<T, 1><<<g, 256>>>(Q, S, cols, rows, x, cols, y, rows, 0, 0);
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200;
    const Shape shapes[] = {{"gdp gw", GROWS_C, N}, {"gdp gwo", N, GZ_C},      {"mqa aw", AROWS_C, N}, {"mqa iqb", IH * ID, N},
                            {"mqa awo", N, QHC * HD}, {"ffn fu", FDC, N},      {"ffn fd", N, FDC},     {"moe ldown", LAT, N},
                            {"moe lup", N, LATC},     {"moe su", FSC, N},      {"moe sd", N, FSC},     {"mtp eh", N, 2 * N},
                            {"head out", VH, N}};
    std::mt19937 rng(76);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> qd(-128, 127), ed(5, 12), bd(0, 65535);
    std::uniform_real_distribution<float> sd(0.0005f, 0.03f);
    int bad = 0;
    double tb_all = 0, tq_all = 0, tbest_all = 0;
    double tw_all[5][5] = {};
    printf("%-10s %7s %6s | %-18s | %9s %9s %6s\n", "matrix", "rows", "cols", "bits (A, B)", "bf16 us", "q8 us", "x");
    for (const Shape& sh : shapes) {
        const int rows = sh.rows, cols = sh.cols, nb = cols / 32;
        const size_t n = (size_t) rows * cols;
        std::vector<int8_t> q(n);
        std::vector<uint16_t> sc[2] = {std::vector<uint16_t>((size_t) rows * nb), std::vector<uint16_t>((size_t) rows * nb)}, bf(n);
        for (auto& v : q) v = (int8_t) qd(rng);
        for (auto& v : sc[0]) v = __half_as_ushort(__float2half(std::ldexp(1.f, -ed(rng))));
        for (auto& v : sc[1]) v = __half_as_ushort(__float2half(sd(rng)));
        for (auto& v : bf) v = (uint16_t) (0x3c00 + bd(rng) % 0x0200);   // BF16 values for the timing only
        std::vector<float> x(4 * (size_t) cols), y0((size_t) 4 * rows);
        for (auto& v : x) v = nd(rng);
        for (auto& v : y0) v = nd(rng);
        int8_t* dq; uint16_t *ds[2], *dbf; float *dx, *y1, *y2, *w2;
        CK(cudaMalloc(&dq, n)); CK(cudaMalloc(&ds[0], nb * (size_t) rows * 2)); CK(cudaMalloc(&ds[1], nb * (size_t) rows * 2));
        CK(cudaMalloc(&dbf, n * 2)); CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&y1, y0.size() * 4)); CK(cudaMalloc(&y2, y0.size() * 4));
        CK(cudaMalloc(&w2, n * 4));
        CK(cudaMemcpy(dq, q.data(), n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbf, bf.data(), n * 2, cudaMemcpyHostToDevice));
        for (int k = 0; k < 2; ++k) CK(cudaMemcpy(ds[k], sc[k].data(), sc[k].size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> a(y0.size()), b(y0.size());
        auto get = [&](float* d, std::vector<float>& h) { CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost)); };
        bool ok[2] = {true, true};
        const int step = rows > 20000 ? 97 : 1;
        for (int k = 0; k < 2; ++k) {
            std::vector<float> w(n);
            for (size_t i = 0; i < n; ++i) w[i] = h2f(sc[k][i / 32]) * (float) q[i];
            // k_mv3q vs the host
            mv_q8(dq, ds[k], cols, rows, dx, y2); get(y2, b);
            for (int r = 0; r < rows && ok[k]; r += step) ok[k] = bits(host_dot(w, (size_t) r * cols, x.data(), cols)) == bits(b[r]);
            // act + acc: relu2c of the same sum added to y0 (the card's relu2c on both sides)
            CK(cudaMemcpy(y1, y0.data(), rows * 4, cudaMemcpyHostToDevice));
            mv_q8(dq, ds[k], cols, rows, dx, y1, 1, 1); get(y1, a);
            CK(cudaMemcpy(y1, b.data(), rows * 4, cudaMemcpyHostToDevice));
            k_relu2c<<<64, 256>>>(y1, rows); get(y1, b);
            for (int r = 0; r < rows && ok[k]; ++r) ok[k] = bits(y0[r] + b[r]) == bits(a[r]);
            // unroll 8 (the short rows) == unroll 4
            mv_q8(dq, ds[k], cols, rows, dx, y1); mv_q8(dq, ds[k], cols, rows, dx, y2, 0, 0, 8); get(y1, a); get(y2, b);
            ok[k] = ok[k] && memcmp(a.data(), b.data(), rows * 4) == 0;
            // k_mvTq[t] == k_mv3q(x[t]), T = 1..4
            for (int T = 1; T <= 4 && ok[k]; ++T) {
                if (T == 1) mvTq<1>(dq, ds[k], cols, rows, dx, y1);
                if (T == 2) mvTq<2>(dq, ds[k], cols, rows, dx, y1);
                if (T == 3) mvTq<3>(dq, ds[k], cols, rows, dx, y1);
                if (T == 4) mvTq<4>(dq, ds[k], cols, rows, dx, y1);
                get(y1, a);
                for (int t = 0; t < T && ok[k]; ++t) {
                    mv_q8(dq, ds[k], cols, rows, dx + (size_t) t * cols, y2); get(y2, b);
                    ok[k] = memcmp(a.data() + (size_t) t * rows, b.data(), (size_t) rows * 4) == 0;
                }
            }
            // k_q8_f32 == d * q
            k_q8_f32<<<4096, 256>>>(dq, ds[k], n, w2);
            CK(cudaDeviceSynchronize());
            std::vector<float> hw(n);
            CK(cudaMemcpy(hw.data(), w2, n * 4, cudaMemcpyDeviceToHost));
            ok[k] = ok[k] && memcmp(hw.data(), w.data(), n * 4) == 0;
        }
        // timing
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float tb = 0, tq = 0, tq8 = 0;
        for (int i = 0; i < 10; ++i) { mv_bf(dbf, cols, rows, dx, y1); mv_q8(dq, ds[1], cols, rows, dx, y2); }
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) mv_bf(dbf, cols, rows, dx, y1);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&tb, e0, e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) mv_q8(dq, ds[1], cols, rows, dx, y2);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&tq, e0, e1));
        tb = tb * 1000.f / reps, tq = tq * 1000.f / reps;
        (void) tq8;
        // windows: k_mvTq<T, R>, each vector the single path's bits, its time against T single products
        std::string var;
        float best = tq;
        char bestn[16] = "def";
        auto tryw = [&](int T, int R, auto fn) {
            fn(); get(y1, a);
            bool same = true;
            for (int t = 0; t < T && same; ++t) {
                mv_q8(dq, ds[1], cols, rows, dx + (size_t) t * cols, y2); get(y2, b);
                same = memcmp(a.data() + (size_t) t * rows, b.data(), (size_t) rows * 4) == 0;
            }
            float tw = 0;
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) fn();
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&tw, e0, e1));
            tw = tw * 1000.f / reps;
            tw_all[T][R] += tw;
            char buf[64];
            snprintf(buf, sizeof buf, " T%dR%d %.1f (%.2f)%s", T, R, tw, tw / (T * tq), same ? "" : ":DIFFERENT");
            var += buf;
            bad += !same;
        };
#define W(T, R) tryw(T, R, [&] { mvTq_tr<T, R>(dq, ds[1], cols, rows, dx, y1); })
        W(2, 2); W(2, 4); W(3, 2); W(3, 4); W(4, 2); W(4, 4);
#undef W
        tb_all += tb, tq_all += tq, tbest_all += best;
        char okc[64];
        snprintf(okc, sizeof okc, "%s, %s", ok[0] ? "same" : "DIFFERENT", ok[1] ? "same" : "DIFFERENT");
        bad += !ok[0] + !ok[1];
        printf("%-10s %7d %6d | %-18s | %9.1f %9.1f %6.2f  best %s %.1f (x %.2f)\n             %s\n", sh.name, rows, cols, okc, tb, tq,
               tb / tq, bestn, best, tb / best, var.c_str());
        CK(cudaFree(dq)); CK(cudaFree(ds[0])); CK(cudaFree(ds[1])); CK(cudaFree(dbf)); CK(cudaFree(dx)); CK(cudaFree(y1)); CK(cudaFree(y2));
        CK(cudaFree(w2));
    }
    printf("\nall shapes once: bf16 %.0f us, q8 %.0f us (x %.2f), q8 best each %.0f us (x %.2f)\n", tb_all, tq_all, tb_all / tq_all,
           tbest_all, tb_all / tbest_all);
    for (int T = 2; T <= 4; ++T)
        printf("windows T %d: R2 %.0f us, R4 %.0f us, against %d single products %.0f us (%.2f / %.2f)\n", T, tw_all[T][2], tw_all[T][4], T,
               T * tq_all, tw_all[T][2] / (T * tq_all), tw_all[T][4] / (T * tq_all));
    printf(bad ? "mb_q8: %d checks DIFFERENT\n" : "mb_q8: every check the same bits\n", bad);
    return bad != 0;
}
