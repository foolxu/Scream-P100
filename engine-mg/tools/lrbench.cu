// lrbench.cu (21 Dec 2026): k_lr (a lane = a row, IL32 weights) for 1..8 tokens against k_mv16 on card 0: time, distance from the f32
// product (k_mv2 DT 1), and that a token's bits do not depend on the window. lrbench GGUF [T,T,..] [cfg filter]
#include "gguf_min.hpp"
#include "mg_lr.cuh"

#include <algorithm>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace mg;
static double timeit(const std::function<void()>& f, int reps) {
    f();
    CK(cudaDeviceSynchronize());
    std::vector<double> v;
    for (int k = 0; k < 5; ++k) {
        const double t0 = now_s();
        for (int i = 0; i < reps; ++i) f();
        CK(cudaDeviceSynchronize());
        v.push_back((now_s() - t0) / reps * 1e6);
    }
    std::sort(v.begin(), v.end());
    return v[2];
}
struct Dev { uint4* xh; float *ss, *ssn, *un; };
template <int TT, int RL, int WPB, int TS>
static void go(const uint4* W, int M, int nb, Dev P, float* y, int ldy, int seg) {
    k_lr<TT, RL, WPB, TS><<<dim3((M / 32 + WPB * RL - 1) / (WPB * RL), seg), WPB * 32>>>(W, M, nb, P.xh, P.ssn, P.un, y, ldy, (size_t) TT * ldy);
}
struct Cfg { int T, rl, wpb, ts; void (*f)(const uint4*, int, int, Dev, float*, int, int); };
#define C(T, RL, W, TS) {T, RL, W, TS, go<T, RL, W, TS>}
#define CT(T) C(T, 1, 2, 4), C(T, 1, 4, 4), C(T, 2, 4, 4), C(T, 1, 4, 8), C(T, 1, 8, 8), C(T, 2, 8, 8)
static const Cfg cfgs[] = {CT(1), CT(2), CT(3), CT(4), CT(5), CT(6), CT(7), CT(8)};
int main(int argc, char** argv) {
    q4e::GgufMin g(argv[1]);
    CK(cudaSetDevice(0));
    struct Sh { const char* name; std::vector<const char*> n; std::vector<int> rows; int M, nb, stg, wpb, rpw; double k; std::vector<int> segs; };
    std::vector<Sh> sh = {
        {"qkvg", {"blk.7.attn_q.weight", "blk.7.attn_k.weight", "blk.7.attn_v.weight", "blk.7.attn_gate.weight"}, {QC, HD, HD, QC}, 2 * QC + 2 * HD, NBN, 0, 8, 4, 52, {4, 6}},
        {"o", {"blk.7.attn_output.weight"}, {N}, N, NBO, 0, 16, 4, 52, {2, 4}},
        {"gu", {"blk.7.ffn_gate.weight", "blk.7.ffn_up.weight"}, {FFC, FFC}, 2 * FFC, NBN, 0, 32, 4, 52, {2, 3, 4}},
        {"down", {"blk.7.ffn_down.weight"}, {N}, N, NBD, 1, 16, 4, 52, {3, 4, 6}},
        {"head", {"output.weight"}, {VH}, VH, NBN, 0, 8, 4, 1, {1, 2}}};
    const int TM = 8;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) TM * 2 * FFC);
    for (auto& v : hx) v = nd(rng);
    float *x, *y, *z;
    CK(cudaMalloc((void**) &x, hx.size() * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &y, (size_t) TM * VH * 4));
    CK(cudaMalloc((void**) &z, (size_t) TM * VH * 4 * 2));
    Dev P;
    CK(cudaMalloc((void**) &P.xh, (size_t) TM * NBD * 32 * 16));
    CK(cudaMalloc((void**) &P.ss, (size_t) TM * NBD * 8 * 4));
    CK(cudaMalloc((void**) &P.ssn, (size_t) TM * NBD * 8 * 4));
    CK(cudaMalloc((void**) &P.un, TM * 4));
    double one = 0, tot[9] = {};
    for (auto& s : sh) {
        std::vector<uint8_t> h, hi;
        for (size_t i = 0; i < s.n.size(); ++i) {
            const auto& t = g.t(s.n[i]);
            const size_t rb = (size_t) (t.ne[0] / QK) * QB;
            for (int r = 0; r < s.rows[i]; ++r) h.insert(h.end(), t.data + rb * r, t.data + rb * r + (size_t) s.nb * QB);
        }
        hi.resize(h.size());
        to_il32(h.data(), s.M, s.nb, hi.data());
        uint8_t *W, *WI;
        CK(cudaMalloc((void**) &W, h.size()));
        CK(cudaMalloc((void**) &WI, h.size()));
        CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(WI, hi.data(), h.size(), cudaMemcpyHostToDevice));
        const int stride = s.stg ? 2 * FFC : s.nb * QK;
        const int rb = s.wpb * s.rpw, grid = (s.M + rb - 1) / rb;
        auto mv = [&](int t) {
            const float* xx = x + (size_t) t * stride;
            float* yy = y + (size_t) t * s.M;
            const size_t sm = mv16_smem(s.nb);
            if (s.stg) k_mv16<16, 1><<<grid, 512, sm>>>(W, s.M, s.nb, xx, yy, s.rpw);
            else if (s.wpb == 8) k_mv16<8, 0><<<grid, 256, sm>>>(W, s.M, s.nb, xx, yy, s.rpw);
            else if (s.wpb == 16) k_mv16<16, 0><<<grid, 512, sm>>>(W, s.M, s.nb, xx, yy, s.rpw);
            else k_mv16<32, 0><<<grid, 1024, sm>>>(W, s.M, s.nb, xx, yy, s.rpw);
        };
        std::vector<float> ref((size_t) TM * s.M), m16(ref.size());
        for (int t = 0; t < TM; ++t) mv(t);
        CK(cudaMemcpy(m16.data(), y, m16.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < TM; ++t) {
            const float* xx = x + (size_t) t * stride;
            const int gr = (s.M + 127) / 128;
            if (s.stg) k_mv2<32, 1, 1><<<gr, 1024, mv_smem(s.nb, 1)>>>(W, s.M, s.nb, xx, y + (size_t) t * s.M, 4, nullptr, 0);
            else k_mv2<32, 0, 1><<<gr, 1024, mv_smem(s.nb, 1)>>>(W, s.M, s.nb, xx, y + (size_t) t * s.M, 4, nullptr, 0);
        }
        CK(cudaMemcpy(ref.data(), y, ref.size() * 4, cudaMemcpyDeviceToHost));
        auto err = [&](const std::vector<float>& a, int T) {
            double e = 0, n = 0;
            for (size_t i = 0; i < (size_t) T * s.M; ++i) e += (double) (a[i] - ref[i]) * (a[i] - ref[i]), n += (double) ref[i] * ref[i];
            return std::sqrt(e / n);
        };
        const double t1 = timeit([&]() { mv(0); }, 40);
        one += t1 * s.k;
        std::printf("%-5s k_mv16 %7.1f us (%.0f GB/s), error to f32 %.1e\n", s.name, t1, h.size() / t1 / 1e3, err(m16, TM));
        if (s.stg) k_xprep<1><<<TM, 1024>>>(x, stride, s.nb, XPrep{P.xh, P.ss, P.un});
        else k_xprep<0><<<TM, 1024>>>(x, stride, s.nb, XPrep{P.xh, P.ss, P.un});
        {   // ssn on the host (the engine's prep makes it on the card)
            std::vector<float> a((size_t) TM * s.nb * 8);
            float u[TM];
            CK(cudaMemcpy(a.data(), P.ss, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(u, P.un, TM * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < a.size(); ++i) a[i] /= u[i / (s.nb * 8)];
            CK(cudaMemcpy(P.ssn, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
        }
        std::vector<std::vector<float>> first(9), have(9);   // per SEG: the bits of token 0..
        double best[9], bs[9][9];
        for (double& b : best) b = 1e9;
        for (auto& r : bs) for (double& b : r) b = 1e9;
        std::string bn[9], bsn[9][9];
        for (auto& c : cfgs)
            for (int seg : s.segs) {
                auto f = [&]() { c.f((const uint4*) WI, s.M, s.nb, P, z, s.M, seg); };
                f();
                std::vector<float> a((size_t) seg * c.T * s.M);
                CK(cudaMemcpy(a.data(), z, a.size() * 4, cudaMemcpyDeviceToHost));
                auto& f0 = first[(size_t) seg];
                bool same = true;
                for (int q = 0; q < seg; ++q)
                    for (int t = 0; t < c.T; ++t) {
                        const size_t at = ((size_t) t * seg + q) * s.M;
                        const float* v = a.data() + ((size_t) q * c.T + t) * s.M;
                        auto& hv = have[(size_t) seg];
                        if (f0.empty()) f0.resize((size_t) TM * seg * s.M), hv.assign((size_t) TM * seg, 0.f);
                        if (hv[(size_t) t * seg + q] == 0.f) std::memcpy(f0.data() + at, v, (size_t) s.M * 4), hv[(size_t) t * seg + q] = 1.f;
                        else same = same && std::memcmp(f0.data() + at, v, (size_t) s.M * 4) == 0;
                    }
                std::vector<float> sum((size_t) c.T * s.M, 0.f);
                for (int q = 0; q < seg; ++q)
                    for (size_t i = 0; i < sum.size(); ++i) sum[i] += a[(size_t) q * sum.size() + i];
                const double e = err(sum, c.T), tt = timeit(f, 20);
                char nm[64];
                std::snprintf(nm, sizeof nm, "rl%d w%d ts%d s%d", c.rl, c.wpb, c.ts, seg);
                std::printf("   T=%d %-15s %7.1f us %5.2f x, %4.1f TFLOPS, %3.0f GB/s, err %.1e%s\n", c.T, nm, tt, tt / t1,
                            2.0 * c.T * s.M * s.nb * QK / tt / 1e6, h.size() / tt / 1e3, e, same ? "" : "  BITS DIFFER");
                std::fflush(stdout);
                if (tt < best[c.T]) best[c.T] = tt, bn[c.T] = nm;
                if (tt < bs[seg][c.T]) bs[seg][c.T] = tt, bsn[seg][c.T] = nm;
            }
        for (int sg : s.segs) {
            std::printf("  parts %d:", sg);
            for (int T = 1; T <= 8; ++T) std::printf("  T%d %.1f (%s)", T, bs[sg][T], bsn[sg][T].c_str());
            std::printf("\n");
        }
        for (int T = 1; T <= 8; ++T) tot[T] += best[T] * s.k;
        CK(cudaFree(W));
        CK(cudaFree(WI));
    }
    std::printf("SUM products: k_mv16 %.2f ms", one / 1e3);
    for (int T = 1; T <= 8; ++T)
        if (tot[T] > 0) std::printf(", T=%d %.2f ms (%.2f a token)", T, tot[T] / 1e3, tot[T] / 1e3 / T);
    std::printf("\n");
}
