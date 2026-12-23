// mb_g3.cu (23 Dec 2026): the read's products, k_gemm against k_gemm3 (q4e_g3.cuh), long enough for the power limit to act.
//   mb_g3 CARD dense|exp [SECONDS a variant] : GMAC/s, clock and watts under load, and the error against f64 sums of the same weights
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_g3 mb_g3.cu -lnvidia-ml
#include <nvml.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <type_traits>
#include <vector>

#include "q4e_pf.cuh"
#include "q4e_g3.cuh"

using namespace q4e;
using namespace q4e::pf;
#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// the same tiles with f64 sums of k_gemm's own f16 weights and tokens
template <class P, int NT, int RG, int RL, int TL>
__global__ void __launch_bounds__(NT) k_exact(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL;
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int ni = threadIdx.x % RG, ti = threadIdx.x / RG;
    float s[TL][RL];
    for (int r = 0; r < RL; ++r) {
        double a[TL] = {};
        const uint4* xp[TL];
        for (int i = 0; i < TL; ++i) xp[i] = p.xrow(c, ti * TL + i);
        for (int k0 = 0; k0 < p.K; k0 += KS)
            for (int h = 0; h < 2; ++h) {
                Raw raw;
                uint4 o[4];
                p.wload(c, ni * RL + r, h, k0, raw);
                p.wdec(c, raw, k0, h, o);
                for (int q = 0; q < 4; ++q) {
                    const int g = (k0 >> 3) + (q & 1) + 2 * h + 4 * (q >> 1);
                    const uint32_t wv[4] = {o[q].x, o[q].y, o[q].z, o[q].w};
                    for (int i = 0; i < TL; ++i) {
                        if (!xp[i]) continue;
                        const uint4 x4 = xp[i][g];
                        const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
                        for (int m = 0; m < 4; ++m) {
                            const float2 u = __half22float2(u2h(wv[m])), v = __half22float2(u2h(xw[m]));
                            a[i] += (double) (u.x * v.x) + (double) (u.y * v.y);
                        }
                    }
                }
            }
        for (int i = 0; i < TL; ++i) s[i][r] = (float) a[i];
    }
    p.epi(c, ti * TL, ni * RL, s);
}

static cudaStream_t st;
static nvmlDevice_t nvd;
static double secs = 2.0;
template <class T> T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
struct Out {   // where the results are (f32 or f16)
    void* p;
    size_t n;
    bool half;
    std::vector<float> get() const {
        std::vector<float> r(n);
        if (half) {
            std::vector<__half> h(n);
            CK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) r[i] = __half2float(h[i]);
        } else CK(cudaMemcpy(r.data(), p, n * 4, cudaMemcpyDeviceToHost));
        return r;
    }
};
static std::vector<float> ref;
static void run(const char* name, double gmac, const Out& o, const std::function<void()>& f) {
    CK(cudaMemset(o.p, 0, o.n * (o.half ? 2 : 4)));
    f();
    CK(cudaStreamSynchronize(st));
    const auto y = o.get();
    double sd = 0, sr = 0, md = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = (double) y[i] - ref[i];
        sd += d * d, sr += (double) ref[i] * ref[i], md = std::max(md, std::fabs(d));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    int n = 0;
    double t = 0;
    float ms1;
    CK(cudaEventRecord(e0, st));
    f();
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms1, e0, e1));
    const int per = std::max(1, (int) (250.0 / ms1));
    double clk = 0, pw = 0, t2 = 0;
    int nc = 0, n2 = 0;
    while (t < secs * 1000) {
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < per; ++i) f();
        CK(cudaEventRecord(e1, st));
        unsigned c = 0, w = 0;
        nvmlDeviceGetClockInfo(nvd, NVML_CLOCK_SM, &c);
        nvmlDeviceGetPowerUsage(nvd, &w);
        float ms;
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        t += ms, n += per;
        if (t > 700) t2 += ms, n2 += per, clk += c, pw += w * 1e-3, ++nc;   // past the first 0.7 s: the limit acts
    }
    if (!nc) t2 = t, n2 = n, nc = 1;
    const double g = gmac * n2 / t2 * 1e3;
    std::printf("%-34s %7.3f ms %6.0f GMAC/s  %4.0f MHz %4.0f W  %5.1f GMAC/J  %4.1f %% of peak  err %.2e max %.1e\n", name, t2 / n2, g, clk / nc, pw / nc,
                pw > 0 ? g / (pw / nc) : 0, 100 * g / (56 * 64 * 2 * clk / nc * 1e-3), std::sqrt(sd / sr), md);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    const int card = argc > 1 ? std::atoi(argv[1]) : 0;
    const std::string what = argc > 2 ? argv[2] : "dense";
    if (argc > 3) secs = std::atof(argv[3]);
    CK(cudaSetDevice(card));
    char bus[32];
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, card));
    nvmlInit();
    nvmlDeviceGetHandleByPciBusId(bus, &nvd);
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int T = 2048;
    if (what == "dense") {
        const int M = 6176, K = 2048;
        std::vector<int8_t> hq((size_t) M * K);
        std::vector<__half> hd((size_t) M * K / 32), hx((size_t) T * K);
        for (size_t b = 0; b < hd.size(); ++b) {   // normal values, a block's scale from its largest (as Q8_0)
            float v[32], m = 0;
            for (float& x : v) x = nd(rng) * 0.02f, m = std::max(m, std::fabs(x));
            hd[b] = __float2half(m / 127);
            for (int i = 0; i < 32; ++i) hq[b * 32 + i] = (int8_t) std::lround(v[i] / (m / 127));
        }
        for (auto& v : hx) v = __float2half(nd(rng));
        const int8_t* q = up(hq);
        const __half *d = up(hd), *x = up(hx);
        float* y;
        CK(cudaMalloc(&y, (size_t) T * M * 4));
        const Dense8 p{q, d, M, K, K, x, K, T, y, M, 0, 1.f, 0, nullptr, 0};
        const Out o{y, (size_t) T * M, false};
        const double gm = (double) M * K * T / 1e9;
        using F = G3Dense<2048, 2048, 2048>;
        const dim3 g(97, 32), g1(49, 32), g2(49, 16);
        k_exact<Dense8, 128, 8, 8, 4><<<g, 128, 0, st>>>(p);
        CK(cudaStreamSynchronize(st));
        ref = o.get();
        std::printf("Q8_0 6176 x 2048, %d tokens\n", T);
        run("k_gemm 64x64", gm, o, [&] { k_gemm<Dense8, 128, 8, 8, 4, 0><<<g, 128, 0, st>>>(p); });
        run("k_gemm3 64x64", gm, o, [&] { k_gemm3<Dense8, F, 128, 8, 8, 4, 1><<<g, 128, 0, st>>>(p); });
        run("k_gemm3 64x64 FK 2", gm, o, [&] { k_gemm3<Dense8, F, 128, 8, 8, 4, 2><<<g, 128, 0, st>>>(p); });
        run("k_gemm3 128x64 (256)", gm, o, [&] { k_gemm3<Dense8, F, 256, 16, 8, 4, 1><<<g1, 256, 0, st>>>(p); });
        run("k_gemm3 128x128 (256)", gm, o, [&] { k_gemm3<Dense8, F, 256, 16, 8, 8, 1><<<g2, 256, 0, st>>>(p); });
        run("k_gemm3 128x128 (256) FK 2", gm, o, [&] { k_gemm3<Dense8, F, 256, 16, 8, 8, 2><<<g2, 256, 0, st>>>(p); });
        run("k_gemm 64x64 (again)", gm, o, [&] { k_gemm<Dense8, 128, 8, 8, 4, 0><<<g, 128, 0, st>>>(p); });
        return 0;
    }
    if (what == "shapes") {   // the engine's Q8_0 shapes at a half chunk of 2048 tokens (the mixers: 1024 of a card's own rows)
        std::vector<int8_t> hq((size_t) 8192 * 2048);
        std::vector<__half> hd(hq.size() / 32), hx((size_t) T * 8192);
        for (auto& v : hq) v = (int8_t) (rng() & 0xFF);
        for (auto& v : hd) v = __float2half(0.0002f * (1 + rng() % 8));
        for (auto& v : hx) v = __float2half(nd(rng));
        const int8_t* q = up(hq);
        const __half *d = up(hd), *x = up(hx);
        float *y, *res;
        __half* yh;
        CK(cudaMalloc(&y, (size_t) T * 8192 * 4));
        CK(cudaMalloc(&yh, (size_t) T * 8192 * 2));
        res = (float*) up(std::vector<float>((size_t) T * 8192 + 65536, 0.1f));
        auto one = [&](const char* nm, auto f, int M, int K, int ldw, int ldx, int t, int sp) {
            using F = decltype(f);
            const Dense8 p{q, d, M, K, ldw, x, ldx, t, y, M, (size_t) t * M, 1.f, 0, nullptr, 0};
            const Out o{y, (size_t) t * M * sp, false};
            const double gm = (double) M * K * t * sp / 1e9;
            const dim3 g((M + 63) / 64, (t + 63) / 64, sp), g1((M + 127) / 128, (t + 63) / 64, sp), g2((M + 127) / 128, (t + 127) / 128, sp);
            k_exact<Dense8, 128, 8, 8, 4><<<g, 128, 0, st>>>(p);
            CK(cudaStreamSynchronize(st));
            ref = o.get();
            const std::string s = nm;
            run((s + " k_gemm").c_str(), gm, o, [&] { k_gemm<Dense8, 128, 8, 8, 4, 0><<<g, 128, 0, st>>>(p); });
            run((s + " g3 64x64").c_str(), gm, o, [&] { k_gemm3<Dense8, F, 128, 8, 8, 4, 1><<<g, 128, 0, st>>>(p); });
            run((s + " g3 128x64").c_str(), gm, o, [&] { k_gemm3<Dense8, F, 256, 16, 8, 4, 1><<<g1, 256, 0, st>>>(p); });
            run((s + " g3 128x128").c_str(), gm, o, [&] { k_gemm3<Dense8, F, 256, 16, 8, 8, 1><<<g2, 256, 0, st>>>(p); });
        };
        if (argc > 4) {
            one("sh_gu 512x2048", G3Dense<2048, 2048, 2048>{}, 512, 2048, 2048, 2048, 2048, 1);
            one("ssm_out 2048x2048", G3Dense<2048, 2048, 2048>{}, 2048, 2048, 2048, 2048, 2048, 1);
            return 0;
        }
        one("sh_down 2048x256", G3Dense<256, 256, 256>{}, 2048, 256, 256, 256, 2048, 1);
        one("di 256x2048x4", G3Dense<2048, 8192, 8192>{}, 256, 2048, 8192, 8192, 1024, 4);
        {
            const int t = 1024;
            const HcUp p{q, d, x, t, 256, res, res, res, y, yh};
            const Out o{y, (size_t) t * N, false};
            const double gm = 8192.0 * 256 * t / 1e9;
            k_exact<HcUp, 128, 8, 8, 4><<<dim3(128, 16), 128, 0, st>>>(p);
            CK(cudaStreamSynchronize(st));
            ref = o.get();
            using F = G3Dense<256, 256, 256>;
            run("up 8192x256 k_gemm", gm, o, [&] { k_gemm<HcUp, 128, 8, 8, 4, 0><<<dim3(128, 16), 128, 0, st>>>(p); });
            run("up 8192x256 g3 64x64", gm, o, [&] { k_gemm3<HcUp, F, 128, 8, 8, 4, 1><<<dim3(128, 16), 128, 0, st>>>(p); });
            run("up 8192x256 g3 128x64", gm, o, [&] { k_gemm3<HcUp, F, 256, 16, 8, 4, 1><<<dim3(64, 16), 256, 0, st>>>(p); });
            run("up 8192x256 g3 128x128", gm, o, [&] { k_gemm3<HcUp, F, 256, 16, 8, 8, 1><<<dim3(64, 8), 256, 0, st>>>(p); });
        }
        return 0;
    }
    // experts: 256 of them, 8 T slots spread unevenly, tiles of 32 (or 64) slots; Q4_K / Q5_K gate|up, Q5_K / Q6_KX down
    std::vector<int> list, cnt(256, 0);
    std::vector<std::vector<int>> ex(256);
    std::vector<float> wt(256);
    for (float& v : wt) v = std::exp(0.6f * nd(rng));
    std::discrete_distribution<int> pick(wt.begin(), wt.end());
    for (int t = 0; t < T; ++t) {
        std::vector<char> used(256, 0);
        for (int k = 0; k < 8;) {
            const int e = pick(rng);
            if (used[e]) continue;
            used[e] = 1, ex[e].push_back(t * 8 + k), ++k;
        }
    }
    std::vector<int4> t32, t64, a64, a32;   // a64 + a32: tiles of 64, and a rest of up to 32 in one of 32
    for (int e = 0; e < 256; ++e) {
        const int o0 = (int) list.size(), n = (int) ex[e].size();
        list.insert(list.end(), ex[e].begin(), ex[e].end());
        for (int i = 0; i < n; i += 32) t32.push_back(make_int4(e, o0 + i, std::min(32, n - i), 0));
        for (int i = 0; i < n; i += 64) t64.push_back(make_int4(e, o0 + i, std::min(64, n - i), 0));
        for (int i = 0; i < n; i += 64) (n - i <= 32 ? a32 : a64).push_back(make_int4(e, o0 + i, std::min(64, n - i), 0));
    }
    const std::vector<int> n32{(int) t32.size()}, n64{(int) t64.size()};
    const int* dl = up(list);
    const std::vector<int> na{(int) a64.size()}, nb{(int) a32.size()};
    const MoeTiles ma{dl, up(a64), up(na), 1}, mb{dl, up(a32), up(nb), 1};
    const unsigned A = (unsigned) a64.size(), B32 = (unsigned) a32.size();
    std::printf("mixed: %u of 64, %u of 32\n", A, B32);
    const MoeTiles m32{dl, up(t32), up(n32), 1};
    std::vector<__half> hx((size_t) T * N), hh((size_t) T * 8 * FFH);
    for (auto& v : hx) v = __float2half(nd(rng));
    for (auto& v : hh) v = __float2half(0.1f * nd(rng) * std::fabs(nd(rng)));
    std::vector<float> hw((size_t) T * 8);
    for (auto& v : hw) v = 0.125f;
    const __half *x = up(hx), *hc = up(hh);
    const float* ws = up(hw);
    __half* h;
    float* y;
    CK(cudaMalloc(&h, hh.size() * 2));
    CK(cudaMalloc(&y, (size_t) T * 8 * N * 4));
    // K-quant bytes: random values, sensible scales
    auto kq = [&](int B, size_t n, bool q6) {
        std::vector<uint8_t> v(B * n);
        for (size_t i = 0; i + 4 <= v.size(); i += 4) {
            const uint32_t r = rng();
            std::memcpy(&v[i], &r, 4);
        }
        if (!q6)
            for (size_t b = 0; b < n; ++b) {   // d, dmin; the 6-bit scales random
                const __half d = __float2half(6e-5f), m = __float2half(5e-4f);
                std::memcpy(&v[b * B], &d, 2), std::memcpy(&v[b * B + 2], &m, 2);
            }
        return v;
    };
    std::printf("experts: %d tokens, %zu tiles of 32, %zu of 64\n", T, t32.size(), t64.size());
    const double gg = (double) list.size() * 512 * 2048 / 1e9;
    auto gu = [&](auto ty, const char* nm) {
        constexpr int TY = decltype(ty)::value;
        const int B = KSB<TY>::B;
        const auto g = kq(B, (size_t) 256 * FFH * 8, false), u = kq(B, (size_t) 256 * FFH * 8, false);
        uint8_t *dg = up(g), *du = up(u);
        using P = MoeGU<TY>;
        using F = G3Exp<TY, true>;
        const P p{dg, du, (size_t) 8 * B, (size_t) 8 * B * FFH, m32, x, N, h, 1.f};
        const Out o{h, hh.size(), true};
        const dim3 q((unsigned) t32.size(), 4);
        k_exact<P, 128, 16, 8, 4><<<q, 128, 0, st>>>(p);
        CK(cudaStreamSynchronize(st));
        ref = o.get();
        std::string s = nm;
        run((s + " k_gemm 128x32").c_str(), gg, o, [&] { k_gemm<P, 128, 16, 8, 4, 0><<<q, 128, 0, st>>>(p); });
        run((s + " k_gemm3 128x32").c_str(), gg, o, [&] { k_gemm3<P, F, 128, 16, 8, 4, 1><<<q, 128, 0, st>>>(p); });
        P pa = p, pb = p;
        pa.mt = ma, pb.mt = mb;
        run((s + " mixed 256x64 (256) + 128x32").c_str(), gg, o, [&] {
            k_gemm3<P, F, 256, 32, 8, 8, 1><<<dim3(A, 2), 256, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 4), 128, 0, st>>>(pb); });
        run((s + " mixed 128x64 (128) + 128x32").c_str(), gg, o, [&] {
            k_gemm3<P, F, 128, 16, 8, 8, 1><<<dim3(A, 4), 128, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 4), 128, 0, st>>>(pb); });
        run((s + " mixed 128x64 (256) + 128x32").c_str(), gg, o, [&] {
            k_gemm3<P, F, 256, 16, 8, 4, 1><<<dim3(A, 4), 256, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 4), 128, 0, st>>>(pb); });
        CK(cudaFree(dg)); CK(cudaFree(du));
    };
    auto dn = [&](auto ty, const char* nm) {
        constexpr int TY = decltype(ty)::value;
        const int B = KSB<TY>::B;
        const size_t eb = TY == T_Q6_KX ? (size_t) N * 210 : (size_t) N * B;
        auto w = kq(1, eb * 256, true);
        const __half d = __float2half(6e-5f), m = __float2half(5e-4f);
        for (size_t e = 0; e < 256; ++e)
            for (int r = 0; r < N; ++r) {
                uint8_t* b = &w[e * eb];
                if (TY == T_Q6_KX) std::memcpy(b + (size_t) N * Q6X_SB + 2 * r, &d, 2);
                else std::memcpy(b + (size_t) r * B, &d, 2), std::memcpy(b + (size_t) r * B + 2, &m, 2);
            }
        uint8_t* dw = up(w);
        using P = MoeDown<TY>;
        using F = G3Exp<TY, false>;
        const P p{dw, (size_t) B, eb, m32, hc, ws, y, 1.f, FFH};
        const Out o{y, (size_t) T * 8 * N, false};
        const double gm = (double) list.size() * 256 * 2048 / 1e9;
        k_exact<P, 128, 16, 8, 4><<<dim3((unsigned) t32.size(), 16), 128, 0, st>>>(p);
        CK(cudaStreamSynchronize(st));
        ref = o.get();
        std::string s = nm;
        run((s + " k_gemm 128x32").c_str(), gm, o, [&] { k_gemm<P, 128, 16, 8, 4, 0><<<dim3((unsigned) t32.size(), 16), 128, 0, st>>>(p); });
        run((s + " k_gemm3 128x32").c_str(), gm, o, [&] { k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3((unsigned) t32.size(), 16), 128, 0, st>>>(p); });
        P pa = p, pb = p;
        pa.mt = ma, pb.mt = mb;
        run((s + " mixed 256x64 (256) + 128x32").c_str(), gm, o, [&] {
            k_gemm3<P, F, 256, 32, 8, 8, 1><<<dim3(A, 8), 256, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 16), 128, 0, st>>>(pb); });
        run((s + " mixed 128x64 (128) + 128x32").c_str(), gm, o, [&] {
            k_gemm3<P, F, 128, 16, 8, 8, 1><<<dim3(A, 16), 128, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 16), 128, 0, st>>>(pb); });
        run((s + " mixed 128x64 (256) + 128x32").c_str(), gm, o, [&] {
            k_gemm3<P, F, 256, 16, 8, 4, 1><<<dim3(A, 16), 256, 0, st>>>(pa);
            k_gemm3<P, F, 128, 16, 8, 4, 1><<<dim3(B32, 16), 128, 0, st>>>(pb); });
        CK(cudaFree(dw));
    };
    if (what != "down") {
        gu(std::integral_constant<int, T_Q4_K>{}, "gu Q4_K");
        gu(std::integral_constant<int, T_Q5_K>{}, "gu Q5_K");
    }
    if (what != "gu") {
        dn(std::integral_constant<int, T_Q5_K>{}, "down Q5_K");
        dn(std::integral_constant<int, T_Q6_KX>{}, "down Q6_KX");
    }
    return 0;
}
