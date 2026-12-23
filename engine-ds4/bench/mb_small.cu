// mb_small.cu (22 Dec 2026): the small kernels of a written token one by one, us a launch in a chain (T = 1), old shapes against new ones;
// the new ones' results are compared with the old ones'
#include "../src/ds4_kern.cuh"
#include <cmath>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace ds4;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
static cudaStream_t st;
static cudaEvent_t e0, e1;
template <class F> static float us(const char* n, F f, int k = 300) {
    f(); CK(cudaStreamSynchronize(st));
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < k; ++i) f();
    CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
    float t; CK(cudaEventElapsedTime(&t, e0, e1));
    CK(cudaGetLastError());
    std::printf("%-46s %6.1f us\n", n, t / k * 1e3);
    return t;
}
static std::mt19937 rng(1);
static float* up(size_t n, float s = 1.f, float m = 0.f) {
    std::normal_distribution<float> d(m, s); std::vector<float> h(n); for (auto& v : h) v = d(rng);
    float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice)); return p;
}
static float* zero(size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; }
static void diff(const char* n, const float* a, const float* b, size_t c) {
    std::vector<float> x(c), y(c); CK(cudaMemcpy(x.data(), a, c * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, c * 4, cudaMemcpyDeviceToHost));
    double w = 0, m = 0; size_t same = 0; for (size_t i = 0; i < c; ++i) w = std::max(w, (double) std::fabs(x[i] - y[i])), m = std::max(m, (double) std::fabs(x[i])), same += !std::memcmp(&x[i], &y[i], 4);
    std::printf("    %s: worst difference %.2e of %.2e, %zu of %zu the same bits\n", n, w, m, same, c);
}
int main() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float *S0 = up(HC * N), *S = up(HC * N), *W = up((size_t) NMIX * HC * N, 0.01f), *mix = zero(NMIX), *rs = zero(4), *base = up(NMIX, 0.3f), *scale = up(4, 0.1f, 1.f), *nw = up(N, 0.1f, 1.f);
    float *x = zero(N), *xs = zero(4), *hw = zero(20), *hw2 = zero(20), *x2 = zero(N), *xs2 = zero(4), *mix2 = zero(NMIX), *p0 = up(N, 0.1f), *p1 = up(N, 0.1f), *rs2 = zero(16);
    __half *xh, *xh2; CK(cudaMalloc(&xh, N * 2)); CK(cudaMalloc(&xh2, N * 2));
    float* hx; CK(cudaHostAlloc((void**) &hx, N * 4, cudaHostAllocMapped));
    const float eps = 1e-6f; const int iters = 20;
    { const float one = 1.f; CK(cudaMemcpy(rs, &one, 4, cudaMemcpyHostToDevice)); }
    us("k_mvf<1024> 24 x 16384 (mixes)", [&] { k_mvf<1024><<<dim3(NMIX, 1), 1024, 0, st>>>(W, HC * N, S, HC * N, mix, NMIX); });
    us("k_hc_read (attention's)", [&] { k_hc_read<<<1, 1024, 0, st>>>(S, mix, rs, base, scale, nw, x, nullptr, nullptr, hw, eps, eps, iters); });
    us("k_hc_read (FFN's: f16 rows, host copy)", [&] { k_hc_read<<<1, 1024, 0, st>>>(S, mix, rs, base, scale, nw, x, xh, xs, hw, eps, eps, iters, (uint32_t*) hx); });
    us("k_hc_read, 1 Sinkhorn step", [&] { k_hc_read<<<1, 1024, 0, st>>>(S, mix, rs, base, scale, nw, x, nullptr, nullptr, hw2, eps, eps, 1); });
    float *T1 = zero(HC * N), *T2 = zero(HC * N);
    us("k_join", [&] { k_join<<<1, 1024, 0, st>>>(p0, p1, S0, hw, rs2, eps); });
    float *gate = up((size_t) 128 * N, 0.01f), *lg = zero(256), *bias = up(256, 0.1f), *ws = zero(6), *ay = up(8192), *qn = up(QR, 0.1f, 1.f), *freq = up(32, 0.1f, 0.5f), *qr = zero(QR), *q = up(NHC * HD), *gu = up(2048), *sh = zero(1024);
    int* sel; CK(cudaMalloc(&sel, 64)); int* hs; float* hwv; CK(cudaHostAlloc((void**) &hs, 64, cudaHostAllocMapped)); CK(cudaHostAlloc((void**) &hwv, 64, cudaHostAllocMapped));
    us("k_mvb 256 x 4096 (the router's rows)", [&] { k_mvb<<<dim3(16, 1), 256, 0, st>>>((const uint16_t*) gate, N, 256, x, N, lg, 256); });
    us("k_router", [&] { k_router<<<1, NEMAX, 0, st>>>(lg, 256, bias, nullptr, 1.5f, sel, ws, hs, hwv); });
    us("k_swiglu", [&] { k_swiglu<<<dim3(4, 1), 256, 0, st>>>(gu, 1, sh); });
    us("k_q<512, norm>", [&] { k_q<HD, true><<<dim3(4, 1), 256, 0, st>>>(q, NHC, 1000, freq, eps); });
    float *ey = up(6 * N), *part = zero(N);
    us("k_exp_sum", [&] { k_exp_sum<<<dim3(8, 1), 256, 0, st>>>(ey, make_uint4(63, 0, 0, 0), nullptr, part, Send{}); });
    float *l2 = up(64640);
    us("k_argmax 64640", [&] { k_argmax<<<1, 1024, 0, st>>>(l2, 64640, 0, hx); });
    us("a kernel that does nothing", [&] { k_swiglu<<<dim3(1, 1), 32, 0, st>>>(gu, 1, sh); });
    // ---- new shapes
    us("new: read without Sinkhorn", [&] { k_hc_read<<<1, 1024, 0, st>>>(S, mix, rs, base, scale, nw, x2, nullptr, nullptr, hw2, eps, eps, 0); });
    us("new: k_hc_comb", [&] { k_hc_comb<<<1, 32, 0, st>>>(mix, rs, base, scale, hw2, eps, iters); });
    diff("x", x, x2, N), diff("hw", hw, hw2, 20);
    CK(cudaMemcpy(T1, S0, HC * N * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(T2, S0, HC * N * 4, cudaMemcpyDeviceToDevice));
    us("     k_join again", [&] { k_join<<<1, 1024, 0, st>>>(p0, p1, T2, hw, rs2, eps); }, 3);
    diff("streams", T1, T2, HC * N);
    float *lg2 = zero(256), *ws2 = zero(6); int* sel2; CK(cudaMalloc(&sel2, 64));
    us("new: k_mvb1 (64 blocks of 128)", [&] { k_mvb1<<<dim3(64, 1), 128, 0, st>>>((const uint16_t*) gate, N, 256, x, N, lg2, 256, Comb{}); });
    k_mvb<<<dim3(16, 1), 256, 0, st>>>((const uint16_t*) gate, N, 256, x, N, lg, 256);
    diff("logits", lg, lg2, 256);
    k_router<<<1, NEMAX, 0, st>>>(l2, 256, bias, nullptr, 1.5f, sel, ws, hs, hwv);
    us("new: k_router2", [&] { k_router2<<<1, NEMAX, 0, st>>>(l2, 256, bias, nullptr, 1.5f, sel2, ws2, nullptr, Host{(volatile uint32_t*) hs, hwv, nullptr, 1}); });
    diff("picks", (float*) sel, (float*) sel2, 6), diff("weights", ws, ws2, 6);
    {   // the queries' norm and RoPE, the softmax, the values
        float* fr = up(32, 0.f, 0.3f); float *qa = up(NHC * HD), *qc = zero(NHC * HD); CK(cudaMemcpy(qc, qa, NHC * HD * 4, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
        k_q<HD, true><<<dim3(4, 1), 256, 0, st>>>(qa, NHC, 1000, fr, eps); k_qw<<<dim3(NHC, 1), 128, 0, st>>>(qc, NHC, 1000, fr, eps);
        CK(cudaStreamSynchronize(st)); diff("q", qa, qc, NHC * HD);
        us("k_q<512, norm>", [&] { k_q<HD, true><<<dim3(4, 1), 256, 0, st>>>(qa, NHC, 1000, fr, eps); });
        us("new: k_qw", [&] { k_qw<<<dim3(NHC, 1), 128, 0, st>>>(qc, NHC, 1000, fr, eps); });
        const int ld = 644; __half *raw, *cmp; CK(cudaMalloc(&raw, 255 * HD * 2)); CK(cudaMalloc(&cmp, 4096 * HD * 2)); { std::vector<uint16_t> h(4096 * HD); for (auto& v : h) v = (uint16_t) (0x3400 + rng() % 0x0a00 | (rng() & 1) << 15); CK(cudaMemcpy(raw, h.data(), 255 * HD * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(cmp, h.data(), 4096 * HD * 2, cudaMemcpyHostToDevice)); }
        const Keys Y{raw, Ring{0, 254}, cmp, nullptr, 4, 0}; const int p = 2047;   // 128 + 512 keys
        float *Sa = up(NHC * ld), *Sb = zero(NHC * ld), *sk = up(NHC); CK(cudaMemcpy(Sb, Sa, NHC * ld * 4, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
        k_att_e<<<dim3(NHC, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, sk); k_att_ew<<<dim3(NHC, 1), 256, 0, st>>>(Sb, ld, Y, p, 0, sk);
        CK(cudaStreamSynchronize(st)); diff("softmax", Sa, Sb, 640);
        us("k_att_sw", [&] { k_att_sw<<<dim3(56, 1), 256, 0, st>>>(qa, Y, p, 0, Sa, ld); });
        us("k_att_e", [&] { k_att_e<<<dim3(NHC, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, sk); });
        us("new: k_att_ew", [&] { k_att_ew<<<dim3(NHC, 1), 256, 0, st>>>(Sb, ld, Y, p, 0, sk); });
        us("new: k_att_sx, 2 keys a step", [&] { k_att_sx<2><<<dim3(56, 1), 256, 0, st>>>(qa, Y, p, 0, Sb, ld); });
        us("new: k_att_sx, 3 keys a step", [&] { k_att_sx<3><<<dim3(56, 1), 256, 0, st>>>(qa, Y, p, 0, Sb, ld); });
        k_att_sw<<<dim3(56, 1), 256, 0, st>>>(qa, Y, p, 0, Sa, ld); CK(cudaStreamSynchronize(st)); diff("scores", Sa, Sb, NHC * ld);
        k_att_e<<<dim3(NHC, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, sk);
        float *va = zero(NHC * HD), *vb = zero(NHC * HD);
        us("new: k_att_vx", [&] { k_att_vx<<<dim3(HD / 16, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, fr, vb); });
        k_att_vw<<<dim3(HD / 16, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, fr, va); CK(cudaStreamSynchronize(st)); diff("values", va, vb, NHC * HD);
        us("k_att_vw", [&] { k_att_vw<<<dim3(HD / 16, 1), 256, 0, st>>>(Sa, ld, Y, p, 0, fr, qa); });
        float* ay2 = up(8192); float *qnn = up(QR); AttSrc A{raw, up(16 * 1024), up(16 * 1024), up(16 * 256), up(16 * 256), Ring{0, 254}, Ring{0, 15}};
        float* ape = up(4 * 1024);
        us("k_att_prep", [&] { k_att_prep<<<1, 512, 0, st>>>(ay2, 8192, qnn, qnn, fr, ape, ape, 4, p, qr, A, eps); });
    }
    if (std::getenv("ATT")) return 0;
    // ---- the dense shapes
    struct Sh { const char* n; int rows, cols, gr; } shs[] = {{"o_b 4096 x 4096", 4096, 4096, 0}, {"o_a 4096 x 4096 in 4 groups", 4096, 4096, 1024}, {"q_b 16384 x 1024", 16384, 1024, 0}, {"q_a, kv 4096 x 4096", 4096, 4096, 0},
                       {"shared gate, up 2048 x 4096", 2048, 4096, 0}, {"shared down 4096 x 1024", 4096, 1024, 0}, {"output 64640 x 4096", 64640, 4096, 0}};
    const size_t QB = (size_t) 64640 * 4096;
    int8_t* Q; uint16_t* SC; CK(cudaMalloc(&Q, QB)); CK(cudaMalloc(&SC, QB / 16));
    { std::vector<uint32_t> h(QB / 4); for (auto& v : h) v = rng(); CK(cudaMemcpy(Q, h.data(), QB, cudaMemcpyHostToDevice)); std::vector<uint16_t> c(QB / 32); for (auto& v : c) v = (uint16_t) (0x1400 + rng() % 0x0c00); CK(cudaMemcpy(SC, c.data(), QB / 16, cudaMemcpyHostToDevice)); }
    float *xd = up(4 * 16384), *y1 = zero(4 * 64640), *y2 = zero(4 * 64640);
    for (const Sh& d : shs) {
        std::printf("%s\n", d.n);
        const int k = d.rows > 20000 ? 40 : 200;
        size_t at = 0;
        auto Qn = [&]() -> const int8_t* { at = at + (size_t) d.rows * d.cols * 2 > QB ? 0 : at + (size_t) d.rows * d.cols; return Q + at; };   // not the same bytes twice in a row
        us("  now: 4 rows a warp, 256", [&] { const int8_t* q8 = Qn(); k_mvq<1, 4><<<(d.rows + 31) / 32, 256, 0, st>>>(q8, SC, d.cols, d.rows, xd, d.cols, d.gr, y1, d.rows, 0); }, k);
        auto tr = [&](const char* n, auto rp, int nt) { constexpr int R = decltype(rp)::value; const int g = R * nt / 32;
            us(n, [&] { const int8_t* q8 = Qn(); k_mvs<1, R, false><<<(d.rows + g - 1) / g, nt, (size_t) d.cols * 4, st>>>(q8, SC, d.cols, d.rows, xd, d.cols, d.gr, y2, d.rows, 0, Comb{}, 0); }, k); };
        tr("  x shared, 1 row, 256", std::integral_constant<int, 1>(), 256); tr("  x shared, 1 row, 512", std::integral_constant<int, 1>(), 512);
        tr("  x shared, 2 rows, 256", std::integral_constant<int, 2>(), 256); tr("  x shared, 2 rows, 512", std::integral_constant<int, 2>(), 512);
        tr("  x shared, 4 rows, 256", std::integral_constant<int, 4>(), 256); tr("  x shared, 4 rows, 512", std::integral_constant<int, 4>(), 512);
        if (d.rows < 20000) {
            us("  two tokens now: 4 rows, 256", [&] { const int8_t* q8 = Qn(); k_mvq<2, 4><<<(d.rows + 31) / 32, 256, 0, st>>>(q8, SC, d.cols, d.rows, xd, d.cols, d.gr, y1, d.rows, 0); }, k);
            auto t2 = [&](const char* n, auto rp, int nt) { constexpr int R = decltype(rp)::value; const int g = R * nt / 32;
                us(n, [&] { const int8_t* q8 = Qn(); k_mvs<2, R, false><<<(d.rows + g - 1) / g, nt, (size_t) d.cols * 8, st>>>(q8, SC, d.cols, d.rows, xd, d.cols, d.gr, y2, d.rows, 0, Comb{}, 0); }, k); };
            t2("  two tokens, x shared, 2 rows, 256", std::integral_constant<int, 2>(), 256); t2("  two tokens, x shared, 2 rows, 512", std::integral_constant<int, 2>(), 512); t2("  two tokens, x shared, 4 rows, 256", std::integral_constant<int, 4>(), 256);
        }
        k_mvq<1, 4><<<(d.rows + 31) / 32, 256, 0, st>>>(Q, SC, d.cols, d.rows, xd, d.cols, d.gr, y1, d.rows, 0);
        k_mvs<1, 2, false><<<(d.rows + 31) / 32, 512, (size_t) d.cols * 4, st>>>(Q, SC, d.cols, d.rows, xd, d.cols, d.gr, y2, d.rows, 0, Comb{}, 0);
        CK(cudaStreamSynchronize(st)); diff("y", y1, y2, d.rows);
    }
    (void) xs2; (void) mix2; (void) xh2; (void) ay; (void) qn; (void) qr;
}
