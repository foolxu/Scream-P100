// mb_gdps.cu (29 Dec 2026): a GDP block's recurrence for a token and for a verify window: the launches the engine made before against k_gdp_step and k_gwo_n. mb_gdps [T,..]
#include "bench_race.cuh"
#include <unistd.h>
static double ms(const std::function<void()>& f, int reps = 12) {   // short bursts with rests: the card stays at its full clock, as in the engine
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(2000); f(); CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(1000 * m / reps); }
    std::sort(t.begin(), t.end()); return t[7];
}
struct D { float *S, *cst, *gc, *go, *gn, *cs, *ss, *cn, *y; const int8_t* Q; const uint16_t* Qs; const float *S0, *cst0, *gy, *w, *dtb, *A, *nw; };
static constexpr size_t NS = (size_t) GHC * GV * GK, NCV = (size_t) GCH_C * 3;
static const float eps = 1e-5f;
template <int T> static void old_core(const D& d) { k_gdp_core_T4<64><<<dim3(GHC, 4), 64>>>(d.S, d.gc, d.gy, d.dtb, d.A, d.go, T, d.ss); }
template <int T> static void old_all(const D& d) {
    if (T == 1) {
        k_gdp_conv_l2n<<<(GCH_C / 128 + 7) / 8, 256>>>(d.gy, d.w, d.cst, d.gc, 1e-6f);
        k_gdp_core4<64><<<dim3(GHC, 4), 64>>>(d.S, d.gc, d.gy + GCH_C + GZ_C, d.dtb, d.A, d.go);
        k_gdp_out<<<1, 32 * GHC>>>(d.go, d.gy + GCH_C, d.nw, d.gn, eps);
        return;
    }
    k_gdp_conv_T<<<(GCH_C + 255) / 256, 256>>>(d.gy, d.w, d.cst, d.gc, T, d.cs);
    k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256>>>(d.gc, 1e-6f);
    old_core<T>(d);
    k_gdp_out_T<<<T, 32 * GHC>>>(d.go, d.gy, d.nw, d.gn, eps);
}
template <int T> static void gwo(const D& d) {   // (the output product: M5N_MVP's choice)
    if (T == 1) k_mvTp<T, 2, GZ_C><<<56, 448>>>(d.Q, d.Qs, N, d.gn, GZ_C, d.y, N, 0, 0); else k_mvTp<T, 1, GZ_C><<<56, 640>>>(d.Q, d.Qs, N, d.gn, GZ_C, d.y, N, 0, 0);
}
template <int T, int R, int B> static void step(const D& d) {
    k_gdp_step<T><<<dim3(GHC, 4), 256>>>(d.S, d.gy, d.w, d.cst, d.cn, d.dtb, d.A, d.go, d.cs, d.ss);
    k_gwo_n<T, R><<<56, B>>>(d.Q, d.Qs, N, d.go, d.gy, d.nw, eps, d.y, N, d.cst, d.cn);
}
static std::vector<float> back(const float* p, size_t n) { std::vector<float> v(n); if (n) CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
template <int T> static std::vector<std::vector<float>> once(const D& d, const std::function<void()>& f) {   // twice from the same state
    CK(cudaMemcpy(d.S, d.S0, NS * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(d.cst, d.cst0, NCV * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemset(d.y, 0x55, 16 * N));
    f(); f(); CK(cudaDeviceSynchronize());
    return {back(d.S, NS), back(d.cst, NCV), back(d.y, (size_t) T * N), back(d.ss, (T - 1) * NS), back(d.cs, (T - 1) * NCV)};
}
template <int T> static void go(const D& d) {
    const auto o = [&] { old_all<T>(d); gwo<T>(d); };
    const auto ref = once<T>(d, o);
    printf("T%d now %6.1f (without the product %.1f, the delta steps %.1f) |", T, ms(o), ms([&] { old_all<T>(d); }), ms([&] { T == 1 ? k_gdp_core4<64><<<dim3(GHC, 4), 64>>>(d.S, d.gc, d.gy + GCH_C + GZ_C, d.dtb, d.A, d.go) : old_core<T>(d); }));
    const auto neu = [&](const char* nm, const std::function<void()>& f) {
        const auto r = once<T>(d, f); std::string bad;
        const char* const what[] = {"S", "conv", "out", "Ssave", "convsave"};
        for (size_t i = 0; i < r.size(); ++i) if (!r[i].empty() && memcmp(r[i].data(), ref[i].data(), r[i].size() * 4)) bad += std::string(" ") + what[i];
        printf(" %s %.1f%s", nm, ms(f), bad.empty() ? " same bits" : (" DIFFERS:" + bad).c_str());
    };
    neu("| step 1/512", [&] { step<T, 1, 512>(d); });
    neu("1/640", [&] { step<T, 1, 640>(d); });
    neu("2/448", [&] { step<T, 2, 448>(d); });
    neu("| step alone", [&] { k_gdp_step<T><<<dim3(GHC, 4), 256>>>(d.S, d.gy, d.w, d.cst, d.cn, d.dtb, d.A, d.go, d.cs, d.ss); });
    printf("\n"); fflush(stdout);
}
int main(int argc, char** argv) {
    const std::string ts = argc > 1 ? argv[1] : "1,2,3,4";
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f);
    const auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (auto& x : v) x = nd(g) * s; return put(v); };
    const auto room = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemset(p, 0, n * 4)); return p; };
    std::vector<float> a(GHC); for (auto& x : a) x = -0.02f - 0.01f * (float) (g() % 8);
    std::vector<int8_t> q((size_t) N * GZ_C); for (auto& v : q) v = (int8_t) g();
    std::vector<uint16_t> qs(q.size() / 32); for (auto& v : qs) v = (uint16_t) (0x1400 + g() % 0x0c00);
    const D d{room(NS), room(NCV), room(4 * GCH_C), room(4 * GZ_C), room(4 * GZ_C), room(4 * NCV), room(4 * NS), room(NCV), room(4 * N), put(q), put(qs), rnd(NS, 0.3f), rnd(NCV, 1.f), rnd(4 * GROWS_C, 1.f), rnd(4 * GCH_C, 0.5f),
              rnd(GHC, 1.f), put(a), rnd(GZ_C, 1.f)};
    if (ts.find('1') != std::string::npos) go<1>(d);
    if (ts.find('2') != std::string::npos) go<2>(d);
    if (ts.find('3') != std::string::npos) go<3>(d);
    if (ts.find('4') != std::string::npos) go<4>(d);
}
