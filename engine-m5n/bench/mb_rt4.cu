// mb_rt4.cu (29 Dec 2026): a token's / a verify window's routing (picks, weights, slots; the slot table and the picks in host memory): k_router3_T against k_router4_T;
// and the largest logit of a window's rows: a pair of launches a row against one pair for all
#include "bench_race.cuh"
#include <unistd.h>
static double ms(const std::function<void()>& f, int reps = 12) {
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(1000); f(); CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(1000 * m / reps); }
    std::sort(t.begin(), t.end()); return t[7];
}
int main() {
    std::mt19937 g(11); std::normal_distribution<float> nd(0.f, 1.f);
    int *tab, *hsel; CK(cudaHostAlloc((void**) &tab, NE * 4, cudaHostAllocMapped)); CK(cudaHostAlloc((void**) &hsel, 4 * TK * 4, cudaHostAllocMapped));
    for (int i = 0; i < NE; ++i) tab[i] = g() % 3 ? (int) (g() % 7000) : -1;
    float *lg, *bs, *ws; int *sel, *sl, *ms_;
    CK(cudaMalloc(&lg, 4 * NE * 4)); CK(cudaMalloc(&bs, NE * 4)); CK(cudaMalloc(&ws, 4 * TK * 4)); CK(cudaMalloc(&sel, 4 * TK * 4)); CK(cudaMalloc(&sl, 4 * TK * 4)); CK(cudaMalloc(&ms_, 4 * TK * 4));
    int bad = 0, cases = 0;
    const auto all = [&](int T) {
        CK(cudaDeviceSynchronize()); std::vector<uint8_t> r(5 * 4 * T * TK);
        CK(cudaMemcpy(&r[0], sel, 4 * T * TK, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&r[4 * T * TK], ws, 4 * T * TK, cudaMemcpyDeviceToHost)); memcpy(&r[8 * T * TK], hsel, 4 * T * TK);
        CK(cudaMemcpy(&r[12 * T * TK], sl, 4 * T * TK, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&r[16 * T * TK], ms_, 4 * T * TK, cudaMemcpyDeviceToHost)); return r;
    };
    const auto o3 = [&](int T) { k_router3_T<<<T, NE>>>(lg, bs, 2.5f, sel, ws, hsel, tab, sl, ms_); };
    const auto o4 = [&](int T) { k_router4_T<<<T, NE>>>(lg, bs, 2.5f, sel, ws, hsel, tab, sl, ms_); };
    for (int c = 0; c < 3000; ++c) {   // random rows, many with equal values, some with values far out
        std::vector<float> l(4 * NE), b(NE); const int kind = c % 4;
        for (auto& v : l) v = kind == 1 ? (float) (g() % 6) - 3.f : kind == 2 ? nd(g) * 40.f : nd(g) * 2.f;
        for (auto& v : b) v = kind == 1 ? 0.f : nd(g) * 0.1f;
        CK(cudaMemcpy(lg, l.data(), l.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bs, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        o3(4); const auto x = all(4); CK(cudaMemset(sel, 0x55, 160)); CK(cudaMemset(ws, 0x55, 160)); CK(cudaMemset(sl, 0x55, 160)); CK(cudaMemset(ms_, 0x55, 160)); memset(hsel, 0x55, 160);
        o4(4); const auto y = all(4); bad += x != y, ++cases;
    }
    printf("router: %d of %d cases differ\n", bad, cases);
    for (int T : {1, 3}) printf("T%d router3 %.1f router4 %.1f us\n", T, ms([&] { o3(T); }), ms([&] { o4(T); }));
    constexpr int VH2 = 131072; float *L, *pt, *a1, *a2; std::vector<float> l(4 * VH2); for (auto& v : l) v = (float) (g() % 4096) * 0.01f;
    CK(cudaMalloc(&L, l.size() * 4)); CK(cudaMemcpy(L, l.data(), l.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&pt, 4 * 2 * AMB * 4)); CK(cudaMalloc(&a1, 32)); CK(cudaMalloc(&a2, 32));
    for (int T : {1, 3, 4}) {
        const auto f1 = [&] { for (int t = 0; t < T; ++t) { k_argmax_p<<<AMB, 256>>>(L + (size_t) t * VH2, VH2, pt); k_argmax_f<<<1, 32>>>(pt, 7, a1 + 2 * t); } };
        const auto f2 = [&] { k_argmax_pT<<<dim3(AMB, T), 256>>>(L, VH2, pt); k_argmax_fT<<<T, 32>>>(pt, 7, a2); };
        const double x = ms(f1), y = ms(f2); float h1[8], h2[8]; CK(cudaMemcpy(h1, a1, 32, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2, a2, 32, cudaMemcpyDeviceToHost));
        printf("T%d argmax %.1f -> %.1f us %s\n", T, x, y, memcmp(h1, h2, 8 * T) ? "DIFFERS" : "same");
    }
}
