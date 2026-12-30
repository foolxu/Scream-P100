// mb_wr4.cu (29 Dec 2026): the writing kernels of m5n_wr4.cuh against those whose bits they keep, one card. us a launch (50 behind each other), bits
//   bash bench/build_bench.sh bench/mb_wr4.cu mb_wr4 && ./mb_wr4
#include "../src/m5n_wr4.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
struct Out { void* p; size_t n; };
struct Run { std::string name; std::function<void()> f; };
static void race(const char* what, const std::vector<Run>& rs, const std::vector<Out>& outs) {
    printf("%s\n", what);
    std::vector<std::vector<uint8_t>> ref;
    for (size_t r = 0; r < rs.size(); ++r) {
        for (const Out& o : outs) CK(cudaMemset(o.p, 0x55, o.n));
        rs[r].f(); CK(cudaDeviceSynchronize());
        size_t bad = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            std::vector<uint8_t> h(outs[i].n); CK(cudaMemcpy(h.data(), outs[i].p, outs[i].n, cudaMemcpyDeviceToHost));
            if (r == 0) ref.push_back(h); else for (size_t k = 0; k < h.size(); k += 4) bad += memcmp(&h[k], &ref[i][k], 4) != 0;
        }
        std::vector<float> t;
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int k = 0; k < 40; ++k) {
            CK(cudaEventRecord(a)); for (int j = 0; j < 50; ++j) rs[r].f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms * 1000 / 50);
        }
        std::sort(t.begin(), t.end());
        printf("  %-28s %7.1f us  %s\n", rs[r].name.c_str(), t[t.size() / 2], r == 0 ? "reference" : bad ? (std::to_string(bad) + " words differ").c_str() : "the same bits");
        fflush(stdout);
    }
}
int main() {
    std::mt19937 g(3); std::normal_distribution<float> nd(0.f, 1.f);
    const int NH = 64; std::vector<uint8_t> h(HALF_EXP * NH);
    for (int e = 0; e < NH; ++e) {
        uint8_t* b = h.data() + e * HALF_EXP; for (size_t i = 0; i + 4 <= HALF_EXP; i += 4) { const uint32_t v = g(); memcpy(b + i, &v, 4); }
        for (size_t i = 0; i < UP_SC; ++i) b[UP_QS + i] = (uint8_t) (118 + g() % 3); for (size_t i = 0; i < DN_SC; ++i) b[UP_QS + UP_SC + DN_QS + i] = (uint8_t) (118 + g() % 3);
    }
    uint8_t* pool = put(h);
    for (const int W : {1, 2, 3, 4}) {
        const int np = W * TK; std::vector<int> sel, slot, miss((size_t) np, 0);
        for (int t = 0; t < W; ++t) {   // about a third of a token's picks are the token before's
            std::vector<int> p; for (int k = 0; k < 3 && t; ++k) p.push_back(sel[(size_t) (t - 1) * TK + g() % 3 + 3 * k]);
            while ((int) p.size() < TK) { const int e = g() % NH; if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e); }
            sel.insert(sel.end(), p.begin(), p.end());
        }
        for (int s : sel) slot.push_back(s);
        std::vector<float> lat((size_t) W * LAT); for (auto& v : lat) v = nd(g);
        std::vector<int> d = sel; std::sort(d.begin(), d.end()); const int nu = (int) (std::unique(d.begin(), d.end()) - d.begin());
        int *ds = put(sel), *dl = put(slot), *dm = put(miss); float *la = put(lat), *eh; const size_t nh = (size_t) np * FEC * 4; CK(cudaMalloc(&eh, nh));
        ExpSet P{}; P.pool = pool, P.dslot = dl, P.dmiss = dm;
        char s[96]; snprintf(s, sizeof s, "UP, a window of %d: %d picks, %d experts", W, np, nu);
        std::vector<Run> up;
#define UP5(R, L) Run{"k_exp_up5<128, " #R ", " #L ">", [=] { k_exp_up5<128, R, L><<<dim3(FEC / 128, np), 128>>>(P, la, eh); }}
#define UP5M(A, B, L) Run{"k_exp_up5_M<128, " #A ", " #B ", " #L ">", [=] { k_exp_up5_M<128, A, B, L><<<dim3(FEC / 128, np), 128>>>(ds, dl, dm, np, pool, la, eh); }}
        if (W == 1) up = {{"k_exp_up2<2, 8>", [=] { k_exp_up2<2, 8><<<dim3(FEC / 64, np), 256>>>(P, la, eh); }},
                          UP5(1, false), UP5(2, false), UP5(4, false), UP5(2, true), UP5(4, true)};
        else up = {{"k_exp_up_M<8>", [=] { k_exp_up_M<8><<<dim3(FEC / 64, np), 256>>>(ds, dl, dm, np, pool, la, eh); }}};
        if (W > 1) for (const Run& r : {UP5M(2, 1, false), UP5M(2, 2, false), UP5M(4, 2, false), UP5M(2, 2, true), UP5M(4, 2, true)}) up.push_back(r);
        race(s, up, {{eh, nh}});
        for (void* p : {(void*) ds, (void*) dl, (void*) dm, (void*) la, (void*) eh}) cudaFree(p);
    }
    return 0;
}
