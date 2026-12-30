// mb_dn5.cu (29 Dec 2026): DOWN by columns of m5n_wr4.cuh against k_exp_dnc / k_exp_dnc_M, one card. us a launch (50 behind each other), bits
//   bash bench/build_bench.sh bench/mb_dn5.cu mb_dn5 && ./mb_dn5 [share of hidden units on, 0.14]
#include "bench_race.cuh"
int main(int argc, char** argv) {
    const float on = argc > 1 ? (float) atof(argv[1]) : 0.14f;
    std::mt19937 g(3); std::normal_distribution<float> nd(0.f, 1.f); std::uniform_real_distribution<float> ud(0.f, 1.f);
    uint8_t* pool = put(experts(g, 64));
    for (const int W : {1, 2, 3, 4}) {
        const Picks k = picks(g, W, 64); const int np = W * TK;
        std::vector<float> h((size_t) np * FEC), ws(np); for (auto& v : h) { const float a = nd(g); v = ud(g) < on ? a * a : 0.f; } for (auto& v : ws) v = ud(g);
        std::vector<int> miss((size_t) np, 0);
        int *ds = put(k.sel), *dl = put(k.sel), *dm = put(miss); float *eh = put(h), *w = put(ws), *ey; const size_t ny = (size_t) np * LAT * 4; CK(cudaMalloc(&ey, ny));
        ExpSet P{}; P.pool = pool, P.dslot = dl, P.dmiss = dm;
        char s[96]; snprintf(s, sizeof s, "DOWN, a window of %d: %d picks, %d experts, %.0f %% of the units on", W, np, k.nu, on * 100);
        std::vector<Run> rs;
        if (W == 1) rs = {{"k_exp_dnc", [=] { k_exp_dnc<<<dim3(LAT / 128, np), 256>>>(P, eh, w, ey); }}};
        else rs = {{"k_exp_dnc_M", [=] { k_exp_dnc_M<<<dim3(LAT / 128, np), 256>>>(ds, dl, dm, np, pool, eh, w, ey); }}};
        if (W == 1) rs.push_back({"k_exp_dnc6", [=] { k_exp_dnc6<<<dim3(LAT / 256, np), 1024>>>(P, eh, w, ey); }});
        rs.push_back({"k_exp_dnc6_M", [=] { k_exp_dnc6_M<1><<<dim3(LAT / 256, np), 1024>>>(ds, dl, dm, np, pool, eh, w, ey); }});
        race(s, rs, {{ey, ny}});
        for (void* q : {(void*) ds, (void*) dl, (void*) dm, (void*) eh, (void*) w, (void*) ey}) cudaFree(q);
    }
    return 0;
}
