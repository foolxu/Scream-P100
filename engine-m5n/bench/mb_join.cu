// mb_join.cu (27 Dec 2026): writing's exchange between two P100s, a token's and a verify window's: k_join / k_join_w and k_join_lat / _w against
// k_join2 and k_join_lat2 (their loads sent out together, the HC constants as arguments; 8-byte or 4-byte words), the same bits on both cards.
// Each card runs its joins behind each other, so a join's time holds the wait for the other card.
//   nvcc -O3 -arch=sm_60 -std=c++17 -o mb_join bench/mb_join.cu && ./mb_join [REPS]
#include "../src/m5n_win.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
struct C { float *part, *st, *hc, *n1, *n2, *y1, *y2, *y, *rn, *latn; unsigned long long* in; unsigned *in4, *cnt; cudaStream_t s; };
static double us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 2000, TM = TWMAX;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (auto& x : v) x = s * nd(rng); return v; };
    std::vector<float> hp[2] = {rnd(TM * N, 1e-3f), rnd(TM * N, 1e-3f)}, hst = rnd(TM * 3 * N, 1.f), hn1 = rnd(N, 1.f), hn2 = rnd(N, 1.f), hz = rnd(TM * N, 1.f);
    std::vector<float> hy[2] = {rnd(TM * TK * LAT, 1.f), rnd(TM * TK * LAT, 1.f)}, hrn = rnd(LAT, 1.f);
    std::vector<float> hc = {.9f, .05f, .05f, .04f, .9f, .06f, .03f, .07f, .9f, .3f, .4f, .3f, .5f, .3f, .2f, .2f, .3f, .5f};   // mix, write, read 1, read 2
    const size_t slots = (size_t) XR8 * XS;
    C k[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaDeviceEnablePeerAccess(1 - c, 0));
        auto up = [&](const std::vector<float>& v) { float* d; CK(cudaMalloc(&d, v.size() * 4)); CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return d; };
        k[c].part = up(hp[c]), k[c].st = up(hst), k[c].hc = up(hc), k[c].n1 = up(hn1), k[c].n2 = up(hn2), k[c].y1 = up(hz), k[c].y2 = up(hz), k[c].y = up(hy[c]), k[c].rn = up(hrn), k[c].latn = up(hz);
        CK(cudaMalloc(&k[c].in, slots * 8));
        CK(cudaMalloc(&k[c].in4, slots * 4));
        CK(cudaMalloc(&k[c].cnt, 64));
        CK(cudaMemset(k[c].in, 0, slots * 8));
        CK(cudaMemset(k[c].cnt, 0, 64));
        const std::vector<unsigned> none(slots, X4_NONE);
        CK(cudaMemcpy(k[c].in4, none.data(), slots * 4, cudaMemcpyHostToDevice));
        CK(cudaStreamCreateWithFlags(&k[c].s, cudaStreamNonBlocking));
    }
    JoinC jc;
    memcpy(jc.m, hc.data(), 72);
    bool all = true;
    const char* nm[3] = {"now", "8-byte", "4-byte"};
    for (int what = 0; what < 3; ++what)   // one read, two reads, the latents
        for (int T = 1; T <= TM; ++T) {
            std::vector<float> want[2][3];
            printf("%s T%d:", what == 0 ? "join, 1 read " : what == 1 ? "join, 2 reads" : "latents      ", T);
            for (int v = 0; v < 3; ++v) {
                double t[2];
                auto run = [&](int c, int n, bool fresh) {
                    CK(cudaSetDevice(c));
                    if (fresh) CK(cudaMemcpy(k[c].st, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
                    const Xch X{k[1 - c].in, k[c].in, k[c].cnt, k[1 - c].in4, k[c].in4};
                    const HcRd r1{k[c].hc + 12, k[c].n1, k[c].y1}, r2 = what ? HcRd{k[c].hc + 15, k[c].n2, k[c].y2} : HcRd{};
                    const double t0 = us();
                    for (int i = 0; i < n; ++i) {
                        const cudaStream_t s = k[c].s;
                        if (what < 2) {
                            if (v == 2) k_join2<1><<<T, 1024, 0, s>>>(k[c].part, X, c, k[c].st, jc, r1.nw, r1.y, r2.nw, r2.y, 1e-6f);
                            else if (v == 1) k_join2<0><<<T, 1024, 0, s>>>(k[c].part, X, c, k[c].st, jc, r1.nw, r1.y, r2.nw, r2.y, 1e-6f);
                            else if (T == 1) k_join<<<1, 1024, 0, s>>>(k[c].part, X, c, k[c].st, k[c].hc, k[c].hc + 9, r1, r2, 1e-6f);
                            else k_join_w<<<T, 1024, 0, s>>>(k[c].part, X, c, k[c].st, k[c].hc, k[c].hc + 9, r1, r2, 1e-6f), k_cnt_inc<<<1, 1, 0, s>>>(X.cnt);
                        } else {
                            if (v == 2) k_join_lat2<1><<<T, LAT, 0, s>>>(k[c].y, X, c, k[c].rn, k[c].latn, 1e-6f);
                            else if (v == 1) k_join_lat2<0><<<T, LAT, 0, s>>>(k[c].y, X, c, k[c].rn, k[c].latn, 1e-6f);
                            else if (T == 1) k_join_lat<<<1, LAT, 0, s>>>(k[c].y, X, c, k[c].rn, k[c].latn, 1e-6f);
                            else k_join_lat_w<<<T, LAT, 0, s>>>(k[c].y, X, c, k[c].rn, k[c].latn, 1e-6f), k_cnt_inc<<<1, 1, 0, s>>>(X.cnt);
                        }
                    }
                    CK(cudaStreamSynchronize(k[c].s));
                    t[c] = (us() - t0) / n;
                };
                { std::thread a(run, 0, 60, true), b(run, 1, 60, true); a.join(), b.join(); }
                { std::thread a(run, 0, reps, true), b(run, 1, reps, true); a.join(), b.join(); }
                bool same = true;
                for (int c = 0; c < 2; ++c) {
                    std::vector<float> g[3] = {std::vector<float>(T * 3 * N), std::vector<float>(T * N), std::vector<float>(T * N)};
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(g[0].data(), what < 2 ? k[c].st : k[c].latn, 4 * (size_t) T * (what < 2 ? 3 * N : LAT), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(g[1].data(), k[c].y1, 4 * (size_t) T * N, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(g[2].data(), k[c].y2, 4 * (size_t) T * N, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < (what == 2 ? 1 : what + 2); ++j) {
                        for (float x : g[j]) if (!std::isfinite(x)) { printf(" NOT FINITE"); break; }
                        if (!v) want[c][j] = g[j];
                        else same = same && !memcmp(want[c][j].data(), g[j].data(), g[j].size() * 4);
                    }
                }
                all = all && same;
                printf("  %s %.2f%s", nm[v], std::max(t[0], t[1]), same ? "" : " OTHER BITS");
            }
            printf("  us\n");
        }
    printf(all ? "all the same bits\n" : "NOT THE SAME BITS\n");
}
