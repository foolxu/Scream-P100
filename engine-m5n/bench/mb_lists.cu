// mb_lists.cu (28 Dec 2026): a chunk's experts in f16, UP and DOWN: k_moe_up64 / k_moe_half2 and k_moe_dnr<16> against the same with lists
// (m5n_pf4.cuh). 512 experts, 40,960 picks, ~14 % of the hidden units on; DOWN's values against k_moe_dnn, a slow sum in the units' own order.
// bash bench/build_bench.sh bench/mb_lists.cu OUT k_moe_up64,k_moe_half2
#include "../src/m5n_pf.cuh"
#include "../src/m5n_pf4.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace m5n;
// k_moe_dnr<16> with a step's 32 columns in their natural order (dnr: 0, 16, 1, 17 ...): the reference of the list kernels' bits
static __global__ void __launch_bounds__(256) k_moe_dnn(PfExp E, const PfTile* __restrict__ tiles, int t0, const __half* __restrict__ xin, const float* __restrict__ wsel, float* __restrict__ out) {
    constexpr int K = FEC, NB = K / 32;
    __shared__ float w[32][33];
    const PfTile tl = tiles[t0 + blockIdx.x];
    const int n0 = blockIdx.y * 8, p = blockIdx.z, tid = threadIdx.x;   // slow: a block = 1 pick x 8 rows, thread 0..7 a row
    if (p >= tl.n || tid >= 8) return;
    const uint8_t* base = E.base[tl.u] + UP_QS + UP_SC;
    const int pick = E.rows[tl.o0 + p], r = n0 + tid;
    __half2 acc = as_h2(0u), hi = as_h2(0u);
    for (int k = 0; k < K; ++k) {
        const int n = (base[(size_t) k * (LAT / 2) + r / 2] >> (4 * (r & 1))) & 15;
        const __half2 wv = __hmul2(__floats2half2_rn(kMx[n], kMx[n]), __float2half2_rn(e8m0_half(base[DN_QS + (k / 32) * LAT + r])));
        acc = __hfma2(__half2half2(xin[(size_t) pick * K + k]), wv, acc);
        if (k % 512 == 511) hi = __hadd2(hi, acc), acc = as_h2(0u);
    }
    out[(size_t) pick * LAT + r] = __half2float(__low2half(hi)) * wsel[pick];
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main(int argc, char** argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 1.5; const float bias = argc > 2 ? atof(argv[2]) : 14.5f;
    const int NU = 512, NH = 8, np = 40960, T = np / TK;
    std::mt19937 g(7); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> h(HALF_EXP * NH);
    for (int e = 0; e < NH; ++e) {
        uint8_t* b = h.data() + e * HALF_EXP; for (size_t i = 0; i < HALF_EXP; ++i) b[i] = (uint8_t) g();
        for (int r = 0; r < FEC; ++r) { b[(size_t) r * UPB * 16] = (uint8_t) ((b[(size_t) r * UPB * 16] & 0xF0) | 15); for (int k = 0; k < UPB; ++k) b[UP_QS + r * UPB + k] = (uint8_t) (k ? 119 + (g() & 1) : 120); }
        for (size_t i = 0; i < DN_SC; ++i) { const uint32_t v = g(); b[UP_QS + UP_SC + DN_QS + i] = (uint8_t) (v % 50 ? 119 + (v >> 16 & 1) : 88 + (v >> 16) % 38); }   // one in 50 from 88 to 125
    }
    std::vector<float> z(NU); double zs = 0; for (auto& v : z) v = expf(0.8f * nd(g)), zs += v;
    std::vector<int> n(NU); int left = np; for (int u = 0; u < NU; ++u) n[u] = (int) (np * z[u] / zs), left -= n[u]; for (int u = 0; left > 0; u = (u + 1) % NU) ++n[u], --left;
    std::vector<int> rows(np); for (int i = 0; i < np; ++i) rows[i] = i; std::shuffle(rows.begin(), rows.end(), g);
    std::vector<PfTile> t32, tw;
    for (int u = 0, o = 0; u < NU; o += n[u++]) { for (int k = 0; k < n[u]; k += 32) t32.push_back({u, o + k, std::min(32, n[u] - k), 0}); for (int k = 0; k < n[u] && n[u] - k > 32; k += 64) tw.push_back({u, o + k, std::min(64, n[u] - k), 0}); }
    const int nw = tw.size();
    for (int u = 0, o = 0; u < NU; o += n[u++]) { const int r = n[u] % 64; if (r > 0 && r <= 32) tw.push_back({u, o + n[u] - r, r, 0}); }
    const int nn = (int) tw.size() - nw, n32 = t32.size(), nt = tw.size();
    std::vector<__half> lat((size_t) T * LAT); for (int t = 0; t < T; ++t) for (int k = 0; k < LAT; ++k) lat[(size_t) t * LAT + k] = __float2half(k ? nd(g) : bias * (1.f + 0.3f * nd(g)));
    std::vector<float> w(np); for (auto& v : w) v = 0.1f + 0.02f * nd(g);
    uint8_t* dh = put(h); std::vector<const uint8_t*> bs(NU); for (int u = 0; u < NU; ++u) bs[u] = dh + (size_t) (u % NH) * HALF_EXP;
    PfExp E{put(bs), nullptr, put(rows)}; PfTile *d32 = put(t32), *dt = put(tw); __half *dl = put(lat), *x0; uint32_t* x1; float* dw = put(w); float* y;
    CK(cudaMalloc(&y, (size_t) np * LAT * 4)); CK(cudaMalloc(&x0, (size_t) np * FEC * 2)); CK(cudaMalloc(&x1, (size_t) np * FEC * 4));
    auto up0 = [=] { k_moe_up64<<<dim3(nw, FEC / G2N), 256>>>(E, dt, 0, dl, x0); k_moe_half2<true><<<dim3(nn, FEC / G2N), 128>>>(E, dt, nw, dl, nullptr, x0); };
    auto up1 = [=] { k_moe_up64l<<<dim3(nw, FEC / G2N), 256>>>(E, dt, 0, dl, x1); k_moe_half2l<<<dim3(nn, FEC / G2N), 128>>>(E, dt, nw, dl, x1); };
    struct Run { std::string n; std::function<void()> f; bool dn; };
    std::vector<Run> rs{{"UP now", up0, false}, {"UP lists", up1, false}, {"DOWN dnr<16> now", [=] { k_moe_dnr<16><<<dim3(n32, LAT / G2N), 256>>>(E, d32, 0, x0, dw, y); }, true},
                        {"DOWN lists", [=] { k_moe_dns<<<nt, DS_W * 32>>>(E, dt, 0, x1, dw, y); }, true}};
    up0(); up1(); CK(cudaDeviceSynchronize());
    std::vector<__half> hx((size_t) np * FEC); CK(cudaMemcpy(hx.data(), x0, hx.size() * 2, cudaMemcpyDeviceToHost)); size_t lit = 0; for (auto& v : hx) lit += __half2float(v) != 0.f;
    printf("units on %.1f %%, tiles of 32 %d, of up to 64 %d + %d\n", 100.0 * lit / hx.size(), n32, nw, nn);
    std::vector<float> ref((size_t) np * LAT), got(ref.size());
    k_moe_dnn<<<dim3(n32, LAT / 8, 32), 256>>>(E, d32, 0, x0, dw, y); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ref.data(), y, ref.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<std::string> v(rs.size());
    for (size_t r = 0; r < rs.size(); ++r) if (rs[r].dn) {
        CK(cudaMemset(y, 0x55, ref.size() * 4)); rs[r].f(); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0; double se = 0, sr = 0; for (size_t i = 0; i < ref.size(); ++i) { bad += memcmp(&ref[i], &got[i], 4) != 0; const double d = (double) ref[i] - got[i]; se += d * d, sr += (double) ref[i] * ref[i]; }
        char b[96]; snprintf(b, sizeof b, "other values %zu (%.4f %%)", bad, 100 * sqrt(se / sr)); v[r] = b;
    }
    std::vector<std::vector<double>> t(rs.size()); const double end = now() + 1000 * secs * rs.size();
    while (now() < end) for (size_t r = 0; r < rs.size(); ++r) { const double a = now(), stop = a + 150; int c = 0; do { for (int k = 0; k < 4; ++k) rs[r].f(); CK(cudaDeviceSynchronize()); c += 4; } while (now() < stop); t[r].push_back((now() - a) / c); }
    for (size_t r = 0; r < rs.size(); ++r) { std::sort(t[r].begin(), t[r].end()); printf("  %-24s %7.3f ms  %s\n", rs[r].n.c_str(), t[r][t[r].size() / 2], v[r].c_str()); }
    return 0;
}
