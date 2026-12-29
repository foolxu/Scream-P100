// mb_few.cu (27 Dec 2026): a short read's routed experts, k_up_few / k_dn_few (m5n_short.cuh) against k_moe_half2<true> / k_moe_dnr<16>, whose bits they keep;
// DOWN also with the half in RAM (only the columns on cross PCIe)
//   bash bench/build_bench.sh bench/mb_few.cu mb_few k_moe_half2,k_up_few,k_dn_few && ./mb_few [MS A KERNEL] [EXPERTS]
#include "../src/m5n_kern.cuh"
#include "../src/m5n_pf.cuh"
#include "../src/m5n_pf3.cuh"
#include "../src/m5n_short.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
using namespace m5n;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* put(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main(int argc, char** argv) {
    const double ms = argc > 1 ? atof(argv[1]) : 40;
    const int NEX = argc > 2 ? atoi(argv[2]) : 48; constexpr int T = 100;   // experts, tokens
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    uint8_t* hx; CK(cudaHostAlloc((void**) &hx, (size_t) NEX * HALF_EXP, cudaHostAllocPortable));
    for (size_t i = 0; i < (size_t) NEX * HALF_EXP / 4; ++i) ((uint32_t*) hx)[i] = g();
    for (int e = 0; e < NEX; ++e)
        for (size_t o : {UP_QS, UP_QS + UP_SC + DN_QS})
            for (size_t i = 0; i < UP_SC; ++i) { const uint32_t r = g(); hx[(size_t) e * HALF_EXP + o + i] = (r & 255) < 3 ? 90 + (r >> 8) % 34 : 119 + ((r >> 8) % 100 < 70) + ((r >> 16) % 100 < 20); }
    uint8_t* dx; CK(cudaMalloc((void**) &dx, (size_t) NEX * HALF_EXP)); CK(cudaMemcpy(dx, hx, (size_t) NEX * HALF_EXP, cudaMemcpyHostToDevice));
    std::vector<__half> lat((size_t) T * LAT); for (auto& e : lat) e = __float2half(nd(g));
    std::vector<__half> eh((size_t) T * TK * FEC); for (auto& e : eh) { const float v = nd(g); e = __float2half(v > 1.08f ? (v - 1.08f) * (v - 1.08f) * 4.f : 0.f); }   // 14 % on
    std::vector<float> ws((size_t) T * TK); for (auto& e : ws) e = 0.1f + 0.01f * (g() % 50);
    __half *dl = put(lat), *de = put(eh); float* dw = put(ws);
    __half* ou; float* od; CK(cudaMalloc((void**) &ou, (size_t) T * TK * FEC * 2)); CK(cudaMalloc((void**) &od, (size_t) T * TK * LAT * 4));
    printf("%-44s %9s %9s\n", "tiles (picks each), microseconds a launch", "before", "now");
    for (const int M : {1, 2, 3, 4, 6, 8})
        for (const int NT : {8, 48, 120}) {
            if (NT * M > T * TK) continue;
            std::vector<const uint8_t*> bv, bh; std::vector<int> ofs{0}, rows; std::vector<PfTile> tl;
            std::vector<int> pk((size_t) T * TK); for (size_t i = 0; i < pk.size(); ++i) pk[i] = (int) i; std::shuffle(pk.begin(), pk.end(), g);
            for (int t = 0; t < NT; ++t) {
                bv.push_back(dx + (size_t) (t % NEX) * HALF_EXP), bh.push_back(hx + (size_t) (t % NEX) * HALF_EXP);
                for (int m = 0; m < M; ++m) rows.push_back(pk[rows.size()]);
                ofs.push_back((int) rows.size()), tl.push_back(PfTile{t, t * M, M, 0});
            }
            const uint8_t **d1 = put(bv), **d2 = put(bh); int *d3 = put(ofs), *d4 = put(rows); PfTile* d5 = put(tl);
            const PfExp E{d1, d3, d4}, H{d2, d3, d4};
            const auto up = [&](int k) {
                if (k == 0) k_moe_half2<true><<<dim3(NT, FEC / G2N), 128>>>(E, d5, 0, dl, nullptr, ou);
                else k_up_few<<<dim3(NT, FEC / 1024), 512>>>(E, d5, 0, dl, ou);
            };
            const auto dn = [&](int k) {
                if (k == 0) k_moe_dnr<16><<<dim3(NT, LAT / G2N), 256>>>(E, d5, 0, de, dw, od);
                else k_dn_few<<<dim3(NT, LAT / 256), 128>>>(k == 2 ? H : E, d5, 0, de, dw, od);
            };
            const auto time = [&](const std::function<void(int)>& f, int k, void* out, size_t bytes, std::vector<uint8_t>& r) {
                CK(cudaMemset(out, 0, bytes)); f(k); CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); r.resize(bytes); CK(cudaMemcpy(r.data(), out, bytes, cudaMemcpyDeviceToHost));
                const double a = now(); int n = 0;
                do { for (int i = 0; i < 4; ++i) f(k); CK(cudaDeviceSynchronize()); n += 4; } while (now() < a + ms);
                return 1e3 * (now() - a) / n;
            };
            std::vector<uint8_t> r0, r1, r2; char nm[64];
            const size_t bu = (size_t) T * TK * FEC * 2, bd = (size_t) T * TK * LAT * 4;
            double a = time(up, 0, ou, bu, r0), b = time(up, 1, ou, bu, r1);
            snprintf(nm, sizeof nm, "UP    %3d tiles of %d", NT, M); printf("%-44s %9.1f %9.1f  %s\n", nm, a, b, r0 == r1 ? "the same bits" : "BITS DIFFER");
            a = time(dn, 0, od, bd, r0), b = time(dn, 1, od, bd, r1); const double c = time(dn, 2, od, bd, r2);
            size_t on = 0; for (int t = 0; t < NT; ++t) for (int k = 0; k < FEC; ++k) { bool o = false; for (int m = 0; m < M; ++m) o |= *(uint16_t*) &eh[(size_t) rows[t * M + m] * FEC + k] != 0; on += o; }
            const double mb = (double) on * 384 + (double) NT * DN_SC;
            snprintf(nm, sizeof nm, "DOWN  %3d tiles of %d (%.0f %% of the columns)", NT, M, 100. * on / NT / FEC);
            printf("%-44s %9.1f %9.1f  %s | from RAM %7.1f us, %.1f GB/s %s\n", nm, a, b, r0 == r1 ? "the same bits" : "BITS DIFFER", c, mb / c / 1e3, r0 == r2 ? "the same bits" : "BITS DIFFER");
            fflush(stdout);
            cudaFree(d1), cudaFree(d2), cudaFree(d3), cudaFree(d4), cudaFree(d5);
        }
    return 0;
}
