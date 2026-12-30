// mb_rec.cu (28 Dec 2026, 404 Engine): q4e_rec.cuh's launch (the recurrence and its output matrix) against the engine's own two launches and k_w_gdn_out: bits, warm and cold times, the states made
// again from its log; with -DQ4E_STAMP its time line. T_ONLY tokens
#include "mb_leap_fw.hpp"
#include "q4e_rec.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
struct Gd { SnapCopy* tab; float* rS; float *S, *S0, *cst, *cst0, *snap, *csnap, *cw, *dt, *sa, *nw, *qk, *o, *Y; int8_t* q; __half* d; int* on; unsigned long long* xw; unsigned *xn, *gb, *gf, *slot, *gr; float *ox, *oy; };
__global__ void k_ahead(const float4* p, int n, float* out) { float4 s = make_float4(0.f, 0.f, 0.f, 0.f); for (int i = blockIdx.x * 1024 + threadIdx.x; i < n; i += 56 * 1024) { const float4 v = p[i]; s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w; } if (s.x + s.y + s.z + s.w == 1.2345f) *out = s.x; }
int main() {
    constexpr int T = T_ONLY; Bench B; B.init(); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, 0)); if (NSM < 56) return 1;
    if (!show("k_w_rec", T, k_w_rec<T>, RC_W * 32, REC_SM<T>)) { std::printf("a block does not fit\n"); return 1; }
    rng.seed(9); Gd g; constexpr size_t NS = GS_NS, CS = 3 * 4096; auto sa = vec(16, 0.01f); for (auto& x : sa) x = -std::fabs(x);
    g.S0 = up(vec(NS, 0.1f)); g.cst0 = up(vec(CS, 1.f)); g.S = dz<float>((size_t) (TMAX - 1) * NS); g.cst = dz<float>(CS); g.snap = dz<float>((size_t) (TMAX - 1) * NS); g.csnap = dz<float>((TMAX - 1) * CS); g.cw = up(vec(4 * 4096, 0.7f)); g.dt = up(vec(16, 1.f));
    g.sa = up(sa); g.nw = up(vec(128, 1.f)); g.qk = up(vec((size_t) TMAX * 6176, 1.f)); g.o = dz<float>(TMAX * N); g.Y = dz<float>(TMAX * N); g.q = up(i8s((size_t) N * N)); g.d = (__half*) up(f16s((size_t) N * N / 32));
    const int one = 1; g.on = dz<int>(1); CK(cudaMemcpy(g.on, &one, 4, cudaMemcpyHostToDevice)); g.xw = dz<unsigned long long>(GS_XW); g.xn = dz<unsigned>(GS_BLOCKS); g.gb = dz<unsigned>(64); g.gf = dz<unsigned>(128); g.slot = dz<unsigned>(TMAX * N);
    g.ox = (float*) dz<unsigned>((size_t) 2 * TMAX * N, 0xFF); g.oy = (float*) dz<unsigned>((size_t) 2 * RC_OW, 0xFF); g.gr = dz<unsigned>(64); g.rS = dz<float>(NS); std::vector<SnapCopy> tab(1); tab[0] = SnapCopy{}; tab[0].snap = g.snap, tab[0].dst = g.rS, tab[0].n = GS_NS; g.tab = up(tab);
    // four layers' data in turn, as a window has them: with one the launch would find in the L2 what the launch before it wrote (22 us here, 29 in the engine; 28 Dec 14:55)
#ifndef LYN
#define LYN 4
#endif
    constexpr int LY = LYN; Gd gl[LY]; int turn = 0; const auto q0 = down(g.q, (size_t) N * N); const auto d0 = down((unsigned*) g.d, (size_t) N * N / 64); const auto w0 = down(g.cw, 4 * 4096);
    for (int l = 0; l < LY; ++l) { gl[l] = g; if (l) gl[l].S = dz<float>((size_t) (TMAX - 1) * NS), gl[l].cst = dz<float>(CS), gl[l].snap = dz<float>((size_t) (TMAX - 1) * NS), gl[l].csnap = dz<float>((TMAX - 1) * CS), gl[l].cw = up(w0), gl[l].q = up(q0), gl[l].d = (__half*) up(d0); }
    auto next = [&]() -> Gd& { return gl[turn++ % LY]; };
    Cmp C{B, T, {}};
    auto reset = [&] { turn = 0; for (int l = 1; l < LY; ++l) { cp(gl[l].S, g.S0, NS); cp(gl[l].cst, g.cst0, CS); } CK(cudaMemset(g.snap, 0, (TMAX - 1) * NS * 4)); cp(g.S, g.S0, NS); cp(g.cst, g.cst0, CS); CK(cudaMemset(g.csnap, 0, (TMAX - 1) * CS * 4)); CK(cudaMemset(g.o, 0, TMAX * N * 4)); CK(cudaMemset(g.Y, 0, TMAX * N * 4)); };
    auto outs = [&] { std::vector<unsigned> o; put_bits(o, g.S, NS); put_bits(o, g.cst, CS); put_bits(o, g.csnap, (size_t) (T - 1) * CS + 1); put_bits(o, g.o, (size_t) T * N); put_bits(o, g.Y, (size_t) T * N); return o; };
    std::vector<unsigned> snaps; auto log = [&](const char* nm, auto f, bool has_log) {
        reset(); CK(cudaDeviceSynchronize()); f(); std::vector<unsigned> r; for (int k = 0; k < T - 1; ++k) { if (has_log) k_gdn_replay<<<16, 256, 0, B.st>>>(g.tab, k); CK(cudaStreamSynchronize(B.st)); put_bits(r, has_log ? g.rS : g.snap + (size_t) k * NS, NS); }
        if (!has_log) snaps = r; else if (const size_t bad = differ(r, snaps)) std::printf("T %d WRONG: %s: %zu words of the states made from its log\n", T, nm, bad);
    };
    auto stock = [&] { Gd& g = next(); k_w_gdn<T, 96><<<16, 128, 0, B.st>>>(g.qk, 6176, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.o, 16, EP, g.snap, g.on); }; log("k_w_gdn", stock, false); C.watch = {{g.Y, (size_t) T * N}};
    C.one("k_w_gdn, k_gq8 (now)", reset, [&] { stock(); Gd& g = gl[(turn + LY - 1) % LY]; stock_dense<T>(B.st, g.q, g.d, g.o, g.Y, N, N); }, outs, 3);
    auto outf = [&] { cp(g.o, g.ox + (size_t) (down(g.gf, 1)[0] & 1) * TMAX * N, TMAX * N); return outs(); };   // (the half that the last launch wrote)
    auto old = [&] { Gd& g = next(); k_w_gdn_out<T, true, true, true><<<GO_BLOCKS, GS_THREADS, GoT<T, true>::SM, B.st>>>(g.qk, g.cw, g.cst, g.csnap, g.S, g.dt, g.sa, g.nw, g.ox, EP, g.snap, g.on, g.xw, g.xn, g.q, g.d, g.Y, N, (float*) g.slot, g.gf); };
    C.one("k_w_gdn_out, its rows sent on", reset, old, outf, 3); log("k_w_gdn_out", old, true); CK(cudaMemset(g.slot, 0, TMAX * N * 4));
    auto rec = [&] { const bool odd = turn / LY & 1; Gd& g = next(); if (std::getenv("AHEAD")) k_ahead<<<56, 1024, 0, B.st>>>((const float4*) (odd ? g.snap : g.S), GS_NS / 4, B.sink); k_w_rec<T><<<GO_BLOCKS, RC_W * 32, REC_SM<T>, B.st>>>(g.qk, g.cw, g.cst, g.csnap, odd ? g.snap : g.S, g.dt, g.sa, g.nw, g.oy, EP, odd ? g.S : g.snap, g.on, g.xw, g.xn, g.q, g.d, g.Y, N, (float*) g.slot, g.gr, 0u); };
    // the state goes from one buffer to the other: which has it now is said by the launches made on layer 0's
    auto outr = [&] { if ((turn + LY - 1) / LY & 1) cp(g.S, g.snap, NS); cp(g.o, g.oy + (size_t) (down(g.gr, 1)[0] & 1 ? 0 : 1) * 0 + (down(g.gr, 1)[0] & 1 ? RC_OW : 0) + 3 * RC_T * N, T * N); return outs(); };
    if (std::getenv("AHEAD")) { int l = 0; const float t = B.graph([&] { Gd& g = gl[l++ % LY]; k_ahead<<<56, 1024, 0, B.st>>>((const float4*) g.S, GS_NS / 4, B.sink); }, 200); std::printf("      (the launch in front: %.2f us)\n", t); }
    C.one("k_w_rec, its rows sent on", reset, rec, outr, 3); tab[0].snap = g.S; g.tab = up(tab); log("k_w_rec", rec, true);
    const auto a = down(g.slot, (size_t) T * N), y = down((unsigned*) g.Y, (size_t) T * N); if (const size_t bad = differ(a, y)) std::printf("T %d WRONG: %zu words of the rows sent on differ\n", T, bad);
    size_t n = 0; const size_t half = (size_t) (down(g.gr, 1)[0] & 1) * RC_OW; const auto w = down((unsigned*) g.oy, (size_t) 2 * RC_OW); for (size_t i = 0; i < (size_t) RC_OW; ++i) n += w[(half ? 0 : RC_OW) + i] != XNONE; if (n) std::printf("T %d WRONG: %zu words of o's next buffer are not empty\n", T, n);
}
