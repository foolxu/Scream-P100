// mb_stream.cu (28 Dec 2026, 404 Engine): a dense Q8_0 product alone, 6176 and 4608 rows of 2 KB, T tokens: how the loop over the rows is best made. A block an SM, W warps; the bits are k_gq8's.
//   FORM 0: two rows a warp, unit j + NX asked for just before the dots of unit j (q4e_mix5.cuh)      1: a pair's chunk j replaced by the next pair's behind its dots (q4e_mix4.cuh): 4 KB a warp under way
//   2: a warp's next pair whole, all eight loads at once, while it multiplies this one (two sets of registers)
//   DYN 0: pair i belongs to block i % 56 and there to whoever asks; 1: one counter for the card
#include "mb_leap_fw.hpp"
#include "q4e_mix5.cuh"
template <int TT, int FORM, int NX, int DYN, int DC = dc_of(TT)>
__global__ void __launch_bounds__(640) k_stream(const int8_t* q, const __half* d, const float* X, float* Y, int ldy, int M, unsigned* ctr, uint32_t zero) {
    constexpr int KP = N + N / 8, NB = 56; extern __shared__ __align__(16) float xs[]; __shared__ int tkb;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, b = blockIdx.x, W = blockDim.x >> 5, NW = W * NB;
    M3Pair R, S; uint32_t sn[2]; int it = w * NB + b, turn = 0; Q4E_ST(0);
    auto ask = [&](auto u, M3Pair& P, int i, uint32_t v, bool real) {
        constexpr int U = decltype(u)::value; const uint32_t r = 2 * i; const int4 *p0 = (const int4*) q, *p1 = p0; if (real) p0 += (size_t) r * (N / 16) + lane, p1 = p0 + N / 16;
        P.q[0][U] = m2_ld4<512 * U>(m2_after(p0, v, zero)), P.q[1][U] = m2_ld4<512 * U>(m2_after(p1, v, zero));
        if (U == 0) { const uint32_t *d0 = (const uint32_t*) d, *d1 = d0; if (real) d0 += (size_t) r * (N >> 6) + lane, d1 = d0 + (N >> 6); sn[0] = m5_ld1<0>(m2_after(d0, v, zero)), sn[1] = m5_ld1<0>(m2_after(d1, v, zero)); }
    };
    if (tid == 0) tkb = W;
    int4 xx[4]; const int kx = TT * 16;   // pieces of 512 bytes
    m2_each<4>([&](auto k) { constexpr int n = decltype(k)::value; if (w + n * W < kx) xx[n] = m2_ld4<0>((const int4*) X + (w + n * W) * 32 + lane); });
    m2_each<(FORM == 0 ? NX : 4)>([&](auto u) { ask(u, R, it, 0u, true); });
#pragma unroll
    for (int n = 0; n < 4; ++n) if (w + n * W < kx) { const int c = 4 * (((w + n * W) & 15) * 32 + lane); *(int4*) (xs + ((w + n * W) >> 4) * KP + c + 4 * (c >> 5)) = xx[n]; }
    __syncthreads(); Q4E_ST(1);
    const float* const xb = xs + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
    for (;;) {
        int nx = 0; unsigned t = 0u;
        if (!DYN) nx = m3_ticket(&tkb, lane) * NB + b;
        bool more = 2 * nx < M; float a[2][TT], v[TT];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
        if (FORM == 2) { const uint32_t f = m5_here(R.q[0][0].x | R.q[1][0].x | R.q[0][1].x | R.q[1][1].x | R.q[0][2].x | R.q[1][2].x | R.q[0][3].x | R.q[1][3].x | (int) (sn[0] | sn[1]), zero); R.sc[0] = sn[0] + f, R.sc[1] = sn[1]; m2_each<4>([&](auto u) { ask(u, S, nx, f, more); }); }
        m2_each<4>([&](auto jj) {
            constexpr int j = decltype(jj)::value; const float* xj = xb;
            if constexpr (FORM == 0) {
                const uint32_t f0 = m5_here(R.q[0][j].x | R.q[1][j].x | (j ? 0 : (int) (sn[0] | sn[1])), zero); xj = xb + (int) f0; if (j == 0) R.sc[0] = sn[0], R.sc[1] = sn[1];
                // (an atomic of one lane: behind a wait for everything and ahead of loads, or the next wait is one for it too)
                if (DYN && j == 0 && lane == 0) t = atomicAdd(ctr + (f0 & 1u), 1u);
                if (DYN && j == 1) nx = NW + (int) __shfl_sync(0xffffffffu, t, 0), more = 2 * nx < M;
                if constexpr (j + NX < 4) ask(std::integral_constant<int, j + NX>{}, R, it, f0, true); else ask(std::integral_constant<int, j + NX - 4>{}, R, nx, f0, more);
            } else if (FORM == 1 && j == 0) R.sc[0] = sn[0], R.sc[1] = sn[1];
            float acc[2][TT];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int t = 0; t < TT; ++t) acc[i][t] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 f[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) { const int4 c = R.q[i][j]; f[i] = s8x4d<DC>((uint32_t) (k == 0 ? c.x : k == 1 ? c.y : k == 2 ? c.z : c.w)); }
#pragma unroll
                for (int t = 0; t < TT; ++t) { const float4 x4 = *(const float4*) (xj + 576 * j + t * KP + 4 * k);
#pragma unroll
                    for (int i = 0; i < 2; ++i) fma4(acc[i][t], f[i], x4); }
            }
            if constexpr (FORM == 1) ask(jj, R, nx, 0u, more);
#pragma unroll
            for (int i = 0; i < 2; ++i) { const float sf = h2f(__shfl_sync(0xffffffffu, R.sc[i], 8 * j + (lane >> 2)) >> ((lane & 2) << 3));
#pragma unroll
                for (int t = 0; t < TT; ++t) a[i][t] = fmaf(sf, acc[i][t], a[i][t]); }
        });
        m3_sums<TT>(a, lane, v);
        if ((lane & 15) == 0)
#pragma unroll
            for (int t = 0; t < TT; ++t) Y[(size_t) t * ldy + 2 * it + (lane >> 4)] = 0.f + v[t];
#ifdef Q4E_STAMP
        ++turn; if (turn == 1) Q4E_ST(2); else if (turn == 2) Q4E_ST(3); else if (turn == 3) Q4E_ST(4); else if (turn == 4) Q4E_ST(5);
#endif
        if (!more) break;
        it = nx; if (FORM == 2) R = S;
    }
    if (DYN && tid == 0 && b == 0) ctr[8] = 1u;
    Q4E_ST(6); Q4E_ST_SYNC();
}
template <int T> static void sec(Bench& B) {
    rng.seed(5); int8_t* q = up(i8s((size_t) 6176 * N)); __half* d = (__half*) up(f16s((size_t) 6176 * N / 32)); float* X = up(vec((size_t) T * N, 1.f)); float* Y = dz<float>((size_t) T * 6176); unsigned* c = dz<unsigned>(16); const size_t sm = (size_t) T * (N + N / 8) * 4;
    for (int M : {6176, 4608}) {
        Cmp C{B, T, {}}; C.folds = 20; auto reset = [&] { CK(cudaMemset(Y, 0, (size_t) T * 6176 * 4)); }; auto outs = [&] { std::vector<unsigned> o; put_bits(o, Y, (size_t) T * M); return o; };
        auto nm = [&](const char* s) { return std::to_string(M) + ": " + s; };
        C.one(nm("k_gq8 (stock)").c_str(), reset, [&] { stock_dense<T>(B.st, q, d, X, Y, M, M); }, outs, 2);
        C.one(nm("k_w_dense 19 x 2").c_str(), reset, [&] { dense<T, 19, 2, false>(B.st, q, d, X, Y, M, M, nullptr); }, outs, 2);
        auto go = [&](const char* s, auto kern, int W, bool dyn) { C.one(nm((std::string(s) + (dyn ? ", one counter, " : ", ") + std::to_string(W) + " warps").c_str()).c_str(), reset, [&, W, dyn] { if (dyn) CK(cudaMemsetAsync(c, 0, 4, B.st)); kern<<<56, W * 32, sm, B.st>>>(q, d, X, Y, M, M, c, 0u); }, outs, 2); };
        for (int W : {20, 14}) { go("unit + 1", k_stream<T, 0, 1, 0>, W, false); go("unit + 1", k_stream<T, 0, 1, 1>, W, true); if (W == 20 || W <= 14) go("unit + 2", k_stream<T, 0, 2, 0>, W, false); }
    }
}
int main() { Bench B; B.init(); float a, z; unsigned* c = dz<unsigned>(16); B.time([&] { CK(cudaMemsetAsync(c, 0, 4, B.st)); }, a, z); std::printf("the memset of the counter alone: %.2f us\n", a); 
#ifdef Q4E_STAMP
    sec<3>(B);
#else
    sec<3>(B); sec<1>(B); sec<2>(B); sec<5>(B);
#endif
}
