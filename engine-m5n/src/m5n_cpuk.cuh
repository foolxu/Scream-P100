// m5n_cpuk.cuh (29 Dec 2026, M5N_CPU): the card's side of the experts its processor computes (m5n_cpu.hpp): the latents go out to page-locked memory, the picks' sums come back
#pragma once

namespace m5n {
// a window's latents (T blocks of 768 threads) into page-locked memory, then each token's flag: every thread's number is out there before the flag is
__global__ void __launch_bounds__(768) k_lat_out(const float* __restrict__ lat, volatile float* hlat, volatile unsigned* hf) {
    const size_t i = (size_t) blockIdx.x * LAT + threadIdx.x;
    hlat[i] = lat[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) hf[blockIdx.x] = 1u;
}
// the rows of the picks the processor computes (the set bits of m, a block each: 256 threads of three numbers), times their router weights, as k_exp_dnc7 writes them. It is launched
// before they are there, so that the join behind it is in the queue already: hf[row] turns to ticket when the row is whole. The processor needs nothing more of the card by then
__global__ void __launch_bounds__(256) k_ey_in(unsigned long long m, const volatile float* hout, const volatile unsigned* hf, unsigned ticket, const float* __restrict__ wsel,
                                                float* __restrict__ ey) {
    for (int i = blockIdx.x; i > 0; --i) m &= m - 1;
    const int row = __ffsll(m) - 1, t = threadIdx.x;
    if (t == 0) while (hf[row] != ticket) {}
    __syncthreads();
    const volatile float* const h = hout + (size_t) row * LAT + t;
    const float a = h[0], b = h[256], c = h[512], w = wsel[row];
    float* const y = ey + (size_t) row * LAT + t;
    y[0] = a * w, y[256] = b * w, y[512] = c * w;
}
// k_join_lat2, some of the picks' sums (the set bits of m: token * TK + pick) from the processor: hf[row] turns to ticket when the row is whole; times its router weight, as k_exp_dnc7 writes the others
template <int W4>
__global__ void __launch_bounds__(768) k_join_lat3(const float* __restrict__ y, Xch X, int c, const float* __restrict__ rn, float* __restrict__ latn, float eps, unsigned long long m,
                                                   const volatile float* hout, const volatile unsigned* hf, unsigned ticket, const float* __restrict__ wsel) {
    __shared__ float red[32];
    const int t = threadIdx.x, r0 = blockIdx.x * TK, i[1] = {(int) blockIdx.x * N + t};
    const unsigned k = X.cnt[0], my = (unsigned) (m >> r0) & ((1u << TK) - 1u);
    const float n = rn[t];
    float v[TK], theirs[1];
#pragma unroll
    for (int p = 0; p < TK; ++p) v[p] = my >> p & 1u ? 0.f : y[(size_t) (r0 + p) * LAT + t];
    if (my) {
        if (t < TK && (my >> t & 1u)) {
            const long long t0 = clock64();
            while (hf[r0 + t] != ticket)
                if (clock64() - t0 > 30000000000LL) __trap();
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < TK; ++p)
            if (my >> p & 1u) v[p] = hout[(size_t) (r0 + p) * LAT + t] * wsel[r0 + p];
    }
    float mine = v[0];
#pragma unroll
    for (int p = 1; p < TK; ++p) mine += v[p];
    x_send<W4>(X, k, i[0], mine);
    x_get<W4>(X, k, i, theirs);
    const float full = c == 0 ? mine + theirs[0] : theirs[0] + mine;
    const float sc = rsqrtf(block_sum(fmaf(full, full, 0.f), red) / LAT + eps);
    if (t == 0) x_next(X, k);
    latn[(size_t) blockIdx.x * LAT + t] = full * sc * n;
}
// the activation of every float from first on (m5n_cpu.hpp, CX_TAB): there the card's tanh comes from its own tables
__global__ void __launch_bounds__(256) k_act_tab(float* __restrict__ out, unsigned first, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = relu2c(__uint_as_float(first + (unsigned) i));
}
}  // namespace m5n
