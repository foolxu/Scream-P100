// mb_leap_fw.hpp (28 Dec 2026, 404 Engine): what mb_leap.cu and mb_two.cu share: a mixer's launch that goes on into the next step, the engine's own router launches
#pragma once
#include "mb_chain_fw.hpp"
#include "q4e_flow.cuh"
template <int T, class NX, bool SENT = false> static void joint_x(Chain& b, int i, const float* part, const typename NX::Args& a) {
    const size_t o = (size_t) (i % XR) * TMAX * N, sm = JointT<T>::SM; const dim3 g(JRG, HC);
    k_w_joint_x<T, NX, 0, 3, SENT><<<g, JW * 32, sm, b.st>>>(b.res, b.nw, b.sqp, EP, b.di, b.did, MD, b.lip, b.li, b.upq, b.upd, b.mixed, part, b.xfw + o, b.own + o, b.c, b.jb, a);
}
// q4e_flow.cuh: the same without meetings
template <int T, class NX, bool SENT = false> static void flow_x(Chain& b, int i, const float* part, const typename NX::Args& a) {
    const size_t o = (size_t) (i % XR) * TMAX * N; const dim3 g(JRG, HC);
    k_w_flow<T, NX, SENT><<<g, JW * 32, FlowT<T>::SM, b.st>>>(b.res, b.nw, EP, b.di, b.did, MD, b.flip, b.frsm, b.li, b.upq, b.upd, b.mixed, part, b.xfw + o, b.own + o, a);
}
struct Rt { uint16_t* W; float* Wf; int8_t* q; __half* d; float *Y, *ws, *h, *gu; int *sel, *dT; unsigned *cnt, *lg; };
template <int T> static void stock_route(cudaStream_t st, const Rt& r, const float* X) {
    if constexpr (T <= 3) k_router_sh<T, 8, true><<<33 + RW_FH / 8, 256, (size_t) T * (2048 + 256) * 4, st>>>((const float*) r.W, X, N, r.Y, RW_ROWS, RW_ROWS, r.cnt, r.sel, r.ws, 33, r.q, r.d, RW_FH, r.h);
    else {
        stock_dense<T>(st, r.q, r.d, X, r.gu, 2 * RW_FH, 2 * RW_FH); k_w_swiglu<<<dim3(1, TMAX), RW_FH, 0, st>>>(r.gu, r.h, RW_FH, 2 * RW_FH, r.dT);
        if constexpr (T <= TG) k_router<T, 8, true><<<(RW_ROWS + 7) / 8, 256, 0, st>>>((const float*) r.W, X, N, r.Y, RW_ROWS, RW_ROWS, r.cnt, r.sel, r.ws);
        else k_routerP<T><<<(RW_ROWS + 7) / 8, 256, 0, st>>>(r.Wf, X, N, r.Y, RW_ROWS, RW_ROWS, r.cnt, r.sel, r.ws);
    }
}
// random weights of a router with its shared expert's gate | up, and room for what they make
static Rt route_data(unsigned seed) {
    rng.seed(seed); Rt r; const auto bf = bf16s((size_t) RW_ROWS * N, 0.02f); r.W = up(bf); std::vector<float> wf(bf.size()); for (size_t i = 0; i < bf.size(); ++i) { const uint32_t u = (uint32_t) bf[i] << 16; std::memcpy(&wf[i], &u, 4); }
    r.Wf = up(wf); r.q = up(i8s((size_t) 2 * RW_FH * N)); r.d = (__half*) up(f16s((size_t) 2 * RW_FH * N / 32)); r.Y = dz<float>(8 * RW_ROWS); r.ws = dz<float>(64); r.h = dz<float>(8 * RW_FH);
    r.gu = dz<float>(TMAX * 2 * RW_FH); r.sel = dz<int>(64); r.dT = dz<int>(1); r.cnt = dz<unsigned>(1); r.lg = dz<unsigned>(8 * 256, 0xFF); return r;
}
// the partial sums as a launch before this one would have left them for it (PUT): straight into the slot, whichever card that is on
__global__ void k_put(const unsigned* v, volatile unsigned* slot, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) slot[i] = v[i]; }
static void put_part(Chain& b, int i, const float* part, int T) { k_put<<<56, 256, 0, b.st>>>((const unsigned*) part, (volatile unsigned*) (b.xfw + (size_t) (i % XR) * TMAX * N), T * N); }
