// q4e_leap.cu (28 Dec 2026, 404 Engine): q4e_leap.hpp's launches. The headers' kernels live in a namespace of their own here (q4e.cu has them too).
// LEAP_A0, LEAP_A1: where the two halves of the next step's first rows are asked for (q4e_leap.cuh: 0 with up's, 1 before the second meeting, 2 behind the mixer's last loads, 3 before
// the third meeting; not given: by the tokens, leap_at). LEAP_ROLL: a further turn's rows chunk by chunk
#include "q4e_leap.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifndef LEAP_A0
#define LEAP_A0 lk::leap_at(TT)
#endif
#ifndef LEAP_A1
#define LEAP_A1 LEAP_A0
#endif
#ifndef LEAP_ROLL
#define LEAP_ROLL true
#endif
#define q4e q4e_lk
#include "q4e_flow.cuh"
#include "q4e_rec.cuh"
#include "q4e_mix5.cuh"
#include "q4e_moe_z.cuh"
#include "q4e_eh.cuh"
#undef q4e
namespace q4e {
namespace lk = q4e_lk;
namespace {
template <class F> bool with_rows(int T, F f) {   // f<T>() for 1 .. 8
    if (T < 1 || T > 8) return false;
    switch (T) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 5: f(std::integral_constant<int, 5>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 7: f(std::integral_constant<int, 7>{}); break;
    default: f(std::integral_constant<int, 8>{}); break;
    }
    return true;
}
template <int TG, int TD, class F> bool with_moe_rows(int T0, F f) {   // MSVC C2131: keep TG/TD as template params, not captured locals
    return with_rows(T0, [&](auto t) {
        constexpr int TS = decltype(t)::value;
        if constexpr (TS <= 4) { f(std::integral_constant<int, TS>{}); return true; }
        return false;
    });
}
constexpr size_t MIX5_X = (size_t) lk::M2_T * (lk::M5_PW + 2 * lk::M5_TW);   // the words that are XNONE at first
static_assert(MIX5_T == lk::M2_T && MIX5_WORDS == MIX5_X + (size_t) lk::M2_T * lk::D + 128 && lk::M2_T * lk::HC <= 64, "q4e_leap.hpp: k_w_mix5's words");
lk::Mix5Next mix_next(const lk::NextDenseArgs& a) { return {{a.q, a.d, a.Y, a.ldy, a.M, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr}, lk::m5_warps(a.M)}; }
lk::Mix5Next mix_next(const lk::NextRouteArgs& a) { return {{a.q, a.d, nullptr, 0, 0, a.W, a.gate, a.gstride, a.lg, a.sel, a.wsel, a.hsh}, 0}; }
template <int T, class NX, bool SENT> void go(const JointCall& j, const typename NX::Args& a, cudaStream_t st) {
    const dim3 g(lk::JRG, lk::HC);
    if constexpr (T <= lk::M2_T)
        if (j.mix5) {
            lk::Mix5Buf f;
            f.p = j.mix5, f.w = f.p + (size_t) lk::M2_T * lk::M5_PW, f.rt = (float*) (j.mix5 + MIX5_X), f.lt = f.rt + (size_t) lk::M2_T * lk::D, f.mf = (unsigned*) f.lt + 64, f.zero = 0u;
            lk::k_w_mix5<T><<<lk::M5_NB, lk::M5_W * 32, (size_t) T * (lk::N + lk::N / 8) * 4, st>>>(j.res, j.nw, j.eps, j.diq, (const __half*) j.did, j.M, j.li, j.upq, (const __half*) j.upd, j.mixed,
                                                                                                   j.part, j.sent ? nullptr : j.xout, j.xin, f, mix_next(a));   // (one kernel for all: a layer's code must fit into 128 KB)
            return;
        }
    if (j.flip) {
        lk::k_w_flow<T, NX, SENT><<<g, lk::JW * 32, lk::FlowT<T>::SM, st>>>(j.res, j.nw, j.eps, j.diq, (const __half*) j.did, j.M, j.flip, j.frsm, j.li, j.upq, (const __half*) j.upd,
                                                                            j.mixed, j.part, j.xout, j.xin, a);
        return;
    }
    lk::k_w_joint_x<T, NX, 0, 3, SENT><<<g, lk::JW * 32, lk::JointT<T>::SM, st>>>(j.res, j.nw, j.sqp, j.eps, j.diq, (const __half*) j.did, j.M, j.lip, j.li, j.upq,
                                                                                  (const __half*) j.upd, j.mixed, j.part, j.xout, j.xin, j.c, j.jb, a);
}
}  // namespace
void mix5_reset(unsigned* w) {
    const cudaError_t a = cudaMemset(w, 0xFF, MIX5_X * 4), b = cudaMemset(w + MIX5_X, 0, (MIX5_WORDS - MIX5_X) * 4);
    if (a != cudaSuccess || b != cudaSuccess) throw std::runtime_error("mix5_reset: cudaMemset");
}
bool leap_dense(int T, const JointCall& j, const DenseNext& n, cudaStream_t st) {
    if (j.sent || n.M < lk::JRG * lk::HC * lk::JW * 2 + 2 || n.M % 2 || (!j.xout && (!j.mix5 || T > MIX5_T))) return false;   // (in front of an input matrix comes the experts' down: it sends nothing on)
    return with_rows(T, [&](auto t) {
        constexpr int TT = decltype(t)::value;
        const lk::NextDenseArgs a{n.q, (const __half*) n.d, n.Y, n.ldy, n.M};
        go<TT, lk::NextDense<TT, LEAP_A0, LEAP_A1, LEAP_ROLL>, false>(j, a, st);
    });
}
bool leap_route(int T, const JointCall& j, const RouteNext& n, cudaStream_t st) {
    return with_rows(T, [&](auto t) {
        constexpr int TT = decltype(t)::value;
        const lk::NextRouteArgs a{n.W, n.q, (const __half*) n.d, n.gate, n.gstride, n.lg, n.sel, n.wsel, n.hsh};
        if (j.sent) go<TT, lk::NextRoute<TT, LEAP_A0, LEAP_A1>, true>(j, a, st);
        else go<TT, lk::NextRoute<TT, LEAP_A0, LEAP_A1>, false>(j, a, st);
    });
}
bool leap_mix(int T, const JointCall& j, cudaStream_t st) {
    if (!j.mix5 || T < 1 || T > MIX5_T) return false;
    return with_rows(T, [&](auto t) {
        constexpr int TT = decltype(t)::value;
        if constexpr (TT <= MIX5_T) {
            lk::Mix5Buf f;
            f.p = j.mix5, f.w = f.p + (size_t) lk::M2_T * lk::M5_PW, f.rt = (float*) (j.mix5 + MIX5_X), f.lt = f.rt + (size_t) lk::M2_T * lk::D, f.mf = (unsigned*) f.lt + 64, f.zero = 0u;
            const lk::Mix5Next none{{nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr}, 0};
            lk::k_w_mix5<TT><<<lk::M5_NB, lk::M5_W * 32, (size_t) TT * (lk::N + lk::N / 8) * 4, st>>>(j.res, j.nw, j.eps, j.diq, (const __half*) j.did, j.M, j.li, j.upq, (const __half*) j.upd, j.mixed,
                                                                                                   j.part, j.sent ? nullptr : j.xout, j.xin, f, none);
        }
    });
}
bool leap_eh(int T, const int8_t* q, const void* d, const float* x, float* y, cudaStream_t st) {
    if (T < 1 || T > 8) return false;
    for (int t0 = 0; t0 < T;) {
        const int n = T <= 4 ? T : t0 ? T - t0 : (T + 1) / 2;
        with_rows(n, [&](auto t) {
            constexpr int TT = decltype(t)::value;
            if constexpr (TT <= 4)
                lk::k_w_eh<TT><<<lk::EH_NB, lk::EhT<TT>::TH, lk::EhT<TT>::SM, st>>>(q, (const __half*) d, x + (size_t) t0 * lk::HC * 4096, y + (size_t) t0 * lk::D, 0u);
        });
        t0 += n;
    }
    return true;
}
size_t leap_rec_words() { return (size_t) 2 * lk::RC_OW; }
bool leap_gdn_out(int T, const GdnCall& g, cudaStream_t st) {
    return with_rows(T, [&](auto t) {
        auto run = [&](auto put, auto tt) {
            constexpr int TT = decltype(tt)::value;
            constexpr bool PUT = decltype(put)::value;
            if constexpr (PUT && TT > 1 && TT <= lk::RC_T)
                if (g.oc) {
                    lk::k_w_rec<TT><<<lk::GO_BLOCKS, lk::RC_W * 32, lk::REC_SM<TT>, st>>>(g.qkvz, g.cw, g.cst, g.csnap, g.S, g.dt_bias, g.ssm_a, g.nw, g.oc, g.eps, g.snap, g.psnap, g.xw, g.xn, g.q,
                                                                                          (const __half*) g.d, g.Y, g.ldy, g.xout, g.gr, 0u);
                    return;
                }
            if (g.ox)
                lk::k_w_gdn_out<TT, true, PUT, true><<<lk::GO_BLOCKS, lk::GS_THREADS, lk::GoT<TT, PUT>::SM, st>>>(
                    g.qkvz, g.cw, g.cst, g.csnap, g.S, g.dt_bias, g.ssm_a, g.nw, g.ox, g.eps, g.snap, g.psnap, g.xw, g.xn, g.q, (const __half*) g.d, g.Y, g.ldy, g.xout, g.gf);
            else
                lk::k_w_gdn_out<TT, true, PUT, false><<<lk::GO_BLOCKS, lk::GS_THREADS, lk::GoT<TT, PUT>::SM, st>>>(
                    g.qkvz, g.cw, g.cst, g.csnap, g.S, g.dt_bias, g.ssm_a, g.nw, g.o, g.eps, g.snap, g.psnap, g.xw, g.xn, g.q, (const __half*) g.d, g.Y, g.ldy, g.xout, g.gb);
        };
        if (g.xout) run(std::true_type{}, t);
        else run(std::false_type{}, t);
    });
}
bool leap_att_out(int T, const AttCall& a, cudaStream_t st) {
    return with_rows(T, [&](auto t) {
        auto run = [&](auto put, auto tt) {
            constexpr int TT = decltype(tt)::value;
            constexpr bool PUT = decltype(put)::value;
            lk::k_w_att_out<TT, PUT><<<lk::GO_BLOCKS, lk::GS_THREADS, lk::GoT<TT, PUT>::SM, st>>>(a.part, a.ppos, a.pl, a.pln, a.qkv, a.ax, a.q, (const __half*) a.d, a.Y, a.ldy, a.xout, a.gf);
        };
        if (a.xout) run(std::true_type{}, t);
        else run(std::false_type{}, t);
    });
}
bool leap_moe(int T, const MoeCall& m, int sms, cudaStream_t st) {
    if (T < 1 || T > 8 || sms < T) return false;
    auto run = [&](auto g, auto d) {
        constexpr int TG = decltype(g)::value, TD = decltype(d)::value;
        if (m.hz && sms == 56) {
            const lk::MoezPlan p = lk::moez_plan(T, sms);
            with_moe_rows<TG, TD>(p.T0, [&](auto t) {
                constexpr int TS = decltype(t)::value;
                lk::k_moe_z<TG, TD, TS><<<sms, 17 * 32, lk::moez_sm(p), st>>>(m.G, m.U, m.Dw, m.sel, m.wsel, m.x, m.hz, m.y, m.shq, (const __half*) m.shd, m.shh, m.gs, m.gstride, T, p, 0u, m.mz);
            });
        } else if (m.merge && m.hx && T > 1 && sms >= lk::LEAP_T * lk::N / 512 && sms <= 56)
            lk::k_moe_m<TG, TD><<<sms, 512, lk::moem_sm(T), st>>>(m.G, m.U, m.Dw, m.sel, m.wsel, m.x, m.hx, m.y, m.shq, (const __half*) m.shd, m.shh, m.gs, m.gstride, T, lk::xp_inv(T),
                                                                  lk::moem_n0(T), lk::moem_nb0(T, sms), m.cnt, m.mf);
        else if (m.hx && sms >= lk::LEAP_T * lk::N / 512 && sms <= 64)
            lk::k_moe_x<TG, TD, true, true><<<sms, 512, 0, st>>>(m.G, m.U, m.Dw, m.sel, m.wsel, m.x, m.hx, m.y, m.shq, (const __half*) m.shd, m.shh, m.gs, m.gstride, T, lk::xp_inv(T), m.cnt, m.mf);
        else
            lk::k_moe_x<TG, TD, true, false><<<sms, 512, 0, st>>>(m.G, m.U, m.Dw, m.sel, m.wsel, m.x, m.h, m.y, m.shq, (const __half*) m.shd, m.shh, m.gs, m.gstride, T, lk::xp_inv(T), m.cnt, m.mb);
    };
    const std::integral_constant<int, lk::T_Q4_K> g4{};
    const std::integral_constant<int, lk::T_Q5_K> g5{};
    const std::integral_constant<int, lk::T_Q6_KX> d6{};
    if (m.gu_type == lk::T_Q4_K && m.d_type == lk::T_Q6_KX) run(g4, d6);
    else if (m.gu_type == lk::T_Q4_K && m.d_type == lk::T_Q5_K) run(g4, g5);
    else if (m.gu_type == lk::T_Q5_K && m.d_type == lk::T_Q6_KX) run(g5, d6);
    else if (m.gu_type == lk::T_Q5_K && m.d_type == lk::T_Q5_K) run(g5, g5);
    else return false;
    return true;
}
}  // namespace q4e
