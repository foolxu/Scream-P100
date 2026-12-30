// mb_long.cu (28 Dec 2026, 404 Engine): a long context's attention, stock launches against q4e_long.cuh: norms and scores, the 512 best, the parts. T_ONLY tokens, contexts of 2.1K, 4K, 32K and 64K
#include "mb_chain_fw.hpp"
#include "q4e_long.cuh"
#ifndef T_ONLY
#define T_ONLY 3
#endif
constexpr int MP = 65536, SCS = MP / 4;
int main() {
    constexpr int T = T_ONLY; Bench B; B.init(); cudaStream_t st = B.st; bool on = false; CK(cudaMemcpyToSymbol(c_rot.on, &on, 0)); (void) on;
    show("k_l_score", T, k_l_score<T>, LS_W * 32, 0); show("k_l_top", T, k_l_top, 1024, 0); show("k_l_att", T, k_l_att<T>, LA<T>::NT, 0); show("k_idx_selq", T, k_idx_selq<16>, 1024, 0);
    const float *iqn = up(vec(128, 1.f)), *ikn = up(vec(128, 1.f)), *aqn = up(vec(256, 1.f)), *akn = up(vec(256, 1.f)), *iqk = up(vec((size_t) T * 640, 1.f)), *qkv0 = up(vec((size_t) T * 4608, 1.f));
    std::vector<__half> hk((size_t) MP * 128), hp((size_t) SCS * 128), hkv((size_t) MP * 256); std::normal_distribution<float> nd; auto fill = [&](std::vector<__half>& v, float a) { for (auto& x : v) x = __float2half(a * nd(rng)); };
    fill(hk, 1.f); fill(hp, 1.f); fill(hkv, 1.f); __half *Kraw = up(hk), *Kpool = up(hp), *K = up(hkv), *Kpool3; fill(hkv, 1.f); __half* V = up(hkv);
    for (auto& x : hp) x = __float2half((float) ((int) (rng() % 3) - 1)); Kpool3 = up(hp);
    float *qkv = dz<float>((size_t) T * 4608), *iq = dz<float>((size_t) T * 512), *sc = dz<float>((size_t) 16 * SCS), *gm = dz<float>((size_t) 16 * SCS / SEL_G), *part = dz<float>((size_t) T * 56 * 8 * 258); float2* rot = dz<float2>((T + 3) * 32);
    int *pl = dz<int>((size_t) T * QSA_PL), *pln = dz<int>(T), *ppos = dz<int>(1), *pT = dz<int>(1); { const int t = T; CK(cudaMemcpy(pT, &t, 4, cudaMemcpyHostToDevice)); }
    for (int pos0 : {2046, 2051, 2301, 4096, 32761, 65500}) {
        CK(cudaMemcpy(ppos, &pos0, 4, cudaMemcpyHostToDevice)); std::printf("---- %d tokens at position %d\n", T, pos0); k_l_rot<<<1, (T + 3) * 32, 0, st>>>(ppos, 1e6f, rot);
        const int nold = pos0 >> 2, nvl = (pos0 + T) >> 2; const LongBuf L{iqn, ikn, aqn, akn, Kraw, Kpool, K, V};
        auto reset = [&] { cp(qkv, qkv0, (size_t) T * 4608); CK(cudaMemset(sc, 0, (size_t) 16 * SCS * 4)); CK(cudaMemset(K + (size_t) pos0 * 256, 0, T * 512)); CK(cudaMemset(V + (size_t) pos0 * 256, 0, T * 512)); CK(cudaMemset(Kraw + (size_t) pos0 * 128, 0, T * 256));
                            if (nvl > nold) CK(cudaMemset(Kpool + (size_t) nold * 128, 0, (nvl - nold) * 256)); };
        auto prep = [&] { k_w_attn_prep<<<dim3(9, T), 256, 0, st>>>(qkv, aqn, akn, K, V, ppos, 1e6f, EP, pT); };
        auto kpq = [&] { k_idx_kpq<<<dim3(IDX_H + 1, T), IDX_D, 0, st>>>(iqk, 640, iqn, ikn, ppos, 1e6f, EP, iq, Kraw, Kpool, pT); };
        auto score = [&] { idx_score_p(T, iq, Kpool, ppos, sc, SCS, gm, MP / 256, st); };
        auto outs = [&] { std::vector<unsigned> o; put_bits(o, qkv, (size_t) T * 4608); for (int t = 0; t < T; ++t) if ((pos0 + t + 1) >> 2 > QSA_TOP) put_bits(o, sc + (size_t) t * SCS, (pos0 + t + 1) >> 2); put_bits(o, K + (size_t) pos0 * 256, T * 128);
                                  put_bits(o, V + (size_t) pos0 * 256, T * 128); put_bits(o, Kraw + (size_t) pos0 * 128, T * 64); if (nvl > nold) put_bits(o, Kpool + (size_t) nold * 128, (nvl - nold) * 64); return o; };
        Cmp C{B, T, {}};   // (qkv is turned in place: a launch more turns it again, the same for all)
        C.one("attn_prep, idx_kpq, idx_score_p", reset, [&] { prep(); kpq(); score(); }, outs);
        C.one("k_l_score", reset, [&] { k_l_score<T><<<LQ_NB, LS_W * 32, 0, st>>>(iqk, qkv, L, rot, ppos, EP, sc, SCS); }, outs);
        for (int kind = 0; kind < 3; ++kind) {   // the scores as they are; keys of -1, 0, 1 (many equal ones); most scores 0
            reset(); prep(); kpq(); CK(cudaDeviceSynchronize());
            if (kind) { if (nvl > nold) cp(Kpool3 + (size_t) nold * 128, Kpool + (size_t) nold * 128, (size_t) (nvl - nold) * 128); idx_score_p(T, iq, Kpool3, ppos, sc, SCS, gm, MP / 256, st); } else score();
            CK(cudaStreamSynchronize(st));
            if (kind == 2) { auto v = down(sc, (size_t) T * SCS); for (size_t i = 0; i < v.size(); ++i) if (i % 5) v[i] = 0.f; CK(cudaMemcpy(sc, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
            auto zero = [&] { CK(cudaMemset(pl, 0xFF, (size_t) T * QSA_PL * 4)); CK(cudaMemset(pln, 0xFF, T * 4)); };
            auto lists = [&] { std::vector<unsigned> o; put_bits(o, pln, T); const auto n = down(pln, T); for (int t = 0; t < T; ++t) if (n[t] > 0) put_bits(o, pl + (size_t) t * QSA_PL, n[t]); return o; };
            Cmp S{B, T, {}}; if (kind) S.timed = kind == 1;
            S.one(kind == 0 ? "idx_selq" : kind == 1 ? "idx_selq, equal ones" : "idx_selq, most 0", zero, [&] { k_idx_selq<16><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl, pln, pT, 0, 0); }, lists);
            S.one("k_l_top", zero, [&] { k_l_top<<<T, 1024, 0, st>>>(sc, SCS, ppos, pl, pln); }, lists);
            if (kind) continue;
            auto pz = [&] { CK(cudaMemset(part, 0, (size_t) T * 56 * 8 * 258 * 4)); };
            auto pb = [&] { std::vector<unsigned> o; const auto n = down(pln, T); for (int t = 0; t < T; ++t) { const int m = n[t] > 0 ? n[t] : pos0 + t + 1; put_bits(o, part + (size_t) t * 56 * 8 * 258, (size_t) std::min(56, (m + 31) / 32) * 8 * 258); } return o; };
            Cmp A{B, T, {}};
            A.one("attn3p", pz, [&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(qkv, K, V, ppos, pl, pln, QSA_PL, 1.f / 16.f, part, pT, KvTier{}); }, pb);
            A.one("k_l_att", pz, [&] { k_l_att<T><<<dim3(LQ_NB, LA<T>::NG), LA<T>::NT, 0, st>>>(qkv, K, V, ppos, pl, pln, 1.f / 16.f, part); }, pb);
        }
    }
}
