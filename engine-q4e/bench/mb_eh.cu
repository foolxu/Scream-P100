// mb_eh.cu (28 Dec 2026, 404 Engine): the draft layer's input matrix: k_bq8<4, 16, 4 T> against k_w_eh, windows of 1 to 4 tokens
#include "mb_chain_fw.hpp"
#include "q4e_eh.cuh"
template <int T> static void run(Bench& B, const int8_t* q, const __half* d, const float* X, float* Y, const int* pT) {
    show("k_bq8", T, k_bq8<4, 16, 4 * T>, 256, 0); show("k_w_eh", T, k_w_eh<T>, EhT<T>::TH, EhT<T>::SM); Cmp C{B, T, {}}; auto reset = [&] { CK(cudaMemset(Y, 0, (size_t) 16 * N * 4)); };
    auto outs = [&] { std::vector<unsigned> o; put_bits(o, Y, (size_t) 4 * T * N); return o; }; C.watch = {{Y, (size_t) 4 * T * N}};
    C.one("k_bq8", reset, [&] { k_bq8<4, 16, 4 * T><<<64, 256, 0, B.st>>>(q, d, 4096, X, 4096, Y, N, 2048, pT + T, 1.f, 0, nullptr, 0); }, outs);
    C.one("k_w_eh", reset, [&] { k_w_eh<T><<<EH_NB, EhT<T>::TH, EhT<T>::SM, B.st>>>(q, d, X, Y, 0u); }, outs);
    C.one("k_w_eh, half of the conversions", reset, [&] { k_w_eh<T, 2><<<EH_NB, EhT<T>::TH, EhT<T>::SM, B.st>>>(q, d, X, Y, 0u); }, outs);
}
int main() {
    Bench B; B.init(); const int8_t* q = up(i8s((size_t) 2048 * 4096)); const __half* d = (const __half*) up(f16s((size_t) 2048 * 128)); std::vector<float> x = vec((size_t) 16 * 4096, 1.f);
    for (int t = 0; t < 4; ++t) for (int s = 1; s < 4; ++s) for (int i = 0; i < 2048; ++i) x[(size_t) (4 * t + s) * 4096 + i] = x[(size_t) 4 * t * 4096 + i];
    const float* X = up(x); float* Y = dz<float>((size_t) 16 * N); std::vector<int> pt(5); for (int t = 0; t < 5; ++t) pt[t] = 4 * t; const int* pT = up(pt);
    run<1>(B, q, d, X, Y, pT); run<2>(B, q, d, X, Y, pT); run<3>(B, q, d, X, Y, pT); run<4>(B, q, d, X, Y, pT);
}
