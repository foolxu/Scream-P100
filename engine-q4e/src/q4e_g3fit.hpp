// q4e_g3fit.hpp (23 Dec 2026): which weight matrices k_gemm3's short decoders fit (q4e_g3.cuh); host code, used while the weights load
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <set>

#include "q4e_fast.cuh"

namespace q4e {
namespace pf {

// The matrices whose largest scale stays under the decoders' limit (looked at on their way to the card); the others keep k_gemm
struct G3Fits {
    std::mutex mu;
    std::set<const void*> s;
};
inline G3Fits& g3_fits() {
    static G3Fits f;
    return f;
}
inline bool g3_fit(const void* p) {
    G3Fits& f = g3_fits();
    std::lock_guard<std::mutex> l(f.mu);
    return f.s.count(p) != 0;
}
inline void g3_add(const void* p, float mx, float limit) {
    if (!(mx < limit)) return;
    G3Fits& f = g3_fits();
    std::lock_guard<std::mutex> l(f.mu);
    f.s.insert(p);
}
inline float g3_h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? INFINITY : e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return h & 0x8000 ? -v : v;
}
constexpr float G3_LIM_Q8 = 0.0624f;
inline float g3_lim(int ty) { return ty == T_Q4_K ? 0.2499f : (ty == T_Q5_K || ty == T_Q6_K || ty == T_Q6_KX) ? 0.1249f : 0.f; }
inline float g3_max_q8(const __half* d, size_t n) {
    uint16_t mx = 0;   // (the scales are not negative: the largest bits are the largest value)
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, reinterpret_cast<const uint16_t*>(d)[i]);
    return mx & 0x8000 ? INFINITY : g3_h2f(mx);
}
// the largest |d sc| of n bytes of the file's own Q4_K / Q5_K / Q6_K superblocks
inline float g3_max_kq(int ty, const uint8_t* b, size_t n) {
    const size_t B = ty == T_Q4_K ? 144 : ty == T_Q5_K ? 176 : (ty == T_Q6_K || ty == T_Q6_KX) ? 210 : 0;
    if (!B) return INFINITY;
    float mx = 0.f;
    for (const uint8_t* e = b + n / B * B; b < e; b += B) {
        int sc = 0;
        uint16_t d;
        if (B == 210) {
            std::memcpy(&d, b + 208, 2);
            for (int j = 0; j < 16; ++j) sc = std::max(sc, std::abs((int) (int8_t) b[192 + j]));
        } else {
            std::memcpy(&d, b, 2);
            for (int j = 0; j < 4; ++j) sc = std::max(sc, std::max((int) b[4 + j] & 63, ((int) b[12 + j] & 15) | ((int) b[4 + j] >> 6) << 4));
        }
        mx = std::max(mx, std::fabs(g3_h2f(d)) * (float) sc);
    }
    return mx;
}

}  // namespace pf
}  // namespace q4e
