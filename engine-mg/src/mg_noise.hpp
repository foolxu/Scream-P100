// mg_noise.hpp (after 404 Engine's couple; as engine-q4e/src/q4e_noise.hpp, engine-m5n/src/m5n_noise.hpp): one noise for the model, its draft layer and the sampler.
// A token drawn at temperature T is the highest of l(i) + T G(i), G(i) independent Gumbel numbers, one a word and position ("Gumbel-max": exactly softmax(l / T)'s distribution).
// Here G comes from a hash of (the reply's key, the token's place in the conversation, the word), so everybody who knows the key sees the same numbers: the head on the cards
// then answers with the drawn token instead of the most likely one, and the draft layer guesses that token, not the most likely one. Host and cards round differently; the
// host's pick alone decides the reply (Picker::draw), a card's is a guess that is checked like any draft: a wrong bit there costs time, never a wrong token
#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define Q4E_HD __host__ __device__ __forceinline__
#else
#define Q4E_HD inline
#endif
namespace q4e {
struct alignas(16) NoiseKey {   // a reply's; temp 0: no noise
    float temp;
    uint32_t k0, k1, pad;
};
struct NoiseRow {   // one token's place
    float temp;
    uint32_t a, b;
};
Q4E_HD uint32_t noise_mix(uint32_t x) {   // murmur3's finalizer
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    return x ^ (x >> 16);
}
Q4E_HD NoiseRow noise_row(const NoiseKey& k, int place) {   // place: the index in the conversation of the token that is picked
    NoiseRow r;
    r.temp = k.temp;
    r.a = noise_mix(k.k0 + (uint32_t) place * 0x9E3779B1u);
    r.b = noise_mix((k.k1 ^ r.a) + (uint32_t) place * 0x7FEB352Du);
    return r;
}
Q4E_HD uint32_t noise_bits(const NoiseRow& r, int id) {
    uint32_t x = ((uint32_t) id + r.a) * 0x9E3779B1u;
    x = ((x ^ (x >> 15)) + r.b) * 0x85EBCA77u;
    x = (x ^ (x >> 13)) * 0xC2B2AE3Du;
    return x ^ (x >> 16);
}
// G = -ln(-ln(1 - w)), w = (bits + 1/2) / 2^32: the large values, which decide, come from the small w, which a float holds to 24 bits
#ifdef __CUDACC__
__device__ __forceinline__ float gumbel(const NoiseRow& r, int id) {
    const float w = ((float) noise_bits(r, id) + 0.5f) * 2.3283064365386963e-10f;
    return -logf(-log1pf(-fminf(w, 0.99999994f)));
}
#endif
inline double gumbel_host(const NoiseRow& r, int id) { return -std::log(-std::log1p(-((double) noise_bits(r, id) + 0.5) * 0x1p-32)); }
}  // namespace q4e
