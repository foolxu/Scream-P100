// q4e_head.hpp (28 Dec 2026, 404 Engine): q4e_head.cuh's launches for q4e.cu (switch `qhead`)
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace q4e {
struct HeadCopy { uint32_t* P = nullptr; float4* se = nullptr; int M = 0; };   // the rows in 4 (the output matrix) or 2 bits (the draft list)
size_t head_copy_bytes(int M, bool draft);
HeadCopy head_copy(const uint8_t* W, int M, const int* ids, bool draft, cudaStream_t st);   // W: Q6_K rows as q4e.cu keeps them; ids: the rows' words (null: the row)
void head_put(const HeadCopy& c, const uint8_t* W, int r, int word, bool draft, cudaStream_t st);   // row r of W has changed
constexpr size_t HEAD_WORDS = 2 * 7 * 5 * 56 + 2 * 7 * 5 + 2 + 64 + 16;   // a launch's own words, as head_reset leaves them; one set for each of the two heads (peer: the other card's)
void head_reset(unsigned* words);
struct HeadCall {
    HeadCopy c; const uint8_t* W; int base; const float* X; float *out, *hx; unsigned *words, *peer; unsigned long long* best; unsigned* done; const int* pos; const void* nk;
};
bool head_go(int T, const HeadCall& h, bool draft, cudaStream_t st);   // windows of 1 to 5 on a card of 56 SMs; false: nothing was launched
}  // namespace q4e
