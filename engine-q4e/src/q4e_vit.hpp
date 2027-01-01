// q4e_vit.hpp (31 Dec 2026): Qwen4-35B-A3B's picture encoder (the mmproj GGUF, projector "qwen3vl_merger") on the cards, for the command VIS.
// Until now llama.cpp's mtmd ran it on the CPU (strata-vision): 4 - 8 s for 640x480, 17 - 36 s for a screenshot.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
namespace q4e {
class Vit {
  public:
    struct Card {          // a card's streams (work, copies) and the memory lent for the picture: nothing of it is kept
        int dev = 0;
        cudaStream_t st{}, cp{};
        char* mem = nullptr;
        size_t bytes = 0;
    };
    explicit Vit(const std::string& mmproj);   // checks the file; throws when it is not this encoder
    ~Vit();
    void load();                               // the weights into page-locked RAM (once; the first picture does it otherwise)
    bool loaded() const;
    size_t ram_bytes() const;
    static int width();                        // the floats of a row: the model's width
    static int rows(int gx, int gy) { return gx / 2 * (gy / 2); }
    static const char* bad_grid(int gx, int gy);   // why a grid of patches cannot be taken; null: it can
    static size_t need(int gx, int gy, int cards); // the least bytes a card
    // rgb: gy * 16 rows of gx * 16 pixels, 3 bytes each; out: rows(gx, gy) rows of width() floats, row by row. cards 1 or 2: each takes half of the
    // picture's rows of patches and gets the other half's keys and values in every block. The same bits for either number
    void run(const Card* k, int cards, const uint8_t* rgb, int gx, int gy, float* out);

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
}   // namespace q4e
