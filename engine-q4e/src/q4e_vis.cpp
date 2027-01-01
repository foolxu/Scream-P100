// q4e_vis.cpp (31 Dec 2026): gets a picture ready for the engine's own encoder (q4e_vit, the command VIS): decodes the file and brings the picture to the
// size the encoder reads. A process of its own that stays up, so that a broken or hostile file never meets the engine; no weights, no card.
// strata-vision's protocol: "READY 2048", then for a line "ENC <picture> <out>" the answer "OK <rows> <nx> <ny> <ms>" or "ERR <why>"; "QUIT".
// out: int32 {0x31424752 'RGB1', gx, gy} (patches of 16 x 16), then gy * 16 rows of gx * 16 pixels, 3 bytes each.
// Size and resampling are those of llama.cpp's mtmd for this encoder (tools/mtmd/mtmd-image.cpp, MIT; the resampling follows Pillow's Resample.c), bit for
// bit; the decoder is the same stb_image (public domain) from llama.cpp's vendor folder. It reads JPEG, PNG, GIF (first frame), BMP and the like.
//   q4e_vis [--max-tokens N] [--min-tokens N]
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int CELL = 32, WIDTH = 2048;        // a row of the encoder stands for 32 x 32 pixels
constexpr double MOST = 100e6;                // pixels a file may have

// "smart resize": the nearest multiples of CELL, within the least and the greatest number of pixels
void fit(int width, int height, int min_px, int max_px, int& w, int& h) {
    const auto round_by = [](float x) { return (int) std::round(x / (float) CELL) * CELL; };
    const auto ceil_by = [](float x) { return (int) std::ceil(x / (float) CELL) * CELL; };
    const auto floor_by = [](float x) { return (int) std::floor(x / (float) CELL) * CELL; };
    w = std::max(CELL, round_by((float) width)), h = std::max(CELL, round_by((float) height));
    if ((int64_t) h * w > max_px) {
        const auto beta = std::sqrt((float) height * width / max_px);
        h = std::max(CELL, floor_by(height / beta)), w = std::max(CELL, floor_by(width / beta));
    } else if (h * w < min_px) {
        const auto beta = std::sqrt((float) min_px / ((float) height * width));
        h = ceil_by(height * beta), w = ceil_by(width * beta);
    }
}

// Pillow's bicubic resampling (a = -0.5) of one direction, in fixed point with 22 bits
constexpr int BITS = 22;
struct Taps {
    int k = 0;
    std::vector<int> from, n;
    std::vector<int32_t> w;
};
Taps taps(int in, int out) {
    const auto cubic = [](double x) {
        constexpr double a = -0.5;
        x = x < 0.0 ? -x : x;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    const double scale = (double) in / out, fs = std::max(scale, 1.0), support = 2.0 * fs, ss = 1.0 / fs;
    Taps t;
    t.k = (int) std::ceil(support) * 2 + 1;
    t.from.resize((size_t) out), t.n.resize((size_t) out), t.w.assign((size_t) out * t.k, 0);
    std::vector<double> d((size_t) t.k);
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, (int) (center - support + 0.5)), n = std::min(in, (int) (center + support + 0.5)) - lo;
        double sum = 0.0;
        for (int x = 0; x < n; ++x) sum += d[(size_t) x] = cubic((x + lo - center + 0.5) * ss);
        for (int x = 0; x < n; ++x) {
            if (sum != 0.0) d[(size_t) x] /= sum;
            t.w[(size_t) i * t.k + x] = (int32_t) (d[(size_t) x] * std::ldexp(1.0, BITS) + (d[(size_t) x] < 0 ? -0.5 : 0.5));
        }
        t.from[(size_t) i] = lo, t.n[(size_t) i] = n;
    }
    return t;
}
uint8_t clip8(int v) { return (uint8_t) std::min(255, std::max(0, v)); }
// f(first, end) over n rows, shared by a few threads: a row's result does not depend on the others
template <class F> void share(int n, const F& f) {
    const int k = std::max(1, std::min({(int) std::thread::hardware_concurrency(), 8, n / 32}));
    std::vector<std::thread> t;
    for (int i = 1; i < k; ++i) t.emplace_back([&f, n, i, k] { f((int) ((int64_t) n * i / k), (int) ((int64_t) n * (i + 1) / k)); });
    f(0, n / k);
    for (std::thread& x : t) x.join();
}
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define WIDE __attribute__((target_clones("avx2", "default")))   // the same sums, eight at a time where the processor can
#else
#define WIDE
#endif
WIDE void add_row(int32_t* a, const uint8_t* p, int32_t k, size_t n) {
    for (size_t x = 0; x < n; ++x) a[x] += p[x] * k;
}
WIDE void clip_row(uint8_t* r, const int32_t* a, size_t n) {
    for (size_t x = 0; x < n; ++x) r[x] = clip8(a[x] >> BITS);
}
std::vector<uint8_t> across(const uint8_t* s, int w, int h, int out) {
    const Taps t = taps(w, out);
    std::vector<uint8_t> r((size_t) out * h * 3);
    share(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < out; ++x) {
                const int32_t* k = &t.w[(size_t) x * t.k];
                const uint8_t* p = s + ((size_t) y * w + t.from[(size_t) x]) * 3;
                int32_t a[3] = {1 << (BITS - 1), 1 << (BITS - 1), 1 << (BITS - 1)};
                for (int i = 0; i < t.n[(size_t) x]; ++i, p += 3) a[0] += p[0] * k[i], a[1] += p[1] * k[i], a[2] += p[2] * k[i];
                for (int c = 0; c < 3; ++c) r[((size_t) y * out + x) * 3 + c] = clip8(a[c] >> BITS);
            }
    });
    return r;
}
std::vector<uint8_t> down(const uint8_t* s, int w, int h, int out) {
    const Taps t = taps(h, out);
    const size_t n = (size_t) w * 3;
    std::vector<uint8_t> r(n * out);
    share(out, [&](int y0, int y1) {
        std::vector<int32_t> a(n);
        for (int y = y0; y < y1; ++y) {
            std::fill(a.begin(), a.end(), 1 << (BITS - 1));
            for (int i = 0; i < t.n[(size_t) y]; ++i) add_row(a.data(), s + (size_t) (t.from[(size_t) y] + i) * n, t.w[(size_t) y * t.k + i], n);
            clip_row(&r[(size_t) y * n], a.data(), n);
        }
    });
    return r;
}
}   // namespace

// the picture (sw x sh, 3 bytes a pixel) in the encoder's size: scaled as a whole, the rest of the frame black
std::vector<uint8_t> q4e_vis_fit(const uint8_t* s, int sw, int sh, int min_tokens, int max_tokens, int& w, int& h) {
    fit(sw, sh, min_tokens * CELL * CELL, max_tokens * CELL * CELL, w, h);
    const size_t n = (size_t) w * h * 3;
    if (sw == w && sh == h) return std::vector<uint8_t>(s, s + n);
    const float scale = std::min((float) w / sw, (float) h / sh);
    const int nw = std::min((int) std::ceil(sw * scale), w), nh = std::min((int) std::ceil(sh * scale), h), ox = (w - nw) / 2, oy = (h - nh) / 2;
    std::vector<uint8_t> a = nw != sw ? across(s, sw, sh, nw) : std::vector<uint8_t>(s, s + (size_t) sw * sh * 3);
    if (nh != sh) a = down(a.data(), nw, sh, nh);
    std::vector<uint8_t> r(n, 0);
    for (int y = 0; y < nh; ++y) std::memcpy(&r[((size_t) (y + oy) * w + ox) * 3], &a[(size_t) y * nw * 3], (size_t) nw * 3);
    return r;
}

#ifndef Q4E_VIS_NO_MAIN
int main(int argc, char** argv) {
    int max_tokens = 4096, min_tokens = 8;   // (mtmd's own limits for this encoder)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--max-tokens") max_tokens = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--min-tokens") min_tokens = std::atoi(argv[++i]);
        else return std::fprintf(stderr, "usage: q4e_vis [--max-tokens N] [--min-tokens N]\n"), 2;
    }
    if (max_tokens < 1 || max_tokens > 16384 || min_tokens < 1 || min_tokens > max_tokens) return std::fprintf(stderr, "q4e_vis: 1 <= min-tokens <= max-tokens <= 16384\n"), 2;
    std::printf("READY %d\n", WIDTH), std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t sp = line.rfind(' ');
        std::string why;
        int w = 0, h = 0;
        if (line.rfind("ENC ", 0) != 0 || sp == std::string::npos || sp <= 4) why = "expected: ENC <picture> <out>";
        else {
            const std::string pic = line.substr(4, sp - 4), out = line.substr(sp + 1);
            int sw = 0, sh = 0, nc = 0;
            unsigned char* d = nullptr;
            if (!stbi_info(pic.c_str(), &sw, &sh, &nc)) why = "cannot read the image " + pic;
            else if ((double) sw * sh > MOST) why = "the image is too large";
            else if (!(d = stbi_load(pic.c_str(), &sw, &sh, &nc, 3))) why = "cannot read the image " + pic;
            else {
                const std::vector<uint8_t> px = q4e_vis_fit(d, sw, sh, min_tokens, max_tokens, w, h);
                stbi_image_free(d);
                const int32_t hd[3] = {0x31424752, w / 16, h / 16};
                std::FILE* f = std::fopen(out.c_str(), "wb");
                const bool ok = f && std::fwrite(hd, sizeof hd, 1, f) == 1 && std::fwrite(px.data(), 1, px.size(), f) == px.size();
                if ((f && std::fclose(f)) || !ok) why = "cannot write " + out;
            }
        }
        if (!why.empty()) std::printf("ERR %s\n", why.c_str());
        else std::printf("OK %d %d %d %.0f\n", w / CELL * (h / CELL), w / CELL, h / CELL, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    return 0;
}
#endif
