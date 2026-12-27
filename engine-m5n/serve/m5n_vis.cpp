// m5n_vis.cpp (20 Dec 2026): Mistral 5 Nano's picture encoder (llama.cpp's mtmd with the model's mmproj, on the CPU) as a process
// that stays up, for m5n_server.py. A picture becomes the encoder's rows (a Pixtral-style grid: each row of patches, then an
// [IMG_BREAK] row, except after the last) and the text tokens mtmd puts after it ([IMG_END]).
// Protocol: a line "OUT<TAB>PICTURE" (paths). The rows go to OUT as one record the engine's GENI reads ('SVE1', n, nx = n, ny = 1,
// width, then n x width floats); the answer is one line "ok N MS POST..." (N rows, MS the encode time in ms, POST the token ids
// that follow the picture) or "err MESSAGE". Start it with CUDA_VISIBLE_DEVICES= (no CUDA context beside the engine).
//   m5n_vis --model NANO.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N]
// With --pixels (24 Dec) it only prepares the picture and the engine encodes it on the cards (its VIS command): OUT gets the pixels
// scaled and normalized as mtmd does for this projector (int32 'SVP1', gx, gy patches, the patch size; then gy * 14 rows of gx * 14
// pixels, 3 floats each), and the N of the answer is the rows the encoder will make. No encoder in RAM then.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// ------------------------------------------------------------------ --pixels: mtmd's preparation of a picture for this projector
// ("pixtral" with bicubic_opencv; mtmd-image.cpp of llama.cpp, MIT)
struct Prep {
    int patch = 14, merge = 2, longest = 0, max_px = 0;
    float mean[3] = {0, 0, 0}, sd[3] = {1, 1, 1};
};
static bool prep_load(const std::string & path, int max_tokens, Prep & p, std::string & err) {
    gguf_init_params gp{true, nullptr};
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return err = "cannot read " + path, false;
    const auto u32 = [&](const char * k, int & v) {
        const int64_t i = gguf_find_key(g, k);
        if (i >= 0) v = (int) gguf_get_val_u32(g, i);
        return i >= 0;
    };
    const auto str = [&](const char * k) {
        const int64_t i = gguf_find_key(g, k);
        return std::string(i >= 0 ? gguf_get_val_str(g, i) : "");
    };
    const auto arr = [&](const char * k, float * v) {
        const int64_t i = gguf_find_key(g, k);
        if (i < 0 || gguf_get_arr_type(g, i) != GGUF_TYPE_FLOAT32 || gguf_get_arr_n(g, i) < 3) return false;
        std::memcpy(v, gguf_get_arr_data(g, i), 12);
        return true;
    };
    const bool ok = u32("clip.vision.patch_size", p.patch) && u32("clip.vision.spatial_merge_size", p.merge) && u32("clip.vision.preproc_image_size", p.longest) &&
                    arr("clip.vision.image_mean", p.mean) && arr("clip.vision.image_std", p.sd) && str("clip.projector_type") == "pixtral" &&
                    str("clip.vision.image_resize_algo") == "bicubic_opencv" && p.longest > 0;
    gguf_free(g);
    if (!ok) return err = "--pixels: not the picture preparation this program knows", false;
    const int area = p.patch * p.merge * p.patch * p.merge, side = (p.longest + p.patch * p.merge - 1) / (p.patch * p.merge);
    p.max_px = (max_tokens > 0 ? max_tokens : std::min(side * side, 46 * 46 * 4 / (p.merge * p.merge))) * area;   // (mtmd's own limit without one)
    return true;
}
static void prep_size(const Prep & p, int & w, int & h) {
    const double ratio = double(std::max(w, h)) / p.longest;
    if (ratio > 1.0) w = std::max(1, (int) std::nearbyint(w / ratio)), h = std::max(1, (int) std::nearbyint(h / ratio));
    const int f = p.patch * p.merge, longest = std::min(p.longest, std::max(w, h));
    const float scale = std::min((float) longest / w, (float) longest / h);
    int W = (int) std::ceil(w * scale / (float) f) * f, H = (int) std::ceil(h * scale / (float) f) * f;
    if (H * W > p.max_px) {
        const auto beta = std::sqrt((float) h * w / p.max_px);
        H = std::max(f, (int) std::floor(h / beta / (float) f) * f), W = std::max(f, (int) std::floor(w / beta / (float) f) * f);
    }
    if ((int64_t) W * H > p.max_px) {
        int &a = W > H ? W : H, &b = W > H ? H : W;
        a = std::max(f, p.max_px / b / f * f);
    }
    w = W, h = H;
}
// cv2.INTER_CUBIC on floats, no antialiasing, no clipping; then / 255, - mean, / std
static std::vector<float> prep_pixels(const Prep & p, const unsigned char * src, int sw, int sh, int w, int h) {
    std::vector<float> out((size_t) w * h * 3);
    if (sw == w && sh == h)
        for (size_t i = 0; i < out.size(); ++i) out[i] = (float) src[i] / 255.0f;
    else {
        struct Tap {
            int idx[4];
            float w[4];
        };
        const auto taps = [](int in, int n) {
            std::vector<Tap> r((size_t) n);
            const double scale = double(in) / n;
            constexpr float a = -0.75f;
            for (int i = 0; i < n; ++i) {
                const float pos = (i + 0.5) * scale - 0.5;
                const int base = int(std::floor(pos));
                const float x = pos - base, y = 1.0f - x;
                Tap & f = r[(size_t) i];
                for (int j = 0; j < 4; ++j) f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
                f.w[0] = a * x * y * y;
                f.w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
                f.w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
                f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
            }
            return r;
        };
        const std::vector<Tap> cols = taps(sw, w), rows = taps(sh, h);
        float * o = out.data();
        for (const Tap & r : rows)
            for (const Tap & c : cols) {
                float rgb[3] = {};
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        const unsigned char * s = src + ((size_t) r.idx[j] * sw + c.idx[i]) * 3;
                        const float k = c.w[i] * r.w[j];
                        for (int ch = 0; ch < 3; ++ch) rgb[ch] += s[ch] * k;
                    }
                for (float x : rgb) *o++ = x / 255.0f;
            }
    }
    for (size_t i = 0; i < out.size(); ++i) out[i] = (out[i] - p.mean[i % 3]) / p.sd[i % 3];
    return out;
}
static bool is_picture(const std::string & path) {   // the formats the helper decodes by itself (without a vision context, which --pixels has none of)
    unsigned char b[12] = {};
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t n = std::fread(b, 1, 12, f);
    std::fclose(f);
    if (n < 12) return false;
    return !std::memcmp(b, "\x89PNG", 4) || !std::memcmp(b, "\xff\xd8\xff", 3) || !std::memcmp(b, "GIF8", 4) || !std::memcmp(b, "BM", 2) ||
           (!std::memcmp(b, "RIFF", 4) && !std::memcmp(b + 8, "WEBP", 4));
}
static int pixels_main(const llama_vocab * vocab, const std::string & mmproj, int max_tokens) {
    Prep p;
    std::string err;
    if (!prep_load(mmproj, max_tokens, p, err)) return std::fprintf(stderr, "m5n_vis: %s\n", err.c_str()), 1;
    std::vector<llama_token> post(8);
    const char * end = "[IMG_END]";
    const int np = llama_tokenize(vocab, end, (int) std::strlen(end), post.data(), (int) post.size(), false, true);
    if (np < 1) return std::fprintf(stderr, "m5n_vis: no [IMG_END] in the vocabulary\n"), 1;
    std::fprintf(stderr, "m5n_vis: ready (pixels for the engine's encoder)\n");
    std::cout << "ready pixels" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            std::cout << "err expected OUT<TAB>PICTURE" << std::endl;
            continue;
        }
        const std::string out = line.substr(0, tab), pic = line.substr(tab + 1);
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw{nullptr, nullptr};
        if (is_picture(pic)) bw = mtmd_helper_bitmap_init_from_file(nullptr, pic.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            std::cout << "err cannot read the picture " << pic << std::endl;
            continue;
        }
        const int sw = (int) mtmd_bitmap_get_nx(bw.bitmap), sh = (int) mtmd_bitmap_get_ny(bw.bitmap);
        int w = sw, h = sh;
        prep_size(p, w, h);
        const std::vector<float> px = prep_pixels(p, mtmd_bitmap_get_data(bw.bitmap), sw, sh, w, h);
        mtmd_bitmap_free(bw.bitmap);
        std::FILE * f = std::fopen(out.c_str(), "wb");
        const int32_t hd[4] = {0x31505653, w / p.patch, h / p.patch, p.patch};
        const bool ok = f && std::fwrite(hd, 4, 4, f) == 4 && std::fwrite(px.data(), 4, px.size(), f) == px.size();
        if (f) std::fclose(f);
        if (!ok) {
            std::cout << "err cannot write " << out << std::endl;
            continue;
        }
        const int cx = w / (p.patch * p.merge), cy = h / (p.patch * p.merge);
        std::cout << "ok " << cx * cy + cy - 1 << " " << (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        for (int i = 0; i < np; ++i) std::cout << " " << post[(size_t) i];
        std::cout << std::endl;
    }
    return 0;
}

int main(int argc, char ** argv) {
    std::string model, mmproj;
    int threads = 16, max_tokens = 0;
    bool pixels = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!std::strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!std::strcmp(argv[i], "--pixels")) pixels = true;
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    }
    if (model.empty() || mmproj.empty()) {
        std::fprintf(stderr, "usage: m5n_vis --model NANO.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N] [--pixels]\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;   // the vocabulary and the width only: mtmd tokenizes the text around the picture and checks the width
    mp.n_gpu_layers = 0;
    llama_model* lm = llama_model_load_from_file(model.c_str(), mp);
    if (!lm) {
        std::fprintf(stderr, "m5n_vis: cannot load %s\n", model.c_str());
        return 1;
    }
    if (pixels) return pixels_main(llama_model_get_vocab(lm), mmproj, max_tokens);
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = threads;
    cp.print_timings = false;
    cp.warmup = false;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), lm, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::fprintf(stderr, "m5n_vis: %s is not a vision projector for this model\n", mmproj.c_str());
        return 1;
    }
    // the rows' width: the model's embedding length (a vocab_only load leaves n_embd at 0: from the GGUF's metadata)
    int width = llama_model_n_embd(lm);
    if (width <= 0) {
        gguf_init_params gp{true, nullptr};
        gguf_context* g = gguf_init_from_file(model.c_str(), gp);
        if (g) {
            const int64_t ka = gguf_find_key(g, "general.architecture");
            if (ka >= 0) {
                const int64_t ke = gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".embedding_length").c_str());
                if (ke >= 0) width = (int) gguf_get_val_u32(g, ke);
            }
            gguf_free(g);
        }
    }
    if (width <= 0) {
        std::fprintf(stderr, "m5n_vis: the model's width is unknown\n");
        return 1;
    }
    const char* marker = mtmd_default_marker();
    std::fprintf(stderr, "m5n_vis: ready (width %d, %d threads)\n", width, threads);
    std::cout << "ready" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            std::cout << "err expected OUT<TAB>PICTURE" << std::endl;
            continue;
        }
        const std::string out = line.substr(0, tab), pic = line.substr(tab + 1);
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, pic.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            std::cout << "err cannot read the picture " << pic << std::endl;
            continue;
        }
        mtmd_input_text txt{marker, std::strlen(marker), false, true};
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const mtmd_bitmap* bms[1] = {bw.bitmap};
        std::string err;
        std::vector<int> post;
        const mtmd_input_chunk* img = nullptr;
        if (mtmd_tokenize(ctx, chunks, &txt, bms, 1) != 0) err = "mtmd_tokenize failed";
        for (size_t i = 0; err.empty() && i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            const auto ty = mtmd_input_chunk_get_type(c);
            if (ty == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                if (img) err = "more than one picture chunk";
                img = c;
            } else if (ty == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const llama_token* t = mtmd_input_chunk_get_tokens_text(c, &n);
                if (!img && n) err = "text before the picture";   // (Pixtral: nothing before, [IMG_END] after)
                for (size_t j = 0; j < n; ++j) post.push_back(t[j]);
            } else
                err = "not a picture";
        }
        if (err.empty() && !img) err = "no picture chunk";
        size_t n = 0;
        if (err.empty()) {
            n = mtmd_input_chunk_get_n_tokens(img);
            if (mtmd_encode_chunk(ctx, img) != 0) err = "mtmd_encode_chunk failed";
        }
        if (err.empty()) {
            const float* e = mtmd_get_output_embd(ctx);
            std::FILE* f = std::fopen(out.c_str(), "wb");
            const int32_t h[5] = {0x31455653, (int32_t) n, (int32_t) n, 1, width};
            if (!f || std::fwrite(h, 4, 5, f) != 5 || std::fwrite(e, 4, n * (size_t) width, f) != n * (size_t) width) err = "cannot write " + out;
            if (f) std::fclose(f);
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        if (!err.empty()) {
            std::cout << "err " << err << std::endl;
            continue;
        }
        const long ms = (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "ok " << n << " " << ms;
        for (int t : post) std::cout << " " << t;
        std::cout << std::endl;
    }
    mtmd_free(ctx);
    llama_model_free(lm);
    return 0;
}
