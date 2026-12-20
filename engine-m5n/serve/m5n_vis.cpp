// m5n_vis.cpp (20 Dec 2026): Mistral 5 Nano's picture encoder (llama.cpp's mtmd with the model's mmproj, on the CPU) as a process
// that stays up, for m5n_server.py. A picture becomes the encoder's rows (a Pixtral-style grid: each row of patches, then an
// [IMG_BREAK] row, except after the last) and the text tokens mtmd puts after it ([IMG_END]).
// Protocol: a line "OUT<TAB>PICTURE" (paths). The rows go to OUT as one record the engine's GENI reads ('SVE1', n, nx = n, ny = 1,
// width, then n x width floats); the answer is one line "ok N MS POST..." (N rows, MS the encode time in ms, POST the token ids
// that follow the picture) or "err MESSAGE". Start it with CUDA_VISIBLE_DEVICES= (no CUDA context beside the engine).
//   m5n_vis --model NANO.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N]
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model, mmproj;
    int threads = 16, max_tokens = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!std::strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    }
    if (model.empty() || mmproj.empty()) {
        std::fprintf(stderr, "usage: m5n_vis --model NANO.gguf --mmproj MMPROJ.gguf [--threads N] [--max-tokens N]\n");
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
