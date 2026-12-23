// to_f32.cpp (22 Dec 2026): a small model (make_tiny) with every quantized tensor widened to F32, holding the values engine-ds4 computes
// with (its Q4_K / Q5_K / Q6_K matrices go through Q8_0 first, as at load). llama.cpp's CPU path then runs plain F32 products:
// with quantized weights it rounds the activations to 8 bits too, about 1 % of noise a layer that hides the engine's own errors.
//   to_f32 IN.gguf OUT.gguf      (links ggml)
#include "../src/ds4_quant.hpp"
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <thread>
#include <atomic>
using namespace ds4;
int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "to_f32 IN.gguf OUT.gguf\n"), 1;
    q4e::GgufMin g(argv[1]);
    ggml_context* ci = nullptr;
    gguf_context* in = gguf_init_from_file(argv[1], {true, &ci});
    gguf_context* out = gguf_init_empty();
    gguf_set_kv(out, in);
    ggml_context* co = ggml_init({ggml_tensor_overhead() * 4096, nullptr, true});
    const int nt = (int) gguf_get_n_tensors(in);
    auto wide = [](int t) { return t != GGML_TYPE_F32 && t != GGML_TYPE_I32; };
    for (int i = 0; i < nt; ++i) {
        const ggml_tensor* t = ggml_get_tensor(ci, gguf_get_tensor_name(in, i));
        ggml_tensor* o = ggml_new_tensor(co, wide(t->type) ? GGML_TYPE_F32 : t->type, ggml_n_dims(t), t->ne);
        ggml_set_name(o, t->name), gguf_add_tensor(out, o);
    }
    gguf_write_to_file(out, argv[2], true);
    FILE* f = std::fopen(argv[2], "ab");
    size_t at = 0;
    for (int i = 0; i < nt; ++i) {
        const GTensor& t = g.t(gguf_get_tensor_name(in, i));
        const size_t off = gguf_get_tensor_offset(out, i);
        static const char zero[64] = {};
        if (off > at) std::fwrite(zero, 1, off - at, f), at = off;
        if (!wide((int) t.type)) {
            std::fwrite(t.data, 1, t.nbytes, f), at += t.nbytes;
            continue;
        }
        const int64_t w = t.ne[0], rows = t.ne[1] * t.ne[2];
        const bool emb = t.name == "token_embd.weight", k = !emb && (t.type == q4e::G_Q4_K || t.type == q4e::G_Q5_K || t.type == q4e::G_Q6_K);
        std::vector<float> x((size_t) (w * std::min<int64_t>(rows, 8192)));
        for (int64_t r0 = 0; r0 < rows; r0 += 8192) {
            const int64_t n = std::min<int64_t>(8192, rows - r0);
            std::vector<std::thread> th;
            std::atomic<int64_t> next{0};
            for (int c = 0; c < 4; ++c)
                th.emplace_back([&] {
                    for (int64_t r; (r = next.fetch_add(1)) < n;) {
                        float* y = x.data() + r * w;
                        dequant(t.type == q4e::G_IQ2_XS || t.type == q4e::G_IQ3_XXS || t.type == q4e::G_MXFP4 ? (uint32_t) q4e::G_F32 : t.type,
                                t.type == q4e::G_IQ2_XS || t.type == q4e::G_IQ3_XXS || t.type == q4e::G_MXFP4 ? (const uint8_t*) y : t.data + (size_t) (r0 + r) * t.row_bytes(), y, w);
                        if (t.type == q4e::G_IQ2_XS || t.type == q4e::G_IQ3_XXS || t.type == q4e::G_MXFP4) {
                            MatFmt m;
                            m.place(t.type, 1, (int) w, 0);
                            std::vector<uint8_t> h(m.end);
                            pack_mat(m, t.data + (size_t) (r0 + r) * t.row_bytes(), (int) w, 0, 0, h.data());
                            unpack_row(m, h.data(), 0, y);
                        }
                        if (k)
                            for (int64_t b = 0; b < w; b += 32) {
                                int8_t q[32];
                                uint16_t s;
                                q8_block(y + b, q, &s);
                                for (int j = 0; j < 32; ++j) y[b + j] = h2f(s) * q[j];
                            }
                    }
                });
            for (auto& c : th) c.join();
            std::fwrite(x.data(), 4, (size_t) (n * w), f), at += (size_t) (n * w) * 4;
        }
    }
    std::fclose(f);
    std::printf("%s: %.1f GB\n", argv[2], at / 1e9);
}
