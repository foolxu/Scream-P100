// dspark_to_gguf.cpp (23 Dec 2026): DeepSeek V4.1 Flash's DSpark drafter (dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf, 8.5 GB) as a GGUF this
// engine reads beside the model (DS4_MTP=dspark.gguf): its three blocks become blocks 40 to 42, its experts IQ2_S (2.56 bits; they are MXFP4
// there), a format the engine's V4.1 kernels know. With a list of experts (a line a block, dspark_keep.txt) only those are kept, the most used
// ones, and the router chooses among them: all of the drafter then fits in VRAM. A draft is only a guess, so the replies stay the model's own.
//   L=llama.cpp; g++ -O2 -std=c++17 -I$L/ggml/include tools/dspark_to_gguf.cpp src/gguf_min.cpp -o dspark_to_gguf -L$L/build/bin -lggml-base -lpthread -Wl,-rpath,$L/build/bin
//   ./dspark_to_gguf dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf dspark.gguf [tools/dspark_keep.txt|-] [first block 40] [threads]
#include "../src/gguf_min.hpp"
#include "ggml.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using q4e::GgufMin;
using q4e::GTensor;
int main(int argc, char** argv) {
    if (argc < 3) return std::printf("dspark_to_gguf IN.gguf OUT.gguf [LIST|-] [first block 40] [threads]\n"), 1;
    const int b0 = argc > 4 ? std::atoi(argv[4]) : 40, nth = argc > 5 ? std::atoi(argv[5]) : (int) std::thread::hardware_concurrency();
    const ggml_type Q = GGML_TYPE_IQ2_S;
    GgufMin g(argv[1]);
    const int nl = (int) g.i("dflash.block_count"), all = (int) g.i("dflash.expert_count");
    std::vector<std::vector<int>> keep((size_t) nl);   // [block] its experts, in their new order
    if (argc > 3 && std::strcmp(argv[3], "-")) {
        std::ifstream in(argv[3]);
        std::string l;
        for (auto& k : keep) {
            if (!std::getline(in, l)) return std::printf("%s: %d lines, one a block, are needed\n", argv[3], nl), 1;
            std::stringstream x(l);
            for (int e; x >> e;) if (e >= 0 && e < all) k.push_back(e);
            if (k.empty() || k.size() % 4) return std::printf("%s: a multiple of 4 experts a block\n", argv[3]), 1;
        }
    } else for (auto& k : keep) for (int e = 0; e < all; ++e) k.push_back(e);
    struct Out { std::string name; const GTensor* t; uint32_t type; uint64_t off, bytes; int block; };   // block: of its experts' tensors (one part an expert), else -1
    std::vector<Out> out;
    uint64_t at = 0;
    auto add = [&](const std::string& from, const std::string& to) {
        const GTensor& t = g.t(from);
        const bool ex = from.find("_exps.") != std::string::npos, part = ex || from.find("ffn_gate_inp.") != std::string::npos || from.find("exp_probs_b.") != std::string::npos;
        const int bl = part ? std::atoi(from.c_str() + 4) : -1;
        const uint64_t ne = part ? keep[(size_t) bl].size() : 0;
        const uint64_t b = ex ? (uint64_t) ggml_row_size(Q, t.ne[0]) * t.ne[1] * ne : part ? t.nbytes / all * ne : t.nbytes;
        out.push_back({to, &t, ex ? (uint32_t) Q : t.type, at, b, bl}), at = (at + b + 31) / 32 * 32;
    };
    for (int i = 0; i < nl; ++i)
        for (const char* n : {"attn_sinks.weight", "attn_kv_a_norm.weight", "attn_q_a_norm.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight", "attn_q_a.weight",
                              "attn_q_b.weight", "attn_norm.weight", "exp_probs_b.bias", "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight",
                              "ffn_norm.weight", "hc_attn_base.weight", "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_ffn_base.weight", "hc_ffn_fn.weight", "hc_ffn_scale.weight",
                              "ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_up_exps.weight"})
            add("blk." + std::to_string(i) + "." + n, "blk." + std::to_string(b0 + i) + "." + n);
    for (const char* n : {"fc.weight", "enc.output_norm.weight", "output_norm.weight", "conf_proj.weight", "markov_w1.weight", "markov_w2.weight"}) add(n, std::string("dspark.") + n);
    if (g.find("conf_proj.bias")) add("conf_proj.bias", "dspark.conf_proj.bias");
    std::FILE* f = std::fopen(argv[2], "wb");
    if (!f) return std::printf("cannot write %s\n", argv[2]), 1;
    std::vector<uint8_t> h;
    auto put = [&](const void* p, size_t n) { h.insert(h.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto u32 = [&](uint32_t v) { put(&v, 4); };
    auto u64 = [&](uint64_t v) { put(&v, 8); };
    auto str = [&](const std::string& s) { u64(s.size()), put(s.data(), s.size()); };
    auto key = [&](const char* k, uint32_t v) { str(k), u32(4), u32(v); };
    put("GGUF", 4), u32(3), u64(out.size()), u64(5);
    str("general.architecture"), u32(8), str("ds4-dspark");
    key("dspark.block_count", (uint32_t) nl), key("dspark.expert_used_count", (uint32_t) g.i("dflash.expert_used_count"));
    key("dspark.target_layer", (uint32_t) g.ia("dflash.target_layers")[0]);
    key("dspark.mask_token_id", g.has("tokenizer.ggml.mask_token_id") ? (uint32_t) g.i("tokenizer.ggml.mask_token_id") : 0xffffffffu);
    for (const Out& o : out) {
        str(o.name), u32((uint32_t) o.t->n_dims);
        for (int d = 0; d < o.t->n_dims; ++d) u64((uint64_t) (o.block >= 0 && d == o.t->n_dims - 1 ? (int64_t) keep[(size_t) o.block].size() : o.t->ne[d]));
        u32(o.type), u64(o.off);
    }
    while (h.size() % 32) h.push_back(0);
    std::fwrite(h.data(), 1, h.size(), f);
    ggml_quantize_init(Q);
    std::vector<uint8_t> buf;
    double e2 = 0, w2 = 0;
    for (const Out& o : out) {
        const GTensor& t = *o.t;
        std::fseek(f, (long) (h.size() + o.off), SEEK_SET);
        const std::vector<int>* const ks = o.block >= 0 ? &keep[(size_t) o.block] : nullptr;
        if (o.type == t.type) {
            if (ks) for (int e : *ks) std::fwrite(t.data + t.nbytes / all * (size_t) e, 1, t.nbytes / all, f);
            else std::fwrite(t.data, 1, t.nbytes, f);
            continue;
        }
        buf.assign(o.bytes, 0);
        const int64_t rows = t.ne[1] * (int64_t) ks->size(), nc = t.ne[0], part = 32;
        const size_t rs = ggml_row_size(Q, nc);
        std::atomic<int64_t> next{0};
        std::vector<std::thread> th;
        std::vector<double> es((size_t) nth), ws((size_t) nth);
        const auto tr = ggml_get_type_traits((ggml_type) t.type)->to_float, qr = ggml_get_type_traits(Q)->to_float;
        for (int i = 0; i < nth; ++i) th.emplace_back([&, i] {
            std::vector<float> x((size_t) (part * nc)), y((size_t) nc);
            for (int64_t r; (r = next.fetch_add(part)) < rows;) {
                const int64_t n = std::min(part, rows - r);
                for (int64_t k = 0; k < n; ++k) tr(t.data + (size_t) ((*ks)[(size_t) ((r + k) / t.ne[1])] * t.ne[1] + (r + k) % t.ne[1]) * t.row_bytes(), x.data() + k * nc, nc);
                ggml_quantize_chunk(Q, x.data(), buf.data() + (size_t) r * rs, 0, n, nc, nullptr);
                qr(buf.data() + (size_t) r * rs, y.data(), nc);
                for (int64_t c = 0; c < nc; ++c) es[(size_t) i] += (x[(size_t) c] - y[(size_t) c]) * (x[(size_t) c] - y[(size_t) c]), ws[(size_t) i] += x[(size_t) c] * x[(size_t) c];
            }
        });
        for (auto& x : th) x.join();
        double e = 0, w = 0;
        for (int i = 0; i < nth; ++i) e += es[(size_t) i], w += ws[(size_t) i];
        e2 += e, w2 += w;
        std::printf("%s: relative error %.3f\n", o.name.c_str(), std::sqrt(e / w)), std::fflush(stdout);
        std::fwrite(buf.data(), 1, buf.size(), f);
    }
    std::fseek(f, 0, SEEK_END);
    while ((uint64_t) std::ftell(f) < h.size() + at) std::fputc(0, f);
    std::fclose(f);
    std::printf("%s: %zu tensors, the experts' relative error %.3f\n", argv[2], out.size(), std::sqrt(e2 / w2));
}
