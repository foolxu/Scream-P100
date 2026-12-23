// mtp_to_gguf.cpp (22 Dec 2026): DeepSeek V4 Flash's own draft head (its MTP layer: the last shard of the original FP8 release,
// model-00046-of-00046.safetensors, 3.6 GB) as a GGUF this engine reads beside a model file that lacks it (DS4_MTP=mtp.gguf).
// Nothing is rounded: the FP8 (e4m3) weights times their 128 x 128 blocks' powers of two are BF16 values, the experts' FP4 (e2m1) with a
// power of two every 32 weights are MXFP4 blocks as they are.
//   g++ -O2 -std=c++17 -o mtp_to_gguf mtp_to_gguf.cpp && ./mtp_to_gguf model-00046-of-00046.safetensors mtp.gguf [layer 43]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
struct T { std::string dt; std::vector<int64_t> sh; uint64_t a, b; };
static std::map<std::string, T> parse(const std::string& h) {   // safetensors' flat header: {"name":{"dtype":"..","shape":[..],"data_offsets":[a,b]},..}
    std::map<std::string, T> m;
    size_t p = 0;
    auto str = [&] { p = h.find('"', p) + 1; const size_t e = h.find('"', p); const std::string s = h.substr(p, e - p); p = e + 1; return s; };
    auto nums = [&] {
        std::vector<int64_t> v;
        p = h.find('[', p) + 1;
        while (h[p] != ']') { char* e; v.push_back(std::strtoll(h.c_str() + p, &e, 10)), p = (size_t) (e - h.c_str()); while (h[p] == ',' || h[p] == ' ') ++p; }
        ++p;
        return v;
    };
    while (h.find('"', p) != std::string::npos) {
        const std::string n = str();
        if (n == "__metadata__") { p = h.find('}', p) + 1; continue; }
        T t;
        for (int k = 0; k < 3; ++k) {
            const std::string f = str();
            if (f == "dtype") t.dt = str();
            else if (f == "shape") t.sh = nums();
            else { const auto o = nums(); t.a = (uint64_t) o[0], t.b = (uint64_t) o[1]; }
        }
        p = h.find('}', p) + 1;
        m[n] = t;
    }
    return m;
}
struct Out { std::string name; uint32_t type; std::vector<uint64_t> ne; std::vector<uint8_t> d; };
int main(int argc, char** argv) {
    if (argc < 3) return std::printf("mtp_to_gguf SHARD.safetensors OUT.gguf [layer 43]\n"), 1;
    const int il = argc > 3 ? std::atoi(argv[3]) : 43;
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return std::printf("cannot open %s\n", argv[1]), 1;
    uint64_t n;
    if (std::fread(&n, 8, 1, f) != 1 || n > (1u << 28)) return std::printf("not a safetensors file\n"), 1;
    std::string h(n, 0);
    if (std::fread(&h[0], 1, n, f) != n) return 1;
    const auto m = parse(h);
    auto raw = [&](const std::string& k) {
        const auto i = m.find(k);
        if (i == m.end()) throw std::runtime_error("no tensor " + k);
        std::vector<uint8_t> v(i->second.b - i->second.a);
        std::fseek(f, (long) (8 + n + i->second.a), SEEK_SET);
        if (std::fread(v.data(), 1, v.size(), f) != v.size()) throw std::runtime_error("short read of " + k);
        return v;
    };
    std::vector<Out> out;
    const std::string b = "blk." + std::to_string(il) + ".", s = "mtp.0.";
    auto ne = [&](const std::string& k) { std::vector<uint64_t> v; const auto& sh = m.at(k).sh; for (size_t i = sh.size(); i-- > 0;) v.push_back((uint64_t) sh[i]); return v; };
    auto f32 = [&](const std::string& from, const std::string& to) {   // F32 as it is, BF16 widened
        const T& t = m.at(s + from);
        std::vector<uint8_t> v = raw(s + from);
        if (t.dt == "BF16") {
            std::vector<uint8_t> w(v.size() * 2, 0);
            for (size_t i = 0; i < v.size() / 2; ++i) std::memcpy(w.data() + 4 * i + 2, v.data() + 2 * i, 2);
            v.swap(w);
        } else if (t.dt != "F32") throw std::runtime_error(from + " is " + t.dt);
        out.push_back({b + to, 0, ne(s + from), v});
    };
    auto fp8 = [&](const std::string& from, const std::string& to) {   // e4m3 x e8m0 -> BF16, exact
        const T &t = m.at(s + from + ".weight"), &ts = m.at(s + from + ".scale");
        if (t.dt != "F8_E4M3" || ts.dt != "F8_E8M0") throw std::runtime_error(from + " is " + t.dt + " / " + ts.dt);
        const auto w = raw(s + from + ".weight"), sc = raw(s + from + ".scale");
        const int64_t R = t.sh[0], C = t.sh[1], br = R / ts.sh[0], bc = C / ts.sh[1];
        std::vector<uint8_t> v((size_t) (R * C) * 2);
        for (int64_t r = 0; r < R; ++r)
            for (int64_t c = 0; c < C; ++c) {
                const uint8_t x = w[(size_t) (r * C + c)];
                const int e = x >> 3 & 15, mn = x & 7, k = (int) sc[(size_t) (r / br * ts.sh[1] + c / bc)] - 127;
                if ((x & 127) == 127) throw std::runtime_error("a NaN in " + from);
                const float y = std::ldexp((float) (e ? 8 + mn : mn), (e ? e : 1) - 10 + k) * (x & 128 ? -1.f : 1.f);
                uint32_t u;
                std::memcpy(&u, &y, 4);
                if (u & 0xffff) throw std::runtime_error("not a BF16 value in " + from);
                const uint16_t q = (uint16_t) (u >> 16);
                std::memcpy(v.data() + 2 * (size_t) (r * C + c), &q, 2);
            }
        out.push_back({b + to, 30, ne(s + from + ".weight"), v});
    };
    try {
        for (const char* k : {"hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"}) f32(k, std::string(k) + ".weight");
        f32("attn_norm.weight", "attn_norm.weight"), f32("ffn_norm.weight", "ffn_norm.weight");
        f32("attn.q_norm.weight", "attn_q_a_norm.weight"), f32("attn.kv_norm.weight", "attn_kv_a_norm.weight"), f32("attn.attn_sink", "attn_sinks.weight");
        f32("ffn.gate.bias", "exp_probs_b.bias");
        out.push_back({b + "ffn_gate_inp.weight", 30, ne(s + "ffn.gate.weight"), raw(s + "ffn.gate.weight")});
        fp8("attn.wq_a", "attn_q_a.weight"), fp8("attn.wkv", "attn_kv.weight"), fp8("attn.wq_b", "attn_q_b.weight");
        fp8("attn.wo_a", "attn_output_a.weight"), fp8("attn.wo_b", "attn_output_b.weight");
        fp8("ffn.shared_experts.w1", "ffn_gate_shexp.weight"), fp8("ffn.shared_experts.w2", "ffn_down_shexp.weight"), fp8("ffn.shared_experts.w3", "ffn_up_shexp.weight");
        fp8("e_proj", "mtp_e_proj.weight"), fp8("h_proj", "mtp_h_proj.weight");
        f32("enorm.weight", "mtp_e_norm.weight"), f32("hnorm.weight", "mtp_h_norm.weight"), f32("norm.weight", "mtp_norm.weight");
        f32("hc_head_fn", "mtp_hc_fn.weight"), f32("hc_head_base", "mtp_hc_base.weight"), f32("hc_head_scale", "mtp_hc_scale.weight");
        int NE = 0;
        while (m.count(s + "ffn.experts." + std::to_string(NE) + ".w1.weight")) ++NE;
        const char* wn[3][2] = {{"w1", "ffn_gate_exps.weight"}, {"w3", "ffn_up_exps.weight"}, {"w2", "ffn_down_exps.weight"}};
        for (auto& w : wn) {   // I8: two nibbles a byte, the first weight in the low one; MXFP4: a block's weights 0-15 in the low nibbles, 16-31 in the high ones
            Out o{b + w[1], 39, {}, {}};
            for (int e = 0; e < NE; ++e) {
                const std::string k = s + "ffn.experts." + std::to_string(e) + "." + w[0];
                const T &t = m.at(k + ".weight"), &ts = m.at(k + ".scale");
                if (t.dt != "I8" || ts.dt != "F8_E8M0" || t.sh[1] * 2 != ts.sh[1] * 32) throw std::runtime_error("the experts' format");
                const auto q = raw(k + ".weight"), sc = raw(k + ".scale");
                if (!e) o.ne = {(uint64_t) t.sh[1] * 2, (uint64_t) t.sh[0], (uint64_t) NE}, o.d.reserve(sc.size() * 17 * (size_t) NE);
                for (size_t bl = 0; bl < sc.size(); ++bl) {
                    const uint8_t* p = q.data() + 16 * bl;
                    uint8_t y[17] = {sc[bl]};
                    for (int i = 0; i < 32; ++i) y[1 + (i & 15)] |= (uint8_t) ((p[i >> 1] >> (4 * (i & 1)) & 15) << (i & 16 ? 4 : 0));
                    o.d.insert(o.d.end(), y, y + 17);
                }
            }
            out.push_back(std::move(o));
        }
    } catch (const std::exception& e) { return std::printf("%s\n", e.what()), 1; }
    FILE* g = std::fopen(argv[2], "wb");
    if (!g) return std::printf("cannot write %s\n", argv[2]), 1;
    auto u32 = [&](uint32_t x) { std::fwrite(&x, 4, 1, g); };
    auto u64 = [&](uint64_t x) { std::fwrite(&x, 8, 1, g); };
    auto st = [&](const std::string& x) { u64(x.size()), std::fwrite(x.data(), 1, x.size(), g); };
    u32(0x46554747u), u32(3), u64(out.size()), u64(2);
    st("general.architecture"), u32(8), st("deepseek4");
    st("deepseek4.mtp_layer"), u32(4), u32((uint32_t) il);
    uint64_t at = 0;
    for (const Out& o : out) {
        st(o.name), u32((uint32_t) o.ne.size());
        for (uint64_t x : o.ne) u64(x);
        u32(o.type), u64(at), at = (at + o.d.size() + 31) / 32 * 32;
    }
    auto pad = [&] { while (std::ftell(g) % 32) std::fputc(0, g); };
    pad();
    for (const Out& o : out) std::fwrite(o.d.data(), 1, o.d.size(), g), pad(), std::printf("%-32s type %2u %10.2f MB\n", o.name.c_str(), o.type, o.d.size() / 1e6);
    return std::fclose(g) ? 1 : 0;
}
