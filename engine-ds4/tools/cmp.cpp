// cmp.cpp (22 Dec 2026): engine-ds4's dumps against llama.cpp's (ref/ref_dump.cpp), no numpy needed.
//   cmp REF_DIR OUR_DIR VOCAB [row width of a name, e.g. l_last=16384] ...
// logits.bin: per position KL(ref || ours), the same top-1, and with REF_DIR/tokens.bin the text's own mean -log p(next token) under both:
// llama.cpp's CPU code rounds its activations to 8 bits, so a KL says how far two approximations are apart, this says which is worse. Every other OUR_DIR/<name>-<il>.bin that REF_DIR has too: the largest
// relative error of a row (|ref - ours| / |ref|, 2-norms) and its position, in the order of the layers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static std::vector<float> rd(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<float> v((size_t) f.tellg() / 4);
    f.seekg(0), f.read((char*) v.data(), (std::streamsize) v.size() * 4);
    return v;
}
int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "cmp REF_DIR OUR_DIR VOCAB\n"), 1;
    const std::string R = argv[1], O = argv[2];
    const size_t V = (size_t) std::atoi(argv[3]);
    std::map<std::string, size_t> width = {{"l_last", 16384}, {"attn_norm", 4096}, {"ffn_norm", 4096}, {"attn_out", 4096}, {"ffn_out", 4096}, {"qr_norm", 1024}, {"result_norm", 4096}};
    std::vector<std::pair<std::pair<int, int>, std::string>> names;
    const std::vector<std::string> order = {"attn_norm", "qr_norm", "attn_out", "ffn_norm", "ffn_out", "l_last", "result_norm"};
    for (auto& e : std::filesystem::directory_iterator(O)) {
        const std::string n = e.path().stem().string();
        if (n == "logits" || e.path().extension() != ".bin") continue;
        const size_t d = n.rfind('-');
        const std::string b = n.substr(0, d);
        const int il = d == std::string::npos ? 1 << 20 : std::atoi(n.c_str() + d + 1);
        names.push_back({{il, (int) (std::find(order.begin(), order.end(), b) - order.begin())}, n});
    }
    std::sort(names.begin(), names.end());
    for (auto& [k, n] : names) {
        std::vector<float> r = rd(R + "/" + n + ".bin"), o = rd(O + "/" + n + ".bin");
        const std::string b = n.substr(0, n.rfind('-'));
        if (b == "ffn_out") {   // llama.cpp dumps its two addends
            const std::string il = n.substr(n.rfind('-'));
            r = rd(R + "/ffn_moe_out" + il + ".bin");
            const std::vector<float> s = rd(R + "/ffn_shexp" + il + ".bin");
            if (s.size() != r.size()) continue;
            for (size_t i = 0; i < r.size(); ++i) r[i] += s[i];
        }
        if (r.empty()) continue;
        const size_t w = width.count(b) ? width[b] : 4096, m = std::min(r.size(), o.size()) / w;
        double worst = 0, sum = 0;
        size_t at = 0;
        for (size_t t = 0; t < m; ++t) {
            double d = 0, q = 0;
            for (size_t i = 0; i < w; ++i) {
                const double x = r[t * w + i], y = o[t * w + i];
                d += (x - y) * (x - y), q += x * x;
            }
            const double e = std::isfinite(d) ? std::sqrt(d / (q + 1e-300)) : INFINITY;
            sum += e;
            if (!(e <= worst)) worst = e, at = t;
        }
        std::printf("%-14s rows %zu/%zu: error mean %.2e, worst %.2e at %zu\n", n.c_str(), m, r.size() / w, sum / (double) m, worst, at);
    }
    const std::vector<float> r = rd(R + "/logits.bin"), o = rd(O + "/logits.bin");
    const size_t m = std::min(r.size(), o.size()) / V;
    std::vector<int> tok;
    {
        std::ifstream f(R + "/tokens.bin", std::ios::binary);
        for (int t; f.read((char*) &t, 4);) tok.push_back(t);
    }
    double kls = 0, klm = 0, nr = 0, no = 0, nd = 0;
    size_t nn = 0;
    size_t same = 0, at = 0;
    for (size_t t = 0; t < m; ++t) {
        const float *x = r.data() + t * V, *y = o.data() + t * V;
        const float mx = *std::max_element(x, x + V), my = *std::max_element(y, y + V);
        double sx = 0, sy = 0, kl = 0;
        for (size_t i = 0; i < V; ++i) sx += std::exp((double) x[i] - mx), sy += std::exp((double) y[i] - my);
        for (size_t i = 0; i < V; ++i) {
            const double lp = (double) x[i] - mx - std::log(sx), lq = (double) y[i] - my - std::log(sy);
            kl += std::exp(lp) * (lp - lq);
        }
        if (t + 1 < tok.size() && m == tok.size()) {
            const size_t i = (size_t) tok[t + 1];
            const double a = std::log(sx) + mx - x[i], b = std::log(sy) + my - y[i];
            nr += a, no += b, nd += (a - b) * (a - b), ++nn;
        }
        kls += kl, same += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y;
        if (!(kl <= klm)) klm = kl, at = t;
    }
    std::printf("logits: %zu of %zu positions, KL mean %.3e, worst %.3e at %zu; the same top-1 at %zu\n", m, r.size() / V, m ? kls / (double) m : 0.0, klm, at, same);
    if (nn) std::printf("the text's mean -log p: %.4f with the reference, %.4f ours; a token differs by %.4f (rms), the mean's own noise %.4f\n", nr / (double) nn, no / (double) nn,
                        std::sqrt(nd / (double) nn), std::sqrt(nd) / (double) nn);
    return 0;
}
