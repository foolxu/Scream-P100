// ref_dump.cpp (18 Dec 2026): the reference for engine-m5n (Mistral 5 Nano / NemoChonk). Runs llama.cpp on the CPU over a
// prompt in one batch and writes, into OUT/:
//   tokens.bin   the prompt's token ids (int32)
//   logits.bin   every position's logits (float32, n x n_vocab)
//   <name>.bin   every graph tensor whose name starts with one of the given prefixes (float32 as ggml holds it), e.g.
//                l_out-3 (the 3 HC streams after block 3: ne0 = 3 streams, then n_embd x n_tokens)
//   ref_dump MODEL.gguf OUT (--prompt TEXT | --tokens FILE) [--names l_out-,result_norm] [--threads N] [--ctx N] [--last N]
//            [--extra FILE.gguf]   one more file beside the model's shards (DeepSeek V4.1's Engram table)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Dump {
    std::string dir;
    std::vector<std::string> prefixes;
    std::map<std::string, int> seen;
    std::vector<uint8_t> buf;
};

static bool want(const Dump& d, const char* name) {
    for (auto& p : d.prefixes)
        if (std::strncmp(name, p.c_str(), p.size()) == 0) return true;
    return false;
}

static bool cb_eval(struct ggml_tensor* t, bool ask, void* ud) {
    Dump& d = *(Dump*) ud;
    if (ask) return want(d, t->name);
    if (!want(d, t->name)) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        std::fprintf(stderr, "ref_dump: %s is not a contiguous f32 tensor, skipped\n", t->name);
        return true;
    }
    const size_t n = ggml_nbytes(t);
    d.buf.resize(n);
    ggml_backend_tensor_get(t, d.buf.data(), 0, n);
    std::string name = t->name;
    const int k = d.seen[name]++;
    if (k) name += "." + std::to_string(k);
    FILE* f = std::fopen((d.dir + "/" + name + ".bin").c_str(), "wb");
    std::fwrite(d.buf.data(), 1, n, f);
    std::fclose(f);
    FILE* m = std::fopen((d.dir + "/shapes.txt").c_str(), "a");
    std::fprintf(m, "%s %lld %lld %lld %lld\n", name.c_str(), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                 (long long) t->ne[3]);
    std::fclose(m);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "ref_dump MODEL.gguf OUT (--prompt TEXT | --tokens FILE) [--names a,b] [--threads N] [--ctx N]\n");
        return 1;
    }
    const std::string model_path = argv[1];
    Dump d;
    d.dir = argv[2];
    std::string prompt, tok_file, extra, names = "l_out-,result_norm";
    int threads = 16, n_ctx = 8192, last = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--prompt") prompt = argv[i + 1];
        else if (a == "--tokens") tok_file = argv[i + 1];
        else if (a == "--names") names = argv[i + 1];
        else if (a == "--extra") extra = argv[i + 1];
        else if (a == "--threads") threads = atoi(argv[i + 1]);
        else if (a == "--ctx") n_ctx = atoi(argv[i + 1]);
        else if (a == "--last") last = atoi(argv[i + 1]);   // only the last N positions' logits (0: all)
    }
    std::stringstream ss(names);
    for (std::string p; std::getline(ss, p, ',');)
        if (!p.empty()) d.prefixes.push_back(p);
    std::remove((d.dir + "/shapes.txt").c_str());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;   // no MXFP4 repacking: it copies ~50 GB of experts into anonymous memory (18 Dec: swap beside q4e)
    std::vector<std::string> files = {model_path};
    if (const size_t at = model_path.find("-00001-of-"); at != std::string::npos)
        for (int i = 2, n = atoi(model_path.c_str() + at + 10); i <= n; ++i) {
            char no[16];
            std::snprintf(no, sizeof no, "%05d", i);
            files.push_back(std::string(model_path).replace(at + 1, 5, no));
        }
    if (!extra.empty()) files.push_back(extra);
    std::vector<const char*> paths;
    for (auto& p : files) paths.push_back(p.c_str());
    llama_model* model = extra.empty() ? llama_model_load_from_file(model_path.c_str(), mp) : llama_model_load_from_splits(paths.data(), paths.size(), mp);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (!tok_file.empty()) {
        std::ifstream f(tok_file, std::ios::binary);
        int32_t t;
        while (f.read((char*) &t, 4)) toks.push_back(t);
    } else {
        toks.resize(prompt.size() + 16);
        const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, true);
        if (n < 0) return 1;
        toks.resize(n);
    }
    const int n = (int) toks.size();
    std::fprintf(stderr, "ref_dump: %d tokens\n", n);
    {
        FILE* f = std::fopen((d.dir + "/tokens.bin").c_str(), "wb");
        std::fwrite(toks.data(), 4, n, f);
        std::fclose(f);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max(n_ctx, n + 16);
    cp.n_batch = cp.n_ubatch = std::max(n, 32);
    cp.n_threads = cp.n_threads_batch = threads;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &d;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) {
        std::fprintf(stderr, "ref_dump: llama_decode failed\n");
        return 1;
    }
    FILE* f = std::fopen((d.dir + "/logits.bin").c_str(), "wb");
    for (int i = last > 0 ? std::max(0, n - last) : 0; i < n; ++i) std::fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, f);
    std::fclose(f);
    // the greedy next token of the last position, for a quick look
    const float* l = llama_get_logits_ith(ctx, n - 1);
    int best = 0;
    for (int i = 1; i < n_vocab; ++i)
        if (l[i] > l[best]) best = i;
    char piece[256] = {};
    if (llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_NONE)   // make_tiny's models have no tokenizer
    llama_token_to_piece(vocab, best, piece, sizeof piece - 1, 0, true);
    std::fprintf(stderr, "ref_dump: next token %d '%s' (%.4f)\n", best, piece, l[best]);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
