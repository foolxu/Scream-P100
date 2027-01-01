// q4e-mock: the serving side (q4e_serve.cpp) over a toy engine on the CPU, so the protocol and Strata's server can be tested on
// any machine without the cards. The engine's own arguments (--serve --native MODEL ...; the model file is not read).
//
// The toy model answers from a script (Q4E_MOCK_SCRIPT, read again whenever it changes), lines of:
//   when <ids csv>    a rule's trigger
//   reply <ids csv>   its reply (the rule ends here)
//   eos <id>          the token after every reply (default 248046, Qwen4's <|im_end|>)
// The rule whose trigger ends latest in the conversation answers: its reply from where the conversation already continues
// it, then eos. No rule: the reply 1000, 1001, ..., 1023 and eos.
// As a hybrid model, it can go back only to copies of its recurrent states: rewind(p) keeps every token when p is the end,
// else lands on a multiple of Q4E_MOCK_CKPT (256). A prompt is read in chunks of Q4E_MOCK_CHUNK tokens (64), Q4E_MOCK_CHUNK_MS
// each (0); a window takes Q4E_MOCK_TOKEN_MS (0) and holds up to Q4E_MOCK_WINDOW tokens (16). The draft layer (--spec):
// the true continuation with every Q4E_MOCK_DRAFT_MISS-th draft (5) wrong. A row's logits: 10 for its token, 10 - m and
// 9.5 - m for two others (m: Q4E_MOCK_MARGIN, 2; a sampled reply keeps to the script with 40), 0 for the rest.
// Q4E_MOCK_LOG: a JSON line for every rewind and prompt read (the tests read what the engine got).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "q4e_serve.hpp"

namespace {

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : def;
}

std::vector<int> csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');)
        if (!t.empty()) out.push_back(std::stoi(t));
    return out;
}

class Mock : public q4e::ServeEngine {
public:
    explicit Mock(const q4e::ServeArgs& a)
        : ctx_(a.max_ctx), vocab_(env_int("Q4E_MOCK_VOCAB", 248320)), window_(std::max(1, env_int("Q4E_MOCK_WINDOW", 16))),
          ckpt_(std::max(1, env_int("Q4E_MOCK_CKPT", 256))), chunk_(std::max(1, env_int("Q4E_MOCK_CHUNK", 64))),
          chunk_ms_(env_int("Q4E_MOCK_CHUNK_MS", 0)), token_ms_(env_int("Q4E_MOCK_TOKEN_MS", 0)),
          miss_(std::max(1, env_int("Q4E_MOCK_DRAFT_MISS", 5))), margin_((float) env_int("Q4E_MOCK_MARGIN", 2)), mtp_(a.spec > 0), vision_(a.vision) {
        if (const char* p = std::getenv("Q4E_MOCK_SCRIPT")) script_path_ = p;
        if (const char* p = std::getenv("Q4E_MOCK_LOG")) log_path_ = p;
        row_.assign((size_t) vocab_, 0.f);
        load_script();
        if (a.batch > 1) {   // engine slots: 0 holds the context, the extra ones Q4E_MOCK_SLOT_CTX (one size, or one a slot from 1 on)
            nslot_ = a.batch;
            const char* sc = std::getenv("Q4E_MOCK_SLOT_CTX");
            const std::vector<int> v = csv_ints(sc && *sc ? sc : "1024");
            cap_.assign((size_t) nslot_, ctx_);
            for (int s = 1; s < nslot_; ++s) cap_[(size_t) s] = v[(size_t) std::min(s, (int) v.size()) - 1];
            sh_.assign((size_t) nslot_, {});
            owner_.assign((size_t) nslot_, -1);
            es_.assign(64, -1);
            vrows_.assign((size_t) nslot_, {});
            spare_ = std::max(8, env_int("Q4E_SLOT_SPARE", 2048));
        }
    }

    int vocab() const override { return vocab_; }
    int max_context() const override { return ctx_; }
    bool is_eos(int t) const override { return t == 248046 || t == 248044 || t == eos_; }
    int max_window() const override { return window_; }
    const std::vector<int>& tokens() const override { return toks_; }
    // pictures (--vision): rows of 8 floats; the log shows each picture's cell, grid and first value (null rows: -1)
    int image_pad() const override { return vision_ ? 248056 : -1; }
    int image_width() const override { return vision_ ? 8 : 0; }
    void set_images(const std::vector<q4e::Image>& images) override {
        if (!images.empty() && !vision_) throw std::runtime_error("q4e-mock: images need --vision");
        std::string s;
        for (const q4e::Image& im : images)
            s += std::string(s.empty() ? "" : ",") + "[" + std::to_string(im.cell) + "," + std::to_string(im.n) + "," + std::to_string(im.nx) +
                 "," + std::to_string(im.ny) + "," + (im.rows ? std::to_string(im.rows[0]) : std::string("-1")) + "]";
        log("{\"ev\":\"images\",\"images\":[" + s + "]}");
    }

    int rewind(int p) override {
        const int kept = p >= (int) toks_.size() ? (int) toks_.size() : p / ckpt_ * ckpt_;
        toks_.resize((size_t) kept);
        log("{\"ev\":\"rewind\",\"p\":" + std::to_string(p) + ",\"kept\":" + std::to_string(kept) + "}");
        return kept;
    }

    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        load_script();
        const int from = (int) toks_.size();
        int done = 0;
        bool stopped = false;
        while (done < n) {
            const int c = std::min(chunk_, n - done);
            if (chunk_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(chunk_ms_));
            toks_.insert(toks_.end(), ids + done, ids + done + c);
            done += c;
            if (!chunk_done(done)) {
                stopped = done < n;
                if (stopped) break;
            }
        }
        std::string all;
        for (int t : toks_) all += (all.empty() ? "" : ",") + std::to_string(t);
        log("{\"ev\":\"read\",\"from\":" + std::to_string(from) + ",\"n\":" + std::to_string(n) + ",\"done\":" + std::to_string(done) +
            ",\"stopped\":" + (stopped ? "true" : "false") + ",\"tokens\":[" + all + "]}");
        if (stopped) return -1;
        rows_.assign(1, predict(toks_));
        return rows_[0];
    }

    void verify(const int* win, int n, int* next) override {
        if (n < 1 || n > window_) throw std::runtime_error("q4e-mock: window of " + std::to_string(n));
        if ((int) toks_.size() + n > ctx_) throw std::runtime_error("q4e-mock: the window passes the context");
        if (token_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_ms_));
        win_.assign(win, win + n);
        rows_.clear();
        std::vector<int> h = toks_;
        for (int i = 0; i < n; ++i) {
            h.push_back(win[i]);
            rows_.push_back(next[i] = predict(h));
        }
    }

    void commit(int a) override {
        if (a < 0 || a >= (int) win_.size()) throw std::runtime_error("q4e-mock: commit(" + std::to_string(a) + ") after a window of " + std::to_string(win_.size()));
        toks_.insert(toks_.end(), win_.begin(), win_.begin() + a + 1);
        win_.clear();
    }

    const float* logits(int r) override {
        for (int i : hot_) row_[(size_t) i] = 0.f;
        const int t = rows_.at((size_t) r);
        hot_ = {t, (t + 1) % vocab_, (t + 7) % vocab_};
        row_[(size_t) hot_[0]] = 10.f;
        row_[(size_t) hot_[1]] = 10.f - margin_;
        row_[(size_t) hot_[2]] = 9.5f - margin_;
        return row_.data();
    }

    bool plans_drafts() const override { return env_int("Q4E_MOCK_PLANS", 0) != 0; }
    int draft(int last, int k, int* out) override {
        if (!mtp_) return 0;
        std::vector<int> h = toks_;
        h.push_back(last);
        for (int i = 0; i < k; ++i) {
            int t = predict(h);
            if (++drafted_ % miss_ == 0) t = (t + 1) % vocab_;
            out[i] = t;
            h.push_back(t);
        }
        return k;
    }

    // ---- batch slots (--batch N), as q4e keeps them: request slot p's conversation in engine slot es_[p]; a prompt is read in
    // engine slot 0 (slot 0's decoding conversation moved to a free slot first) or, when only an extra slot takes it, there; a
    // full extra slot moves to slot 0 when that is free, or changes places with slot 0's conversation when that one fits it.
    // Q4E_MOCK_LOG: a line for every move ("ev":"move"), read in a slot ("ev":"bread") and window ("ev":"bwin")
    int batch_slots() const override { return nslot_ > 1 ? nslot_ : 0; }
    void batch_hold() override {
        if (owner_.empty() || owner_[0] < 0) return;
        const int h = (int) toks_.size();
        int k = free_fit(h + spare_);
        if (k < 0) k = free_fit(h + 8);
        if (k < 0) throw std::runtime_error("refused: the decoding slot in engine slot 0 (" + std::to_string(h) + " positions) has nowhere to go");
        move(0, k);
    }
    int batch_read(int p, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) override {
        load_script();
        if (owner_[0] >= 0) {
            const int mv = free_fit((int) toks_.size() + spare_);
            int rd = free_fit(n + spare_);
            if (rd < 0) rd = free_fit(n + 64);
            if (mv < 0 && rd >= 0) {
                sh_[(size_t) rd].assign(ids, ids + n);
                kept = 0;
                if (!chunk_done(n)) return -1;
                owner_[(size_t) rd] = p, es_[(size_t) p] = rd;
                log("{\"ev\":\"bread\",\"slot\":" + std::to_string(p) + ",\"engine_slot\":" + std::to_string(rd) + ",\"n\":" + std::to_string(n) + "}");
                last_ = -2, read_tok_ = predict(sh_[(size_t) rd]);
                return read_tok_;
            }
        }
        batch_hold();
        int same = 0;
        while (same < (int) toks_.size() && same < n && toks_[(size_t) same] == ids[same]) ++same;
        kept = std::min(same, n - 1);
        toks_.assign(ids, ids + n);
        if (!chunk_done(n - kept)) return -1;
        owner_[0] = p, es_[(size_t) p] = 0;
        log("{\"ev\":\"bread\",\"slot\":" + std::to_string(p) + ",\"engine_slot\":0,\"n\":" + std::to_string(n) + "}");
        last_ = -2, read_tok_ = predict(toks_);
        return read_tok_;
    }
    void batch_step(const int* slots, const int* toks, int n, int* next) override {
        std::vector<int> rows((size_t) n, 1), keep((size_t) n, 0);
        batch_verify(slots, rows.data(), n, toks, next, false);
        batch_commit(slots, n, keep.data());
        last_ = -1;
    }
    const float* batch_logits(int p) override { return batch_logits_row(p, 0); }
    const float* batch_logits_row(int p, int r) override {
        if (last_ == -2) return logits_of(read_tok_);
        const int e = es_.at((size_t) p);
        return logits_of(vrows_.at((size_t) e).at((size_t) r));
    }
    bool batch_drafts_sampled() const override { return true; }
    int batch_room(int p) const override {
        const int e = es_.at((size_t) p);
        return e < 0 ? 0 : cap_[(size_t) e] - (int) hist(e).size();
    }
    int batch_grow(int p) override {
        const int k = es_.at((size_t) p);
        if (k < 0) return -1;
        const int h = (int) hist(k).size();
        if (h + 2 <= cap_[(size_t) k]) return 1;
        if (k == 0) return -1;
        if (owner_[0] < 0) {
            move(k, 0);
            return 1;
        }
        if ((int) toks_.size() + spare_ > cap_[(size_t) k]) return 0;
        const std::vector<int> mine = sh_[(size_t) k];
        const int q = owner_[0];
        move(0, k);   // (over this one's: a copy above, as q4e parks it)
        toks_ = mine;
        owner_[0] = p, es_[(size_t) p] = 0;
        log("{\"ev\":\"swap\",\"slot\":" + std::to_string(p) + ",\"with\":" + std::to_string(q) + "}");
        return 1;
    }
    void batch_end(int p) override {
        const int e = es_.at((size_t) p);
        if (e >= 0) owner_[(size_t) e] = -1;
        es_[(size_t) p] = -1;
    }
    bool batch_drafts() const override { return true; }
    void batch_mtp(const int* slots, const int* cur, const int* want, int n, std::vector<std::vector<int>>& out) override {
        out.assign((size_t) n, {});
        if (!mtp_) return;
        for (int i = 0; i < n; ++i) {
            std::vector<int> h = hist(es_.at((size_t) slots[i]));
            h.push_back(cur[i]);
            for (int j = 0; j < want[i]; ++j) {
                int t = predict(h);
                if (++drafted_ % miss_ == 0) t = (t + 1) % vocab_;
                out[(size_t) i].push_back(t);
                h.push_back(t);
            }
        }
    }
    void batch_verify(const int* slots, const int* rows, int n, const int* toks, int* next, bool) override {
        if (token_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_ms_));
        vtoks_.assign((size_t) nslot_, {});
        std::string lay;
        for (int i = 0, o = 0; i < n; ++i) {
            const int e = es_.at((size_t) slots[i]);
            if (e < 0) throw std::runtime_error("q4e-mock: a window for slot " + std::to_string(slots[i]) + ", which is in no engine slot");
            std::vector<int> h = hist(e);
            if ((int) h.size() + rows[i] > cap_[(size_t) e]) throw std::runtime_error("q4e-mock: a slot is full");
            vrows_[(size_t) e].clear();
            for (int r = 0; r < rows[i]; ++r, ++o) {
                h.push_back(toks[o]);
                vtoks_[(size_t) e].push_back(toks[o]);
                vrows_[(size_t) e].push_back(next[o] = predict(h));
            }
            lay += (lay.empty() ? "" : ",") + std::to_string(e) + ":" + std::to_string(rows[i]);
        }
        last_ = -1;
        log("{\"ev\":\"bwin\",\"lay\":\"" + lay + "\"}");
    }
    void batch_commit(const int* slots, int n, const int* keep) override {
        for (int i = 0; i < n; ++i) {
            const int e = es_.at((size_t) slots[i]);
            std::vector<int>& h = hist(e);
            h.insert(h.end(), vtoks_[(size_t) e].begin(), vtoks_[(size_t) e].begin() + keep[i] + 1);
        }
    }
    double batch_ms(int T, int n, bool) const override { return 8.0 + 2.0 * T + 0.5 * n; }

    std::string info() const override { return std::string("mock=1") + (pictures() ? " vis=1" : ""); }
    void set_pin_prefix(const int*, int n) override { log("{\"ev\":\"pin\",\"n\":" + std::to_string(n) + "}"); }
    // VIS with Q4E_MOCK_VIT=1: a prepared picture's rows, 8 floats each: its first pixel's red, then the row's number; Q4E_MOCK_VIT_MS a picture; at most
    // Q4E_MOCK_VIT_ROWS (1024)
    bool pictures() const override { return vision_ && env_int("Q4E_MOCK_VIT", 0) != 0; }
    void picture(const std::string& pixels, const std::string& rows, int& nx, int& ny) override {
        std::ifstream f(pixels, std::ios::binary);
        int32_t h[3] = {};
        unsigned char red = 0;
        if (!f.read((char*) h, sizeof h) || h[0] != 0x31424752 || !f.read((char*) &red, 1)) throw std::runtime_error(pixels + " is not a prepared picture");
        nx = h[1] / 2, ny = h[2] / 2;
        if (nx * ny > env_int("Q4E_MOCK_VIT_ROWS", 1024)) throw std::runtime_error("a picture of " + std::to_string(nx * ny) + " rows needs more memory than the reader lends");
        std::this_thread::sleep_for(std::chrono::milliseconds(env_int("Q4E_MOCK_VIT_MS", 0)));
        std::ofstream o(rows, std::ios::binary);
        const int32_t hd[5] = {0x31455653, nx * ny, nx, ny, 8};
        o.write((const char*) hd, sizeof hd);
        for (int i = 0; i < nx * ny; ++i) {
            const float v[8] = {(float) red, (float) i};
            o.write((const char*) v, sizeof v);
        }
        if (!o.flush()) throw std::runtime_error("cannot write " + rows);
        log("{\"ev\":\"picture\",\"nx\":" + std::to_string(nx) + ",\"ny\":" + std::to_string(ny) + ",\"held\":" + std::to_string(toks_.size()) + "}");
    }

private:
    std::vector<int>& hist(int e) { return e == 0 ? toks_ : sh_.at((size_t) e); }
    const std::vector<int>& hist(int e) const { return e == 0 ? toks_ : sh_.at((size_t) e); }
    int free_fit(int npos) const {
        int best = -1;
        for (int k = 1; k < nslot_; ++k)
            if (owner_[(size_t) k] < 0 && npos <= cap_[(size_t) k] && (best < 0 || cap_[(size_t) k] < cap_[(size_t) best])) best = k;
        return best;
    }
    void move(int from, int to) {
        hist(to) = hist(from);
        const int p = owner_[(size_t) from];
        owner_[(size_t) to] = p;
        if (p >= 0) es_[(size_t) p] = to;
        owner_[(size_t) from] = -1;
        if (from != 0) sh_[(size_t) from].clear();
        log("{\"ev\":\"move\",\"from\":" + std::to_string(from) + ",\"to\":" + std::to_string(to) + ",\"slot\":" + std::to_string(p) +
            ",\"n\":" + std::to_string(hist(to).size()) + "}");
    }
    const float* logits_of(int t) {
        for (int i : hot_) row_[(size_t) i] = 0.f;
        hot_ = {t, (t + 1) % vocab_, (t + 7) % vocab_};
        row_[(size_t) hot_[0]] = 10.f;
        row_[(size_t) hot_[1]] = 10.f - margin_;
        row_[(size_t) hot_[2]] = 9.5f - margin_;
        return row_.data();
    }
    struct Rule {
        std::vector<int> when, reply;
    };

    // the toy model: the next token after h
    int predict(const std::vector<int>& h) const {
        static const std::vector<int> fallback = [] {
            std::vector<int> v;
            for (int i = 0; i < 24; ++i) v.push_back(1000 + i);
            return v;
        }();
        const std::vector<int>* reply = &fallback;
        size_t from = 0;   // the reply starts after this position
        size_t best = 0;
        for (const Rule& r : rules_) {
            const size_t w = r.when.size();
            if (w == 0 || w > h.size()) continue;
            for (size_t end = h.size(); end >= w; --end)
                if (std::equal(r.when.begin(), r.when.end(), h.begin() + (long) (end - w))) {
                    if (end >= best) {
                        best = end;
                        reply = &r.reply;
                        from = end;
                    }
                    break;
                }
        }
        // the longest start of the reply that h already ends with, after the trigger
        const size_t most = std::min(reply->size(), h.size() - from);
        for (size_t k = most + 1; k-- > 0;)
            if (std::equal(reply->begin(), reply->begin() + (long) k, h.end() - (long) k))
                return k < reply->size() ? (*reply)[k] : eos_;
        return eos_;
    }

    void load_script() {
        if (script_path_.empty()) return;
        struct stat st {};
        if (stat(script_path_.c_str(), &st) != 0) throw std::runtime_error("q4e-mock: no script " + script_path_);
        if ((long long) st.st_mtime == script_mtime_ && (long long) st.st_size == script_size_) return;
        std::ifstream f(script_path_);
        std::vector<Rule> rules;
        Rule cur;
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("when ", 0) == 0) cur.when = csv_ints(line.substr(5));
            else if (line.rfind("reply ", 0) == 0) {
                cur.reply = csv_ints(line.substr(6));
                rules.push_back(cur);
                cur = Rule{};
            } else if (line.rfind("eos ", 0) == 0) eos_ = std::stoi(line.substr(4));
        }
        rules_ = std::move(rules);
        script_mtime_ = (long long) st.st_mtime;
        script_size_ = (long long) st.st_size;
        std::fprintf(stderr, "q4e-mock: script %s: %zu rules\n", script_path_.c_str(), rules_.size());
    }

    void log(const std::string& line) const {
        if (log_path_.empty()) return;
        if (std::FILE* f = std::fopen(log_path_.c_str(), "a")) {
            std::fprintf(f, "%s\n", line.c_str());
            std::fclose(f);
        }
    }

    const int ctx_, vocab_, window_, ckpt_, chunk_, chunk_ms_, token_ms_, miss_;
    const float margin_;
    const bool mtp_, vision_;
    int eos_ = 248046;
    long drafted_ = 0;
    std::string script_path_, log_path_;
    long long script_mtime_ = -1, script_size_ = -1;
    std::vector<Rule> rules_;
    std::vector<int> toks_, win_, rows_, hot_;
    std::vector<float> row_;
    // batch slots
    int nslot_ = 0, spare_ = 2048, last_ = 0, read_tok_ = -1;
    std::vector<int> cap_, owner_, es_;
    std::vector<std::vector<int>> sh_, vrows_, vtoks_;
};

}  // namespace

int main(int argc, char** argv) {
    int code = 2;
    try {
        if (!q4e::wants_serve(argc, argv)) throw std::runtime_error("q4e-mock runs as --serve (with Strata's engine arguments)");
        const q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
        Mock m(a);
        std::fprintf(stderr, "q4e-mock: context %d, window %d, lookup %d, MTP %d\n", m.max_context(), m.max_window(), a.lookup, a.spec);
        code = q4e::serve(m, a);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "q4e-mock: %s\n", ex.what());
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(code);   // the stdin reader may still wait for a line
}
