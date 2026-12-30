#include "session.hpp"
#include "env.hpp"
#include "stop_iso.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace fnx {

namespace {
constexpr int LOOKUP_N = 3;   // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3;   // the fewest lookup drafts a round offers (Session::lookup)
constexpr size_t PARK_MIN = 1024;   // a conversation shorter than this is read again rather than parked
constexpr size_t ROOT_MIN = 1024;   // a first message (system prompt and tools) this long is parked on its own
// ... when it is a system or developer message (the role token after <|im_start|>): what other conversations share. A
// first user message stays with its conversation (copying it on its own cost 2 s of a 114k read)
constexpr int ROLE_SYSTEM = 8678, ROLE_DEVELOPER = 33259;
// a parked first message carries checkpoints this far apart inside it: a prompt whose first message changes near its
// end (pi's system prompt ends with the AGENTS.md files) starts from the last one before the change
constexpr size_t ROOT_STEP = 4096;
// a live conversation cut back by at least this many tokens is parked first, however much the new prompt shares
constexpr size_t DROP_PARK_MIN = 2048;
constexpr size_t MAX_CKPTS = 6;     // checkpoints kept per conversation
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

double Dist::prob(int id) const {
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return p[i];
    return 0.0;
}

Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s) {
    const int k = (s.top_k <= 0 || s.top_k > (int) cand.size()) ? (int) cand.size() : s.top_k;
    int keep = k;
    const double mx = cand[0].first;
    if (s.top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) cand[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) cand[i].first - mx) / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = cand[0].first + std::log(s.min_p);
        for (int i = 1; i < keep; ++i)
            if (cand[i].first < thresh) {
                keep = i;
                break;
            }
    }
    Dist d;
    const double inv_t = 1.0 / s.temperature, smx = cand[0].first * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        d.ids.push_back(cand[i].second);
        d.p.push_back(std::exp(cand[i].first * inv_t - smx));
        sum += d.p.back();
    }
    for (double& v : d.p) v /= sum;
    return d;
}

int draw(const Dist& d, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.p[i];
        if (u < cum) return d.ids[i];
    }
    return d.ids.back();
}

namespace {
// each penalized token once with its count among the last n of seq
std::vector<std::pair<int, int>> window_counts(const std::vector<int>& seq, int n) {
    std::vector<std::pair<int, int>> out;
    const size_t start = seq.size() > (size_t) n ? seq.size() - n : 0;
    for (size_t i = start; i < seq.size(); ++i) {
        if (seq[i] >= Engine::IMAGE_TOK) continue;   // image cells are not vocabulary tokens
        auto it = std::find_if(out.begin(), out.end(), [&](const std::pair<int, int>& c) { return c.first == seq[i]; });
        if (it == out.end()) out.emplace_back(seq[i], 1);
        else ++it->second;
    }
    return out;
}
}  // namespace

Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s) {
    Engine::Penalties::Row r;
    r.repeat = s.pen_repeat;
    r.freq = s.pen_freq;
    r.present = s.pen_present;
    r.counts = window_counts(seq, s.pen_last_n);
    return r;
}

bool penalizes(const Sampling& s) {
    return s.temperature > 0.f && s.pen_last_n > 0 && (s.pen_repeat != 1.f || s.pen_freq != 0.f || s.pen_present != 0.f);
}

bool has_bias(const Sampling& s) {
    return s.bias && !s.bias->v.empty();
}

Engine::Penalties::Row sampler_row(const std::vector<int>& seq, const Sampling& s) {
    Engine::Penalties::Row r = penalizes(s) ? penalty_row(seq, s) : Engine::Penalties::Row{};
    r.bias = s.bias.get();
    return r;
}

std::shared_ptr<const Bias> make_bias(std::vector<std::pair<int, float>> v) {
    std::sort(v.begin(), v.end());
    uint64_t h = 1469598103934665603ull;   // FNV-1a over the (token, bias bits) pairs
    for (size_t i = 0; i < v.size(); ++i) {
        if (i && v[i].first == v[i - 1].first) throw std::runtime_error("logit_bias: token " + std::to_string(v[i].first) + " twice");
        uint32_t bits;
        std::memcpy(&bits, &v[i].second, 4);
        for (const uint32_t w : {(uint32_t) v[i].first, bits})
            for (int k = 0; k < 4; ++k) h = (h ^ ((w >> (8 * k)) & 255u)) * 1099511628211ull;
    }
    auto b = std::make_shared<Bias>();
    b->v = std::move(v);
    b->key = h ? h : 1;   // 0 is a card's empty slot
    return b;
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the other values are not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (!std::isfinite(s.pen_freq) || !std::isfinite(s.pen_present)) bad("penalty_freq and penalty_present must be finite");
    if (s.pen_last_n < 0) bad("penalty_last_n must be >= 0");
    if (penalizes(s) && s.pen_last_n > Engine::PEN_CAP) bad("penalty_last_n above " + std::to_string(Engine::PEN_CAP));
}

int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    return draw(make_dist(cand, s), unif(rng));
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), turn_(turn), lane_(lane), cache_(std::move(cache)) {
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("session: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("session: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    if (!cache_) throw std::runtime_error("session: no cache");
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, size_t cache_bytes, int lane)
    : Session(e, K, lookup_k, std::move(eos), turn, std::make_shared<ConvCache>(), lane) {
    cache_->budget = cache_bytes;
}

bool Session::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

void Session::read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int, int)>& progress, const ReadHints& hints) {
    if (prompt.empty()) throw std::runtime_error("session: an empty prompt");
    e_.use_lane(lane_);
    if ((int) prompt.size() + 1 > e_.max_ctx()) throw Refused("session: the prompt does not fit the context");
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) prompt.size();
    const size_t body = (size_t) n - 1;   // the tokens the engine is to hold before generate()
    const bool caching = cache_->budget > 0 && hints.cache;
    // how much of a conversation the prompt can start from: all of it when the prompt extends it, else its longest
    // checkpoint inside the shared prefix (ck: that checkpoint, -1 for all)
    auto usable = [&](const std::vector<int>& toks, const std::vector<State>& ckpts, int& ck) -> size_t {
        size_t c = 0;
        while (c < toks.size() && c < body && toks[c] == prompt[c]) ++c;
        ck = -1;
        if (c == toks.size()) return c;
        size_t best = 0;
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i]->tokens.size() <= c && ckpts[i]->tokens.size() >= best) {
                best = ckpts[i]->tokens.size();
                ck = (int) i;
            }
        return best;
    };
    const std::vector<int> hist = e_.history();
    int ck_live = -1;
    const size_t from_live = usable(hist, live_.ckpts, ck_live);
    int best_parked = -1, ck_parked = -1;
    size_t from_parked = 0;
    for (size_t i = 0; i < cache_->parked.size(); ++i) {
        int ck = -1;
        const size_t u = usable(cache_->parked[i].kv->tokens, cache_->parked[i].ckpts, ck);
        if (u > from_parked) {
            from_parked = u;
            best_parked = (int) i;
            ck_parked = ck;
        }
    }
    // the live sequence goes to host memory when the prompt leaves most of it (another conversation); held: the bytes of
    // a conversation taken out of the cache, which the room made for it still counts
    auto park_live = [&](size_t held) {
        if (caching) park_live_(held);
    };
    if (from_parked > from_live) {
        // out of the cache before the live sequence is parked: making room evicts by index, and could evict this one
        Conv c = std::move(cache_->parked[(size_t) best_parked]);
        cache_->parked.erase(cache_->parked.begin() + best_parked);
        size_t held = c.kv->total();
        for (const State& s : c.ckpts) held += s->total();
        park_live(held);
        const auto t_load = std::chrono::steady_clock::now();
        try {
            e_.load_state(*c.kv);
        } catch (const Refused&) {   // no pages for it: the lane holds what it held, and the conversation stays parked
            cache_->parked.push_back(std::move(c));
            throw;
        }
        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);
        c.kv.reset();
        live_ = std::move(c);
        std::fprintf(stderr, "conversation cache: restored %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", from_parked, ms_since(t_load),
                     cache_->parked.size(), bytes_held());
    } else if (from_live < hist.size()) {
        // the checkpoint held by its State: making room for the live sequence drops live checkpoints from the front
        const State ck = ck_live >= 0 ? live_.ckpts[(size_t) ck_live] : nullptr;
        if (from_live * 2 < hist.size() || hist.size() - from_live >= DROP_PARK_MIN) park_live(0);
        if (ck) {
            e_.load_state(*ck);
        } else {
            e_.reset();
            live_ = Conv{};
        }
    }
    // checkpoints past where the engine now is belong to the text it left
    e_.set_images(hints.images);
    const size_t at = (size_t) e_.pos();
    while (!live_.ckpts.empty() && live_.ckpts.back()->tokens.size() > at) live_.ckpts.pop_back();
    live_.used = ++cache_->clock;
    st.prompt_tokens = n;
    st.reused = (int) at;
    // the rest, with a checkpoint at the prompt's last message boundary and at keep=N; a prompt read from the start
    // also leaves its first message (the system prompt, with the tools) parked as a conversation of its own
    std::vector<size_t> cps;
    if (caching) {
        for (size_t i = body; i-- > at + 1;)
            if (prompt[i] == turn_) {
                cps.push_back(i);
                break;
            }
        if (hints.keep > (int) at && (size_t) hints.keep < body) cps.push_back((size_t) hints.keep);
    }
    size_t root = 0;
    if (caching && at == 0 && body > 1 && prompt[0] == turn_ && (prompt[1] == ROLE_SYSTEM || prompt[1] == ROLE_DEVELOPER))
        for (size_t i = 1; i < body; ++i)
            if (prompt[i] == turn_) {
                if (i >= ROOT_MIN) {
                    root = i;
                    cps.push_back(i);
                    for (size_t k = ROOT_STEP; k < root; k += ROOT_STEP) cps.push_back(k);
                }
                break;
            }
    // FNX_CKPT_EVERY=rows: one every so many rows of the read as well
    static const size_t every = (size_t) std::max(0LL, (long long) env_int("FNX_CKPT_EVERY", 0));
    if (caching && every)
        for (size_t k = (at / every + 1) * every; k < body; k += every) cps.push_back(k);
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
    cps.push_back(body);
    size_t pos = at;
    for (size_t end : cps) {
        if (end > pos) {
            std::vector<int> seg(prompt.begin() + pos, prompt.begin() + end);
            e_.on_prefill_chunk = [&, pos](int done) {
                if (progress) progress((int) pos + done, n, (int) at);
            };
            try {   // progress may end the read at a chunk boundary (by throwing): the engine holds what was read
                e_.prefill(seg, prompt[end]);
            } catch (...) {
                e_.on_prefill_chunk = nullptr;
                throw;
            }
            e_.on_prefill_chunk = nullptr;
            pos = end;
        }
        if (end == body) break;
        if (end == root) {
            bool have = false;
            for (const Conv& p : cache_->parked) have = have || (p.kv->tokens.size() == root && std::equal(p.kv->tokens.begin(), p.kv->tokens.end(), prompt.begin()));
            if (!have) {
                const auto t_root = std::chrono::steady_clock::now();
                Conv c;
                c.kv = e_.save_state(true);
                for (const State& s : live_.ckpts)   // the checkpoints inside it (every ROOT_STEP)
                    if (s->tokens.size() < root) c.ckpts.push_back(s);
                c.len = root;
                c.used = ++cache_->clock;
                cache_->parked.push_back(std::move(c));
                std::fprintf(stderr, "conversation cache: the first message (%zu tokens) parked on its own with %zu checkpoints inside, in %.0f ms\n",
                             root, cache_->parked.back().ckpts.size(), ms_since(t_root));
            }
        }
        checkpoint(live_);
    }
    live_.len = body;
    evict(0);
    prompt_ = prompt;
    st.prompt_ms = ms_since(t0);
}

void Session::checkpoint(Conv& c) {
    static const size_t keep = (size_t) std::max(1LL, (long long) env_int("FNX_CKPTS", (long long) MAX_CKPTS));
    c.ckpts.push_back(e_.save_state(false));
    while (c.ckpts.size() > keep) c.ckpts.erase(c.ckpts.begin());
}

size_t Session::bytes_held() const {
    size_t t = 0;
    for (const State& s : live_.ckpts) t += s->total();
    for (const Conv& c : cache_->parked) {
        t += c.kv->total();
        for (const State& s : c.ckpts) t += s->total();
    }
    return t;
}

// the live sequence to host memory, if it is long enough to be worth the copy
void Session::park_live_(size_t held) {
    const std::vector<int>& hist = e_.history();
    if (cache_->budget == 0 || hist.size() < PARK_MIN) return;
    for (const Conv& p : cache_->parked)   // already parked as it is (a conversation brought back and left unchanged)
        if (p.kv->tokens == hist) return;
    // room first, then the state: one larger than the budget, or than the RAM free now less FNX_PARK_RESERVE_MIB (default 3072), is read again later instead
    const size_t need = e_.state_bytes(true);
    const long reserve = env_int("FNX_PARK_RESERVE_MIB", 3072);
    if (need > cache_->budget) {
        std::fprintf(stderr, "conversation cache: %zu tokens (%zu MiB) are more than the budget (%zu MiB): not parked\n", hist.size(), need >> 20, cache_->budget >> 20);
        return;
    }
    evict(need + held);
    if ((long) (need >> 20) > e_.host_free_mib() - reserve) {
        std::fprintf(stderr, "conversation cache: %zu tokens (%zu MiB) with %ld MiB of RAM free: not parked\n", hist.size(), need >> 20, e_.host_free_mib());
        return;
    }
    Conv c;
    const auto t_park = std::chrono::steady_clock::now();
    c.kv = e_.save_state(true);
    c.ckpts = live_.ckpts;
    c.len = hist.size();
    c.used = live_.used;
    cache_->parked.push_back(std::move(c));
    std::fprintf(stderr, "conversation cache: parked %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", hist.size(), ms_since(t_park),
                 cache_->parked.size(), bytes_held());
}

void Session::park() {
    e_.use_lane(lane_);
    park_live_();
    e_.reset();
    live_ = Conv{};
    evict(0);
}

std::shared_ptr<Engine::SeqState> Session::unload() {
    e_.use_lane(lane_);
    std::shared_ptr<Engine::SeqState> s = e_.save_state(true);
    e_.reset();
    live_ = Conv{};
    return s;
}

void Session::reload(const Engine::SeqState& s) {
    e_.use_lane(lane_);
    if (e_.pos() != 0) throw std::runtime_error("session: reload onto a lane that holds a conversation");
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
}

// least recently used parked conversations out until the held states and `need` more fit the budget
void Session::evict(size_t need) {
    while (bytes_held() + need > cache_->budget && !cache_->parked.empty()) {
        size_t old = 0;
        for (size_t i = 1; i < cache_->parked.size(); ++i)
            if (cache_->parked[i].used < cache_->parked[old].used) old = i;
        std::fprintf(stderr, "conversation cache: evicted %zu tokens\n", cache_->parked[old].len);
        cache_->parked.erase(cache_->parked.begin() + old);
        ++cache_->evictions;
    }
    while (bytes_held() + need > cache_->budget && !live_.ckpts.empty()) live_.ckpts.erase(live_.ckpts.begin());
}

CacheStats Session::cache_stats() const {
    CacheStats s;
    s.checkpoints = (int) live_.ckpts.size();
    for (const Conv& c : cache_->parked) s.checkpoints += (int) c.ckpts.size();
    s.parked = (int) cache_->parked.size();
    s.bytes = bytes_held();
    s.evictions = cache_->evictions;
    return s;
}

// lookup_drafts with this session's LK, after the draft layer's d1
std::vector<int> Session::lookup(const std::vector<int>& ctx, int d1, int* match) const { return lookup_drafts(ctx, LK_, d1, match); }

// A window's cost grows with its rows (Q4: 8 rows ~20 ms, 16 ~34): in a run being copied (a code edit) the match is long
// and the drafts are kept, a short match (new code) is mostly a coincidence
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, int* match) {
    std::vector<int> r;
    if (match) *match = -1;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    for (size_t s = n0; s-- > 0;)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
                const int k = std::min(lk, std::max(LOOKUP_MIN, m));
                r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
                if (match) *match = (int) s;
            }
            break;
        }
    // an image cell is never a draft (nor anything after it)
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= Engine::IMAGE_TOK; }), r.end());
    return r;
}

Finish Session::generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                         GenStats& st) {
    if (prompt_.empty()) throw std::runtime_error("session: generate without a prompt read");
    e_.use_lane(lane_);
    if (max_new < 1) throw std::runtime_error("session: max_new must be at least 1");
    const bool sample = s.temperature > 0.f;
    int produced = 0;   // this call's tokens (st may carry an earlier call's)
    check_sampling(s);
    const bool penalize = penalizes(s);
    const bool biased = has_bias(s);   // logit_bias: every pick from top_tokens(), greedy too
    // When sampling, MTP drafts are drawn from the draft head's own distribution at s (FNX_DRAFT_SAMPLE=0: its argmax),
    // with s's penalties applied to its logits (FNX_DRAFT_PEN=0: without). Either way the output's distribution is the
    // model's: the verify accepts a draft with min(1, p / q) and otherwise draws from max(0, p - q)
    const bool pen_drafts = penalize && env_int("FNX_DRAFT_PEN", 1) != 0;
    const bool samp_drafts = sample && env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // The MTP chain's length follows acceptance: per chain position, how often a draft that got there stood (decayed,
    // so it follows the text), and each round the length 1..K with the most tokens expected per ms. A round costs about
    // ROUND_MS, a verify row DRAFT_ROW_MS more and a draft call after d1 DRAFT_CALL_MS (Q4, lab, 2026-10-25, prose with
    // K fixed at 1 / 2 / 3 / 4: 12.47 / 14.76 / 16.60 / 18.34 ms a round). FNX_DRAFT_ADAPT=0: always K
    const bool adapt = env_int("FNX_DRAFT_ADAPT", 1) != 0;
    const auto cost_env = [](const char* name, double dflt) {
        const char* v = std::getenv(name);
        return v ? std::atof(v) : dflt;
    };
    const double ROUND_MS = cost_env("FNX_ROUND_MS", 11.2), DRAFT_ROW_MS = cost_env("FNX_DRAFT_ROW_MS", 1.3), DRAFT_CALL_MS = cost_env("FNX_DRAFT_CALL_MS", 0.65);
    constexpr double DECAY = 0.97;
    std::vector<double> tried(MAXT, 1.0), stood(MAXT, 0.7);   // a prior of 70% at every position
    // a round's measured cost by its drafts, decayed as the acceptance is: a window's time follows the expert misses and the context, the constants only start it
    // (FNX_DRAFT_COST_LIVE=0: the constants alone)
    const bool cost_live = env_int("FNX_DRAFT_COST_LIVE", 1) != 0;
    std::vector<double> cost_sum((size_t) MAXT + 1, 0.0), cost_n((size_t) MAXT + 1, 0.0);
    double chain_draft_ms = 0.0;
    const auto round_cost = [&](int k) {
        if (cost_live)
            for (int j = k; j >= 1; --j)
                if (cost_n[(size_t) j] >= 3.0) return cost_sum[(size_t) j] / cost_n[(size_t) j] + (k - j) * (DRAFT_ROW_MS + DRAFT_CALL_MS);
        return ROUND_MS + k * DRAFT_ROW_MS + std::max(0, k - 1) * DRAFT_CALL_MS;
    };
    auto chain_len = [&]() {
        int best = K_;
        double best_rate = -1.0, expect = 1.0, reach = 1.0;
        for (int k = 1; k <= K_; ++k) {   // at least d1: its acceptance stays measured (it pays above ~8% anyway)
            reach *= stood[(size_t) k - 1] / tried[(size_t) k - 1], expect += reach;
            const double rate = expect / round_cost(k);
            if (rate > best_rate) best_rate = rate, best = k;
        }
        return best;
    };
    std::mt19937_64 rng(s.seed ? *s.seed : std::random_device{}());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = &st;
    std::vector<int> ctx(prompt_);   // every token so far, the next window's first row last
    int x = prompt_.back();
    std::vector<int> drafts;
    std::vector<Dist> qs;   // per draft, the distribution it was drawn from; empty: a fixed draft (lookup, argmax)
    bool mtp_round = false;   // the drafts are an MTP chain (its acceptance feeds chain_len)
    int mtp_chains = 0;
    const double min_p = cost_env("FNX_DRAFT_MIN_P", 0.0);
    double last_p = 1.0;   // how sure the draft layer was of the last draft (FNX_DRAFT_MIN_P)
    // FNX_DRAFT_TRACE=<file> (measuring, off by default; appends): per MTP round one line for a learned stop rule's fit
    // (strata tools/spec_stop_iso_fit.py): "req temp n acc q.. p1.. a.. M rows verify_ms draft_ms p1raw.." with, per draft,
    // the drawn token's q, the top probability of the distribution it was drawn from (p1), the target's acceptance of it given
    // the drafts before it (a: min(1, p/q) when sampling, 1/0 against the row's argmax at temperature 0, for every verified
    // row) and the draft layer's own top probability at temperature 1 (p1raw); per lookup round "#L req temp rows acc
    // verify_ms draft_ms"; per request "#R req temp top_p top_k presence". The candidates are fetched for every draft then.
    static std::FILE* const tr_file = [] {
        const char* f = std::getenv("FNX_DRAFT_TRACE");
        return f != nullptr && f[0] != '\0' ? std::fopen(f, "a") : nullptr;
    }();
    static long tr_req_n = 0;
    // FNX_DRAFT_STOP_ISO=<tables file> (off by default; src/stop_iso.hpp, Keoian's LLAMA_SPEC_STOP_ISO): an MTP chain keeps
    // draft d while prod_{i<d} iso_q(q_i) * iso_p1(p1_d) >= theta, the maps fit offline on an FNX_DRAFT_TRACE trace
    // (tune/stop_iso_fit.py) for this model, draft layer and sampling; it replaces chain_len() and FNX_DRAFT_MIN_P for
    // the requests whose sampling (temperature; top-p, top-k, presence where a set names them) a set of the file covers.
    // The decision about draft d reads the top probability of step d's distribution and the drafts before d, never d
    // itself, so the output keeps the model's distribution.
    // FNX_DRAFT_STOP_ISO_THETA=<theta>: every set's threshold (sweeps).
    static const stop_iso::Rule iso_rule = stop_iso::from_env("FNX_DRAFT_STOP_ISO", "session");
    const stop_iso::Set* const iso_set = iso_rule.pick(s.temperature, s.top_p, (float) s.top_k, s.pen_present);
    double dp_p1 = 0.0, dp_q = 0.0;   // the last draft's step: the top probability of its distribution, the drawn token's q
    const long tr_req = tr_file ? ++tr_req_n : 0;
    std::vector<double> tr_q, tr_p1, tr_raw;   // this round's drafts (d1 first)
    if (tr_file) std::fprintf(tr_file, "#R\t%ld\t%g\t%g\t%d\t%g\n", tr_req, (double) s.temperature, (double) s.top_p, (int) s.top_k,
                              (double) s.pen_present);
    // one draft from the draft layer for the token after pen_seq (the penalty window before it)
    auto draft_one = [&](int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0, const std::vector<int>& pen_seq,
                         Dist& q) {
        Engine::Penalties::Row pen;
        if (pen_drafts) pen = penalty_row(pen_seq, s);
        int d = e_.draft(T, from_main, src_row, toks, pos0, pen_drafts ? &pen : nullptr,
                         samp_drafts || min_p > 0.0 || tr_file != nullptr || iso_set != nullptr);
        if (min_p > 0.0 && !e_.last_draft_cands.empty()) {
            double sum = 0.0;
            for (const auto& c : e_.last_draft_cands) sum += std::exp((double) c.first - (double) e_.last_draft_cands[0].first);
            last_p = 1.0 / sum;
        }
        double tr_rawp = 0.0;
        if ((tr_file || iso_set) && !e_.last_draft_cands.empty()) {
            double sum = 0.0;
            for (const auto& c : e_.last_draft_cands) sum += std::exp((double) c.first - (double) e_.last_draft_cands[0].first);
            tr_rawp = 1.0 / sum;
        }
        st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
        chain_draft_ms += e_.last_draft_ms;
        q = Dist{};
        if (samp_drafts) {
            q = make_dist(e_.last_draft_cands, s);
            d = draw(q, unif(rng));
        }
        if (tr_file || iso_set) {
            double top = tr_rawp;
            if (samp_drafts) {
                top = 0.0;
                for (const double v : q.p) top = std::max(top, v);
            }
            dp_p1 = top;
            dp_q = samp_drafts ? q.prob(d) : tr_rawp;
        }
        if (tr_file) {
            tr_q.push_back(dp_q);
            tr_p1.push_back(dp_p1);
            tr_raw.push_back(tr_rawp);
        }
        return d;
    };
    // FNX_DFLASH2 (Qwen4-35B-A3B, src/dflash2.hpp): a DFlash 2 block drafts up to 7 tokens at once where an MTP chain would run (no
    // lookup run). FNX_DFLASH2_MODE:
    //   1 (the default) the block when
    //     - the draft layer's own first draft has a share of at least FNX_DFLASH2_P1 (0.95) among its candidates: the text ahead is
    //       one it can tell, and only there do a block's drafts stand (an ungated block: 3.7 of 7 after a share of 0.99, 0.7 under
    //       0.5, w50);
    //     - the request's recent blocks kept at least FNX_DFLASH2_KEEP (2) drafts on average (decayed 0.8 a block; the first two
    //       blocks are free, and every FNX_DFLASH2_TRIAL-th (8th) such round tries one again): prose, where a block keeps one or
    //       two, goes back to the chain;
    //     - less than FNX_DFLASH2_COPY (0.5) of the request's recent tokens (decayed 0.9 a round) came from lookup runs: an edit's
    //       copy goes on after a changed place, and the chain hands it back to the lookup at 4 ms a token where a block would
    //       draft it itself at 6.
    //     Otherwise the chain as before. The block's first draft is the surer of the two (FNX_DFLASH2_D1=0: the block's own);
    //   2 the block always (the draft layer's first call kept); 3 the block in the draft layer's place (no call of it while the block
    //     can run); 0 never.
    // A block's draft j stands while the top share of its candidates is at least FNX_DFLASH2_QMIN (0.6) and the product of the
    // shares so far at least FNX_DFLASH2_PMIN (0.55): the row's distribution decides, never the token drawn from it, so the output
    // keeps the model's distribution. The settings are engine-q35/d2_policy.py's on a log of every position of 24 answers (w59): the rules
    // replayed over the text with the measured costs of a window, a block and a draft-layer call.
#if FNX_Q35
    static const int d2_mode = (int) env_int("FNX_DFLASH2_MODE", 1);
    static const int d2_k = std::max(1, std::min(7, (int) env_int("FNX_DFLASH2_K", 7)));
    static const double d2_qmin = cost_env("FNX_DFLASH2_QMIN", 0.6), d2_pmin = cost_env("FNX_DFLASH2_PMIN", 0.55);
    static const bool d2_stats = env_int("FNX_DFLASH2_STATS", 0) != 0;
    static const double d2_p1 = cost_env("FNX_DFLASH2_P1", 0.95), d2_keep = cost_env("FNX_DFLASH2_KEEP", 2.0), d2_copy = cost_env("FNX_DFLASH2_COPY", 0.5);
    static const int d2_trial = std::max(1, (int) env_int("FNX_DFLASH2_TRIAL", 8));
    static const bool d2_first = env_int("FNX_DFLASH2_D1", 1) != 0;
    // FNX_DFLASH2_TRACE=<file> (measuring; appends): per block round "nd acc verify_ms draft_ms mtp_ok mtp_p1 share.." with the drafts
    // offered and stood, whether the draft layer's own first draft was the model's token (-1: it did not run) and its top share,
    // and each offered draft's top share among its candidates
    static std::FILE* const d2_tr = [] {
        const char* f = std::getenv("FNX_DFLASH2_TRACE");
        return f != nullptr && f[0] != '\0' ? std::fopen(f, "a") : nullptr;
    }();
#endif
#if FNX_Q35
    // FNX_DFLASH2_LOG=<file> (measuring; appends; slow: no draft is used, so every position is a round): per request "#P" and its
    // prompt's tokens, then per position "pos anchor | m tok:share .. | a tok:share .. | b tok:share .." with the draft layer's
    // chain of K drafts, the block's 7 drafts by its own walk, and its walk from the draft layer's first draft; a draft's share is
    // its top share among its candidates. The next line's anchor is the token the model wrote. For fitting when which draft pays
    // (engine-q35/d2_policy.py), on text that does not depend on the drafts
    static std::FILE* const d2_log = [] {
        const char* f = std::getenv("FNX_DFLASH2_LOG");
        return f != nullptr && f[0] != '\0' ? std::fopen(f, "a") : nullptr;
    }();
    if (d2_log) {
        std::fprintf(d2_log, "#P");
        for (const int t : prompt_) std::fprintf(d2_log, " %d", t);
        std::fprintf(d2_log, "\n");
    }
#endif
    std::vector<double> d2_shares;   // this round's block drafts' shares
    int mtp_d1 = -1;                 // the draft layer's first draft of this round (-1: it did not run)
    double mtp_p1 = 0.0;
    int round_arm = -1;   // this window's drafts: 0 an MTP chain, 1 a DFlash 2 block, 2 a lookup run, -1 none
    long tot_n[3] = {0, 0, 0}, tot_tok[3] = {0, 0, 0}, tot_off[3] = {0, 0, 0};   // FNX_DFLASH2_STATS: rounds, tokens, drafts by source
    double tot_ms[3] = {0.0, 0.0, 0.0};
    long pos_tried[2][MAXT] = {}, pos_stood[2][MAXT] = {};   // per source and draft position: reached (every draft before it stood), stood
    double keep_ema = 0.0;           // the drafts the request's recent blocks kept (decayed)
    long keep_n = 0, sure_n = 0;     // its blocks so far; its rounds that could have had one
    double lk_tok = 0.0, all_tok = 0.0;   // the request's recent tokens from lookup runs, and all of them (decayed)
    Finish fin = Finish::length;
    for (;;) {
        if (stop && stop->load()) {
            fin = Finish::cancel;
            break;
        }
        // drafts that would run past the context are cut; a window must fit at least its first row
        const int room = e_.max_ctx() - e_.pos() - 1;
        if (room < 0) break;
        if ((int) drafts.size() > room) drafts.resize(room), qs.resize(room);
        std::vector<int> rows{x};
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const int p = e_.pos();
        const auto tv = std::chrono::steady_clock::now();
        std::vector<int> o = e_.verify(rows);
        if (produced == 0) {   // FNX_DUMP_FIRST_LOGITS=PATH (diagnostics): the full-vocabulary logits of each request's first token to PATH.<n> (float32)
            static const char* dump = std::getenv("FNX_DUMP_FIRST_LOGITS");
            static int dump_n = 0;
            if (dump) {
                const std::vector<float> row = e_.last_logits(1);
                const std::string path = std::string(dump) + "." + std::to_string(dump_n++);
                std::FILE* f = std::fopen(path.c_str(), "wb");
                if (!f || std::fwrite(row.data(), 4, row.size(), f) != row.size()) std::fprintf(stderr, "session: FNX_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                if (f) std::fclose(f);
            }
        }
        if (mtp_round && !drafts.empty() && drafts.size() <= (size_t) MAXT) {
            const size_t kd = drafts.size();
            cost_sum[kd] = cost_sum[kd] * DECAY + ms_since(tv) + chain_draft_ms;
            cost_n[kd] = cost_n[kd] * DECAY + 1.0;
        }
        const double tr_vms = ms_since(tv), tr_dms = chain_draft_ms;
        chain_draft_ms = 0.0;
        st.verify_ms += ms_since(tv);
        st.verify_gpu_ms += e_.last_gpu_ms;
        st.launch_ms += e_.last_launch_ms;
        st.embed_ms += e_.last_embed_ms;
        int n = 1;
        std::vector<double> tr_a;
        if (!sample) {
            if (biased) {   // the greedy pick after the list: each row's best biased logit (verify()'s argmax is without it)
                Engine::Penalties pen;
                for (size_t j = 0; j < rows.size(); ++j) pen.rows.push_back(sampler_row({}, s));
                const auto cand = e_.top_tokens((int) rows.size(), pen);
                for (size_t j = 0; j < rows.size(); ++j) o[j] = cand[j][0].second;
            }
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
            if (tr_file)
                for (size_t j = 0; j + 1 < rows.size(); ++j) tr_a.push_back(rows[j + 1] == o[j] ? 1.0 : 0.0);
        } else {
            // speculative sampling: draft rows[j + 1], drawn from q_j (a fixed draft: q_j is all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized, and the window
            // ends there. All standing: one more from the last row
            const int T = (int) rows.size();
            Engine::Penalties pen;
            if (penalize || biased) {
                std::vector<int> seq(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
                for (int j = 0; j < T; ++j) {
                    if (j > 0) seq.push_back(rows[j]);
                    pen.rows.push_back(sampler_row(seq, s));
                }
            }
            const auto cand = e_.top_tokens(T, pen);
            if (tr_file)
                for (int j = 0; j + 1 < T; ++j) {
                    const Dist pj = make_dist(cand[(size_t) j], s);
                    const int dr = rows[(size_t) j + 1];
                    const Dist& qj = qs[(size_t) j];
                    const double pd = pj.prob(dr), qd = qj.ids.empty() ? 1.0 : qj.prob(dr);
                    tr_a.push_back(qd > 0.0 ? std::min(1.0, pd / qd) : 0.0);
                }
            for (n = 0; n < T; ++n) {
                Dist d = make_dist(cand[n], s);
                if (n + 1 < T) {
                    const int dr = rows[n + 1];
                    const Dist& q = qs[(size_t) n];
                    const bool fixed = q.ids.empty();
                    if (unif(rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        o[n] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t i = 0; i < d.ids.size(); ++i) {
                        const double qi = fixed ? (d.ids[i] == dr ? 1.0 : 0.0) : q.prob(d.ids[i]);
                        d.p[i] = std::max(0.0, d.p[i] - qi);
                        rest += d.p[i];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                o[n] = draw(d, unif(rng));
                ++n;
                break;
            }
        }
        if (mtp_round) {   // chain position j was reached if every draft before it stood
            const int acc = n - 1;
            for (int j = 0; j < (int) drafts.size() && j <= acc; ++j) {
                tried[(size_t) j] = tried[(size_t) j] * DECAY + 1.0;
                stood[(size_t) j] = stood[(size_t) j] * DECAY + (j < acc ? 1.0 : 0.0);
            }
        }
        if (tr_file && !drafts.empty()) {
            const int nd = (int) drafts.size(), acc = n - 1;
            if (mtp_round && (int) tr_q.size() == nd && (int) tr_a.size() == nd) {
                std::string ln = std::to_string(tr_req) + "\t" + std::to_string((double) s.temperature) + "\t" + std::to_string(nd) + "\t" +
                                 std::to_string(acc);
                char b[32];
                for (const std::vector<double>* v : {&tr_q, &tr_p1, &tr_a}) {
                    ln += "\t";
                    for (int j = 0; j < nd; ++j) { std::snprintf(b, sizeof b, j ? ",%.5g" : "%.5g", (*v)[(size_t) j]); ln += b; }
                }
                std::snprintf(b, sizeof b, "\tM\t%d\t%.3f\t%.3f\t", nd + 1, tr_vms, tr_dms);
                ln += b;
                for (int j = 0; j < nd; ++j) { std::snprintf(b, sizeof b, j ? ",%.5g" : "%.5g", tr_raw[(size_t) j]); ln += b; }
                std::fprintf(tr_file, "%s\n", ln.c_str());
            } else {
                std::fprintf(tr_file, "#L\t%ld\t%g\t%d\t%d\t%.3f\t%.3f\n", tr_req, (double) s.temperature, nd + 1, acc, tr_vms, tr_dms);
            }
        } else if (tr_file) {
            std::fprintf(tr_file, "#L\t%ld\t%g\t1\t0\t%.3f\t%.3f\n", tr_req, (double) s.temperature, tr_vms, tr_dms);
        }
        // emit the accepted drafts' successors in order until a stop: the window keeps the rows before the last emitted
        int used = 0;
        bool done = false;
        for (int j = 0; j < n && !done; ++j) {
            emit(o[j]);
            ++used;
            ++st.generated;
            ++produced;
            if (is_eos(o[j])) {
                fin = Finish::stop;
                done = true;
            } else if (produced >= max_new) {
                fin = Finish::length;
                done = true;
            }
        }
        lk_tok = lk_tok * 0.9 + (round_arm == 2 ? used : 0), all_tok = all_tok * 0.9 + used;
        if (round_arm >= 0) {   // FNX_DFLASH2_STATS: the round's tokens and time by its drafts' source
            ++tot_n[round_arm], tot_tok[round_arm] += used, tot_off[round_arm] += (long) drafts.size(), tot_ms[round_arm] += tr_vms + tr_dms;
            for (int j = 0; round_arm < 2 && j < (int) drafts.size() && j < n && j < MAXT; ++j) ++pos_tried[round_arm][j], pos_stood[round_arm][j] += j < n - 1 ? 1 : 0;
#if FNX_Q35
            if (d2_tr && round_arm == 1) {
                std::fprintf(d2_tr, "%d\t%d\t%.3f\t%.3f\t%d\t%.4f", (int) drafts.size(), n - 1, tr_vms, tr_dms, mtp_d1 < 0 ? -1 : (mtp_d1 == o[0] ? 1 : 0), mtp_p1);
                for (const double v : d2_shares) std::fprintf(d2_tr, "\t%.4f", v);
                std::fprintf(d2_tr, "\n");
            }
#endif
        }
        round_arm = -1;
        const auto tc = std::chrono::steady_clock::now();
        e_.commit(used);
        st.commit_ms += ms_since(tc);
        ++st.rounds;
        st.drafts_offered += (long) drafts.size();
        st.drafts_accepted += used - 1;
        ctx.insert(ctx.end(), o.begin(), o.begin() + used);
        x = o[used - 1];
        if (done) break;
        // the draft layer reads the kept rows either way (its cells stay current for later turns)
        std::vector<int> pen_seq;   // the penalty window before the next token: the context's last pen_last_n
        if (pen_drafts) pen_seq.assign(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
        Dist q1;
        tr_q.clear(), tr_p1.clear(), tr_raw.clear();
        int d1 = -1;
        bool d2_have = false;   // FNX_DFLASH2_MODE 3: this round's block ran instead of the draft layer's call, d1 is its first draft
        std::vector<std::pair<float, int>> d2_c0;
#if FNX_Q35
        if (d2_mode >= 3 && speculate && e_.d2_ready() && e_.d2_block(x)) {
            st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
            chain_draft_ms += e_.last_draft_ms;
            d2_c0 = e_.d2_row(0, x);
            if (!d2_c0.empty()) {
                d2_have = true;
                d1 = d2_c0[0].second;
                if (samp_drafts) {
                    q1 = make_dist(d2_c0, s);
                    d1 = draw(q1, unif(rng));
                }
            }
        }
#endif
#if FNX_Q35
        if (d2_log && speculate) {   // the two drafters' proposals for this position, none of them used
            const auto share_of = [](const std::vector<std::pair<float, int>>& cand) {
                double sum = 0.0;
                for (const auto& c : cand) sum += std::exp((double) c.first - (double) cand[0].first);
                return cand.empty() ? 0.0 : 1.0 / sum;
            };
            std::fprintf(d2_log, "%d %d | m", p + used, x);
            int m1 = e_.draft(used, true, 0, std::vector<int>(o.begin(), o.begin() + used), p, nullptr, true);
            std::fprintf(d2_log, " %d:%.4f", m1, share_of(e_.last_draft_cands));
            int prev = m1;
            for (int j = 1; j < K_; ++j) {
                prev = e_.draft(1, false, j == 1 ? used - 1 : 0, {prev}, p + used - 1 + j, nullptr, true);
                std::fprintf(d2_log, " %d:%.4f", prev, share_of(e_.last_draft_cands));
            }
            if (e_.d2_ready() && e_.d2_block(x)) {
                for (int v = 0; v < 2; ++v) {
                    std::fprintf(d2_log, v ? " | b" : " | a");
                    prev = x;
                    for (int j = 0; j < 7; ++j) {
                        const std::vector<std::pair<float, int>> cand = e_.d2_row(j, prev);
                        if (cand.empty()) break;
                        prev = v == 1 && j == 0 ? m1 : cand[0].second;
                        std::fprintf(d2_log, " %d:%.4f", prev, share_of(cand));
                    }
                }
            }
            std::fprintf(d2_log, "\n");
            drafts.clear(), qs.clear();
            mtp_round = false;
            continue;
        }
#endif
        mtp_d1 = -1, mtp_p1 = 0.0;
        if (!d2_have) {
            d1 = draft_one(used, true, 0, std::vector<int>(o.begin(), o.begin() + used), p, pen_seq, q1);
            mtp_d1 = d1;
            if (!e_.last_draft_cands.empty()) {
                double sum = 0.0;
                for (const auto& c : e_.last_draft_cands) sum += std::exp((double) c.first - (double) e_.last_draft_cands[0].first);
                mtp_p1 = 1.0 / sum;
            }
        }
        const double d1_p1 = dp_p1, d1_q = dp_q;
        mtp_round = false;
        if (!speculate) {
            drafts.clear(), qs.clear();
            continue;
        }
        int match = -1;
        drafts = lookup(ctx, d1, &match);
        qs.assign(drafts.size(), Dist{});
        if (!drafts.empty()) {   // the tokens after d1 follow from it and the context: fixed
            ++st.lookup_rounds;
            // memo_patch.py: the window's row 0 is x = ctx.back(), the run's third token (position match + 2), its drafts the ones after
            if (match >= 0) e_.memo_src(match + LOOKUP_N - 1);
            qs[0] = std::move(q1);
            round_arm = 2;
            continue;
        }
#if FNX_Q35
        if (d2_mode > 0 && (d2_have || e_.d2_ready())) {
            bool use = d2_mode >= 2;
            if (d2_mode == 1 && mtp_p1 >= d2_p1 && !(all_tok > 0.0 && lk_tok / all_tok >= d2_copy)) {
                ++sure_n;
                use = keep_n < 2 || keep_ema >= d2_keep || sure_n % d2_trial == 0;
            }
            const bool ran_here = use && !d2_have && e_.d2_block(x);
            if (ran_here) {
                st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
                chain_draft_ms += e_.last_draft_ms;
                d2_c0 = e_.d2_row(0, x);
                d2_have = true;
            }
            if (use && d2_have) {
                drafts.clear(), qs.clear(), d2_shares.clear();
                int prev = x;
                double prod = 1.0;
                for (int j = 0; j < d2_k; ++j) {
                    const std::vector<std::pair<float, int>> cand = j == 0 ? d2_c0 : e_.d2_row(j, prev);
                    if (cand.empty()) break;
                    double sum = 0.0;
                    for (const auto& c : cand) sum += std::exp((double) c.first - (double) cand[0].first);
                    double share = 1.0 / sum;
                    int d = cand[0].second;
                    Dist q;
                    if (j == 0 && !ran_here) {   // mode 3: d1 is this row's, drawn above
                        d = d1, q = q1;
                    } else if (j == 0 && mtp_d1 >= 0 && d2_first && mtp_p1 >= share) {   // the draft layer's first draft is the surer one
                        d = d1, q = q1, share = mtp_p1;
                    } else if (samp_drafts) {
                        q = make_dist(cand, s);
                        d = draw(q, unif(rng));
                    }
                    prod *= share;
                    if (share < d2_qmin || prod < d2_pmin) break;   // the row's distribution decides, never the token drawn from it
                    drafts.push_back(d);
                    qs.push_back(std::move(q));
                    d2_shares.push_back(share);
                    prev = d;
                }
                keep_ema = keep_n == 0 ? (double) drafts.size() : keep_ema * 0.8 + 0.2 * (double) drafts.size();
                ++keep_n;
                if (drafts.empty() && mtp_d1 >= 0) drafts = {d1}, qs.assign(1, q1), d2_shares = {mtp_p1};   // not even one: the draft layer's (drawn from q1)
                round_arm = 1;
                if (tr_file) tr_q.clear(), tr_p1.clear(), tr_raw.clear();
                continue;
            }
        }
#endif
        // the MTP chain: each draft from the draft layer's own row for the one before
        // every 4th chain one draft longer, so the position past the chosen length stays measured (the full K every 4th
        // chain cost prose ~0.9 ms a round)
        mtp_round = true;
        round_arm = 0;
        if (iso_set != nullptr) {   // FNX_DRAFT_STOP_ISO: up to K drafts while the estimated survival holds
            stop_iso::Chain chain(iso_set);
            drafts.clear(), qs.clear();
            if (!chain.keep((float) d1_p1)) {   // not even d1: a window of the one row
                if (tr_file) tr_q.clear(), tr_p1.clear(), tr_raw.clear();
                continue;
            }
            chain.drew((float) d1_q);
            drafts = {d1}, qs = {std::move(q1)};
            for (int j = 1; j < K_; ++j) {
                if (pen_drafts) pen_seq.push_back(drafts.back());
                Dist q;
                const int d = draft_one(1, false, j == 1 ? used - 1 : 0, {drafts.back()}, p + used - 1 + j, pen_seq, q);
                if (!chain.keep((float) dp_p1)) {   // step j's distribution decides; its token is not looked at
                    if (tr_file) tr_q.pop_back(), tr_p1.pop_back(), tr_raw.pop_back();
                    break;
                }
                chain.drew((float) dp_q);
                drafts.push_back(d);
                qs.push_back(std::move(q));
            }
            continue;
        }
        const int k = !adapt ? K_ : std::min(K_, chain_len() + (++mtp_chains % 4 ? 0 : 1));   // every 16th: code stuck at ~3
        drafts = {d1}, qs = {std::move(q1)};
        for (int j = 1; j < k; ++j) {
            if (min_p > 0.0 && last_p < min_p) break;
            if (pen_drafts) pen_seq.push_back(drafts.back());
            Dist q;
            drafts.push_back(draft_one(1, false, j == 1 ? used - 1 : 0, {drafts.back()}, p + used - 1 + j, pen_seq, q));
            qs.push_back(std::move(q));
        }
    }
    if (tr_file) std::fflush(tr_file);
#if FNX_Q35
    if (d2_tr) std::fprintf(d2_tr, "#\n"), std::fflush(d2_tr);   // a request's end
    if (d2_log) std::fprintf(d2_log, "#E %d\n", x), std::fflush(d2_log);   // and its last token
    if (d2_stats && tot_n[0] + tot_n[1] + tot_n[2] > 0) {
        std::fprintf(stderr, "session: drafts by source:");
        for (int a = 0; a < 3; ++a)
            if (tot_n[a] > 0)
                std::fprintf(stderr, " %s %ld rounds, %.2f tokens a round, %.2f of %.2f drafts stood, %.2f ms a round (%.1f tok/s);", a == 0 ? "mtp" : a == 1 ? "dflash2" : "lookup",
                             tot_n[a], (double) tot_tok[a] / (double) tot_n[a], (double) (tot_tok[a] - tot_n[a]) / (double) tot_n[a],
                             (double) tot_off[a] / (double) tot_n[a], tot_ms[a] / (double) tot_n[a], 1000.0 * (double) tot_tok[a] / tot_ms[a]);
        for (int a = 0; a < 2; ++a) {
            if (tot_n[a] == 0) continue;
            std::fprintf(stderr, " %s by position:", a ? "dflash2" : "mtp");
            for (int j = 0; j < MAXT && pos_tried[a][j] > 0; ++j) std::fprintf(stderr, " %ld/%ld", pos_stood[a][j], pos_tried[a][j]);
            std::fprintf(stderr, ";");
        }
        std::fprintf(stderr, " %s\n", e_.d2_stats().c_str());
    }
#endif
    prompt_.clear();
    timing_ = nullptr;
    st.decode_ms = ms_since(t0);
    e_.noc_report();   // memo_patch.py
    return fin;
}

}  // namespace fnx
