// hy41.cu (24 Dec 2026): engine-hy41, our own engine for Tencent's Hy4.1 flash (the official INT4 weights) on two Tesla P100. Built on what
// engine-m5n (Mistral 5 Nano) and engine-ds4 (DeepSeek V4) taught us: every layer runs on both cards, a card computes half of the heads, half of
// every feed-forward's hidden units and half of the output vocabulary; partial sums meet twice a layer by stores straight into the other card's
// memory. The experts (71 GiB) live in page-locked RAM, a card's half of each on that card's own processor's memory. A card keeps the ones in use
// in VRAM and looks its picks up by itself, so a window's launches all go ahead; the processor computes the missing ones meanwhile.
//   hy41 --model DIR --engram TABLE.gguf --tokens T.bin [--layers N] [--n COUNT] [--win T] [--ref DIR] [--gen N] [--ctx C] [--slots S] [--virtual]
#include "gguf_min.hpp"
#include "hy41_cpu.hpp"
#include "hy41_engram.h"
#include "hy41_draft.cuh"
#include "hy41_step.cuh"
#include "hy41_mh.cuh"
#include "hy41_pf8.cuh"
#include "hy41_sel.cuh"
#include "hy41_av.cuh"
#include "hy41_band.cuh"
#include "hy41_learn.cuh"
#if !HY41_P5000
#include "hy41_chain_run.cuh"
#endif
#include "hy41_power.hpp"
#include "q4e_serve.hpp"
#include "st_model.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Page-locked RAM comes and goes in blocks with pauses, on every way out (ds4.cu: one call for tens of GB keeps the driver to itself for seconds)
static void (*g_release)() = nullptr;
static void quit_with(int rc) {
    static std::atomic<bool> once{false};
    if (once.exchange(true)) for (;;) pause();
    std::thread([rc] { std::this_thread::sleep_for(std::chrono::seconds(60)), std::_Exit(rc); }).detach();
    hy41::ReadPower::get().end();
    if (g_release) g_release();
    std::fflush(stdout), std::fflush(stderr);
    std::_Exit(rc);
}
static inline void ck_(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hy41: CUDA %s at %s:%d: %s\n", cudaGetErrorString(e), file, line, what);
    quit_with(2);
}
#define CK(x) ck_((x), #x, __FILE__, __LINE__)

namespace hy41 {
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#ifdef HY41_STAMPS   // (tests: the host's own times, hy41_stamp.cuh)
struct HostStamps { std::vector<std::pair<int64_t, std::pair<int, int>>> v; void add(int id, int x) { if (v.size() < v.capacity()) v.push_back({(int64_t) (now_s() * 1e9), {id, x}}); } HostStamps() { v.reserve(1 << 20); } };
#define HSTAMP(C, id, x) (C).hs_log.add(id, x)
#else
#define HSTAMP(C, id, x) ((void) 0)
#endif
static int env_i(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }
static std::vector<int> my_cpus() {   // the cores this thread may run on
    std::vector<int> v;
    cpu_set_t s;
    if (!sched_getaffinity(0, sizeof s, &s)) for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &s)) v.push_back(i);
    return v;
}
static void par_for(int n, int nt, const std::function<void(int)>& f, const std::vector<int>& cpus = {}) {   // cpus: other ones than the caller's
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < std::min(nt, n); ++i) th.emplace_back([&] { pin_to(cpus); for (int k; (k = next.fetch_add(1)) < n;) f(k); });
    for (auto& t : th) t.join();
}
static std::vector<int> node_cpus(int node) {
    std::vector<int> v;
    FILE* f = std::fopen(("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist").c_str(), "r");
    if (!f) return v;
    char b[512] = {};
    if (std::fgets(b, sizeof b, f))
        for (char* p = b; *p && *p != '\n';) {
            const int a = (int) std::strtol(p, &p, 10), e = *p == '-' ? (int) std::strtol(p + 1, &p, 10) : a;
            for (int i = a; i <= e; ++i) v.push_back(i);
            if (*p == ',') ++p;
        }
    std::fclose(f);
    return v;
}
static int card_node(int dev) {   // the processor card dev hangs on (HY41_NODES=0,1 says it instead); a board that does not tell has one
    if (const char* e = getenv("HY41_NODES")) return dev ? std::atoi(std::strchr(e, ',') ? std::strchr(e, ',') + 1 : e) : std::atoi(e);
    char id[32] = {};
    if (cudaDeviceGetPCIBusId(id, sizeof id, dev) != cudaSuccess) return 0;
    for (char* p = id; *p; ++p) *p = (char) std::tolower(*p);
    int n = 0;
    if (FILE* f = std::fopen(("/sys/bus/pci/devices/" + std::string(id) + "/numa_node").c_str(), "r")) {
        if (std::fscanf(f, "%d", &n) != 1) n = 0;
        std::fclose(f);
    }
    return std::max(n, 0);
}
// The cores for card c's threads: its processor's, one thread of each core. Two cards on one processor get half of them each
static std::vector<int> card_cpus(const int (&dev)[NC], int c) {
    const std::vector<int> all = node_cpus(card_node(dev[c]));
    std::vector<int> v;
    for (int x : all) {
        int first = x;
        if (FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(x) + "/topology/thread_siblings_list").c_str(), "r")) {
            if (std::fscanf(f, "%d", &first) != 1) first = x;
            std::fclose(f);
        }
        if (first == x) v.push_back(x);
    }
    if (v.empty()) v = all;
    if (card_node(dev[0]) != card_node(dev[1]) || v.size() < 4) return v;
    const auto h = v.begin() + (long) v.size() / 2;
    return c ? std::vector<int>(h, v.end()) : std::vector<int>(v.begin(), h);
}

struct Mat {
    const void* w = nullptr;
    const uint16_t* sc = nullptr;
    const float* rs = nullptr;
    int rows = 0, cols = 0, type = W_F16;
    float nrm = 1.f;   // FP8: a power of two, its largest weight times this is below 1
};
struct MvB {   // matrices for one launch
    MvG g{};
    void add(const Mat& m, const float* x, int ldx, float* y, int ldy, int add = 0, int rg = 1 << 30, int xg = 0, const float* gate = nullptr) {
        if (g.n == MVJ) throw std::runtime_error("hy41: too many matrices in a launch");
        g.d[g.n++] = MvD{m.w, m.sc, m.rs, x, y, m.rows, m.cols, ldx, ldy, rg, xg, m.type, add, gate, m.nrm};
    }
};
struct Layer {
    HcW hca{}, hcf{};
    float *an = nullptr, *ao = nullptr, *fn = nullptr, *fo = nullptr;   // norms: the attention's input and output, the feed-forward's
    Mat qa, kva, qb, gate, kb, vb, o;   // kb: a head's 512 columns of K_b as rows of 192
    float *qn = nullptr, *cn = nullptr, *sink = nullptr;
    Mat ik, iqb, iwp;
    float* ikn = nullptr;
    IxW ix{};
    Mat fg, fu, fd;                       // layer 0
    Mat router, rdown, rup, sg, su, sd;
    Mat guess;                            // what the picks are guessed with before the attention: the router, or a matrix learned for it
    std::vector<float> hbias;   // the router's, for the host
    float* bias = nullptr;
    Mat ekv[HC + 1];
    float* ern = nullptr;
    EgW eg{};
    __half* cache = nullptr;
    float* ivg = nullptr;
    __half* pooled = nullptr;
};
// what the host and a card tell each other about a layer's experts in a window (mapped memory)
struct Mail {
    int* sel;            // [TW * TK]
    float *w, *lat;      // [TW * TK], [TW * LAT]
    float* sum;          // [TW * LAT], the processor's
    unsigned *there, *back;   // [TW] a token's picks and latents; the processor's sum
    int* late;           // [2 + 3 LATE + 1 + TW TK] experts that come over PCIe for this very window: how many, the copies' ticket, slots, first picks, picks
    unsigned* told;
    float* glog;         // [TW * NE] the router's logits for the attention's input: a guess at the picks (NOT_YET until the card has stored one)
};
constexpr int NTRANS = 32;   // slots for experts that are used once
constexpr int GK = 32, GMOST = 8;   // so many ranks of a token's guess are looked at; copies ahead a layer at most
constexpr float DECAY = 0.985f;
struct Card {
    int c = 0, dev = 0;
    cudaStream_t s = nullptr, cp = nullptr;
    size_t vram = 0;
    std::vector<Layer> L;
    HcW hch{};
    float* onorm = nullptr;
    Mat head;
    float *R, *part, *post, *xn, *qr, *kvr, *gt, *ik, *iq, *iw, *acc, *is, *q, *qa, *opart, *ml, *oc, *ao, *logit, *lat, *gu, *hs, *moe, *shp, *er, *ekv, *lg, *y, *hp, *part2, *xg;
    int *sel, *nsel, *pos;
    float2* rope;                    // the window's turns (k_start): a row a kind of layer and token
    __half *h16, *ih;
    Route rt{};
    ExpJobs J{};
#ifdef HY41_STAMPS
    HostStamps hs_log;
    cudaStream_t w = nullptr;
    unsigned* wstop = nullptr;
#endif
    Xch X{};
    unsigned xk = 0;
    unsigned long long* meet = nullptr;   // k_step: where a token's blocks meet
    unsigned met = 0;
#if !HY41_P5000
    Chain ch;                     // the attention of short windows
    Turns tn;                     // what lies between a layer's attention and the host, and between the host and the next layer
#endif
    int *am = nullptr;            // mapped: the best token of each row of this card's half of the vocabulary, its logit
    float* av = nullptr;
    std::vector<Mail> mail;
    int* tab = nullptr;           // mapped [NL][NE]: an expert's slot, -1: not in VRAM
    uint8_t* pool = nullptr;
    int ns = 0;
    // which expert has a slot: the most used ones, a use counting DECAY less with each token after it. Kept by the card's service thread
    std::vector<int> owner;          // [ns + 32]
    int tr[NTRANS];                  // the slots for experts used once, in turn: at rest the last ones; one that stays changes places with the coldest slot
    std::vector<float> ss, score;    // a slot's owner's score (-1: empty; infinite: the slot is off, the context's rows lie there, or one of tr); [NL * NE]
    int lent = 0;                    // the last slots so many: the reading path's buffers lie there for now
    int kv_cap = 0;                  // the sparse layers' rows have their places in the pool's first slots; those of positions below this are in use
    float now = 1.f;                 // what a use counts now
    ExpJobs JL{};
    unsigned *dticket = nullptr, *hticket = nullptr;   // on the card: the copies up to this one have arrived
    unsigned ticket = 0, want = 0;
    int trans = 0;
    long hits = 0, miss = 0, fills = 0, once = 0;
    double t_cpu = 0, t_wait = 0;
    long wsent = 0, wright = 0;             // experts read ahead into the caches, and how many of them the processor was then asked for
    float gn[NL][GK], gok[NL][GK];   // a layer's guesses of each rank that the card did not have, and how many of them were picked
    float quiet[NL];                 // us from the moment the card goes on to a layer to its next words with the host: the time for copies
    int own = 0;                     // the processor's threads of this card's own; the launcher and a reader join them when their work for the window is done
    std::atomic<unsigned> served{0};  // the window whose experts are all computed
    double came = 0;                 // when the launcher joined them, s since a window's begin, added up over ncame windows
    long ncame = 0;
    long gseen = 0;                  // copies ahead that the card found in its table in time
    long gsent = 0, gright = 0, gleft = 0;   // copies ahead, those that were needed, those of them the processor did not wait for
    double cp_free = 0;              // when the copies on their way will all be there (by the clock and pcie_us a copy)
    float lead = 200;                // us from a layer's guess to its picks
    Card() { for (int il = 0; il < NL; ++il) { quiet[il] = 280; for (int r = 0; r < GK; ++r) gn[il][r] = 20, gok[il][r] = 20 * (r < TK ? .65f - .03f * r : .15f); } }
    struct Stat { std::vector<float> t; long k = 0; void add(double x, int p) { t.push_back((float) (x * 1e6)), k += p; } } st[32];   // HY41_CPUSTAT=1: the processor by the number of experts
    std::vector<uint8_t*> half;   // [NL * NE] in RAM
    std::vector<int> cpus;
    std::unique_ptr<CpuExperts> cpu;
    void* dalloc(size_t n) {
        void* p;
        const cudaError_t e = cudaMalloc(&p, n);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "hy41: card %d has no room for %.1f MiB more (%.1f MiB taken): %s\n", c, n / 1048576.0, vram / 1048576.0, cudaGetErrorString(e));
            quit_with(2);
        }
        vram += n;
        return p;
    }
    template <class X_> X_* up(const X_* h, size_t n) {
        X_* p = (X_*) dalloc(n * sizeof(X_));
        CK(cudaMemcpy(p, h, n * sizeof(X_), cudaMemcpyHostToDevice));
        return p;
    }
    void used(int x, float n) {   // expert x n times
        score[x] += n * now;
        if (const int s = tab[x]; s >= 0 && s >> SLOT_BITS == 0) ss[s] = score[x];   // (not a copy ahead's: its slot is one of tr)
    }
    void pass(int tokens) {   // so many tokens later
        now *= std::pow(1.f / DECAY, (float) tokens);
        if (now > 1e18f) {
            for (auto& v : score) v /= now;
            for (auto& v : ss) if (v > 0) v /= now;   // (infinite stays so)
            now = 1.f;
        }
    }
    int coldest() const {   // the slot with the lowest score
        return ns ? least(ss.data(), ns + 32) : -1;
    }
};
struct Args {
    std::string model, engram, tokens, ref, pics;
    std::string repl;   // tests: a file of runs, one after the other on one load
    int layers = NL, n = 0, win = 1, gen = 0, ctx = 8192, slots = 0, chunk = 0, tail = 0;
    bool virt = false, check = false, draft = false;
};
struct Barrier {
    std::atomic<int> n{0};
    std::atomic<unsigned> g{0};
    void wait() {
        const unsigned k = g.load();
        if (n.fetch_add(1) == 1) n = 0, g.fetch_add(1);
        else while (g.load() == k) __builtin_ia32_pause();
    }
};

struct Engine {
    Args a;
    StModel M;
    std::unique_ptr<q4e::GgufMin> eg;
    const q4e::GTensor* et = nullptr;
    const uint8_t* emb = nullptr;
    std::vector<int32_t> tmap;
    Card K[NC];
    int lim = NL;
    unsigned seq = 0;
    int wT = 0, wp = 0;
    // mapped memory both cards read
    float *hemb = nullptr, *hrow = nullptr;
    int* hpos = nullptr;
    unsigned* hef = nullptr;      // [NPLE] the Engram rows of a layer are there
    Barrier bar;
    int fill_max = env_i("HY41_FILLS", 1);   // copies a layer that nobody waits for
    static double meminfo(const char* key) {   // GB; 0: not known
        std::ifstream f("/proc/meminfo");
        for (std::string l; std::getline(f, l);) if (l.rfind(key, 0) == 0) return std::atof(l.c_str() + std::strlen(key)) * 1024 / 1e9;
        return 0;
    }
    // GB of a processor's memory that can still be page-locked (free pages of the kernel's CMA areas cannot), and GB of cached files there
    static std::pair<double, double> node_mem(int node) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo"), z("/proc/zoneinfo");
        double fr = 0, files = 0;
        bool mine = false;
        auto num = [](const std::string& l, const char* k, double unit) { const size_t at = l.find(k); return at == std::string::npos ? 0 : std::atof(l.c_str() + at + std::strlen(k)) * unit; };
        for (std::string l; std::getline(f, l);) fr += num(l, " MemFree:", 1024), files += num(l, " Active(file):", 1024) + num(l, " Inactive(file):", 1024);
        for (std::string l; std::getline(z, l);) {
            if (l.rfind("Node ", 0) == 0) mine = std::atoi(l.c_str() + 5) == node;
            if (mine) fr -= num(l, " nr_free_cma ", 4096);
        }
        return {fr / 1e9, files / 1e9};
    }
    struct Block { uint8_t* p; size_t n; int kind, dev; };   // kind: 0 mmap, 1 the driver's own page-locked memory, 2 pages of ours that card dev's driver has locked
    std::vector<Block> ram;

    // ---------------------------------------------------------------- threads: a launcher and a service a card, readers for the Engram rows
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<unsigned> job{0};
    std::atomic<int> left{0};
    std::function<void(int)> what;
    std::atomic<bool> bye{false};
    void worker(int id) {
        unsigned my = 0;
        for (;;) {
            for (int i = 0; job.load(std::memory_order_acquire) == my && !bye;) {
                if (++i < (id < 4 ? 200000 : 300)) { __builtin_ia32_pause(); continue; }   // (the Engram readers share the cores the experts are computed on)
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return job.load() != my || bye; });
            }
            if (bye) return;
            ++my;
            what(id);
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void crew(const std::function<void(int)>& f) {   // f(0) here .. f(n) on the workers; back when all are done
        what = f, left = (int) th.size();
        { std::lock_guard<std::mutex> l(mu); job.fetch_add(1); }
        cv.notify_all();
        f(0);
        while (left.load(std::memory_order_acquire)) __builtin_ia32_pause();
    }

    explicit Engine(const Args& x) : a(x), M(x.model) {}

    // ---------------------------------------------------------------- loading
    const StTensor& need(const std::string& n, std::initializer_list<int64_t> sh) {
        const StTensor& t = M.t(n);
        if (t.shape != std::vector<int64_t>(sh)) throw std::runtime_error("hy41: the shape of " + n);
        return t;
    }
    static float bf(uint16_t u) { const uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }
    static std::vector<float> f32(const StTensor& t) {
        std::vector<float> v(t.nbytes / (t.dtype == "BF16" ? 2 : 4));
        if (t.dtype == "BF16") for (size_t i = 0; i < v.size(); ++i) { uint16_t u; std::memcpy(&u, t.data + 2 * i, 2), v[i] = bf(u); }
        else if (t.dtype == "F32") std::memcpy(v.data(), t.data, t.nbytes);
        else throw std::runtime_error("hy41: the type of " + t.name);
        return v;
    }
    float* vec(Card& C, const std::string& n, int64_t cnt) {
        const std::vector<float> v = f32(M.t(n));
        if ((int64_t) v.size() != cnt) throw std::runtime_error("hy41: the size of " + n);
        return C.up(v.data(), v.size());
    }
    // a value as FP16 (to nearest, ties to even; |x| < 2)
    static uint16_t half(float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const uint32_t s = u >> 16 & 0x8000, a = u & 0x7fffffff;
        if (a < 0x38800000) { float y; std::memcpy(&y, &a, 4); return (uint16_t) (s | (uint32_t) std::lrintf(y * 0x1p24f)); }
        const uint32_t b = a - 0x38000000, r = b >> 13, q = b & 0x1fff;
        return (uint16_t) (s | (r + (q > 0x1000 || (q == 0x1000 && (r & 1)))));
    }
    void f16(Card& C, Mat& m, const uint16_t* w) {   // BF16 rows into FP16 with a power of two a row
        std::vector<uint16_t> h((size_t) m.rows * m.cols);
        std::vector<float> rs(m.rows);
        par_for((m.rows + 255) / 256, 4, [&](int k) {
            for (int r = k * 256; r < std::min(m.rows, (k + 1) * 256); ++r) {
                const uint16_t* p = w + (size_t) r * m.cols;
                uint16_t mx = 0;
                for (int i = 0; i < m.cols; ++i) mx = std::max<uint16_t>(mx, p[i] & 0x7fff);
                int e = 0;
                std::frexp(bf(mx), &e);
                const float up = std::ldexp(1.f, -e);
                rs[r] = std::ldexp(1.f, e);
                for (int i = 0; i < m.cols; ++i) h[(size_t) r * m.cols + i] = half(bf(p[i]) * up);
            }
        });
        m.type = W_F16, m.rs = C.up(rs.data(), rs.size());
        if (!p12_on || m.cols % 64) { m.w = C.up(h.data(), h.size()); return; }
        const int nq = m.cols / 16;
        std::vector<uint32_t> o((size_t) m.rows * nq * 6);
        par_for((m.rows + 255) / 256, 4, [&](int k) {
            for (int r = k * 256; r < std::min(m.rows, (k + 1) * 256); ++r)
                for (int q = 0; q < nq; ++q) {
                    const int g = q & ~31, l = q & 31, n = std::min(32, nq - g);
                    uint32_t v[8], *p = &o[((size_t) r * nq + g) * 6];
                    std::memcpy(v, &h[((size_t) r * nq + q) * 16], 32);
                    for (uint32_t& u : v) u = (u & 0x80008000u) | (((u & 0x7FFF7FFFu) + 0x00040004u) & 0x7FF87FF8u);   // (only numbers below 2^-14 of the row's have bits there)
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t *u = v + 4 * i, x = u[3];
                        p[4 * l + 2 * i] = u[0] | (x >> 3 & 0x00070007u) | (x >> 1 & 0x40004000u);
                        p[4 * l + 2 * i + 1] = u[1] | (x >> 6 & 0x00070007u) | (x << 1 & 0x40004000u);
                        p[4 * n + 2 * l + i] = u[2] | (x >> 9 & 0x00070007u) | (x << 2 & 0x40004000u);
                    }
                }
        });
        m.type = W_P12, m.w = C.up(o.data(), o.size());
    }
    bool p12_on = env_i("HY41_P12", 1);                   // the BF16 matrices in 12 bits a weight (nothing lost); 0: as FP16
    // rows [r0, r0 + nr) x columns [c0, c0 + nc) of a matrix
    Mat mat(Card& C, const std::string& n, int rows, int cols, int r0, int nr, int c0, int nc) {
        const StTensor& t = need(n, {rows, cols});
        Mat m;
        m.rows = nr, m.cols = nc;
        size_t b = 2;
        if (t.dtype == "F8_E4M3") {
            const StTensor& s = need(n + "_scale", {rows / 128, cols / 128});
            if (s.dtype != "BF16" || r0 % 128 || nr % 128 || c0 % 128 || nc % 128) throw std::runtime_error("hy41: the scales of " + n);
            std::vector<uint16_t> v;
            for (int r = r0 / 128; r < (r0 + nr) / 128; ++r)
                for (int c = c0 / 128; c < (c0 + nc) / 128; ++c) { uint16_t u; std::memcpy(&u, s.data + ((size_t) r * (cols / 128) + c) * 2, 2), v.push_back(u); }
            float mx = 0;
            for (const uint16_t u : v) mx = std::max(mx, std::fabs(bf(u)));
            int e = 0;
            std::frexp(mx * 448.f, &e);
            m.nrm = std::ldexp(1.f, -e);
            m.sc = C.up(v.data(), v.size()), m.type = W_E4M3, b = 1;
        } else if (t.dtype != "BF16") throw std::runtime_error("hy41: the type of " + n);
        if (b == 1 && c0 == 0 && nc == cols) m.w = C.up(t.data + (size_t) r0 * cols, (size_t) nr * cols);
        else {
            std::vector<uint8_t> v((size_t) nr * nc * b);
            for (int r = 0; r < nr; ++r) std::memcpy(&v[(size_t) r * nc * b], t.data + ((size_t) (r0 + r) * cols + c0) * b, nc * b);
            if (b == 1) m.w = C.up(v.data(), v.size());
            else f16(C, m, (const uint16_t*) v.data());
        }
        return m;
    }
    // HY41_GUESS_W=FILE: matrices learned for the guess (bench/learn.py), BF16 [layer 1 ..][NE][N]
    void learned_guess(Card& C) {
        const char* e = std::getenv("HY41_GUESS_W");
        if (!e || lim < 2) return;
        const size_t n = (size_t) NE * N;
        FILE* f = std::fopen(e, "rb");
        std::vector<uint16_t> w(n);
        for (int il = 1; il < lim; ++il) {
            if (!f || std::fread(w.data(), 2, n, f) != n) throw std::runtime_error(std::string("hy41: the guesses' matrices in ") + e);
            Mat& m = C.L[il].guess;
            m = Mat{};
            m.rows = NE, m.cols = N;
            f16(C, m, w.data());
        }
        std::fclose(f);
    }
    Mat full(Card& C, const std::string& n, int rows, int cols) { return mat(C, n, rows, cols, 0, rows, 0, cols); }
    Mat rows_half(Card& C, const std::string& n, int rows, int cols) { return mat(C, n, rows, cols, C.c * rows / NC, rows / NC, 0, cols); }
    Mat cols_half(Card& C, const std::string& n, int rows, int cols) { return mat(C, n, rows, cols, 0, rows, C.c * cols / NC, cols / NC); }
    HcW hc(Card& C, const std::string& p, int nmix, bool ends = false) { const std::string q = ends ? "" : "hc_"; return HcW{vec(C, p + q + "fn", (int64_t) nmix * DR), vec(C, p + q + "scale", nmix / HC), vec(C, p + q + "base", nmix)}; }
    void attention_weights(Card& C, Layer& l, const std::string& s, int H) {
        const int HK = H / NC;
        l.qa = full(C, s + "q_a_proj.weight", QLR, N), l.kva = full(C, s + "kv_a_proj_with_mqa.weight", KROW, N);
        l.qn = vec(C, s + "q_a_layernorm.weight", QLR), l.cn = vec(C, s + "kv_a_layernorm.weight", KVL);
        {
            const std::vector<float> v = f32(need(s + "learnable_sink_param", {H}));
            l.sink = C.up(v.data() + C.c * HK, HK);
        }
        l.qb = rows_half(C, s + "q_b_proj.weight", H * HD, QLR), l.gate = rows_half(C, s + "linear_gate.weight", H * HD, N), l.o = cols_half(C, s + "o_proj.weight", N, H * HD);
        {   // a head's 192 rows for K, 256 for V: apart here
            const StTensor& t = need(s + "kv_b_proj.weight", {H * (NOPE + HD), KVL});
            if (t.dtype != "BF16") throw std::runtime_error("hy41: the type of " + t.name);
            const uint16_t* w = (const uint16_t*) t.data;
            std::vector<uint16_t> k((size_t) HK * NOPE * KVL), v((size_t) HK * HD * KVL);
            for (int h = 0; h < HK; ++h) {
                const uint16_t* q = w + (size_t) (C.c * HK + h) * (NOPE + HD) * KVL;
                for (int i = 0; i < KVL; ++i) for (int d = 0; d < NOPE; ++d) k[((size_t) h * KVL + i) * NOPE + d] = q[(size_t) d * KVL + i];
                std::memcpy(&v[(size_t) h * HD * KVL], q + (size_t) NOPE * KVL, (size_t) HD * KVL * 2);
            }
            l.kb.rows = HK * KVL, l.kb.cols = NOPE, f16(C, l.kb, k.data());
            l.vb.rows = HK * HD, l.vb.cols = KVL, f16(C, l.vb, v.data());
        }
    }
    void layer(Card& C, int il) {
        Layer& l = C.L[il];
        const std::string p = "model.layers." + std::to_string(il) + ".", s = p + "self_attn.", f = p + "mlp.", x = s + "compressed_indexer.";
        const int H = layer_heads(il);
        l.hca = hc(C, p + "hc_attn_layer.hc_pre.", 2 * HC), l.hcf = hc(C, p + "hc_mlp_layer.hc_pre.", 2 * HC);
        l.an = vec(C, p + "input_layernorm.weight", N), l.ao = vec(C, s + "post_proj_norm.weight", N), l.fn = vec(C, p + "post_attention_layernorm.weight", N);
        l.fo = vec(C, f + (il ? "combine_output_norm.weight" : "post_fc2_norm.weight"), N);
        attention_weights(C, l, s, H);
        if (!sparse_layer(il)) l.cache = (__half*) C.dalloc((size_t) RING * KROW * 2), CK(cudaMemset(l.cache, 0, (size_t) RING * KROW * 2));   // (the sparse layers': kv_place)
        if (sparse_layer(il)) {
            l.ik = full(C, x + "token_key_projection.weight", IXD, N), l.ikn = vec(C, x + "token_key_norm.weight", IXD);
            l.iqb = full(C, x + "query_projection.weight", IXH * IXD, QLR), l.iwp = full(C, x + "head_weight_projection.weight", IXH, N);
            l.ix = IxW{vec(C, x + "key_value_projection.weight", IXD * IXD), vec(C, x + "key_gate_projection.weight", IXD * IXD), vec(C, x + "intra_group_ape", KPOOL * IXD),
                       vec(C, x + "key_norm.weight", IXD)};
            l.ivg = (float*) C.dalloc((size_t) IVR * 2 * IXD * 4);
        }
        if (il == 0) l.fg = rows_half(C, f + "gate_proj.weight", FFD, N), l.fu = rows_half(C, f + "up_proj.weight", FFD, N), l.fd = cols_half(C, f + "down_proj.weight", N, FFD);
        else {
            l.router = l.guess = full(C, f + "gate.weight", NE, N), l.bias = vec(C, f + "gate.e_score_correction_bias", NE); l.hbias = f32(need(f + "gate.e_score_correction_bias", {NE}));
            l.rdown = full(C, f + "routed_expert_down_proj.weight", LAT, N), l.rup = full(C, f + "routed_expert_up_proj.weight", N, LAT);
            const std::string h = f + "shared_experts.";
            l.sg = rows_half(C, h + "gate_proj.weight", FE, N), l.su = rows_half(C, h + "up_proj.weight", FE, N), l.sd = cols_half(C, h + "down_proj.weight", N, FE);
        }
        if (ple_index(il) >= 0) {
            const std::string e = p + "engram_layer.";
            std::vector<float> b, g, sc, rn;
            auto cat = [&](std::vector<float>& o, const std::string& n, int64_t cnt) { const auto v = f32(M.t(n)); if ((int64_t) v.size() != cnt) throw std::runtime_error("hy41: the size of " + n); o.insert(o.end(), v.begin(), v.end()); };
            for (int i = 0; i < HC; ++i) {
                const std::string k = std::to_string(i);
                l.ekv[i] = full(C, e + "key_projs." + k + ".weight", N, EW), cat(b, e + "key_projs." + k + ".bias", N);
                std::vector<float> u, w;
                cat(u, e + "norm_key." + k + ".weight", N), cat(w, e + "norm_query." + k + ".weight", N);
                for (int j = 0; j < N; ++j) g.push_back(u[j] * w[j]);
                cat(sc, e + "unified_per_hc_scales." + k, N);
            }
            l.ekv[HC] = full(C, e + "value_proj.weight", N, EW), cat(b, e + "value_proj.bias", N);
            for (int i = 0; i < ECOL; ++i) cat(rn, e + "lookup_per_head_norms." + std::to_string(i) + ".weight", EDIM);
            l.ern = C.up(rn.data(), rn.size());
            l.eg = EgW{C.up(b.data(), b.size()), C.up(g.data(), g.size()), vec(C, e + "unified_pre_gamma", N), C.up(sc.data(), sc.size())};
        }
    }
    template <class X_> X_* hmap(size_t n) {
        X_* p;
        CK(cudaHostAlloc((void**) &p, n * sizeof(X_), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*) p, 0, n * sizeof(X_));
        return p;
    }
    void buffers(Card& C) {
        auto f = [&](size_t n) { return (float*) C.dalloc(n * 4); };
        const int HM = 32;   // the most heads a card has in a layer
        C.R = f(TW * DR), C.part = f(TW * N), C.post = f(TW * HC), C.xn = f(TW * N), C.qr = f(TW * QLR), C.kvr = f(TW * KROW), C.gt = f((size_t) TW * HM * HD);
        C.ik = f(TW * IXD), C.iq = f(TW * IXH * IXD), C.iw = f(TW * IXH), C.acc = f((size_t) TW * (a.ctx / KPOOL + 512)), C.ih = (__half*) f(TW * IXH * IXD / 2), C.is = f(TW), C.q = f((size_t) TW * HM * HD), C.qa = f((size_t) TW * HM * KROW);
        C.opart = f((size_t) 512 * MHG * KVL), C.ml = f(512 * MHG * 2), C.oc = f((size_t) TW * HM * KVL), C.ao = f((size_t) TW * HM * HD);
        C.logit = f(TW * NE), C.lat = f(TW * LAT), C.gu = f((size_t) TW * 2 * FFDC), C.hs = f((size_t) TW * FFDC), C.moe = f(TW * LAT), C.shp = f(TW * N), C.er = f(TW * EW);
        C.ekv = f((size_t) TW * (HC + 1) * N), C.lg = f((size_t) TW * NVC), C.y = f((size_t) TW * TK * LAT);
        C.sel = (int*) f((size_t) (DL + 1) * TW * TOPPOOL), C.nsel = (int*) f((DL + 1) * TW), C.pos = (int*) f(TW), C.rope = (float2*) f(RP_N * TW * ROT), C.h16 = (__half*) f((size_t) TW * TK * FEC / 2);
        C.rt.w = f(TW * TK), C.rt.sel = (int*) f(TW * TK), C.rt.x16 = (__half*) f(TW * LAT / 2), C.rt.xs = f(TW);
        for (ExpJobs* j : {&C.J, &C.JL}) *j = ExpJobs{(int*) f(1), (int*) f(TW * TK), (int*) f(TW * TK + 1), (int*) f(TW * TK), j == &C.J ? (int*) f(TW * TK) : nullptr};
        C.dticket = (unsigned*) f(1), C.hticket = hmap<unsigned>(256);
        CK(cudaMemset(C.dticket, 0, 4));
        C.meet = (unsigned long long*) C.dalloc((size_t) TW * SPB * SPW * 8);
        CK(cudaMemset((void*) C.meet, 0, (size_t) TW * SPB * SPW * 8));
        C.part2 = f(TW * N), C.hp = f(TW * HCB * 9), C.xg = f(TW * N);
        CK(cudaMemset(C.part, 0, TW * N * 4));
#if !HY41_P5000
        int sm = 56;   // half of the card for a launch whose blocks wait for others: what they wait for needs room beside them
        CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, C.dev));
        C.ch.b1 = C.ch.b3 = C.ch.b3v = sm, C.ch.bg = sm < 40 ? sm : 2 * sm, C.ch.warps = std::min(AT_WARPS, 6 * sm), C.ch.flush = a.virt;
        C.ch.init([&](size_t n) { return C.dalloc(n); });
        C.tn.hold = 2 * sm, C.tn.init([&](size_t n) { return C.dalloc(n); });
#endif
        C.am = hmap<int>(TW), C.av = hmap<float>(TW), C.tab = hmap<int>(NL * NE);
        std::fill(C.tab, C.tab + NL * NE, -1);
        C.mail.resize(NL);
        unsigned* fl = hmap<unsigned>(NL * 32);
        for (int il = 1; il < lim; ++il) C.mail[il] = Mail{hmap<int>(TW * TK), hmap<float>(TW * TK), hmap<float>(TW * LAT), hmap<float>(TW * LAT), fl + il * 32, fl + il * 32 + 16, hmap<int>(2 + 3 * LATE + 1 + TW * TK), fl + il * 32 + 24, hmap<float>(TW * NE)}, std::fill((int*) C.mail[il].glog, (int*) C.mail[il].glog + TW * NE, NOT_YET);
    }
    void inboxes() {   // where the other card's stores land: in VRAM if they arrive there, else in mapped memory
        const size_t w = (size_t) XR * XS;
        bool p2p = !a.virt && env_i("HY41_P2P", 1);
        for (int c = 0; c < NC && p2p; ++c) {
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, c, 1 - c));
            CK(cudaSetDevice(c));
            if (!can || cudaDeviceEnablePeerAccess(1 - c, 0) != cudaSuccess) cudaGetLastError(), p2p = false;
        }
        unsigned long long* in[NC];
        if (p2p || a.virt) for (int c = 0; c < NC; ++c) CK(cudaSetDevice(K[c].dev)), in[c] = (unsigned long long*) K[c].dalloc(w * 8), CK(cudaMemset(in[c], 0, w * 8));
        if (p2p) {
            std::vector<unsigned long long> g(w);
            for (int c = 0; c < NC && p2p; ++c) {
                CK(cudaSetDevice(c));
                k_probe<<<16, 256>>>(in[1 - c], (int) w, 0x9e3779b97f4a7c15ull * (c + 1));
                CK(cudaDeviceSynchronize());
                CK(cudaSetDevice(1 - c));
                CK(cudaMemcpy(g.data(), in[1 - c], w * 8, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < w && p2p; ++i) p2p = g[i] == 0x9e3779b97f4a7c15ull * (c + 1) + i * 2654435761ull;
                CK(cudaMemset(in[1 - c], 0, w * 8)), CK(cudaDeviceSynchronize());
            }
        }
        if (!p2p && !a.virt) for (int c = 0; c < NC; ++c) in[c] = hmap<unsigned long long>(w);
        for (int c = 0; c < NC; ++c) K[c].X = Xch{in[1 - c], in[c]};
        std::fprintf(stderr, "hy41: exchange %s\n", a.virt ? "on one card" : p2p ? "card to card" : "through host memory");
    }
    uint8_t* ram_block(size_t n, int node) {
        uint8_t* p = (uint8_t*) mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("hy41: no RAM for the experts");
        madvise(p, n, MADV_HUGEPAGE);
        if (node >= 0) {
            unsigned long mask = 1ul << node;
            syscall(SYS_mbind, p, n, 1 /* preferred: the rest goes to the other node rather than nowhere */, &mask, 64, 0);
        }
        ram.push_back({p, n, 0, 0});
        return p;
    }
    // Page-locked memory that a processor reads, on processor node, for card dev (this thread's). cudaHostAlloc's pages are shared ones. When RAM runs short Linux takes such pages out of the page
    // table although they are locked, and it clears their "accessed" marks (engine-m5n found 40 % of a card's experts gone four minutes after a start). A copy to the card does not
    // mind; a processor pays 1 - 2 us for each page at the next read. Private pages stay in the table once the driver has locked them, and MADV_RANDOM keeps their marks (the
    // multi-generation LRU passes such a range by). They are locked before they are written, or Linux swaps them out meanwhile. HY41_OWN_RAM: 0 cudaHostAlloc, 1 pages of 4 KB, 2 of 2 MB
    // (tests: HY41_HELD=PATH: the experts' RAM is the memory files PATH0 and PATH1 of a program that outlives this one (bench/hold.py), so that the next start need not read them again)
    int held_fd[2] = {-1, -1};
    size_t held_at[2] = {};
    bool held() const { return held_fd[0] >= 0; }
    void hold_open() {
        const char* e = std::getenv("HY41_HELD");
        for (int i = 0; e && i < 2; ++i) if ((held_fd[i] = ::open((std::string(e) + std::to_string(i)).c_str(), O_RDWR | O_CLOEXEC)) < 0) throw std::runtime_error(std::string("hy41: no held memory at ") + e);
    }
    uint64_t held_mark(bool set) {   // the last 8 bytes of the first file: what lies there
        const uint64_t want = 0x6879343100000000ull + (uint64_t) lim;
        uint64_t v = 0;
        const off_t at = lseek(held_fd[0], 0, SEEK_END) - 8;
        if (set) { if (pwrite(held_fd[0], &want, 8, at) != 8) std::perror("hy41: the held memory's mark"); return want; }
        return pread(held_fd[0], &v, 8, at) == 8 && v == want;
    }
    uint8_t* locked_ram(size_t n, int node, int dev) {
        static const int own = env_i("HY41_OWN_RAM", 1);
        constexpr size_t A = 2 << 20;
        if (held() && n == (NE * HALF_EXP + A - 1) / A * A) {
            const int c = dev & 1;
            uint8_t* const p = (uint8_t*) mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, held_fd[c], held_at[c]);
            if (p == MAP_FAILED) return nullptr;
            held_at[c] += n;
            if (node >= 0) { unsigned long mask = 1ul << node; syscall(SYS_mbind, p, n, 1, &mask, 64, 0); }
            madvise(p, n, MADV_RANDOM);
            for (size_t j = 0; j < n; j += 4096) (void) ((volatile uint8_t*) p)[j];
            if (cudaHostRegister(p, n, cudaHostRegisterDefault) != cudaSuccess) return nullptr;
            std::lock_guard<std::mutex> g(ram_mu);
            ram.push_back({p, n, 2, dev});
            return p;
        }
        if (own) {
            const size_t m = (n + A - 1) / A * A;
            uint8_t* const r = (uint8_t*) mmap(nullptr, m + A, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (r != MAP_FAILED) {
                uint8_t* const p = (uint8_t*) (((uintptr_t) r + A - 1) / A * A);
                if (p > r) munmap(r, p - r);
                if (p + m < r + m + A) munmap(p + m, r + A - p);
                madvise(p, m, own > 1 ? MADV_HUGEPAGE : MADV_NOHUGEPAGE), madvise(p, m, MADV_DONTFORK), madvise(p, m, MADV_RANDOM);
                if (node >= 0) { unsigned long mask = 1ul << node; syscall(SYS_mbind, p, m, 1 /* preferred: the rest goes to the other node rather than nowhere */, &mask, 64, 0); }
                std::atomic<size_t> at{0};
                std::vector<std::thread> t;
                for (int k = 0; k < 3; ++k) t.emplace_back([&] {   // (Linux zeroes a new page)
                    for (size_t i; (i = at.fetch_add(8 * A)) < m;) for (size_t j = i; j < std::min(m, i + 8 * A); j += 4096) ((volatile uint8_t*) p)[j] = 0;
                });
                for (auto& x : t) x.join();
                if (cudaHostRegister(p, m, cudaHostRegisterDefault) == cudaSuccess) {
                    std::lock_guard<std::mutex> g(ram_mu);
                    ram.push_back({p, m, 2, dev});
                    return p;
                }
                munmap(p, m);
                static std::atomic<bool> said{false};
                if (!said.exchange(true)) std::fprintf(stderr, "hy41: the driver does not lock pages of ours: its own instead\n");
            }
        }
        void* q = nullptr;
        if (cudaHostAlloc(&q, n, cudaHostAllocDefault) != cudaSuccess) return nullptr;
        std::lock_guard<std::mutex> g(ram_mu);
        ram.push_back({(uint8_t*) q, n, 1, dev});
        return (uint8_t*) q;
    }
    static void to_r16(const uint8_t* src, size_t stride, int rows, int groups, uint8_t* dst) {   // rows of int4 in the file's order into strips
        for (int r = 0; r < rows; ++r) {
            const uint32_t* s = (const uint32_t*) (src + r * stride);
            uint32_t* d = (uint32_t*) (dst + (size_t) (r / 16) * groups * 1024) + r % 16;
            for (int b = 0; b < groups * 16; ++b) d[(size_t) b * 16] = s[b];
        }
    }
    static void sc_r16(const uint8_t* src, size_t stride, int rows, int groups, uint8_t* dst) {
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < groups; ++g) std::memcpy(dst + ((size_t) (r / 16) * groups + g) * 32 + r % 16 * 2, src + r * stride + g * 2, 2);
    }
    // large files beside the model's folder and in the folders there: other models, which Linux keeps in RAM after they ran. (What a program still maps stays)
    static void forget_others(const std::string& dir) {
        namespace fs = std::filesystem;
        std::error_code e, x;
        const fs::path up = fs::canonical(dir, e).parent_path();
        if (e || up == up.root_path()) return;
        for (fs::recursive_directory_iterator it(up, fs::directory_options::skip_permission_denied, e), end; !e && it != end; it.increment(e)) {
            if (it.depth() > 0) it.disable_recursion_pending();
            if (!it->is_regular_file(x) || it->file_size(x) < 1u << 30) continue;
            if (const int fd = ::open(it->path().c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
        }
    }
    static void rd(int fd, void* p, size_t n, size_t off) {
        for (size_t at = 0; at < n;) {
            const ssize_t k = pread(fd, (uint8_t*) p + at, n - at, off + at);
            if (k <= 0) throw std::runtime_error("hy41: a read of the model failed");
            at += k;
        }
    }
    void experts() {
        const double t0 = now_s();
        hold_open();
        const bool there_already = held() && held_mark(false);
        const size_t bl = (NE * HALF_EXP + (2 << 20) - 1) / (2 << 20) * (2 << 20);
        for (Card& C : K) C.half.assign(NL * NE, nullptr);
        auto give = [&](Card& C, int il, uint8_t* p) { for (int e = 0; e < NE; ++e) C.half[il * NE + e] = p + e * HALF_EXP; };
        bool table = false;   // room for the Engram table's first layer (keep_table)
        if (a.virt)
            for (int il = 1; il < lim; ++il) for (Card& C : K) give(C, il, ram_block(bl, -1));
        else {   // page-locked memory cannot be swapped out: a clear no before the machine runs out
            const double want = (double) bl * NC * (lim - 1) / 1e9, have = meminfo("MemAvailable:") - meminfo("CmaFree:"), leave = env_i("HY41_RAM_KEEP_GB", 4);
            if (have > 0 && want + leave > have && !there_already) {
                char m[200];
                std::snprintf(m, sizeof m, "hy41: the experts need %.1f GB of page-locked RAM and %.0f GB left free, only %.1f GB can be page-locked now", want, leave, have);
                throw std::runtime_error(m);
            }
            const double t = EG_OFF[16] * EGB / 1e9;
            if (table = keep && want + t + env_i("HY41_SPARE_MIB", 4096) * 1.048576e-3 <= have; keep && !table) std::fprintf(stderr, "hy41: too little free RAM to keep the Engram table's first layer (%.1f GB): new texts are read a little slower\n", t);
        }
        std::vector<const StTensor*> T;
        for (int il = 1; il < lim; ++il) {
            const std::string p = "model.layers." + std::to_string(il) + ".mlp.experts.";
            T.push_back(&need(p + "gate_up_proj_packed", {NE, 2 * FE, LAT / 8})), T.push_back(&need(p + "gate_up_proj_scale", {NE, 2 * FE, LAT / 128}));
            T.push_back(&need(p + "down_proj_packed", {NE, LAT, FE / 8})), T.push_back(&need(p + "down_proj_scale", {NE, LAT, FE / 128}));
        }
        // A card's experts must lie beside its processor. Cached files can fill that memory (a model just downloaded, the weights that went to the cards, the Engram
        // table after the last run, the model that ran before); then the driver takes free pages of the other one: 13 of card 1's 38 GB after a copy, and writing was 10
        // to 15 % slower. So these files leave the page cache first
        if (!a.virt && !there_already && !access("/sys/devices/system/node/node1", F_OK)) {
            std::map<int, double> want;
            for (Card& C : K) want[card_node(C.dev)] += (double) bl * (lim - 1) / 1e9;
            auto tight = [&] { for (const auto& [n, gb] : want) if (const auto [fr, files] = node_mem(n); fr < gb + 1 && files > 1) return n; return -1; };
            int fd = -1;
            size_t off = 0;
            if (tight() >= 0 && et && eg->place(et->data, fd, off)) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if (tight() >= 0) M.forget();   // (what is not an expert is on the cards by now)
            if (tight() >= 0) forget_others(a.model);
            if (const int n = tight(); n >= 0 && node_mem(n).second > 4)
                std::fprintf(stderr, "hy41: %.0f GB of other cached files lie in processor %d's memory, so a part of its card's experts goes to the other one, from where it reads them slower\n", node_mem(n).second, n);
        }
        constexpr int EB = 8;
        std::atomic<int> bad{0};
        // The memory is locked a layer at a time ahead of the reading, by a thread a card on that card's processor (locked_ram).
        std::vector<std::atomic<int>> there(lim);
        for (auto& x : there) x = a.virt ? NC : 0;
        double t_pin[NC] = {};
        std::vector<std::thread> pin;
        for (int c = 0; c < NC && !a.virt; ++c) pin.emplace_back([&, c] {
            pin_to(node_cpus(card_node(K[c].dev)));   // the driver takes the pages from the node this thread runs on: a card's experts must lie beside its processor (2.4 times slower from the other one)
            bool ok = cudaSetDevice(K[c].dev) == cudaSuccess;
            for (int il = 1; il < lim && ok && !bad; ++il) {
                const double t = now_s();
                uint8_t* const q = locked_ram(bl, card_node(K[c].dev), K[c].dev);
                if (!(ok = q)) break;
                give(K[c], il, q);
                there[il].fetch_add(1, std::memory_order_release);
                t_pin[c] += now_s() - t;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (!ok) ++bad;
        });
        if (table) pin.emplace_back([&] {   // behind the experts, beside the processor with more room
            while (there[lim - 1].load() < NC) { if (bad) return; std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
            const Card& C = K[node_mem(card_node(K[1].dev)).first > node_mem(card_node(K[0].dev)).first];
            pin_to(node_cpus(card_node(C.dev)));
            bool ok = cudaSetDevice(C.dev) == cudaSuccess;
            std::vector<uint8_t*> v;
            for (uint64_t r = 0; r < EG_OFF[16] && ok; r += 1ull << KLOG) {
                const size_t n = std::min<uint64_t>(1ull << KLOG, EG_OFF[16] - r) * EGB;
                uint8_t* const q = locked_ram(n, card_node(C.dev), C.dev);
                if (!(ok = q)) break;
                v.push_back(q);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (ok) kept = std::move(v);
        });
        std::atomic<long> waited{0};
        if (!there_already) par_for((lim - 1) * NE / EB, env_i("HY41_LOAD_THREADS", 12), [&](int k) {
            const int i = k * EB / NE, il = i + 1, e0 = k * EB % NE;
            constexpr size_t RG = LAT / 2, RD = FE / 2, GB = 2 * FE * RG, DB = LAT * RD, GSB = 2 * FE * (LAT / 128) * 2, DSB = LAT * (FE / 128) * 2;
            std::vector<uint8_t> g(EB * GB), d(EB * DB), gs(EB * GSB), ds(EB * DSB);
            for (; there[il].load(std::memory_order_acquire) < NC; ++waited) { if (bad) return; std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
            try {
                rd(T[4 * i]->fd, g.data(), g.size(), T[4 * i]->off + e0 * GB), rd(T[4 * i + 1]->fd, gs.data(), gs.size(), T[4 * i + 1]->off + e0 * GSB);
                rd(T[4 * i + 2]->fd, d.data(), d.size(), T[4 * i + 2]->off + e0 * DB), rd(T[4 * i + 3]->fd, ds.data(), ds.size(), T[4 * i + 3]->off + e0 * DSB);
            } catch (const std::exception& x) { ++bad; return; }
            for (int e = 0; e < EB; ++e)
                for (Card& C : K) {
                    uint8_t* o = C.half[il * NE + e0 + e];
                    const uint8_t *G = &g[e * GB], *S = &gs[e * GSB], *D = &d[e * DB], *Z = &ds[e * DSB];
                    const size_t r = C.c * FEC, sg = (LAT / 128) * 2, sd = (FE / 128) * 2;
                    to_r16(G + r * RG, RG, FEC, LAT / 128, o + OFF_G), to_r16(G + (FE + r) * RG, RG, FEC, LAT / 128, o + OFF_U), to_r16(D + r / 2, RD, LAT, FEC / 128, o + OFF_D);
                    sc_r16(S + r * sg, sg, FEC, LAT / 128, o + OFF_GS), sc_r16(S + (FE + r) * sg, sg, FEC, LAT / 128, o + OFF_US), sc_r16(Z + C.c * (FEC / 128) * 2, sd, LAT, FEC / 128, o + OFF_DS);
                }
            for (int j = 0; j < 4; ++j) posix_fadvise(T[4 * i + j]->fd, T[4 * i + j]->off + e0 * (j == 0 ? GB : j == 1 ? GSB : j == 2 ? DB : DSB), EB * (j == 0 ? GB : j == 1 ? GSB : j == 2 ? DB : DSB), POSIX_FADV_DONTNEED);
        }, cores);
        const double t1 = now_s();
        for (auto& x : pin) x.join();
        if (bad) throw std::runtime_error("hy41: no page-locked RAM for the experts, or a read of them failed");
        if (held() && !there_already) held_mark(true);
        std::fprintf(stderr, "hy41: experts in RAM: read %.1f s, the memory for it %.1f and %.1f s beside it, waited for %.1f s a thread\n", t1 - t0, t_pin[0], t_pin[1], waited * .002 / env_i("HY41_LOAD_THREADS", 12));
    }
    std::mutex ram_mu;
    std::vector<int> cores;   // those the process may run on
    void release() {   // a thread a card: 21 s for the 77 GB (one block after the other: 26)
        leaving = true;
        { std::lock_guard<std::recursive_mutex> g(spare_mu); }   // (what is still being read into this RAM ends first)
        for (Card& C : K) if (C.s && cudaSetDevice(C.dev) == cudaSuccess) cudaStreamSynchronize(C.s), cudaStreamSynchronize(C.cp);
        std::vector<Block> all;
        { std::lock_guard<std::mutex> g(ram_mu); all.swap(ram); }
        const double t0 = now_s();
        std::atomic<size_t> at{0};
        std::vector<std::thread> th;
        for (int c = 0; c < NC; ++c) th.emplace_back([&] {
            pin_to(helper_cpus);
            for (size_t i; (i = at.fetch_add(1)) < all.size();) {
                if (all[i].kind == 2) cudaSetDevice(all[i].dev), cudaHostUnregister(all[i].p);
                if (all[i].kind == 1) cudaFreeHost(all[i].p);
                else munmap(all[i].p, all[i].n);
                if (all[i].kind) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
        for (auto& x : th) x.join();
        if (!all.empty()) std::fprintf(stderr, "hy41: the experts' RAM is free again after %.1f s\n", now_s() - t0);
    }
    void load() {
        lim = std::min(a.layers, NL);
#if HY41_P5000
        if (lim > 1 && !CpuExperts::supported()) throw std::runtime_error("hy41: the processor has no AVX2 (FMA, F16C)");
#else
        if (lim > 1 && !CpuExperts::supported()) throw std::runtime_error("hy41: the processor lacks what this build needs: AVX-512 (F, BW, DQ, VL), or AVX2 with FMA, F16C and BMI2");
#endif
        const double t0 = now_s();
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        if (nd < NC) a.virt = true;
        // The driver takes all its page-locked memory from the processor the first thread to ask runs on, for both cards, and that was a matter of luck: with
        // two Xeon Bronze 3106 windows took 3 to 5 % longer whenever it lay beside the second one, whose RAM is the slower
        cores = my_cpus();
        if (!a.virt) pin_to(node_cpus(card_node(0)));
        for (int c = 0; c < NC; ++c) {
            Card& C = K[c];
            C.c = c, C.dev = a.virt ? 0 : c, C.L.resize(NL);
            CK(cudaSetDevice(C.dev));
            CK(cudaDeviceSetLimit(cudaLimitStackSize, 1024));
            CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin)), cudaGetLastError();
            CK(cudaStreamCreate(&C.s)), CK(cudaStreamCreate(&C.cp));
        }
        emb = need("model.embed_tokens.weight", {NV, N}).data;
        {
            const StTensor& t = M.t("model.layers.1.engram_layer.lookup_table");
            tmap.resize(t.nbytes / 4), std::memcpy(tmap.data(), t.data, t.nbytes);
        }
        eg.reset(new q4e::GgufMin(a.engram));
        et = &eg->t("per_layer_token_embd.weight");
        if (et->type != q4e::G_IQ4_NL || et->ne[0] != EDIM || (uint64_t) et->ne[1] < EG_OFF[63] + EG_VOC[63]) throw std::runtime_error("hy41: the Engram table");
        madvise((void*) ((uintptr_t) et->data & ~4095ul), et->nbytes, MADV_RANDOM);
        hemb = hmap<float>(TW * N), hrow = hmap<float>((size_t) NPLE * TW * EW), hpos = hmap<int>(TW), hef = hmap<unsigned>(NPLE * 16);
        if (a.draft) {
            if (a.virt || lim < NL) throw std::runtime_error("hy41: drafts need both cards and all layers");
            drafts = true, danchor = hmap<int>(1), pemb = hmap<uint16_t>((size_t) NV * N);
            par_for(64, 8, [&](int k) { std::memcpy(pemb + (size_t) k * (NV / 64) * N, (const uint16_t*) emb + (size_t) k * (NV / 64) * N, (size_t) (NV / 64) * N * 2); });
            emb = (const uint8_t*) pemb;
        }
        std::vector<std::string> err(NC);
        par_for(NC, NC, [&](int c) {
            Card& C = K[c];
            CK(cudaSetDevice(C.dev));
            try {
                for (int il = 0; il < lim; ++il) layer(C, il);
                learned_guess(C);
                C.hch = hc(C, "model.hc_head.hc_head_", HC, true), C.onorm = vec(C, "model.norm.weight", N), C.head = rows_half(C, "lm_head.weight", NV, N);
                buffers(C);
                learn_alloc(C);
                if (a.draft) draft_load(C);
            } catch (const std::exception& e) { err[c] = e.what(); }
        });
        for (auto& e : err) if (!e.empty()) throw std::runtime_error(e);
        inboxes();
        if (a.chunk) chunk_host(a.chunk);
        std::fprintf(stderr, "hy41: %d layers on the cards, %.2f GiB each, %.1f s\n", lim, K[0].vram / 1073741824.0, now_s() - t0);
        if (lim > 1) experts();
        for (Card& C : K) {
            CK(cudaSetDevice(C.dev));
            size_t fr, tot;
            CK(cudaMemGetInfo(&fr, &tot));
            const size_t keep = (size_t) env_i("HY41_KEEP_MIB", 300) << 20;
            size_t ns = fr > keep ? (fr - keep) / HALF_EXP : 0;
            ns = ns > NTRANS ? std::min<size_t>(ns - NTRANS, (1 << SLOT_BITS) - NTRANS - 16) / 16 * 16 : 0;
            if (a.virt && C.c == 0) ns /= 2;
            if (a.slots) ns = std::min(ns, (size_t) a.slots / 16 * 16);
            ns = std::min(ns, (size_t) std::max(0, lim - 1) * NE);
            if (lim > 1 && ns < TW * TK) throw std::runtime_error("hy41: no room for experts on the card");
            if (ns > (size_t) (lim - 1) * NE) ns = (size_t) (lim - 1) * NE;
            C.ns = (int) ns;
            const size_t kv = (kv_place(C, false) + HALF_EXP - 1) / HALF_EXP;
            if (lim > 1 && ns < kv + TW * TK) throw std::runtime_error("hy41: a context of " + std::to_string(a.ctx) + " positions takes " + std::to_string(kv) + " of the " + std::to_string(ns) + " expert slots");
            if (a.chunk && lim > 1) {   // the reading path's buffers beside a full context's rows
                while (chunk_max > SL && ns < kv + lend_slots(C, chunk_max) + TW * TK) chunk_max = std::max(SL, chunk_max / 2 / SL * SL);
                if (ns < kv + lend_slots(C, chunk_max) + TW * TK) throw std::runtime_error("hy41: no room for reading beside a context of " + std::to_string(a.ctx) + " positions");
            } else if (a.chunk) C.ns = (int) (ns = std::max(ns, (size_t) (lend_slots(C, chunk_max) + 15) / 16 * 16));
            C.pool = (uint8_t*) C.dalloc((std::max(ns, kv) + NTRANS) * HALF_EXP);
            kv_place(C, true);
            C.owner.assign(ns + 32, -1), C.ss.assign(ns + 32, -1.f), C.score.assign(NL * NE, 0.f);
            std::fill(C.ss.begin() + ns, C.ss.end(), INFINITY);
            for (int i = 0; i < NTRANS; ++i) C.tr[i] = (int) ns + i;
            C.cpus = a.virt ? node_cpus(0) : card_cpus({K[0].dev, K[1].dev}, C.c);
            if (!a.virt && C.cpus.size() > 1) helper_cpus.insert(helper_cpus.end(), C.cpus.begin() + 1, C.cpus.end());
        }
        // threads: 1: card 1's launcher, 2 and 3: the cards' services, 4 ..: Engram readers. A node's first core launches, the others compute experts
        const int readers = env_i("HY41_READERS", 8);
        for (int i = 1; i < 4 + readers; ++i) th.emplace_back([this, i] {
            Card& C = K[i == 1 || i == 3 ? 1 : 0];
            if (i < 4) {
                CK(cudaSetDevice(C.dev));
                if (i > 1) {
                    // (a node's last core is the readers' and the driver's: a thread there helps while nobody else wants it, and the launcher when its launches are out: guest())
                    const int want = env_i("HY41_CPU_THREADS", C.cpus.size() > 9 ? 8 : 6), nt = std::max(1, std::min(want, (int) C.cpus.size() - 1));
                    C.own = nt;
                    const std::vector<int> cp = a.virt ? std::vector<int>() : std::vector<int>(C.cpus.begin() + 1, C.cpus.end());
                    if (!cp.empty()) pin_to({cp[0]});
                    if (CpuExperts::supported()) C.cpu.reset(new CpuExperts(cp, a.virt ? 2 : nt, !a.virt && nt < 8 && (int) cp.size() > nt));
                } else if (!a.virt && !C.cpus.empty()) pin_to({C.cpus[0]});
            } else if (!a.virt && !K[i & 1].cpus.empty()) pin_to({K[i & 1].cpus.back()});
            worker(i);
        });
        CpuExperts::helpers = env_i("HY41_CPU_HELPERS", 1);
        CK(cudaSetDevice(K[0].dev));
        if (!a.virt && !K[0].cpus.empty()) pin_to({K[0].cpus[0]});
        if (!a.virt && env_i("HY41_SAY_CORES", 0)) for (Card& C : K) { std::fprintf(stderr, "hy41: card %d: node %d, cores", C.c, card_node(C.dev)); for (int x : C.cpus) std::fprintf(stderr, " %d", x); std::fprintf(stderr, "\n"); }
        std::fprintf(stderr, "hy41: %d expert halves of %d in VRAM a card, loaded in %.1f s\n", K[0].ns, (lim - 1) * NE, now_s() - t0);
    }

    // ---------------------------------------------------------------- the Engram table's first layer in RAM
    // The table (33 GiB) stays on the disk, and a new text needs 64 rows a token from places all over it, faster than a SATA SSD reads them. The rows of layers
    // 11, 21 and 31 come while the cards compute; layer 1 needs its own when a chunk has hardly begun. So its quarter of the table is read into page-locked RAM
    // while no prompt is read. In the page cache it did not stay: every 54 bytes that a new text needs bring 4 KiB, and 100,000 tokens later a quarter of it was gone
    static constexpr int EGB = EDIM / 32 * 18, KLOG = 24;   // bytes a row; rows a block (2^KLOG)
    int keep = env_i("HY41_KEEP", 1);     // 0: not, 1: in the background, 2: before going on (tests)
    std::vector<uint8_t*> kept;           // its blocks (experts() takes them)
    std::atomic<uint64_t> kept_rows{0};   // the rows that are in them
    std::function<void()> then;           // what else can be made ready while nothing is asked
    std::recursive_mutex spare_mu;        // held while the thread behind these two touches RAM (recursive: an error there comes to release() too)
    std::atomic<bool> leaving{false};
    std::atomic<int> at_work{0};
    std::atomic<double> work_end{0}, wrote{-1};   // when the last chunk ended, and the last window
    struct Working { Engine& e; Working(Engine& x) : e(x) { ++e.at_work; } ~Working() { e.work_end = now_s(), --e.at_work; } };
    const uint8_t* row_at(uint64_t r) const { return r < kept_rows.load(std::memory_order_acquire) ? kept[r >> KLOG] + (r & ((1ull << KLOG) - 1)) * EGB : et->data + r * EGB; }
    void keep_table() {
        int fd = -1;
        size_t off = 0;
        if (kept.empty() || !eg->place(et->data, fd, off)) return;
        const double t0 = now_s();
        try {
            for (uint64_t r = 0, n; r < EG_OFF[16]; r += n) {
                while (keep == 1 && (at_work.load() > 0 || now_s() - work_end.load() < 0.5)) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                n = std::min<uint64_t>(1 << 14, EG_OFF[16] - r);
                const double t1 = now_s();
                {
                    std::lock_guard<std::recursive_mutex> g(spare_mu);
                    if (leaving) return;
                    rd(fd, kept[r >> KLOG] + (r & ((1ull << KLOG) - 1)) * EGB, n * EGB, off + r * EGB);
                }
                kept_rows.store(r + n, std::memory_order_release);
                const double t2 = now_s();   // while a reply is written, an eighth of the time: at full speed its windows took half as long again (their rows are on the same disk)
                if (keep == 1 && t2 - wrote.load() < 0.5) std::this_thread::sleep_for(std::chrono::duration<double>(std::min(0.2, 7 * (t2 - t1))));
            }
        } catch (const std::exception&) { return; }   // (the rest comes from the disk)
        posix_fadvise(fd, off, EG_OFF[16] * EGB, POSIX_FADV_DONTNEED);   // (not in RAM twice)
        std::fprintf(stderr, "hy41: the Engram table's first layer in RAM (%.1f GiB) after %.0f s\n", EG_OFF[16] * EGB / 1073741824., now_s() - t0);
    }
    void idle_start() {   // after loading
        if (lim > 1 && keep == 2) keep_table();
        if (lim < 2 || keep != 1) return;
        std::vector<int> last;   // the nodes' last cores, where no expert is computed
        for (Card& C : K) if (!a.virt && C.cpus.size() > 1) last.push_back(C.cpus.back());
        std::thread([this, last] {
            pin_to(last), setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 15), keep_table();
            if (!then) return;
            while (at_work.load() > 0 || now_s() - std::max(work_end.load(), wrote.load()) < 2) std::this_thread::sleep_for(std::chrono::milliseconds(100));   // (locking a GB of RAM holds up the cards)
            std::lock_guard<std::recursive_mutex> g(spare_mu);
            if (!leaving) then();
        }).detach();
    }

    // ---------------------------------------------------------------- the context's rows
    // A context of 256k positions takes 3.8 GB a card, a third of the slots for experts. So a conversation gets it as it grows: the rows of all
    // positions have their addresses in the pool's first slots, and a slot leaves the experts only when the conversation reaches it (as engine-m5n)
    static constexpr int KV_STEP = 4096;
    size_t kv_place(Card& C, bool set) {   // the bytes of a full context
        size_t o = 0;
        auto at = [&](size_t n) { uint8_t* q = set ? C.pool + o : nullptr; o += (n + 255) / 256 * 256; return (__half*) q; };
        for (int il = 0; il < lim; ++il) if (sparse_layer(il)) {
            __half *r = at((size_t) a.ctx * KROW * 2), *g = at((size_t) (a.ctx / KPOOL + 1) * IXD * 2);
            if (!set) continue;
            C.L[il].cache = r, C.L[il].pooled = g;
            if (drafts && draft_plane(il) < DL) D_[C.c].L[draft_plane(il)].l.cache = r;
        }
        return o;
    }
    // k_att2 reads rows in fours, those behind a token's own with weight 0: an expert's bits that lay there could be a NaN
    void kv_clear(Card& C, int lo, int hi) {
        for (int il = 0; il < lim && lo < hi; ++il) if (sparse_layer(il)) CK(cudaMemsetAsync((uint8_t*) C.L[il].cache + (size_t) lo * KROW * 2, 0, (size_t) (hi - lo) * KROW * 2, C.s));
        CK(cudaStreamSynchronize(C.s));
    }
    void kv_set(Card& C, int cap) {   // positions below cap in use; the card and its service at rest
        CK(cudaSetDevice(C.dev));
        if (!C.ns) { kv_clear(C, C.kv_cap, cap), C.kv_cap = cap; return; }
        CK(cudaStreamSynchronize(C.s)), CK(cudaStreamSynchronize(C.cp));
        for (int i = 0, j = 0; i < NTRANS; ++i) {   // the last slots are nobody's again
            const int s = C.ns + i;
            if (std::isinf(C.ss[s])) continue;
            while (C.tr[j] >= C.ns) ++j;
            const int d = C.tr[j];
            if (C.owner[s] >= 0) CK(cudaMemcpyAsync(C.pool + (size_t) d * HALF_EXP, C.pool + (size_t) s * HALF_EXP, HALF_EXP, cudaMemcpyDeviceToDevice, C.s)), C.tab[C.owner[s]] = d;
            C.owner[d] = C.owner[s], C.ss[d] = C.ss[s], C.owner[s] = -1, C.ss[s] = INFINITY, C.tr[j] = s;
        }
        std::vector<char> in(C.ns, 0);
        auto rows = [&](const void* p, size_t n) { const size_t lo = (const uint8_t*) p - C.pool; for (size_t s = lo / HALF_EXP; s * HALF_EXP < lo + n && s < (size_t) C.ns; ++s) in[s] = 1; };
        if (cap) for (int il = 0; il < lim; ++il) if (sparse_layer(il)) rows(C.L[il].cache, (size_t) cap * KROW * 2), rows(C.L[il].pooled, (size_t) (cap / KPOOL + 1) * IXD * 2);
        for (int s = std::max(0, C.ns - C.lent); s < C.ns; ++s) in[s] = 1;
        std::vector<int> out, stay;   // slots that go, slots that stay
        for (int s = 0; s < C.ns; ++s) {
            const bool off = std::isinf(C.ss[s]);
            if (off && !in[s]) C.ss[s] = -1.f;
            if (!in[s]) stay.push_back(s);
            else if (!off) out.push_back(s);
        }
        std::sort(out.begin(), out.end(), [&](int x, int y) { return C.ss[x] > C.ss[y]; });
        std::sort(stay.begin(), stay.end(), [&](int x, int y) { return C.ss[x] < C.ss[y]; });
        size_t j = 0;
        for (const int s : out) {   // an expert used more than the coldest that stays moves there
            const int x = C.owner[s];
            if (x >= 0 && j < stay.size() && C.ss[s] > C.ss[stay[j]]) {
                const int d = stay[j++];
                if (C.owner[d] >= 0) C.tab[C.owner[d]] = -1;
                CK(cudaMemcpyAsync(C.pool + (size_t) d * HALF_EXP, C.pool + (size_t) s * HALF_EXP, HALF_EXP, cudaMemcpyDeviceToDevice, C.s));
                C.owner[d] = x, C.ss[d] = C.ss[s], C.tab[x] = d;
            } else if (x >= 0) C.tab[x] = -1;
            C.owner[s] = -1, C.ss[s] = INFINITY;
        }
        CK(cudaStreamSynchronize(C.s));
        kv_clear(C, C.kv_cap, cap), C.kv_cap = cap;
    }
    void kv_both(int cap) { crew([&](int i) { if (i < 2) kv_set(K[i], cap); }); }
    void kv_need(int n) { if (n > K[0].kv_cap && K[0].kv_cap < a.ctx) kv_both(std::min(a.ctx, (n + KV_STEP - 1) / KV_STEP * KV_STEP)); }
    void kv_fit(int n) {   // a prompt that ends at n: room for it and the start of the reply; a much shorter conversation than before gives slots back
        const int cap = std::min(a.ctx, (n + KV_STEP / 4 + KV_STEP - 1) / KV_STEP * KV_STEP);
        if (cap > K[0].kv_cap || cap + 2 * KV_STEP <= K[0].kv_cap) kv_both(cap);
    }

    // ---------------------------------------------------------------- Engram rows (threads 4 ..)
    std::vector<int> hist;        // tokens before and in the window: hist[2 + t]
    std::atomic<int> er_at{0}, er_left[NPLE];
    static void row_nl(const uint8_t* p, float* o) {
        static const float v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int b = 0; b < EDIM / 32; ++b, p += 18, o += 32) {
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float d = h2f(h);
            for (int j = 0; j < 16; ++j) o[j] = d * v[p[2 + j] & 15], o[16 + j] = d * v[p[2 + j] >> 4];
        }
    }
    static float h2f(uint16_t h) {
        const uint32_t s = (uint32_t) (h & 0x8000) << 16, m = h & 0x7fff;
        float f;
        if (m < 0x400) { f = (float) m * 0x1p-24f; return s ? -f : f; }
        const uint32_t u = s | (((m >> 10) + 112) << 23) | ((m & 0x3ff) << 13);
        std::memcpy(&f, &u, 4);
        return f;
    }
    uint64_t eg_row(int e, const int* t, int col) const {   // t[0] the token, t[-1], t[-2] the ones before it (-1: none)
        auto id = [&](int x) { return (uint64_t) (x < 0 ? tmap[EG_PAD] : x < (int) tmap.size() ? tmap[x] : x); };
        uint64_t r = id(t[0]) * EG_MUL[3 * e] ^ id(t[-1]) * EG_MUL[3 * e + 1];
        if (col >= 8) r ^= id(t[-2]) * EG_MUL[3 * e + 2];
        return r % EG_VOC[16 * e + col] + EG_OFF[16 * e + col];
    }
    void eg_part() {   // tasks: a layer's rows of a token, half of them
        const int n = NPLE * wT * 4;
        for (int k; (k = er_at.fetch_add(1)) < n;) {
            const int e = k / (wT * 4), t = k / 4 % wT;
            for (int c = k % 4 * 4; c < k % 4 * 4 + 4; ++c) row_nl(row_at(eg_row(e, &hist[2 + t], c)), hrow + ((size_t) (e * TW + t) * ECOL + c) * EDIM);
            if (er_left[e].fetch_sub(1, std::memory_order_acq_rel) == 1) { __atomic_store_n(hef + e * 16, seq, __ATOMIC_RELEASE); if (er_all.fetch_sub(1) == 1) t_eg += now_s() - t_win; }
        }
    }

    // ---------------------------------------------------------------- a card's service: the experts it misses
    FILE* trace = std::getenv("HY41_TRACE") ? std::fopen(std::getenv("HY41_TRACE"), "wb") : nullptr;   // the picks, window after window, layer after layer (int16)
    void serve(Card& C) {
        const int T = wT;
        auto until = [&](const unsigned* flag) {
            for (long k = 1; __atomic_load_n(flag, __ATOMIC_ACQUIRE) != seq; ++k) {
                __builtin_ia32_pause();
                if (k % 2000000 == 0) {
                    const cudaError_t e = cudaStreamQuery(C.s);
                    if (e != cudaErrorNotReady) CK(e);
                }
            }
        };
        auto copy = [&](int s, const uint8_t* h) {
            C.cp_free = std::max(C.cp_free, now_s() + 5e-6) + copy_us * 1e-6;
            CK(cudaMemcpyAsync(C.pool + (size_t) s * HALF_EXP, h, HALF_EXP, cudaMemcpyHostToDevice, C.cp)), ++C.fills;
            HSTAMP(C, 106, s);
        };
        auto stamp = [&] {   // the card can wait for the copies up to here
            const unsigned k = ++C.ticket;
            C.hticket[k % 256] = k;
            CK(cudaMemcpyAsync(C.dticket, C.hticket + k % 256, 4, cudaMemcpyHostToDevice, C.cp));
            HSTAMP(C, 107, (int) k);
            return C.want = k;
        };
#ifdef HY41_STAMPS
        if (!C.w) CK(cudaStreamCreate(&C.w)), CK(cudaMallocHost(&C.wstop, 4)), *C.wstop = 0;
        k_watch<<<1, 1, 0, C.w>>>(C.dticket, C.wstop, seq);
        struct Stop { unsigned *p, v; ~Stop() { __atomic_store_n(p, v, __ATOMIC_RELEASE); } } watch{C.wstop, seq};
#endif
        auto once = [&] { const int s = C.trans; C.trans = (C.trans + 1) % NTRANS, ++C.once; return s; };   // (a place in tr)
        // a slot for expert x of layer il (whose picks are known): the coldest one's, if x is used `more` times as much and no pick needs it (-1: none)
        auto place = [&](int il, int x, float more) {
            const int c = C.coldest();
            if (c < 0 || C.score[x] <= C.ss[c] * more || (C.owner[c] >= 0 && C.owner[c] / NE == il && picked(C.mail[il].sel, T * TK, C.owner[c] % NE))) return -1;
            if (C.owner[c] >= 0) __atomic_store_n(C.tab + C.owner[c], -1, __ATOMIC_RELEASE);
            C.owner[c] = x, C.ss[c] = C.score[x];
            __atomic_store_n(C.tab + x, c, __ATOMIC_RELEASE);
            return c;
        };
        // what the card will probably pick: the likeliest GK of a token by the router's guess, and how likely those are that it does not have
        struct { struct { int e, s; unsigned k; double due; bool in; } g[GMOST]; int n = 0, nc, ce[TW * GK], sel[TW * GK]; float no[TW * GK]; double at; } q;
        auto guess = [&](int il) {
            for (int t = 0; t < T; ++t) {
                int* const v = q.sel + t * GK;
                for (long k = 1; !likely(C.mail[il].glog + t * NE, C.L[il].hbias.data(), NE, GK, v); ++k)
                    if (k % 1000000 == 0) if (const cudaError_t e = cudaStreamQuery(C.s); e != cudaErrorNotReady) CK(e);
                for (int i = 0; i < GK; ++i) if (C.tab[il * NE + v[i]] < 0) v[i] = -1 - v[i];
            }
            q.n = q.nc = 0, q.at = now_s();
            HSTAMP(C, 100, il);
            for (int i = 0; i < T * GK; ++i) {
                if (q.sel[i] >= 0) continue;
                const int e = -1 - q.sel[i];
                int j = 0;
                while (j < q.nc && q.ce[j] != e) ++j;
                if (j == q.nc) q.ce[q.nc] = e, q.no[q.nc++] = 1;
                q.no[j] *= 1 - C.gok[il][i % GK] / C.gn[il][i % GK];
            }
        };
        auto likeliest = [&](float least) {
            int b = -1;
            for (int j = 0; j < q.nc; ++j) if (q.ce[j] >= 0 && (b < 0 || q.no[j] < q.no[b])) b = j;
            return b >= 0 && 1 - q.no[b] >= least ? b : -1;
        };
        const bool lates = late(T);
        struct { int s; const uint8_t* h; } fill[8];   // slots that get an expert of the layer before
        int nf = 0;
        double free = now_s();   // when the card went on to this layer
        for (int il = 1; il < lim; ++il) {
            Mail& m = C.mail[il];
            int wid[CpuExperts::WARM], nwarm = 0;
            // The attention needs nothing over PCIe, everything between it and the next one asks the RAM several times, and each time waits 10 us and more behind a
            // copy. So the copies go when the card has the last layer's sum, as many as will be there before this layer's picks: the likeliest of the missing
            // experts into slots of tr, then the last layer's that earned a slot. The rest of the likely ones goes into the processor's caches
            auto time_for = [&](int k) { return quiet_us + copy_us * k <= C.quiet[il] + slack; };
            const bool go = turned(C, il, T) || lates;
            if (guesses || warm) {
                guess(il);
                for (; go && q.n < std::min(guesses, GMOST) && time_for(nf + q.n + 1); ++q.n) {
                    const int b = likeliest(guess_min * 0.01f);
                    if (b < 0) break;
                    q.g[q.n].e = q.ce[b], q.ce[b] = -1;
                }
                if (warm) {
                    const uint8_t* w[CpuExperts::WARM];
                    for (int b; nwarm < std::min(warm_most, CpuExperts::WARM) && (b = likeliest(warm_min * 0.01f)) >= 0; ++nwarm) wid[nwarm] = q.ce[b], w[nwarm] = C.half[il * NE + q.ce[b]], q.ce[b] = -1;
                    if (nwarm) C.cpu->warm(w, nwarm);
                }
            }
            if (q.n || nf) while (now_s() < free + quiet_us * 1e-6) __builtin_ia32_pause();
            for (int g = 0; g < q.n; ++g) {
                auto& x = q.g[g];
                x.s = once(), copy(C.tr[x.s], C.half[il * NE + x.e]), x.k = stamp(), x.due = C.cp_free;
                // the card takes it for one of its own, and asks for the ticket before it reads it
                if (x.in = into && turned(C, il, T); x.in) __atomic_store_n(C.tab + il * NE + x.e, C.tr[x.s] | (int) ((x.k & 0xffffu) + 1) << SLOT_BITS, __ATOMIC_RELEASE);
            }
            for (int i = 0; i < nf; ++i) copy(fill[i].s, fill[i].h);   // (their places are taken: all of them)
            if (nf) stamp();
            nf = 0;
            HSTAMP(C, 101, q.n);
            if (nwarm) {
                const int most = nwarm;
                nwarm = std::min(most, 1 + C.cpu->warm_own([&] { for (int t = 0; t < T; ++t) if (__atomic_load_n(m.there + t, __ATOMIC_ACQUIRE) != seq) return false; return true; }));
                C.wsent += nwarm;
            }
            for (int t = 0; t < T; ++t) until(m.there + t);
            const double t_in = now_s();
            HSTAMP(C, 102, il);
            C.quiet[il] += 0.05f * ((float) ((t_in - free) * 1e6) - route_us - C.quiet[il]);
            if (guesses || warm) {
                C.lead += 0.02f * ((float) ((t_in - q.at) * 1e6) - C.lead);
                for (int i = 0; i < T * GK; ++i) if (q.sel[i] < 0) {
                    float &n = C.gn[il][i % GK], &k = C.gok[il][i % GK];
                    if (n > 500) n *= .5f, k *= .5f;
                    ++n, k += picked(m.sel + i / GK * TK, TK, -1 - q.sel[i]);
                }
            }
            if (trace && C.c == 0) { int16_t v[TK * TW]; for (int i = 0; i < T * TK; ++i) v[i] = (int16_t) (m.sel[i] >= 0 ? m.sel[i] & 511 : -1 - m.sel[i]); std::fwrite(v, 2, T * TK, trace); }
            CpuJob J[TW * TK];
            int id[TW * TK], n = 0;
            for (int i = 0; i < T * TK; ++i) {
                const int q = m.sel[i];
                const int e = q >= 0 ? q & 511 : -1 - q;
                C.used(il * NE + e, 1);
                if (q >= 0) { ++C.hits; continue; }
                int j = 0;
                while (j < n && id[j] != e) ++j;
                if (j == n) id[n] = e, J[n].half = C.half[il * NE + e], J[n].warm = std::find(wid, wid + nwarm, e) != wid + nwarm, C.wright += J[n].warm, J[n++].n = 0;
                J[j].t[J[j].n] = i / TK, J[j].w[J[j].n++] = m.w[i];
            }
            C.miss += n;
            int* const lt = m.late;
            int nl = 0, np = 0, gh = 0, more = 0;
            unsigned need = 0;
            const float busy = std::max(0.f, (float) ((C.cp_free - t_in) * 1e6));
            if (lates) {
                // some of them over PCIe into the card, which computes them itself behind the ones it has: as many as arrive while the processor is busy
                // with the rest, those of the most tokens first; before them those that are on their way already, in the order they come
                for (int g = 0; g < q.n; ++g)
                    for (int j = 0; j < n; ++j) if (id[j] == q.g[g].e) { J[j].slot = C.tr[q.g[g].s], J[j].due = (float) ((q.g[g].due - t_in) * 1e6), J[j].ticket = q.g[g].k, ++gh; break; }
                if (n > 1) std::sort(J, J + n, [&](const CpuJob& a, const CpuJob& b) {
                    if ((a.slot >= 0) != (b.slot >= 0)) return a.slot >= 0;
                    if (a.slot >= 0) return a.due < b.due;
                    const float x = cpu_us(a), y = cpu_us(b);
                    return x != y ? x > y : C.score[at(C, il, a)] > C.score[at(C, il, b)];
                });
                float cpu = 20;
                for (int j = 0; j < n; ++j) cpu += cpu_us(J[j]);
                for (; nl < n && nl < LATE; ++nl) {
                    const CpuJob& j = J[nl];
                    const bool on = j.slot >= 0;
                    const float us = on ? j.due : busy + copy_us * (more + 1);
                    if (!(on && us < 10) && (late_us + us >= cpu - cpu_us(j) * 0.5f || (!on && more == NTRANS - 2 * GMOST))) break;
                    cpu -= cpu_us(j), more += !on;
                    if (on) need = j.ticket;
                }
                C.gleft += std::max(0, gh - nl);
            }
            // the processor's part begins before anything else is seen to: those in its caches first
            const int mc = n - nl;
            if (mc > 1) std::stable_partition(J + nl, J + n, [](const CpuJob& j) { return j.warm; });
            const double t0 = now_s();
            HSTAMP(C, 105, mc);
            if (mc > 0) C.cpu->start(J + nl, mc, m.lat, T, m.sum);
            // Those used more than a slot's expert stay in its place. The table changes now: the card reads this layer's part again only in the next window
            auto keep = [&] {
                for (int g = 0; g < q.n; ++g) {
                    const int x = il * NE + q.g[g].e;
                    const bool hit = picked(m.sel, T * TK, q.g[g].e);
                    ++C.gsent, C.gright += hit;
                    if (q.g[g].in) C.gseen += hit, __atomic_store_n(C.tab + x, -1, __ATOMIC_RELEASE);
                    if (const int s = C.tr[q.g[g].s], c = place(il, x, admit * 0.01f); c >= 0) {   // the slot it lies in becomes its own, and the cold one a place in tr
                        C.owner[c] = -1, C.ss[c] = INFINITY, C.tr[q.g[g].s] = c, --C.once;
                        C.owner[s] = x, C.ss[s] = C.score[x];
                        __atomic_store_n(C.tab + x, s, __ATOMIC_RELEASE);
                    }
                }
            };
            if (lates) {
                keep();
                for (int j = 0; j < nl; ++j) {
                    const int x = at(C, il, J[j]);
                    int s = J[j].slot;
                    if (s < 0) {
                        s = place(il, x, admit * 0.01f);
                        if (s < 0) s = C.tr[once()];
                        copy(s, J[j].half);
                    }
                    lt[2 + j] = s, lt[2 + LATE + j] = np;
                    for (int i = 0; i < T * TK; ++i) if (m.sel[i] == -1 - x % NE) lt[2 + 2 * LATE + 1 + np++] = i;
                }
                lt[0] = nl, lt[2 + LATE + nl] = np;
                if (more) need = stamp();
                lt[1] = (int) (nl ? need : C.ticket - (1u << 30));
                __atomic_store_n(m.told, seq, __ATOMIC_RELEASE);
                HSTAMP(C, 103, nl);
            }
            // slots for the next windows. The card stands before the processor's sum: it reads no part of the table before that is told
            if (mc > 0 && il + 1 < lim && !more) {
                for (int k = 0; k < std::min(fill_max, 8); ++k) {
                    int b = -1;
                    for (int j = nl; j < n; ++j) if (C.tab[at(C, il, J[j])] < 0 && (b < 0 || C.score[at(C, il, J[j])] > C.score[at(C, il, J[b])])) b = j;
                    if (b < 0) break;
                    const int c = place(il, at(C, il, J[b]), 1.2f);
                    if (c < 0) break;
                    fill[nf].s = c, fill[nf++].h = J[b].half;
                }
            }
            if (mc > 0) {
                C.cpu->finish();
                __atomic_store_n(m.back, seq, __ATOMIC_RELEASE);
                HSTAMP(C, 104, mc);
                const double dt = now_s() - t0;
                C.t_cpu += dt;
                if (cpustat) { int k = 0; for (int j = nl; j < n; ++j) k += J[j].n; C.st[std::min(n - nl, 31)].add(dt, k); }
            }
            free = now_s();
            if (!lates) keep();
        }
        C.served.store(seq, std::memory_order_release);
        CK(cudaStreamSynchronize(C.cp));   // (whoever comes next finds all the copies there)
        C.pass(T);
    }
    // after a prompt's chunks: the experts used most of late into the slots (the copies' stream; both sides at rest)
    void settle(Card& C) {
        std::vector<int> o;
        for (int x = NE; x < lim * NE; ++x) if (C.score[x] > 0) o.push_back(x);
        int n = 0;
        for (const float v : C.ss) n += !std::isinf(v);
        n = std::min((int) o.size(), n);
        std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int a, int b) { return C.score[a] > C.score[b]; });
        std::vector<char> keep(NL * NE, 0);
        for (int i = 0; i < n; ++i) keep[o[i]] = 1;
        int s = 0;
        for (int i = 0; i < n; ++i) {
            if (C.tab[o[i]] >= 0) continue;
            while (s < C.ns && (std::isinf(C.ss[s]) || (C.owner[s] >= 0 && keep[C.owner[s]]))) ++s;
            if (s == C.ns) break;
            if (C.owner[s] >= 0) C.tab[C.owner[s]] = -1;
            C.owner[s] = o[i], C.ss[s] = C.score[o[i]], C.tab[o[i]] = s;
            CK(cudaMemcpyAsync(C.pool + (size_t) s++ * HALF_EXP, C.half[o[i]], HALF_EXP, cudaMemcpyHostToDevice, C.cp)), ++C.fills;
        }
        CK(cudaStreamSynchronize(C.cp));
    }
    static bool picked(const int* sel, int n, int e) { for (int i = 0; i < n; ++i) if ((sel[i] >= 0 ? sel[i] & 511 : -1 - sel[i]) == e) return true; return false; }
    static int at(const Card& C, int il, const CpuJob& j) { return il * NE + (int) ((j.half - C.half[il * NE]) / HALF_EXP); }
    float cpu_us(const CpuJob& j) const {   // an expert half on eight cores of a Xeon Bronze 3106, or on six (bench/cpu_exp.cpp)
        if (CpuExperts::helpers) return j.warm ? 11.f + 13.f * j.n : std::max(54.f + 2.f * j.n, 12.f + 15.f * j.n);
        return j.warm ? 23.f + 22.f * j.n : 45.f + 22.f * j.n;
    }
    int warm_most = env_i("HY41_WARM_MOST", 9), warm_min = env_i("HY41_WARM_MIN", 10);   // so many at most (6 MB of L2, 11 MB of L3), and each at least so likely (%)
    int cpustat = env_i("HY41_CPUSTAT", 0);
    // Linux tries to put free memory together in the background (kcompactd), in vain beside so much locked memory: for minutes it takes a core and memory
    // bandwidth from the experts. The seconds it has worked so far, to tell a disturbed measurement (vm.compaction_proactiveness=0 turns it off)
    static double compaction() {
        static const std::vector<std::string> at = [] {
            std::vector<std::string> v;
            for (int p = 2; p < 4000; ++p) {
                const std::string d = "/proc/" + std::to_string(p);
                std::ifstream f(d + "/comm");
                std::string n;
                if (f && std::getline(f, n) && n.rfind("kcompactd", 0) == 0) v.push_back(d + "/stat");
            }
            return v;
        }();
        double t = 0;
        for (const auto& p : at) {
            std::ifstream f(p);
            std::string w;
            for (int i = 1; i <= 15 && f >> w; ++i) if (i >= 14) t += std::atof(w.c_str());
        }
        return t / (double) sysconf(_SC_CLK_TCK);
    }
    static void disturbed(double t0) { const double t = compaction() - t0; if (t > 0.2) std::printf("(the kernel compacted memory for %.1f s of processor time meanwhile)\n", t); }
    void cpu_print(Card& C) const {
        if (cpustat) std::printf("  card %d: a layer's guess %.0f us before its picks; %ld right copies ahead stood in the table, %ld came too late\n", C.c, C.lead, C.gseen, C.gleft), C.gleft = C.gseen = 0;
        if (cpustat && C.ncame) std::printf("  card %d: the launcher computes experts from %.2f ms of a window on; %ld tasks of both processors were computed again\n", C.c, C.came * 1e3 / C.ncame, CpuExperts::again.exchange(0)), C.came = 0, C.ncame = 0;
        double all = 0, over = 0;   // the time in all, and what its slow quarter takes above the middle (threads that lost their core, the RAM shared with others)
        for (int i = 1; i < 32 && cpustat; ++i) {
            auto& s = C.st[i];
            const size_t n = s.t.size();
            if (!n) continue;
            std::sort(s.t.begin(), s.t.end());
            double sum = 0, up = 0;
            for (size_t j = 0; j < n; ++j) sum += s.t[j], up += j > n / 4 * 3 ? s.t[j] - s.t[n / 2] : 0;
            all += sum, over += up;
            std::printf("  card %d, %2d experts x %.1f tokens: %6zu times, us: mean %.0f (%.0f an expert), best %.0f, 10 %% %.0f, middle %.0f, 90 %% %.0f, 99 %% %.0f, worst %.0f\n", C.c, i, (double) s.k / n / i, n, sum / n, sum / n / i, s.t[0], s.t[n / 10], s.t[n / 2], s.t[n * 9 / 10], s.t[n * 99 / 100], s.t[n - 1]);
            s.t.clear(), s.k = 0;
        }
        if (all > 0) std::printf("  card %d: %.1f ms of the processor in all; its slow quarter's time above the middle %.1f %%\n", C.c, all * 1e-3, 100 * over / all);
    }
    int admit = env_i("HY41_ADMIT", 200);              // an expert that came over for a window stays if it is used so much (in %) more than the coldest slot's
    int warm = env_i("HY41_WARM", 1);                  // the processors read the missing experts the router will probably pick into their caches while the attention runs
    int guesses = std::min(GMOST, env_i("HY41_GUESS", 0));       // copies ahead a layer (they win nothing where the processors read ahead: warm), and how likely the least must be
    int guess_min = env_i("HY41_GUESS_MIN", 25);
    int pcie_us = env_i("HY41_PCIE_US", 160);          // 0: none is sent for a window that asks for it already
    int copy_us = env_i("HY41_COPY_US", 178);          // an expert half over PCIe 3.0 x16
    int into = env_i("HY41_INTO", 1);                  // 1: a copy ahead stands in the card's table already
    int slack = env_i("HY41_SLACK", 0);                // copies may take so many us longer than the card has no words with the host (HY41_ROUTE_US: its words before the picks)
    int quiet_us = env_i("HY41_QUIET_US", 15), route_us = env_i("HY41_ROUTE_US", 60);   // the first of them so long after the sum
    int late_from = env_i("HY41_LATE_FROM", 3), late_us = env_i("HY41_LATE_US", 60);    // windows from so many tokens on also get experts over PCIe that they ask for; what that costs besides
    bool late(int T) const { return pcie_us > 0 && T >= late_from; }

    // ---------------------------------------------------------------- a window's launches
    int pairs = 1;   // windows of two tokens and more: 1: hy41_mh.cuh's FP16 pairs, 0: FP32
    // brief: one token by the code of the longer windows' products (a quarter of k_mv1p's), where a layer's other launches must stay in the SMs' memory for code
    void mv(Card& C, MvB& b, int T, bool brief = false, cudaStream_t st = nullptr) {
        if (!st) st = C.s;
        int np = 0, nf = 0;
        for (int i = 0; i < b.g.n; ++i) np += b.g.d[i].type == W_P12, nf += b.g.d[i].type == W_F16;
        const MvD& d = b.g.d[0];
        const bool sq = b.g.n == 1 && d.rows == N;               // o, up, down: long rows, only 3072
        if (!nf && pairs && !(T == 2 && sq && !np)) {            // the fastest shape by matrix and window: bench/mb_p12.cu
            const bool big = b.g.n == 1 && ((sq && d.cols >= 4096) || d.rows > 32768), small = np == b.g.n && b.g.n > 1;
            const bool one = T == 1 && brief && turn && fresh, slim = !one && T == 1 && b.g.n == 1 && d.cols <= 1024 && d.rows >= 4096;   // (q_b, k_b, v_b)
            const int per = slim ? 16 : T == 1 ? 32 : T > 4 || small ? 16 : big && T > 2 ? 64 : 32;
            int n = 0;
            for (int i = 0; i < b.g.n; ++i) b.g.end[i] = n += (b.g.d[i].rows + per - 1) / per;
            if (one) k_mp<4, 1, 256><<<n, 256, 0, st>>>(b.g, T);
            else if (slim) k_mv1p<4, 128><<<n, 128, 0, st>>>(b.g);
            else if (T == 1) k_mv1p<4><<<n, 256, 0, st>>>(b.g);
            else if (T == 2) small ? k_mp<2, 2, 256><<<n, 256, 0, st>>>(b.g, T) : k_mp<4, 2, 256><<<n, 256, 0, st>>>(b.g, T);
            else if (T <= 4) small ? k_mp<2, 4, 256><<<n, 256, 0, st>>>(b.g, T) : big ? k_mp<4, 4, 512><<<n, 512, 0, st>>>(b.g, T) : k_mp<4, 4, 256><<<n, 256, 0, st>>>(b.g, T);
            else if (T <= 6) k_mp<2, 6, 256><<<n, 256, 0, st>>>(b.g, T);
            else k_mp<2, 8, 256><<<n, 256, 0, st>>>(b.g, T);
            b.g = MvG{};
            return;
        }
        if (np) throw std::runtime_error("hy41: matrices in 12 bits need FP16 pairs, and none in FP16 beside them (HY41_P12=0)");
        const bool wide = T == 4 && b.g.n == 1 && b.g.d[0].cols > 4096;   // (few long rows: blocks of 512 threads)
        int n = 0;
        for (int i = 0; i < b.g.n; ++i) { const int per = T == 1 ? mv1_per(b.g.d[i].type) : !pairs ? 16 : wide ? 64 : 32; b.g.end[i] = n += (b.g.d[i].rows + per - 1) / per; }
        if (T == 1) k_mv1<<<n, 256, 0, st>>>(b.g);
        else if (!pairs) {
            if (T == 2) k_mw<2, 2><<<n, 256, 0, st>>>(b.g, T);
            else if (T == 3) k_mw<2, 3><<<n, 256, 0, st>>>(b.g, T);
            else if (T == 4) k_mw<2, 4><<<n, 256, 0, st>>>(b.g, T);
            else if (T <= 6) k_mw<2, 6><<<n, 256, 0, st>>>(b.g, T);
            else k_mw<2, 8><<<n, 256, 0, st>>>(b.g, T);
        }
        else if (T == 2) k_mh<4, 2, 256><<<n, 256, 0, st>>>(b.g, T);
        else if (T == 3) k_mh<4, 3, 256><<<n, 256, 0, st>>>(b.g, T);
        else if (wide) k_mh<4, 4, 512><<<n, 512, 0, st>>>(b.g, T);
        else if (T == 4) k_mh<4, 4, 256><<<n, 256, 0, st>>>(b.g, T);
        else if (T <= 6) k_mh<2, 6, 512><<<n, 512, 0, st>>>(b.g, T);
        else k_mh<2, 8, 512><<<n, 512, 0, st>>>(b.g, T);
        b.g = MvG{};
    }
    void streams_in(Card& C, const HcW& h, const float* w, int T, const float* gw) {
        k_hc_mix<<<dim3(T, HCB), 256, 0, C.s>>>(C.R, h.fn, 2 * HC, C.hp);
        k_hc_fin<><<<T, 256, 0, C.s>>>(C.R, C.hp, h, 2 * HC, C.post, w, C.xn, gw, gw ? C.xg : nullptr);
    }
    void join(Card& C, const float* add, const float* w, int T, float* dump) {
        const unsigned k = ++C.xk;
        if (a.virt) {
            k_send<<<T, 1024, 0, C.s>>>(C.part, add, C.X, k);
            CK(cudaStreamSynchronize(C.s));
            bar.wait();
        }
        k_join<<<T, 1024, 0, C.s>>>(C.part, add, C.X, k, C.c, w, C.R, C.post, dump);
    }
    // the join and the streams' reading for the next sublayer in one launch (HY41_STEP=0: three)
    int step = env_i("HY41_STEP", 1);
    void join_in(Card& C, const float* add, const float* w, int T, float* dump, const HcW& h, const float* nw, const HcW& h2, const float* gw) {
        if (!step) { join(C, add, w, T, dump), streams_in(C, h, nw, T, gw); return; }
        const unsigned k = ++C.xk;
        if (a.virt) {
            k_send<<<T, 1024, 0, C.s>>>(C.part, add, C.X, k);
            CK(cudaStreamSynchronize(C.s));
            bar.wait();
        }
        k_step<<<dim3(SPB, T), 256, 0, C.s>>>(StepA{C.part, add, C.X, k, w, C.R, C.post, h, nw, C.xn, h2, gw, gw ? C.xg : nullptr, C.meet, ++C.met, dump});
    }
    const char* dbg_dir = std::getenv("HY41_DBG");
    void dbg(Card& C, int il, const char* n, const void* p, size_t bytes) {   // the first window's steps of layer HY41_DBG_IL as files
        static const int at = env_i("HY41_DBG_IL", 0);
        if (!dbg_dir || seq != 1 || il != at) return;
        std::vector<uint8_t> h(bytes);
        CK(cudaStreamSynchronize(C.s)), CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
        if (FILE* f = std::fopen((std::string(dbg_dir) + "/" + n + "-" + std::to_string(C.c) + ".bin").c_str(), "wb")) std::fwrite(h.data(), 1, bytes, f), std::fclose(f);
    }
    // HY41_LAPS=1: the window path's launches one by one on card 0, the card run dry after each (so their sum is more than a window takes)
    static constexpr int NLAP = 32;
    int laps = env_i("HY41_LAPS", 0);
    double lap_t[NLAP] = {}, lap_0 = 0;
    // 2: the same by the card's own clock, nothing run dry: an event behind each launch, read when the window is done
    std::vector<cudaEvent_t> tl_ev;
    std::vector<int> tl_k;
    void tl_mark(Card& C, int k) {
        if (tl_k.size() == tl_ev.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)), tl_ev.push_back(e); }
        CK(cudaEventRecord(tl_ev[tl_k.size()], C.s)), tl_k.push_back(k);
    }
    void tl_read() {
        CK(cudaSetDevice(K[0].dev));
        for (size_t i = 1; i < tl_k.size(); ++i) { float ms; CK(cudaEventElapsedTime(&ms, tl_ev[i - 1], tl_ev[i])), lap_t[tl_k[i]] += ms * 1e-3; }
        tl_k.clear();
    }
    void lap(Card& C, int k) {
        if (!laps) return;
        if (laps == 2) { if (!C.c) tl_mark(C, k); return; }
        CK(cudaStreamSynchronize(C.s));
        if (C.c) return;
        const double t = now_s();
        lap_t[k] += t - lap_0, lap_0 = t;
    }
    // a sparse layer's new keys go into their groups; pick: which groups the tokens read (sel, nsel)
    void index(Card& C, const Layer& l, int T, int p0, int groups, bool pick, float base, int* sel, int* nsel) {
        k_idx_put<<<1, 128, 0, C.s>>>(C.ik, l.ix, C.pos, T, C.rope + 2 * TW * (ROT / 2), l.ivg, l.pooled);
        if (!pick) return;
        int ld = groups;
        if (search && groups * T >= 4096) {   // many scores: the reading path's kernel
            ld = (groups + 255) / 256 * 256;
            k_ix_rope<<<T, 512, 0, C.s>>>(C.iq, p0, base);
            k_rows16<0, false><<<T, 256, 0, C.s>>>(C.iq, nullptr, IXH * IXD, IXH * IXD, C.ih, IXH * IXD, C.is);
            k_ix_score<<<dim3(ld / 256, T), 64, 0, C.s>>>(C.ih, C.is, C.iw, l.pooled, p0, ld, C.acc);
        } else k_idx_score<<<dim3((groups + 7) / 8, T), 256, 0, C.s>>>(C.iq, C.iw, l.pooled, C.pos, groups, C.rope + TW * (ROT / 2), C.acc);
        search ? k_idx_top<<<T, 1024, 0, C.s>>>(C.acc, ld, C.pos, 0, sel, nsel) : k_idx_topk<<<T, 1024, 0, C.s>>>(C.acc, ld, C.pos, 0, sel, nsel);
    }
    int chain = env_i("HY41_CHAIN", 1);   // the attention of up to FT tokens: 1: four launches (hy41_chain_run.cuh), 0: one after the other
    std::mutex one_card;
    void attention(Card& C, int il, int T, int p0) {
#if !HY41_P5000
        if (chain && fresh && pairs && T <= FT && Chain::fits(C.L[il], sparse_layer(il))) { attention_chain(C, il, T, p0); return; }
#endif
        Layer& l = C.L[il];
        const bool sp = sparse_layer(il);
        const int H = layer_heads(il) / NC;
        const float base = sp ? 1e7f : 1e4f;
        MvB b;
        if ((guesses || warm) && il) b.add(l.guess, C.xg, N, C.mail[il].glog, NE);
        b.add(l.qa, C.xn, N, C.qr, QLR), b.add(l.kva, C.xn, N, C.kvr, KROW), b.add(l.gate, C.xn, N, C.gt, H * HD);
        if (sp) b.add(l.ik, C.xn, N, C.ik, IXD);
        const int groups = (p0 + T - 1) / KPOOL;   // complete groups before the last token's own
        const bool pick = sp && groups > TOPPOOL;
        int *sel = C.sel + (size_t) draft_plane(il) * TW * TOPPOOL, *nsel = C.nsel + draft_plane(il) * TW;
        dbg(C, il, "R", C.R, T * DR * 4), dbg(C, il, "xn", C.xn, T * N * 4);
        if (pick) b.add(l.iwp, C.xn, N, C.iw, IXH);
        mv(C, b, T); lap(C, 2);
        if (a.virt) cudaStreamQuery(C.s);
        dbg(C, il, "qr", C.qr, T * QLR * 4), dbg(C, il, "kvr", C.kvr, T * KROW * 4), dbg(C, il, "gt", C.gt, T * H * HD * 4);
        k_mla_prep<<<dim3(T, sp ? 3 : 2), 256, 0, C.s>>>(C.qr, l.qn, C.kvr, l.cn, l.cache, sp ? 0 : RING, C.ik, l.ikn, C.pos, base); lap(C, 3);
        b.add(l.qb, C.qr, QLR, C.q, H * HD);
        if (pick) b.add(l.iqb, C.qr, QLR, C.iq, IXH * IXD);
        mv(C, b, T); lap(C, 4);
        dbg(C, il, "q", C.q, T * H * HD * 4), dbg(C, il, "cache", l.cache, T * KROW * 2);
        b.add(l.kb, C.q, H * HD, C.qa, H * KVL, 0, KVL, HD);
        mv(C, b, T); lap(C, 5);
        if (sp) index(C, l, T, p0, groups, pick, base, sel, nsel);
        lap(C, 6);
        const int most = sp ? std::min(p0 + T, MAXSEL) : std::min(p0 + T, SWA), subs = (most + MSUB - 1) / MSUB;
        const int nr = std::max(1, std::min(subs, 224 * MHG / (H * T))), per = (subs + nr - 1) / nr;
        dbg(C, il, "qa", C.qa, T * H * KVL * 4);
        k_mla_part<<<dim3(nr, H / MHG, T), 256, 0, C.s>>>(C.qa, C.q, base, l.cache, C.pos, sp ? 0 : 1, pick ? sel : nullptr, pick ? nsel : nullptr, H, per, -1, C.opart, C.ml); lap(C, 7);
        k_mla_comb<<<dim3(H, T, 4), 128, 0, C.s>>>(C.opart, C.ml, l.sink, nr, C.oc, H); lap(C, 8);
        dbg(C, il, "oc", C.oc, T * H * KVL * 4);
        b.add(l.vb, C.oc, H * KVL, C.ao, H * HD, 0, HD, KVL, step ? C.gt : nullptr);
        mv(C, b, T); lap(C, 9);
        dbg(C, il, "ao", C.ao, T * H * HD * 4);
        if (!step) k_sigmul<<<dim3(H * HD / 256, T), 256, 0, C.s>>>(C.ao, C.gt, H * HD); lap(C, 10);
        b.add(l.o, C.ao, H * HD, C.part, N);
        mv(C, b, T); lap(C, 11);
        dbg(C, il, "part", C.part, T * N * 4);
    }
#if !HY41_P5000
    void attention_chain(Card& C, int il, int T, int p0) {
        Layer& l = C.L[il];
        const bool sp = sparse_layer(il);
        const int H = layer_heads(il) / NC, groups = (p0 + T - 1) / KPOOL;
        const float base = sp ? 1e7f : 1e4f;
        const float2* rope = C.rope + (sp ? TW * (ROT / 2) : 0);
        const bool pick = sp && groups > TOPPOOL;
        int *sel = C.sel + (size_t) draft_plane(il) * TW * TOPPOOL, *nsel = C.nsel + draft_plane(il) * TW;
        std::unique_lock<std::mutex> alone(one_card, std::defer_lock);
        if (a.virt) alone.lock();   // (two cards' halves on one card: blocks that wait for each other must not find it full of the other half's)
        dbg(C, il, "R", C.R, T * DR * 4), dbg(C, il, "xn", C.xn, T * N * 4);
        C.ch.first(l, sp, H, rope, C.xn, C.xg, (guesses || warm) && il ? C.mail[il].glog : nullptr, C.ik, pick ? C.iw : nullptr, C.iq, C.qa, C.pos, T, C.s); lap(C, 2);
        dbg(C, il, "qa", C.qa, T * H * KVL * 4);
        if (sp) index(C, l, T, p0, groups, pick, base, sel, nsel);
        lap(C, 6);
        C.ch.scores(l, sp, H, rope, C.qa, C.pos, pick ? sel : nullptr, pick ? nsel : nullptr, C.oc, T, C.s); lap(C, 7);
        dbg(C, il, "oc", C.oc, T * H * KVL * 4);
        C.ch.last(l, sp, H, C.oc, C.part, T, C.s); lap(C, 11);
        dbg(C, il, "part", C.part, T * N * 4);
        if (a.virt) CK(cudaStreamSynchronize(C.s)), CK(cudaStreamSynchronize(C.ch.g));
    }
#endif
    void feed_forward(Card& C, int il, int T) {
        Layer& l = C.L[il];
        MvB b;
        if (il == 0) {
            b.add(l.fg, C.xn, N, C.gu, FFDC), b.add(l.fu, C.xn, N, C.gu + (size_t) T * FFDC, FFDC);
            mv(C, b, T);
            k_swiglu<<<dim3((FFDC + 255) / 256, T), 256, 0, C.s>>>(C.gu, C.gu + (size_t) T * FFDC, C.hs, FFDC);
            b.add(l.fd, C.hs, FFDC, C.part, N);
            mv(C, b, T);
            return;
        }
        b.add(l.router, C.xn, N, C.logit, NE), b.add(l.rdown, C.xn, N, C.lat, LAT);   // what the host waits for goes first
        mv(C, b, T); lap(C, 12);
        k_route<<<T, 512, 0, C.s>>>(C.logit, l.bias, C.lat, C.tab + il * NE, route(C, il), C.mail[il].there, seq); lap(C, 13);
        k_route_jobs<<<1, TW * TK, 0, C.s>>>(C.rt.sel, T, C.J); lap(C, 22);
        if (a.virt) cudaStreamQuery(C.s);
        experts_here(C, il, T, C.xn);
        shared_down(C, il, T);
        late_here(C, il, T);
        sum_up(C, il, T);
    }
    Route route(Card& C, int il) const {   // where a layer's picks go
        Route Q = C.rt;
        Q.hsel = C.mail[il].sel, Q.hw = C.mail[il].w, Q.hlat = C.mail[il].lat;
        return Q;
    }
    void products(Card& C, const ExpJobs& J, int T, int most, bool laps, bool asks = false) {   // a list's experts: gate and up, then down
        ExpA A{C.pool, J, C.rt.x16, C.rt.xs, C.h16, C.rt.w, C.y, 0, asks ? C.dticket : nullptr};
        for (; A.down < 2; ++A.down) {
            const dim3 g((A.down ? LAT : FEC) / 128, most);
            T == 1 ? k_exp<1><<<g, 256, 0, C.s>>>(A) : k_exp<2><<<g, 256, 0, C.s>>>(A);
            if (laps) lap(C, 14 + A.down);
        }
    }
    void experts_here(Card& C, int il, int T, const float* xn) {   // the picks that are in VRAM; xn: and the shared expert's gate and up
        Layer& l = C.L[il];
        MvB b;
        products(C, C.J, T, T * TK, true, !xn && into);   // (behind turn_in: some may still be on their way)
        if (!xn) return;
        b.add(l.sg, xn, N, C.gu, FEC), b.add(l.su, xn, N, C.gu + T * FEC, FEC);
        mv(C, b, T); lap(C, 23);
    }
    void shared_down(Card& C, int il, int T) {   // this card's half of the shared expert (C.shp)
        k_swiglu<<<dim3(FEC / 256, T), 256, 0, C.s>>>(C.gu, C.gu + T * FEC, C.hs, FEC);
        MvB b;
        b.add(C.L[il].sd, C.hs, FEC, C.shp, N);
        mv(C, b, T); lap(C, 16);
    }
    void late_here(Card& C, int il, int T) {   // the picks on their way into VRAM
        Mail& m = C.mail[il];
        const Route Q = C.rt;
        if (!late(T)) return;
        k_late<<<1, TW * TK, 0, C.s>>>(m.late, m.told, seq, C.dticket, C.JL, Q.sel);
        products(C, C.JL, T, std::min(LATE, T * TK), false), lap(C, 20);
    }
    void sum_up(Card& C, int il, int T) {
        Mail& m = C.mail[il];
        MvB b;
        k_moe_sum<<<T, 512, 0, C.s>>>(C.y, C.rt.sel, m.sum, m.back, seq, C.moe); lap(C, 17);
        b.add(C.L[il].rup, C.moe, LAT, C.part, N);
        mv(C, b, T); lap(C, 18);
        if (a.virt) cudaStreamQuery(C.s);
    }
#if !HY41_P5000
    // hy41_turn.cuh's two launches around the experts (HY41_TURN=0: one after the other)
    int turn = env_i("HY41_TURN", 1);
    bool turned(const Card& C, int il, int T) const { return turn && fresh && step && pairs && il && T <= FT && Turns::fits(C.L[il]); }
    StepA step_of(Card& C, const float* add, const float* w, const Layer& l, const HcW& h, const float* nw, float* guess, float* dump) {   // l: whose experts the guess is for
        return StepA{C.part, add, C.X, ++C.xk, w, C.R, C.post, h, nw, C.xn, l.hcf, guess ? l.fn : nullptr, guess, C.meet, ++C.met, dump};
    }
    void turn_in(Card& C, int il, int T, float* dump) {
        Layer& l = C.L[il];
        const StepA s = step_of(C, nullptr, l.ao, l, l.hcf, l.fn, nullptr, dump);
        if (a.virt) {   // (two halves on one card: the other's words first)
            k_send<<<T, 1024, 0, C.s>>>(C.part, nullptr, C.X, s.k);
            CK(cudaStreamSynchronize(C.s)), bar.wait();
        }
        C.tn.turn(l, s, route(C, il), C.J, C.tab + il * NE, C.mail[il].there, seq, C.gu, T, C.s);
        lap(C, 13);
        if (a.virt) cudaStreamQuery(C.s);
    }
    void end_in(Card& C, int il, int T) {
        const bool more = il + 1 < lim;   // (behind the last layer, and before one with Engram rows, only the join counts of what the step does)
        Layer &l = C.L[il], &x = C.L[more ? il + 1 : il];
        Mail& m = C.mail[il];
        const StepA s = step_of(C, nullptr, l.fo, x, x.hca, x.an, more && (guesses || warm) ? C.xg : nullptr, nullptr);
        if (a.virt) {   // (as above; with one token the products in the bits of k_between's)
            k_moe_sum<<<T, 512, 0, C.s>>>(C.y, C.rt.sel, m.sum, m.back, seq, C.moe);
            k_swiglu<<<dim3(FEC / 256, T), 256, 0, C.s>>>(C.gu, C.gu + T * FEC, C.hs, FEC);
            for (int i = 0; i < 2; ++i) {
                MvB b;
                i ? b.add(l.rup, C.moe, LAT, C.part, N) : b.add(l.sd, C.hs, FEC, C.shp, N);
                mv(C, b, T, true);
            }
            k_send<<<T, 1024, 0, C.s>>>(C.part, C.shp, C.X, s.k);
            CK(cudaStreamSynchronize(C.s)), bar.wait();
        }
        C.tn.end(l, s, C.y, C.rt.sel, m.sum, m.back, seq, C.gu, T, C.s);
        if (a.virt) cudaStreamQuery(C.s);
    }
#else
    int turn = 0;
    static bool turned(const Card&, int, int) { return false; }
    static void turn_in(Card&, int, int, float*) {}
    static void end_in(Card&, int, int) {}
#endif
    std::vector<std::vector<float>> out_a, out_l;   // with --ref: what the attention adds, the streams after each layer (card 0)
    void grab(Card& C, const float* p, size_t n, std::vector<float>& o) {
        const size_t at = o.size();
        o.resize(at + n);
        CK(cudaMemcpyAsync(o.data() + at, p, n * 4, cudaMemcpyDeviceToHost, C.s)), CK(cudaStreamSynchronize(C.s));   // (in the stream: with --virtual a plain copy would wait for the other half's too)
    }
    // HY41_GRAB=NAME, HY41_GRAB_IL=a,b,..: what a guess at those layers' picks can go by, for bench/learn_guess.cu (with HY41_CHAIN=0 HY41_TURN=0). NAME.il: the
    // router's bias, then for each token: the streams as layer il's router reads them behind the attention of the layer before (0), before its own attention
    // (1: what the guess reads), then the router's logits of 0, of 1, and the real ones
    struct Grab { std::string name; bool on[NL] = {}; FILE* f[NL] = {}; float *x = nullptr, *g = nullptr, *post = nullptr; std::vector<float> h[5]; } gr;
    void grab_init(Card& C) {
        const char* e = std::getenv("HY41_GRAB");
        if (!e || C.c || gr.x) return;
        gr.name = e;
        const std::string l = std::getenv("HY41_GRAB_IL") ? std::getenv("HY41_GRAB_IL") : "1";
        for (size_t i = 0; i < l.size(); i = l.find(',', i) == std::string::npos ? l.size() : l.find(',', i) + 1) gr.on[std::stoi(l.substr(i))] = true;
        CK(cudaMalloc(&gr.x, TW * N * 4)), CK(cudaMalloc(&gr.g, TW * NE * 4)), CK(cudaMalloc(&gr.post, TW * HC * 4));
    }
    void grab_window(Card& C, int il, int T) {   // behind layer il's attention, before its experts
        if (gr.name.empty() || C.c) return;
        MvB b;
        for (auto& h : gr.h) if (&h != gr.h && &h != gr.h + 2) h.clear();
        if (il && gr.on[il]) {
            grab(C, C.xg, (size_t) T * N, gr.h[1]);
            b.add(C.L[il].router, C.xg, N, gr.g, NE), mv(C, b, T), grab(C, gr.g, (size_t) T * NE, gr.h[3]);
            b.add(C.L[il].router, C.xn, N, gr.g, NE), mv(C, b, T), grab(C, gr.g, (size_t) T * NE, gr.h[4]);
            if (!gr.f[il]) { gr.f[il] = std::fopen((gr.name + "." + std::to_string(il)).c_str(), "ab"); if (std::ftell(gr.f[il]) == 0) std::fwrite(C.L[il].hbias.data(), 4, NE, gr.f[il]); }
            for (int t = 0; t < T; ++t) for (int k = 0; k < 5; ++k) { const size_t n = k < 2 ? N : NE; std::fwrite(gr.h[k].data() + t * n, 4, n, gr.f[il]); }
            std::fflush(gr.f[il]);
        }
        gr.h[0].clear(), gr.h[2].clear();
        if (il + 1 < lim && gr.on[il + 1]) {
            const Layer& x = C.L[il + 1];
            k_hc_mix<<<dim3(T, HCB), 256, 0, C.s>>>(C.R, x.hcf.fn, 2 * HC, C.hp);
            k_hc_fin<><<<T, 256, 0, C.s>>>(C.R, C.hp, x.hcf, 2 * HC, gr.post, x.fn, gr.x, nullptr, nullptr);
            grab(C, gr.x, (size_t) T * N, gr.h[0]);
            b.add(x.router, gr.x, N, gr.g, NE), mv(C, b, T), grab(C, gr.g, (size_t) T * NE, gr.h[2]);
        }
    }
    void launch(Card& C) {
        const int T = wT, p0 = wp;
        const bool ref = !a.ref.empty();
        if (laps == 1) CK(cudaStreamSynchronize(C.s)), lap_0 = C.c ? lap_0 : now_s();
        else if (laps && !C.c) tl_mark(C, 0);
        k_start<<<dim3(N / 256, T), 256, 0, C.s>>>(hemb, C.R, hpos, C.pos, C.rope, 1e4f, 1e7f);
        bool in = false;   // the streams are read for the layer already
        grab_init(C);
        for (int il = 0; il < lim; ++il) {
            Layer& l = C.L[il];
            const int e = ple_index(il);
            if (e >= 0) {
                k_engram_rows<<<dim3(T, ECOL), EDIM, 0, C.s>>>(hrow + (size_t) e * TW * EW, hef + e * 16, seq, l.ern, C.er);
                MvB b;
                for (int i = 0; i <= HC; ++i) b.add(l.ekv[i], C.er, EW, C.ekv + i * N, (HC + 1) * N);
                mv(C, b, T, true);
                k_engram_apply<<<T, 1024, 0, C.s>>>(C.R, C.ekv, l.eg, C.pos, 0); lap(C, 0);
            }
            if (!in) streams_in(C, l.hca, l.an, T, guesses || warm ? l.fn : nullptr); lap(C, 1);
            attention(C, il, T, p0);
            const bool tn = turned(C, il, T);
            if (tn) turn_in(C, il, T, ref ? C.part2 : nullptr);
            else join_in(C, nullptr, l.ao, T, ref ? C.part2 : nullptr, l.hcf, l.fn, l.hcf, nullptr), lap(C, 19);
            if (ref && C.c == 0) grab(C, C.part2, (size_t) T * N, out_a[il]);
            if (!tn) grab_window(C, il, T);
            in = il + 1 < lim && ple_index(il + 1) < 0;
            if (tn) experts_here(C, il, T, nullptr), late_here(C, il, T), end_in(C, il, T);
            else feed_forward(C, il, T);
            if (tn);
            else if (in) join_in(C, il ? C.shp : nullptr, l.fo, T, nullptr, C.L[il + 1].hca, C.L[il + 1].an, C.L[il + 1].hcf, guesses || warm ? C.L[il + 1].fn : nullptr);
            else join(C, il ? C.shp : nullptr, l.fo, T, nullptr);
            lap(C, 19);
            if (ref && C.c == 0) grab(C, C.R, (size_t) T * DR, out_l[il]);
            if (a.check) same(C, il, T);
        }
        head(C, T);
    }
    void head(Card& C, int T) {   // the logits of the T tokens whose streams lie in C.R
        k_hc_mix<<<dim3(T, HCB), 256, 0, C.s>>>(C.R, C.hch.fn, HC, C.hp);
        k_hc_fin<><<<T, 256, 0, C.s>>>(C.R, C.hp, C.hch, HC, C.post, C.onorm, C.xn, nullptr, nullptr);
        MvB b;
        b.add(C.head, C.xn, N, C.lg, NVC);
        mv(C, b, T);
        k_argmax<<<T, 1024, 0, C.s>>>(C.lg, NVC, C.am, C.av);
        guest(C);
        CK(cudaStreamSynchronize(C.s));
    }
    // the launcher, its work for the window done, computes experts until the last layer's are there
    void guest(Card& C) {
        C.came += now_s() - t_win, ++C.ncame;
        if (CpuExperts::helpers && !a.virt && lim > 1 && C.own < 7 && C.served.load(std::memory_order_acquire) != seq && in_window)
            C.cpu->help(7, [&] { return C.served.load(std::memory_order_acquire) == seq; });
    }
    bool in_window = false;
#include "hy41_read.inc"
#include "hy41_draft.inc"
    std::vector<float> chk[NC];
    std::atomic<int> er_all{0};
    double t_eg = 0, t_win = 0;   // until a window's Engram rows are all there
    void same(Card& C, int il, int T) {   // both cards must hold the same bits
        chk[C.c].clear();
        grab(C, C.R, (size_t) T * DR, chk[C.c]);
        bar.wait();
        if (C.c == 0 && std::memcmp(chk[0].data(), chk[1].data(), chk[0].size() * 4)) std::fprintf(stderr, "hy41: the cards differ after layer %d\n", il), quit_with(3);
        bar.wait();
    }
    std::vector<float> logits_of(const std::vector<float>& R, int n) {   // tests: from the streams behind the last layer
        std::vector<float> o((size_t) n * NV);
        for (int t = 0; t < n; t += TW) {
            const int T = std::min(TW, n - t);
            crew([&](int i) {
                if (i > 1) return;
                CK(cudaMemcpy(K[i].R, &R[(size_t) t * DR], (size_t) T * DR * 4, cudaMemcpyHostToDevice));
                head(K[i], T);
                std::vector<float> h((size_t) T * NVC);
                CK(cudaMemcpy(h.data(), K[i].lg, h.size() * 4, cudaMemcpyDeviceToHost));
                for (int j = 0; j < T; ++j) std::memcpy(&o[(size_t) (t + j) * NV + (size_t) i * NVC], &h[(size_t) j * NVC], NVC * 4);
            });
        }
        return o;
    }
    // HY41_AB=NAME:A:B (tests): a switch changes its value every 8 windows within one run, and both values' median and mean of the middle half are told at
    // the end: runs one after the other differ by more than most levers bring
    struct Ab {
        int* v = nullptr;
        int x[2] = {}, was = 0;
        std::vector<float> t[2];
        std::string name;
        long i = 0;
    } ab;
    int fresh = 1;   // 0: neither of the two (to compare both at once)
    int* lever(const std::string& n) { return n == "step" ? &step : n == "fresh" ? &fresh : n == "helpers" ? &CpuExperts::helpers : n == "cpustat" ? &cpustat : n == "chain" ? &chain : n == "turn" ? &turn : n == "guess" ? &guesses : n == "gmin" ? &guess_min : n == "slack" ? &slack : n == "into" ? &into : n == "quiet" ? &quiet_us : n == "latefrom" ? &late_from : n == "lateus" ? &late_us : n == "wmin" ? &warm_min : n == "copy" ? &copy_us : n == "hot" ? &warm_most : n == "pcie" ? &pcie_us : n == "fills" ? &fill_max : n == "pairs" ? &pairs : n == "vals" ? &vals : n == "band" ? &band : n == "lanes" ? &lanes : n == "readcpu" ? &read_cpu : n == "ahead" ? &rows_ahead : n == "whole" ? &whole : n == "power" ? &ReadPower::get().w : n == "cold" ? &cold : n == "search" ? &search : n == "early" ? &early : n == "warm" ? &warm : n == "admit" ? &admit : n == "steady" ? &dsteady : n == "hcm" ? &hcm : n == "egn" ? &egn : n == "prof" ? &profile : n == "laps" ? &laps : n == "tiles" ? &t8 : n == "stage" ? &stage : n == "lead" ? &lead : n == "streams" ? &xstreams : nullptr; }
    void ab_setup() {
        const char* e = std::getenv("HY41_AB");
        char n[32];
        if (!e || std::sscanf(e, "%31[a-z]:%d:%d", n, ab.x, ab.x + 1) != 3) return;
        ab.name = n;
        ab.v = lever(ab.name), ab.i = 0, ab.t[0].clear(), ab.t[1].clear();
        if (!ab.v) throw std::runtime_error("HY41_AB knows no " + ab.name);
        ab.was = *ab.v;
    }
    void ab_print() {
        if (!ab.v || ab.t[0].size() < 40 || ab.t[1].size() < 40) return;
        double md[2], mm[2] = {}, se = 0;
        for (int k = 0; k < 2; ++k) {
            auto& t = ab.t[k];
            std::sort(t.begin(), t.end());
            const size_t n = t.size();
            md[k] = t[n / 2];
            for (size_t i = n / 4; i < n - n / 4; ++i) mm[k] += t[i];
            mm[k] /= n - n / 4 * 2, se += 1.36 * std::pow((t[n - n / 4 - 1] - t[n / 4]) / 1.35, 2) / n;
        }
        std::printf("%s %d: median %.3f ms a window (middle half %.3f), %d: %.3f (%.3f); the second takes %+.2f %% (middle half %+.2f, +- %.2f)\n", ab.name.c_str(), ab.x[0], md[0], mm[0], ab.x[1], md[1], mm[1],
                    100 * (md[1] / md[0] - 1), 100 * (mm[1] / mm[0] - 1), 200 * std::sqrt(se) / md[0]);
    }
    // ---------------------------------------------------------------- pictures (the serving side's GENI): a token id at or above IMAGE_TOK is a picture's place. Its
    // input is the encoder's row for it, its Engram part is left out, and the positions behind it go on from the picture's longer side (rope_at)
    std::vector<q4e::Image> imgs;
    std::vector<int> rph;
    int* rpd[NC] = {};
    static int eg_id(int id) { return id >= q4e::IMAGE_TOK ? PIC_ID : id; }   // the n-grams know a picture's place as the token it is in the prompt
    void set_images(const std::vector<q4e::Image>& v) {
        bool same = v.size() == imgs.size();
        for (size_t i = 0; same && i < v.size(); ++i) same = v[i].cell == imgs[i].cell && v[i].nx == imgs[i].nx && v[i].ny == imgs[i].ny;
        imgs = v;
        if (same) return;
        if (!v.empty()) {
            const int cap = a.ctx + 64;
            rph.resize((size_t) cap * 3);
            int s = 0, q = 0;
            auto put = [&](int t, int h, int w) {
                if (int* r = &rph[(size_t) std::min(s, cap - 1) * 3]; s++ < cap) r[0] = t, r[1] = h, r[2] = w;
            };
            for (const q4e::Image& im : v) {
                for (; s < im.cell; ++q) put(q, q, q);
                for (int y = 0; y < im.ny; ++y) for (int x = 0; x < im.nx; ++x) put(q | RP_PIC, q + y, q + x);
                q += std::max(im.nx, im.ny);
            }
            for (; s < cap; ++q) put(q, q, q);
        }
        for (Card& C : K) {
            CK(cudaSetDevice(C.dev)), CK(cudaDeviceSynchronize());
            const int* p = nullptr;
            if (!v.empty()) {
                if (!rpd[C.c]) CK(cudaMalloc((void**) &rpd[C.c], rph.size() * 4));
                CK(cudaMemcpy(rpd[C.c], rph.data(), rph.size() * 4, cudaMemcpyHostToDevice)), p = rpd[C.c];
            }
            CK(cudaMemcpyToSymbol(c_rp, &p, sizeof p));
        }
        CK(cudaSetDevice(K[0].dev));
    }
    const float* pic_row(int p) const {
        for (const q4e::Image& im : imgs) if (p >= im.cell && p < im.cell + im.n) return im.rows ? im.rows + (size_t) (p - im.cell) * N : nullptr;
        return nullptr;
    }
    void has_rows(const int* ids, int T, int p0) const {
        for (int t = 0; t < T; ++t) if (ids[t] >= q4e::IMAGE_TOK && !pic_row(p0 + t)) throw std::runtime_error("hy41: a picture's place at " + std::to_string(p0 + t) + " without its row");
    }
    void emb_row(int id, int p, uint16_t* o) const {   // a token's input in BF16
        if (id < q4e::IMAGE_TOK) { std::memcpy(o, (const uint16_t*) emb + (size_t) id * N, N * 2); return; }
        const float* r = pic_row(p);
        for (int i = 0; i < N; ++i) {
            uint32_t u;
            std::memcpy(&u, r + i, 4), o[i] = (uint16_t) ((u + 0x7fff + (u >> 16 & 1)) >> 16);
        }
    }
    // the reading path's buffers on card c, between two chunks: room for a picture's encoder
    uint8_t* lent_mem(Card& C) { return C.pool + ((size_t) C.ns + NTRANS - chunk_size(C, lent)) * HALF_EXP; }
    size_t lent_bytes(Card& C) { return chunk_size(C, lent) * HALF_EXP; }
    // tokens ids[0 .. T) at positions p0 ..; before: the two tokens before them (-1: none). next: the best token after each
    void window(const int* ids, int T, int p0, const int* before, int* next) {
        kv_need(std::min(a.ctx, p0 + T + DK));   // (the drafter writes up to DK rows behind them)
        ++seq, wT = T, wp = p0;
        const int abk = (int) (ab.i / 8 & 1);
        if (ab.v) *ab.v = ab.x[abk];
        const double ab0 = now_s();
        hist.assign(before, before + 2), hist.insert(hist.end(), ids, ids + T);
        for (int& x : hist) x = eg_id(x);
        has_rows(ids, T, p0);
        uint16_t e[N];
        for (int t = 0; t < T; ++t) {
            hpos[t] = p0 + t, emb_row(ids[t], p0 + t, e);
            for (int i = 0; i < N; ++i) hemb[(size_t) t * N + i] = bf(e[i]);
        }
        er_at = 0;
        for (auto& x : er_left) x = 4 * T;
        er_all = NPLE, t_win = now_s();
        in_window = true;
        crew([&](int i) {
            if (i < 2) launch(K[i]);
            else if (i < 4) { if (lim > 1) serve(K[i - 2]); }
            else if (lim > 1) {
                eg_part();
            }
        });
        in_window = false;
        if (laps == 2) tl_read();
        if (ab.v && ab.i++ % 8 && ab.i > 64) ab.t[abk].push_back((float) ((now_s() - ab0) * 1e3));   // (the first behind a change is left out)
        dlist = (p0 + T - 1) / KPOOL > TOPPOOL, wrote = now_s();
        for (int t = 0; t < T; ++t) next[t] = K[1].av[t] > K[0].av[t] ? K[1].am[t] + NVC : K[0].am[t];
    }
};
}   // namespace hy41
using namespace hy41;
#include "hy41_serve.cuh"

static Engine* g_e = nullptr;
static std::vector<int> tokens(const std::string& f) {   // int32: a count, then the ids
    FILE* x = std::fopen(f.c_str(), "rb");
    if (!x) throw std::runtime_error("no tokens in " + f);
    int n = 0;
    std::vector<int> v;
    if (std::fread(&n, 4, 1, x) == 1) v.resize(n), v.resize(std::fread(v.data(), 4, n, x));
    std::fclose(x);
    return v;
}
static double off(const std::vector<float>& a, const std::string& f, size_t n, double* worst = nullptr, size_t row = 0) {
    std::vector<float> b(n);
    FILE* x = std::fopen(f.c_str(), "rb");
    if (!x || std::fread(b.data(), 4, n, x) != n) { if (x) std::fclose(x); return -1; }
    std::fclose(x);
    double d = 0, s = 0, w = 0, rd = 0, rs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double q = (double) (a[i] - b[i]) * (a[i] - b[i]), r = (double) b[i] * b[i];
        d += q, s += r, rd += q, rs += r;
        if (row && (i + 1) % row == 0) w = std::max(w, std::sqrt(rd / rs)), rd = rs = 0;
    }
    if (worst) *worst = w;
    return std::sqrt(d / s);
}
static void arm(Engine& E) {
    g_e = &E;
    g_release = [] { g_e->release(); };
    for (int s : {SIGINT, SIGTERM, SIGHUP}) signal(s, [](int) { std::thread([] { quit_with(130); }).detach(); });
}
// hy41 --serve --native WEIGHTS_DIR [--max-context N] [--spec K: drafts of the drafter a window] [--lookup K]; the Engram table in HY41_ENGRAM;
// HY41_CHUNK: the prompt's chunks (8192; 0: windows of 8 tokens)
static int serve_main(int argc, char** argv) {
    const q4e::ServeArgs s = q4e::parse_serve_args(argc, argv);
    Args a;
    a.model = s.model, a.ctx = (s.max_ctx + 63) / 64 * 64, a.chunk = std::max(0, env_i("HY41_CHUNK", 16384)), a.slots = env_i("HY41_SLOTS", 0), a.layers = env_i("HY41_LAYERS", NL), a.draft = s.spec > 0;
    if (const char* e = std::getenv("HY41_ENGRAM")) a.engram = e;
    else throw std::runtime_error("hy41: HY41_ENGRAM names no table");
    Engine& E = *new Engine(a);   // (never taken down: an error must end the program, not wait for threads)
    arm(E);
    E.load(), E.ab_setup();
    Serve& S = *new Serve(E, s.spec, s.lookup);
    S.eos = {120025};
    S.park_setup(s.cache_mib);
    if (s.vision) E.then = [&S] { S.eyes.ready(); };
    E.idle_start();
    const int rc = q4e::serve(S, s);
    // straight out: the protocol's reader may still wait in stdin with its lock, which exit() would wait for
    quit_with(rc);
    return rc;
}
static bool options(Args& a, const std::vector<std::string>& argv) {
    for (int i = 1; i < (int) argv.size(); ++i) {
        const std::string k = argv[i];
        auto v = [&]() -> std::string { if (++i >= (int) argv.size()) { std::fprintf(stderr, "hy41: %s needs a value\n", k.c_str()); std::exit(1); } return argv[i]; };
        if (k == "--model") a.model = v();
        else if (k == "--engram") a.engram = v();
        else if (k == "--tokens") a.tokens = v();
        else if (k == "--ref") a.ref = v();
        else if (k == "--pictures") a.pics = v();
        else if (k == "--layers") a.layers = std::stoi(v());
        else if (k == "--n") a.n = std::stoi(v());
        else if (k == "--win") a.win = std::min(TW, std::max(1, std::stoi(v())));
        else if (k == "--gen") a.gen = std::stoi(v());
        else if (k == "--tail") a.tail = std::stoi(v());
        else if (k == "--ctx") a.ctx = (std::stoi(v()) + 63) / 64 * 64;
        else if (k == "--chunk") a.chunk = std::stoi(v());
        else if (k == "--slots") a.slots = std::stoi(v());
        else if (k == "--virtual") a.virt = true;
        else if (k == "--draft") a.draft = true;
        else if (k == "--check") a.check = true;
        else if (k == "--repl") a.repl = v();
        else { std::fprintf(stderr, "hy41: unknown %s\n", k.c_str()); return false; }
    }
    return true;
}
// --pictures: the records GENI reads; their places are the runs of PIC_ID in the tokens
static std::vector<q4e::Image> pictures(const std::string& f, std::vector<int>& t, std::vector<float>& rows) {
    std::vector<q4e::Image> v;
    std::vector<size_t> at;
    FILE* x = std::fopen(f.c_str(), "rb");
    if (!x) throw std::runtime_error("no pictures in " + f);
    size_t i = 0;
    for (int h[5]; std::fread(h, 4, 5, x) == 5;) {
        while (i < t.size() && t[i] != PIC_ID) ++i;
        at.push_back(rows.size()), rows.resize(rows.size() + (size_t) h[1] * N);
        if (h[4] != N || h[1] != h[2] * h[3] || i + (size_t) h[1] > t.size() || std::fread(&rows[at.back()], 4, (size_t) h[1] * N, x) != (size_t) h[1] * N) throw std::runtime_error("the pictures do not fit the tokens");
        q4e::Image im;
        im.cell = (int) i, im.n = h[1], im.nx = h[2], im.ny = h[3], v.push_back(im);
        for (int j = 0; j < h[1]; ++j, ++i) t[i] = q4e::IMAGE_TOK | (int) i;
    }
    std::fclose(x);
    for (size_t k = 0; k < v.size(); ++k) v[k].rows = &rows[at[k]];
    return v;
}
static void one(Engine& E, const Args& a) {   // a run of the tests: tokens read in chunks or windows, then written ones
        std::vector<int> t = tokens(a.tokens);
        if (a.n && (int) t.size() > a.n) t.resize(a.n);
        std::vector<float> pic_rows;
        E.set_images(a.pics.empty() ? std::vector<q4e::Image>{} : pictures(a.pics, t, pic_rows));
        const int n = (int) t.size();
        E.out_a.resize(NL), E.out_l.resize(NL);
        std::vector<int> nx(n + TW), all = {-1, -1};
        all.insert(all.end(), t.begin(), t.end());
        std::vector<float> lg;
        if (E.cold) {
            E.forget_rows();
            if (E.cold > 1) { const int k = E.keep; E.keep = 2, E.keep_table(), E.keep = k; }
            E.cold = 0;
        }
        E.kv_fit(n);   // (as the server does it: a longer run before gives its slots back)
        std::unique_ptr<ReadPower::Hold> more(new ReadPower::Hold(a.chunk ? n - a.tail : 0));
        const double t0 = now_s();
        int pc = 0;
        const int nc = a.chunk ? n - std::min(a.tail, n) : 0;   // --tail: so many tokens at the end in windows, deep in the context
        while (pc < nc) {
            const int T = std::min(std::min(a.chunk, E.chunk_max), nc - pc);
            nx[pc + T - 1] = E.chunk(&all[2 + pc], T, pc, &all[2 + pc] + T, nc - pc - T), pc += T;
        }
        const double t_read = now_s() - t0;
        more.reset();
        if (a.chunk) E.give_back(true);
        if (a.chunk) std::printf("%d tokens in chunks of %d: %.3f s, %.1f tok/s; copies %.1f a token, processor %.3f s, waited %.3f %.3f %.3f %.3f s for Engram rows\n", nc, std::min(a.chunk, E.chunk_max), t_read, nc / t_read, (double) E.K[0].fills / nc, E.K[0].t_cpu, E.t_er[0], E.t_er[1], E.t_er[2], E.t_er[3]);
        std::fill(E.t_er, E.t_er + NPLE, 0.);
        if (E.profile) { std::printf("ms a layer:"); for (int k = 0; k < 8; ++k) std::printf(" %s %.1f", E.PN[k], E.prof[k] * 1e3 / E.lim); std::printf("\n"); }
        if (a.chunk && E.x_pass) { std::printf("experts: %ld passes a layer, plan %.2f ms a layer, tiles of 128/64/32: %.1f/%.1f/%.1f a layer, %.1f %% full\n", E.x_pass / E.lim, E.plan_t * 1e3 / E.lim, 1. * E.x_place[0] / E.lim, 1. * E.x_place[1] / E.lim, 1. * E.x_place[2] / E.lim, 100. * E.x_pick / (128. * E.x_place[0] + 64. * E.x_place[1] + 32. * E.x_place[2])); E.x_pass = E.x_pick = 0, E.plan_t = 0, E.x_place[0] = E.x_place[1] = E.x_place[2] = 0; }
        if (E.profile > 1) { std::printf("others (ms a layer):"); for (auto& [n, t] : E.small_t) std::printf(" | %s %.1f", n.c_str(), t * 1e3 / E.lim), t = 0; std::printf("\n"); }
        if (E.profile > 1) for (int s = 0; s < 2; ++s) { std::printf(s ? "sparse (ms in all): " : "window (ms in all): "); const char* nm[11] = {"-", "q_b", "gate", "kb", "qrow", "scores", "values", "vb", "sig", "o", "softmax"}; for (int k = 1; k < 11; ++k) std::printf(" %s %.1f", nm[k], E.fine[s][k] * 1e3), E.fine[s][k] = 0; std::printf("\n"); }
        const double t2 = now_s(), kc = Engine::compaction();
        if (nc < n && nc) for (Card& C : E.K) C.hits = C.miss = C.fills = C.once = C.gsent = C.gright = C.wsent = C.wright = 0, C.t_cpu = 0;
        if (a.chunk && !a.ref.empty()) lg = E.logits_of(E.out_l[E.lim - 1], n);
        for (int p = pc; p < n; p += E.a.win) {
            const int T = std::min(E.a.win, n - p);
            E.window(&all[2 + p], T, p, &all[p], &nx[p]);
            if (!a.ref.empty() && E.lim == E.a.layers) {
                std::vector<float> h[2];
                for (int c = 0; c < NC; ++c) CK(cudaSetDevice(E.K[c].dev)), E.grab(E.K[c], E.K[c].lg, (size_t) T * NVC, h[c]);
                CK(cudaSetDevice(E.K[0].dev));
                for (int i = 0; i < T; ++i) for (int c = 0; c < NC; ++c) lg.insert(lg.end(), h[c].begin() + (size_t) i * NVC, h[c].begin() + (size_t) (i + 1) * NVC);
            }
        }
        const double dt = now_s() - (nc && nc < n ? t2 : t0);
        const int nw = nc < n ? n - nc : n;   // tokens in windows
        int same = 0;
        if (E.laps) {
            static const char* nm[E.NLAP] = {"engram", "hc", "q_a kv_a gate", "norms", "q_b", "k_b", "index", "scores", "comb", "v_b", "sigmoid", "o", "router down shared", "route", "gate up", "down", "shared down", "sum", "up", "join", "late", "guess", "jobs", "sg su", "d in", "d layers", "d head", "d slots"};
            std::printf("us a window and layer:");
            for (int k = 0; k < 28; ++k) std::printf(" %s %.0f,", nm[k], E.lap_t[k] * 1e6 / ((nw + E.a.win - 1) / E.a.win) / E.lim), E.lap_t[k] = 0;
            std::printf("\n");
        }
        if (nc < n) for (Card& C : E.K)
            E.cpu_print(C), std::printf("card %d: %.1f %% of the picks in VRAM, %.1f misses a window, %.1f copies (%.1f used once; ahead %.1f, %.0f %% right; into the caches %.1f, %.0f %%), processor %.2f ms a window, Engram rows after %.2f ms\n", C.c, 100.0 * C.hits / std::max(1l, C.hits + C.miss),
                        (double) C.miss * E.a.win / nw, (double) C.fills * E.a.win / nw, (double) C.once * E.a.win / nw, (double) C.gsent * E.a.win / nw, 100. * C.gright / std::max(1l, C.gsent), (double) C.wsent * E.a.win / nw, 100. * C.wright / std::max(1l, C.wsent), C.t_cpu * 1e3 * E.a.win / nw, E.t_eg * 1e3 * E.a.win / nw);
        for (int i = 0; i + 1 < n; ++i) same += nx[i] == t[i + 1];
        std::printf("%d tokens in windows of %d: %.3f s, %.2f ms a window; the next token was the best %d of %d times\n", nw, E.a.win, dt, dt * 1e3 / ((nw + E.a.win - 1) / E.a.win), same, n - 1);
        Engine::disturbed(kc);
        E.ab_print();
        if (!a.ref.empty()) {
            for (int il = 0; il < E.lim; ++il) {
                if (const char* d = std::getenv("HY41_DUMP"))
                    for (int j = 0; j < 2; ++j) {
                        const auto& v = j ? E.out_l[il] : E.out_a[il];
                        if (FILE* f = std::fopen((std::string(d) + (j ? "/l_out-" : "/attn_out-") + std::to_string(il) + ".bin").c_str(), "wb")) std::fwrite(v.data(), 4, v.size(), f), std::fclose(f);
                    }
                double w = 0;
                const double x = off(E.out_a[il], a.ref + "/attn_out-" + std::to_string(il) + ".bin", (size_t) n * N), y = off(E.out_l[il], a.ref + "/l_out-" + std::to_string(il) + ".bin", (size_t) n * DR, &w, DR);
                std::printf("layer %2d: attention %.2e, streams %.2e (worst token %.2e)\n", il, x, y, w);
            }
            if (const char* d = std::getenv("HY41_DUMP")) if (FILE* f = std::fopen((std::string(d) + "/logits.bin").c_str(), "wb")) std::fwrite(lg.data(), 4, lg.size(), f), std::fclose(f);
            std::vector<float> r((size_t) n * NV);
            FILE* f = std::fopen((a.ref + "/logits.bin").c_str(), "rb");
            if (f && std::fread(r.data(), 4, r.size(), f) == r.size() && lg.size() == r.size()) {
                double kl = 0, wk = 0;
                int top = 0;
                for (int i = 0; i < n; ++i) {
                    const float *p = &r[(size_t) i * NV], *q = &lg[(size_t) i * NV];
                    double zp = 0, zq = 0, mp = -1e30, mq = -1e30;
                    int bp = 0, bq = 0;
                    for (int j = 0; j < NV; ++j) { if (p[j] > mp) mp = p[j], bp = j; if (q[j] > mq) mq = q[j], bq = j; }
                    for (int j = 0; j < NV; ++j) zp += std::exp(p[j] - mp), zq += std::exp(q[j] - mq);
                    double k = 0;
                    for (int j = 0; j < NV; ++j) { const double lp = p[j] - mp - std::log(zp); k += std::exp(lp) * (lp - (q[j] - mq - std::log(zq))); }
                    kl += k, wk = std::max(wk, k), top += bp == bq;
                }
                std::printf("logits against the reference: KL %.2e (worst %.2e), the same best token %d of %d\n", kl / n, wk, top, n);
            }
            if (f) std::fclose(f);
        }
        if (a.gen) {
            int cur = nx[n - 1];
            std::vector<int> g;
            for (Card& C : E.K) C.hits = C.miss = C.fills = C.once = C.gsent = C.gright = C.wsent = C.wright = 0, C.t_cpu = 0;
            const double t1 = now_s(), kg = Engine::compaction();
            double cw[TW + 1] = {0, 25, 34, 43, 52, 61, 70, 79, 88}, cd = 6, tw = 0, td = 0;   // ms: a window of k tokens, a round of drafts
            long nw = 0, off_[DK] = {}, ok_[DK] = {}, calls = 0;
            double sure_[DK] = {};
            int row = a.chunk || E.a.win == 1 ? 0 : (n - 1) % E.a.win;
            all.push_back(cur), g.push_back(cur);
            const int kmax = env_i("HY41_DRAFTS", DK);
            const bool fixed = env_i("HY41_DRAFTS_ALL", 0);
            while ((int) g.size() < a.gen && n + (int) g.size() + TW < a.ctx) {
                const int p = n + (int) g.size() - 1;
                int d[TW] = {}, nd = 0, k = 0;
                float su[TW];
                double t2 = now_s();
                if (a.draft) {
                    nd = E.draft(all.back(), p, row, E.block_len(kmax), d, su);
                    double e = 1, ch = 1, best = 1 / cw[1];
                    for (int i = 1; i <= nd; ++i) { ch *= su[i - 1], e += ch; if (e / cw[i + 1] > best) best = e / cw[i + 1], k = i; }
                    if (fixed) k = nd;
                    E.block_took(k, nd);
                    const double t3 = now_s();
                    td += t3 - t2, cd += 0.05 * ((t3 - t2) * 1e3 - cd), t2 = t3;
                }
                for (int i = 0; i < k; ++i) all.push_back(d[i]);
                int nn[TW];
                E.window(&all[2 + p], 1 + k, p, &all[p], nn);
                const double dt = now_s() - t2;
                tw += dt, ++nw, calls += 1 + k, cw[1 + k] += 0.05 * (dt * 1e3 - cw[1 + k]);
                int acc = 0;
                while (acc < k && nn[acc] == d[acc]) ++acc;
                for (int i = 0; i < k && i <= acc; ++i) ++off_[i], ok_[i] += i < acc, sure_[i] += su[i];
                all.resize(2 + p + 1 + acc);
                for (int i = 0; i < acc; ++i) g.push_back(d[i]);
                all.push_back(nn[acc]), g.push_back(nn[acc]), row = acc;
            }
            const double d = now_s() - t1;
            std::printf("%ld windows, %.2f tokens each, %.2f ms; drafts %.2f ms a round\n", nw, (double) calls / std::max(1l, nw), tw * 1e3 / std::max(1l, nw), td * 1e3 / std::max(1l, nw));
            if (a.draft) { std::printf("drafts that stood:"); for (int i = 0; i < DK; ++i) if (off_[i]) std::printf(" %ld/%ld (expected %.0f)", ok_[i], off_[i], sure_[i]); std::printf("\nms a window:"); for (int i = 1; i <= TW; ++i) std::printf(" %.1f", cw[i]); std::printf("\n"); }
            std::printf("%d tokens written: %.2f tok/s\n", (int) g.size(), g.size() / d);
            Engine::disturbed(kg);
            for (Card& C : E.K)
                E.cpu_print(C), std::printf("card %d: %.1f %% of the picks in VRAM, %.1f misses a token, %.1f copies (%.1f used once; ahead %.1f, %.0f %% right; into the caches %.1f, %.0f %%), processor %.2f ms a token\n", C.c, 100.0 * C.hits / std::max(1l, C.hits + C.miss), (double) C.miss / g.size(),
                            (double) C.fills / g.size(), (double) C.once / g.size(), (double) C.gsent / g.size(), 100. * C.gright / std::max(1l, C.gsent), (double) C.wsent / g.size(), 100. * C.wright / std::max(1l, C.wsent), C.t_cpu * 1e3 / g.size());
            std::printf("ids:");
            for (int x : g) std::printf(" %d", x);
            std::printf("\n");
        }
}
int main(int argc, char** argv) {
    // memory from the thread's own node, as by default; but with a policy of our own Linux no longer unmaps pages now and then to see which node uses them
    if (env_i("HY41_LOCAL", 1)) syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0);
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // (or the first chunk pays for loading the kernels)
    ReadPower::get().at_start();   // (a limit left raised by an engine killed while it read goes back)
    if (q4e::wants_serve(argc, argv)) {
        try {
            return serve_main(argc, argv);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what()), std::fprintf(stderr, "%s\n", e.what());
            quit_with(1);
        }
    }
    Args a;
    if (!options(a, std::vector<std::string>(argv, argv + argc))) return 1;
    try {
        Engine& E = *new Engine(a);   // (as in serve_main: an error must end the program)
        arm(E);
        E.load(), E.ab_setup(), E.idle_start();
        if (a.repl.empty()) one(E, a);
        else {   // a line: the options of one run (as on the command line), "set NAME VALUE", "ab NAME A B" or "VIS PIXELS OUT"
            Eyes eyes{E};
            std::ifstream f(a.repl);
            for (std::string line; std::getline(f, line);) {
                std::istringstream q(line);
                std::vector<std::string> w;
                for (std::string x; q >> x;) w.push_back(x);
                if (w.empty() || w[0][0] == '#') continue;
                std::printf("> %s\n", line.c_str());
                if (w[0] == "set" && w.size() == 3) { if (int* p = E.lever(w[1])) *p = std::stoi(w[2]); else setenv(w[1].c_str(), w[2].c_str(), 1); continue; }
                if (w[0] == "VIS" && w.size() == 3) { std::printf("%s\n", eyes.command("VIS " + w[1] + "\t" + w[2]).c_str()), std::fflush(stdout); continue; }
                if (w[0] == "learn" && w.size() == 2) { E.learn_save(w[1]); continue; }
#ifdef HY41_STAMPS
                if (w[0] == "stamps" && w.size() == 2) {   // stamps NAME: both cards' lists into NAME.0 and NAME.1 (t ns, id, x; the host's have ids from 100), then empty them
                    for (int c = 0; c < 2; ++c) {
                        Card& C = E.K[c];
                        CK(cudaSetDevice(C.dev)), CK(cudaDeviceSynchronize());
                        unsigned n = 0;
                        const unsigned zero = 0;
                        CK(cudaMemcpyFromSymbol(&n, st_n, 4)), n = std::min(n, (unsigned) STAMPS);
                        std::vector<Stamp> v(n);
                        if (n) CK(cudaMemcpyFromSymbol(v.data(), st_log, n * sizeof(Stamp)));
                        CK(cudaMemcpyToSymbol(st_n, &zero, 4));
                        for (auto& h : C.hs_log.v) v.push_back({(unsigned long long) h.first, h.second.first, h.second.second});
                        C.hs_log.v.clear();
                        std::ofstream((w[1] + "." + std::to_string(c)).c_str(), std::ios::binary).write((const char*) v.data(), v.size() * sizeof(Stamp));
                    }
                    continue;
                }
#endif
                if (w[0] == "ab" && w.size() == 4) { setenv("HY41_AB", (w[1] + ":" + w[2] + ":" + w[3]).c_str(), 1); continue; }
                Args b = a;
                b.n = b.gen = b.chunk = 0, b.win = 1, b.ref.clear();
                w.insert(w.begin(), "");
                if (!options(b, w)) break;
                E.a.win = b.win, E.a.chunk = b.chunk, E.a.ref = b.ref;
                for (Card& C : E.K) C.hits = C.miss = C.fills = C.once = C.gsent = C.gright = C.wsent = C.wright = 0, C.t_cpu = 0;
                E.t_eg = 0, std::fill(E.lap_t, E.lap_t + E.NLAP, 0.), std::fill(E.prof, E.prof + 8, 0.), E.out_a.clear(), E.out_l.clear();
                E.ab_setup();
                one(E, b);
                if (unsetenv("HY41_AB"); E.ab.v) *E.ab.v = E.ab.was, E.ab.v = nullptr;
                std::fflush(stdout);
            }
        }
        std::fflush(stdout);
        quit_with(0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        quit_with(1);
    }
}
