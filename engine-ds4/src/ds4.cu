// ds4.cu (22 Dec 2026): engine-ds4, our own engine for DeepSeek V4 Flash (284B, UD-Q2_K_XL) on two Tesla P100. Built on what q4e
// (Qwen4) and m5n (Mistral 5 Nano) taught us: every layer runs on both cards, a card computes 32 of the 64 heads, 4 of the 8 output
// groups, half of every feed-forward's hidden units and half of the output vocabulary; partial sums meet twice a layer (card 0's +
// card 1's on both: the same bits). The experts (89 GB) live as one half a card in page-locked RAM and in the card's VRAM slots
// under an LRU that takes the same decisions on both cards. Expert products run in FP16 pairs (m5n's trick), sums in FP32.
//   ds4 --model V4.gguf --tokens tokens.bin [--dump DIR --names a,b] [--gen N] [--ctx C] [--win T] [--chunk TC] [--layers N] [--slots S]
//       [--virtual] [--check] [--runs "tok=F dump=DIR names=a,b win=T chunk=C gen=N cpu=0|1 cpu_ms=X pcie_ms=X fill=K spec=T share=X cold=1 tail=N at=P; ..."]
//   ds4 --serve --native V4.gguf [--max-context N] [--lookup K]     (ds4_serve.cuh)
#include "ds4_cpu.hpp"
#include "ds4_cpub.hpp"
#include "ds4_ram.hpp"
#include "ds4_quant.hpp"
#include "ds4_power.hpp"
#include "ds4_kern.cuh"
#include "ds4_pf.cuh"
#ifdef DS41
#include "ds41_kern.cuh"
#endif

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <signal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Page-locking or freeing tens of GB in one call keeps the NVIDIA driver to itself for seconds; whoever watches the cards meanwhile
// (nvidia-smi, a thermal watchdog) waits and may take it for a fault (22 Dec 2026: a watchdog with a 2 s limit stopped a machine's cards
// that way). So the experts' RAM comes and goes in blocks with pauses, on every way out: g_release gives it back, once
static void (*g_release)() = nullptr;
static void quit_with(int rc) {
    static std::atomic<bool> once{false};
    if (once.exchange(true)) for (;;) pause();
    // a thread that crashed inside the driver's library may hold its lock for good: then the process ends without giving the RAM back
    std::thread([rc] { std::this_thread::sleep_for(std::chrono::seconds(60)), std::_Exit(rc); }).detach();
    ds4::ReadPower::get().end();
    if (g_release) g_release();
    std::fflush(stdout), std::fflush(stderr);
    std::_Exit(rc);
}
// a crash: the thread that waits for signals gives the RAM back, the crashed one stays where it is
static std::atomic<int> g_crash{0};
static void on_crash(int sig) {
    if (g_crash.exchange(sig) == 0) {
        const char m[] = "ds4: crashed, giving the RAM back\n";
        if (write(2, m, sizeof m - 1) < 0) {}
        kill(getpid(), SIGTERM);
    }
    for (;;) pause();
}
static inline void ck_(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "ds4: CUDA %s at %s:%d: %s\n", cudaGetErrorString(e), file, line, what);
    quit_with(2);
}
#define CK(x) ck_((x), #x, __FILE__, __LINE__)
#ifndef DS4_ARCH
#define DS4_ARCH 60   // build.sh's ARCH: the cards the engine is built for
#endif

namespace ds4 {
using q4e::GgufMin;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int env_i(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }

static int g_threads = 8;
static void par_for(int n, const std::function<void(int)>& f) {
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    const int nt = std::min(g_threads, n);
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&] { for (int k; (k = next.fetch_add(1)) < n;) f(k); });
    for (auto& t : th) t.join();
}

constexpr int SMS = 56;  // a P100's shader modules
constexpr int TW = V41 ? 3 : 4;   // the longest window of the small path (V4.1: an exchange of 3 tokens fills a page)

// ------------------------------------------------------------------ dense matrices
struct Q8 {
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    int rows = 0, cols = 0;
    uint4* n5 = nullptr;                          // or the file's Q5_K at 6 bits a weight (ds4_quant.hpp's q5_row): nibbles, fifth bits, steps and minima
    uint32_t *h5 = nullptr, *m5 = nullptr;
};
struct Part { const GTensor* t; int r0, nr, c0, nc; };   // rows [r0, r0 + nr) x columns [c0, c0 + nc) of a tensor (matrices one behind the other: all their rows)
struct HQ8 {
    int rows = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<uint16_t> s;
    std::vector<uint8_t> n5;
    std::vector<uint32_t> h5, m5;
};
// the parts one under another in Q8_0: a Q8_0 tensor's blocks as they are, others requantized
static HQ8 make_q8(const std::vector<Part>& ps) {
    HQ8 h;
    h.cols = ps[0].nc;
    for (auto& p : ps) h.rows += p.nr;
    h.q.assign((size_t) h.rows * h.cols, 0), h.s.assign((size_t) h.rows * h.cols / 32, 0);
    int at = 0;
    for (auto& p : ps) {
        const GTensor& t = *p.t;
        const int tr = (int) (t.ne[1] * t.ne[2]), tc = (int) t.ne[0];
        if (p.nc != h.cols || p.r0 < 0 || p.c0 < 0) throw std::runtime_error("ds4: the shape of " + t.name);
        const int nr_real = std::max(0, std::min(p.nr, tr - p.r0));
        const int nc_real = std::max(0, std::min(p.nc, tc - p.c0));
        if (nr_real && nc_real) {
            const int step = 64;
            par_for((nr_real + step - 1) / step, [&](int k) {
                const int bl = q4e::gtype_info(t.type).block, c0 = p.c0 / bl * bl, nx = (p.c0 + nc_real - c0 + bl - 1) / bl * bl;   // whole blocks (V4.1's halves are cut inside one)
                std::vector<float> xb((size_t) nx);
                const float* x = xb.data() + (p.c0 - c0);
                for (int r = k * step; r < std::min(nr_real, (k + 1) * step); ++r) {
                    const uint8_t* row = t.data + (size_t) (p.r0 + r) * t.row_bytes();
                    int8_t* q = h.q.data() + (size_t) (at + r) * h.cols;
                    uint16_t* s = h.s.data() + (size_t) (at + r) * (h.cols / 32);
                    if (t.type == q4e::G_Q8_0) {
                        row += (size_t) p.c0 / 32 * 34;
                        for (int b = 0; b < nc_real / 32; ++b, row += 34) std::memcpy(s + b, row, 2), std::memcpy(q + 32 * b, row + 2, 32);
                    } else {
                        const q4e::GTypeInfo ti = q4e::gtype_info(t.type);
                        dequant(t.type, row + (size_t) (c0 / ti.block) * ti.bytes, xb.data(), nx);
                        for (int b = 0; b < nc_real / 32; ++b) q8_block(x + 32 * b, q + 32 * b, s + b);
                    }
                }
            });
        }
        at += p.nr;
    }
    return h;
}
// the same, but parts that are all Q5_K keep their weights: 6 bits instead of 8.5 (DS4_Q5=0, and the default of an sm_60 build: requantized to Q8_0 as well)
static HQ8 make_dense(const std::vector<Part>& ps) {
    static const bool on = env_i("DS4_Q5", DS4_ARCH != 60) != 0;
    bool all = on;
    for (auto& p : ps) all = all && p.t->type == q4e::G_Q5_K && p.nc == ps[0].nc && p.nc % 32 == 0 && p.c0 % 32 == 0;
    if (!all) return make_q8(ps);
    HQ8 h;
    h.cols = ps[0].nc;
    for (auto& p : ps) h.rows += p.nr;
    const size_t nb = (size_t) h.cols / 32, pad = ((size_t) h.rows + 7) / 8 * 8;   // (whole warps read whole groups of rows)
    h.n5.assign(pad * nb * 16, 0), h.h5.assign(pad * nb, 0), h.m5.assign(pad * nb, 0);
    size_t at = 0;
    for (auto& p : ps) {
        const GTensor& t = *p.t;
        if (p.r0 + p.nr > t.ne[1] * t.ne[2] || p.c0 + p.nc > t.ne[0]) throw std::runtime_error("ds4: the shape of " + t.name);
        par_for((p.nr + 63) / 64, [&](int k) {
            for (int r = 64 * k; r < std::min(p.nr, 64 * k + 64); ++r) {
                const size_t o = (at + (size_t) r) * nb;
                q5_row(t.data + (size_t) (p.r0 + r) * t.row_bytes(), p.c0, p.nc, h.n5.data() + o * 16, h.h5.data() + o, h.m5.data() + o);
            }
        });
        at += (size_t) p.nr;
    }
    return h;
}

// rows [r0, r0 + nr) of a Q4_K tensor for k_mvk: the nibbles in its order, a block's step and minimum multiplied out
struct Q4 {
    uint4* q = nullptr;
    uint32_t* s = nullptr;
    int rows = 0, cols = 0;
};
struct HQ4 {
    int rows = 0, cols = 0;
    std::vector<uint8_t> q;
    std::vector<uint32_t> s;
};
static HQ4 make_q4(const GTensor& t, int r0, int nr) {
    HQ4 h;
    h.rows = nr, h.cols = (int) t.ne[0];
    const size_t nb = (size_t) h.cols / 32, pad = ((size_t) nr + 7) / 8 * 8;   // (whole warps read whole groups of rows)
    h.q.assign(pad * nb * 16, 0), h.s.assign(pad * nb, 0);
    par_for((nr + 63) / 64, [&](int k) {
        for (int r = 64 * k; r < std::min(nr, 64 * k + 64); ++r) {
            const uint8_t* p = t.data + (size_t) (r0 + r) * t.row_bytes();
            for (size_t sb = 0; sb < nb / 8; ++sb, p += 144) {   // f16 d, dmin; 8 steps and 8 minima of 6 bits in 12 bytes; 256 nibbles
                uint16_t d[2];
                std::memcpy(d, p, 4);
                const float ds = h2f(d[0]), dm = h2f(d[1]);
                const uint8_t* qs = p + 16;
                for (int b = 0; b < 8; ++b) {
                    uint8_t ls, lm;
                    scale_min_k4(b, p + 4, ls, lm);
                    h.s[(size_t) r * nb + sb * 8 + (size_t) b] = (uint32_t) f2h(ds * (float) ls) | (uint32_t) f2h(dm * (float) lm) << 16;
                    uint8_t* o = h.q.data() + ((size_t) r * nb + sb * 8 + (size_t) b) * 16;
                    for (int i = 0; i < 32; ++i) {   // blocks of 64 weights: the first 32 in the low nibbles
                        const int v = (qs[b / 2 * 32 + i] >> (b & 1 ? 4 : 0)) & 15;
                        o[i / 8 * 4 + (i & 3)] |= (uint8_t) (v << (i & 4));
                    }
                }
            }
        }
    });
    return h;
}

struct Layer {
    int ratio = 0, cw = 0;   // the compressor's ratio and width
    int cr = 0, crows = 0;   // the ratio of the blocks this layer makes (V4: every layer its own; V4.1: four layers make them, the others read theirs), its rings' rows
    bool lists = false;      // it picks blocks (V4.1: for itself and the layers up to the next one that does)
    int cand = 0;            // V4.1: 1: its scores name the candidates of the later lists, 2: its list is one of those
    int eg = -1;             // V4.1: its place among the layers with Engram rows
    Q8 ekv;
    float *egate = nullptr, *ik41 = nullptr;
    bool hash = false;
    Q8 aw, qb, oa, ob, iqb, sgu, sdn;
    float *afn = nullptr, *abase, *ascale, *anorm, *ffn, *fbase, *fscale, *fnorm;
    float *qn, *kn, *sink, *ape = nullptr, *cn = nullptr, *iape = nullptr, *icn = nullptr, *iproj = nullptr, *bias = nullptr, *freq;
    uint16_t* gate = nullptr;
    HalfFmt fmt;
    ExpMat G, U, D;
    int cls = 0;       // its slot pool
    // the conversation: the raw K = V ring, the compressed rows, the compressors' rings
    __half *raw = nullptr, *comp = nullptr, *icomp = nullptr;
    float *ck = nullptr, *cs = nullptr, *ik = nullptr, *is = nullptr;
};
constexpr int NPOOL = 3;   // slot pools: the commonest half size, the largest of the rest, the draft head's
// the expert slots, the same on both cards: an LRU a pool (a pool a slot size), kept by card 0's host thread
struct Cache {
    struct Pool {
        size_t bytes = 0;
        int n = 0, head = -1, tail = -1;   // head: the least recently used
        std::vector<int> prev, next, owner, fill;   // fill: the background copy that fills the slot (its number), -1: filled
    };
    std::vector<Pool> pools;
    std::vector<int> slot;   // [layer * ne + e] -> its slot, -1: none
    std::vector<uint32_t> seen;   // [layer * ne + e] the window of its last pick
    std::vector<float> heat;      // [layer * ne + e] its picks, those before the last prompt chunks counted less
    long hits = 0, misses = 0, cpu = 0, fills = 0;
    void init(Pool& p, size_t bytes, int n) {
        p.bytes = bytes, p.n = n;
        p.prev.assign((size_t) n, -1), p.next.assign((size_t) n, -1), p.owner.assign((size_t) n, -1), p.fill.assign((size_t) n, -1);
        for (int i = 0; i < n; ++i) p.prev[(size_t) i] = i - 1, p.next[(size_t) i] = i + 1 < n ? i + 1 : -1;
        p.head = n ? 0 : -1, p.tail = n - 1;
    }
    void touch(Pool& p, int i) {
        if (p.tail == i) return;
        const int a = p.prev[(size_t) i], b = p.next[(size_t) i];
        (a >= 0 ? p.next[(size_t) a] : p.head) = b;
        p.prev[(size_t) b] = a;
        p.prev[(size_t) i] = p.tail, p.next[(size_t) i] = -1, p.next[(size_t) p.tail] = i, p.tail = i;
    }
    // slot i goes to expert id
    void give(Pool& p, int i, int id) {
        if (p.owner[(size_t) i] >= 0) slot[(size_t) p.owner[(size_t) i]] = -1;
        p.owner[(size_t) i] = id, p.fill[(size_t) i] = -1, slot[(size_t) id] = i;
    }
    void by_heat() {   // the coldest slots go first from here on
        for (Pool& p : pools) {
            std::vector<int> o;
            for (int i = p.head; i >= 0; i = p.next[(size_t) i]) o.push_back(i);
            auto h = [&](int i) { return p.owner[(size_t) i] < 0 ? -1.f : heat[(size_t) p.owner[(size_t) i]]; };
            std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return h(x) < h(y); });
            for (int i : o) touch(p, i);
        }
    }
    // the least recently used slot goes to expert id (most recently used now)
    int take(int cls, int id) {
        Pool& p = pools[(size_t) cls];
        const int i = p.head;
        if (i < 0) throw std::runtime_error("ds4: a slot pool is empty");
        give(p, i, id), touch(p, i);
        return i;
    }
};
// what card 0's thread decided for a window's experts in a layer
struct Plan {
    int nready = 0, njobs = 0;                 // jobs [0, nready): in their slots; [nready, njobs): after this layer's copies
    struct Copy { int cls, slot, e; };
    std::vector<Copy> now, later;              // copies the layer waits for; copies for the next windows
    std::vector<Copy> early;                   // copies on their way before the picks are known (Engine::early)
    int ng = 0, gs[TW * TK];                   // the picks they were guessed from
    std::vector<int> waits;                    // background copies a job needs
    struct J { int cls, slot, pick; };
    std::vector<J> jobs;
    int ncpu = 0;
};

// what a chunk of a prompt needs on a card besides the window's buffers
constexpr int NSBMAX = 8;
static const int BX = std::min(NEMAX, std::max(8, env_i("DS4_PF_GROUP", 16)));          // experts a group: a launch's last blocks leave the card half idle, so big ones
static const int NSB = std::min(NSBMAX, std::max(2, env_i("DS4_PF_BUFS", 6)));   // staging buffers (each a group's halves that have no slot)
struct Pf {
    int TC = 0, TA = 0, TI = 0;       // the longest chunk; the attention's and the indexer's tokens at a time
    cublasHandle_t cb = nullptr;
    float* w32 = nullptr;             // the router's rows
    std::vector<std::vector<char>> off;   // [job] the CPU's experts of layer gl, as far as they are chosen; the jobs whose picks are on their way
    int gl = 0, can = 0;
    float *fn = nullptr, *ffn = nullptr;   // the attention's and the FFN's 24 mixes as plain rows
    __half* x16 = nullptr;
    float *qa = nullptr, *mx = nullptr;   // the queries as f16 pairs, their scores' largest values
    float *xs = nullptr;              // the f16 rows' powers of two
    __half *qh = nullptr, *ih = nullptr;   // the queries' low-rank rows [T][1024], the indexer's queries [TI][64 x 128], in f16
    float *qs = nullptr, *is16 = nullptr;  // their powers of two
    float *emb = nullptr;
    __half *raw = nullptr;            // [WIN + TC][512]
    float *ck = nullptr, *cs = nullptr, *ik = nullptr, *is = nullptr;   // [128 + TC] rows
    __half *hv = nullptr, *eh = nullptr;
    __half *ey = nullptr;             // [PB][4096], the products as they are
    uint8_t* fix = nullptr;
    // the experts' lists: page-locked, copied to the card a layer at a time
    uint8_t *harena = nullptr, *darena = nullptr;
    size_t arena = 0;
    int* hsel = nullptr;
    uint8_t* stage = nullptr;
    size_t stage_b = 0;
    cudaStream_t cps = nullptr;
    cudaEvent_t ev_c[NSBMAX], ev_d[NSBMAX];
    long qc = 0, qd = 0;              // groups copied / computed so far
    cudaStream_t px = nullptr, dn = nullptr, up = nullptr;   // beside the compute: rows to the other card, inputs to the CPU, its sums back
    cudaEvent_t ev_p;
    static constexpr int SMAX = 64;   // at most this many slices
    cudaEvent_t ev_h[2][SMAX], ev_t[SMAX], ev_q[SMAX], ev_l[SMAX], ev_b[SMAX];   // on px: a slice's parts (attention, FFN), its rows, its blocks, its lists, the FFN's inputs
    uint8_t* x8 = nullptr;            // the FFN's inputs as bytes, their steps
    float* x8s = nullptr;
    __half* yd = nullptr;             // the CPU's sums of this card's tokens, slice behind slice
    int* yr = nullptr;                // the tokens' rows in them
    cudaEvent_t ev_x[SMAX], ev_y[SMAX], ev_yc[SMAX];   // a job's inputs have left; a slice's sums are here, are used
    // two lanes: streams with buffers of their own for what a slice (or a group of experts) needs only for a moment. A launch's last blocks leave the card half empty,
    // and the next one on the same stream waits for them; one on the other stream moves in (bench/mb_two.cu)
    struct Lane {
        cudaStream_t s = nullptr;
        float *q, *iq, *score, *S, *qa, *mx, *lo, *xs, *is16;
        unsigned* cand;
        __half *x16, *ih, *hv, *eh, *ey;
    } ln[2];
    cudaEvent_t ev_r[SMAX], ev_f[SMAX], ev_s[SMAX], ev_i, ev_g, ev_m[2], ev_e, ev_n, ev_o[2], ev_a;   // a slice's rows; its blocks; its picks are on the host; what a layer's attention, its FFN begin with; the lanes meet; sums; parts sent
};

// where the time goes (DS4_PROF=1 or prof=1 in --runs): an event after every step of the compute stream. A step's time runs from the
// event before it to its own, so a card that waits (for its picks on the host, for PCIe, for the other card, for the next launch) shows it.
// A chunk's two lanes (Pf::Lane): time in which both have work counts half for each, and a step that waits counts only while the other lane has none
struct Prof {
    struct M { const char* n; int k; cudaEvent_t e; int lane = 0, il = 0; };
    int il = 0, card = 0;   // the layer (DS4_PF_TRACE=il: the steps of two one by one)
    struct C { cudaEvent_t a, b; double bytes; };
    struct T { double ms[3] = {}, alone = 0; long n = 0; };
    std::vector<M> m;
    std::vector<C> copies;
    std::vector<cudaEvent_t> pool;
    size_t used = 0;
    std::map<std::string, T> t;
    double copy_ms = 0, copy_b = 0, all = 0, both = 0;
    long rounds = 0;
    static bool waits(const std::string& n) { return n.find("wait") != n.npos || n.find("copy") != n.npos || n.find("host") != n.npos || n.find("CPU's") != n.npos; }
    void lanes() {
        std::vector<std::pair<double, const M*>> l[2];   // the ends of its steps, one behind the other
        float ms;
        for (const M& x : m) CK(cudaEventElapsedTime(&ms, m[0].e, x.e)), l[x.lane].push_back({ms, &x});
        static const int tr = env_i("DS4_PF_TRACE", -1);
        for (int k = 0; k < 2 && tr >= 0; ++k)
            for (size_t i = 1; i < l[k].size(); ++i) if (const int y = l[k][i].second->il; y == tr || y == tr + 1) std::fprintf(stderr, "trace %d %d %d %9.2f %7.2f %s\n", y, card, k, l[k][i - 1].first, l[k][i].first - l[k][i - 1].first, l[k][i].second->n);
        double at = 0;
        for (size_t i[2] = {0, 0}; i[0] < l[0].size() || i[1] < l[1].size();) {
            const M* x[2];
            double end = 1e30;
            for (int k = 0; k < 2; ++k) x[k] = i[k] < l[k].size() ? l[k][i[k]].second : nullptr, end = x[k] ? std::min(end, l[k][i[k]].first) : end;
            const double dt = std::max(0., end - at);
            const bool b[2] = {x[0] && !waits(x[0]->n), x[1] && !waits(x[1]->n)};
            for (int k = 0; k < 2; ++k) if (b[k] || (!b[0] && !b[1] && x[k] && (!k || !x[0]))) t[x[k]->n].ms[x[k]->k] += b[0] && b[1] ? dt / 2 : dt, t[x[k]->n].alone += b[0] && b[1] ? 0 : dt;
            both += b[0] && b[1] ? dt : 0, all += dt, at = std::max(at, end);
            for (int k = 0; k < 2; ++k) while (i[k] < l[k].size() && l[k][i[k]].first <= at) ++t[l[k][i[k]].second->n].n, ++i[k];
        }
    }
    cudaEvent_t event(cudaStream_t s) {
        if (used == pool.size()) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDefault)), pool.push_back(e); }
        CK(cudaEventRecord(pool[used], s));
        return pool[used++];
    }
    void collect() {   // the streams are done
        float ms;
        bool two = false;
        for (const M& x : m) two |= x.lane;
        if (two) lanes();
        else for (size_t i = 1; i < m.size(); ++i) {
            CK(cudaEventElapsedTime(&ms, m[i - 1].e, m[i].e));
            T& x = t[m[i].n];
            x.ms[m[i].k] += ms, ++x.n, all += ms;
        }
        for (const C& c : copies) CK(cudaEventElapsedTime(&ms, c.a, c.b)), copy_ms += ms, copy_b += c.bytes;
        m.clear(), copies.clear(), used = 0, ++rounds;
    }
    void print(const char* what, const int* layers) {
        if (!rounds) return;
        const double r = 1.0 / (double) rounds;
        std::fprintf(stderr, "ds4: profile of %s: %ld rounds of %.2f ms; copies to the card %.2f ms, %.1f MB, %.1f GB/s\n", what, rounds, all * r, copy_ms * r, copy_b * r / 1e6,
                     copy_ms > 0 ? copy_b / copy_ms / 1e6 : 0.0);
        if (both > 0) std::fprintf(stderr, "both lanes at work: %.2f ms\n", both * r);
        std::fprintf(stderr, "%-24s %9s %6s %8s %9s   ms a layer: %8s %8s %8s%s\n", "step", "ms", "%", "times", "us each", "raw", "sparse", "far", both > 0 ? "    alone" : "");
        std::vector<std::pair<double, std::string>> o;
        for (auto& x : t) o.push_back({-(x.second.ms[0] + x.second.ms[1] + x.second.ms[2]), x.first});
        std::sort(o.begin(), o.end());
        for (auto& x : o) {
            const T& y = t[x.second];
            std::fprintf(stderr, "%-24s %9.3f %6.1f %8.1f %9.1f               ", x.second.c_str(), -x.first * r, -x.first / all * 100, y.n * r, -x.first * 1e3 / y.n);
            for (int k = 0; k < 3; ++k) std::fprintf(stderr, " %8.3f", layers[k] ? y.ms[k] * r / layers[k] : 0.0);
            if (both > 0) std::fprintf(stderr, " %8.1f", y.alone * r);
            std::fprintf(stderr, "\n");
        }
        t.clear(), copy_ms = copy_b = all = both = 0, rounds = 0;
    }
};

struct Rows {   // the buffers a row of which belongs to a token (DS4_ROWS: their sizes for T tokens, A at a time in the attention)
    float *st, *rs, *mix, *hw, *x, *xs, *ay, *qr, *q, *iq, *iw, *score, *S, *ao, *lo, *part, *recv[NC][2], *logit, *wsel, *gu, *sh;
    __half* xh;
    int *sel, *list;
    unsigned *cand, *cbits;
};
struct Card : Rows {
    Rows win{}, big{};      // a window's (TW rows) and a chunk's: in use is the copy in the base
    size_t big_b = 0;       // what the longest chunk needs on the card, bytes (Rows and Pf)
    uint8_t* bigp = nullptr;   // its own memory, if it does not borrow slots
    int c = 0, dev = 0;
    Pf pf;
    Prof pr;
    bool prof = false;
    int kind = 0;   // the layer's: 0 raw, 1 sparse (every 4th), 2 far (every 128th)
    int ln = 0;     // the lane in use (Pf::Lane)
    void mark(const char* n) { if (prof) pr.m.push_back({n, kind, pr.event(s), ln, pr.il}); }
    cudaStream_t s = nullptr;
    size_t vram = 0;
    std::vector<Layer> L;
    ExpTab tab{};
    uint8_t* pool[NPOOL] = {};     // the slots of each size
    static constexpr int EB = 64;
    std::vector<uint8_t*> hblk;   // this card's halves in page-locked RAM, EB experts of a layer a block
    int nblk = 0;                 // blocks a layer
    std::vector<uint8_t*> hat;    // [layer][expert] where its half lies
    uint8_t* half(int il, int e) const { return hat[(size_t) il * NEMAX + e]; }
    // output
    float *ofn = nullptr, *obase, *oscale, *onorm;
    Q4 out4;
    Q8 out;
    // the window's buffers
    float *ey, *lg, *am;
    __half* eh;
    cudaEvent_t ev_x[2], ev_r, ev_u, ev_n, ev_a, ev_b, ev_g, ev_g0, ev_d;   // ev_d: the last layer's experts are computed (their slots' last readers)
    cudaStream_t s2 = nullptr;   // what a window's sublayer can do side by side: fork(K) .. joined(K)
    cudaStream_t sg = nullptr;   // the guess of the next picks
    float *gmix, *gx, *glogit, *gwsel;
    unsigned long long* hcg[2];   // k_hc_step's words: the window's, the guess's
    unsigned hct = 0;
    int read = -1;                // the sublayer the last join has read the streams for (Engine::read_streams)
    int* gsel;
    // the draft head (Engine::mtp_pass)
    Q8 mep, mhp;
    Q8 dfc[3], dkv[3], dw2;       // V4.1's drafter: the matrix of the three layers' streams, its layers' K = V, its head's second matrix
    float *df = nullptr, *dy = nullptr, *dx = nullptr, *den = nullptr, *don = nullptr, *dw1 = nullptr;   // df: [3][256][N], the ring of what it reads
    float *men, *mhn, *mon, *mfn, *mbase, *mscale, *mst, *mrs, *mxe, *mye, *mxh, *myh, *mlg, *mham;
    cudaStream_t cp = nullptr;                 // the copies of experts beside the compute stream
    static constexpr int NFILL = 32;
    cudaEvent_t ev_f[NFILL];                   // background copy i: ev_f[i % NFILL]
    long xk = 0;
    unsigned long long* in = nullptr;   // a window's exchange: this card's inbox, XR slots of TW rows of tagged words
    unsigned xt = 0;                    // exchanges of windows so far
    int ldS = 0, ldi = 0;
    // mapped host memory
    int* hsel = nullptr;
    Job* jobs = nullptr;
    float* ham = nullptr;
    void* dalloc(size_t n) {
        void* p;
        const cudaError_t e = cudaMalloc(&p, n);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "ds4: card %d has no room for %.1f MiB more (%.1f MiB taken)\n", c, n / 1048576.0, vram / 1048576.0);
            quit_with(2);
        }
        vram += n;
        return p;
    }
    template <class X> X* up(const X* h, size_t n) {
        X* p = (X*) dalloc(n * sizeof(X));
        CK(cudaMemcpy(p, h, n * sizeof(X), cudaMemcpyHostToDevice));
        return p;
    }
    Q8 up(const HQ8& h) {
        Q8 m;
        m.rows = h.rows, m.cols = h.cols;
        if (!h.n5.empty()) m.n5 = (uint4*) up(h.n5.data(), h.n5.size()), m.h5 = up(h.h5.data(), h.h5.size()), m.m5 = up(h.m5.data(), h.m5.size());
        else m.q = up(h.q.data(), h.q.size()), m.s = up(h.s.data(), h.s.size());
        return m;
    }
};

// some 25 microseconds without the core (the kernel's usual slack would make it 75)
inline void doze() {
    static thread_local const int slack = prctl(PR_SET_TIMERSLACK, 1000);
    (void) slack, std::this_thread::sleep_for(std::chrono::microseconds(20));
}

struct Barrier {   // the two cards' host threads
    std::atomic<int> n{0}, gen{0};
    void wait(bool sleep = false) {   // sleep: a long chunk's, the core belongs to the CPU's experts meanwhile
        const int g = gen.load(std::memory_order_acquire);
        if (n.fetch_add(1, std::memory_order_acq_rel) == NC - 1) {
            n.store(0, std::memory_order_relaxed), gen.fetch_add(1, std::memory_order_acq_rel);
            return;
        }
        for (int k = 0; gen.load(std::memory_order_acquire) == g; ++k)
            if (k < (sleep ? 200 : 20000)) __builtin_ia32_pause(); else if (sleep) doze(); else std::this_thread::yield();
    }
};

// host threads for cards 1 .. NC - 1: spin a few ms for the next job, then sleep
struct Workers {
    struct W {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<int> state{0};   // 0 idle, 1 a job posted, 2 done, 3 quit
        const std::function<void(int)>* job = nullptr;
        int card = 1;
    } w[NC > 1 ? NC - 1 : 1];
    Workers() {
        for (int i = 0; i < NC - 1; ++i) {
            w[i].card = i + 1;
            w[i].th = std::thread([this, i] { loop(w[i]); });
        }
    }
    ~Workers() {
        for (int i = 0; i < NC - 1; ++i) {
            { std::lock_guard<std::mutex> l(w[i].mu); w[i].state = 3; }
            w[i].cv.notify_one(), w[i].th.join();
        }
    }
    static void loop(W& t) {
        for (;;) {
            for (int k = 0, v; (v = t.state.load(std::memory_order_acquire)) != 1; ++k) {
                if (v == 3) return;
                if (k < 100000) { __builtin_ia32_pause(); continue; }
                std::unique_lock<std::mutex> l(t.mu);
                t.cv.wait(l, [&] { const int u = t.state.load(std::memory_order_acquire); return u == 1 || u == 3; });
            }
            (*t.job)(t.card);
            t.state.store(2, std::memory_order_release);
        }
    }
    void run(const std::function<void(int)>& f) {   // f(1..NC-1) on workers, f(0) here; back when all are done
        for (int i = 0; i < NC - 1; ++i) {
            { std::lock_guard<std::mutex> l(w[i].mu); w[i].job = &f, w[i].state.store(1, std::memory_order_release); }
            w[i].cv.notify_one();
        }
        f(0);
        for (int i = 0; i < NC - 1; ++i) {
            while (w[i].state.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
            w[i].state.store(0, std::memory_order_release);
        }
    }
};

struct Args {
    std::string model, tokens, dump, names, runs;
    int ctx = 8192, win = 1, chunk = 0, layers = 0, slots = 0, gen = 0, logits = 0, check = 0;
    bool virt = false;
};

struct Engine {
    Args a;
    GgufMin g;
    int NM = 0, NB = 0;          // the model's blocks this engine runs; those in the file (block NB: its draft head, if the files have one)
    int NL = 0;                  // layers held: NM, and the draft head's
    int dne[4] = {}, DTK = TK, FL = 0, dmask = 0;   // V4.1's drafter (DSpark, 3 layers): the experts in front of each layer's own (a slot each) and picks a token, the first of the three layers whose inputs it reads, its token for "not known"
    int nex(int il) const { return il < NM || !V41 ? NE : dne[il - NM + 1] - dne[il - NM]; }
    int NR() const { return V41 ? NM : NL; }   // layers whose experts lie in RAM: V4.1's drafter has all of its own in VRAM
    int ntk(int il) const { return il < NM || !V41 ? TK : DTK; }
    static constexpr int OUT = 1 << 20;   // the sublayers behind the last one: the output's reading (OUT), the drafter's (OUT + 2)
    bool mtp = false;
    int lim = 0;                 // layers below this may be guessed now
    int NE = 0, V = 0, VH = 0, iters = 20, hash = 0, ctx = 0;
    int v0(int c) const { return c * VH; }
    int vr(int c) const { return std::max(0, std::min(VH, V - v0(c))); }
    float eps = 1e-6f, heps = 1e-6f, escale = 1.5f;
    Card cards[NC];
    Barrier bar;
    Cache cache;
    std::unique_ptr<CpuExperts> cpu;
    float cpu_ms = 0.25f, pcie_ms = 0.36f;     // an expert on the CPU; a half over PCIe (both cards at once)
    int fill_max = env_i("DS4_FILL", 0);       // background copies a layer
    long nfill = 0;                            // background copies issued so far
    uint32_t wins = 0;                         // windows and passes of the draft head so far (their tags)
    uint32_t nwin = 0;                         // windows so far
    std::vector<Plan> plans;                   // [layer]
    double pr_pick = 0, pr_cpu = 0, pr_win = 0, pr_end = 0;   // s so far: card 0's thread waiting for picks, for the CPU's experts; windows; their ends
    long pr_miss[8] = {};                      // layers with this many missing experts
    std::atomic<long> planned{0};              // layers planned so far (card 1's thread waits for it)
    long plan_at[NC] = {};
    // copies ahead of the picks: a layer's own router, on its FFN's input as the streams would give it before the attention, names most of the
    // picks; those without a slot set out while the attention runs. The first layers' picks (by token) are known when the window starts
    int guess = env_i("DS4_GUESS", 1);         // at most this many a layer; 0: none
    int ahead = V41 ? 0 : env_i("DS4_AHEAD", 0);   // guessed this many layers before
    std::atomic<long> guessed{0};   // layers guessed by card 0's thread
    long early_at[NC] = {};
    long g_all = 0, g_same = 0, g_copied = 0, g_used = 0;   // picks, those guessed; early copies, those picked
    volatile uint32_t* hgs = nullptr;   // mapped: the guessed picks, tagged
    float *hgw = nullptr, *hxs = nullptr;
    std::vector<float> xf = std::vector<float>((size_t) TW * N);   // the CPU's inputs in f32
    volatile uint32_t* hsel = nullptr;                             // mapped: the picks, tagged
    uint32_t* hx = nullptr;                                      // mapped: the FFN's input in f16, tagged
    float *hw = nullptr, *hy = nullptr;   // mapped: the window's FFN inputs, its picks' weights, the CPU's sums
    std::vector<int> toks;
    float* hemb = nullptr;       // mapped: the window's embeddings
    float* memb = nullptr;       // mapped: the embeddings the draft head reads
    uint8_t* hfix = nullptr;     // mapped: [hash layer][TW][6] fixed experts
    std::vector<const int32_t*> tid2eid;
    std::mutex dump_mu;
    std::vector<std::string> dnames;
    std::vector<float> lrow;     // the last window's logits, [T][V] (dumps)
    int last_row = 0;            // the newest token's row in the cards' lg
    Workers workers;

    static const std::string& with_mtp(const std::string& model) {   // DS4_MTP=mtp.gguf (tools/mtp_to_gguf.cpp; V4.1: tools/dspark_to_gguf.cpp): the draft head's tensors. V4.1: DS4_ENGRAM=its table's file
        std::string l;
        for (const char* k : {"DS4_MTP", "DS4_ENGRAM"})
            if (const char* m = std::getenv(k)) if (*m && (V41 || k[4] == 'M')) l += (l.empty() ? "" : ";") + std::string(m);
        if (!l.empty()) setenv("Q4E_EXTRA_GGUF", l.c_str(), 1);
        return model;
    }
    Engine(const Args& args) : a(args), g(with_mtp(args.model)) {
        static Engine* self;
        self = this;
        g_release = [] { self->release(); };
        // SIGTERM, SIGINT, SIGHUP (blocked in every thread by main): the window under way ends, then the RAM goes back
        std::thread([this] {
            sigset_t m;
            sigemptyset(&m), sigaddset(&m, SIGTERM), sigaddset(&m, SIGINT), sigaddset(&m, SIGHUP);
            int sig = 0;
            sigwait(&m, &sig);
            if (g_crash) sig = g_crash;
            else if (ending.load()) {   // the serving loop ends by itself, puts its conversations on disk and leaves; what follows is for when it does not
                std::fprintf(stderr, "ds4: signal %d, the conversations go to disk first\n", sig);
                ending.load()();
                for (int i = 0; i < 900 && !g_crash; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            quitting = true;
            const bool got = busy.try_lock_for(std::chrono::seconds(g_crash ? 1 : 20));
            std::fprintf(stderr, "ds4: signal %d, giving the RAM back%s\n", sig, got ? "" : " (work still running)");
            quit_with(128 + sig);
        }).detach();
        for (int c : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) signal(c, on_crash);
    }
    std::timed_mutex busy;               // held while the cards or the loader use the experts' RAM
    std::atomic<bool> quitting{false};
    std::atomic<void (*)()> ending{nullptr};   // set when there is something to save
    struct Hold {
        Engine& E;
        explicit Hold(Engine& e) : E(e) {
            E.busy.lock();
            if (E.quitting) { E.busy.unlock(); for (;;) pause(); }
        }
        ~Hold() { E.busy.unlock(); }
    };
    // page-locked RAM in 2 MiB pages where the kernel gives them (the CPU's experts read 8 MB each: with 4 KiB pages every page is a new
    // address translation and the prefetcher stops at its end); cudaHostAlloc's own pages otherwise
    std::map<uint8_t*, std::pair<void*, size_t>> maps;
    uint8_t* pinned(size_t n) {
        constexpr size_t H = (size_t) 2 << 20;
        const size_t len = (n + H - 1) / H * H;
        if (env_i("DS4_HUGE", 1)) {
            void* m = mmap(nullptr, len + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (m != MAP_FAILED) {
                uint8_t* p = (uint8_t*) (((uintptr_t) m + H - 1) / H * H);
                madvise(p, len, MADV_HUGEPAGE);
                for (size_t i = 0; i < len; i += 4096) p[i] = 0;
                if (cudaHostRegister(p, len, cudaHostRegisterPortable) == cudaSuccess) return maps[p] = {m, len + H}, p;
                cudaGetLastError(), munmap(m, len + H);
            }
        }
        uint8_t* h;
        CK(cudaHostAlloc((void**) &h, n, cudaHostAllocPortable));
        return h;
    }
    // DS4_HEAT=file (f32 [layer][expert]): how often each expert was missed, over all runs so far; read at the start (where the experts lie in
    // RAM follows from it), written back every 4096 windows and at the end (not with DS4_HEAT_KEEP=1)
    std::vector<float> missed;
    std::string heat_file;
    void read_heat() {
        missed.assign((size_t) NL * NE, 0.f);
        const char* f = std::getenv("DS4_HEAT");
        if (!f || !*f) return;
        heat_file = f;
        std::ifstream in(heat_file, std::ios::binary);
        if (!in) return;
        std::vector<float> h((size_t) NM * NE, 0.f);
        in.read((char*) h.data(), (std::streamsize) (h.size() * 4));
        double sum = 0;
        bool ok = (bool) in;
        for (float x : h) ok = ok && x >= 0 && x < 1e12f, sum += x;
        if (!ok) { std::fprintf(stderr, "ds4: DS4_HEAT: %s is not this model's, not read\n", f), heat_file.clear(); return; }
        const float k = (float) std::min(1.0, 2e6 / std::max(1.0, sum));   // the last ~50,000 tokens count
        for (size_t i = 0; i < h.size(); ++i) missed[i] = h[i] * k;
    }
    void write_heat() {
        if (heat_file.empty() || env_i("DS4_HEAT_KEEP", 0) || !nwin) return;
        const std::string t = heat_file + ".new";
        {
            std::ofstream o(t, std::ios::binary);
            o.write((const char*) missed.data(), (std::streamsize) ((size_t) NM * NE * 4));
            if (!o) return;
        }
        std::rename(t.c_str(), heat_file.c_str());
    }
    static double ram_cma() {   // bytes that count as free but cannot be page-locked, nor used by the kernel itself (seen: 19 GB, and the machine out of memory with 18 GB "free")
        std::ifstream mi("/proc/meminfo");
        for (std::string l; std::getline(mi, l);) if (l.rfind("CmaFree:", 0) == 0) return std::atof(l.c_str() + 8) * 1024;
        return 0;
    }
    static double ram_available() {   // bytes; 0: not known
        std::ifstream mi("/proc/meminfo");
        for (std::string l; std::getline(mi, l);) if (l.rfind("MemAvailable:", 0) == 0) return std::atof(l.c_str() + 13) * 1024;
        return 0;
    }
    // the halves in RAM by its speed, the most missed experts in the fastest; false: not done
    bool fast_ram() {
        if (!env_i("DS4_RAM_PROBE", a.virt ? 0 : 1)) return false;
        const double t0 = now_s();
        constexpr size_t H = RamBySpeed::PG, BL = (size_t) 256 << 20;
        std::vector<float> heat = missed;
        for (int il = NM; il < NR(); ++il) for (int e = 0; e < NE; ++e) heat[(size_t) il * NE + e] = 1e30f;   // (few slots, every pass with a draft)
        std::vector<int> ord;
        ord.reserve((size_t) NR() * NE);
        for (int i = 0; i < NR() * NE; ++i) ord.push_back(i);
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return heat[(size_t) x] > heat[(size_t) y]; });
        // all NC shares of an expert side by side, whole experts in blocks that are page-locked one by one
        std::vector<size_t> off[NC], cut{0};
        for (auto& o : off) o.resize((size_t) NL * NE);
        size_t at = 0;
        for (int i : ord) {
            const size_t hb = cards[0].L[(size_t) (i / NE)].fmt.bytes;
            if (at + NC * hb > cut.back() + BL) at = (at + H - 1) / H * H, cut.push_back(at);
            for (auto& o : off) o[(size_t) i] = at, at += hb;
        }
        cut.push_back(at = (at + H - 1) / H * H);
        const double most = (ram_available() - env_i("DS4_RAM_KEEP_GB", 10) * 1e9) / (double) H;
        const size_t np = at / H;
        if (most < (double) np) return false;
        RamBySpeed R;
        {
            const Hold hold(*this);
            if (!R.make(np, std::min((size_t) most, np * 3 / 2), std::max(2, (int) std::thread::hardware_concurrency() / 2), [&] { return quitting.load(); })) return false;
        }
        for (Card& K : cards) for (int i : ord) K.hat[(size_t) (i / NE) * NEMAX + i % NE] = R.base + off[K.c][(size_t) i];
        CK(cudaSetDevice(cards[0].dev));
        for (size_t b = 0; b + 1 < cut.size(); ++b) {
            const Hold hold(*this);
            uint8_t* p = R.base + cut[b];
            CK(cudaHostRegister(p, cut[b + 1] - cut[b], cudaHostRegisterPortable));
            maps[p] = {p, cut[b + 1] - cut[b]}, cards[0].hblk.push_back(p);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::fprintf(stderr, "ds4: RAM by its speed (%.1f s):", now_s() - t0);
        for (size_t i = 0; i < np;) {   // tenths of the experts' memory
            const size_t e = std::min(np, i + (np + 9) / 10);
            double s = 0;
            for (size_t k = i; k < e; ++k) s += 1 / R.gbs[k];
            std::fprintf(stderr, " %.0f", (double) (e - i) / s), i = e;
        }
        std::fprintf(stderr, " GB/s, tenths of the experts\n");
        return true;
    }
    void unpin(uint8_t* h) {
        const auto i = maps.find(h);
        if (i == maps.end()) { cudaFreeHost(h); return; }
        cudaHostUnregister(h), munmap(i->second.first, i->second.second), maps.erase(i);
    }
    void release() {
        if (!g_crash) write_heat();
        for (Card& K : cards) {
            if (!K.s || cudaSetDevice(K.dev) != cudaSuccess) continue;
            cudaStreamSynchronize(K.s), cudaStreamSynchronize(K.sg), cudaStreamSynchronize(K.cp);
            if (K.pf.cps) cudaStreamSynchronize(K.pf.cps);
        }
        for (Card& K : cards)
            for (uint8_t*& h : K.hblk) {
                if (h) unpin(h), std::this_thread::sleep_for(std::chrono::milliseconds(5));
                h = nullptr;
            }
    }
    std::string bn(int il, const char* n) const { return "blk." + std::to_string(il < NM ? il : NB + il - NM) + "." + n; }

    // -------------------------------------------------------------- loading
    static std::vector<float> yarn_freqs(double base, bool yarn, double factor, double orig, double bf, double bs) {
        std::vector<float> f(RD / 2);
        auto corr = [&](double b) { return RD * std::log(orig / (b * 2 * M_PI)) / (2 * std::log(base)); };
        const double lo = std::max(std::floor(corr(bf)), 0.0), hi = std::min(std::ceil(corr(bs)), (double) RD - 1);
        for (int i = 0; i < RD / 2; ++i) {
            double v = std::pow(base, -2.0 * i / RD);
            if (yarn) {
                const double ramp = 1 - std::min(1.0, std::max(0.0, (i - lo) / std::max(0.001, hi - lo)));
                v = v / factor * (1 - ramp) + v * ramp;
            }
            f[(size_t) i] = (float) v;
        }
        return f;
    }
    void load() {
        const std::string k = V41 ? "deepseek41." : "deepseek4.";
        if (g.s("general.architecture") + "." != k) throw std::runtime_error("ds4: this is a " + g.s("general.architecture") + " model, this program runs " + k.substr(0, k.size() - 1) + " (build.sh)");
        NB = (int) g.i(k + "block_count"), NE = (int) g.i(k + "expert_count"), hash = (int) g.i(k + "hash_layer_count");
        iters = (int) g.i(k + "hyper_connection.sinkhorn_iterations");
        eps = (float) g.f(k + "attention.layer_norm_rms_epsilon"), heps = (float) g.f(k + "hyper_connection.epsilon");
        escale = (float) g.f(k + "expert_weights_scale");
        V = (int) g.t("output.weight").ne[1], VH = ((V + NC - 1) / NC + 63) / 64 * 64, ctx = a.ctx;
        auto need = [&](const char* key, int64_t v) {
            if (g.i(k + key) != v) throw std::runtime_error("ds4: this engine is written for " + std::string(key) + " = " + std::to_string(v));
        };
        need("embedding_length", N), need("attention.head_count", NH), need("attention.key_length", HD), need("attention.q_lora_rank", QR);
        need("attention.output_group_count", OG), need("attention.output_lora_rank", ORK), need("attention.sliding_window", WIN);
        need("expert_used_count", TK), need("expert_feed_forward_length", FE), need("hyper_connection.count", HC);
        need("attention.indexer.head_count", IH), need("attention.indexer.key_length", ID), need("attention.indexer.top_k", ITOP);
        if (NE > NEMAX) throw std::runtime_error("ds4: too many experts");
        const std::vector<int64_t> ratios = g.ia(k + "attention.compress_ratios");
        NM = lim = a.layers > 0 ? std::min(NB, a.layers) : NB;
        mtp = g.find(V41 ? "dspark.fc.weight" : ("blk." + std::to_string(NB) + ".mtp_e_proj.weight")) != nullptr, NL = NM + mtp;
#ifdef DS41
        if (mtp) {
            NL = NM + (int) g.i("dspark.block_count"), DTK = (int) g.i("dspark.expert_used_count");
            FL = (int) g.i("dspark.target_layer"), dmask = (int) g.i("dspark.mask_token_id");
            for (int j = 0; j < 3 && NL == NM + 3; ++j) dne[j + 1] = dne[j] + (int) g.t(bn(NM + j, "ffn_gate_inp.weight")).ne[1];
            if (NL != NM + 3 || nex(NM) > NE || nex(NM + 1) > NE || nex(NM + 2) > NE || DTK > TK || g.t("dspark.fc.weight").ne[0] != 3 * N) throw std::runtime_error("ds4: another kind of DSpark drafter");
            if (FL + 3 > NM) FL = NM - 3;   // (tests with fewer layers)
        }
#endif
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        if (nd < NC) a.virt = true;
        const std::vector<float> f0 = yarn_freqs(g.f(k + "rope.freq_base"), false, 1, 1, 1, 1);
        const std::vector<float> f1 = yarn_freqs(g.f(k + "attention.compress_rope_freq_base"), true, g.f(k + "rope.scaling.factor"),
                                                 (double) g.i(k + "rope.scaling.original_context_length"), g.f(k + "rope.scaling.yarn_beta_fast"),
                                                 g.f(k + "rope.scaling.yarn_beta_slow"));
        for (int c = 0; c < NC; ++c) {
            Card& K = cards[c];
            K.c = c, K.dev = a.virt ? 0 : c, K.L.resize((size_t) NL);
            CK(cudaSetDevice(K.dev));
            CK(cudaStreamCreateWithFlags(&K.s, cudaStreamNonBlocking));
            for (auto& e : K.ev_x) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&K.s2, cudaStreamNonBlocking)), CK(cudaStreamCreateWithFlags(&K.sg, cudaStreamNonBlocking));
            for (cudaEvent_t* e : {&K.ev_r, &K.ev_u, &K.ev_n, &K.ev_a, &K.ev_b, &K.ev_g, &K.ev_g0, &K.ev_d}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            for (auto& e : K.ev_f) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&K.cp, cudaStreamNonBlocking));
        }
        if (!a.virt) peers();
        const double t0 = now_s();
        auto on = [&](Card& K) { CK(cudaSetDevice(K.dev)); };
        auto full = [&](const std::string& n) -> Part { const GTensor& t = g.t(n); return {&t, 0, (int) t.ne[1], 0, (int) t.ne[0]}; };
        auto rows = [&](const std::string& n, int c) -> Part {
            const GTensor& t = g.t(n);
            const int h = (int) (t.ne[1] * t.ne[2]) / NC;
            return {&t, h * c, h, 0, (int) t.ne[0]};
        };
        auto cols = [&](const std::string& n, int c) -> Part {
            const GTensor& t = g.t(n);
            const int h = (int) t.ne[0] / NC;
            return {&t, 0, (int) t.ne[1], h * c, h};
        };
        auto rows_g = [&](const std::string& n, int c) -> Part {
            const GTensor& t = g.t(n);
            const int tot = (int) (t.ne[1] * t.ne[2]), gsz = tot / OG;
            return {&t, c * OGC * gsz, OGC * gsz, 0, (int) t.ne[0]};
        };
        auto cols_g = [&](const std::string& n, int c) -> Part {
            const GTensor& t = g.t(n);
            const int tot = (int) t.ne[0], gsz = tot / OG;
            return {&t, 0, (int) t.ne[1], c * OGC * gsz, OGC * gsz};
        };
        auto rows_v = [&](const std::string& n, int c) -> Part {
            const GTensor& t = g.t(n);
            return {&t, v0(c), VH, 0, (int) t.ne[0]};
        };
        auto sinks = [&](Card& K, const std::string& n) {
            const GTensor& t = g.t(n);
            if (t.type != q4e::G_F32) throw std::runtime_error("ds4: " + n + " is not F32");
            std::vector<float> buf(NHC, 0.f);
            const int h0 = K.c * NHC, nh_real = std::max(0, std::min(NHC, NH - h0));
            if (nh_real) std::memcpy(buf.data(), (const float*) t.data + h0, (size_t) nh_real * 4);
            on(K);
            return K.up(buf.data(), buf.size());
        };
        auto wide = [&](Card& K, const std::string& n) {   // any type as f32
            const GTensor& t = g.t(n);
            std::vector<float> w((size_t) (t.ne[0] * t.ne[1]));
            for (int64_t r = 0; r < t.ne[1]; ++r) dequant(t.type, t.data + (size_t) r * t.row_bytes(), w.data() + (size_t) (r * t.ne[0]), (int) t.ne[0]);
            on(K);
            return K.up(w.data(), w.size());
        };
        // the streams' 24 x 16384 rows as k_hc_step reads them: [group of 32 columns][6][32] float4
        auto woven = [&](Card& K, const std::string& n) {
            if (V41) return wide(K, n);
            const GTensor& t = g.t(n);
            const size_t M = HC * N;
            std::vector<float> w(NMIX * M), o(NMIX * M);
            for (int r = 0; r < NMIX; ++r) dequant(t.type, t.data + (size_t) r * t.row_bytes(), w.data() + (size_t) r * M, (int) M);
            for (size_t r = 0; r < NMIX; ++r) for (size_t c = 0; c < M; ++c) o[(c >> 5) * 768 + (r >> 2) * 128 + (c & 31) * 4 + (r & 3)] = w[r * M + c];
            float* p = (float*) K.dalloc(o.size() * 4);
            CK(cudaMemcpy(p, o.data(), o.size() * 4, cudaMemcpyHostToDevice));
            return p;
        };
        auto f32 = [&](Card& K, const std::string& n) {
            const GTensor& t = g.t(n);
            if (t.type != q4e::G_F32) throw std::runtime_error("ds4: " + n + " is not F32");
            on(K);
            return K.up((const float*) t.data, t.nbytes / 4);
        };
        // the slot pools: one of the commonest half size, one of the largest for the rest
        std::map<size_t, int> sizes;
        size_t hbytes = 0;
        for (int il = 0; il < NL; ++il) {
            HalfFmt f;
            f.gate.place(g.t(bn(il, "ffn_gate_exps.weight")).type, FEC, N, 0);
            f.up.place(g.t(bn(il, "ffn_up_exps.weight")).type, FEC, N, (f.gate.end + 255) / 256 * 256);
            f.down.place(g.t(bn(il, "ffn_down_exps.weight")).type, N, FEC, (f.up.end + 255) / 256 * 256);
            f.bytes = (f.down.end + 255) / 256 * 256;
            if (f.gate.type != f.up.type) throw std::runtime_error("ds4: gate and up experts of two types");
            for (Card& K : cards) {
                K.L[(size_t) il].fmt = f;
#ifdef DS41
                K.L[(size_t) il].fmt.down.place(f.down.type, N, FEC, f.down.code, FEC * K.c);   // (card 1's half begins inside a superblock)
                if (K.L[(size_t) il].fmt.down.end != f.down.end) throw std::runtime_error("ds4: the cards' halves differ in size");
#endif
            }
            if (il < NR()) hbytes += f.bytes * nex(il);
            if (il < NM) ++sizes[f.bytes];
        }
        size_t common = 0, big = 0;
        for (auto& s : sizes) if (!common || s.second > sizes[common]) common = s.first;
        int nbig = 0;
        if (V41) {   // eight sizes, two pools: the cut that wastes the least
            const size_t top = sizes.rbegin()->first;
            size_t best = ~(size_t) 0;
            for (auto& s : sizes) {
                size_t sum = 0;
                for (auto& x : sizes) sum += (x.first <= s.first ? s.first : top) * (size_t) x.second;
                if (sum < best) best = sum, common = s.first;
            }
        }
        for (auto& s : sizes) if (V41 ? s.first > common : s.first != common) big = std::max(big, s.first), nbig += s.second;
#ifdef DS41
        const std::vector<int64_t> kvs = g.ia(k + "attention.kv_source_layers"), ixs = g.ia(k + "attention.indexer.source_layers"), egs = g.ia(k + "ple.layers");
        const int64_t csrc = g.i(k + "attention.indexer.candidate_source_layer");
        need("attention.indexer.candidate_block_size", 8), CTB = (int) g.i(k + "attention.indexer.candidate_top_k_blocks");
        need("ple.ngram_size", 4), need("ple.heads_per_ngram", EGR / 3), need("embedding_length_per_layer_input", EGD);
        eg_open(k, (int) egs.size());
        for (int il = 0; il < NL; ++il) {
            const int ratio = il < NM ? (int) ratios[(size_t) il] : 0;
            auto in = [&](const std::vector<int64_t>& v) { return std::find(v.begin(), v.end(), (int64_t) il) != v.end(); };
            const bool src = in(kvs), idx = in(ixs);
            if (ratio < 0 || ratio > 2 || ((src || idx) && !ratio)) throw std::runtime_error("ds4: compression ratio " + std::to_string(ratio));
            std::vector<Part> ap = {full(bn(il, "attn_q_a.weight")), full(bn(il, "attn_kv.weight"))};
            if (src) ap.push_back(full(bn(il, "attn_compressor_kv.weight")));
            if (src && ratio > 1) ap.push_back(full(bn(il, "attn_compressor_gate.weight")));
            const HQ8 aw = make_q8(ap);
            HQ8 iqb, ekv;
            if (idx) iqb = make_q8({full(bn(il, "indexer.attn_q_b.weight"))});
            if (in(egs)) ekv = make_dense({full(bn(il, "engram_kv.weight"))});
            for (Card& K : cards) {
                Layer& L = K.L[(size_t) il];
                on(K);
                L.ratio = ratio, L.cr = src ? ratio : 0, L.cw = src ? HD : 0, L.crows = 16, L.lists = idx, L.cand = !idx || il < csrc ? 0 : il == csrc ? 1 : 2;
                L.aw = K.up(aw);
                if (idx) L.iqb = K.up(iqb), L.iproj = wide(K, bn(il, "indexer.proj.weight"));
                if (in(egs)) L.eg = (int) (std::find(egs.begin(), egs.end(), (int64_t) il) - egs.begin()), L.ekv = K.up(ekv), L.egate = f32(K, bn(il, "engram_gate.weight"));
                if (src) {
                    src_last = il;
                    L.cn = f32(K, bn(il, "attn_compressor_norm.weight")), L.icn = f32(K, bn(il, "indexer.k_norm.weight")), L.ik41 = wide(K, bn(il, "indexer.attn_k.weight"));
                    L.comp = (__half*) K.dalloc((size_t) (ctx / ratio + 1) * HD * 2), L.icomp = (__half*) K.dalloc((size_t) (ctx / ratio + 1) * ID * 2);
                    L.ck = (float*) K.dalloc((size_t) L.crows * HD * 4), L.cs = (float*) K.dalloc((size_t) L.crows * HD * 4);
                } else if (ratio) {
                    if (!K.L[(size_t) il - 1].comp || K.L[(size_t) il - 1].ratio != ratio) throw std::runtime_error("ds4: layer " + std::to_string(il) + " has no latents to read");
                    L.comp = K.L[(size_t) il - 1].comp, L.icomp = K.L[(size_t) il - 1].icomp;
                }
            }
        }
#endif
        for (int il = 0; il < NL; ++il) {
#ifndef DS41
            const int ratio = il < NM ? (int) ratios[(size_t) il] : 0, cw = ratio == R4 ? 2 * HD : ratio ? HD : 0;
            if (ratio != 0 && ratio != R4 && ratio != R128) throw std::runtime_error("ds4: compression ratio " + std::to_string(ratio));
            std::vector<Part> ap = {full(bn(il, "attn_q_a.weight")), full(bn(il, "attn_kv.weight"))};
            if (ratio) ap.push_back(full(bn(il, "attn_compressor_kv.weight"))), ap.push_back(full(bn(il, "attn_compressor_gate.weight")));
            if (ratio == R4) ap.push_back(full(bn(il, "indexer_compressor_kv.weight"))), ap.push_back(full(bn(il, "indexer_compressor_gate.weight")));
            const HQ8 aw = make_q8(ap);
            HQ8 iqb;
            if (ratio == R4) iqb = make_q8({full(bn(il, "indexer.attn_q_b.weight"))});
#endif
            for (Card& K : cards) {
                Layer& L = K.L[(size_t) il];
                const int c = K.c;
                on(K);
                L.hash = il < hash;
#ifndef DS41
                L.ratio = L.cr = ratio, L.cw = cw, L.crows = ratio == R4 ? 16 : 256, L.lists = ratio == R4;
                L.aw = K.up(aw);
                if (ratio == R4) L.iqb = K.up(iqb);
#endif
                L.qb = K.up(make_dense({rows_g(bn(il, "attn_q_b.weight"), c)}));
                L.oa = K.up(make_dense({rows_g(bn(il, "attn_output_a.weight"), c)}));
                L.ob = K.up(make_dense({cols_g(bn(il, "attn_output_b.weight"), c)}));
                L.sgu = K.up(make_dense({rows(bn(il, "ffn_gate_shexp.weight"), c), rows(bn(il, "ffn_up_shexp.weight"), c)}));
                L.sdn = K.up(make_dense({cols(bn(il, "ffn_down_shexp.weight"), c)}));
                L.afn = woven(K, bn(il, "hc_attn_fn.weight")), L.abase = f32(K, bn(il, "hc_attn_base.weight"));
                L.ascale = f32(K, bn(il, "hc_attn_scale.weight")), L.anorm = f32(K, bn(il, "attn_norm.weight"));
                L.ffn = woven(K, bn(il, "hc_ffn_fn.weight")), L.fbase = f32(K, bn(il, "hc_ffn_base.weight"));
                L.fscale = f32(K, bn(il, "hc_ffn_scale.weight")), L.fnorm = f32(K, bn(il, "ffn_norm.weight"));
                L.qn = f32(K, bn(il, "attn_q_a_norm.weight")), L.kn = f32(K, bn(il, "attn_kv_a_norm.weight"));
                L.sink = sinks(K, bn(il, "attn_sinks.weight"));
                L.freq = K.up(L.ratio ? f1.data() : f0.data(), RD / 2);
#ifndef DS41
                if (ratio) L.ape = f32(K, bn(il, "attn_compressor_ape.weight")), L.cn = f32(K, bn(il, "attn_compressor_norm.weight"));
                if (ratio == R4) {
                    L.iape = f32(K, bn(il, "indexer_compressor_ape.weight")), L.icn = f32(K, bn(il, "indexer_compressor_norm.weight"));
                    L.iproj = f32(K, bn(il, "indexer.proj.weight"));
                }
#endif
                const GTensor& gt = g.t(bn(il, "ffn_gate_inp.weight"));
                if (V41 && gt.type == q4e::G_F32) {
                    std::vector<uint16_t> w(gt.nbytes / 4);
                    for (size_t i = 0; i < w.size(); ++i) {
                        uint32_t u;
                        std::memcpy(&u, gt.data + 4 * i, 4);
                        w[i] = (uint16_t) ((u + 0x7fff + (u >> 16 & 1)) >> 16);
                    }
                    L.gate = K.up(w.data(), w.size());
                } else {
                if (gt.type != q4e::G_BF16) throw std::runtime_error("ds4: the router is not BF16");
                L.gate = K.up((const uint16_t*) gt.data, gt.nbytes / 2);
                }
                if (!L.hash) L.bias = f32(K, bn(il, "exp_probs_b.bias"));
                auto em = [](const MatFmt& m) { 
#ifdef DS41
                    return ExpMat{m.code, m.aux, m.aux2, m.d, m.un, m.dn, m.uo};
#else
                    return ExpMat{m.code, m.aux, m.d, m.sb};
#endif
                };
                L.G = em(L.fmt.gate), L.U = em(L.fmt.up), L.D = em(L.fmt.down);
                L.cls = il >= NM ? 2 : (V41 ? L.fmt.bytes <= common : L.fmt.bytes == common) ? 0 : 1;
                L.raw = (__half*) K.dalloc((size_t) 2 * WIN * HD * 2);
#ifndef DS41
                if (ratio) {
                    const int rr = L.crows;
                    L.comp = (__half*) K.dalloc((size_t) (ctx / ratio + 1) * HD * 2);
                    L.ck = (float*) K.dalloc((size_t) rr * cw * 4), L.cs = (float*) K.dalloc((size_t) rr * cw * 4);
                    if (ratio == R4) {
                        L.icomp = (__half*) K.dalloc((size_t) (ctx / ratio + 1) * ID * 2);
                        L.ik = (float*) K.dalloc((size_t) rr * 2 * ID * 4), L.is = (float*) K.dalloc((size_t) rr * 2 * ID * 4);
                    }
                }
#endif
            }
            if (il < hash) {
                const GTensor& t = g.t(bn(il, "ffn_gate_tid2eid.weight"));
                if (t.type != q4e::G_I32) throw std::runtime_error("ds4: tid2eid is not I32");
                tid2eid.push_back((const int32_t*) t.data);
            }
        }
        for (Card& K : cards) {
            on(K);
            if (!V41) K.ofn = f32(K, "output_hc_fn.weight"), K.obase = f32(K, "output_hc_base.weight"), K.oscale = f32(K, "output_hc_scale.weight");
            K.onorm = f32(K, "output_norm.weight");
#ifdef DS41
            if (mtp) {
                for (int j = 0; j < 3; ++j) K.dfc[j] = K.up(make_q8({Part{&g.t("dspark.fc.weight"), 0, N, N * j, N}})), K.dkv[j] = K.up(make_q8({full(bn(NM + j, "attn_kv.weight"))}));
                K.dw2 = K.up(make_q8({rows_v("dspark.markov_w2.weight", K.c)})), K.den = f32(K, "dspark.enc.output_norm.weight"), K.don = f32(K, "dspark.output_norm.weight");
                K.dw1 = (float*) K.dalloc((size_t) K.dw2.cols * 4);
            }
#else
            if (mtp) {
                K.mep = K.up(make_q8({full(bn(NM, "mtp_e_proj.weight"))})), K.mhp = K.up(make_q8({full(bn(NM, "mtp_h_proj.weight"))}));
                K.men = f32(K, bn(NM, "mtp_e_norm.weight")), K.mhn = f32(K, bn(NM, "mtp_h_norm.weight")), K.mon = f32(K, bn(NM, "mtp_norm.weight"));
                K.mfn = f32(K, bn(NM, "mtp_hc_fn.weight")), K.mbase = f32(K, bn(NM, "mtp_hc_base.weight")), K.mscale = f32(K, bn(NM, "mtp_hc_scale.weight"));
            }
#endif
            const Part po = {&g.t("output.weight"), v0(K.c), vr(K.c), 0, (int) g.t("output.weight").ne[0]};
            if (po.t->type == q4e::G_Q4_K && po.nc % 256 == 0 && env_i("DS4_OUT4", 1)) {
                const HQ4 h = make_q4(*po.t, po.r0, po.nr);
                K.out4.q = (uint4*) K.up(h.q.data(), h.q.size()), K.out4.s = (uint32_t*) K.up(h.s.data(), h.s.size()), K.out4.rows = h.rows, K.out4.cols = h.cols;
            } else K.out = K.up(make_dense({po}));
            tables(K);
            buffers(K);
        }
        ReadPower::get().at_start();
        if (!a.virt) inboxes();
        const double t1 = now_s();
        auto pack = [&](Card& K, int il, int e, uint8_t* h) {
                const Layer& L = K.L[(size_t) il];
                auto src = [&](const char* n, int& nc) {
                    const GTensor& t = g.t(bn(il, n));
                    nc = (int) t.ne[0];
                    return t.data + (size_t) e * t.ne[1] * t.row_bytes();
                };
                int nc;
                const uint8_t* s = src("ffn_gate_exps.weight", nc);
                pack_mat(L.fmt.gate, s, nc, FEC * K.c, 0, h);
                s = src("ffn_up_exps.weight", nc);
                pack_mat(L.fmt.up, s, nc, FEC * K.c, 0, h);
                s = src("ffn_down_exps.weight", nc);
                pack_mat(L.fmt.down, s, nc, 0, FEC * K.c, h);
        };
        // the experts' shares in page-locked RAM
        double slow = 0;
        for (Card& K : cards) K.hat.assign((size_t) NL * NEMAX, nullptr);
        read_heat();
        // page-locked memory cannot be swapped out: more of it than there is takes the whole machine down, so a clear no instead
        if (const double av = ram_available() - ram_cma(), leave = env_i("DS4_RAM_LEAVE_GB", 6) * 1e9; av > 0 && av < (double) NC * hbytes + leave) {
            char m[200];
            std::snprintf(m, sizeof m, "ds4: the experts need %.1f GB of page-locked RAM and %.0f GB left free, only %.1f GB are available", NC * hbytes / 1e9, leave / 1e9, av / 1e9);
            throw std::runtime_error(m);
        }
        if (!fast_ram()) for (Card& K : cards) {
            on(K);
            K.nblk = (NE + Card::EB - 1) / Card::EB;
            for (int i = 0; i < NR() * K.nblk; ++i) {
                const Hold hold(*this);
                const double t = now_s();
                const size_t hb = K.L[(size_t) (i / K.nblk)].fmt.bytes;
                K.hblk.push_back(pinned(hb * std::min(NE, Card::EB))), slow = std::max(slow, now_s() - t);
                for (int e = 0; e < Card::EB && i % K.nblk * Card::EB + e < NE; ++e) K.hat[(size_t) (i / K.nblk) * NEMAX + i % K.nblk * Card::EB + e] = K.hblk.back() + (size_t) e * hb;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        double huge = 0;
        int nblks = 0;
        for (Card& K : cards) nblks += (int) K.hblk.size();
        std::ifstream sm("/proc/self/smaps_rollup");
        for (std::string l; std::getline(sm, l);) if (l.rfind("AnonHugePages:", 0) == 0) huge = std::atof(l.c_str() + 14) * 1024;
        std::fprintf(stderr, "ds4: %.1f GB page-locked in %d blocks in %.1f s, the slowest %.0f ms, %.1f GB in 2 MiB pages\n", NC * hbytes / 1e9, nblks, now_s() - t1,
                     slow * 1e3, huge / 1e9);
        std::unique_ptr<Hold> hold(new Hold(*this));
        par_for(NR() * NE, [&](int i) {
            if (quitting) return;
            for (Card& K : cards) pack(K, i / NE, i % NE, K.half(i / NE, i % NE));
        });
        hold.reset();
        // the slots: what is left of the card (the same number on all cards)
        int n0 = a.slots, n1 = 0;
        const size_t mb = mtp ? cards[0].L[(size_t) NM].fmt.bytes : 0;   // the draft head's own slots: its experts are larger (MXFP4)
        const int nm = !mtp ? 0 : V41 ? dne[3] : std::min(NE, std::max(2 * TW * TK, env_i("DS4_MTP_SLOTS", 64)));
        if (!n0) {
            size_t room = ~(size_t) 0;
            for (Card& K : cards) {
                on(K);
                size_t fr, tot;
                CK(cudaMemGetInfo(&fr, &tot));
                const size_t keep = (size_t) env_i("DS4_VRAM_KEEP_MIB", 150) << 20;
                fr = fr > keep + mb * nm ? fr - keep - mb * nm : 0;
                room = std::min(room, a.virt ? fr / NC : fr);
            }
            const size_t per = common * (NM - nbig) + big * nbig;   // an equal share of every layer's experts
            auto fit = [&](size_t r) {
                const double fr = std::min(1.0, (double) r / ((double) per * NE));
                n0 = (int) (fr * (NM - nbig) * NE), n1 = (int) (fr * nbig * NE);
                return fr;
            };
            const int share = env_i("DS4_SHARE", 1), asked = a.chunk;
            for (;; a.chunk /= 2) {
                if (a.chunk < asked) for (Card& K : cards) K.pf.TC = a.chunk, K.big_b = chunk_at(K, nullptr, a.chunk);
                const size_t cb = cards[0].big_b;
                lent = lent_max = 0;
                if (cb && (!share || (share == 1 && fit(room > cb ? room - cb : 0) == 1.0))) fit(room > cb ? room - cb : 0);   // the chunk's buffers have memory of their own
                else fit(room), lent = lent_max = cb ? (int) ((cb + 0x10000 + common - 1) / common) : 0;
                if (n0 - lent >= TW * TK + 8 || a.chunk < 4096) break;   // (a long context leaves less: chunks of half the length then)
            }
            if (a.chunk < asked && n0 - lent >= TW * TK + 8) std::fprintf(stderr, "ds4: a context of %d leaves room for chunks of %d tokens, not %d\n", ctx, a.chunk, asked);
        } else
            n1 = nbig ? std::max(n0 * nbig / std::max(1, NM - nbig), 2 * TW * TK) : 0;   // (tests)
        fill_max = std::max(0, std::min(fill_max, 8));
        if (n0 - lent < TW * TK + fill_max || (nbig && n1 < TW * TK + fill_max)) throw std::runtime_error("ds4: a context of " + std::to_string(ctx) + " leaves no room for expert slots: take a shorter one");
        for (Card& K : cards) {
            on(K);
            K.pool[0] = (uint8_t*) K.dalloc(common * n0);
            if (K.big_b) {
                K.bigp = lent ? nullptr : (uint8_t*) K.dalloc(K.big_b + 0x10000);
            }
            if (n1) K.pool[1] = (uint8_t*) K.dalloc(big * n1);
            if (nm) K.pool[2] = (uint8_t*) K.dalloc(mb * nm);
            CK(cudaDeviceSynchronize());
        }
        cache.pools.resize(NPOOL), cache.slot.assign((size_t) NL * NE, -1), cache.seen.assign((size_t) NL * NE, 0), cache.heat.assign((size_t) NL * NE, 0.f);
        cache.init(cache.pools[0], common, n0);
        if (n1) cache.init(cache.pools[1], big, n1);
        if (nm) cache.init(cache.pools[2], mb, nm);
        if (V41 && nm) {
            constexpr int B = 32;
            std::vector<uint8_t> h((size_t) B * mb);
            for (Card& K : cards) for (int a = 0; a < nm && !quitting; a += B) {
                par_for(std::min(B, nm - a), [&](int i) { const int id = own_id(a + i); pack(K, id / NE, id % NE, h.data() + (size_t) i * mb); });
                CK(cudaSetDevice(K.dev)), CK(cudaMemcpy(K.pool[2] + (size_t) a * mb, h.data(), (size_t) std::min(B, nm - a) * mb, cudaMemcpyHostToDevice));
            }
            own_slots();
        }
        // the CPU's share of the misses
        const int hw = (int) std::thread::hardware_concurrency(), nt = env_i("DS4_CPU_THREADS", std::max(0, hw / 2 - 1));
        if (nt > 1 && CpuExperts::supported()) cpu.reset(new CpuExperts(nt - 1)), cpu->bits8 = env_i("DS4_CPU_BITS", 16) == 8;
        else if (nt > 1) std::fprintf(stderr, "ds4: built without AVX-512 VNNI: the cards compute every expert\n");
        cpu_ms = std::getenv("DS4_CPU_MS") ? (float) std::atof(std::getenv("DS4_CPU_MS")) : (V41 ? 6.f : 2.2f) / (float) std::max(1, nt);
        plans.resize((size_t) NL);
        std::fprintf(stderr,
                     "ds4: %d layers, %d experts, vocabulary %d, context %d%s; dense %.1f s, experts %.1f GB x %d in %.1f s; %d + %d slots a card "
                     "(%.1f %% of the experts), %.0f MiB on card 0%s%s\n",
                     NM, NE, V, ctx, a.virt ? ", all shares on one card" : "", t1 - t0, hbytes / 1e9, NC, now_s() - t1, n0, n1,
                     100.0 * (n0 + n1) / (NM * NE), cards[0].vram / 1048576.0, lent ? (", up to " + std::to_string(lent) + " of them lent to chunks").c_str() : "", mtp ? ("; the draft head with " + std::to_string(nm) + " slots").c_str() : "");
    }
    // copies between the cards: straight where the machine lets them (a copy each way must arrive: with an IOMMU in between peer writes
    // can be lost without an error, m5n #78), else through host memory by the driver
    void peers() {
        const int n = 1 << 20;
        const char* x = std::getenv("DS4_P2P");
        p2p = !(x && std::atoi(x) == 0);
        bool en[NC][NC] = {};
        for (int c = 0; c < NC && p2p; ++c) {
            CK(cudaSetDevice(c));
            for (int o = 0; o < NC && p2p; ++o) {
                if (o == c) continue;
                int can = 0;
                CK(cudaDeviceCanAccessPeer(&can, c, o));
                if (!can || cudaDeviceEnablePeerAccess(o, 0) != cudaSuccess) cudaGetLastError(), p2p = false;
                else en[c][o] = true;
            }
        }
        if (!p2p)
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(c));
                for (int o = 0; o < NC; ++o) if (en[c][o]) cudaDeviceDisablePeerAccess(o), cudaGetLastError(), en[c][o] = false;
            }
        for (;;) {
            bool ok = true;
            double t = 0;
            unsigned* d[NC];
            for (int c = 0; c < NC; ++c) CK(cudaSetDevice(c)), CK(cudaMalloc((void**) &d[c], (size_t) n * 8));
            for (int c = 0; c < NC; ++c) {
                std::vector<unsigned> h((size_t) n), b((size_t) n);
                for (int i = 0; i < n; ++i) h[(size_t) i] = (unsigned) i * 2654435761u + (unsigned) c + 1u;
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(d[c], h.data(), (size_t) n * 4, cudaMemcpyHostToDevice)), CK(cudaDeviceSynchronize());
                for (int o = 0; o < NC; ++o) {
                    if (o == c) continue;
                    CK(cudaSetDevice(o));
                    CK(cudaMemset(d[o] + n, 0, (size_t) n * 4)), CK(cudaDeviceSynchronize());
                    CK(cudaSetDevice(c));
                    const double t0 = now_s();
                    CK(cudaMemcpyPeerAsync(d[o] + n, o, d[c], c, (size_t) n * 4, cards[c].s));
                    CK(cudaStreamSynchronize(cards[c].s));
                    t += now_s() - t0;
                    CK(cudaSetDevice(o));
                    CK(cudaMemcpy(b.data(), d[o] + n, (size_t) n * 4, cudaMemcpyDeviceToHost));
                    ok = ok && h == b;
                }
            }
            for (int c = 0; c < NC; ++c) CK(cudaSetDevice(c)), CK(cudaFree(d[c]));
            if (ok) {
                std::fprintf(stderr, "ds4: copies between the cards %s, %.1f GB/s\n", p2p ? "card to card" : "through host memory", (double) (NC * (NC - 1)) * n * 4 / t / 1e9);
                far = (NC == 2) && !p2p;
                return;
            }
            if (!p2p) throw std::runtime_error("ds4: copies between the cards do not arrive");
            p2p = false;
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(c));
                for (int o = 0; o < NC; ++o) if (en[c][o]) cudaDeviceDisablePeerAccess(o), cudaGetLastError(), en[c][o] = false;
            }
        }
    }
    // The windows' exchange. Without peer access a card's words must reach the other one through RAM while that one waits for them; if they do
    // not, the driver's copies stay
    void inboxes() {
        if (NC == 2 && far) {
            const int n = XR << 13;
            for (int c = 0; c < NC && far; ++c) {   // card c's words
                Card &K = cards[c], &O = cards[1 - c];
                const unsigned long long base = 0x9e3779b97f4a7c15ull * (unsigned long long) (c + 1);
                int bad = 0, *b;
                CK(cudaSetDevice(O.dev)), CK(cudaMalloc((void**) &b, 4)), CK(cudaMemset(b, 0, 4)), CK(cudaDeviceSynchronize());
                k_probe_get<<<16, 256, 0, O.s>>>(O.in, n, base, b);
                CK(cudaGetLastError());
                CK(cudaSetDevice(K.dev));
                k_probe_put<<<16, 256, 0, K.s>>>(O.in, n, base);
                CK(cudaGetLastError()), CK(cudaStreamSynchronize(K.s));
                CK(cudaSetDevice(O.dev));
                CK(cudaMemcpyAsync(&bad, b, 4, cudaMemcpyDeviceToHost, O.s)), CK(cudaStreamSynchronize(O.s)), CK(cudaFree(b));
                std::memset(O.in, 0, (size_t) XR << 16);
                far = bad == 0;
            }
            if (!far) std::fprintf(stderr, "ds4: words stored in host memory do not reach the other card\n");
        }
        std::fprintf(stderr, "ds4: the windows' exchange: %s\n", !words() ? "copies by the driver" : p2p ? "words, card to card" : "words, through page-locked RAM");
    }
#ifdef DS41
    void tables(Card& K) {
        std::vector<uint32_t> g1(2048, 0);
        std::vector<uint8_t> gb(2048 * 8), s2(1024 * 8);
        std::vector<uint16_t> m2(256 * 8), ms(512 * 8);
        static const int order[8] = {0, 2, 1, 3, 4, 6, 5, 7}, mag[3] = {8, 25, 43};   // (the values whose bytes a word has in this order)
        for (size_t c = 0; c < 2048; ++c)
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = iq1_code[c] >> (2 * j) & 3;
                g1[c] |= v << (6 + (j >> 1) * 2 + (j & 1) * 16);
                gb[c * 8 + (size_t) j] = "\xbc\x00\x3c"[iq1_code[c] >> (2 * order[j]) & 3];
            }
        for (size_t c = 0; c < 256; ++c) for (int j = 0; j < 8; ++j) m2[c * 8 + (size_t) j] = f2h((float) mag[iq2xxs_code[c] >> (2 * j) & 3]);
        for (size_t c = 0; c < 512; ++c) for (int j = 0; j < 8; ++j) ms[c * 8 + (size_t) j] = f2h((float) ((iq2xs_grid[c] >> (8 * j)) & 255));
        for (size_t c = 0; c < 1024; ++c) for (int j = 0; j < 8; ++j) s2[c * 8 + (size_t) j] = (uint8_t) mag[iq2s_code[c] >> (2 * order[j]) & 3];
        K.tab.g1 = K.up(g1.data(), g1.size()), K.tab.g1b = (uint2*) K.up(gb.data(), gb.size()), K.tab.s2 = (uint2*) K.up(s2.data(), s2.size());
        K.tab.xxs = (uint4*) K.up(m2.data(), m2.size()), K.tab.xs = (uint4*) K.up(ms.data(), ms.size());
    }
    // -------------------------------------------------------------- Engram: rows of a table of 100 GB on disk (mapped, not loaded), chosen by the last tokens
    const GTensor* etab = nullptr;
    std::vector<uint64_t> emul, eoff, epri;   // [layer][4]; [layer][24]
    std::vector<int64_t> emap;                // the tokens' numbers in the hash
    int64_t epad = 0;
    int ne = 0;
    size_t ecap = 0;                          // tokens a bank holds for each layer
    uint8_t* heg = nullptr;                   // mapped: three banks (a chunk's rows, the next one's, a window's): [layer][token][24][144]
    uint8_t* bank(int b) const { return heg + (size_t) b * ne * ecap * EGR * EGB; }
    // A chunk needs 48 rows a token from anywhere in the table: as many reads at once as the disk takes, by threads that sleep in their page faults. The rows
    // come in the tokens' order, the first Engram layer's before the second one's, and a slice waits for its own only; the next chunk's behind them
    struct EgIo {
        static constexpr int B = 4;           // tokens a task
        struct Task { int b, e, t0, t1; };
        struct Bank { std::vector<int64_t> c; std::vector<int> ids; int p0 = -1, T = 0, open = 0; std::unique_ptr<std::atomic<char>[]> got; };
        Bank bk[2];
        std::vector<std::thread> th;
        std::deque<Task> q;
        std::mutex mu;
        std::condition_variable cv, idle;
        bool quit = false;
        std::function<void(const Task&)> read;
        ~EgIo() {
            { std::lock_guard<std::mutex> l(mu); quit = true, q.clear(); }
            cv.notify_all();
            for (auto& t : th) t.join();
        }
        void loop() {
            std::unique_lock<std::mutex> l(mu);
            for (;;) {
                cv.wait(l, [&] { return quit || !q.empty(); });
                if (quit) return;
                const Task t = q.front();
                q.pop_front(), l.unlock();
                read(t);
                bk[t.b].got[(size_t) (t.e * ((bk[t.b].T + B - 1) / B) + t.t0 / B)].store(1, std::memory_order_release);
                l.lock();
                if (!--bk[t.b].open) idle.notify_all();
            }
        }
    } io;
    int eg_bank = 0;                          // the running chunk's
    void eg_open(const std::string& k, int n) {
        etab = &g.t("per_layer_token_embd.weight"), ne = n;
        if (ne > 2) throw std::runtime_error("ds4: more than two Engram layers");
        for (auto& x : ew.got) x.store(0);
        emul = g.ua(k + "ple.layer_multipliers"), eoff = g.ua(k + "ple.head_offsets"), epri = g.ua(k + "ple.head_vocab_sizes"), emap = g.ia(k + "engram.token_map");
        const int64_t pad = g.i(k + "engram.pad_token_id");
        if (etab->type != q4e::G_IQ4_NL || etab->ne[0] != EGD || emul.size() != (size_t) ne * 4 || eoff.size() != (size_t) ne * EGR || epri.size() != eoff.size() || pad >= (int64_t) emap.size()) throw std::runtime_error("ds4: the Engram table is not as expected");
        for (size_t i = 0; i < eoff.size(); ++i) if (eoff[i] + epri[i] > (uint64_t) etab->ne[1]) throw std::runtime_error("ds4: an Engram head reaches beyond the table");
        epad = emap[(size_t) pad], ecap = (size_t) std::max(TW, a.chunk + 128);
        void* p;
        CK(cudaHostAlloc(&p, (size_t) ne * (2 * ecap + TW) * EGR * EGB, cudaHostAllocMapped | cudaHostAllocPortable));
        heg = (uint8_t*) p;
        io.read = [this](const EgIo::Task& t) {
            const uint8_t* at[EGR];
            for (int k = t.t0; k < t.t1; ++k) {
                eg_at(io.bk[t.b].c.data() + k + 3, t.e, at);
                for (int r = 0; r < EGR; ++r) std::memcpy(bank(t.b) + (((size_t) t.e * ecap + (size_t) k) * EGR + (size_t) r) * EGB, at[r], EGB);
            }
        };
        ew.th = std::thread([this] { eg_loop(); });
        for (int i = a.chunk > 0 ? std::max(1, env_i("DS4_ENGRAM_READERS", 96)) : 0; i > 0; --i) io.th.emplace_back([this] { io.loop(); });
        const uintptr_t lo = (uintptr_t) etab->data & ~(uintptr_t) 4095;
        madvise((void*) lo, (uintptr_t) etab->data + etab->nbytes - lo, MADV_RANDOM);
    }
    void eg_forget() {   // the Engram file's pages out of RAM (tests)
        io_idle();
        const uintptr_t lo = (uintptr_t) etab->data & ~(uintptr_t) 4095;
        madvise((void*) lo, (uintptr_t) etab->data + etab->nbytes - lo, MADV_DONTNEED);
        const char* m = std::getenv("DS4_ENGRAM");
        const int fd = m ? open(m, O_RDONLY) : -1;
        if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
    }
    void io_idle() {
        std::unique_lock<std::mutex> l(io.mu);
        io.idle.wait(l, [&] { return !io.bk[0].open && !io.bk[1].open; });
    }
    const uint8_t* eg_host(int e) const { return bank(eg_bank) + (size_t) e * ecap * EGR * EGB; }
    int64_t eg_id(int id) const { return id < 0 || (size_t) id >= emap.size() ? -1 : emap[(size_t) id]; }
    void eg_at(const int64_t* c, int e, const uint8_t** at) const {   // the rows of the token c[0] (c[-1] .. c[-3] before it; -1: before the text's start, and so all before that)
        uint64_t v[4];
        bool out = false;
        for (int s = 0; s < 4; ++s) out |= c[-s] < 0, v[s] = (uint64_t) (out ? epad : c[-s]);
        uint64_t h = v[0] * emul[(size_t) e * 4];
        for (int o = 1; o < 4; ++o) {
            h ^= v[o] * emul[(size_t) e * 4 + (size_t) o];
            for (int j = 0; j < 8; ++j) {
                const size_t x = (size_t) e * EGR + (size_t) (o - 1) * 8 + (size_t) j;
                *at++ = etab->data + (h % epri[x] + eoff[x]) * EGB;
            }
        }
    }
    void eg_drop(int b) {   // the bank is free afterwards
        std::unique_lock<std::mutex> l(io.mu);
        for (size_t i = 0; i < io.q.size();) if (io.q[i].b == b) io.q.erase(io.q.begin() + (long) i), --io.bk[b].open; else ++i;
        io.idle.wait(l, [&] { return !io.bk[b].open; });
        io.bk[b].p0 = -1;
    }
    void eg_start(int b, const int* ids, int T, int p0, const int* before) {   // before[-1 .. -3]: the tokens before them
        eg_drop(b);
        EgIo::Bank& K = io.bk[b];
        K.c.resize((size_t) T + 3), K.ids.assign(ids, ids + T);
        for (int k = 0; k < 3; ++k) K.c[(size_t) k] = p0 + k - 3 < 0 ? -1 : eg_id(before[k - 3]);
        for (int t = 0; t < T; ++t) K.c[(size_t) t + 3] = eg_id(ids[t]);
        const int nb = (T + EgIo::B - 1) / EgIo::B;
        K.got.reset(new std::atomic<char>[(size_t) (nb * ne)]);
        for (int i = 0; i < nb * ne; ++i) K.got[(size_t) i].store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> l(io.mu);
            K.p0 = p0, K.T = T, K.open = nb * ne;
            for (int e = 0; e < ne; ++e) for (int t = 0; t < T; t += EgIo::B) io.q.push_back({b, e, t, std::min(T, t + EgIo::B)});
        }
        io.cv.notify_all();
    }
    void eg_wait(int e, int t0, int t1) const {   // the running chunk's rows of the tokens t0 .. t1
        const EgIo::Bank& K = io.bk[eg_bank];
        const int nb = (K.T + EgIo::B - 1) / EgIo::B;
        for (int i = t0 / EgIo::B; i <= (t1 - 1) / EgIo::B; ++i) while (!K.got[(size_t) (e * nb + i)].load(std::memory_order_acquire)) doze();
    }
    // A window's rows are read by a thread of their own while the cards work, the first Engram layer's first: a layer waits for its own only
    struct EgWin {
        const uint8_t* at[2][TW * EGR];
        std::atomic<int> got[2];              // the last window whose rows are there
        int T = 0, seq = 0;
        bool quit = false;
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
        ~EgWin() {
            { std::lock_guard<std::mutex> l(mu); quit = true; }
            cv.notify_all();
            if (th.joinable()) th.join();
        }
    } ew;
    bool eg_ahead = env_i("DS4_EG_AHEAD", 1) != 0;
    // a layer's rows: the kernel fetches the pages it lacks many at a time, then they are copied
    void eg_copy(int e) {
        const int n = ew.T * EGR;
        for (int i = 0; i < n; ++i) {
            const uint8_t* p = ew.at[e][i];
            const uintptr_t lo = (uintptr_t) p & ~(uintptr_t) 4095;
            madvise((void*) lo, (uintptr_t) p + EGB - lo, MADV_WILLNEED);
        }
        for (int i = 0; i < n; ++i) std::memcpy(bank(2) + (size_t) (e * TW * EGR + i) * EGB, ew.at[e][i], EGB);
        ew.got[e].store(ew.seq, std::memory_order_release);
    }
    void eg_loop() {
        int done = 0;
        std::unique_lock<std::mutex> l(ew.mu);
        for (;;) {
            ew.cv.wait(l, [&] { return ew.quit || ew.seq != done; });
            if (ew.quit) return;
            done = ew.seq, l.unlock();
            for (int e = 0; e < ne; ++e) eg_copy(e);
            l.lock();
        }
    }
    void eg_have(int e) const { while (ew.got[e].load(std::memory_order_acquire) != ew.seq) doze(); }
    // the rows of the tokens ids[t0 .. t1), which follow toks
    void eg_rows(const int* ids, int T) {
        const int p0 = (int) toks.size();
        for (int e = 0; e < ne; ++e) eg_have(e);   // (a window that failed may have left its thread at work)
        for (int t = 0; t < T; ++t) {
            int64_t c[4];   // [3]: the token itself
            for (int k = 0; k < 4; ++k) { const int p = p0 + t - k; c[3 - k] = p < 0 ? -1 : eg_id(p < p0 ? toks[(size_t) p] : ids[p - p0]); }
            for (int e = 0; e < ne; ++e) eg_at(c + 3, e, ew.at[e] + t * EGR);
        }
        {
            std::lock_guard<std::mutex> l(ew.mu);
            ew.T = T;
            if (!eg_ahead) { for (int e = 0; e < ne; ++e) eg_copy(e); return; }
            ++ew.seq;
        }
        ew.cv.notify_all();
    }
    void eg_fetch(const int* ids, int T, int more = -1) {   // more < 0: a window's
        if (!ne) return;
        if (more < 0) return eg_rows(ids, T);
        const int p0 = (int) toks.size();
        const auto has = [&](int b) { const EgIo::Bank& K = io.bk[b]; return K.p0 == p0 && K.T >= T && std::equal(ids, ids + T, K.ids.begin()) && [&] { for (int k = 1; k <= std::min(3, p0); ++k) if (K.c[(size_t) (3 - k)] != eg_id(toks[(size_t) (p0 - k)])) return false; return true; }(); };
        eg_bank ^= 1;   // (the next chunk's, if there is one)
        if (!has(eg_bank)) {
            eg_drop(eg_bank ^ 1);
            std::vector<int> w(toks.end() - std::min(p0, 3), toks.end());
            w.insert(w.begin(), 3 - w.size(), -1);
            eg_start(eg_bank, ids, T, p0, w.data() + 3);
        }
        if (more > TW) {
            const int n = std::min(more, a.chunk);
            std::vector<int> w(3, -1);
            for (int k = 1; k <= 3; ++k) w[(size_t) (3 - k)] = T - k >= 0 ? ids[T - k] : p0 + T - k >= 0 ? toks[(size_t) (p0 + T - k)] : -1;
            eg_start(eg_bank ^ 1, ids + T, n, p0 + T, w.data() + 3);
        }
    }
    void engram(Card& K, const Layer& L, int T) {   // a window's
        float *x = K.ey, *kv = K.ey + (size_t) T * EGW;
        eg_have(L.eg);
        k_eg_rows41<<<T, EGR * 8, 0, K.s>>>(bank(2) + (size_t) (L.eg * TW) * EGR * EGB, x);
        mvq(K, L.ekv, x, EGW, kv, 5 * N, T);
        k_engram41<<<T, BN, 0, K.s>>>(kv, L.egate, K.st, K.rs, eps);
        K.mark("engram");
    }
    void pf_engram(Card& K, const Layer& L, size_t t, int n) {
        constexpr int B = 128;
        for (int i = 0; i < n; i += B) {
            const int m = std::min(B, n - i);
            eg_wait(L.eg, (int) t + i, (int) t + i + m);
            float *x = (float*) K.pf.ey, *kv = x + (size_t) B * EGW;
            k_eg_rows41<<<m, EGR * 8, 0, K.s>>>(eg_host(L.eg) + (t + (size_t) i) * EGR * EGB, x);
            gemm(K, L.ekv, x, EGW, m, kv, 5 * N);
            k_engram41<<<m, BN, 0, K.s>>>(kv, L.egate, K.st + (t + (size_t) i) * HC * N, K.rs + t + i, eps);
        }
        K.mark("engram");
    }
    // the 24 values of the sublayer whose input was just read, from the streams before it
    void mixes(Card& K, const float* fn, const float* base, const float* scale, size_t t, int n) {
        sgemm(K, fn, NMIX, HC * N, K.st + t * HC * N, HC * N, n, K.mix + t * NMIX, NMIX, 0.f);
        k_hc_comb<<<n, 32, 0, K.s>>>(K.mix + t * NMIX, K.rs + t, base, scale, K.hw + t * HWN, heps, iters);
    }
    void mix_ahead(Card& K, const float* fn, const float* base, const float* scale, int T) {   // a window's, beside the sublayer: joined() before its result is written
        const cudaStream_t s2 = fork(K);
        k_mvf<256><<<dim3(NMIX, T), 256, 0, s2>>>(fn, HC * N, K.st, HC * N, K.mix, NMIX);
        k_hc_comb<<<T, 32, 0, s2>>>(K.mix, K.rs, base, scale, K.hw, heps, iters);
    }
    static int kind_of(const Layer& L) { return L.ratio == 0 ? 0 : L.ratio == 2 ? 1 : 2; }
#else
    void eg_fetch(const int*, int, int = -1) {}
    static int kind_of(const Layer& L) { return L.ratio == R4 ? 1 : L.ratio ? 2 : 0; }
    void tables(Card& K) {
        std::vector<uint16_t> m2(512 * 8), m3(256 * 4), sg(128 * 8), mx(256 * 2);
        for (int i = 0; i < 512; ++i)
            for (int j = 0; j < 8; ++j) m2[(size_t) i * 8 + j] = f2h((float) ((iq2xs_grid[i] >> (8 * j)) & 255));
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 4; ++j) m3[(size_t) i * 4 + j] = f2h((float) ((iq3xxs_grid[i] >> (8 * j)) & 255));
        for (int i = 0; i < 128; ++i)
            for (int j = 0; j < 8; ++j) sg[(size_t) i * 8 + j] = ((j < 7 ? i >> j : __builtin_popcount(i)) & 1) ? 0x8000 : 0;
        static const int v[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 2; ++j) {
                const int q = (i >> (4 * j)) & 15;
                mx[(size_t) i * 2 + j] = f2h((float) (q & 8 ? -v[q & 7] : v[q & 7]));
            }
        K.tab.iq2 = (uint4*) K.up(m2.data(), m2.size()), K.tab.iq3 = (uint2*) K.up(m3.data(), m3.size());
        K.tab.sgn = (uint4*) K.up(sg.data(), sg.size()), K.tab.mx = (uint32_t*) K.up(mx.data(), mx.size());
    }
#endif
    void buffers(Card& K) {
        auto f = [&](size_t n) { return (float*) K.dalloc(n * 4); };
        Pf& P = K.pf;
        P.TC = a.chunk, P.TA = std::min(P.TC, env_i("DS4_PF_TA", 448));
        const size_t T = (size_t) std::max(TW, P.TC), A = (size_t) std::max(TW, P.TA);   // a chunk's tokens, the attention's at a time
        K.ldS = (std::max(WIN + ITOP, V41 ? 0 : WIN + ctx / R128 + 1) + 127) & ~127, K.ldi = V41 ? (ctx + 8) & ~7 : ctx / R4 + 1;
        rows_at(K, K.win, TW, TW, TW, [&](size_t n) { return K.dalloc(n); }, true);
        static_cast<Rows&>(K) = K.win;
        K.ey = f((size_t) TW * std::max(TK * N, V41 ? 6144 + 5 * N + ctx / 8 + 16 : 0)), K.eh = (__half*) K.dalloc((size_t) TW * TK * FEC * 2);
        K.lg = f((size_t) std::max(TW, a.logits ? P.TA : 0) * VH);
        auto mapped = [&](size_t n) {
            void* p;
            CK(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(p, 0, n);
            return p;
        };
        K.hsel = (int*) mapped((size_t) NL * TW * TK * 4), K.jobs = (Job*) mapped((size_t) NL * TW * TK * sizeof(Job)), K.ham = (float*) mapped(2 * A * 4);
        if (K.c == 0) hx = (uint32_t*) mapped((size_t) TW * N * 4), hxs = (float*) mapped(TW * 4), hsel = (uint32_t*) mapped((size_t) NL * TW * TK * 4), hw = (float*) mapped(TW * TK * 4), hy = (float*) mapped((size_t) TW * N * 4);
        if (K.c == 0) hemb = (float*) mapped((size_t) T * N * 4), hfix = (uint8_t*) mapped((size_t) std::max(1, hash) * T * TK);
        if (K.c == 0) {
            K.gmix = f(TW * NMIX), K.gx = f((size_t) TW * N), K.glogit = f((size_t) TW * NE), K.gwsel = f(TW * TK), K.gsel = (int*) K.dalloc(TW * TK * 4);
            hgs = (uint32_t*) mapped((size_t) NL * TW * TK * 4), hgw = (float*) mapped(TW * TK * 4);
        }
        if (mtp) {
            if (!V41) K.mst = f((size_t) TW * HC * N), K.mrs = f(TW), K.mxe = f((size_t) TW * N), K.mye = f((size_t) TW * N), K.mxh = f((size_t) TW * HC * N), K.myh = f((size_t) TW * HC * N);
            K.mlg = f((size_t) (V41 ? TW : 1) * VH);
            K.mham = (float*) mapped(16);
            if (K.c == 0) memb = (float*) mapped((size_t) TW * N * 4);
#ifdef DS41
            K.df = f((size_t) 3 * 256 * N), K.dy = f((size_t) TW * N), K.dx = f((size_t) TW * N);
            if (K.c == 0) hw1 = (float*) mapped((size_t) K.dw2.cols * 4);
#endif
        }
        void* in = nullptr;
        if (far) CK(cudaHostAlloc(&in, (size_t) (XR + 1) << 16, cudaHostAllocPortable | cudaHostAllocMapped));
        else in = K.dalloc((size_t) (XR + 1) << 16);
        K.in = (unsigned long long*) (((uintptr_t) in + 0xffff) & ~(uintptr_t) 0xffff);   // each exchange's rows in a page of 64 KiB
        static_assert(TW * N / 2 * 8 <= 65536, "an exchange must fit a page");
        if (far) std::memset(K.in, 0, (size_t) XR << 16);
        else CK(cudaMemset(K.in, 0, (size_t) XR << 16));
        for (auto& w : K.hcg) w = (unsigned long long*) K.dalloc((size_t) TW * HcG * 8), CK(cudaMemset(w, 0, (size_t) TW * HcG * 8));
        if (P.TC && K.c == 0) {
            const size_t n = (size_t) (phn = std::min(P.TC, spec_min));
            phx = (float*) mapped(n * N * 4), phy = (float*) mapped(n * N * 4), phw = (float*) mapped(n * TK * 4);
        }
        if (P.TC && !cpub && pf_share > 0 && CpuBatch::supported()) {
            const int nt = env_i("DS4_PF_THREADS", env_i("DS4_CPU_THREADS", 1) ? (int) std::thread::hardware_concurrency() / 2 : 0);
            if (nt > 0) cpub.reset(new CpuBatch(std::max(nt, (int) std::thread::hardware_concurrency() / 2))), cpub->use(nt);
        }
        if (P.TC) pf_buffers(K, mapped), K.big_b = chunk_at(K, nullptr, P.TC);
    }
    static constexpr int RMIN = V41 ? 1 : R4;   // the smallest compression ratio with lists
    int CTB = 2048;                                                  // V4.1: a token's candidate blocks of 8 latents (attention.indexer.candidate_top_k_blocks)
    int cwords() const { return ctx > 8 * CTB ? (ctx / 8 + 32) / 32 : 1; }
    template <class F> void rows_at(Card& K, Rows& R, size_t T, size_t A, size_t AI, F get, bool win_buf = false) {
        auto f = [&](size_t n) { return (float*) get(n * 4); };
        R.st = f(T * HC * N), R.rs = f(T), R.mix = f(T * NMIX), R.hw = f(T * HWN), R.x = f(T * N), R.xs = f(T);
        R.xh = (__half*) get(T * N * 2);
        R.ay = f(T * N), R.qr = f(T * QR), R.q = f(A * NHC * HD), R.iq = f((size_t) AI * IH * ID), R.iw = f(T * IH);
        R.score = f((size_t) AI * (size_t) K.ldi), R.S = f(A * NHC * (size_t) K.ldS), R.ao = f(A * NHC * HD), R.lo = f(A * OGC * ORK);
        R.part = f(T * N), R.logit = f(T * NE), R.wsel = f(T * TK);
        for (int o = 0; o < NC; ++o)
            for (int b = 0; b < 2; ++b) R.recv[o][b] = o == K.c ? nullptr : (win_buf ? f(T * N) : (float*) get(T * (((size_t) N * 2 + 16 + 3) / 4) * 4));
        R.gu = f(T * 2 * FEC), R.sh = f(T * FEC);
        R.sel = (int*) get(T * TK * 4), R.list = (int*) get(T * ITOP * 4);
        R.cand = (unsigned*) get((ctx / RMIN >= TKMIN ? (size_t) AI : 1) * 2 * TKC * 4);
        R.cbits = (unsigned*) get((V41 ? T * (size_t) cwords() : 1) * 4);
    }
    // the buffers of a chunk of T tokens at base; what they need. They are the memory of the last slots of pool 0 (Engine::lent) that a chunk
    // borrows: between prompts it holds experts, and a short prompt takes only a few of them
    size_t chunk_at(Card& K, uint8_t* base, int T) {
        size_t at = 0;
        auto get = [&](size_t n) {
            uint8_t* p = base + at;
            at += (n + 0xffff) & ~(size_t) 0xffff;
            return (void*) p;
        };
        // slices: attention's (a long context's scores take room), the indexer's
        static const int ta = env_i("DS4_PF_TA", 0);
        K.pf.TA = std::min(T, ta ? ta : std::max(384, std::min(1024, (2 << 20) / K.ldS / 128 * 128)));
        K.pf.TI = std::min(T, std::max(128, std::min(1152, (8 << 20) / K.ldi / 128 * 128)));
        rows_at(K, K.big, (size_t) std::max(TW, T), (size_t) std::max(TW, std::min(T, K.pf.TA + 128)), (size_t) std::max(TW, K.pf.TI), get);
        pf_rows(K, (size_t) T, get);
        return at;
    }
    // -------------------------------------------------------------- phase: a chunk of a prompt
    int spec_min = env_i("DS4_PF_SPEC", 768);     // chunks of at least this many tokens copy a layer's experts before its picks are known
    static int PB() { static const int n = env_i("DS4_PF_PICKS", 4096); return n; }    // the most picks a kernel's pass holds
    size_t arena_of(size_t T) const { return 4096 + (size_t) NE * 8 + (T * TK / MPL + 2 * NE) * sizeof(MoeTile) + T * TK * 4 + T * TK * sizeof(SumRow) + 1024; }
    template <class F> void pf_buffers(Card& K, F mapped) {
        Pf& P = K.pf;
        CK(cublasCreate(&P.cb) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
        cublasSetStream(P.cb, K.s);
        cublasSetAtomicsMode(P.cb, CUBLAS_ATOMICS_NOT_ALLOWED);
        const size_t picks = (size_t) P.TC * TK;
        P.arena = arena_of(P.TC);
        P.harena = (uint8_t*) mapped(P.arena * NL);
        P.hsel = (int*) mapped(picks * 4);
        size_t mb = 0;
        for (const Layer& L : K.L) mb = std::max(mb, L.fmt.bytes);
        P.stage_b = mb * BX;
        CK(cudaStreamCreateWithFlags(&P.cps, cudaStreamNonBlocking)), CK(cudaStreamCreateWithFlags(&P.px, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&P.ev_p, cudaEventDisableTiming));
        for (cudaEvent_t* e : {P.ev_h[0], P.ev_h[1], P.ev_t, P.ev_q, P.ev_l, P.ev_b, P.ev_x}) for (int i = 0; i < Pf::SMAX; ++i) CK(cudaEventCreateWithFlags(&e[i], cudaEventDisableTiming));
        for (cudaEvent_t* e : {P.ev_r, P.ev_f, P.ev_s, P.ev_y, P.ev_yc}) for (int i = 0; i < Pf::SMAX; ++i) CK(cudaEventCreateWithFlags(&e[i], cudaEventDisableTiming));
        P.ln[0].s = K.s, CK(cudaStreamCreateWithFlags(&P.ln[1].s, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&P.ev_i, &P.ev_g, &P.ev_m[0], &P.ev_m[1], &P.ev_e, &P.ev_n, &P.ev_o[0], &P.ev_o[1], &P.ev_a}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&P.dn, cudaStreamNonBlocking)), CK(cudaStreamCreateWithFlags(&P.up, cudaStreamNonBlocking));
        if (cpub && !K.c)
            for (Share& S : share) {
                const size_t n = (size_t) std::min(P.TC, std::max(JOB, P.TC / 2) + 2304);   // (a job ends with a slice: DS4_PF_TA up to 2048)
                S.x = (uint8_t*) mapped(n * N), S.xs = (float*) mapped(n * XB * 4), S.w = (float*) mapped(n * TK * 4), S.y = (uint16_t*) mapped(n * N * 2), S.row = (int*) mapped(n * 4);
            }
        for (Share& S : share) CK(cudaEventCreateWithFlags(&S.ev_u[K.c], cudaEventDisableTiming));
        for (int i = 0; i < NSB; ++i)
            CK(cudaEventCreateWithFlags(&P.ev_c[i], cudaEventDisableTiming)), CK(cudaEventCreateWithFlags(&P.ev_d[i], cudaEventDisableTiming));
    }
    template <class F> void pf_rows(Card& K, size_t T, F get) {
        Pf& P = K.pf;
        const size_t A = std::min(T, (size_t) P.TA + 128), pb = std::min(std::max((size_t) PB(), T), T * TK);
        P.x16 = (__half*) get(std::max(T, A * OGC) * N * 2);
        P.w32 = (float*) get((size_t) NE * N * 4), P.fn = (float*) get(V41 ? 4 : (size_t) NMIX * HC * N * 4), P.ffn = (float*) get(V41 ? 4 : (size_t) NMIX * HC * N * 4);
        if (cpub) {
            P.x8 = (uint8_t*) get(T * N), P.x8s = (float*) get(T * XB * 4), P.yr = (int*) get((T + 4) * 4);
            P.yd = (__half*) get((T < (size_t) std::max(1024, split_min) ? T : std::max((size_t) 1024, T / 2 + 64 * (T / (size_t) P.TA + 2))) * N * 2);
        }
        P.xs = (float*) get(std::max(T, A * OGC) * 4), P.qh = (__half*) get(T * QR * 2), P.qs = (float*) get(T * 4), P.ih = (__half*) get((size_t) P.TI * IH * ID * 2), P.is16 = (float*) get((size_t) P.TI * 4), P.emb = (float*) get(T * N * 4), P.fix = (uint8_t*) get(T * TK);
        P.raw = (__half*) get((WIN + T) * HD * 2);
        P.ck = (float*) get((R128 + T) * (V41 ? 1 : 2) * HD * 4), P.cs = (float*) get((R128 + T) * (V41 ? 1 : 2) * HD * 4);
        P.ik = (float*) get(V41 ? 4 : (R128 + T) * 2 * ID * 4), P.is = (float*) get(V41 ? 4 : (R128 + T) * 2 * ID * 4);
        P.hv = (__half*) get(pb * FEC * 2), P.eh = (__half*) get(pb * FEC * 2);
        // (V4.1 also keeps the candidate blocks' keys in it, ctx / 8 a token, and 128 tokens' Engram rows)
        const size_t eyb = std::max(pb * N * 2, V41 ? std::max((size_t) P.TI * (size_t) (K.ldi / 8), (size_t) 128 * (6144 + 5 * N)) * 4 : (size_t) 0);
        P.ey = (__half*) get(eyb);
        const Rows& R = K.big;
        const size_t I = (size_t) P.TI;
        for (int k = 0; k < 2; ++k) {
            Pf::Lane& l = P.ln[k];
            auto f = [&](float* first, size_t n) { return k ? (float*) get(n * 4) : first; };
            l.q = f(R.q, A * NHC * HD), l.S = f(R.S, A * NHC * (size_t) K.ldS), l.qa = f(R.ao, A * NHC * HD / 2), l.mx = (float*) get(A * NHC * (size_t) (K.ldS / 128) * 4), l.lo = f(R.lo, A * OGC * ORK), l.iq = f(R.iq, I * IH * ID), l.score = f(R.score, I * (size_t) K.ldi);
            l.cand = (unsigned*) f((float*) R.cand, (ctx / RMIN >= TKMIN ? I : 1) * 2 * TKC), l.x16 = (__half*) f((float*) P.x16, std::max(T, A * OGC) * N / 2), l.xs = f(P.xs, std::max(T, A * OGC));
            l.ih = (__half*) f((float*) P.ih, I * IH * ID / 2), l.is16 = f(P.is16, I), l.hv = (__half*) f((float*) P.hv, pb * FEC / 2), l.eh = (__half*) f((float*) P.eh, pb * FEC / 2), l.ey = (__half*) f((float*) P.ey, eyb / 4);
        }
        P.darena = (uint8_t*) get(arena_of(T)), P.stage = (uint8_t*) get(P.stage_b * NSB);
    }
    // a matrix as the chunk's products take it: the Q8_0 rows themselves (f16 pairs), or widened to f32 at out
    void sgemm(Card& K, const float* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy, float beta) {
        const float one = 1.f;
        const cublasStatus_t st = cublasSgemm(K.pf.cb, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, W, cols, X, ldx, &beta, Y, ldy);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("ds4: cublasSgemm failed (" + std::to_string((int) st) + ")");
    }
    // G matrices of nr rows times the f16 rows X (k_rows_half<1>'s, scales xs): tiles of 128 tokens, a rest of up to 64 in one of 64
    void gemm8(Card& K, const Q8& W, int r0, int cols, int nr, int G, const __half* X, const float* xs, int T, float* Y, int ldy, int acc) {
        const int rest = T % 128, T1 = rest && rest <= 64 ? T - rest : T;
        const size_t k = (size_t) r0 * (size_t) (cols / 32);
        if (W.n5) {
            const int8_t* q = (const int8_t*) (W.n5 + k);
            const uint16_t* s = (const uint16_t*) (W.m5 + k);
            if (T1) k_gemm8<128, 32, 3, true><<<dim3((T1 + 127) / 128, nr / BR8, G), 128, 0, K.s>>>(q, W.h5 + k, s, cols, nr, X, xs, 0, T1, Y, ldy, acc);
            if (T1 < T) k_gemm8<64, 16, 6, true><<<dim3(1, nr / BR8, G), 64, 0, K.s>>>(q, W.h5 + k, s, cols, nr, X, xs, T1, T, Y, ldy, acc);
            return;
        }
        const int8_t* q = W.q + k * 32;
        const uint16_t* s = W.s + k;
        if (T1) k_gemm8<128, 32, 3><<<dim3((T1 + 127) / 128, nr / BR8, G), 128, 0, K.s>>>(q, nullptr, s, cols, nr, X, xs, 0, T1, Y, ldy, acc);
        if (T1 < T) k_gemm8<64, 16, 6><<<dim3(1, nr / BR8, G), 64, 0, K.s>>>(q, nullptr, s, cols, nr, X, xs, T1, T, Y, ldy, acc);
    }
    // Y[t][0 .. nr) = X[t] . W^T (+ Y), W's rows r0 .. r0 + nr - 1
    void gemm(Card& K, const Q8& W, int r0, int nr, const float* X, int ldx, int T, float* Y, int ldy, int acc = 0) {
        Pf& P = K.pf;
        k_rows_half<1><<<T, 256, 0, K.s>>>(X, ldx, W.cols, P.x16, P.xs);
        gemm8(K, W, r0, W.cols, nr, 1, P.x16, P.xs, T, Y, ldy, acc);
    }
    void gemm(Card& K, const Q8& W, const float* X, int ldx, int T, float* Y, int ldy) { gemm(K, W, 0, W.rows, X, ldx, T, Y, ldy); }
    void rows_cp(Card& K, const void* src, Ring rs, void* dst, Ring rd, int p0, int n, int words) {
        if (n > 0) k_cp_rows<<<n, 256, 0, K.s>>>((const unsigned*) src, rs, (unsigned*) dst, rd, p0, words);
    }
    // A chunk runs through a layer in slices, so that the copies between the cards and the CPU's experts hide behind the compute. Of a slice's tokens
    // card 0 has the first half and card 1 the second one (cut where a block of 128 positions ends): their streams, inputs, picks, and what both cards need of them but one can compute
    // (q_a, kv, the compressors' rows and blocks, the indexer's lists, the FFN's inputs) goes to the other. The heads and the experts' halves are for all tokens, the parts of
    // the other card's tokens go there
    struct Cut { int cut[NC + 1]; int a() const { return cut[0]; } int b() const { return cut[NC]; } };
    struct Span { int a, b; };
    std::vector<Cut> sl;                           // this chunk's slices
    bool two = false;                              // each card has half of a slice's tokens (false: both have all)
    bool plain = false;                            // dumps or --check: a step ends for the whole chunk before the next one begins
    // The tokens whose outputs somebody reads, layer by layer: of the last layer's, those of the text's last ones. (V4.1: the layers behind the last one that
    // makes latents read, of the tokens before theirs, only the WIN - 1 last ones' rows: a layer further down every time WIN - 1 tokens more count, up to
    // that layer, whose latents need all tokens. A long text's chunks but the last one or two so end there, and nothing is lost)
    std::vector<int> lo_;                          // [layer] the first one of this chunk (its end: none)
    int rest = 0, lack = 0;                        // tokens of the same text behind this chunk; how many must follow until every layer is right again
    int src_last = NM_MAX;                         // the last layer that makes latents (V4: every layer)
    int prune = env_i("DS4_PRUNE", 1);
    static constexpr int NM_MAX = 1 << 20;
    void plan_layers(int T) {
        lo_.assign((size_t) NM, 0), lack = 0;
        if (plain || a.logits) return;
        if (!V41 || !prune) { lo_[(size_t) NM - 1] = std::max(0, T - KEEP); return; }
        long lo = (long) T + rest - KEEP;
        for (int il = NM - 1; il >= src_last; --il, lo -= WIN - 1) lo_[(size_t) il] = (int) std::max(0l, std::min(lo, (long) T));
        lack = std::min(rest, KEEP + (NM - 1 - src_last) * (WIN - 1));
    }
    int lo_in(int il) const { return il ? lo_[(size_t) il - 1] : 0; }
    int first(int lo) const { int i = 0; while (i < (int) sl.size() && sl[(size_t) i].b() <= lo) ++i; return i; }   // the first slice with tokens from lo on
    int from(int il) const { return first(lo_[(size_t) il]); }
    int count(int il) const { return sl.back().b() - lo_[(size_t) il]; }
    int job_max = std::min((int) JOB, env_i("DS4_PF_JOB", JOB));   // the tokens of a chunk that are one job for the CPU
    int split_min = env_i("DS4_PF_SPLIT", 1024);   // from this many tokens on (a big number: never)
    void slices(int T, int p0) {
        const int ta = cards[0].pf.TA, ns = (T + ta - 1) / ta;
        auto at = [&](long t) { return (int) ((p0 + t + 64) / 128 * 128 - p0); };
        plain = a.check;
        for (auto& n : dnames) plain |= n != "none";
        two = T >= split_min && T >= 1024 && !plain, sl.clear();
        for (int i = 0; i < ns; ++i) {
            const int a = i ? at((long) T * i / ns) : 0, b = i + 1 < ns ? at((long) T * (i + 1) / ns) : T;
            Cut c{};
            c.cut[0] = a;
            for (int k = 1; k < NC; ++k) c.cut[k] = two ? std::max(c.cut[k - 1], std::min(b, at(a + (long) (b - a) * k / NC))) : b;
            c.cut[NC] = b;
            sl.push_back(c);
        }
        plan_layers(T);
    }
    Span own(int c, int i, int lo = 0) const {     // card c's tokens of slice i from lo on (maybe none)
        const Span s = two ? Span{sl[(size_t) i].cut[c], sl[(size_t) i].cut[c + 1]} : Span{sl[(size_t) i].a(), sl[(size_t) i].b()};
        return {std::max(s.a, lo), std::max(s.b, lo)};
    }
    static constexpr int KEEP = WIN + TW;          // the last tokens whose streams both cards need after the chunk (the draft head, the next window)
    int share_min = env_i("DS4_PF_SHARE_MIN", 384);
    bool shared(int il) const { return !jobs_.empty() && count(il) >= share_min; }   // the CPU has a part of its experts
    Span jspan(int il, int k) const {              // job k's tokens in a layer (maybe none)
        const SliceRun& J = jobs_[(size_t) k];
        const int b = sl[(size_t) J.i1 - 1].b();
        return {std::min(b, std::max(sl[(size_t) J.i0].a(), lo_[(size_t) il])), b};
    }
    int jfirst(int il, int k) const { return std::max(jobs_[(size_t) k].i0, from(il)); }
    int lanes = env_i("DS4_PF_LANES", 2);
    // what follows runs on lane k
    void lane(Card& K, int k) {
        Pf& P = K.pf;
        K.ln = lanes > 1 ? k & 1 : 0;
        const Pf::Lane& l = P.ln[K.ln];
        if (K.s != l.s) cublasSetStream(P.cb, l.s);
        K.s = l.s, K.q = l.q, K.iq = l.iq, K.score = l.score, K.S = l.S, P.qa = l.qa, P.mx = l.mx, K.lo = l.lo, K.cand = l.cand;
        P.x16 = l.x16, P.xs = l.xs, P.ih = l.ih, P.is16 = l.is16, P.hv = l.hv, P.eh = l.eh, P.ey = l.ey;
    }
    void meet(Card& K) {   // both lanes go on when both are here; back to the first
        Pf& P = K.pf;
        for (int k = 0; k < 2; ++k) CK(cudaEventRecord(P.ev_m[k], P.ln[k].s));
        for (int k = 1; k >= 0; --k) CK(cudaStreamWaitEvent(P.ln[k].s, P.ev_m[1 - k], 0)), lane(K, k), K.mark("lanes: wait");
    }
    // to the same place on the other card, behind what K.s has so far (px waits for ev_p)
    void after(Card& K, cudaStream_t s) { CK(cudaEventRecord(K.pf.ev_p, K.s)), CK(cudaStreamWaitEvent(s, K.pf.ev_p, 0)); }
    void send_to(Card& K, int dst, const void* mine, void* theirs, size_t bytes) {
        if (!bytes) return;
        const Card& O = cards[dst];
        if (O.dev == K.dev) CK(cudaMemcpyAsync(theirs, mine, bytes, cudaMemcpyDeviceToDevice, K.pf.px));
        else CK(cudaMemcpyPeerAsync(theirs, O.dev, mine, K.dev, bytes, K.pf.px));
    }
    static constexpr int ANY = 0x7fffffff;
    static Ring in_chunk(int before, int p0) { return {before - p0, ANY}; }   // position -> row of a chunk's buffer that begins with the rows before it
    // a slice's inputs, q_a, kv, and the compressors' rows
    void pf_front(Card& K, int il, int i, int T, int p0) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const Span o = own(K.c, i, lo_in(il));
        const size_t t = (size_t) o.a;
        const int n = o.b - o.a, crows = L.crows;
        const Ring r1 = in_chunk(WIN, p0), c1 = in_chunk(R128, p0), r0{0, 2 * WIN - 1}, c0{0, crows - 1};
        if (i == first(lo_in(il))) {
            if (!V41) k_unweave<<<NMIX * HC * N / 1024, 256, 0, K.s>>>((const float4*) L.afn, P.fn);
            // the rows before the chunk out of the rings, the chunk's own behind them
            const int nb = std::min(p0, WIN), bc = std::min(p0, crows == 16 ? 8 : R128);
            rows_cp(K, L.raw, r0, P.raw, r1, p0 - nb, nb, HD / 2);
            if (L.cr) rows_cp(K, L.ck, c0, P.ck, c1, p0 - bc, bc, L.cw), rows_cp(K, L.cs, c0, P.cs, c1, p0 - bc, bc, L.cw);
            if (L.ratio == R4) rows_cp(K, L.ik, c0, P.ik, c1, p0 - bc, bc, 2 * ID), rows_cp(K, L.is, c0, P.is, c1, p0 - bc, bc, 2 * ID);
            CK(cudaEventRecord(P.ev_i, K.s));
        } else
            CK(cudaStreamWaitEvent(K.s, P.ev_i, 0)), K.mark("lanes: wait");
        if (!n) {
            CK(cudaEventRecord(P.ev_r[i], K.s)), CK(cudaEventRecord(P.ev_t[i], P.px));
            return;
        }
#ifdef DS41
        if (L.eg >= 0) pf_engram(K, L, t, n);
        k_step41<<<n, BN, 0, K.s>>>(HcIn{}, K.st + t * HC * N, K.hw + t * HWN, K.rs + t, L.anorm, K.x + t * N, nullptr, nullptr, eps, nullptr, 0);
        mixes(K, L.afn, L.abase, L.ascale, t, n);
#else
        sgemm(K, P.fn, NMIX, HC * N, K.st + t * HC * N, HC * N, n, K.mix + t * NMIX, NMIX, 0.f);
        k_hc_read<<<n, 1024, 0, K.s>>>(K.st + t * HC * N, K.mix + t * NMIX, K.rs + t, L.abase, L.ascale, L.anorm, K.x + t * N, nullptr, nullptr, K.hw + t * HWN, eps, heps, iters);
#endif
        K.mark("streams in");
        gemm(K, L.aw, K.x + t * N, N, n, K.ay + t * L.aw.rows, L.aw.rows);
        K.mark("att: q_a, kv");
#ifdef DS41
        k_att_prep41<<<n, BN, 0, K.s>>>(K.ay + t * L.aw.rows, L.aw.rows, L.qn, L.kn, L.freq, L.cr, p0 + o.a, K.qr + t * QR, AttSrc{P.raw, P.ck, P.cs, nullptr, nullptr, r1, c1}, eps);
#else
        k_att_prep<<<n, 512, 0, K.s>>>(K.ay + t * L.aw.rows, L.aw.rows, L.qn, L.kn, L.freq, L.ape, L.iape, L.ratio, p0 + o.a, K.qr + t * QR, AttSrc{P.raw, P.ck, P.cs, P.ik, P.is, r1, c1}, eps);
#endif
        k_rows_half<1><<<n, 256, 0, K.s>>>(K.qr + t * QR, QR, QR, P.qh + t * QR, P.qs + t);
        CK(cudaEventRecord(P.ev_r[i], K.s));
        if (two) {
            const size_t r = (WIN + t) * HD;
            after(K, P.px);
            for (int dst = 0; dst < NC; ++dst) {
                if (dst == K.c) continue;
                Card& O = cards[dst];
                send_to(K, dst, P.raw + r, O.pf.raw + r, (size_t) n * HD * 2);
                send_to(K, dst, P.qh + t * QR, O.pf.qh + t * QR, (size_t) n * QR * 2), send_to(K, dst, P.qs + t, O.pf.qs + t, (size_t) n * 4);
                // the compressors' rows that the other cards need too
                auto rows = [&](int a, int b) {
                    if (a >= b) return;
                    const size_t k = (size_t) (R128 + a), m = (size_t) (b - a) * 4;
                    send_to(K, dst, P.ck + k * L.cw, O.pf.ck + k * L.cw, m * L.cw), send_to(K, dst, P.cs + k * L.cw, O.pf.cs + k * L.cw, m * L.cw);
                    if (L.ratio == R4) send_to(K, dst, P.ik + k * 2 * ID, O.pf.ik + k * 2 * ID, m * 2 * ID), send_to(K, dst, P.is + k * 2 * ID, O.pf.is + k * 2 * ID, m * 2 * ID);
                };
                if (L.ratio == R4) rows(o.b - 4, o.b);
                if (L.cr) rows(std::max(o.a, T - crows), o.b);
            }
            CK(cudaEventRecord(P.ev_t[i], P.px));
        }
        K.mark("att: rows, compress");
    }
    // the compressed blocks that end in this card's tokens
    void pf_blocks(Card& K, int il, int i, int p0) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const Span o = own(K.c, i, lo_in(il));
        const Ring c1 = in_chunk(R128, p0);
        const int pa = p0 + o.a, n = o.b - o.a, b0 = L.cr ? pa / L.cr : 0, nb = L.cr ? (p0 + o.b) / L.cr - b0 : 0;
        if (i) CK(cudaStreamWaitEvent(K.s, P.ev_r[i - 1], 0));
        if (two)
            for (int src = 0; src < NC; ++src) {
                if (src == K.c) continue;
                if (src < K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_t[i], 0));
                else if (i) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_t[i - 1], 0));
            }
        K.mark("wait: rows");
#ifdef DS41
        if (nb) {
            float *lat = (float*) P.ey, *key = lat + (size_t) nb * HD;
            k_latent41<<<nb, HD, 0, K.s>>>(P.ck, P.cs, c1, L.cr, pa, L.cn, L.freq, L.comp, lat, eps);
            sgemm(K, L.ik41, ID, HD, lat, HD, nb, key, ID, 0.f);
            k_ikey41<<<nb, ID, 0, K.s>>>(key, L.icn, L.cr, b0, L.freq, L.icomp, eps);
        }
#else
        if (nb && L.ratio == R4) {
            k_compress<HD, R4><<<nb, HD, 0, K.s>>>(P.ck, P.cs, c1, pa, n, L.cn, L.freq, L.comp, eps);
            k_compress<ID, R4><<<nb, ID, 0, K.s>>>(P.ik, P.is, c1, pa, n, L.icn, L.freq, L.icomp, eps);
        } else if (nb)
            k_compress<HD, R128><<<nb, HD, 0, K.s>>>(P.ck, P.cs, c1, pa, n, L.cn, L.freq, L.comp, eps);
#endif
        CK(cudaEventRecord(P.ev_f[i], K.s));
        if (two) {
            after(K, P.px);
            for (int dst = 0; dst < NC; ++dst) {
                if (dst == K.c) continue;
                Layer& R = cards[dst].L[(size_t) il];
                if (nb) send_to(K, dst, L.comp + (size_t) b0 * HD, R.comp + (size_t) b0 * HD, (size_t) nb * HD * 2);
                if (nb && L.icomp) send_to(K, dst, L.icomp + (size_t) b0 * ID, R.icomp + (size_t) b0 * ID, (size_t) nb * ID * 2);
            }
            CK(cudaEventRecord(P.ev_q[i], P.px));
        }
        K.mark("att: rows, compress");
    }
    // the chunk's last rows back into the rings
    void pf_keep(Card& K, int il, int T, int p0) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const int ns = (int) sl.size(), crows = L.crows, k = std::min(T, crows), kr = std::min(T, 2 * WIN);
        const Ring r1 = in_chunk(WIN, p0), c1 = in_chunk(R128, p0), c0{0, crows - 1};
        lane(K, ns - 1);   // (its attention follows there, and with it all that the next layer waits for)
        for (int i = std::max(0, ns - 2); i < ns; ++i) CK(cudaStreamWaitEvent(K.s, P.ev_f[i], 0));
        if (two) for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_q[ns - 1], 0));
        rows_cp(K, P.raw, r1, L.raw, Ring{0, 2 * WIN - 1}, p0 + T - kr, kr, HD / 2);
        if (L.cr) rows_cp(K, P.ck, c1, L.ck, c0, p0 + T - k, k, L.cw), rows_cp(K, P.cs, c1, L.cs, c0, p0 + T - k, k, L.cw);
        if (L.ratio == R4) rows_cp(K, P.ik, c1, L.ik, c0, p0 + T - k, k, 2 * ID), rows_cp(K, P.is, c1, L.is, c0, p0 + T - k, k, 2 * ID);
    }
    static bool listed(const Layer& L) { return V41 ? L.ratio != 0 : L.ratio == R4; }   // its blocks: at most ITOP, by a list
    static constexpr int OAC = NH * HD / OG;   // an output group's columns
    // the indexer: the lists of the tokens with more than ITOP blocks
    bool picks_blocks(const Layer& L, int i, int p0) const { return L.lists && p0 + sl[(size_t) i].b() > L.ratio * (ITOP + 1) - 1; }
#ifdef DS41
    // from 16384 latents on: the candidate layer names a token's best blocks of 8, the lists of the layers behind it take from those only
    void candidates(Card& K, const Layer& L, float* score, int p0, int t0, int n, unsigned* tmp, cudaStream_t s) {
        const int nc = (p0 + t0 + n) / L.ratio;
        if (!L.cand || nc <= 8 * CTB) return;
        if (L.cand == 1) k_cand41<<<n, 1024, 0, s>>>(score, K.ldi, p0, t0, L.ratio, CTB, tmp, K.ldi / 8, K.cbits, cwords());
        else k_mask41<<<dim3((nc + 2047) / 2048, n), 256, 0, s>>>(score, K.ldi, p0, t0, L.ratio, CTB, K.cbits, cwords());
    }
#endif
    void pf_lists(Card& K, int il, int i, int p0) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const Span o = own(K.c, i, lo_[(size_t) il]);
        if (i) CK(cudaStreamWaitEvent(K.s, P.ev_f[i - 1], 0));
        if (two) for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_q[i], 0));
        K.mark("wait: blocks");
        const int first = std::max(o.a, L.ratio * (ITOP + 1) - 1 - p0);
        if (first < o.b) {
            sgemm(K, L.iproj, IH, N, K.x + (size_t) first * N, N, o.b - first, K.iw + (size_t) first * IH, IH, 0.f);
            K.mark("idx: weights");
        }
        for (int t0 = first; t0 < o.b; t0 += P.TI) {
            const int n = std::min(P.TI, o.b - t0), nc = (p0 + t0 + n) / L.ratio;
            gemm8(K, L.iqb, 0, QR, IH * ID, 1, P.qh + (size_t) t0 * QR, P.qs + t0, n, K.iq, IH * ID, 0);
            k_q<ID, false><<<dim3(IH / 8, n), 256, 0, K.s>>>(K.iq, IH, p0 + t0, L.freq, eps);
            k_rows_half<0><<<n, 256, 0, K.s>>>(K.iq, IH * ID, IH * ID, P.ih, P.is16);
            K.mark("idx: q");
#ifdef DS41
            k_idx_score41<4><<<dim3((nc + 511) / 512, n), 64, 0, K.s>>>(P.ih, K.iw + (size_t) t0 * IH, L.icomp, p0 + t0, K.ldi, L.ratio, K.score);
            candidates(K, L, K.score, p0, t0, n, (unsigned*) P.ey, K.s);
#else
            k_idx_score8<4><<<dim3((nc + 255) / 256, n), 64, 0, K.s>>>(P.ih, P.is16, K.iw + (size_t) t0 * IH, L.icomp, p0 + t0, K.ldi, K.score);
#endif
            K.mark("idx: scores");
            k_topk<<<n, 1024, 0, K.s>>>(K.score, K.ldi, p0, t0, K.list, K.cand, L.ratio);
            if (two) { after(K, P.px); for (int dst = 0; dst < NC; ++dst) if (dst != K.c) send_to(K, dst, K.list + (size_t) t0 * ITOP, cards[dst].list + (size_t) t0 * ITOP, (size_t) n * ITOP * 4); }
            K.mark("idx: top");
        }
        if (two) CK(cudaEventRecord(P.ev_l[i], P.px));
    }
    void pf_attend(Card& K, int il, int i, int p0) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const int t0 = std::max(sl[(size_t) i].a(), lo_[(size_t) il]), n = sl[(size_t) i].b() - t0, pe = p0 + t0 + n, nc = L.ratio ? pe / L.ratio : 0;
        const Keys Y{P.raw, in_chunk(WIN, p0), L.comp, K.list, L.ratio, listed(L)};
        if (i) CK(cudaStreamWaitEvent(K.s, P.ev_f[i - 1], 0));
        if (two) for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_q[i], 0));
        K.mark("wait: blocks");
        gemm8(K, L.qb, 0, QR, NHC * HD, 1, P.qh + (size_t) t0 * QR, P.qs + t0, n, K.q, NHC * HD, 2);
        k_qh<<<dim3(NHC / 8, n), 256, 0, K.s>>>((const __half*) K.q, P.qs + t0, NHC, p0 + t0, L.freq, eps, (uint32_t*) P.qa);
        K.mark("att: q_b");
        if (two && picks_blocks(L, i, p0)) { for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_l[i], 0)); K.mark("wait: lists"); }
        const int nk = std::min(pe, WIN) + (listed(L) ? std::min(nc, ITOP) : nc), nm = (nk + 127) / 128;
        k_att_sm<4, 1><<<dim3(nm, n), 128, 0, K.s>>>((const uint32_t*) P.qa, Y, p0, t0, K.S, K.ldS, P.mx, K.ldS / 128);
        K.mark("att: scores");
#if DS4_P5000
        k_att_vm<16><<<n, 512, 0, K.s>>>(K.S, K.ldS, P.mx, K.ldS / 128, nm, Y, p0, t0, L.freq, L.sink, (uint32_t*) P.x16, P.xs);
#else
        k_att_vm<32><<<n, 512, 0, K.s>>>(K.S, K.ldS, P.mx, K.ldS / 128, nm, Y, p0, t0, L.freq, L.sink, (uint32_t*) P.x16, P.xs);
#endif
        K.mark("att: values");
        gemm8(K, L.oa, 0, OAC, ORK, OGC, P.x16, P.xs, n, K.lo, OGC * ORK, 0);
        K.mark("att: o_a");
        gemm(K, L.ob, K.lo, OGC * ORK, n, K.part + (size_t) t0 * N, N);
        K.mark("att: o_b");
        send_part(K, 0, i, il);
    }
    // The CPU's share of a long chunk's experts (CpuBatch): the slices of about JOB tokens are a job. A job gets the experts with the most picks among its
    // tokens, whole, until it has its part of the work; it starts when its picks are on the host and must be done when the streams of its first slice are joined
    static constexpr int JOB = 4096, SHN = 4, XB = N / 512;
    struct Share {
        uint8_t* x = nullptr;         // [t][N], page-locked, as the others
        float *xs = nullptr, *w = nullptr;
        uint16_t* y = nullptr;        // f16
        int* row = nullptr;
        cudaEvent_t ev_u[NC];         // its sums have left for the card
        std::vector<int> pick, before;  // the picks by expert; the sums' rows before each of its tokens
        long id = -1;                 // the running job's number
    } share[SHN];
    std::unique_ptr<CpuBatch> cpub;
    float pf_share = std::getenv("DS4_PF_SHARE") ? (float) std::atof(std::getenv("DS4_PF_SHARE")) : V41 ? 0.4f : 0.36f;   // the CPU's part of the picks (0: none)
    int fetchers = env_i("DS4_PF_FETCH", 16); // the CPU's sums come by a kernel of so many blocks (0: by the copy engine)
    float cpub_ms = 0.010f;                   // a pick's time on the CPU in a short chunk, ms (pcie_ms: a half's copy)
    static constexpr float UNPACK = 32;    // an expert's weights cost the CPU as much as this many picks
    struct SliceRun { int i0, i1; };       // slices
    std::vector<SliceRun> jobs_;
    void plan_jobs(int T) {
        jobs_.clear();
        if (!cpub || pf_share <= 0 || T < spec_min) return;
        const int ns = (int) sl.size(), nj = std::min({ns, 2, (T + job_max - 1) / job_max});
        for (int k = 0; k < nj; ++k) jobs_.push_back({ns * k / nj, ns * (k + 1) / nj});
    }
    int job_of(int i) const {
        for (int k = 0; k < (int) jobs_.size(); ++k) if (i < jobs_[(size_t) k].i1) return k;
        return -1;
    }
    Share& share_of(int il, int k) { return share[(size_t) ((il * (int) jobs_.size() + k) % SHN)]; }
    bool naps = !std::getenv("DS4_PF_SPIN");   // the cards' threads sleep while they wait: every core is the CPU experts'
    void nap() const { if (naps) doze(); else for (int i = 0; i < 24; ++i) __builtin_ia32_pause(); }
    void ready(cudaEvent_t e) const { while (cudaEventQuery(e) == cudaErrorNotReady) nap(); }
    // the CPU's inputs and the picks' weights of this card's tokens leave for the host
    void to_cpu(Card& K, int il, int i) {
        Pf& P = K.pf;
        const Span o = own(K.c, i, lo_[(size_t) il]);
        const int k = job_of(i), n = o.b - o.a;
        const size_t a = (size_t) o.a, j = a - (size_t) jspan(il, k).a;
        if (K.c && !two) return;
        Share& S = share_of(il, k);
        await(K, S);
        if (n) {
        CK(cudaStreamWaitEvent(K.s, P.ev_x[k], 0));   // the last layer's bytes have left
        k_x8<<<dim3(XB, n), 128, 0, K.s>>>(K.x + a * N, P.x8 + a * N, P.x8s + a * XB);
        after(K, P.dn);
        CK(cudaMemcpyAsync(S.w + j * TK, K.wsel + a * TK, (size_t) n * TK * 4, cudaMemcpyDeviceToHost, P.dn));
        CK(cudaMemcpyAsync(S.xs + j * XB, P.x8s + a * XB, (size_t) n * XB * 4, cudaMemcpyDeviceToHost, P.dn));
        CK(cudaMemcpyAsync(S.x + j * N, P.x8 + a * N, (size_t) n * N, cudaMemcpyDeviceToHost, P.dn));
        }
        if (i + 1 == jobs_[(size_t) k].i1) CK(cudaEventRecord(P.ev_x[k], P.dn));
    }
    // job k's experts for the CPU (both cards' threads decide the same); card 0's thread starts it
    std::vector<char> give_cpu(Card& K, int il, int k) {
        Pf& P = K.pf;
        const SliceRun& J = jobs_[(size_t) k];
        const Span js = jspan(il, k);
        const int a = js.a, b = js.b;
        for (int i = jfirst(il, k); i < J.i1; ++i) ready(P.ev_s[i]);
        std::vector<int> cnt((size_t) NE, 0);
        for (int i = a * TK; i < b * TK; ++i) ++cnt[(size_t) P.hsel[i]];
        std::vector<std::pair<int, int>> o;
        for (int e = 0; e < NE; ++e) if (cnt[(size_t) e]) o.push_back({-cnt[(size_t) e], e});
        std::sort(o.begin(), o.end());
        std::vector<char> off((size_t) NE, 0);
        std::vector<int> ex;
        if (count(il) <= job_max) {
            // a chunk this short waits for the copies, not for the products: the CPU gets the experts with the fewest picks, of those without a slot whose copy
            // has not left yet (staging holds the first NSB groups), until it would need longer for them than the copies of the others take
            const auto late = [&](int e) { return cslot[(size_t) il * NE + e] < 0 && e / BX >= NSB; };
            float tc = 0, tp = 0;
            for (const auto& x : o) tp += late(x.second) ? pcie_ms : 0.f;
            for (size_t k = o.size(); k-- > 0;) {
                const int e = o[k].second;
                if (!late(e)) continue;
                tc += ((float) -o[k].first + UNPACK) * cpub_ms, tp -= pcie_ms;
                if (tc > tp) break;
                off[(size_t) e] = 1, ex.push_back(e);
            }
            std::reverse(ex.begin(), ex.end());   // (the ones with the most picks first, as below)
        } else {
            float left = pf_share * (float) ((b - a) * TK);
            for (const auto& x : o) {
                const float c = (float) -x.first + UNPACK;
                if (c <= left) left -= c, off[(size_t) x.second] = 1, ex.push_back(x.second);
            }
        }
        if (K.c) return off;
        Share& S = share_of(il, k);
        if (a == b) { S.id = -1, S.before.assign(1, 0); return off; }
        Layer& L = K.L[(size_t) il];
        std::vector<int> at((size_t) NE, 0);
        int np = 0;
        for (int e : ex) at[(size_t) e] = np, np += cnt[(size_t) e];
        S.pick.resize((size_t) np), S.before.assign(1, 0);
        int nr = 0;
        std::vector<int> w = at;
        for (int t = a; t < b; ++t) {
            bool any = false;
            for (int j = 0; j < TK; ++j) {
                const int e = P.hsel[t * TK + j];
                if (off[(size_t) e]) S.pick[(size_t) w[(size_t) e]++] = (t - a) * TK + j, any = true;
            }
            S.row[t - a] = any ? nr++ : -1;
            S.before.push_back(nr);
        }
        BatchJob j;
        for (int e : ex) {
            if (!cards[0].half(il, e)) continue;
            BatchExpert be{};
            for (int c = 0; c < NC; ++c) be.f[c] = &cards[c].L[(size_t) il].fmt, be.half[c] = cards[c].half(il, e);
            be.pick = S.pick.data() + at[(size_t) e], be.n = cnt[(size_t) e];
            j.e.push_back(be);
        }
        j.x = S.x, j.xs = S.xs, j.w = S.w, j.row = S.row, j.nrow = nr, j.y = S.y;
        for (int c = 0; c < (two ? NC : 1); ++c) ready(cards[c].pf.ev_x[k]);
        for (cudaEvent_t e : S.ev_u) ready(e);
        S.id = cpub->submit(std::move(j));
        cache.cpu += np;
        return off;
    }
    // jobs whose picks and inputs have come start at once, also while this thread waits for an earlier job
    void give(Card& K, bool block) {
        Pf& P = K.pf;
        for (; (int) P.off.size() < P.can; P.off.push_back(give_cpu(K, P.gl, (int) P.off.size()))) {
            if (block) continue;
            const int k = (int) P.off.size();
            const SliceRun& J = jobs_[(size_t) k];
            for (int i = J.i1; i-- > jfirst(P.gl, k);) if (cudaEventQuery(P.ev_s[i]) == cudaErrorNotReady) return;
            if (!K.c) for (int c = 0; c < (two ? NC : 1); ++c) if (cudaEventQuery(cards[c].pf.ev_x[k]) == cudaErrorNotReady) return;
        }
    }
    void await(Card& K, const Share& S) {
        for (; S.id >= 0 && !cpub->done(S.id); nap()) give(K, false);
    }
    // slice i's part (0: the attention's, 1: the FFN's) of the other card's tokens goes there as f16 rows, their powers of two behind them
    static constexpr size_t PROW = N * 2 + 16;   // bytes a token (a slice may begin at any token: aligned for all of them)
    void send_part(Card& K, int b, int i, int il) {
        Pf& P = K.pf;
        bool waited = false;
        if (two) {
            for (int dst = 0; dst < NC; ++dst) {
                if (dst == K.c) continue;
                const Span o = own(dst, i, lo_[(size_t) il]);
                const size_t t = (size_t) o.a, n = (size_t) (o.b - o.a);
                if (!n) continue;
                if (!waited) CK(cudaStreamWaitEvent(K.s, P.ev_h[1 - b][i], 0)), waited = true;
                uint8_t* mine = (uint8_t*) P.emb + t * PROW;   // disjoint per dst
                k_rows_half<0><<<(unsigned) n, 256, 0, K.s>>>(K.part + t * N, N, N, (__half*) mine, (float*) (mine + n * N * 2));
            }
            if (waited) {
                after(K, P.px);
                for (int dst = 0; dst < NC; ++dst) {
                    if (dst == K.c) continue;
                    const Span o = own(dst, i, lo_[(size_t) il]);
                    const size_t t = (size_t) o.a, n = (size_t) (o.b - o.a);
                    if (!n) continue;
                    send_to(K, dst, (uint8_t*) P.emb + t * PROW, (uint8_t*) cards[dst].recv[K.c][b] + t * PROW, n * PROW);
                }
            }
        } else {
            const Span o = own(K.c, i, lo_[(size_t) il]);
            const size_t t = (size_t) o.a, n = (size_t) (o.b - o.a);
            if (n) {
                uint8_t* mine = (uint8_t*) P.emb + t * PROW;
                CK(cudaStreamWaitEvent(K.s, P.ev_h[1 - b][i], 0));
                k_rows_half<0><<<(unsigned) n, 256, 0, K.s>>>(K.part + t * N, N, N, (__half*) mine, (float*) (mine + n * N * 2));
                after(K, P.px);
                for (int dst = 0; dst < NC; ++dst)
                    if (dst != K.c) send_to(K, dst, mine, (uint8_t*) cards[dst].recv[K.c][b] + t * PROW, n * PROW);
            }
        }
        CK(cudaEventRecord(P.ev_h[b][i], P.px));
    }
    // job k's sums on their way to this card's buffer, all slices' at once: the first slice waits for its own, the others' come while the ones before are joined
    size_t y_at(int c, int i) const {
        size_t n = 0;
        for (int j = 0; j < i; ++j) n += (size_t) (own(c, j).b - own(c, j).a);
        return n;
    }
    void sums_of(Card& K, int il, int k) {
        Pf& P = K.pf;
        Share& S = share_of(il, k);
        const SliceRun& J = jobs_[(size_t) k];
        await(K, S);
        for (int i = jfirst(il, k); i < J.i1; ++i) {
            const Span o = own(K.c, i, lo_[(size_t) il]);
            const size_t j = (size_t) (o.a - jspan(il, k).a), n = (size_t) (o.b - o.a), r0 = (size_t) S.before[j], r = (size_t) S.before[j + n] - r0;
            if (!r) continue;
            CK(cudaStreamWaitEvent(P.up, P.ev_yc[i], 0));   // the last layer's have been read
            __half* y = P.yd + y_at(K.c, i) * N;
            if (fetchers) k_fetch<<<1, 1024, 0, P.up>>>(S.row + j, P.yr + o.a, (unsigned) n), k_fetch<<<fetchers, 1024, 0, P.up>>>((const uint4*) (S.y + r0 * N), (uint4*) y, (unsigned) r * (N / 8));
            else CK(cudaMemcpyAsync(P.yr + o.a, S.row + j, n * 4, cudaMemcpyHostToDevice, P.up)), CK(cudaMemcpyAsync(y, S.y + r0 * N, r * N * 2, cudaMemcpyHostToDevice, P.up));
            CK(cudaEventRecord(P.ev_y[i], P.up));
        }
        CK(cudaEventRecord(S.ev_u[K.c], P.up));
    }
    // both parts, and for the FFN's what the CPU has, into the streams of slice i's tokens here
    void join_part(Card& K, int b, int i, int il) {
        Pf& P = K.pf;
        const Span o = own(K.c, i, lo_[(size_t) il]);
        const size_t t = (size_t) o.a, n = (size_t) (o.b - o.a);
        int r0 = 0, r1 = 0;
        const int* row = nullptr;
        const __half* y = nullptr;
        if (b && shared(il)) {
            const int k = job_of(i);
            Share& S = share_of(il, k);
            const size_t j = t - (size_t) jspan(il, k).a;
            if (i == jfirst(il, k)) sums_of(K, il, k);
            K.mark("wait: CPU");
            r0 = S.before[j], r1 = S.before[j + n], y = P.yd + y_at(K.c, i) * N, row = P.yr + t;
            if (r1 > r0) CK(cudaStreamWaitEvent(K.s, P.ev_y[i], 0));
            K.mark("wait: its sums");
        }
        if (!n) return;
        for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_h[b][i], 0));
        K.mark("wait: parts");
        HalfParts H{};
        for (int c = 0; c < NC; ++c) {
            if (c == K.c) {
                if (!two) {
                    const uint8_t* mine = (uint8_t*) P.emb + t * PROW;
                    H.p[c] = (const __half*) mine, H.x[c] = (const float*) (mine + n * N * 2);
                }
            } else {
                const uint8_t* oth = (uint8_t*) K.recv[c][b] + t * PROW;
                H.p[c] = (const __half*) oth, H.x[c] = (const float*) (oth + n * N * 2);
            }
        }
        if (two) k_join_own<<<(unsigned) n, BN, 0, K.s>>>(K.part + t * N, K.c, H, y, r1 > r0 ? row : nullptr, r0, K.st + t * HC * N, K.hw + t * HWN, K.rs + t, eps);
        else k_join_half<<<(unsigned) n, BN, 0, K.s>>>(H, y, r1 > r0 ? row : nullptr, r0, K.st + t * HC * N, K.hw + t * HWN, K.rs + t, eps);
        if (r1 > r0) CK(cudaEventRecord(P.ev_yc[i], K.s));
        K.mark("cards: join");
    }
    // the experts' halves without a slot travel ahead of the compute: group q (BX experts of a layer) into staging buffer q % NSB once the
    // group that used it before is computed. order: the groups in the order they are computed
    struct Group { int il, g; };
    std::vector<Group> order[NC];                 // this chunk's groups
    std::vector<std::vector<int>> used[NC];       // [layer] the cards' picks an expert (known once the layer's router ran; empty: not yet)
    std::vector<std::vector<int>> picked[NC];     // [layer] all its picks
    // a short chunk's experts without a slot are shared with the CPU as a window's are: those with the fewest picks go there, until it would
    // need longer for them than the copies of the others. Its inputs, weights and sums (mapped)
    float *phx = nullptr, *phw = nullptr, *phy = nullptr;
    float pf_cpu = std::getenv("DS4_PF_CPU") ? (float) std::atof(std::getenv("DS4_PF_CPU")) : 1.3f;   // a pick's time there over a window's (0: none)
    int phn = 0;   // the longest chunk they hold
    bool shares(int T) const { return cpu && pf_cpu > 0 && T < spec_min && T <= phn; }
    // slots a chunk gives its much-picked experts, straight from the staging buffers: free ones, and those of experts of earlier layers
    // that are not among their layer's hottest. Both cards' threads decide the same by themselves; run_chunk writes it into the cache
    struct Admit { int cls, slot, id; };
    struct Adm {
        std::vector<int> open[NPOOL];     // slots that can be taken now (the last one first)
        std::vector<Admit> got;
    } adm[NC];
    int lent = 0, lent_max = 0;       // the last slots of pool 0 whose memory holds a chunk's buffers while it runs (chunk_at); the longest chunk's
    std::vector<int> cslot;           // the cache's slots as the chunk found them
    std::vector<char> hot(const std::vector<int>& cnt, int il, int T) {   // the layer's hottest experts, as many as its share of the slots
        const Cache::Pool& p = cache.pools[(size_t) cards[0].L[(size_t) il].cls];
        int same = 0;
        for (const Layer& L : cards[0].L) same += L.cls == cards[0].L[(size_t) il].cls;
        const int q = std::min(NE, (p.n - (&p == &cache.pools[0] ? lent : 0)) / std::max(1, same));
        const float keep = std::exp(-(float) T / 2048.f);
        std::vector<std::pair<float, int>> o;
        for (int e = 0; e < NE; ++e) o.push_back({-(cache.heat[(size_t) il * NE + e] * keep + (float) cnt[(size_t) e]), e});
        std::sort(o.begin(), o.end());
        std::vector<char> h((size_t) NE, 0);
        for (int i = 0; i < q; ++i) if (o[(size_t) i].first < 0) h[(size_t) o[(size_t) i].second] = 1;
        return h;
    }
    void pf_pump(Card& K, long upto) {            // issue the copies of groups < upto as far as staging allows
        Pf& P = K.pf;
        for (; P.qc < upto && P.qc < P.qd + NSB && P.qc < (long) order[K.c].size(); ++P.qc) {
            const Group G = order[K.c][(size_t) P.qc];
            Layer& L = K.L[(size_t) G.il];
            const int b = (int) (P.qc % NSB);
            const std::vector<int>& u = used[K.c][(size_t) G.il];
            bool wait = false;
            double bytes = 0;
            cudaEvent_t e0{};
            for (int j = 0; j < BX && G.g * BX + j < NE; ++j) {
                const int e = G.g * BX + j, id = G.il * NE + e;
                if (cslot[(size_t) id] >= 0 || (!u.empty() && !u[(size_t) e])) continue;
                if (!wait) {
                    CK(cudaStreamWaitEvent(P.cps, P.ev_d[b], 0)), wait = true;
                    if (K.prof) e0 = K.pr.event(P.cps);
                }
                bytes += (double) L.fmt.bytes;
                CK(cudaMemcpyAsync(P.stage + (size_t) b * P.stage_b + (size_t) j * L.fmt.bytes, K.half(G.il, e), L.fmt.bytes, cudaMemcpyHostToDevice, P.cps));
                if (!K.c) ++cache.misses;
            }
            if (K.prof && wait) K.pr.copies.push_back({e0, K.pr.event(P.cps), bytes});
            CK(cudaEventRecord(P.ev_c[b], P.cps));
        }
    }
    // a pass's tiles from t0 on: nx of up to 128 picks, n0 of 64, n1 of 32
    template <int DOWN> void moe(Card& K, uint32_t ty, int t0, int nx, int n0, int n1, const MoeTile* t, const uint8_t* const* base, const int* rows, const ExpMat& M,
                                 const ExpMat& M1, const float* f) {
        Pf& P = K.pf;
        const unsigned nr = DOWN ? N : FEC, z = DOWN ? 1 : 2;
#ifdef DS41
        by_type(ty, [&](auto x) {
            constexpr int TY = decltype(x)::value;
            if (nx) k_moe41<TY, DOWN, MPX, 32, 3><<<dim3(z * nr / BR8, nx), MPX, 0, K.s>>>(t, t0, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);
            if (n0) k_moe41<TY, DOWN, MPL, 16, 5><<<dim3(z * nr / BR8, n0), MPL, 0, K.s>>>(t, t0 + nx, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);
            if (n1) k_moe41<TY, DOWN, MPS, 16, 5><<<dim3(z * nr / BR8, n1), MPS, 0, K.s>>>(t, t0 + nx + n0, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);
        });
#else
#define DS4_TILE8(TY)                                                                                                                                          \
    if (nx) k_moe8<TY, DOWN, MPX, 32, 3><<<dim3(z * nr / BR8, nx), MPX, 0, K.s>>>(t, t0, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);                 \
    if (n0) k_moe8<TY, DOWN, MPL, 16, 6><<<dim3(z * nr / BR8, n0), MPL, 0, K.s>>>(t, t0 + nx, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);
#define DS4_TILE4(TY, MP, T0, NT) if (NT) k_moe<TY, DOWN, MP><<<dim3(NT, nr / TR, z), 4 * MP, 0, K.s>>>(t, T0, base, rows, M, M1, K.tab, K.xh, f, P.hv, P.eh, P.ey);
        if (ty == TY_IQ2XS) { DS4_TILE8(TY_IQ2XS) DS4_TILE4(TY_IQ2XS, MPS, t0 + nx + n0, n1) }
        else if (ty == TY_IQ3XXS) { DS4_TILE8(TY_IQ3XXS) DS4_TILE4(TY_IQ3XXS, MPS, t0 + nx + n0, n1) }
        else { DS4_TILE4(TY_MXFP4, MPL, t0, n0) DS4_TILE4(TY_MXFP4, MPS, t0 + n0, n1) }
#undef DS4_TILE4
#undef DS4_TILE8
#endif
    }
    void pf_experts(Card& K, int il, int T) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const int i0 = lo_[(size_t) il] * TK;   // the first pick
        const std::vector<std::vector<char>>& off = P.off;
        give(K, true);
        if (!K.c && shares(T)) {
            CK(cudaMemcpyAsync(phw, K.wsel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.s)), CK(cudaMemcpyAsync(phx, K.x, (size_t) T * N * 4, cudaMemcpyDeviceToHost, K.s));
            CK(cudaEventRecord(P.ev_p, K.s));
        }
        for (int i = from(il); i < (int) sl.size(); ++i) ready(P.ev_s[i]);
        K.mark("exp: picks to the host");
        // the picks by expert, in token order: rows; the tiles and the sums of every pass (a run of experts of a group with <= PB picks)
        std::vector<int>&all = picked[K.c][(size_t) il], &cnt = used[K.c][(size_t) il];
        all.assign((size_t) NE, 0);
        for (int i = i0; i < T * TK; ++i) ++all[(size_t) P.hsel[i]];
        std::vector<int> mine = all;
        for (size_t k = 0; k < off.size(); ++k)
            for (int i = jspan(il, (int) k).a * TK; i < jspan(il, (int) k).b * TK; ++i) mine[(size_t) P.hsel[i]] -= off[k][(size_t) P.hsel[i]];
        int ncpu = 0;
        if (shares(T)) {   // (both cards' threads decide the same)
            std::vector<std::pair<int, int>> m;
            for (int e = 0; e < NE; ++e) if (all[(size_t) e] && cslot[(size_t) il * NE + e] < 0) m.push_back({all[(size_t) e], e});
            std::sort(m.begin(), m.end());
            float tc = 0, tp = (float) m.size() * pcie_ms;
            for (const auto& x : m) {
                tc += (float) x.first * cpu_ms * pf_cpu, tp -= pcie_ms;
                if (tc > tp) break;
                mine[(size_t) x.second] = 0, ncpu += x.first;
            }
            if (ncpu && !K.c) {
                std::vector<CpuExpert> ce;
                for (int i = i0; i < T * TK; ++i) {
                    const int e = P.hsel[i];
                    if (!mine[(size_t) e] && cards[0].half(il, e)) {
                        CpuExpert x{};
                        for (int c = 0; c < NC; ++c) x.f[c] = &cards[c].L[(size_t) il].fmt, x.half[c] = cards[c].half(il, e);
                        x.x = phx + (size_t) (i / TK) * N, x.w = 0.f, x.t = i / TK;
                        ce.push_back(x), missed[(size_t) il * NE + e] += 1.f;
                    }
                }
                while (cudaEventQuery(P.ev_p) == cudaErrorNotReady) __builtin_ia32_pause();
                size_t k = 0;
                for (int i = i0; i < T * TK; ++i) if (!mine[(size_t) P.hsel[i]]) ce[k++].w = phw[i];
                cpu->start(ce.data(), ncpu, T, phy), cache.cpu += ncpu, cache.misses += ncpu;
            }
        }
        cnt = mine;   // (pf_pump: these copies only)
        if (trace_c && !K.c) {   // DS4_TRACE_CHUNK=file: il, T, p0 (int32) and the picks, a byte each
            const int h3[3] = {il, T, (int) toks.size()};
            std::vector<uint8_t> b((size_t) T * TK);
            for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) P.hsel[i];
            std::fwrite(h3, 4, 3, trace_c), std::fwrite(b.data(), 1, b.size(), trace_c);
        }
        uint8_t* h = P.harena + P.arena * il;
        const uint8_t** base = (const uint8_t**) h;
        MoeTile* tl = (MoeTile*) (h + (((size_t) NE * 8 + 255) & ~(size_t) 255));
        int* rows = (int*) (tl + T * TK / MPL + 2 * NE);
        SumRow* sr = (SumRow*) (rows + T * TK);
        std::vector<int> at((size_t) NE + 1, 0);
        for (int e = 0; e < NE; ++e) at[(size_t) e + 1] = at[(size_t) e] + cnt[(size_t) e];
        {
            std::vector<int> w(at.begin(), at.end() - 1);
            if (off.empty()) {
                for (int i = i0; i < T * TK; ++i) if (cnt[(size_t) P.hsel[i]]) rows[w[(size_t) P.hsel[i]]++] = i;
            } else
                for (size_t k = 0; k < off.size(); ++k)
                    for (int i = jspan(il, (int) k).a * TK; i < jspan(il, (int) k).b * TK; ++i) if (!off[k][(size_t) P.hsel[i]]) rows[w[(size_t) P.hsel[i]]++] = i;
        }
        struct Pass { int g, t0, nx, n0, n1, r0, np, s0, ns; };
        std::vector<Pass> ps;
        std::vector<MoeTile> mid, small;
#ifdef DS41
        const bool wide = true;
#else
        const bool wide = L.fmt.gate.type != TY_MXFP4 && L.fmt.down.type != TY_MXFP4;
#endif
        int nt = 0, ns = 0;
        std::vector<int> seen((size_t) T, -1);
        for (int e = 0; e < NE;) {
            const int g = e / BX;
            Pass p{g, nt, 0, 0, 0, at[(size_t) e], 0, ns, 0};
            const int e0 = e;
            mid.clear(), small.clear();
            for (; e < NE && e / BX == g && (e == e0 || at[(size_t) e + 1] - p.r0 <= std::max(PB(), T)); ++e)
                for (int o = at[(size_t) e], n; (n = at[(size_t) e + 1] - o) > 0;) {   // 128 at a time; of a rest, more than 96 too, more than 32 (up to 64) as 64, else 32
                    const bool x = wide && n > MPL + MPS, l = !x && n > MPS;
                    const int k = std::min(n, x ? MPX : l ? MPL : MPS);
                    const MoeTile m{e, o - p.r0, k, 0};
                    if (x) tl[nt++] = m;
                    else (l ? mid : small).push_back(m);
                    o += k;
                }
            for (int o = p.r0; o < at[(size_t) e]; ++o) {
                const int t = rows[o] / TK;
                int& k = seen[(size_t) t];
                if (k < p.s0) k = ns, sr[ns].t = t, sr[ns++].n = 0;
                sr[k].pos[sr[k].n++] = o - p.r0;
            }
            p.nx = nt - p.t0, p.n0 = (int) mid.size(), p.n1 = (int) small.size(), p.ns = ns - p.s0, p.np = at[(size_t) e] - p.r0;
            for (const MoeTile& m : mid) tl[nt++] = m;
            for (const MoeTile& m : small) tl[nt++] = m;
            ps.push_back(p);
        }
        // where every used half lies: its slot, or its group's staging buffer
        const long q0 = qbase[K.c][(size_t) il];
        for (int e = 0; e < NE; ++e) {
            const int sl = cslot[(size_t) il * NE + e];
            const int b = (int) ((q0 + e / BX) % NSB);
            base[e] = sl >= 0 ? K.pool[L.cls] + (size_t) sl * cache.pools[(size_t) L.cls].bytes : P.stage + (size_t) b * P.stage_b + (size_t) (e % BX) * L.fmt.bytes;
            if (!K.c && sl >= 0 && cnt[(size_t) e]) ++cache.hits;
        }
        // (the inputs of all slices are here: their picks have come to the host behind them. The shared expert's parts may still be on their way)
        CK(cudaMemcpyAsync(P.darena, h, (size_t) ((uint8_t*) (sr + ns) - h), cudaMemcpyHostToDevice, P.up));
        CK(cudaEventRecord(P.ev_a, P.up));
        for (int k = 0; k < 2; ++k) CK(cudaStreamWaitEvent(P.ln[k].s, P.ev_a, 0));
        bool first = true;
        auto dev = [&](const void* p) { return P.darena + ((const uint8_t*) p - h); };
        const uint8_t* const* dbase = (const uint8_t* const*) dev(base);
        const MoeTile* dt = (const MoeTile*) dev(tl);
        const std::vector<char> top = hot(all, il, count(il));
        K.mark("exp: host sorts them");
        Adm& A = adm[K.c];
        size_t ip = 0;
        for (int g = 0; g < (NE + BX - 1) / BX; ++g) {
            const long q = q0 + g;
            pf_pump(K, q0 + (NE + BX - 1) / BX);   // (the next layer's: after the parts, chunk())
            if (P.qc <= q) throw std::runtime_error("ds4: a group is not staged");
            lane(K, g);
            CK(cudaStreamWaitEvent(K.s, P.ev_c[q % NSB], 0));
            K.mark("exp: wait for PCIe");
            for (; ip < ps.size() && ps[ip].g == g; ++ip) {
                const Pass& p = ps[ip];
                if (!p.np) continue;
                const int* dr = (const int*) dev(rows + p.r0);
                moe<0>(K, L.fmt.gate.type, p.t0, p.nx, p.n0, p.n1, dt, dbase, dr, L.G, L.U, K.xs);
                k_mul_half<<<p.np, FEC / 8, 0, K.s>>>(P.hv, P.eh);
                K.mark("exp: gate, up");
                moe<1>(K, L.fmt.down.type, p.t0, p.nx, p.n0, p.n1, dt, dbase, dr, L.D, L.D, K.wsel);
                K.mark("exp: down");
                if (first) for (cudaEvent_t e : P.ev_o) CK(cudaStreamWaitEvent(K.s, e, 0));   // the shared expert's rows, then the other lane's last sum: all add to the same ones
                else CK(cudaStreamWaitEvent(K.s, P.ev_e, 0));
                first = false;
                K.mark("lanes: wait");
                k_moe_sum<<<p.ns, 256, 0, K.s>>>((const SumRow*) dev(sr + p.s0), P.ey, dr, K.wsel, K.part);
                CK(cudaEventRecord(P.ev_e, K.s));
                K.mark("exp: sum");
            }
            for (int e = g * BX; e < std::min(NE, (g + 1) * BX); ++e) {
                std::vector<int>& o = A.open[L.cls];
                if (o.empty() || !top[(size_t) e] || !cnt[(size_t) e] || cslot[(size_t) il * NE + e] >= 0) continue;
                const int sl = o.back();
                o.pop_back();
                CK(cudaMemcpyAsync(K.pool[L.cls] + (size_t) sl * cache.pools[(size_t) L.cls].bytes, base[e], L.fmt.bytes, cudaMemcpyDeviceToDevice, K.s));
                A.got.push_back({L.cls, sl, il * NE + e});
            }
            K.mark("exp: into slots");
            CK(cudaEventRecord(P.ev_d[q % NSB], K.s));
            P.qd = q + 1;
        }
        // both lanes go on behind the last sum
        if (first) meet(K);
        else for (int k = 1; k >= 0; --k) CK(cudaStreamWaitEvent(P.ln[k].s, P.ev_e, 0)), lane(K, k), K.mark("lanes: wait");
        if (ncpu && !K.c) {
            cpu->wait();
            k_add_host<<<(unsigned) ((T * N + 1023) / 1024), 256, 0, K.s>>>(phy, K.part, (size_t) T * N);
            K.mark("exp: the CPU's");
            meet(K);
        }
        for (int e = 0; e < NE; ++e)   // the layer is done with its slots: the cold ones are open to the next layers
            if (cslot[(size_t) il * NE + e] >= 0 && !top[(size_t) e]) A.open[L.cls].push_back(cslot[(size_t) il * NE + e]);
    }
    std::vector<long> qbase[NC];   // [layer] its first group's place in order
    // slice i's feed-forward up to the experts: the inputs and picks of this card's tokens
    void pf_inputs(Card& K, int il, int i) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const Span o = own(K.c, i, lo_[(size_t) il]);
        const size_t t = (size_t) o.a;
        const int n = o.b - o.a;
        if (i == from(il) && !V41) k_unweave<<<NMIX * HC * N / 1024, 256, 0, K.s>>>((const float4*) L.ffn, P.ffn);
        if (i == from(il)) k_bf16_wide<<<(unsigned) std::min((NE * N + 255) / 256, 8192), 256, 0, K.s>>>(L.gate, (size_t) NE * N, P.w32), CK(cudaEventRecord(P.ev_g, K.s));
        else CK(cudaStreamWaitEvent(K.s, P.ev_g, 0));
        if (!n) {
            if (two) CK(cudaEventRecord(P.ev_b[i], P.px));
            if (shared(il)) to_cpu(K, il, i);
            return;
        }
#ifdef DS41
        k_step41<<<n, BN, 0, K.s>>>(HcIn{}, K.st + t * HC * N, K.hw + t * HWN, K.rs + t, L.fnorm, K.x + t * N, K.xh + t * N, K.xs + t, eps, nullptr, 0);
        mixes(K, L.ffn, L.fbase, L.fscale, t, n);
#else
        sgemm(K, P.ffn, NMIX, HC * N, K.st + t * HC * N, HC * N, n, K.mix + t * NMIX, NMIX, 0.f);
        k_hc_read<<<n, 1024, 0, K.s>>>(K.st + t * HC * N, K.mix + t * NMIX, K.rs + t, L.fbase, L.fscale, L.fnorm, K.x + t * N, K.xh + t * N, K.xs + t, K.hw + t * HWN, eps, heps, iters);
#endif
        K.mark("streams in");
        sgemm(K, P.w32, NE, N, K.x + t * N, N, n, K.logit + t * NE, NE, 0.f);
        if (L.hash) CK(cudaMemcpyAsync(P.fix + t * TK, hfix + ((size_t) il * std::max(TW, P.TC) + t) * TK, (size_t) n * TK, cudaMemcpyHostToDevice, K.s));
        k_router<<<n, NEMAX, 0, K.s>>>(K.logit + t * NE, NE, L.bias, L.hash ? P.fix + t * TK : nullptr, escale, K.sel + t * TK, K.wsel + t * TK, nullptr, nullptr);
        if (two) {
            after(K, P.px);
            for (int dst = 0; dst < NC; ++dst) {
                if (dst == K.c) continue;
                Card& O = cards[dst];
                send_to(K, dst, K.sel + t * TK, O.sel + t * TK, (size_t) n * TK * 4), send_to(K, dst, K.wsel + t * TK, O.wsel + t * TK, (size_t) n * TK * 4);
                send_to(K, dst, K.xs + t, O.xs + t, (size_t) n * 4), send_to(K, dst, K.xh + t * N, O.xh + t * N, (size_t) n * N * 2);
            }
            CK(cudaEventRecord(P.ev_b[i], P.px));
        }
        if (shared(il)) to_cpu(K, il, i);
        K.mark("router");
    }
    // the shared expert, for all its tokens
    void pf_shared(Card& K, int il, int i) {
        Pf& P = K.pf;
        Layer& L = K.L[(size_t) il];
        const size_t t = (size_t) std::max(sl[(size_t) i].a(), lo_[(size_t) il]);
        const int n = sl[(size_t) i].b() - (int) t;
        if (two) { for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_b[i], 0)); K.mark("wait: inputs"); }
        CK(cudaMemcpyAsync(P.hsel + t * TK, K.sel + t * TK, (size_t) n * TK * 4, cudaMemcpyDeviceToHost, K.s));
        CK(cudaEventRecord(P.ev_s[i], K.s));
        k_pairs<<<(unsigned) (n * (N / 1024)), 128, 0, K.s>>>(K.xh + t * N, P.x16);
        gemm8(K, L.sgu, 0, N, 2 * FEC, 1, P.x16, K.xs + t, n, K.gu + t * 2 * FEC, 2 * FEC, 0);
        k_swiglu<<<dim3((FEC + 255) / 256, n), 256, 0, K.s>>>(K.gu + t * 2 * FEC, n, K.sh + t * FEC);
        gemm(K, L.sdn, K.sh + t * FEC, FEC, n, K.part + t * N, N);
        K.mark("shared expert");
    }
    // slice i's rows of layer il's input, card c's own ones of them, among the last ones of the chunk
    Span feat_rows(int c, int i, int il, int T) const {
        const Span o = own(c, i, lo_in(il));
        return {std::max(o.a, T - WIN), o.b};
    }
    void chunk(Card& K, int T, int p0) {
        Pf& P = K.pf;
        CK(cudaSetDevice(K.dev));
        lane(K, 0);
        CK(cudaStreamSynchronize(K.cp)), CK(cudaStreamSynchronize(K.s));   // the slots' background copies and last readers are done
        const int ng = (NE + BX - 1) / BX;
        order[K.c].clear(), qbase[K.c].assign((size_t) NL, 0), used[K.c].assign((size_t) NL, {}), picked[K.c].assign((size_t) NL, {});
        P.qc = P.qd = 0;
        long pre = 0;   // the groups copied before their layer's picks are known: not those of layers with few tokens left
        for (int il = 0; il < NM; ++il) {
            qbase[K.c][(size_t) il] = (long) order[K.c].size();
            if (count(il) <= 0) continue;
            for (int g2 = 0; g2 < ng; ++g2) order[K.c].push_back({il, g2});
            if (count(il) >= spec_min) pre = (long) order[K.c].size();
        }
        const bool spec = T >= spec_min;
        if (spec) pf_pump(K, pre);
        CK(cudaMemcpyAsync(P.emb, hemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.s));
        K.kind = 0, K.mark("start");
        k_start<<<T, BN, 0, K.s>>>(P.emb, K.st, K.rs, eps, V41 ? K.hw : nullptr);
        for (int il = 0; il < NM; ++il) {
            K.kind = kind_of(K.L[(size_t) il]), K.pr.il = il, K.pr.card = K.c;
            // the slices of a job go up to their picks before the next ones begin: the CPU has the one half's experts while the cards need the other's. (With
            // dumps or --check a step ends for the whole chunk before the next one begins)
            const int ns = (int) sl.size(), fi = first(lo_in(il)), go = from(il);
            if (fi == ns) break;   // nobody reads this layer's outputs, or the next ones'
            std::vector<SliceRun> runs = jobs_;
            if (plain || !shared(il)) runs.assign(1, {0, ns});
            const Layer& L = K.L[(size_t) il];
            P.off.clear(), P.can = 0, P.gl = il;
            // (a barrier: the other card's events up to there are recorded; a wait for one that is not yet would not wait)
            for (const SliceRun& R : runs) {
                auto each = [&](int a, auto step) { for (int i = std::max(R.i0, a); i < R.i1; ++i) lane(K, i), step(i); };
                each(fi, [&](int i) {
                    if (il && !plain) join_part(K, 1, i, il - 1);
#ifdef DS41
                    if (mtp && il >= FL && il < FL + 3)
                        if (const Span o = feat_rows(K.c, i, il, T); o.a < o.b) k_feat41<<<o.b - o.a, BN, 0, K.s>>>(K.st + (size_t) o.a * HC * N, K.df + (size_t) (il - FL) * 256 * N, p0 + o.a);
#endif
                    pf_front(K, il, i, T, p0);
                });
                if (plain) meet(K), dump(K, "attn_norm", il, K.x, (size_t) T * N);
                bar.wait(naps);
                each(fi, [&](int i) { pf_blocks(K, il, i, p0); });
                bar.wait(naps);
                if (R.i1 == ns) pf_keep(K, il, T, p0);
                if (R.i1 == ns && go == ns) meet(K);
                if (go == ns) continue;
                if (L.lists) {
                    each(go, [&](int i) { if (picks_blocks(L, i, p0)) pf_lists(K, il, i, p0); });
                    bar.wait(naps);
                }
                each(go, [&](int i) { pf_attend(K, il, i, p0); });
                if (plain) meet(K), sum_dump(K, "attn_out", il, T);
                bar.wait(naps);
                each(go, [&](int i) { join_part(K, 0, i, il), pf_inputs(K, il, i); });
                bar.wait(naps);
                each(go, [&](int i) { pf_shared(K, il, i); });
                if (shared(il)) ++P.can;
                give(K, false);
            }
            if (go == ns) break;
            if (plain) meet(K);
            for (int k = 0; k < 2; ++k) CK(cudaEventRecord(P.ev_o[k], P.ln[k].s));
            lane(K, 0);
            dump(K, "ffn_norm", il, K.x, (size_t) T * N);
            pf_experts(K, il, T);
            sum_dump(K, "ffn_out", il, T);
            for (int i = go; i < ns; ++i) lane(K, i), send_part(K, 1, i, il);
            if (spec) {   // the next layer's experts leave behind the parts: both share the link, and the parts are waited for
                CK(cudaEventRecord(P.ev_n, P.px)), CK(cudaStreamWaitEvent(P.cps, P.ev_n, 0));
                pf_pump(K, pre);
            }
            bar.wait(naps);
            if (plain || il + 1 == NM) {
                for (int i = go; i < ns; ++i) lane(K, i), join_part(K, 1, i, il);
                meet(K);
            }
            dump(K, "l_last", il, K.st, (size_t) T * HC * N);
            if (a.check) same(K, il, T);
        }
#ifdef DS41
        if (mtp && two) {   // each card has made the rows of its own tokens
            for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(P.ln[k].s));
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < (int) sl.size(); ++i) {
                    const Span o = feat_rows(K.c, i, FL + j, T);
                    for (int t = o.a, n; t < o.b; t += n) {
                        const int r = (p0 + t) & 255;
                        n = std::min(o.b - t, 256 - r);
                        for (int dst = 0; dst < NC; ++dst)
                            if (dst != K.c) send_to(K, dst, K.df + (size_t) (j * 256 + r) * N, cards[dst].df + (size_t) (j * 256 + r) * N, (size_t) n * N * 4);
                    }
                }
            CK(cudaStreamSynchronize(P.px));
            bar.wait(naps);
        }
#endif
        if (count(NM - 1) <= 0) {   // the text goes on
            for (int k = 0; k < 2; ++k) CK(cudaStreamSynchronize(P.ln[k].s));
            CK(cudaStreamSynchronize(P.px));
            if (K.prof) CK(cudaStreamSynchronize(P.cps)), K.pr.collect();
            return;
        }
        if (two) {   // the streams all cards need from here on
            after(K, P.px);
            for (int i = 0; i < (int) sl.size(); ++i) {
                const Span o = own(K.c, i);
                const size_t t = (size_t) (a.logits ? o.a : std::max(o.a, T - KEEP));
                if (t < (size_t) o.b)
                    for (int dst = 0; dst < NC; ++dst) {
                        if (dst == K.c) continue;
                        Card& O = cards[dst];
                        send_to(K, dst, K.st + t * HC * N, O.st + t * HC * N, ((size_t) o.b - t) * HC * N * 4);
                        send_to(K, dst, K.rs + t, O.rs + t, ((size_t) o.b - t) * 4);
                        send_to(K, dst, K.hw + t * HWN, O.hw + t * HWN, ((size_t) o.b - t) * HWN * 4);
                    }
            }
            CK(cudaEventRecord(P.ev_n, P.px));
            bar.wait(naps);
            for (int src = 0; src < NC; ++src) if (src != K.c) CK(cudaStreamWaitEvent(K.s, cards[src].pf.ev_n, 0));
        }
#ifdef DS41
        const int o0 = a.logits ? 0 : std::max(0, T - TW), on = T - o0;
        k_step41<<<on, BN, 0, K.s>>>(HcIn{}, K.st + (size_t) o0 * HC * N, K.hw + (size_t) o0 * HWN, K.rs + o0, K.onorm, K.x + (size_t) o0 * N, nullptr, nullptr, eps, nullptr, 0);
#else
        sgemm(K, K.ofn, HC, HC * N, K.st, HC * N, T, K.mix, HC, 0.f);
        k_hc_head<<<T, 1024, 0, K.s>>>(K.st, K.mix, K.rs, K.obase, K.oscale, K.onorm, K.x, eps, heps);
#endif
        if (K.c == 0 && want("result_norm")) {
            const std::vector<float> v = fetch(K, K.x, (size_t) T * N);
            put("result_norm", v.data(), v.size() * 4);
        }
        // the last position's logits (with dumps every position's, TW at a time)
        for (int t = a.logits ? 0 : T - 1; t < T; t += TW) {
            const int n = std::min(TW, T - t);
            head_rows(K, K.x + (size_t) t * N, K.lg, n);
            if (a.logits) {
                clog[K.c].resize((size_t) T * VH);
                CK(cudaStreamSynchronize(K.s));
                CK(cudaMemcpy(clog[K.c].data() + (size_t) t * VH, K.lg, (size_t) n * VH * 4, cudaMemcpyDeviceToHost));
            }
            if (t + n == T) k_argmax<<<1, 1024, 0, K.s>>>(K.lg + (size_t) (n - 1) * VH, vr(K.c), VH, v0(K.c), K.ham);
        }
        K.kind = 0, K.mark("output");
        CK(cudaStreamSynchronize(K.s));
        if (K.prof) CK(cudaStreamSynchronize(P.cps)), K.pr.collect();
    }
    std::vector<float> clog[NC];
    void embed(const int* ids, int T) {
        const GTensor& te = g.t("token_embd.weight");
        const size_t tw = (size_t) std::max(TW, cards[0].pf.TC);
        auto one = [&](int t) {
            dequant(te.type, te.data + (size_t) ids[t] * te.row_bytes(), hemb + (size_t) t * N, N);
            for (int il = 0; il < std::min(hash, NM); ++il)
                for (int k = 0; k < TK; ++k) hfix[((size_t) il * tw + t) * TK + k] = (uint8_t) tid2eid[(size_t) il][(size_t) ids[t] * TK + k];
        };
        if (T <= 16) for (int t = 0; t < T; ++t) one(t);
        else par_for((T + 63) / 64, [&](int b) { for (int t = 64 * b; t < std::min(T, 64 * b + 64); ++t) one(t); });
    }
    // after a chunk: the draft head's rows of the last positions whose next token is known
    void mtp_known() {
        const int end = (int) toks.size() - 1;
        for (int t0 = std::max({mtp_fed, mrow0, end - (WIN - 1)}); t0 < end;) {
            const int T = std::min(TW, end - t0);
            mtp_both(toks.data() + t0 + 1, T, t0, t0 - mrow0, false, false);
            t0 += T;
        }
        mtp_fed = std::max(mtp_fed, end);
    }
    // tests: as if p tokens had been read, with made-up rows (the same on both cards), so that the far end of a long context takes seconds
    void pretend(int p) {
        if (p >= ctx) throw std::runtime_error("ds4: the context is full");
        const size_t M = (size_t) 1 << 22;
        std::vector<float> f(M);
        std::vector<uint16_t> h(M);
        uint64_t r = 88172645463325252ull;
        for (size_t i = 0; i < M; ++i) r ^= r << 13, r ^= r >> 7, r ^= r << 17, f[i] = (float) (r >> 40) / 8388608.f - 1.f, h[i] = f2h(f[i]);
        std::vector<uint16_t> b;
        for (Card& K : cards) {
            CK(cudaSetDevice(K.dev));
            auto half = [&](__half* at, size_t rows, size_t w, size_t from) {
                b.resize(rows * w);
                for (size_t i = 0; i < rows; ++i) std::memcpy(b.data() + i * w, h.data() + (from + i * 7) % (M - w), w * 2);
                if (rows) CK(cudaMemcpy(at, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
            };
            auto full = [&](float* at, size_t n, size_t from) { CK(cudaMemcpy(at, f.data() + from, n * 4, cudaMemcpyHostToDevice)); };
            for (int il = 0; il < NM; ++il) {
                Layer& L = K.L[(size_t) il];
                const size_t o = (size_t) il * 9973;
                half(L.raw, 2 * WIN, HD, o + 1);
                if (!L.cr) continue;
                half(L.comp, (size_t) (p / L.cr), HD, o + 2), full(L.ck, (size_t) L.crows * (size_t) L.cw, o + 3), full(L.cs, (size_t) L.crows * (size_t) L.cw, o + 4);
                if (L.icomp) half(L.icomp, (size_t) (p / L.cr), ID, o + 5);
                if (!V41 && L.cr == R4) full(L.ik, (size_t) L.crows * 2 * ID, o + 6), full(L.is, (size_t) L.crows * 2 * ID, o + 7);
            }
        }
        toks.assign((size_t) p, 1);
    }
    int run_chunk(const int* ids, int T, int more = 0) {   // more: that many tokens of the same text follow behind them (the next calls'); without them -1
        const Hold hold(*this);
        rest = more;
        const int p0 = (int) toks.size();
        if (p0 + T > ctx) throw std::runtime_error("ds4: the context is full");
        embed(ids, T), eg_fetch(ids, T, more);
        for (Card& K : cards) {
            const Cache::Pool& p = cache.pools[0];
            if (lent_max) lent = std::min(lent_max, (int) ((chunk_at(K, nullptr, T) + 0x10000 + p.bytes - 1) / p.bytes));
            const uintptr_t at = (uintptr_t) (lent_max ? K.pool[0] + p.bytes * (size_t) (p.n - lent) : K.bigp);
            chunk_at(K, (uint8_t*) ((at + 0xffff) & ~(uintptr_t) 0xffff), T);
        }
        if (lent) {   // the last slots' memory is the chunk's
            Cache::Pool& p = cache.pools[0];
            for (int i = p.n - lent; i < p.n; ++i) {
                int& o = p.owner[(size_t) i];
                if (o >= 0) cache.slot[(size_t) o] = -1;
                o = p.fill[(size_t) i] = -1;
            }
        }
        for (Card& K : cards) static_cast<Rows&>(K) = K.big;
        slices(T, p0), plan_jobs(T);
        cslot = cache.slot;
        for (Adm& A : adm) {
            A.got.clear();
            for (int k = 0; k < NPOOL; ++k) {
                A.open[k].clear();
                for (int i = cache.pools[(size_t) k].n - 1 - (k ? 0 : lent); i >= 0; --i) if (cache.pools[(size_t) k].owner[(size_t) i] < 0) A.open[k].push_back(i);
            }
        }
        const double busy0 = cpub ? cpub->busy_ms() : 0, macs0 = cpub ? cpub->macs() : 0, ex0 = cpub ? cpub->experts() : 0;
        const auto t0 = std::chrono::steady_clock::now();
        workers.run([&](int c) { chunk(cards[c], T, p0); });
        static const bool stat = env_i("DS4_PF_STAT", 0) != 0;
        if (!jobs_.empty() && (cards[0].prof || stat)) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), b = cpub->busy_ms() - busy0, m = cpub->macs() - macs0;
            std::fprintf(stderr, "ds4: the CPU's experts: %.1f %% of the picks, %.0f an expert, %d threads %.0f %% busy, %.2f T products/s while busy\n", 100. * m / (3. * 2 * FEC * N) / ((double) T * TK * NM), m / (3. * 2 * FEC * N) / std::max(1., cpub->experts() - ex0), cpub->threads(),
                         100 * b / ms / cpub->threads(), m / b * cpub->threads() * 1e-9);
        }
        for (const Admit& g2 : adm[0].got) cache.give(cache.pools[(size_t) g2.cls], g2.slot, g2.id);
        cache.fills += (long) adm[0].got.size();
        for (int il = 0; il < NM; ++il)
            if (!picked[0][(size_t) il].empty()) {
                const float keep = std::exp(-(float) count(il) / 2048.f);
                for (int e = 0; e < NE; ++e) {
                    float& h = cache.heat[(size_t) il * NE + e];
                    h = h * keep + (float) picked[0][(size_t) il][(size_t) e];
                }
            }
        cache.by_heat();
        toks.insert(toks.end(), ids, ids + T);
#ifdef DS41
        if (mtp) feats(p0, T, std::max(lo_in(FL + 2), T - WIN));
#endif
        mrow0 = p0, mrows = T, mtp_fed = std::min(mtp_fed, p0);
        if (drafting && mtp && !V41) mtp_known();
        {   // the last rows' streams stay for the draft head
            const int n = std::min(T, TW);
            for (Card& K : cards) {
                CK(cudaSetDevice(K.dev));
                CK(cudaMemcpyAsync(K.win.st, K.st + (size_t) (T - n) * HC * N, (size_t) n * HC * N * 4, cudaMemcpyDeviceToDevice, K.s));
                CK(cudaMemcpyAsync(K.win.rs, K.rs + (T - n), (size_t) n * 4, cudaMemcpyDeviceToDevice, K.s));
                CK(cudaStreamSynchronize(K.s));
                static_cast<Rows&>(K) = K.win;
            }
            mrow0 = p0 + T - n, mrows = n;
        }
        if (count(NM - 1) <= 0) return -1;
        const float* best = cards[0].ham;
        for (int c = 1; c < NC; ++c) if (cards[c].ham[0] > best[0]) best = cards[c].ham;
        last_row = (a.logits ? (T - 1) % TW : 0);
        int nx;
        std::memcpy(&nx, best + 1, 4);
        if (a.logits) {
            lrow.resize((size_t) T * V);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < NC; ++c) std::memcpy(lrow.data() + (size_t) t * V + (size_t) v0(c), clog[c].data() + (size_t) t * VH, (size_t) vr(c) * 4);
            put("logits", lrow.data(), lrow.size() * 4);
        }
        return nx;
    }

    // -------------------------------------------------------------- dumps in ref_dump's format (card 0's thread)
    bool want(const char* n) const {
        for (auto& p : dnames) if (p == n) return true;
        return false;
    }
    std::vector<float> fetch(Card& K, const float* p, size_t n) {
        std::vector<float> v(n);
        CK(cudaStreamSynchronize(K.s));
        CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
        return v;
    }
    void put(const std::string& n, const void* p, size_t bytes) {
        std::lock_guard<std::mutex> l(dump_mu);
        static std::set<std::string> seen;
        const std::string path = a.dump + "/" + n + ".bin";
        FILE* f = std::fopen(path.c_str(), seen.insert(path).second ? "wb" : "ab");
        if (!f) throw std::runtime_error("ds4: cannot write into " + a.dump);
        std::fwrite(p, 1, bytes, f), std::fclose(f);
    }
    void dump(Card& K, const char* n, int il, const float* p, size_t cnt) {
        if (K.c || dnames.empty() || !want(n)) return;
        const std::vector<float> v = fetch(K, p, cnt);
        put(std::string(n) + "-" + std::to_string(il), v.data(), cnt * 4);
    }

    // -------------------------------------------------------------- a window of T <= TW tokens at position p0, on card K (its own host thread)
    // (the shapes: the fastest of bench/mb_small.cu; x in shared memory as long as a block's fits)
    int shared_x = env_i("DS4_SHARED_X", 1);
    template <int T, int RPW, int P = 1> void mvs(const Q8& W, const float* x, int ldx, float* y, int ldy, int gr, int acc, cudaStream_t st, int nt, const Comb* B) {
        const int g = RPW * nt / 32, nc = B ? T : 0;
        k_mvs<T, RPW, false, P><<<(W.rows + g - 1) / g + nc, nt, (size_t) W.cols * T * 4 / P, st>>>(W.q, W.s, W.cols, W.rows, x, ldx, gr, y, ldy, acc, B ? *B : Comb{}, nc);
    }
    // rows at 6 bits: two a warp, 16 warps a block; x in as many parts as 48 KB ask for (every shape is within 5 % on an RTX 3060)
    void mvq5(const Q8& W, const float* x, int ldx, float* y, int ldy, int T, int gr, int acc, cudaStream_t st) {
        const size_t sh = (size_t) W.cols * T * 4;
        const int P = sh <= 49152 ? 1 : 2, g = (W.rows + 31) / 32;
#define DS4_MV5(T_, P_) k_mvs5<T_, 2, false, P_><<<g, 512, sh / P_, st>>>(W.n5, W.h5, W.m5, W.cols, W.rows, x, ldx, gr, y, ldy, acc)
        if (T == 1) DS4_MV5(1, 1);
        else if (T == 2) { if (P == 1) DS4_MV5(2, 1); else DS4_MV5(2, 2); }
        else if (T == 3) { if (P == 1) DS4_MV5(3, 1); else DS4_MV5(3, 2); }
        else { if (P == 1) DS4_MV5(4, 1); else DS4_MV5(4, 2); }
#undef DS4_MV5
    }
    void mvq(Card& K, const Q8& W, const float* x, int ldx, float* y, int ldy, int T, int gr = 0, int acc = 0, cudaStream_t st = nullptr, const Comb* B = nullptr) {   // B: beside it
        if (!st) st = K.s;
        if (W.n5) return mvq5(W, x, ldx, y, ldy, T, gr, acc, st);
        if (shared_x) {   // (bench/mb_win.cu)
            const bool wide = W.cols > 1024, few = W.rows <= 2048, many = W.rows > 20000;
#define DS4_MV(T_, R_, NT_, P_) mvs<T_, R_, P_>(W, x, ldx, y, ldy, gr, acc, st, NT_, B)
            if (T == 1) {
                if (!wide) DS4_MV(1, 2, 256, 1); else if (few || many) DS4_MV(1, 1, 512, 1); else DS4_MV(1, 4, 256, 1);
            } else if (T == 2) {
                if (!wide) DS4_MV(2, 2, 256, 1); else if (few) DS4_MV(2, 2, 256, 2); else if (many) DS4_MV(2, 2, 512, 1); else DS4_MV(2, 1, 512, 1);
            } else if (T == 3) {
                if (!wide) DS4_MV(3, 2, 256, 1); else if (V41 && W.cols > 4096) DS4_MV(3, 4, 512, 2); else if (few || many) DS4_MV(3, 4, 512, 1); else DS4_MV(3, 2, 256, 4);
            } else {
                if (!wide) DS4_MV(4, 2, 256, 1); else if (few) DS4_MV(4, 4, 512, 2); else DS4_MV(4, 4, 256, 2);
            }
#undef DS4_MV
            return;
        }
        if (B) k_hc_comb<<<T, 32, 0, st>>>(B->mix, B->rs, B->base, B->scale, B->hw, B->heps, B->iters);
        const int g1 = (W.rows + 31) / 32, g2 = (W.rows + 15) / 16;
        switch (T) {
            case 1: k_mvq<1, 4><<<g1, 256, 0, st>>>(W.q, W.s, W.cols, W.rows, x, ldx, gr, y, ldy, acc); break;
            case 2: k_mvq<2, 4><<<g1, 256, 0, st>>>(W.q, W.s, W.cols, W.rows, x, ldx, gr, y, ldy, acc); break;
            case 3: k_mvq<3, 2><<<g2, 256, 0, st>>>(W.q, W.s, W.cols, W.rows, x, ldx, gr, y, ldy, acc); break;
            default: k_mvq<4, 2><<<g2, 256, 0, st>>>(W.q, W.s, W.cols, W.rows, x, ldx, gr, y, ldy, acc); break;
        }
    }
    void head_rows(Card& K, const float* x, float* y, int T) {   // the output matrix (bench/mb_out.cu)
        const Q4& W = K.out4;
        if (!W.q) return mvq(K, K.out, x, N, y, VH, T);
        const size_t sh = (size_t) W.cols * T * 4;
        if (T == 1) k_mvk<1, 4, 1><<<(W.rows + 31) / 32, 256, sh, K.s>>>(W.q, W.s, W.cols, W.rows, x, N, y, VH);
        else if (T == 2) k_mvk<2, 4, 1><<<(W.rows + 31) / 32, 256, sh, K.s>>>(W.q, W.s, W.cols, W.rows, x, N, y, VH);
        else if (T == 3) k_mvk<3, 8, 2><<<(W.rows + 63) / 64, 256, sh / 2, K.s>>>(W.q, W.s, W.cols, W.rows, x, N, y, VH);
        else k_mvk<4, 4, 2><<<(W.rows + 31) / 32, 256, sh / 2, K.s>>>(W.q, W.s, W.cols, W.rows, x, N, y, VH);
    }
    // a window's exchange: the experts' sum or the join writes this card's part into the other card's inbox; the join takes words as they come
    bool p2p = false;
    int xwords = env_i("DS4_XWORDS", 1), fuse = env_i("DS4_FUSE", 1);
    bool far = false;   // no peer access (NC == 2): the inboxes lie in page-locked RAM, where both cards reach them (as engine-m5n's, M5N_XCHG=host)
    bool words() const { return NC == 2 && xwords && (p2p || far) && !a.virt; }   // (on one card a waiting kernel can hold the other's back for good: seen under WSL)
    Send to_other(Card& K) { return words() ? Send{cards[1 - K.c].in + ((size_t) (K.xt % XR) << 13), (unsigned) (1 + K.xt % 65535)} : Send{}; }
    void flush(cudaStream_t s) { if (a.virt) cudaStreamQuery(s); }   // (WSL's driver keeps launches back until somebody asks)
    // the streams read for sublayer sub (2 il: attention, 2 il + 1: experts) behind the join I, in one kernel
    static constexpr int HCB = 16, HCT = 256;
#ifdef DS41
    void hc_step(Card& K, int sub, int T, const HcIn& I) {   // sub 2 NM: the output's; -1: none reads
        const Layer& L = K.L[(size_t) std::max(0, std::min(sub >> 1, NL - 1))];
        const bool ff = sub > 0 && (sub & 1);
        k_step41<<<T, BN, 0, K.s>>>(I, K.st, K.hw, K.rs, sub < 0 ? nullptr : sub == OUT ? K.onorm : sub == OUT + 2 ? K.don : ff ? L.fnorm : L.anorm, K.x, ff ? K.xh : nullptr, K.xs, eps,
                                    ff && !K.c && cpu ? hx : nullptr, tag(sub >> 1) & 0xffff);
    }
#else
    void hc_step(Card& K, int sub, int T, const HcIn& I) {
        const int il = sub >> 1;
        const Layer& L = K.L[(size_t) il];
        if (sub & 1) k_hc_step<HCB, HCT><<<dim3(HCB, T), HCT, 0, K.s>>>(I, K.st, K.hw, K.rs, L.ffn, L.fbase, L.fscale, L.fnorm, K.mix, K.x, K.xh, K.xs, eps, heps, K.hcg[0], ++K.hct, K.c || !cpu ? nullptr : hx, tag(il) & 0xffff);
        else k_hc_step<HCB, HCT><<<dim3(HCB, T), HCT, 0, K.s>>>(I, K.st, K.hw, K.rs, L.afn, L.abase, L.ascale, L.anorm, K.mix, K.x, nullptr, nullptr, eps, heps, K.hcg[0], ++K.hct, nullptr, 0);
    }
#endif
    void read_streams(Card& K, int sub, int T) {
        if (K.read == sub) { K.read = -1; return; }   // (the join did)
        hc_step(K, sub, T, HcIn{});
        K.mark("streams in");
    }
    void join_window(Card& K, int T, bool sent, int next = -1) {   // next: the sublayer that reads the streams then
        if ((next >= 0 && fuse) || V41) {
            if (!fuse) next = -1;
            HcIn I;
            if (words()) {
                I.p[0] = K.part, I.in = K.in + ((size_t) (K.xt % XR) << 13), I.tag = (unsigned) (1 + K.xt % 65535), I.c = K.c, I.far = far;
                if (!sent) I.X = to_other(K);
                ++K.xt;
            } else {
                const float* pt[NC];
                xchg(K, T, pt);
                for (int c = 0; c < NC; ++c) I.p[c] = pt[c];
            }
            hc_step(K, next, T, I);
            K.read = next;
            flush(K.s);
            K.mark("cards: join, streams in");
            return;
        }
#ifndef DS41
        if (!words()) { join(K, T); return; }
        k_join_x<<<T, 1024, 0, K.s>>>(K.part, K.in + ((size_t) (K.xt % XR) << 13), (unsigned) (1 + K.xt % 65535), K.c, K.st, K.hw, K.rs, eps, sent ? Send{} : to_other(K));
        ++K.xt;
        flush(K.s);
        K.mark("cards: join");
#endif
    }
    // this card's partial sums to the other card; returns the other's
    void xchg(Card& K, int T, const float* (&pt)[NC]) {
        const int b = (int) (K.xk++ & 1);
        for (int o = 0; o < NC; ++o) {
            if (o == K.c) continue;
            Card& O = cards[o];
            if (O.dev == K.dev) CK(cudaMemcpyAsync(O.recv[K.c][b], K.part, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, K.s));
            else CK(cudaMemcpyPeerAsync(O.recv[K.c][b], O.dev, K.part, K.dev, (size_t) T * N * 4, K.s));
        }
        CK(cudaEventRecord(K.ev_x[b], K.s));
        K.mark("cards: copy");
        bar.wait();
        for (int o = 0; o < NC; ++o) if (o != K.c) CK(cudaStreamWaitEvent(K.s, cards[o].ev_x[b], 0));
        K.mark("cards: wait");
        for (int c = 0; c < NC; ++c) pt[c] = c == K.c ? K.part : K.recv[c][b];
    }
    void join(Card& K, int T) {
        const float* pt[NC];
        xchg(K, T, pt);
        Parts P{};
        for (int c = 0; c < NC; ++c) P.p[c] = pt[c];
        k_join<<<T, BN, 0, K.s>>>(P, K.st, K.hw, K.rs, eps);
        K.mark("cards: join");
    }
    // work beside the main stream: after what K.s has so far; K.s goes on from joined() with both done
    int overlap = env_i("DS4_OVERLAP", 1);
    cudaStream_t fork(Card& K) {
        if (!overlap) return K.s;
        CK(cudaEventRecord(K.ev_a, K.s)), CK(cudaStreamWaitEvent(K.s2, K.ev_a, 0));
        return K.s2;
    }
    void joined(Card& K) {
        if (!overlap) return;
        CK(cudaEventRecord(K.ev_b, K.s2)), CK(cudaStreamWaitEvent(K.s, K.ev_b, 0));
        K.mark("side by side: wait");
    }
    std::FILE* trace = std::getenv("DS4_TRACE") ? std::fopen(std::getenv("DS4_TRACE"), "wb") : nullptr;
    std::FILE* trace_c = std::getenv("DS4_TRACE_CHUNK") ? std::fopen(std::getenv("DS4_TRACE_CHUNK"), "wb") : nullptr;
    // the picks of layer l as card 0 writes them into mapped memory: known by their tag
    uint32_t tag(int l) const { return (uint32_t) ((unsigned long long) wins * NL + (unsigned) l) & ((1u << (32 - PBITS)) - 1); }
    void await(const volatile uint32_t* p, int n, uint32_t tg, int* out, cudaStream_t s) {
        for (int i = 0; i < n; ++i) {
            uint32_t v;
            for (long k = 1; (v = p[i]) >> PBITS != tg; ++k) {
                __builtin_ia32_pause();
                if (k % 200000 == 0) {   // a card that failed writes nothing
                    const cudaError_t e = cudaStreamQuery(s);
                    if (e != cudaSuccess && e != cudaErrorNotReady) CK(e);
                }
            }
            out[i] = (int) (v & ((1u << PBITS) - 1));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    bool guessing(int l) const { return guess > 0 && l < lim && !cards[0].L[(size_t) l].hash; }
    void guess_picks(Card& K, int l, int T) {
        if (K.c || !guessing(l)) return;
        Layer& L = K.L[(size_t) l];
#ifdef DS41
        CK(cudaEventRecord(K.ev_g0, overlap ? K.s2 : K.s)), CK(cudaStreamWaitEvent(K.sg, K.ev_g0, 0));   // (after mix_ahead)
        k_guess41<<<T, BN, 0, K.sg>>>(K.st, K.hw, L.fnorm, K.gx, eps);
#else
        CK(cudaEventRecord(K.ev_g0, K.s)), CK(cudaStreamWaitEvent(K.sg, K.ev_g0, 0));
        k_hc_step<HCB, HCT><<<dim3(HCB, T), HCT, 0, K.sg>>>(HcIn{}, K.st, K.hw, K.rs, L.ffn, L.fbase, L.fscale, L.fnorm, K.gmix, K.gx, nullptr, nullptr, eps, heps, K.hcg[1], ++K.hct, nullptr, 0);
#endif
        const int ne = nex(l);
        k_mvb1<<<dim3((ne + 3) / 4, T), 128, 0, K.sg>>>(L.gate, N, ne, K.gx, N, K.glogit, ne, Comb{});
        k_router2<<<T, NEMAX, 0, K.sg>>>(K.glogit, ne, L.bias, nullptr, escale, K.gsel, K.gwsel, nullptr, Host{hgs + (size_t) l * TW * TK, hgw, nullptr, tag(l)});
        flush(K.sg);
    }
    // the copies for layer l's guessed picks set out, on both cards: fix: known picks (T rows of TK), else the guess of guess_picks
    void early(Card& K, int l, int T, const uint8_t* fix) {
        Plan& P = plans[(size_t) l];
        const Layer& L = K.L[(size_t) l];
        if (K.c == 0) {
            int gp[TW * TK];
            if (!fix) await(hgs + (size_t) l * TW * TK, T * TK, tag(l), gp, K.sg);
            Cache::Pool& pl = cache.pools[(size_t) L.cls];
            const int tk = ntk(l);
            P.early.clear(), P.ng = T * tk;
            for (int k = 0; k < tk; ++k)   // the likeliest of every token first
                for (int t = 0; t < T; ++t) P.gs[k * T + t] = fix ? fix[t * TK + k] : gp[t * TK + k];
            for (int i = 0; i < P.ng; ++i)
                if (const int sl = cache.slot[(size_t) l * NE + P.gs[i]]; sl >= 0) cache.touch(pl, sl);
            const int most = fix ? T * TK : guess;
            for (int i = 0; i < P.ng && (int) P.early.size() < most; ++i)
                if (cache.slot[(size_t) l * NE + P.gs[i]] < 0) {
                    const int sl = cache.take(L.cls, l * NE + P.gs[i]);
                    pl.fill[(size_t) sl] = (int) (nfill + (long) P.early.size());
                    P.early.push_back({L.cls, sl, P.gs[i]}), missed[(size_t) l * NE + P.gs[i]] += 0.25f;
                }
            g_copied += (long) P.early.size();
            guessed.fetch_add(1, std::memory_order_acq_rel);
        } else {
            const long want = early_at[K.c] + 1;
            while (guessed.load(std::memory_order_acquire) < want) __builtin_ia32_pause();
        }
        ++early_at[K.c];
        if (!P.early.empty()) {
            const size_t sb = cache.pools[(size_t) L.cls].bytes;
            long f = K.c ? fills[K.c].load(std::memory_order_relaxed) : nfill;
            // (the slots' last readers are done: the host saw picks that came after them on all cards)
            if (!words()) CK(cudaStreamWaitEvent(K.cp, K.ev_d, 0));
            for (const auto& c : P.early) {
                CK(cudaMemcpyAsync(K.pool[c.cls] + (size_t) c.slot * sb, K.half(l, c.e), L.fmt.bytes, cudaMemcpyHostToDevice, K.cp));
                CK(cudaEventRecord(K.ev_f[f++ % Card::NFILL], K.cp));
            }
            if (K.c) fills[K.c].store(f, std::memory_order_release); else nfill = f;
        }
    }
    void attention(Card& K, int il, int T, int p0) {
        if (!V41) guess_picks(K, il + ahead, T);
        att_rows(K, il, T, p0), att_rest(K, il, T, p0);
    }
    void att_rows(Card& K, int il, int T, int p0) {   // the window's rows: q's first half, K = V into its ring, the compressors'
        Layer& L = K.L[(size_t) il];
#ifdef DS41
        if (L.eg >= 0) engram(K, L, T);
#endif
        read_streams(K, 2 * il, T);
        dump(K, "attn_norm", il, K.x, (size_t) T * N);
#ifdef DS41
        mix_ahead(K, L.afn, L.abase, L.ascale, T);
        guess_picks(K, il, T);
        mvq(K, L.aw, K.x, N, K.ay, L.aw.rows, T);
        K.mark("att: q_a, kv");
        const AttSrc A{L.raw, L.ck, L.cs, nullptr, nullptr, Ring{0, 2 * WIN - 1}, Ring{0, 15}};
        k_att_prep41<<<T, BN, 0, K.s>>>(K.ay, L.aw.rows, L.qn, L.kn, L.freq, L.cr, p0, K.qr, A, eps);
        dump(K, "qr_norm", il, K.qr, (size_t) T * QR);
        if (const int nb = L.cr ? (p0 + T) / L.cr - p0 / L.cr : 0; nb) {   // the latents this window completes
            float *lat = K.ey, *key = lat + (size_t) nb * HD;
            k_latent41<<<nb, HD, 0, K.s>>>(L.ck, L.cs, A.rc, L.cr, p0, L.cn, L.freq, L.comp, lat, eps);
            dump(K, "comp_latent", il, lat, (size_t) nb * HD);
            k_mvf<256><<<dim3(ID, nb), 256, 0, K.s>>>(L.ik41, HD, lat, HD, key, ID);
            k_ikey41<<<nb, ID, 0, K.s>>>(key, L.icn, L.cr, p0 / L.cr, L.freq, L.icomp, eps);
        }
        K.mark("att: rows, compress");
#else
        const Comb B{K.mix, K.rs, L.abase, L.ascale, K.hw, heps, iters};   // (needed by the join only)
        mvq(K, L.aw, K.x, N, K.ay, L.aw.rows, T, 0, 0, K.s, &B);
        K.mark("att: q_a, kv");
        AttSrc A{L.raw, L.ck, L.cs, L.ik, L.is, Ring{0, 2 * WIN - 1}, Ring{0, L.ratio == R4 ? 15 : 255}};
        k_att_prep<<<T, 512, 0, K.s>>>(K.ay, L.aw.rows, L.qn, L.kn, L.freq, L.ape, L.iape, L.ratio, p0, K.qr, A, eps);
        dump(K, "qr_norm", il, K.qr, (size_t) T * QR);
        const int nb = L.ratio ? (p0 + T) / L.ratio - p0 / L.ratio : 0;   // the blocks this window completes
        if (nb && L.ratio == R4) {
            k_compress<HD, R4><<<nb, HD, 0, K.s>>>(L.ck, L.cs, A.rc, p0, T, L.cn, L.freq, L.comp, eps);
            k_compress<ID, R4><<<nb, ID, 0, K.s>>>(L.ik, L.is, A.rc, p0, T, L.icn, L.freq, L.icomp, eps);
        } else if (nb)
            k_compress<HD, R128><<<nb, HD, 0, K.s>>>(L.ck, L.cs, A.rc, p0, T, L.cn, L.freq, L.comp, eps);
        K.mark("att: rows, compress");
#endif
    }
    void att_rest(Card& K, int il, int T, int p0) {
        Layer& L = K.L[(size_t) il];
        const AttSrc A{L.raw, L.ck, L.cs, L.ik, L.is, Ring{0, 2 * WIN - 1}, Ring{0, L.ratio == R4 ? 15 : 255}};
        const int nc = L.ratio ? (p0 + T) / L.ratio : 0;
        const bool ix = L.lists && nc > ITOP;   // more blocks than a token reads: the indexer picks, beside the queries
        if (ix) {
            const cudaStream_t s2 = fork(K);
            mvq(K, L.iqb, K.qr, QR, K.iq, IH * ID, T, 0, 0, s2);
            k_q<ID, false><<<dim3(IH / 8, T), 256, 0, s2>>>(K.iq, IH, p0, L.freq, eps);
            k_mvf<256><<<dim3(IH, T), 256, 0, s2>>>(L.iproj, N, K.x, N, K.iw, IH);
            if (!overlap) K.mark("idx: q");
            if (nc <= 8192) k_idx_score_w<<<dim3(SMS, T), 32 * HGN, 0, s2>>>(K.iq, K.iw, L.icomp, p0, 0, K.ldi, K.score, L.ratio);
            else k_idx_score<<<dim3((nc + 127) / 128, T), 128, 0, s2>>>(K.iq, K.iw, L.icomp, p0, 0, K.ldi, K.score, L.ratio);
#ifdef DS41
            candidates(K, L, K.score, p0, 0, T, (unsigned*) K.ey, s2);
#endif
            if (!overlap) K.mark("idx: scores");
            k_topk<<<T, 1024, 0, s2>>>(K.score, K.ldi, p0, 0, K.list, K.cand, L.ratio);
            if (!overlap) K.mark("idx: top");
        }
        mvq(K, L.qb, K.qr, QR, K.q, NHC * HD, T);
        K.mark("att: q_b");
        k_qw<<<dim3(NHC, T), HD / 4, 0, K.s>>>(K.q, NHC, p0, L.freq, eps);
        K.mark("att: q rope");
        if (ix) joined(K);
        Keys Y{L.raw, A.rk, L.comp, K.list, L.ratio, listed(L)};
#ifdef DS41
        if (il >= NM) Y.lo = dlo, Y.end = p0 + T - 1, Y.most = WIN + T;   // (the WIN positions before the block, and the block)
        const int nk = std::min(p0 + T - Y.lo, Y.most) + (listed(L) ? std::min(nc, ITOP) : nc);
#else
        const int nk = std::min(p0 + T, WIN) + (listed(L) ? std::min(nc, ITOP) : nc);
#endif
        k_att_sx<2><<<dim3(std::min(SMS, (nk + 1) / 2), T), 2 * OGC * 32, 0, K.s>>>(K.q, Y, p0, 0, K.S, K.ldS);
        K.mark("att: scores");
        if (nk <= 1024) k_att_ew<<<dim3(NHC, T), 256, 0, K.s>>>(K.S, K.ldS, Y, p0, 0, L.sink);
        else k_att_e<<<dim3(NHC, T), 256, 0, K.s>>>(K.S, K.ldS, Y, p0, 0, L.sink);
        K.mark("att: softmax");
        k_att_vx<<<dim3(HD / 16, T), NHC * 8, 0, K.s>>>(K.S, K.ldS, Y, p0, 0, L.freq, K.ao);
        K.mark("att: values");
        mvq(K, L.oa, K.ao, NHC * HD, K.lo, OGC * ORK, T, ORK);
        K.mark("att: o_a");
        mvq(K, L.ob, K.lo, OGC * ORK, K.part, N, T);
        K.mark("att: o_b");
        // (the guess may still read the streams while the join changes them: it would be a worse guess, nothing else)
    }
    // the window's picks are on the host (card 0's thread): which experts the cards compute from their slots, which halves are copied for
    // it now, which experts the CPU computes, and which of those get a slot in the background
    void plan(int il, int T) {
        Card& K = cards[0];
        const Layer& L = K.L[(size_t) il];
        Cache::Pool& pl = cache.pools[(size_t) L.cls];
        int sel[TW * TK];
        await(hsel + (size_t) il * TW * TK, T * TK, tag(il), sel, K.s);
        const int tk = ntk(il);
        Plan& P = plans[(size_t) il];
        P.now.clear(), P.later.clear(), P.waits.clear(), P.jobs.clear();
        if (trace) {   // DS4_TRACE=file: a line of int16 a layer and token: the layer, its picks, the guessed ones (-1: none), for tools/cache_sim.cpp
            for (int t = 0; t < T; ++t) {
                int16_t r[1 + 2 * TK] = {(int16_t) il};
                for (int k = 0; k < TK; ++k) r[1 + k] = (int16_t) sel[t * TK + k], r[1 + TK + k] = P.ng ? (int16_t) P.gs[k * T + t] : (int16_t) -1;
                std::fwrite(r, 2, 1 + 2 * TK, trace);
            }
        }
        CpuExpert ce[TW * TK];
        unsigned got = 0;   // tokens whose x the CPU has
        int nc = 0, un = 0;
        struct U { int e, n; bool old; } miss[TW * TK];
        bool on_cpu[NEMAX] = {};
        if (P.ng) {
            bool is[NEMAX] = {}, pk[NEMAX] = {};
            for (int i = 0; i < P.ng; ++i) is[P.gs[i]] = true;
            for (int i = 0; i < T * TK; ++i) if (i % TK < tk) pk[sel[i]] = true, g_same += is[sel[i]];
            for (const auto& c : P.early) g_used += pk[c.e];
            g_all += T * tk, P.ng = 0;
        }
        for (int i = 0; i < T * TK; ++i) {
            if (i % TK >= tk) continue;
            const int id = il * NE + sel[i], sl = cache.slot[(size_t) id];
            if (sl >= 0) {
                cache.touch(pl, sl), ++cache.hits;
                int& f = pl.fill[(size_t) sl];
                if (f >= 0) {
                    // (an event used again since stands for a later copy: done then means this one is done too)
                    {
                        bool ok = true;
                        for (int c = 0; c < NC; ++c) ok = ok && cudaEventQuery(cards[c].ev_f[f % Card::NFILL]) == cudaSuccess;
                        if (ok) f = -1;
                        else P.waits.push_back(f);
                    }
                }
            } else {
                int u = 0;
                while (u < un && miss[u].e != sel[i]) ++u;
                if (u == un) miss[un++] = U{sel[i], 0, cache.seen[(size_t) id] + 256 > wins && cache.seen[(size_t) id]};
                ++miss[u].n, ++cache.misses, missed[(size_t) id] += 1.f;
            }
            cache.seen[(size_t) id] = wins, cache.heat[(size_t) id] += 1.f;
        }
        // misses to the side that would be done first; those wanted by more tokens go to the cards
        std::stable_sort(miss, miss + un, [](const U& x, const U& y) { return x.n > y.n; });
        float tc = 0, tp = 0;
        for (long f = nfill - 1; un && f >= 0 && f > nfill - 8 && cudaEventQuery(cards[0].ev_f[f % Card::NFILL]) == cudaErrorNotReady; --f) tp += pcie_ms;   // the copies before
        tp = std::max(0.f, tp - 0.5f * pcie_ms);
        ++pr_miss[std::min(un, 7)];
        for (int u = 0; u < un; ++u) {
            const float c = tc + cpu_ms * (float) miss[u].n, p = tp + pcie_ms;
            if (cpu && c <= p) tc = c, on_cpu[miss[u].e] = true;
            else tp = p, P.now.push_back({L.cls, cache.take(L.cls, il * NE + miss[u].e), miss[u].e});
        }
        const size_t nnow = P.now.size();
        auto copied = [&](int e) {
            for (size_t i = 0; i < nnow; ++i) if (P.now[i].e == e) return true;
            return false;
        };
        for (int pass = 0; pass < 2; ++pass) {   // the jobs whose halves are there first
            for (int i = 0; i < T * TK; ++i) {
                if (on_cpu[sel[i]] || i % TK >= tk) continue;
                const int sl = cache.slot[(size_t) il * NE + sel[i]];
                const bool late = copied(sel[i]) || pl.fill[(size_t) sl] >= 0;
                if (late == (pass == 1)) P.jobs.push_back({L.cls, sl, i});
            }
            if (!pass) P.nready = (int) P.jobs.size();
        }
        P.njobs = (int) P.jobs.size();
        for (int i = 0; i < T * TK; ++i)
            if (on_cpu[sel[i]] && i % TK < tk) {
                {
                    CpuExpert x{};
                    for (int c = 0; c < NC; ++c) x.f[c] = &cards[c].L[(size_t) il].fmt, x.half[c] = cards[c].half(il, sel[i]);
                    x.x = xf.data() + (size_t) (i / TK) * N, x.w = hw[i], x.t = i / TK;
                    ce[nc++] = x;
                }
                if (!(got >> (i / TK) & 1)) got |= 1u << (i / TK), take_x(hx + (size_t) (i / TK) * N, tag(il) & 0xffff, hxs[i / TK], xf.data() + (size_t) (i / TK) * N);
            }
        P.ncpu = nc, cache.cpu += nc;
        if (nc) cpu->start(ce, nc, T, hy);
        // a slot for those the CPU computes: the ones picked not long ago first (an expert's second pick says more than its first)
        int nf = 0;
        for (int old = 1; old >= 0; --old)
            for (int u = 0; u < un && nf < fill_max; ++u)
                if (on_cpu[miss[u].e] && miss[u].old == (old == 1)) {
                    const int sl = cache.take(L.cls, il * NE + miss[u].e);
                    pl.fill[(size_t) sl] = (int) (nfill + nf);
                    P.later.push_back({L.cls, sl, miss[u].e}), ++nf, ++cache.fills;
                }
    }
#ifdef DS41
    template <class F> void by_type(uint32_t t, F f) {
        if (t == TY_IQ1S) f(std::integral_constant<int, TY_IQ1S>());
        else if (t == TY_IQ1M) f(std::integral_constant<int, TY_IQ1M>());
        else if (t == TY_IQ2XXS) f(std::integral_constant<int, TY_IQ2XXS>());
        else if (t == TY_IQ2XS) f(std::integral_constant<int, TY_IQ2XS>());
        else f(std::integral_constant<int, TY_IQ2S>());
    }
#else
    template <class F> void by_type(uint32_t t, F f) {
        if (t == TY_IQ2XS) f(std::integral_constant<int, TY_IQ2XS>());
        else if (t == TY_IQ3XXS) f(std::integral_constant<int, TY_IQ3XXS>());
        else f(std::integral_constant<int, TY_MXFP4>());
    }
#endif
    void k_mvs_glu(Card& K, const Layer& L, int T) {
        auto go = [&](auto t) {
            constexpr int TT = decltype(t)::value;
            if (L.sdn.n5) k_mvs5<TT, 2, true><<<(L.sdn.rows + 15) / 16, 256, (size_t) FEC * TT * 4, K.s>>>(L.sdn.n5, L.sdn.h5, L.sdn.m5, FEC, L.sdn.rows, K.gu, 2 * FEC, 0, K.part, N, 0);
            else k_mvs<TT, 2, true><<<(L.sdn.rows + 15) / 16, 256, (size_t) FEC * TT * 4, K.s>>>(L.sdn.q, L.sdn.s, FEC, L.sdn.rows, K.gu, 2 * FEC, 0, K.part, N, 0, Comb{}, 0);
        };
        if (T == 1) go(std::integral_constant<int, 1>()); else if (T == 2) go(std::integral_constant<int, 2>());
        else if (T == 3) go(std::integral_constant<int, 3>()); else go(std::integral_constant<int, 4>());
    }
    void experts(Card& K, int il, int T) {
        Layer& L = K.L[(size_t) il];
        Plan& P = plans[(size_t) il];
        if (guessing(il + ahead)) early(K, il + ahead, T, nullptr);
        if (K.c == 0) {
            const double t0 = now_s();
            int s0[TK];
            await(hsel + (size_t) il * TW * TK, TK, tag(il), s0, K.s);
            pr_pick += now_s() - t0;
            for (int c = 1; c < NC; ++c)
                while (fills[c].load(std::memory_order_acquire) < nfill) __builtin_ia32_pause();   // peers' copies so far have their events
            plan(il, T);
            planned.fetch_add(1, std::memory_order_acq_rel);
        } else {
            const long want = ++plan_at[K.c];
            while (planned.load(std::memory_order_acquire) < want) __builtin_ia32_pause();
        }
        K.mark("exp: host plans");
        const size_t sb = cache.pools[(size_t) L.cls].bytes;
        auto place = [&](const Plan::Copy& c) { return K.pool[c.cls] + (size_t) c.slot * sb; };
        auto from = [&](const Plan::Copy& c) { return K.half(il, c.e); };
        if (!P.now.empty()) {   // into slots whose last readers are ahead of ev_u
            if (!words()) CK(cudaEventRecord(K.ev_u, K.s)), CK(cudaStreamWaitEvent(K.cp, K.ev_u, 0));
            const cudaEvent_t e0 = K.prof ? K.pr.event(K.cp) : cudaEvent_t{};
            for (const auto& c : P.now) CK(cudaMemcpyAsync(place(c), from(c), L.fmt.bytes, cudaMemcpyHostToDevice, K.cp));
            if (K.prof) K.pr.copies.push_back({e0, K.pr.event(K.cp), (double) L.fmt.bytes * (double) P.now.size()});
            CK(cudaEventRecord(K.ev_n, K.cp));
        }
        for (int part = 0; part < 2; ++part) {
            if (part) {   // the shared expert's second half while halves are on their way or the CPU computes
                k_mvs_glu(K, L, T);
                K.mark("shared expert, down");
            }
            const int j0 = part ? P.nready : 0, n = part ? P.njobs - P.nready : P.nready;
            if (!n) continue;
            Jobs jb;
            for (int i = 0; i < n; ++i) {
                const Plan::J& j = P.jobs[(size_t) (j0 + i)];
                jb.j[i] = Job{K.pool[j.cls] + (size_t) j.slot * sb, j.pick, j.pick / TK};
            }
            if (part) {
                if (!P.now.empty()) CK(cudaStreamWaitEvent(K.s, K.ev_n, 0));
                for (int f : P.waits) CK(cudaStreamWaitEvent(K.s, K.ev_f[f % Card::NFILL], 0));
                K.mark("exp: wait for PCIe");
            }
#ifdef DS41
            by_type(L.fmt.gate.type, [&](auto t) {
                constexpr int TY = decltype(t)::value;
                if (T == 1) k_iq41_gu<TY, 1><<<SMS, 512, 0, K.s>>>(jb, n, L.G, L.U, K.tab, K.xh, K.xs, K.eh);
                else if (T == 2) k_iq41_gu<TY, 2><<<SMS, 512, 0, K.s>>>(jb, n, L.G, L.U, K.tab, K.xh, K.xs, K.eh);
                else k_iq41_gu<TY, 3><<<SMS, 512, 0, K.s>>>(jb, n, L.G, L.U, K.tab, K.xh, K.xs, K.eh);
            });
            K.mark("exp: gate, up");
            by_type(L.fmt.down.type, [&](auto t) { k_iq41_dn<decltype(t)::value><<<4 * SMS, 256, 0, K.s>>>(jb, n, L.D, K.tab, K.eh, K.wsel, K.ey); });
#else
            by_type(L.fmt.gate.type, [&](auto t) {
                constexpr int TY = decltype(t)::value;
                if constexpr (TY != TY_MXFP4) k_iq_gu<TY><<<SMS, 512, 0, K.s>>>(jb, n, L.G, L.U, K.tab, K.xh, K.xs, K.eh);
                else
                k_exp_gu<TY><<<dim3(FEC / 16, n), 256, 0, K.s>>>(jb, L.G, L.U, K.tab, K.xh, K.xs, K.eh);
            });
            K.mark("exp: gate, up");
            by_type(L.fmt.down.type, [&](auto t) {
                constexpr int TY = decltype(t)::value;
                if constexpr (TY != TY_MXFP4) k_iq_dn<TY><<<4 * SMS, 256, 0, K.s>>>(jb, n, L.D, K.tab, K.eh, K.wsel, K.ey);
                else k_exp_dn<TY><<<dim3(N / 64, n), 256, 0, K.s>>>(jb, L.D, K.tab, K.eh, K.wsel, K.ey);
            });
#endif
            K.mark("exp: down");
        }
        if (P.njobs && !words()) CK(cudaEventRecord(K.ev_d, K.s));
        if (!P.later.empty()) {
            if (!words()) CK(cudaEventRecord(K.ev_u, K.s)), CK(cudaStreamWaitEvent(K.cp, K.ev_u, 0));
            long f = K.c ? fills[K.c].load(std::memory_order_relaxed) : nfill;
            for (const auto& c : P.later) {
                CK(cudaMemcpyAsync(place(c), from(c), L.fmt.bytes, cudaMemcpyHostToDevice, K.cp));
                CK(cudaEventRecord(K.ev_f[f++ % Card::NFILL], K.cp));
            }
            if (K.c) fills[K.c].store(f, std::memory_order_release); else nfill = f;
        }
        unsigned mask[4] = {};
        for (int i = 0; i < P.njobs; ++i) mask[P.jobs[(size_t) i].pick / TK] |= 1u << (P.jobs[(size_t) i].pick % TK);
        const uint4 m4 = make_uint4(mask[0], mask[1], mask[2], mask[3]);
        const bool add = K.c == 0 && P.ncpu;   // the CPU's whole experts join card 0's part
        if (add) {
            const double t0 = now_s();
            cpu->wait();
            pr_cpu += now_s() - t0;
            K.mark("exp: wait for the CPU");
        }
        k_exp_sum<<<dim3(N / 2 / 256, T), 256, 0, K.s>>>(K.ey, m4, add ? hy : nullptr, K.part, to_other(K));
        K.mark("exp: sum");
    }
    std::atomic<long> fills[NC] = {};   // each card's copy of nfill
    void feed_forward(Card& K, int il, int T) {
        Layer& L = K.L[(size_t) il];
        read_streams(K, 2 * il + 1, T);
        dump(K, "ffn_norm", il, K.x, (size_t) T * N);
#ifdef DS41
        mix_ahead(K, L.ffn, L.fbase, L.fscale, T);
        k_mvb1<<<dim3((nex(il) + 3) / 4, T), 128, 0, K.s>>>(L.gate, N, nex(il), K.x, N, K.logit, nex(il), Comb{});
#else
        k_mvb1<<<dim3((NE + 3) / 4 + 1, T), 128, 0, K.s>>>(L.gate, N, NE, K.x, N, K.logit, NE, Comb{K.mix, K.rs, L.fbase, L.fscale, K.hw, heps, iters});
#endif
        const uint8_t* fix = L.hash ? hfix + (size_t) il * std::max(TW, K.pf.TC) * TK : nullptr;
        const int ne = nex(il);
        Host H = K.c ? Host{} : Host{hsel + (size_t) il * TW * TK, hw, hxs, tag(il)};
        H.tk = ntk(il);
        auto both = [&](auto t) {
            constexpr int TT = decltype(t)::value;
            if (L.sgu.n5) k_router_gu5<TT><<<TT + L.sgu.rows / (NEMAX / 16), NEMAX, (size_t) N * TT * 4, K.s>>>(K.logit, ne, L.bias, fix, escale, K.sel, K.wsel, K.xs, H, L.sgu.n5, L.sgu.h5, L.sgu.m5, N, L.sgu.rows, K.x, K.gu);
            else k_router_gu<TT><<<TT + L.sgu.rows / (NEMAX / 16), NEMAX, (size_t) N * TT * 4, K.s>>>(K.logit, ne, L.bias, fix, escale, K.sel, K.wsel, K.xs, H, L.sgu.q, L.sgu.s, N, L.sgu.rows, K.x, K.gu);
        };
        if (T == 1) both(std::integral_constant<int, 1>());
        else if (T == 2) both(std::integral_constant<int, 2>());
        else {
            k_router2<<<T, NEMAX, 0, K.s>>>(K.logit, ne, L.bias, fix, escale, K.sel, K.wsel, K.xs, H);
            mvq(K, L.sgu, K.x, N, K.gu, 2 * FEC, T);
        }
        flush(K.s);
        K.mark("router; shared expert, up");
        experts(K, il, T);
    }
    void window(Card& K, int T, int p0) {
        CK(cudaSetDevice(K.dev));
        K.kind = 0, K.mark("start");
        k_start<<<T, BN, 0, K.s>>>(hemb, K.st, K.rs, eps, V41 ? K.hw : nullptr);
        if (guess > 0) for (int il = 0; il < std::min(hash, NM); ++il) early(K, il, T, hfix + (size_t) il * std::max(TW, K.pf.TC) * TK);
        for (int il = 0; il < NM; ++il) {
            K.kind = kind_of(K.L[(size_t) il]);
#ifdef DS41
            if (mtp && il >= FL && il < FL + 3) k_feat41<<<T, BN, 0, K.s>>>(K.st, K.df + (size_t) (il - FL) * 256 * N, p0);
#endif
            attention(K, il, T, p0);
            sum_dump(K, "attn_out", il, T);
            if (V41) joined(K);
            join_window(K, T, false, 2 * il + 1);
            feed_forward(K, il, T);
            sum_dump(K, "ffn_out", il, T);
            if (V41) joined(K);
            join_window(K, T, true, il + 1 < NM ? (K.L[(size_t) il + 1].eg >= 0 ? -1 : 2 * il + 2) : V41 ? OUT : -1);
            dump(K, "l_last", il, K.st, (size_t) T * HC * N);
            if (a.check) same(K, il, T);
        }
#ifdef DS41
        read_streams(K, OUT, T);
#else
        k_mvf<256><<<dim3(HC, T), 256, 0, K.s>>>(K.ofn, HC * N, K.st, HC * N, K.mix, HC);
        k_hc_head<<<T, 1024, 0, K.s>>>(K.st, K.mix, K.rs, K.obase, K.oscale, K.onorm, K.x, eps, heps);
#endif
        if (K.c == 0 && want("result_norm")) {
            const std::vector<float> v = fetch(K, K.x, (size_t) T * N);
            put("result_norm", v.data(), v.size() * 4);
        }
        head_rows(K, K.x, K.lg, T);
        k_argmax<<<T, 1024, 0, K.s>>>(K.lg, vr(K.c), VH, v0(K.c), K.ham);
        K.kind = 0, K.mark("output");
        const double t0 = now_s();
        CK(cudaStreamSynchronize(K.s));
        if (!K.c) pr_end += now_s() - t0;
        if (K.prof) CK(cudaStreamSynchronize(K.cp)), K.pr.collect();
    }
    void profile(const char* what, uint32_t w0) {   // since the last call
        const double n = std::max(1u, nwin - w0), q = 1e3 / n, p = std::max(1L, cache.hits + cache.misses);
        std::fprintf(stderr, "ds4: %s: %u windows of %.2f ms: waiting for picks %.2f, for the CPU %.2f, for the end %.2f; picks in VRAM %.1f %%, on the CPU %.1f %%, "
                             "%.1f filled behind a window; layers by missing experts", what, nwin - w0, pr_win * q, pr_pick * q, pr_cpu * q, pr_end * q, 100.0 * cache.hits / p,
                     100.0 * cache.cpu / p, cache.fills / n);
        for (long& m : pr_miss) std::fprintf(stderr, " %.1f", m / n), m = 0;
        if (g_all) std::fprintf(stderr, "; guessed %.1f %% of the picks, %.1f copies ahead, %.1f %% of them picked", 100.0 * g_same / g_all, g_copied / n, 100.0 * g_used / std::max(1L, g_copied));
        g_all = g_same = g_copied = g_used = 0;
        std::fprintf(stderr, "\n");
        int nl[3] = {};
        for (const Layer& L : cards[0].L) ++nl[kind_of(L)];
        for (Card& K : cards) K.pr.print((std::string(what) + ", card " + std::to_string(K.c)).c_str(), nl);
        pr_win = pr_pick = pr_cpu = pr_end = 0, cache.hits = cache.misses = cache.cpu = cache.fills = 0;
    }
    int own_id(int i) const { const int j = (i >= dne[1]) + (i >= dne[2]); return (NM + j) * NE + i - dne[j]; }
    void own_slots() { for (int i = 0; V41 && mtp && i < cache.pools[2].n; ++i) cache.give(cache.pools[2], i, own_id(i)); }   // V4.1's drafter: an expert a slot, for good
    void forget_slots() {   // an empty cache (tests)
        for (Card& K : cards) CK(cudaSetDevice(K.dev)), CK(cudaStreamSynchronize(K.cp));
        for (Cache::Pool& p : cache.pools) cache.init(p, p.bytes, p.n);
        std::fill(cache.slot.begin(), cache.slot.end(), -1), std::fill(cache.heat.begin(), cache.heat.end(), 0.f), std::fill(cache.seen.begin(), cache.seen.end(), 0u);
        own_slots();
    }
    // the join, with the sum of the two parts dumped before it
    void join_dump(Card& K, const char* n, int il, int T) {
        sum_dump(K, n, il, T);
        join(K, T);
    }
    void sum_dump(Card& K, const char* n, int il, int T) {
        if (!dnames.empty() && want(n)) {
            const std::vector<float> v = fetch(K, K.part, (size_t) T * N);
            static std::vector<float> other[NC];
            other[K.c] = v;
            bar.wait();
            if (K.c == 0) {
                std::vector<float> s(v.size());
                for (size_t i = 0; i < s.size(); ++i) {
                    float acc = other[0][i];
                    for (int c = 1; c < NC; ++c) acc += other[c][i];
                    s[i] = acc;
                }
                put(std::string(n) + "-" + std::to_string(il), s.data(), s.size() * 4);
            }
            bar.wait();
        }
    }
    void same(Card& K, int il, int T) {   // both cards must hold the same bits after every layer
        static std::vector<float> v[NC];
        v[K.c] = fetch(K, K.st, (size_t) T * HC * N);
        bar.wait();
        if (K.c == 0) for (int c = 1; c < NC; ++c) if (std::memcmp(v[0].data(), v[c].data(), v[0].size() * 4)) std::fprintf(stderr, "ds4: the cards differ after layer %d (0 vs %d)\n", il, c);
        bar.wait();
    }
    // both cards run ids[0 .. T) at position toks.size(); next[t] = the greedy token after ids[t]. The conversation grows only in run()
    void run(const int* ids, int T, int* next) {
        win(ids, T, next);
        toks.insert(toks.end(), ids, ids + T);
    }
    void new_tags() { ++wins, planned.store(0), guessed.store(0); for (int c = 0; c < NC; ++c) plan_at[c] = early_at[c] = 0; }
    // -------------------------------------------------------------- the draft head: the model's own next layer. Its input at position t: the
    // streams after the model's last layer at t and the token at t + 1; its output: the token at t + 2. It attends to its own last 128
    // rows, so every position is fed to it, with the drafts or (cheaper) without
    bool drafting = false;
    int mtp_fed = 0;                 // positions whose rows it holds
    int mrow0 = 0, mrows = 0;        // cards' st: the streams of positions [mrow0, mrow0 + mrows)
    double pr_mtp = 0;
    long n_mtp = 0;
    // T rows of streams (src) and next tokens' embeddings (memb) at position p0; draft: the last one's next token into mham
    void mtp_pass(Card& K, const float* src, int T, int p0, bool draft) {
#ifndef DS41
        CK(cudaSetDevice(K.dev));
        const int il = NM;
        K.kind = 0, K.mark("start");
        k_rms<<<T, BN, 0, K.s>>>(memb, K.men, K.mxe, eps);
        k_rms<<<T * HC, BN, 0, K.s>>>(src, K.mhn, K.mxh, eps);
        mvq(K, K.mep, K.mxe, N, K.mye, N, T);
        for (int t = 0; t < T; ++t) mvq(K, K.mhp, K.mxh + (size_t) t * HC * N, N, K.myh + (size_t) t * HC * N, N, HC);
        k_mtp_in<<<T, BN, 0, K.s>>>(K.mye, K.myh, K.mst, K.mrs, eps);
        K.mark("draft head: input");
        float *const st = K.st, *const rs = K.rs, *const qr = K.qr, *const h = K.hw, *const mx = K.mix;
        K.st = K.mst, K.rs = K.mrs;
        att_rows(K, il, T, p0);
        if (draft) {   // the last row goes on alone
            const int r = T - 1;
            K.st += (size_t) r * HC * N, K.rs += r, K.qr += (size_t) r * QR, K.hw += (size_t) r * HWN, K.mix += (size_t) r * NMIX;
            guess_picks(K, il, 1);
            att_rest(K, il, 1, p0 + r), join_window(K, 1, false, 2 * il + 1);
            feed_forward(K, il, 1), join_window(K, 1, true);
            k_mvf<256><<<dim3(HC, 1), 256, 0, K.s>>>(K.mfn, HC * N, K.st, HC * N, K.mix, HC);
            k_hc_head<<<1, 1024, 0, K.s>>>(K.st, K.mix, K.rs, K.mbase, K.mscale, K.mon, K.x, eps, heps);
            head_rows(K, K.x, K.mlg, 1);
            k_argmax_p<<<1, 1024, 0, K.s>>>(K.mlg, vr(K.c), v0(K.c), K.mham);
            K.mark("output");
        }
        K.st = st, K.rs = rs, K.qr = qr, K.hw = h, K.mix = mx;
        flush(K.s);
        if (draft) CK(cudaStreamSynchronize(K.s));
        if (K.prof) CK(cudaStreamSynchronize(K.s)), CK(cudaStreamSynchronize(K.cp)), K.pr.collect();
#endif
    }
#ifdef DS41
    // DSpark, V4.1's drafter: three layers of the model's own kind that read the mean streams in front of layers FL .. FL + 2 as their K = V (the last
    // 128 positions) and a block: the newest token, then "not known" in place of the tokens to draft. Every row of the block names the token after
    // it, with a term that follows from the token drafted for the row before
    int flo = 0, fend = 0;     // K.df holds positions [flo, fend)
    int dlo = 0;               // the drafter's K = V: [dlo, mtp_fed)
    int block = 1, bT = 0, bi = 0;   // the rows of a block; those of the last one, and the one its last draft came from
    float* hw1 = nullptr;
    void feats(int p0, int T, int lo) {   // rows [p0 + lo, p0 + T) are new
        if (lo > 0 || p0 < flo || p0 > fend) flo = p0 + lo;
        fend = p0 + T, flo = std::max(flo, fend - 250);
    }
    void ds_feed(Card& K, int T, int p0) {
        const int r = p0 & 255;
        for (int j = 0; j < 3; ++j) mvq(K, K.dfc[j], K.df + (size_t) (j * 256 + r) * N, N, K.dy, N, T, 0, j > 0);
        k_rms<<<T, BN, 0, K.s>>>(K.dy, K.den, K.dx, eps);
        for (int j = 0; j < 3; ++j) {
            const Layer& L = K.L[(size_t) NM + j];
            mvq(K, K.dkv[j], K.dx, N, K.ay + QR, L.aw.rows, T);
            const AttSrc A{L.raw, nullptr, nullptr, nullptr, nullptr, Ring{0, 2 * WIN - 1}, Ring{0, 15}};
            k_att_prep41<<<T, BN, 0, K.s>>>(K.ay, L.aw.rows, L.qn, L.kn, L.freq, 0, p0, K.qr, A, eps);
        }
        K.mark("draft head: input");
    }
    void ds_block(Card& K, int T, int p0) {
        k_start<<<T, BN, 0, K.s>>>(memb, K.st, K.rs, eps, K.hw);
        K.read = -1;
        for (int il = NM; il < NL; ++il) {
            attention(K, il, T, p0);
            joined(K), join_window(K, T, false, 2 * il + 1);
            feed_forward(K, il, T);
            joined(K), join_window(K, T, true, il + 1 < NL ? 2 * il + 2 : OUT + 2);
        }
        read_streams(K, OUT + 2, T);
        head_rows(K, K.x, K.mlg, T);
    }
    void ds_pick(Card& K, int i) {   // row i's draft: hw1 holds what follows from the token before it
        CK(cudaMemcpyAsync(K.dw1, hw1, (size_t) K.dw2.cols * 4, cudaMemcpyHostToDevice, K.s));
        mvq(K, K.dw2, K.dw1, K.dw2.cols, K.mlg + (size_t) i * VH, VH, 1, 0, 1);
        k_argmax_p<<<1, 1024, 0, K.s>>>(K.mlg + (size_t) i * VH, vr(K.c), v0(K.c), K.mham);
        K.mark("output");
        flush(K.s);
        CK(cudaStreamSynchronize(K.s));
        if (K.prof) CK(cudaStreamSynchronize(K.cp)), K.pr.collect();
    }
    void ds_prev(int id) {
        const GTensor& w = g.t("dspark.markov_w1.weight");
        dequant(w.type, w.data + (size_t) id * w.row_bytes(), hw1, (int) w.ne[0]);
    }
    int mtp_rows(int cur, float* p) {
        const int end = (int) toks.size(), t0 = std::max({mtp_fed, flo, end - WIN});
        if (!mtp || !p || end == 0 || t0 > end || fend < end || end + TW >= ctx) return -1;
        const double t = now_s();
        if (t0 > mtp_fed || mtp_fed == 0) dlo = t0;
        dlo = std::max(dlo, end - 250);
        const int T = bT = std::max(1, std::min(block, TW));
        const GTensor& te = g.t("token_embd.weight");
        for (int i = 0; i < T; ++i) dequant(te.type, te.data + (size_t) (i ? dmask : cur) * te.row_bytes(), memb + (size_t) i * N, N);
        ds_prev(cur), bi = 0;
        new_tags(), lim = NL;
        auto go = [&](Card& K) {
            CK(cudaSetDevice(K.dev));
            K.kind = 0, K.mark("start");
            for (int a = t0, n; a < end; a += n) n = std::min({TW, end - a, 256 - (a & 255)}), ds_feed(K, n, a);
            ds_block(K, T, end), ds_pick(K, 0);
        };
        workers.run([&](int c) { go(cards[c]); });
        lim = NM, mtp_fed = end, pr_mtp += now_s() - t, ++n_mtp;
        return mtp_result(p);
    }
    int mtp_more(int d, int, float* p) {   // the draft behind draft d
        if (bi + 1 >= bT) return -1;
        ++bi, ds_prev(d);
        workers.run([&](int c) { CK(cudaSetDevice(cards[c].dev)), ds_pick(cards[c], bi); });
        return mtp_result(p);
    }
    void mtp_back(int n) {   // the conversation ends at n now
        mtp_fed = std::min(mtp_fed, n), dlo = std::min(dlo, mtp_fed), mrows = std::max(0, std::min(mrow0 + mrows, n) - mrow0);
    }
    void other_text(int n) { mtp_fed = mrows = 0, mrow0 = flo = fend = dlo = n; }   // the n tokens now read are not the ones its inputs are there for
#endif
    void mtp_both(const int* next, int T, int p0, int row, bool own, bool draft) {   // own: from its own streams (row of mst), else from the window's
        const double t0 = now_s();
        const GTensor& te = g.t("token_embd.weight");
        // (memb is read by a pass that may still run: every pass has its own row of it, and a pass with drafts waits for all before it)
        for (int t = 0; t < T; ++t) dequant(te.type, te.data + (size_t) next[t] * te.row_bytes(), memb + (size_t) t * N, N);
        new_tags(), lim = NL;
        auto go = [&](Card& K) { mtp_pass(K, (own ? K.mst : K.st) + (size_t) row * HC * N, T, p0, draft); if (!draft) CK(cudaStreamSynchronize(K.s)); };
        workers.run([&](int c) { go(cards[c]); });
        lim = NM, pr_mtp += now_s() - t0, n_mtp += draft;
    }
    // the positions it lacks, as far as their streams are there, the newest token after them being cur; p: also its draft for the token
    // after cur, with its probability (returns -1: none)
#ifndef DS41
    int mtp_rows(int cur, float* p) {
        const int end = (int) toks.size();
        int t0 = std::max({mtp_fed, mrow0, end - (WIN - 1)});
        if (!mtp || end == 0 || t0 >= end || end > mrow0 + mrows) { mtp_fed = end; return -1; }
        while (t0 < end) {
            const int T = std::min(TW, end - t0);
            int nx[TW];
            for (int i = 0; i < T; ++i) nx[i] = t0 + i + 1 < end ? toks[(size_t) t0 + i + 1] : cur;
            const bool last = t0 + T == end;
            mtp_both(nx, T, t0, t0 - mrow0, false, p && last);
            t0 += T, mtail = T - 1;
        }
        mtp_fed = end;
        return p ? mtp_result(p) : -1;
    }
#endif
    int mtail = 0;                   // the row of mst its last pass went on with
#ifndef DS41
    void mtp_back(int n) {   // the conversation ends at n now: the row of its last token was made with another one after it
        mtp_fed = std::min(mtp_fed, std::max(0, n - 1));
        mrows = std::max(0, std::min(mrow0 + mrows, n) - mrow0);
    }
    void other_text(int n) { mtp_fed = mrows = 0, mrow0 = n; }   // the n tokens now read are not the ones its inputs are there for
#endif
    int mtp_result(float* p) const {
        const float* w = cards[0].mham;
        for (int c = 1; c < NC; ++c) if (cards[c].mham[0] > w[0]) w = cards[c].mham;
        int id;
        std::memcpy(&id, w + 1, 4);
        float denom = 0.f;
        for (int c = 0; c < NC; ++c) denom += cards[c].mham[2] * std::exp(cards[c].mham[0] - w[0]);
        *p = 1.f / denom;
        return id;
    }
    // the draft after the draft d it gave for position pos + 1 (its rows for unread positions are written again later)
#ifndef DS41
    int mtp_more(int d, int pos, float* p) {
        if (pos + 1 >= ctx) return -1;
        mtp_both(&d, 1, pos, mtail, true, true);
        mtail = 0;
        return mtp_result(p);
    }
#endif
    void win(const int* ids, int T, int* next) {
        const Hold hold(*this);
        const int p0 = (int) toks.size();
        if (p0 + T > ctx) throw std::runtime_error("ds4: the context is full");
        if (drafting && !V41 && mtp_fed < p0) mtp_rows(ids[0], nullptr);   // the last window's streams go now
        embed(ids, T), eg_fetch(ids, T);
        new_tags(), ++nwin, last_row = T - 1;
        if (nwin % 4096 == 0) write_heat();
        if (trace)   // (before a window's picks: a line a token with layer -1 and the token's id)
            for (int t = 0; t < T; ++t) {
                int16_t r[1 + 2 * TK] = {-1, (int16_t) (ids[t] & 0x7fff), (int16_t) (ids[t] >> 15)};
                std::fwrite(r, 2, 1 + 2 * TK, trace);
            }
        const double t0 = now_s();
        workers.run([&](int c) { window(cards[c], T, p0); });
        pr_win += now_s() - t0;
#ifdef DS41
        feats(p0, T, 0);
#endif
        mrow0 = p0, mrows = T, mtp_fed = std::min(mtp_fed, p0);
        for (int t = 0; t < T; ++t) {
            const float* m = cards[0].ham + 2 * t;
            for (int c = 1; c < NC; ++c) if (cards[c].ham[2 * t] > m[0]) m = cards[c].ham + 2 * t;
            std::memcpy(next + t, m + 1, 4);
        }
        if (a.logits) {
            std::vector<float> h[NC];
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(cards[c].dev));
                h[c] = fetch(cards[c], cards[c].lg, (size_t) T * VH);
            }
            lrow.resize((size_t) T * V);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < NC; ++c) std::memcpy(lrow.data() + (size_t) t * V + (size_t) v0(c), h[c].data() + (size_t) t * VH, (size_t) vr(c) * 4);
            put("logits", lrow.data(), lrow.size() * 4);
        }
    }
};

}  // namespace ds4

#include "ds4_draft.cuh"
#include "ds4_serve.cuh"

// The CPU files' tables are made before main(), with AVX-512 code if they were compiled for it: on another processor the program would end there with SIGILL
__attribute__((constructor(101))) static void fits_the_processor() {
    if (!ds4::CPU_VNNI) return;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("bmi2")) return;
    static const char m[] = "ds4: this program was built for a processor with AVX-512 VNNI, and this one has none. Build it here (bash build.sh), or with VNNI=0\n";
    if (write(2, m, sizeof m - 1)) {}
    _exit(1);
}

int main(int argc, char** argv) {
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);   // a hardware queue a stream: a kernel that waits for the other card must not hold others back
    using namespace ds4;
    sigset_t sm;
    sigemptyset(&sm), sigaddset(&sm, SIGTERM), sigaddset(&sm, SIGINT), sigaddset(&sm, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &sm, nullptr);
    if (q4e::wants_serve(argc, argv)) {
        try {
            return serve_main(argc, argv);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what()), std::fflush(stdout);
            std::fprintf(stderr, "%s\n", e.what());
            quit_with(1);
        }
    }
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto v = [&]() -> const char* {
            if (i + 1 >= argc) std::fprintf(stderr, "ds4: %s needs a value\n", k.c_str()), std::exit(1);
            return argv[++i];
        };
        if (k == "--model") a.model = v();
        else if (k == "--tokens") a.tokens = v();
        else if (k == "--dump") a.dump = v(), a.logits = 1;
        else if (k == "--names") a.names = v();
        else if (k == "--ctx") a.ctx = std::atoi(v());
        else if (k == "--win") a.win = std::atoi(v());
        else if (k == "--chunk") a.chunk = std::atoi(v());
        else if (k == "--layers") a.layers = std::atoi(v());
        else if (k == "--slots") a.slots = std::atoi(v());
        else if (k == "--gen") a.gen = std::atoi(v());
        else if (k == "--runs") a.runs = v();
        else if (k == "--virtual") a.virt = true;
        else if (k == "--check") a.check = 1;
        else return std::fprintf(stderr, "ds4: unknown argument %s\n", k.c_str()), 1;
    }
    if (a.model.empty() || (a.tokens.empty() && a.runs.empty())) return std::fprintf(stderr, "ds4 --model V4.gguf --tokens tokens.bin [options]\n"), 1;
    g_threads = env_i("DS4_LOAD_THREADS", 8);
    try {
        // the runs, one model load for all of them: --runs, or the command line's own
        std::vector<std::map<std::string, std::string>> runs;
        std::stringstream rs(a.runs);
        for (std::string r; std::getline(rs, r, ';');) {
            std::stringstream kv(r);
            std::map<std::string, std::string> m;
            for (std::string x; kv >> x;) m[x.substr(0, x.find('='))] = x.find('=') == std::string::npos ? "1" : x.substr(x.find('=') + 1);
            if (!m.empty()) runs.push_back(m);
        }
        if (runs.empty()) runs.push_back({});
        for (auto& r : runs) {
            if (r.count("chunk")) a.chunk = std::max(a.chunk, std::atoi(r["chunk"].c_str()));
            if (r.count("dump")) a.logits = 1;
        }
        Engine& E = *new Engine(a);   // (never taken down: an error must end the program, not wait for threads)
        E.load();
        std::unique_ptr<CpuExperts> cpu;
        const float cpu_ms = E.cpu_ms, pcie_ms = E.pcie_ms, pf_share = E.pf_share;
        const int fill = E.fill_max, spec = E.spec_min, guess = E.guess, ahead = E.ahead;
        for (auto& r : runs) {
            auto str = [&](const char* k, const std::string& d) { return r.count(k) ? r[k] : d; };
            auto num = [&](const char* k, double d) { return r.count(k) ? std::atof(r[k].c_str()) : d; };
            const int chunk = std::min(E.a.chunk, (int) num("chunk", a.runs.empty() ? a.chunk : 0)), w = std::max(1, std::min((int) num("win", a.win), TW)), gen = (int) num("gen", a.gen);
            E.a.dump = str("dump", a.dump), E.a.logits = !E.a.dump.empty();
            E.dnames.clear();
            std::stringstream ss(str("names", a.names));
            for (std::string p; std::getline(ss, p, ',');) if (!p.empty() && E.a.logits) E.dnames.push_back(p);
            E.cpu_ms = (float) num("cpu_ms", cpu_ms), E.pcie_ms = (float) num("pcie_ms", pcie_ms), E.fill_max = std::min(8, (int) num("fill", fill)), E.spec_min = (int) num("spec", spec), E.pf_share = (float) num("share", pf_share), E.guess = (int) num("guess", guess), E.ahead = (int) num("ahead", ahead);
            const bool on = num("cpu", 1) != 0;
            if (on == !E.cpu) std::swap(E.cpu, cpu);
            if (E.cpu && r.count("threads")) E.cpu.reset(), E.cpu.reset(new CpuExperts(std::max(1, (int) num("threads", 8) - 1)));
            if (E.cpu) E.cpu->bits8 = (int) num("bits", env_i("DS4_CPU_BITS", 16)) == 8;
            if (E.cpu && r.count("spin")) E.cpu->spin_ms = (int) num("spin", 60);

            E.xwords = (int) num("xwords", env_i("DS4_XWORDS", 1));
            E.prune = (int) num("prune", 1), E.split_min = (int) num("split", env_i("DS4_PF_SPLIT", 1024));
            E.fetchers = (int) num("fetch", 16), E.cpub_ms = (float) num("cpub", 0.010);
            if (E.cpub && r.count("pthreads")) E.cpub->use((int) num("pthreads", 9));
#ifdef DS41
            E.eg_ahead = num("eg", env_i("DS4_EG_AHEAD", 1)) != 0;
#endif
            if (num("cold", 0) != 0) {
                E.forget_slots();
#ifdef DS41
                E.eg_forget();
#endif
            }
#ifdef DS41
            else if (num("egcold", 0) != 0) E.eg_forget();   // only the Engram rows: a text never seen before, with warm slots
#endif
            for (Card& K : E.cards) K.prof = num("prof", env_i("DS4_PROF", 0)) != 0;
            std::vector<int> ids;
            const std::string tok = str("tok", a.tokens);
            std::ifstream f(tok, std::ios::binary);
            for (int32_t t; f.read((char*) &t, 4);) ids.push_back(t);
            if (ids.empty()) throw std::runtime_error("ds4: no tokens in " + tok);
            if (num("n", 0) > 0) ids.resize(std::min(ids.size(), (size_t) num("n", 0)));
            if (!a.runs.empty()) {
                std::string l;
                for (auto& x : r) l += " " + x.first + "=" + x.second;
                std::fprintf(stderr, "ds4: ---- run%s\n", l.c_str());
            }
            E.toks.clear();   // a new conversation: nothing before position 0 is ever read
            if (num("at", 0) > 0) E.pretend((int) num("at", 0));
            E.mtp_fed = E.mrow0 = E.mrows = 0;
            const int nd = (int) num("mtp", 0), lk = (int) num("lookup", 0);
            E.drafting = E.mtp && nd > 0;
            int next[TW] = {};
            uint32_t w0 = E.nwin;
            double t0 = now_s();
            size_t p = 0;
            const size_t head = ids.size() - std::min(ids.size(), (size_t) num("tail", 0));   // tail=N: the last N tokens by windows
            std::unique_ptr<ReadPower::Hold> more(new ReadPower::Hold(chunk ? (int) head : 0));
            for (; chunk && p < head; p += std::min(head - p, (size_t) chunk)) {
                const int T = (int) std::min(head - p, (size_t) chunk);
                next[0] = E.run_chunk(ids.data() + p, T, (int) (head - p) - T);
            }
            for (; p < ids.size(); p += (size_t) w) {
                const int T = (int) std::min(ids.size() - p, (size_t) w);
                E.run(ids.data() + p, T, next);
                next[0] = next[T - 1];
            }
            more.reset();
            double dt = now_s() - t0;
            std::fprintf(stderr, "ds4: %zu tokens read in %.2f s (%.1f tok/s), next token %d; expert hits %ld, misses %ld (%ld on the CPU, %ld filled behind)\n", ids.size(),
                         dt, ids.size() / dt, next[0], E.cache.hits, E.cache.misses, E.cache.cpu, E.cache.fills);
            E.profile("reading", w0);
            if (gen > 0) {
                w0 = E.nwin, t0 = now_s();
                if (nd || lk) {
                    Drafts D(E, nd, lk);
                    D.gate = (float) num("gate", 0);
                    std::vector<int> cx(E.toks);
                    cx.push_back(next[0]);
                    for (int i = 0; i < gen;) {
                        std::vector<int> w = D.next(cx, std::min(TW - 1, gen - i - 1));
                        w.insert(w.begin(), cx.back());
                        E.win(w.data(), (int) w.size(), next);
                        size_t k = 0;
                        while (k + 1 < w.size() && w[k + 1] == next[k]) ++k;
                        E.toks.insert(E.toks.end(), w.begin(), w.begin() + (long) k + 1);
                        for (size_t j = 0; j <= k; ++j, ++i) std::printf("%d ", w[j]);
                        cx.insert(cx.end(), w.begin() + 1, w.begin() + (long) k + 1), cx.push_back(next[k]);
                    }
                    std::printf("\n");
                    dt = now_s() - t0;
                    D.print();
                } else
                for (int i = 0; i < gen; ++i) {
                    std::printf("%d%c", next[0], i + 1 < gen ? ' ' : '\n');
                    const int t = next[0];
                    E.run(&t, 1, next);
                }
                if (!nd && !lk) dt = now_s() - t0;
                std::fflush(stdout);
                std::fprintf(stderr, "ds4: %d tokens written, %.2f tok/s\n", gen, gen / dt);
                E.profile("writing", w0);
            }
        }
        quit_with(0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        quit_with(1);
    }
    return 0;
}
