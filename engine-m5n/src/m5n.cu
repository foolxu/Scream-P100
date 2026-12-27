// m5n.cu (18 Dec 2026): engine-m5n, our own engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B, MXFP4 experts) on two Tesla
// P100. Built on what q4e (Qwen4) and hy4 taught us: every layer runs on both cards (GDP heads 12 / 12, MQA q heads 8 / 8, every
// FFN's hidden width halved, latent_up's input halved, the output vocabulary halved), partial sums meet through page-locked
// mapped memory (card 0's + card 1's on both: the same bits), and the experts (48 GB, they do not fit) live as one half a card
// in page-locked RAM on the card's NUMA node and in that card's VRAM slots under one host LRU (both cards' copies take the same
// decisions from the same picks).
// Phase 1: one token at a time, correctness first (compare with llama.cpp: ref/ref_dump.cpp, tools/primerjaj.py).
//   m5n --model NANO.gguf --tokens tokens.bin [--gen N] [--dump DIR] [--ctx C] [--slots S]
#include "gguf_min.hpp"
#include "m5n_kern.cuh"
#include "q4e_serve.hpp"
#include "m5n_pf.cuh"
#include "m5n_pf3.cuh"
#include "m5n_win.cuh"
#include "m5n_wr3.cuh"
#include "m5n_kv.cuh"
#include "m5n_power.hpp"

#include <cublas_v2.h>

#include <cuda_profiler_api.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <memory>
#include <vector>

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "m5n: CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            std::exit(2);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace m5n {
using q4e::GgufMin;
using q4e::GTensor;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const char* env(const char* k) { return std::getenv(k); }
#ifndef M5N_ARCH
#define M5N_ARCH 60   // build.sh's ARCH: the cards the engine is built for
#endif
// M5N_PF_HALF: prompts read in FP16 (1) or FP32 (0, and unset). auto (run_server.sh): FP16 on sm_60 only, the other Pascal cards run it at 1/64
static int pf_half_env() {
    const char* v = env("M5N_PF_HALF");
    return !v ? 0 : !std::strcmp(v, "auto") ? (M5N_ARCH == 60) : atoi(v);
}
static int f2i(float f) { int i; std::memcpy(&i, &f, 4); return i; }
static float bf2f_host(uint16_t u) { const uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }

// ------------------------------------------------------------------ NUMA: card c's host thread on card c's node (from hy4)
static int card_node(int c) {
    char id[32] = {};
    if (cudaDeviceGetPCIBusId(id, sizeof id, c) != cudaSuccess) return -1;
    for (char* p = id; *p; ++p) *p = (char) std::tolower((unsigned char) *p);
    int node = -1;
    if (FILE* f = std::fopen((std::string("/sys/bus/pci/devices/") + id + "/numa_node").c_str(), "r")) {
        if (std::fscanf(f, "%d", &node) != 1) node = -1;
        std::fclose(f);
    }
    return node;
}
static void bind_node(int c) {
    if (env("M5N_NUMA_OFF")) return;
    const int n = card_node(c);
    if (n < 0) return;
    FILE* f = std::fopen(("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist").c_str(), "r");
    if (!f) return;
    char buf[256] = {};
    const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
    std::fclose(f);
    if (!ok) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (char* p = buf; *p && *p != '\n';) {
        const int a = (int) std::strtol(p, &p, 10);
        int b = a;
        if (*p == '-') b = (int) std::strtol(p + 1, &p, 10);
        for (int i = a; i <= b; ++i) CPU_SET(i, &set);
        if (*p == ',') ++p;
    }
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

// 20 Dec (evening): card 1's work on one thread that lives as long as the program, bound to its node once, instead of a new
// thread a token (creating it, reading sysfs and moving it to the node cost ~0.5 ms between two tokens: the cards waited). The
// caller drives card 0 (bound once). The worker spins ~20 ms for the next job, then sleeps. M5N_POOL=0: a new thread a call.
struct CardPool {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> state{0};   // 0 idle, 1 a job posted, 2 done
    const std::function<void(int)>* job = nullptr;
    bool quit = false, on = true, started = false;
    CardPool() { on = !(env("M5N_POOL") && atoi(env("M5N_POOL")) == 0); }
    void loop() {
        bind_node(1);
        for (;;) {
            for (int spins = 0; state.load(std::memory_order_acquire) != 1;) {
                if (++spins < 150000) {
                    __builtin_ia32_pause();
                    continue;
                }
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return state.load(std::memory_order_acquire) == 1 || quit; });
                if (quit) return;
            }
            (*job)(1);
            state.store(2, std::memory_order_release);
        }
    }
    // f(1) on the worker and f(0) here; back when both are done
    void both(const std::function<void(int)>& f) {
        static thread_local bool bound = false;   // this thread drives card 0 (bound to its node once)
        if (!bound) bind_node(0), bound = true;
        if (!on) {
            std::thread t1([&]() { bind_node(1); f(1); });
            f(0);
            t1.join();
            return;
        }
        if (!started) th = std::thread([this]() { loop(); }), started = true;
        {
            std::lock_guard<std::mutex> l(mu);
            job = &f;
            state.store(1, std::memory_order_release);
        }
        cv.notify_one();
        f(0);
        while (state.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
        state.store(0, std::memory_order_relaxed);
    }
    ~CardPool() {
        if (!started) return;
        {
            std::lock_guard<std::mutex> l(mu);
            quit = true;
        }
        cv.notify_one();
        th.join();
    }
};
static CardPool g_pool;

// M5N_DNCOL (22 Dec evening): the experts' DOWN by columns, in RAM and in VRAM; 0: by rows, as in the GGUF. The kernels kept from
// before (M5N_PF_GEMM=0/1, M5N_PF_ZERO=0, M5N_WEXP=0, ...) read rows only
static bool g_dnc = true;
static void rows_only(const char* what) {
    if (g_dnc) throw std::runtime_error(std::string("m5n: ") + what + " reads the experts by rows: set M5N_DNCOL=0");
}

// ------------------------------------------------------------------ weights
struct Mat16 {
    uint16_t* d = nullptr;   // BF16 rows, or (21 Dec) Q8_0 rows as q (int8) + s (f16 scales a 32 columns): k_mv3q's layout
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    int rows = 0, cols = 0;
    bool fine = false;   // Q8_0 with every scale below 2^-8 (k_hg3's one-instruction decoder)
};
enum Kind { K_GDP, K_MQA };
struct Block {
    Kind kind = K_GDP;
    bool dense = false, moe = false;
    int mi = -1;   // the MoE layer's number (0..27)
    float *hca_r = nullptr, *hca_m = nullptr, *hca_w = nullptr, *attn_norm = nullptr;
    float *hcf_r = nullptr, *hcf_m = nullptr, *hcf_w = nullptr, *ffn_norm = nullptr;
    float *hcm_r = nullptr, *pre_norm = nullptr;
    // GDP
    Mat16 gw, gwo;
    float *conv_w = nullptr, *dtb = nullptr, *A = nullptr, *snorm = nullptr, *conv_st = nullptr, *S = nullptr;
    // MQA + the indexer
    Mat16 aw, iqb, awo;
    float *iproj = nullptr, *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
    __half *K = nullptr, *V = nullptr, *Ki = nullptr;
    // M5N_KVRAM: the rows in RAM (page-locked, one copy for both cards) as the card sees them, K / V a ring cache of them (m5n_kv.cuh)
    __half *dK = nullptr, *dV = nullptr;
    int *tab = nullptr, *own = nullptr;
    RowSt* rst = nullptr;
    // the dense FFN
    Mat16 fu, fd;
    // MoE
    float *router = nullptr, *rbias = nullptr, *rnorm = nullptr;
    Mat16 router16;   // the router as BF16 when every F32 value is a BF16 (the same values; k_mv_bf16x4 keeps k_mv_f32's order)
    Mat16 ldown, lup, su, sd;
};

constexpr int KV_MIN_SLOTS = 1024;   // M5N_KVGROW: fewer expert slots than this beside a full context: refused at load (a read borrows some of them for its buffers)
struct Lru {   // from hy4: the slots of one card, the same decisions on both cards
    std::unordered_map<int, int> slot_of;
    std::vector<int> owner;
    std::list<int> lru;
    std::vector<std::list<int>::iterator> it;
    size_t hits = 0, misses = 0;
    // M5N_PREFETCH: the slots copied in ahead for the next MoE layer (not yet used), and how many were copied / then used
    std::vector<int> pend, pend_list;
    size_t pf_copies = 0, pf_used = 0;
    void init(int slots) {
        owner.assign(slots, -1);
        pend.assign(slots, -1);
        pend_list.clear();
        it.resize(slots);
        for (int s = 0; s < slots; ++s) it[s] = lru.insert(lru.end(), s);
    }
};

struct Pf {   // phase 3 (19 Dec): a chunk's buffers on one card (M5N_CHUNK tokens; 0: no chunked read)
    int TC = 0, nstg = 32, nq = std::getenv("M5N_NQ") ? std::max(8, atoi(std::getenv("M5N_NQ"))) : 112;
    int ictx = 0;                // the length of a row of isc (positions)
    int TCm = 0;                 // the biggest chunk (TC: the one the buffers are laid out for now)
    bool pool = false;           // 22 Dec (M5N_PF_POOL): the big buffers lie in the last `held` expert slots, only while a prompt is read
    int held = 0;
    cublasHandle_t cb = nullptr;
    float *emb = nullptr, *st, *xa, *xr, *xf, *mix, *gy, *gc, *go, *gn, *eh, *ay, *ao, *part, *recv[2], *rl, *wsel, *lat, *latp, *latn, *lrecv[2], *sh,
        *ey, *w32, *iq, *iw, *isc;
    size_t w32_n = 0;            // w32's floats
    int *sel, *list;
    uint8_t *d_keep = nullptr, *h_keep = nullptr;   // 21 Dec: lossy reading (M5N_READ_TOPK / M5N_READ_RES): the picks kept
    unsigned* tkc = nullptr;   // k_topk_list_T2's candidate rows (nq x 2 x TKC)
    uint8_t* stg = nullptr;   // 2 x nstg expert halves (staging for the halves not in VRAM slots)
    const uint8_t** d_base = nullptr;
    int *d_ofs = nullptr, *d_rows = nullptr;
    int *h_sel = nullptr, *h_ofs = nullptr, *h_rows = nullptr;   // page-locked
    const uint8_t** h_base = nullptr;
    PfTile *d_tup = nullptr, *d_tdn = nullptr, *h_tup = nullptr, *h_tdn = nullptr;   // the experts' tiles (8 / 4 picks)
    cudaEvent_t ev_x[2]{}, ev_sel{}, ev_cp[2]{}, ev_use[2]{}, ev_l{};
    cudaEvent_t ev_rf{}, ev_rh{}, ev_rx{};   // M5N_RSPLIT: this card's picks and latents free again, its half computed, its half copied over
    cudaStream_t cps{};          // 21 Dec: the sliced exchange's peer copies (gemm_xchg)
    cudaEvent_t ev_s[8]{};       // a GEMM slice done
    cudaEvent_t ev_cd{};         // this card's copies on cps done (part_free)
    unsigned xk = 0;          // the chunk exchanges so far (the receive buffer: xk % 2)
};

struct Win {   // phase 4 (19 Dec): a verify window's rows on one card (up to TWMAX tokens)
    bool on = false;
    float *st, *xa, *xr, *xf, *gy, *gc, *go, *gn, *ay, *ao, *part, *rl, *wsel, *lat, *latn, *sh, *eh, *ey, *logits, *am;
    int* sel;
    int* hsel = nullptr;   // page-locked: the window's picks [t][TK]
    int *mslot = nullptr, *mmiss = nullptr;   // M5N_WMIR: each pick's slot, or a miss
    std::vector<float*> ssave, csave;   // per block (GDP ones): S and the conv state after each window position
    // the experts' tables, packed: base pointers, ofs, rows, up tiles, down tiles (host page-locked -> device in one copy)
    uint8_t* h_pack = nullptr;
    uint8_t* d_pack = nullptr;
};

struct Mtp {   // the MTP head (blk.40) on one card (phase 4): MQA (its own K/V) + MoE (experts at mi = nmoe), no HC streams
    bool on = false;
    Block b;
    Mat16 eh;                                   // eh_proj [3072][6144]
    float *enorm = nullptr, *hnorm = nullptr, *shnorm = nullptr;
    float *me, *mx, *mcur, *mrt, *mres, *mcur2, *mfin, *mlog, *mam;   // a window's rows (TWMAX)
};

struct Card {
    int c = 0;
    Pf pf;
    Win win;
    Mtp mtp;
    cudaStream_t st{}, cst{}, xst{}, cst2{}, lst{};   // xst: M5N_OVL's router and routed experts; cst2: k_cache_copy; lst: M5N_LDPAR's latent down
    cudaEvent_t evsel{}, evcp{}, evx{}, evexp{}, evpred{}, evhr{}, evpick{}, evcopy{}, evld{}, evj{}, evl2{};
    std::vector<Block> B;
    float *out_norm = nullptr, *head_r = nullptr;
    Mat16 out;
    // activations
    float *streams, *xa, *xr, *xf, *gy, *gc, *go, *gn, *ay, *ao, *ik, *sc, *iqx, *iq, *iw, *iscore, *part, *full, *rl, *lat, *latp, *latf, *latn, *h, *ey, *wsel, *sh,
        *logits, *am, *amp, *pmax;
    TopkSt* tk = nullptr;   // topk2's radix select state
    int* sel;
    uint8_t* iflag;
    int *ilist = nullptr, *lcnt = nullptr;   // 21 Dec: the flags as a list of ITOP positions (k_flag_list) and its segment counts
    float* asum = nullptr;                   // k_attn_el's sums a head
    size_t iscore_n = 0;                     // iscore's floats: the scores of a window's queries (attn_search)
    SampSt* samp = nullptr;                  // k_samp's threshold and counts, the scores from it on
    uint2* scand = nullptr;
    int* hsel;   // mapped host
    // M5N_PREFETCH (20 Dec): the next MoE block's router on this block's streams, its picks (hsel2, mapped) copied in ahead
    float *xr2 = nullptr, *rl2 = nullptr, *wsel2 = nullptr;
    int *sel2 = nullptr, *hsel2 = nullptr;
    unsigned* cnt;
    uint8_t* pool = nullptr;
    int slots = 0;
    Lru lru;
    // M5N_KVGROW (23 Dec night): the K/V rows (and the indexer's keys) of the whole context have their addresses in the pool's first slots; a
    // slot under rows in use (positions below kv_cap) is off: not in the Lru. kv_top: past the last one that is off
    std::vector<char> off;
    int kv_cap = 0, kv_top = 0;
    // M5N_KVRAM: the conversation is longer than the ring, its K/V rows are in RAM; a list's slots and the rows to fetch; kr: a read's buffer with
    // the whole rows of one attention block (il), or, for a short next turn, the ring (rd); st: its copies
    bool kv_ram = false;
    int *islot = nullptr;
    int2* imiss = nullptr;
    struct KvRead {
        __half *K = nullptr, *V = nullptr;
        int il = -1, p0 = 0, end = 0;
        bool ring = false, wait = false;
        cudaStream_t st{};
        cudaEvent_t ld{}, done{};
    } kr;
    // M5N_IDXS: this card's best of its half of the positions, the other card's (its inbox) and where mine go
    unsigned long long *lmine = nullptr, *lsend = nullptr, *lrecv = nullptr;
    unsigned lseq = 0;
    uint8_t* hexp = nullptr;   // page-locked [moe layer][expert] halves
    // M5N_DEVCACHE (20 Dec): the cache decided on the card (DCache), hexp as the kernels see it, a stream for k_cache_copy; dev_live: the
    // card's state is the newer one, host_dirty: the host's Lru is
    bool rk_last = false;      // M5N_RKEEP: experts_pf runs a block's last chunk of the group
    std::vector<int> rk;       // a slot's place among its block's halves after this group (-1: not ranked)
    bool dn_pending = false;   // DOWN copies under way on cst that no stream waits for (M5N_DN_DIRECT)
    uint8_t* hexp_d = nullptr;
    DCache dc{};
    bool dev_live = false, host_dirty = true;
    // M5N_MIRROR (21 Dec night): every expert's slot in mapped memory (tab, as the kernels see it tab_d: [moe layer][expert], -1 not in
    // VRAM), written by the host's Lru; this layer's picks' slots on the card (k_router3); mir_dirty: the Lru changed elsewhere
    volatile int* tab = nullptr;
    int *tab_d = nullptr, *mslot = nullptr, *mmiss = nullptr;
    bool mir_dirty = true;
    cudaEvent_t evcu{};
    // M5N_GRAPHS (20 Dec): the one-token path as graphs of the parts between the host's decisions (gsegs in order; after each one: 1
    // the attention of block il, 2 the host's experts of block il, 0 the end); gcap while they are captured, xfork: xst forked in
    // the part being captured
    struct GSeg {
        cudaGraphExec_t ex;
        int type, il;
    };
    std::vector<GSeg> gsegs;
    bool gcap = false, xfork = false, gready = false;
    std::vector<GSeg> wsegs[TWMAX + 1];   // 21 Dec night (M5N_WGRAPH): the verify window of T tokens as graphs, the same way
    size_t vram = 0;
    Xch X8{};                  // phase 2: the exchange in 8-byte words (P2P or mapped host memory)
    std::vector<float*> snapbuf;   // serving: snapshots of the recurrent states (every GDP block's S, then its conv state)
};

struct Shared {   // page-locked mapped: the exchange slots and counters
    float* slot[NC];
    volatile unsigned* flag[NC];
};

static float h2f_host(uint16_t h);
struct Model {
    GgufMin g;
    int nb = 0, nmoe = 0;
    float eps_rms = 1e-5f, eps_ln = 1e-6f, wscale = 3.16f;
    int ctx = 8192;
    bool kvgrow = false;   // M5N_KVGROW: the K/V rows in the expert slots, as many as the conversation needs (Engine::kv_set)
    bool kvram = false;    // M5N_KVRAM: past `ram_on` positions (M5N_KVRAM_ON) the K/V rows live in RAM (hK, hV a block)
    int ram_on = 131072, ring = 32768;   // ring (M5N_KVRING): the cached rows then
    std::vector<__half*> hK, hV;
    Card cards[NC];
    Shared X{};
    const uint16_t* emb = nullptr;   // token_embd in the mapping
    const uint8_t* emb8 = nullptr;   // 21 Dec: the re-upload's Q8_0 token table (rows of N / 32 blocks of 34 bytes), widened exactly
    void emb_f32(int tok, float* d) const {
        if (emb8) {
            const uint8_t* r = emb8 + (size_t) tok * (N / 32) * 34;
            for (int b = 0; b < N / 32; ++b) {
                uint16_t h;
                std::memcpy(&h, r + b * 34, 2);
                const float s = h2f_host(h);
                for (int j = 0; j < 32; ++j) d[b * 32 + j] = s * (float) (int8_t) r[b * 34 + 2 + j];
            }
            return;
        }
        const uint16_t* r = emb + (size_t) tok * N;
        for (int i = 0; i < N; ++i) d[i] = bf2f_host(r[i]);
    }
    std::vector<int> moe_blocks;
    int mtp_rows = 0;  // the head's K/V rows
    int mtp_il = -1;   // the MTP head's block (blk.40) when the GGUF has one and M5N_MTP is not 0; its experts at mi = nmoe
    explicit Model(const std::string& p) : g(p) {}
};

// #74 / #76: ggml-org's re-upload of the model (18-19 Dec, 53.4 GB) keeps the dense weights in Q8_0 instead of BF16 and a few
// small F32 matrices (hc_*_mix, indexer.proj) in BF16; the MTP layer moved to its own mtp-*.gguf. Since 21 Dec its Q8_0 matrices
// stay Q8_0 on the cards (upmat, k_mv3q: the weights exact, about half the bytes); F32 ones are widened exactly; M5N_Q8=0 rounds
// the Q8_0 weights to the nearest BF16 (ties to even) for the BF16 kernels instead. The upload of 18 Dec 00:30 (revision 5b23cec,
// 59.9 GB) has BF16 dense weights and runs the BF16 kernels as before.
static float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {   // subnormal: m * 2^-24
            float f = (float) m * 5.9604644775390625e-8f;
            std::memcpy(&u, &f, 4);
            u |= s;
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// one element of a Q8_0 row (blocks of 32: an f16 scale, 32 int8)
static inline float q8_0_at(const uint8_t* row, int64_t j) {
    const uint8_t* blk = row + (j >> 5) * 34;
    uint16_t d;
    std::memcpy(&d, blk, 2);
    return h2f_host(d) * (float) (int8_t) blk[2 + (j & 31)];
}
// host staging: rows [r0, r0 + nr) and columns [c0, c0 + nc) of a BF16 matrix (ne0 = columns); Q8_0 rounded to BF16
static std::vector<uint16_t> bf16_rows_cols(const GTensor& t, int64_t r0, int64_t nr, int64_t c0, int64_t nc) {
    const int64_t cols = t.ne[0];
    std::vector<uint16_t> out((size_t) nr * nc);
    if (t.type == q4e::G_BF16) {
        const uint16_t* src = (const uint16_t*) t.data;
        for (int64_t r = 0; r < nr; ++r) std::memcpy(out.data() + r * nc, src + (r0 + r) * cols + c0, nc * 2);
    } else if (t.type == q4e::G_Q8_0) {
        if (cols % 32) throw std::runtime_error(t.name + ": a Q8_0 row of " + std::to_string(cols) + " values");
        const size_t rb = t.row_bytes();
        for (int64_t r = 0; r < nr; ++r) {
            const uint8_t* row = t.data + (size_t) (r0 + r) * rb;
            for (int64_t j = 0; j < nc; ++j) out[(size_t) r * nc + j] = f2bf_rne(q8_0_at(row, c0 + j));
        }
    } else
        throw std::runtime_error(t.name + " is neither BF16 nor Q8_0");
    return out;
}
// a whole tensor in F32: F32 as is, BF16 / F16 / Q8_0 exactly
static std::vector<float> f32_of(const GTensor& t) {
    size_t n = 1;
    for (int i = 0; i < 4; ++i) n *= (size_t) t.ne[i];
    std::vector<float> v(n);
    if (t.type == q4e::G_F32) std::memcpy(v.data(), t.data, n * 4);
    else if (t.type == q4e::G_BF16) {
        const uint16_t* s = (const uint16_t*) t.data;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) s[i] << 16;
            std::memcpy(&v[i], &u, 4);
        }
    } else if (t.type == q4e::G_F16) {
        const uint16_t* s = (const uint16_t*) t.data;
        for (size_t i = 0; i < n; ++i) v[i] = h2f_host(s[i]);
    } else if (t.type == q4e::G_Q8_0) {
        const int64_t cols = t.ne[0];
        if (cols % 32) throw std::runtime_error(t.name + ": a Q8_0 row of " + std::to_string(cols) + " values");
        const size_t rb = t.row_bytes(), rows = n / (size_t) cols;
        for (size_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < cols; ++j) v[r * cols + j] = q8_0_at(t.data + r * rb, j);
    } else
        throw std::runtime_error(t.name + " is not F32, BF16, F16 or Q8_0");
    return v;
}
static void* dalloc(Card& K, size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n));
    K.vram += n;
    return p;
}
static Mat16 up16(Card& K, const std::vector<uint16_t>& h, int rows, int cols) {
    Mat16 m;
    m.rows = rows;
    m.cols = cols;
    m.d = (uint16_t*) dalloc(K, h.size() * 2);
    CK(cudaMemcpy(m.d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    return m;
}
// 21 Dec: a dense matrix stacked by rows from parts of GGUF tensors (rows [r0, r0 + nr), columns [c0, c0 + nc) of each). All parts
// Q8_0 (the re-upload): kept Q8_0 on the card as stored (q + s, k_mv3q's layout; ~half the bytes of BF16, the weights exact);
// otherwise BF16 (the 5b23cec upload as is; M5N_Q8=0: Q8_0 rounded to BF16, #76's first way)
struct Part {
    const GTensor* t;
    int64_t r0, nr, c0, nc;
};
static bool g_q8 = true;
static Mat16 upmat(Card& K, const std::vector<Part>& ps) {
    bool q8 = g_q8;
    int64_t rows = 0;
    const int64_t cols = ps[0].nc;
    for (const Part& p : ps) {
        if (p.nc != cols) throw std::runtime_error(p.t->name + ": parts of different widths");
        q8 = q8 && p.t->type == q4e::G_Q8_0 && p.c0 % 32 == 0 && p.nc % 32 == 0;
        rows += p.nr;
    }
    if (!q8) {
        std::vector<uint16_t> m;
        m.reserve((size_t) rows * cols);
        for (const Part& p : ps) {
            const auto v = bf16_rows_cols(*p.t, p.r0, p.nr, p.c0, p.nc);
            m.insert(m.end(), v.begin(), v.end());
        }
        return up16(K, m, (int) rows, (int) cols);
    }
    const int64_t nb = cols / 32;
    std::vector<int8_t> q((size_t) rows * cols);
    std::vector<uint16_t> s((size_t) rows * nb);
    size_t r = 0;
    for (const Part& p : ps) {
        const size_t rb = p.t->row_bytes();
        for (int64_t i = 0; i < p.nr; ++i, ++r) {
            const uint8_t* row = p.t->data + (size_t) (p.r0 + i) * rb + (size_t) (p.c0 / 32) * 34;
            for (int64_t b = 0; b < nb; ++b) {
                std::memcpy(&s[r * nb + b], row + b * 34, 2);
                std::memcpy(&q[r * cols + b * 32], row + b * 34 + 2, 32);
            }
        }
    }
    Mat16 m;
    m.rows = (int) rows;
    m.cols = (int) cols;
    m.fine = true;
    for (const uint16_t v : s) m.fine = m.fine && (v & 0x7fffu) < 0x1C00u;
    m.q = (int8_t*) dalloc(K, q.size());
    m.s = (uint16_t*) dalloc(K, s.size() * 2);
    CK(cudaMemcpy(m.q, q.data(), q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.s, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    return m;
}
static Mat16 upmat(Card& K, const GTensor& t, int64_t r0, int64_t nr, int64_t c0, int64_t nc) { return upmat(K, {Part{&t, r0, nr, c0, nc}}); }
static float* upf(Card& K, const float* h, size_t n) {
    float* d = (float*) dalloc(K, n * 4);
    CK(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice));
    return d;
}
static float* upf(Card& K, const GTensor& t) {
    size_t n = 1;
    for (int i = 0; i < 4; ++i) n *= (size_t) t.ne[i];
    if (t.type == q4e::G_F32) return upf(K, (const float*) t.data, n);
    const std::vector<float> v = f32_of(t);   // the re-upload's BF16 hc_*_mix / indexer.proj: the same values in F32
    return upf(K, v.data(), n);
}
static float* zeros(Card& K, size_t n) {
    float* d = (float*) dalloc(K, n * 4);
    CK(cudaMemset(d, 0, n * 4));
    return d;
}

static std::string bn(int il, const char* s) { return "blk." + std::to_string(il) + "." + s; }

// card c's dense weights
static void load_card(Model& M, int c) {
    Card& K = M.cards[c];
    GgufMin& g = M.g;
    const auto kv = g.ia("nemochonk.attention.head_count_kv");
    const auto ffl = g.ia("nemochonk.feed_forward_length");
    const auto efl = g.ia("nemochonk.expert_feed_forward_length");
    K.B.resize(M.nb);
    for (int il = 0; il < M.nb; ++il) {
        Block& b = K.B[il];
        b.kind = kv[il] > 0 ? K_MQA : K_GDP;
        b.dense = ffl[il] > 0;
        b.moe = efl[il] > 0;
        b.hca_r = upf(K, g.t(bn(il, "hc_attn_read.weight")));
        b.hca_m = upf(K, g.t(bn(il, "hc_attn_mix.weight")));
        b.hca_w = upf(K, g.t(bn(il, "hc_attn_write.weight")));
        b.attn_norm = upf(K, g.t(bn(il, "attn_norm.weight")));
        if (b.kind == K_GDP) {
            const GTensor &wq = g.t(bn(il, "attn_q.weight")), &wk = g.t(bn(il, "attn_k.weight")), &wv = g.t(bn(il, "attn_v.weight")),
                          &wz = g.t(bn(il, "attn_gate.weight")), &wb = g.t(bn(il, "ssm_beta.weight")), &wa = g.t(bn(il, "ssm_alpha.weight"));
            std::vector<Part> m;
            auto add = [&](const GTensor& t, int64_t r0, int64_t nr) { m.push_back(Part{&t, r0, nr, 0, N}); };
            add(wq, (int64_t) GHC * c * GK, GQ_C);                                        // q: heads [12c, 12c + 12)
            for (int s = 0; s < GR; ++s) add(wk, ((int64_t) s * GH + GHC * c) * GK, GHC * GK);   // k: [step][head][128]
            for (int s = 0; s < GR; ++s) add(wv, ((int64_t) s * GH + GHC * c) * GV, GHC * GV);   // v: [step][head][64]
            add(wz, (int64_t) GHC * c * GV, GZ_C);                                        // z
            for (int s = 0; s < GR; ++s) add(wb, (int64_t) s * GH + GHC * c, GHC);          // beta: [step][head]
            add(wa, (int64_t) GHC * c, GHC);                                              // alpha
            b.gw = upmat(K, m);
            if (b.gw.rows != GROWS_C) throw std::runtime_error("m5n: GDP rows");
            // conv weights in the same channel order: q, k, v of the full model's channels
            const GTensor& cw = g.t(bn(il, "ssm_conv1d.weight"));
            const float* cwd = (const float*) cw.data;
            std::vector<float> cv;
            cv.reserve((size_t) GCH_C * 4);
            auto addc = [&](int64_t ch0, int64_t n) { cv.insert(cv.end(), cwd + ch0 * 4, cwd + (ch0 + n) * 4); };
            addc((int64_t) GHC * c * GK, GQ_C);
            for (int s = 0; s < GR; ++s) addc((int64_t) GH * GK + ((int64_t) s * GH + GHC * c) * GK, GHC * GK);
            for (int s = 0; s < GR; ++s) addc((int64_t) GH * GK + (int64_t) GR * GH * GK + ((int64_t) s * GH + GHC * c) * GV, GHC * GV);
            b.conv_w = upf(K, cv.data(), cv.size());
            const float* dt = (const float*) g.t(bn(il, "ssm_dt.bias")).data;
            const float* A = (const float*) g.t(bn(il, "ssm_a.weight")).data;
            const float* sn = (const float*) g.t(bn(il, "ssm_norm.weight")).data;
            b.dtb = upf(K, dt + GHC * c, GHC);
            b.A = upf(K, A + GHC * c, GHC);
            b.snorm = upf(K, sn + GZ_C * c, GZ_C);
            b.gwo = upmat(K, g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) GZ_C * c, GZ_C);
            b.conv_st = zeros(K, (size_t) GCH_C * 3);
            b.S = zeros(K, (size_t) GHC * GV * GK);
        } else {
            std::vector<Part> m;
            auto add = [&](const GTensor& t, int64_t r0, int64_t nr) { m.push_back(Part{&t, r0, nr, 0, N}); };
            add(g.t(bn(il, "attn_q.weight")), (int64_t) QHC * c * HD, QHC * HD);
            add(g.t(bn(il, "attn_k.weight")), 0, HD);
            add(g.t(bn(il, "attn_v.weight")), 0, HD);
            add(g.t(bn(il, "indexer.attn_k.weight")), 0, ID);
            b.aw = upmat(K, m);
            b.iqb = upmat(K, g.t(bn(il, "indexer.attn_q_b.weight")), 0, IH * ID, 0, N);
            b.iproj = upf(K, g.t(bn(il, "indexer.proj.weight")));
            b.iqn_w = upf(K, g.t(bn(il, "indexer.q_norm.weight")));
            b.iqn_b = upf(K, g.t(bn(il, "indexer.q_norm.bias")));
            b.ikn_w = upf(K, g.t(bn(il, "indexer.k_norm.weight")));
            b.ikn_b = upf(K, g.t(bn(il, "indexer.k_norm.bias")));
            b.awo = upmat(K, g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) QHC * HD * c, QHC * HD);
            if (!M.kvgrow) {   // (else in the expert slots: kv_place)
                b.K = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
                b.V = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
                b.Ki = (__half*) dalloc(K, (size_t) M.ctx * ID * 2);
            }
        }
        if (b.dense || b.moe) {
            b.hcf_r = upf(K, g.t(bn(il, "hc_ffn_read.weight")));
            b.hcf_m = upf(K, g.t(bn(il, "hc_ffn_mix.weight")));
            b.hcf_w = upf(K, g.t(bn(il, "hc_ffn_write.weight")));
            b.ffn_norm = upf(K, g.t(bn(il, "ffn_norm.weight")));
        }
        if (b.dense) {
            b.fu = upmat(K, g.t(bn(il, "ffn_up.weight")), (int64_t) FDC * c, FDC, 0, N);
            b.fd = upmat(K, g.t(bn(il, "ffn_down.weight")), 0, N, (int64_t) FDC * c, FDC);
        }
        if (b.moe) {
            b.hcm_r = upf(K, g.t(bn(il, "hc_moe_read.weight")));
            b.pre_norm = upf(K, g.t(bn(il, "ffn_pre_exp_norm.weight")));
            {
                const GTensor& rt = g.t(bn(il, "ffn_gate_inp.weight"));
                const std::vector<float> rf = f32_of(rt);   // F32 in both uploads (any other type widened exactly)
                const uint32_t* rv = (const uint32_t*) rf.data();
                const size_t rn = (size_t) rt.ne[0] * rt.ne[1];
                bool exact = !env("M5N_ROUTER_F32");
                for (size_t i = 0; exact && i < rn; ++i) exact = (rv[i] & 0xffffu) == 0;
                if (exact) {
                    std::vector<uint16_t> r16(rn);
                    for (size_t i = 0; i < rn; ++i) r16[i] = (uint16_t) (rv[i] >> 16);
                    b.router16 = up16(K, r16, (int) rt.ne[1], (int) rt.ne[0]);
                } else
                    b.router = upf(K, rf.data(), rn);
                if (c == 0 && il == M.moe_blocks[0])
                    std::fprintf(stderr, "m5n: the router %s\n", exact ? "as BF16 (every value is a BF16)" : "in F32");
            }
            b.rbias = upf(K, g.t(bn(il, "exp_probs_b.bias")));
            b.rnorm = upf(K, g.t(bn(il, "ffn_routed_norm.weight")));
            b.ldown = upmat(K, g.t(bn(il, "ffn_latent_down.weight")), 0, LAT, 0, N);
            b.lup = upmat(K, g.t(bn(il, "ffn_latent_up.weight")), 0, N, (int64_t) LATC * c, LATC);
            b.su = upmat(K, g.t(bn(il, "ffn_up_shexp.weight")), (int64_t) FSC * c, FSC, 0, N);
            b.sd = upmat(K, g.t(bn(il, "ffn_down_shexp.weight")), 0, N, (int64_t) FSC * c, FSC);
        }
    }
    K.out_norm = upf(K, g.t("output_norm.weight"));
    K.head_r = upf(K, g.t("hc_head_read.weight"));
    K.out = upmat(K, g.t("output.weight"), (int64_t) VH * c, VH, 0, N);
    // activations
    auto f = [&](size_t n) { return zeros(K, n); };
    K.streams = f(HCS * N); K.xa = f(N); K.xr = f(N); K.xf = f(N);
    K.gy = f(GROWS_C); K.gc = f(GCH_C); K.go = f(GZ_C); K.gn = f(GZ_C);
    K.ay = f(AROWS_C); K.ao = f(QHC * HD); K.ik = f(ID); K.sc = f((size_t) QHC * M.ctx); K.pmax = f((size_t) QHC * std::max(M.ctx / AKB + 1, ITOP / AKL)); K.tk = (TopkSt*) f((sizeof(TopkSt) + 3) / 4);
    K.iqx = f(TWMAX * N); K.iq = f(TWMAX * IH * ID); K.iw = f(TWMAX * IH); K.iscore_n = 2 * ((size_t) M.ctx + 1024); K.iscore = f(K.iscore_n); K.iflag = (uint8_t*) dalloc(K, M.ctx);
    K.ilist = (int*) dalloc(K, (size_t) TWMAX * ITOP * 4), K.lcnt = (int*) dalloc(K, 128 * 8), K.asum = (float*) dalloc(K, QHC * 4);
    K.samp = (SampSt*) dalloc(K, sizeof(SampSt)), K.scand = (uint2*) dalloc(K, (size_t) SCAP * 8);
    K.part = f(N); K.full = f(N); K.rl = f(NE); K.lat = f(LAT); K.latp = f(LAT); K.latf = f(LAT); K.latn = f(LAT);
    K.h = f((size_t) TK * FEC); K.ey = f((size_t) TK * LAT); K.wsel = f(TK); K.sh = f(FDC); K.logits = f(VH); K.am = f(2); K.amp = f(2 * AMB);
    K.sel = (int*) dalloc(K, TK * 4);
    K.cnt = (unsigned*) dalloc(K, 64);
    CK(cudaMemset(K.cnt, 0, 64));
    CK(cudaHostAlloc((void**) &K.hsel, 64, cudaHostAllocMapped | cudaHostAllocPortable));
    K.xr2 = f(N); K.rl2 = f(NE); K.wsel2 = f(TK); K.sel2 = (int*) dalloc(K, TK * 4);
    CK(cudaHostAlloc((void**) &K.hsel2, 64, cudaHostAllocMapped | cudaHostAllocPortable));
}

// the MTP head on card c (blk.<mtp_il>): its MQA split as the trunk's (q heads 8 / 8, K / V / indexer whole), its MoE as the
// trunk's (shared expert and experts by halves, latent_up by input), eh_proj whole on both cards
static void load_mtp(Model& M, int c) {
    Card& K = M.cards[c];
    GgufMin& g = M.g;
    Mtp& T = K.mtp;
    Block& b = T.b;
    const int il = M.mtp_il;
    b.kind = K_MQA, b.moe = true, b.dense = false, b.mi = M.nmoe;
    b.attn_norm = upf(K, g.t(bn(il, "attn_norm.weight")));
    std::vector<Part> m;
    auto add = [&](const GTensor& t, int64_t r0, int64_t nr) { m.push_back(Part{&t, r0, nr, 0, N}); };
    add(g.t(bn(il, "attn_q.weight")), (int64_t) QHC * c * HD, QHC * HD);
    add(g.t(bn(il, "attn_k.weight")), 0, HD);
    add(g.t(bn(il, "attn_v.weight")), 0, HD);
    add(g.t(bn(il, "indexer.attn_k.weight")), 0, ID);
    b.aw = upmat(K, m);
    b.iqb = upmat(K, g.t(bn(il, "indexer.attn_q_b.weight")), 0, IH * ID, 0, N);
    b.iproj = upf(K, g.t(bn(il, "indexer.proj.weight")));
    b.iqn_w = upf(K, g.t(bn(il, "indexer.q_norm.weight")));
    b.iqn_b = upf(K, g.t(bn(il, "indexer.q_norm.bias")));
    b.ikn_w = upf(K, g.t(bn(il, "indexer.k_norm.weight")));
    b.ikn_b = upf(K, g.t(bn(il, "indexer.k_norm.bias")));
    b.awo = upmat(K, g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) QHC * HD * c, QHC * HD);
    // the head's K/V rows: the last M5N_MTP_ROWS positions it read, not the whole context (22 Dec: attention here has no position
    // encoding, so a row's place does not matter; drafts are verified, so a shorter memory can only cost accepted drafts)
    M.mtp_rows = std::min(M.ctx, env("M5N_MTP_ROWS") ? std::max(64, atoi(env("M5N_MTP_ROWS"))) : 1024);
    b.K = (__half*) dalloc(K, (size_t) M.mtp_rows * HD * 2);
    b.V = (__half*) dalloc(K, (size_t) M.mtp_rows * HD * 2);
    b.Ki = (__half*) dalloc(K, (size_t) M.mtp_rows * ID * 2);
    b.ffn_norm = upf(K, g.t(bn(il, "ffn_norm.weight")));
    b.pre_norm = upf(K, g.t(bn(il, "ffn_pre_exp_norm.weight")));
    {
        const GTensor& rt = g.t(bn(il, "ffn_gate_inp.weight"));
        const std::vector<float> rf = f32_of(rt);   // F32 in both uploads (any other type widened exactly)
        const uint32_t* rv = (const uint32_t*) rf.data();
        const size_t rn = (size_t) rt.ne[0] * rt.ne[1];
        bool exact = !env("M5N_ROUTER_F32");
        for (size_t i = 0; exact && i < rn; ++i) exact = (rv[i] & 0xffffu) == 0;
        if (exact) {
            std::vector<uint16_t> r16(rn);
            for (size_t i = 0; i < rn; ++i) r16[i] = (uint16_t) (rv[i] >> 16);
            b.router16 = up16(K, r16, (int) rt.ne[1], (int) rt.ne[0]);
        } else
            b.router = upf(K, rf.data(), rn);
    }
    b.rbias = upf(K, g.t(bn(il, "exp_probs_b.bias")));
    b.rnorm = upf(K, g.t(bn(il, "ffn_routed_norm.weight")));
    b.ldown = upmat(K, g.t(bn(il, "ffn_latent_down.weight")), 0, LAT, 0, N);
    b.lup = upmat(K, g.t(bn(il, "ffn_latent_up.weight")), 0, N, (int64_t) LATC * c, LATC);
    b.su = upmat(K, g.t(bn(il, "ffn_up_shexp.weight")), (int64_t) FSC * c, FSC, 0, N);
    b.sd = upmat(K, g.t(bn(il, "ffn_down_shexp.weight")), 0, N, (int64_t) FSC * c, FSC);
    T.eh = upmat(K, g.t(bn(il, "nextn.eh_proj.weight")), 0, N, 0, 2 * N);
    T.enorm = upf(K, g.t(bn(il, "nextn.enorm.weight")));
    T.hnorm = upf(K, g.t(bn(il, "nextn.hnorm.weight")));
    T.shnorm = upf(K, g.t(bn(il, "nextn.shared_head_norm.weight")));
    auto f = [&](size_t n) { return zeros(K, n); };
    T.me = f((size_t) TWMAX * 2 * N), T.mx = f((size_t) TWMAX * N), T.mcur = f((size_t) TWMAX * N), T.mrt = f((size_t) TWMAX * N);
    T.mres = f((size_t) TWMAX * N), T.mcur2 = f((size_t) TWMAX * N), T.mfin = f((size_t) TWMAX * N), T.mlog = f(VH), T.mam = f(2);
    T.on = true;
}
// card c's expert halves into page-locked RAM on its node (8 writer threads on the node)
static void load_experts(Model& M, int c) {
    Card& K = M.cards[c];
    std::vector<int> eb = M.moe_blocks;   // the trunk's MoE blocks, then the MTP head's (mi = nmoe)
    if (M.mtp_il >= 0) eb.push_back(M.mtp_il);
    if (const char* v = env("M5N_DNCOL")) g_dnc = atoi(v) != 0;
    const size_t per = eb.size() * NE * HALF_EXP;
    CK(cudaHostAlloc((void**) &K.hexp, per, cudaHostAllocPortable));
    std::vector<std::thread> th;
    const int NW = 8;
    for (int w = 0; w < NW; ++w)
        th.emplace_back([&, w]() {
            bind_node(c);
            for (int mi = 0; mi < (int) eb.size(); ++mi) {
                const int il = eb[(size_t) mi];
                const GTensor& tu = M.g.t(bn(il, "ffn_up_exps.weight"));
                const GTensor& td = M.g.t(bn(il, "ffn_down_exps.weight"));
                for (int e = w; e < NE; e += NW) {
                    uint8_t* d = K.hexp + ((size_t) mi * NE + e) * HALF_EXP;
                    uint8_t* uqs = d;
                    uint8_t* usc = d + UP_QS;
                    uint8_t* dqs = d + UP_QS + UP_SC;
                    uint8_t* dsc = dqs + DN_QS;
                    const uint8_t* u = tu.data + ((size_t) e * FE + (size_t) FEC * c) * UPB * 17;
                    for (int r = 0; r < FEC; ++r)
                        for (int b = 0; b < UPB; ++b) {
                            const uint8_t* blk = u + ((size_t) r * UPB + b) * 17;
                            usc[r * UPB + b] = blk[0];
                            std::memcpy(uqs + ((size_t) r * UPB + b) * 16, blk + 1, 16);
                        }
                    const uint8_t* dn = td.data + (size_t) e * LAT * (FE / 32) * 17;
                    if (g_dnc) {   // by columns (m5n_kern.cuh: k_exp_dnc): two rows' nibbles a byte
                        for (int r = 0; r < LAT; r += 2)
                            for (int b = 0; b < DNB; ++b) {
                                const uint8_t* q0 = dn + ((size_t) r * (FE / 32) + (size_t) DNB * c + b) * 17;
                                const uint8_t* q1 = q0 + (size_t) (FE / 32) * 17;
                                dsc[(size_t) b * LAT + r] = q0[0], dsc[(size_t) b * LAT + r + 1] = q1[0];
                                uint8_t* o = dqs + (size_t) (32 * b) * (LAT / 2) + r / 2;
                                for (int j = 0; j < 16; ++j, o += LAT / 2) {
                                    const uint8_t a0 = q0[1 + j], a1 = q1[1 + j];
                                    o[0] = (uint8_t) ((a0 & 15) | (a1 << 4)), o[16 * (LAT / 2)] = (uint8_t) ((a0 >> 4) | (a1 & 0xf0));
                                }
                            }
                        continue;
                    }
                    for (int r = 0; r < LAT; ++r)
                        for (int b = 0; b < DNB; ++b) {
                            const uint8_t* blk = dn + ((size_t) r * (FE / 32) + (size_t) DNB * c + b) * 17;
                            dsc[r * DNB + b] = blk[0];
                            std::memcpy(dqs + ((size_t) r * DNB + b) * 16, blk + 1, 16);
                        }
                }
            }
        });
    for (auto& t : th) t.join();
}

// ------------------------------------------------------------------ phase 2's exchange: each card's inbox (XR8 x XN 8-byte words) in its
// own memory, the other card stores into it (P2P), or both inboxes in mapped host memory (M5N_XCHG=host, or when P2P is missing or a
// test store does not arrive: with an IOMMU translating DMA, peer stores can land as zeros without an error, q4e #49). The same bits.
// 22 Dec (#78, found by propane865): such machines lose cudaMemcpyPeerAsync too, which the chunk reader uses for its bigger exchanges, so
// a read came out as garbage while one-token writing was right. Without P2P the peer access goes off again on both cards: then the driver
// takes every peer copy through host memory by itself, in the same stream order. The copies get a probe of their own.
// M5N_XCHG=fail: as if the test store had not arrived (to test this path where P2P works).
__global__ void k_probe(unsigned long long* dst, int n, unsigned long long base) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = base + (unsigned long long) i * 2654435761ull;
}
static void setup_x8(Model& M) {
    const size_t words = (size_t) XR8 * XS + (size_t) LX * ITOP, bytes = words * 8;   // (the last LX * ITOP: M5N_IDXS's lists)
    const char* xm = env("M5N_XCHG");
    bool p2p = !(xm && std::string(xm) == "host");
    std::string why = p2p ? "" : "M5N_XCHG=host";
    if (p2p) {
        int a = 0, b = 0;
        CK(cudaDeviceCanAccessPeer(&a, 0, 1));
        CK(cudaDeviceCanAccessPeer(&b, 1, 0));
        if (!a || !b) p2p = false, why = "the cards report no peer access";
    }
    if (p2p)
        for (int c = 0; c < NC && p2p; ++c) {
            CK(cudaSetDevice(c));
            const cudaError_t e = cudaDeviceEnablePeerAccess(1 - c, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(), p2p = false, why = cudaGetErrorString(e);
        }
    unsigned long long* inbox[NC] = {};
    if (p2p) {
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            inbox[c] = (unsigned long long*) dalloc(M.cards[c], bytes);
        }
        std::vector<unsigned long long> got(words);
        for (int c = 0; c < NC && p2p; ++c) {   // card c's stores into card 1 - c's inbox
            CK(cudaSetDevice(c));
            k_probe<<<16, 256>>>(inbox[1 - c], (int) words, 0x9e3779b97f4a7c15ull * (c + 1));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(1 - c));
            CK(cudaMemcpy(got.data(), inbox[1 - c], bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < words; ++i)
                if (got[i] != 0x9e3779b97f4a7c15ull * (c + 1) + (unsigned long long) i * 2654435761ull) {
                    p2p = false, why = "a test store between the cards did not arrive";
                    break;
                }
        }
        if (p2p && xm && std::string(xm) == "fail") p2p = false, why = "M5N_XCHG=fail";
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemset(inbox[c], 0, bytes));
            CK(cudaDeviceSynchronize());
        }
    }
    if (!p2p) {
        unsigned long long* h;
        CK(cudaHostAlloc((void**) &h, NC * bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(h, 0, NC * bytes);
        for (int c = 0; c < NC; ++c) inbox[c] = h + c * words;
        for (int c = 0; c < NC; ++c) {   // the reader's peer copies through host memory (above)
            CK(cudaSetDevice(c));
            const cudaError_t e = cudaDeviceDisablePeerAccess(1 - c);
            if (e != cudaSuccess && e != cudaErrorPeerAccessNotEnabled) CK(e);
            cudaGetLastError();
        }
    }
    {   // a peer copy each way, as the chunk reader's: the bytes sent must be there
        const int n = 1 << 20;
        std::vector<unsigned> a(n), b(n);
        unsigned* d[NC];
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMalloc((void**) &d[c], (size_t) n * 8));
        }
        double t = 0;
        for (int c = 0; c < NC; ++c) {
            for (int i = 0; i < n; ++i) a[i] = (unsigned) i * 2654435761u + (unsigned) c + 1u;
            CK(cudaSetDevice(1 - c));
            CK(cudaMemset(d[1 - c] + n, 0, (size_t) n * 4));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(d[c], a.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            const double t0 = now_s();
            CK(cudaMemcpyPeerAsync(d[1 - c] + n, 1 - c, d[c], c, (size_t) n * 4, nullptr));
            CK(cudaDeviceSynchronize());
            t += now_s() - t0;
            CK(cudaSetDevice(1 - c));
            CK(cudaMemcpy(b.data(), d[1 - c] + n, (size_t) n * 4, cudaMemcpyDeviceToHost));
            if (a != b) {
                std::fprintf(stderr, "m5n: a copy from card %d to card %d does not arrive (%s): prompts read in chunks would be garbage. "
                                     "Set M5N_CHUNK=0 (one token at a time) or get P2P working (BIOS: IOMMU / ACS off)\n", c, 1 - c,
                             p2p ? "P2P" : "through the host");
                if (!env("M5N_CHUNK") || std::atoi(env("M5N_CHUNK")) > 0) std::exit(1);
            }
        }
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaFree(d[c]));
        }
        std::fprintf(stderr, "m5n: copies between the cards %s, %.1f GB/s\n", p2p ? "card to card" : "through host memory", 2.0 * n * 4 / t / 1e9);
    }
    for (int c = 0; c < NC; ++c) {
        CK(cudaSetDevice(c));
        Card& K = M.cards[c];
        K.X8.send = inbox[1 - c];
        K.X8.recv = inbox[c];
        K.X8.cnt = (unsigned*) dalloc(K, 64);
        CK(cudaMemset(K.X8.cnt, 0, 64));
        K.lsend = inbox[1 - c] + (size_t) XR8 * XS, K.lrecv = inbox[c] + (size_t) XR8 * XS;
        K.lmine = (unsigned long long*) dalloc(K, (size_t) ITOP * 8);
    }
    std::fprintf(stderr, "m5n: exchange %s%s%s\n", p2p ? "card to card (P2P)" : "through mapped host memory", why.empty() ? "" : ": ",
                 why.c_str());
}

// ------------------------------------------------------------------ the engine
struct Barrier {
    std::mutex m;
    std::condition_variable cv;
    int n = 0, gen = 0;
    void wait(int total) {
        std::unique_lock<std::mutex> l(m);
        const int g0 = gen;
        if (++n == total) {
            n = 0;
            ++gen;
            cv.notify_all();
        } else
            cv.wait(l, [&] { return gen != g0; });
    }
};

// a prompt's next chunk: cmax and the rest; M5N_BAL=1 (test program only): the rest in ceil(rest / cmax) equal chunks (19 Dec
// night, d_dolgo: 7.34 s against 7.21, and writing after it hit 77 % of the experts against 87 %: the last chunk warms the cache)
static int g_bal = 0;
// M5N_PICK_TRACE=FILE (20 Dec): card 0 appends each MoE layer's picks of the one-token path (int32 layer, then TK int32 experts)
static std::FILE* g_trace = nullptr;
static int chunk_len(int rest, int cmax) {
    if (!g_bal) return std::min(rest, cmax);
    const int n = (rest + cmax - 1) / cmax;
    return (rest + n - 1) / n;
}

// the chunk's big buffers (TC tokens) one after another from base (nullptr: only counted); the bytes they take
static size_t pf_layout(Card& K, int ctx, int TC, bool half, uint8_t* base) {
    Pf& P = K.pf;
    const size_t T = (size_t) TC;
    size_t o = 0;
    auto f = [&](size_t n) { uint8_t* q = base ? base + o : nullptr; o += (n * 4 + 255) / 256 * 256; return (float*) q; };
    size_t mx = 0, hx = 0, mc = 0, mr = 0;
    for (const Block& b : K.B) {
        for (const Mat16* m : {&b.gw, &b.gwo, &b.aw, &b.iqb, &b.awo, &b.fu, &b.fd, &b.ldown, &b.lup, &b.su, &b.sd, &b.router16})
            mx = std::max(mx, (size_t) m->rows * m->cols);
        for (const Mat16* m : {&b.gw, &b.gwo, &b.aw, &b.awo, &b.fu, &b.fd, &b.ldown, &b.lup, &b.su, &b.sd})   // (half_alloc's)
            hx = std::max(hx, (size_t) m->rows * m->cols), mc = std::max(mc, (size_t) m->cols), mr = std::max(mr, (size_t) m->rows);
    }
    if (half) mx = std::max(mx, (hx + T * mc + T * std::max(mr, (size_t) FSC + N) + 1) / 2);
    const size_t gdp = T * (GROWS_C + GCH_C + 2 * GZ_C), ex = T * TK * FEC;
    float *emb = f(T * N), *st = f(T * HCS * N), *xa = f(T * N), *xr = f(T * N), *xf = f(T * N), *mix = f(std::max(gdp, ex)), *ay = f(T * AROWS_C),
          *ao = f(T * QHC * HD), *part = f(T * N), *r0 = f(T * N), *r1 = f(T * N), *rl = f(T * NE), *wsel = f(T * TK), *lat = f(T * LAT), *latp = f(T * LAT),
          *latn = f(T * LAT), *l0 = f(T * LAT), *l1 = f(T * LAT), *sh = f(T * FDC), *ey = f(T * TK * LAT), *w32 = f(mx), *iq = f(T * IH * ID),
          *iw = f(T * IH), *isc = f((size_t) P.nq * ctx), *sel = f(T * TK), *list = f(T * ITOP), *tkc = f((size_t) P.nq * 2 * TKC),
          *stg = f((size_t) 2 * P.nstg * HALF_EXP / 4);
    if (base) {
        P.TC = TC, P.ictx = ctx;
        P.emb = emb, P.st = st, P.xa = xa, P.xr = xr, P.xf = xf, P.mix = mix, P.ay = ay, P.ao = ao, P.part = part, P.recv[0] = r0, P.recv[1] = r1;
        P.gy = P.mix, P.gc = P.gy + T * GROWS_C, P.go = P.gc + T * GCH_C, P.gn = P.go + T * GZ_C, P.eh = P.mix;   // GDP's rows while the mixer runs, the experts' hidden rows after it
        P.rl = rl, P.wsel = wsel, P.lat = lat, P.latp = latp, P.latn = latn, P.lrecv[0] = l0, P.lrecv[1] = l1, P.sh = sh, P.ey = ey, P.w32 = w32, P.w32_n = mx;
        P.iq = iq, P.iw = iw, P.isc = isc, P.sel = (int*) sel, P.list = (int*) list, P.tkc = (unsigned*) tkc, P.stg = (uint8_t*) stg;
    }
    return o;
}

struct Engine {
    Model& M;
    Barrier bar;
    std::string dump;
    bool dump_layers = false;
    float* hemb = nullptr;      // page-locked: the token's embedding (f32)
    float* hlog = nullptr;      // page-locked: both halves' logits
    float am[NC][2] = {};
    std::vector<std::vector<float>> lay;   // dumps: [block] -> rows of the token's streams in ggml's layout

    explicit Engine(Model& m) : M(m) {
        CK(cudaHostAlloc((void**) &hemb, N * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hlog, (size_t) VOCAB * 4, cudaHostAllocPortable));
    }

    void mv(Card& K, const Mat16& m, const float* x, float* y, int act = 0, int acc = 0) {
        if (m.q) return mvq(K, m, x, y, act, acc, K.st);
        k_mv_bf16<<<(m.rows + 7) / 8, 256, m.cols * 4, K.st>>>(m.d, m.cols, m.rows, x, y, act, acc);
    }
    // 21 Dec: a Q8_0 matrix (every mat-vec path: one kernel, the Q8_0 order, so mv / mv2 / M5N_MV=old give the same bits). Rows a
    // warp from bench/mb_q8.cu (125 W): 4 from mvq_mid rows (x read once for 4 rows), else 2; G 1 (M5N_MVQG=2: two chunks loaded ahead)
    int mvq_mid = 1024, mvq_g = 1, mvtq_r = 4;   // M5N_MVTQ_R: rows a warp in the windows (4 or 2) from mvq_mid rows
    // M5N_MVS (21 Dec night): the block's x staged in shared memory once (k_mvTs; the same bits): 0 off, 1 R 4 / 256 threads,
    // 2 R 4 / 512, 3 R 8 / 256, 4 R 2 / 512, 5 the fastest for each shape (bench/mb_mvs.cu, 125 W: a token's dense products on a card
    // 6.51 -> 5.8 ms; a window's: 2 tokens 10.1 -> 7.0, 3 13.0 -> 8.2, 4 16.3 -> 9.0; one token's output head and short rows stay on k_mv3q)
    int mvs = 5;
    template <int T>
    bool mvs_run(const Mat16& m, const float* x, int ldx, float* y, int ldy, int act, int acc, cudaStream_t s) {
        const size_t sh = (size_t) 4 * T * m.cols;
        if (!mvs || sh > 49152) return false;
        auto g = [&](int r, int b) { return (m.rows + b / 32 * r - 1) / (b / 32 * r); };
        if (mvs == 5) {
            const int r = m.rows, cl = m.cols;
            if (T == 1) {
                if (r > 32768 || cl < 2048 || (r > 4096 && r < 8192)) return false;
                if (cl == N) k_mvTs<T, 1><<<g(1, 512), 512, sh, s>>>(m.q, m.s, cl, r, x, ldx, y, ldy, act, acc);
                else k_mvTs<T, 2><<<g(2, 512), 512, sh, s>>>(m.q, m.s, cl, r, x, ldx, y, ldy, act, acc);
            } else if (r < 1024) k_mvTs<T, 1><<<g(1, 512), 512, sh, s>>>(m.q, m.s, cl, r, x, ldx, y, ldy, act, acc);
            else if (T == 2 && r > 32768) k_mvTs<T, 4><<<g(4, 256), 256, sh, s>>>(m.q, m.s, cl, r, x, ldx, y, ldy, act, acc);
            else k_mvTs<T, 4><<<g(4, 512), 512, sh, s>>>(m.q, m.s, cl, r, x, ldx, y, ldy, act, acc);
        } else if (mvs == 2) k_mvTs<T, 4><<<g(4, 512), 512, sh, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc);
        else if (mvs == 3) k_mvTs<T, 8><<<g(8, 256), 256, sh, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc);
        else if (mvs == 4) k_mvTs<T, 2><<<g(2, 512), 512, sh, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc);
        else k_mvTs<T, 4><<<g(4, 256), 256, sh, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc);
        return true;
    }
    void mvq(Card& K, const Mat16& m, const float* x, float* y, int act, int acc, cudaStream_t s) {
        if (mvs && mvs_run<1>(m, x, m.cols, y, m.rows, act, acc, s)) return;
        if (m.rows >= mvq_mid) {
            if (mvq_g == 2) k_mv3q<4, 2><<<(m.rows + 31) / 32, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, y, act, acc);
            else k_mv3q<4, 1><<<(m.rows + 31) / 32, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, y, act, acc);
        } else {
            if (mvq_g == 2) k_mv3q<2, 2><<<(m.rows + 15) / 16, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, y, act, acc);
            else k_mv3q<2, 1><<<(m.rows + 15) / 16, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, y, act, acc);
        }
    }
    // phase 2: RPW rows a warp (the same bits); rows >= mv_big: 4, >= mv_mid: 2, else 1 (M5N_MV=old: k_mv_bf16)
    int mv_big = 32768, mv_mid = 4096;
    bool mv_old = false;
    int mv_unr = 4, mv_blk = 256;   // M5N_MVU, M5N_MVB: the short mat-vecs' unroll and block
    int mv3 = 1;   // M5N_MV3=0: k_mv2; 1: k_mv3 (x through L1, unrolled 4; k_mv2's bits)
    int router2 = 1;   // M5N_ROUTER2=0: k_mv_bf16x4 + k_router (router2: x through L1, a warp merge instead of 10 block rounds; the same picks)
    void mv2(Card& K, const Mat16& m, const float* x, float* y, int act = 0, int acc = 0, cudaStream_t s = nullptr) {
        if (mv_old) return mv(K, m, x, y, act, acc);
        const size_t sh = (size_t) m.cols * 4;
        if (!s) s = K.st;
        if (m.q) return mvq(K, m, x, y, act, acc, s);
        if (mv3) {   // x through L1, the loop unrolled 4 deep (the same bits)
            if (m.rows >= mv_big)
                k_mv3<4, 4><<<(m.rows + 31) / 32, 256, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
            else if (m.rows >= mv_mid)
                k_mv3<2, 4><<<(m.rows + 15) / 16, 256, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
            else {   // 20 Dec (evening): M5N_MVU unroll (4, 8, 12, 16) and M5N_MVB threads a block (64, 128, 256) for the short ones: the same bits
                const int wpb = mv_blk / 32, nb = (m.rows + wpb - 1) / wpb;
                if (mv_unr == 8) k_mv3<1, 8><<<nb, mv_blk, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
                else if (mv_unr == 12) k_mv3<1, 12><<<nb, mv_blk, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
                else if (mv_unr == 16) k_mv3<1, 16><<<nb, mv_blk, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
                else k_mv3<1, 4><<<nb, mv_blk, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
            }
            return;
        }
        if (m.rows >= mv_big)
            k_mv2<4><<<(m.rows + 31) / 32, 256, sh, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
        else if (m.rows >= mv_mid)
            k_mv2<2><<<(m.rows + 15) / 16, 256, sh, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
        else
            k_mv2<1><<<(m.rows + 7) / 8, 256, sh, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
    }
    void router_mv(Card& K, const Block& b, cudaStream_t s = nullptr) {
        if (!s) s = K.st;
        if (b.router16.d)
            k_mv_bf16x4<<<NE / 8, 256, N * 4, s>>>(b.router16.d, N, NE, K.xr, K.rl);
        else
            k_mv_f32<<<NE / 8, 256, N * 4, s>>>(b.router, N, NE, K.xr, K.rl);
    }
    // the experts' kernels: M5N_DEC (0: f16 bits, 1: f32 bits), M5N_RPW_UP / M5N_RPW_DN (4, 8, 16); ny picks (P.km maps the grid's
    // rows to them) on stream s
    int dec = 2, rpw_up = 8, rpw_dn = 0;   // (dec 2 since 21 Dec night: mx_dot_reg; rpw_dn 0: 4 rows a warp with dec 2, else 8)
    // M5N_OVL=1 (19 Dec night): a MoE block's router, latent down and routed experts on a second stream, beside the mixer (they need
    // only the block's input); the experts whose halves are in VRAM start at once, the copied ones after their copies. The same
    // kernels and inputs: the same bits.
    int ovl = 1;
    int attn2 = 1;   // the token path's attention as k_attn_sc + k_attn_v (k_attn_f's bits, 19 Dec night; M5N_ATTN2=0: k_attn_f)
    // 21 Dec, writing deep in the context: M5N_ATTNL=1 the attention past ITOP over the indexer's list only (k_flag_cnt / k_flag_list,
    // k_attn_scl, k_attn_vl: k_attn_sc + k_attn_v's bits without their passes over every position); M5N_DIDX=1 the token's indexer
    // scores with k_idx_score_T3 (one query; k_idx_score's bits)
    int attnl = 2, didx = 1;   // attnl 2: k_attn_vl as k_attn_el + k_attn_vx (the V rows once for all heads, in tiles)
    // M5N_PREFETCH=1 (20 Dec): a MoE block also runs the next MoE block's router on its streams (an early read) and copies the
    // predicted halves in ahead; a later pick of a slot whose copy may still run waits for the copies (caching only: the same bits)
    int prefetch = 0;
    int next_moe_of(int il) const {
        for (int j = il + 1; j < M.nb; ++j)
            if (M.cards[0].B[j].moe) return j;
        return -1;
    }
    // M5N_DEVCACHE=1 (20 Dec): the one-token path's experts decided on the card (k_cache_pick, k_cache_copy), no host between the
    // router and the experts. The host's Lru and the card's DCache are one cache, moved to whichever side decides next
    int devcache = 0;
    int dc_blocks = 12;   // k_cache_copy's blocks (M5N_DC_BLOCKS; 20 Dec: 112 took the mixer's SMs, 60.6 against 68.5 tok/s)
    void dcache_alloc(Card& K) {
        DCache& D = K.dc;
        if (D.slot_of && D.slots == K.slots) return;
        if (D.slot_of) {
            for (void* p : {(void*) D.slot_of, (void*) D.owner, (void*) D.ts, (void*) D.clock, (void*) D.dslot, (void*) D.dmiss, (void*) D.cp, (void*) D.stat})
                CK(cudaFree(p));
        }
        D.nkeys = (M.nmoe + 1) * NE, D.slots = K.slots;
        auto ia = [](size_t n) { void* p = nullptr; CK(cudaMalloc(&p, n)); return p; };
        D.slot_of = (int*) ia((size_t) D.nkeys * 4), D.owner = (int*) ia((size_t) D.slots * 4), D.ts = (unsigned*) ia((size_t) D.slots * 4);
        D.clock = (unsigned*) ia(4), D.dslot = (int*) ia(TK * 4), D.dmiss = (int*) ia(TK * 4), D.cp = (int*) ia((1 + 2 * TK) * 4);
        D.stat = (unsigned long long*) ia(16);
        CK(cudaMemset(D.stat, 0, 16));
        if (!K.hexp_d) CK(cudaHostGetDevicePointer((void**) &K.hexp_d, K.hexp, 0));
    }
    // the host's Lru to the card: slot_of, owner, the last uses in the Lru's order (the coldest 1)
    void cache_to_dev(Card& K) {
        CK(cudaStreamSynchronize(K.st));
        dcache_alloc(K);
        const Lru& U = K.lru;
        DCache& D = K.dc;
        std::vector<int> so((size_t) D.nkeys, -1);
        std::vector<unsigned> ts((size_t) D.slots, 0xffffffffu);   // (a slot out of the Lru: never the coldest)
        for (int s = 0; s < D.slots; ++s)
            if (U.owner[(size_t) s] >= 0) so[(size_t) U.owner[(size_t) s]] = s;
        unsigned t = 0;
        for (int s : U.lru) ts[(size_t) s] = ++t;
        CK(cudaMemcpy(D.slot_of, so.data(), so.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(D.owner, U.owner.data(), (size_t) D.slots * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(D.ts, ts.data(), ts.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(D.clock, &t, 4, cudaMemcpyHostToDevice));
    }
    void cache_stats(Card& K) {   // the card's hit and miss counts into the host's Lru
        if (!K.dc.stat) return;
        unsigned long long st[2];
        CK(cudaMemcpy(st, K.dc.stat, 16, cudaMemcpyDeviceToHost));
        CK(cudaMemset(K.dc.stat, 0, 16));
        K.lru.hits += st[0], K.lru.misses += st[1];
    }
    // the card's cache back to the host's Lru: owners, then the list in the order of the last uses
    void cache_from_dev(Card& K) {
        CK(cudaStreamSynchronize(K.st));
        Lru& U = K.lru;
        DCache& D = K.dc;
        std::vector<unsigned> ts((size_t) D.slots);
        CK(cudaMemcpy(U.owner.data(), D.owner, (size_t) D.slots * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ts.data(), D.ts, ts.size() * 4, cudaMemcpyDeviceToHost));
        U.slot_of.clear();
        for (int s = 0; s < D.slots; ++s)
            if (U.owner[(size_t) s] >= 0) U.slot_of[U.owner[(size_t) s]] = s;
        std::vector<int> order;
        for (int s = 0; s < D.slots; ++s)
            if (ts[(size_t) s] != 0xffffffffu) order.push_back(s);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ts[(size_t) a] < ts[(size_t) b]; });
        U.lru.clear();
        for (int s : order) U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
        cache_stats(K);
    }
    void host_cache(Card& K) {   // before the host's Lru decides: the card's newer state first
        if (K.dev_live) cache_from_dev(K), K.dev_live = false;
        K.host_dirty = K.mir_dirty = true;
    }
    // the predicted picks of MoE layer mi into the coldest slots that hold no pick of the current layer (cur: its keys)
    void prefetch_experts(Card& K, int mi, const int* pp, const int* cur) {
        host_cache(K);
        Lru& U = K.lru;
        std::vector<char> keep((size_t) K.slots, 0);
        for (int k = 0; k < TK; ++k) {
            auto f = U.slot_of.find(cur[k]);
            if (f != U.slot_of.end()) keep[(size_t) f->second] = 1;
        }
        for (int k = 0; k < TK; ++k) {
            const int key = mi * NE + pp[k];
            if (U.slot_of.count(key)) continue;
            int s = -1;
            for (int cnd : U.lru)
                if (!keep[(size_t) cnd] && U.pend[(size_t) cnd] < 0) { s = cnd; break; }
            if (s < 0) return;
            if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
            U.owner[(size_t) s] = key;
            U.slot_of[key] = s;
            U.pend[(size_t) s] = mi;
            U.pend_list.push_back(s);
            keep[(size_t) s] = 1;
            CK(cudaMemcpyAsync(K.pool + (size_t) s * HALF_EXP, K.hexp + ((size_t) mi * NE + pp[k]) * HALF_EXP, HALF_EXP,
                               cudaMemcpyHostToDevice, K.cst));
            U.lru.erase(U.it[(size_t) s]);
            U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
            ++U.pf_copies;
        }
    }
    // the indexer's flags: the ITOP largest of n scores (topk2: k_topk_hist / k_topk_sel / k_topk_flag2 / k_topk_ties, the same set;
    // M5N_TOPK2=0: k_topk_flags's one block)
    int topk2 = 1;
    int att3 = 2;   // M5N_ATT3 (23 Dec night): a written token's attention past ITOP on m5n_att.cuh's kernels, the same bits (1: without k_samp's; 0: the ones before)
    void topk_threshold(Card& K, int n, const float* sc) {   // the ITOP-th largest score's key (K.tk)
        const int nbk = std::min((n + 255) / 256, 112);
        for (int j = 0; j < 3; ++j) {
            k_topk_hist<<<nbk, 256, 0, K.st>>>(sc, n, K.tk, j);
            k_topk_sel<<<1, 1024, 0, K.st>>>(K.tk, ITOP, j);
        }
    }
    void topk_list(Card& K, int n, const float* sc, int* list) {   // the ITOP largest of n scores as a list of positions in ascending order
        if (att3 && topk2 == 1 && n <= 4096) { k_sel1<4><<<1, 1024, 0, K.st>>>(sc, n, list); return; }
        if (att3 && topk2 == 1 && n <= 8192) { k_sel1<8><<<1, 1024, 0, K.st>>>(sc, n, list); return; }
        if (att3 && topk2 == 1 && n <= 16384) { k_sel1<16><<<1, 1024, 0, K.st>>>(sc, n, list); return; }
        if (topk2 != 1 || n <= 8192) {
            topk_flags(K, n, sc);
            flag_list(K, n, list);
            return;
        }
        const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
        if (att3 >= 2) {
            k_samp<<<1, 1024, 0, K.st>>>(sc, n, K.samp);
            k_samp_cnt<<<nbs, 256, 0, K.st>>>(sc, n, seg, K.samp);
            k_samp_get<<<nbs, 256, 0, K.st>>>(sc, n, seg, K.samp, K.scand);
            k_samp_pick<<<1, 1024, 0, K.st>>>(sc, n, nbs, K.samp, K.scand, list);
            return;
        }
        topk_threshold(K, n, sc);
        k_sel_cnt<<<nbs, 256, 0, K.st>>>(sc, n, seg, K.tk, (int2*) K.lcnt);
        k_sel_list<<<nbs, 256, 0, K.st>>>(sc, n, seg, K.tk, (const int2*) K.lcnt, list);
    }
    void topk_flags(Card& K, int n, const float* sc = nullptr) {
        if (!sc) sc = K.iscore;
        if (!topk2 || (topk2 == 1 && n <= 8192)) {   // (19 Dec night: at 4k the one block is as fast; 1: from 8192 on, 2: always)
            k_topk_flags<<<1, 1024, 0, K.st>>>(sc, n, ITOP, K.iflag);
            return;
        }
        const int nbk = std::min((n + 255) / 256, 112);
        topk_threshold(K, n, sc);
        k_topk_flag2<<<nbk, 256, 0, K.st>>>(sc, n, K.tk, K.iflag);
        k_topk_ties<<<1, 1024, 0, K.st>>>(sc, n, K.tk, K.iflag);
    }
    void flag_list(Card& K, int n, int* list) {   // the flags of n positions as the list of the ITOP flagged ones
        const int nbk = std::min((n + 255) / 256, 112), seg = ((n + nbk - 1) / nbk + 255) / 256 * 256, nbs = (n + seg - 1) / seg;
        k_flag_cnt<<<nbs, 256, 0, K.st>>>(K.iflag, n, seg, K.lcnt);
        k_flag_list<<<nbs, 256, 0, K.st>>>(K.iflag, n, seg, K.lcnt, list);
    }
    // the largest logit of a card's half and its index (base + i) as two floats
    void argmax(Card& K, const float* l, int base, float* out) {
        k_argmax_p<<<AMB, 256, 0, K.st>>>(l, VH, K.amp);
        k_argmax_f<<<1, 32, 0, K.st>>>(K.amp, base, out);
    }
    void exp_up(Card& K, const ExpSet& P, int ny = TK, cudaStream_t s = nullptr) {
        if (!s) s = K.st;
#define M5N_UP(D, R) k_exp_up2<D, R><<<dim3(FEC / (8 * R), ny), 256, 0, s>>>(P, K.lat, K.h)
        if (dec == 0) {
            if (rpw_up == 4) M5N_UP(0, 4); else if (rpw_up == 16) M5N_UP(0, 16); else M5N_UP(0, 8);
        } else {
            if (dec == 2 && rpw_up == 4) M5N_UP(2, 4); else if (dec == 2) M5N_UP(2, 8);
            else if (rpw_up == 4) M5N_UP(1, 4); else if (rpw_up == 16) M5N_UP(1, 16); else M5N_UP(1, 8);
        }
#undef M5N_UP
    }
    void exp_down(Card& K, const ExpSet& P, int ny = TK, cudaStream_t s = nullptr) {
        if (!s) s = K.st;
        if (g_dnc) {
            k_exp_dnc<<<dim3(LAT / 128, ny), 256, 0, s>>>(P, K.h, K.wsel, K.ey);
            return;
        }
#define M5N_DN(D, R) k_exp_down2<D, R><<<dim3(LAT / (8 * R), ny), 256, 0, s>>>(P, K.h, K.wsel, K.ey)
        if (dec == 0) {
            if (rpw_dn == 4) M5N_DN(0, 4); else if (rpw_dn == 16) M5N_DN(0, 16); else M5N_DN(0, 8);
        } else {
            if (dec == 2 && rpw_dn == 8) M5N_DN(2, 8); else if (dec == 2) M5N_DN(2, 4);
            else if (rpw_dn == 4) M5N_DN(1, 4); else if (rpw_dn == 16) M5N_DN(1, 16); else M5N_DN(1, 8);
        }
#undef M5N_DN
    }
    // the HC reads the stream state after block il needs: the next block's attention read (and its MoE read), or the head's
    void next_reads(Card& K, int il, HcRd& r1, HcRd& r2) {
        r2 = HcRd{};
        if (il + 1 < M.nb) {
            const Block& n = K.B[il + 1];
            r1 = HcRd{n.hca_r, n.attn_norm, K.xa};
            if (n.moe) r2 = HcRd{n.hcm_r, n.pre_norm, K.xr};
        } else
            r1 = HcRd{K.head_r, K.out_norm, K.xa};
    }
    void dump_streams(Card& K, int il) {
        std::vector<float> s(HCS * N), row(HCS * N);
        CK(cudaMemcpyAsync(s.data(), K.streams, HCS * N * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < HCS; ++k) row[i * HCS + k] = s[k * N + i];   // ggml: the stream fastest
        lay[il].insert(lay[il].end(), row.begin(), row.end());
    }

    // ================================================================== M5N_GRAPHS=1 (20 Dec): the one-token path (with its head) as CUDA
    // graphs of the parts between the host's decisions: token2 runs once capturing (gcap: nothing runs; at each MoE block's experts
    // and each attention a part ends and the next begins), then each token launches the parts in order with the attention (it
    // depends on pos) and the host's experts between them: ~40 graph launches instead of ~500 kernel launches. The same kernels
    // and arguments: the same bits.
    int graphs = 1;   // (20 Dec evening: on by default, writing +1.9 %, the same logits; M5N_GRAPHS=0 off)
    bool graph_ok() const { return graphs && ovl && !devcache && !prefetch && !dump_layers && !g_trace; }
    // an event of the part being captured that the host or another stream waits for out of the graph (an external event node)
    void rec(Card& K, cudaEvent_t e, cudaStream_t s) {
        if (K.gcap) CK(cudaEventRecordWithFlags(e, s, cudaEventRecordExternal));
        else CK(cudaEventRecord(e, s));
    }
    void seg_begin(Card& K) {
        CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
        K.xfork = false;
    }
    void seg_end(Card& K, int type, int il) {
        if (K.xfork) {   // xst back into st before the part ends
            CK(cudaEventRecord(K.evj, K.xst));
            CK(cudaStreamWaitEvent(K.st, K.evj, 0));
            K.xfork = false;
        }
        cudaGraph_t g = nullptr;
        CK(cudaStreamEndCapture(K.st, &g));
        cudaGraphExec_t ex = nullptr;
        CK(cudaGraphInstantiate(&ex, g, 0));
        CK(cudaGraphDestroy(g));
        K.gsegs.push_back({ex, type, il});
    }
    void drop_graphs() {
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            for (auto& ws : K.wsegs) {
                for (auto& g : ws) CK(cudaGraphExecDestroy(g.ex));
                ws.clear();
            }
            if (K.gsegs.empty()) continue;
            for (auto& g : K.gsegs) CK(cudaGraphExecDestroy(g.ex));
            K.gsegs.clear();
            K.gready = false;
        }
    }
    // one token at pos on card c through the graphs (captured at the first call)
    void token2g(int c, int pos) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        if (mir_on()) mir_sync(K);
        if (!K.gready) {
            K.gcap = true;
            token2(c, pos, true);
            K.gcap = false;
            K.gready = true;
            if (c == 0) std::fprintf(stderr, "m5n: the one-token path as %zu graphs a card\n", K.gsegs.size());
        }
        for (const auto& g : K.gsegs) {
            CK(cudaGraphLaunch(g.ex, K.st));
            if (g.type == 1) attn_mixer(K, K.B[(size_t) g.il], pos);
            else if (g.type == 2) mir_on() ? moe_host_mirror(K, K.B[(size_t) g.il]) : moe_host_experts(K, K.B[(size_t) g.il], c, -1);
        }
        CK(cudaStreamSynchronize(K.st));
        if (K.dn_pending) { CK(cudaStreamSynchronize(K.cst)); K.dn_pending = false; }   // the last DOWN copies are in their slots
    }
    // a token: through the graphs when they may run (a head and M5N_GRAPHS), else token2
    void token_any(int c, int pos, bool head) {
        if (head && graph_ok()) token2g(c, pos);
        else token2(c, pos, head);
    }
    // an attention block's mixer for one token at pos (MQA over the cache, the indexer past ITOP positions)
    void attn_mixer(Card& K, const Block& b, int pos) {
        mv2(K, b.aw, K.xa, K.ay);
        if (att3 || K.kv_ram)   // (the three kernels below in one)
            k_kv_T<<<1, 256, 0, K.st>>>(K.ay, K.kv_ram ? b.dK : b.K, K.kv_ram ? b.dV : b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, pos, K.kv_ram ? b.tab : nullptr);
        else {
            k_kv_store<<<1, HD, 0, K.st>>>(K.ay + QHC * HD, b.K, b.V, pos);
            k_layernorm<<<1, 128, 0, K.st>>>(K.ay + QHC * HD + 2 * HD, b.ikn_w, b.ikn_b, K.ik, ID, M.eps_ln);
            k_idx_store<<<1, ID, 0, K.st>>>(K.ik, b.Ki, pos);
        }
        attn_core(K, b, K.xa, K.ay, K.ao, pos);
        mv2(K, b.awo, K.ao, K.part);
    }
    // the attention of the query at pos (its block input xa, its q / K / V row ay, out ao) over positions 0 .. pos, the K/V and
    // indexer rows already stored: the indexer past ITOP, then the attention (the token path's kernels; 21 Dec: a window's rows too)
    // 23 Dec (night), the same bits (m5n_kv.cuh). M5N_IDXS=N: from N positions on each card searches one half of them and the two lists of the best
    // ITOP meet (0: each card searches them all). M5N_KVRAM: the list's rows come from the ring cache, the missing ones from RAM
    // attn_search: the lists of T tokens from position p0 on (their block inputs xa, N apart), all past ITOP, into K.ilist: a window's queries go over
    // the keys in one pass
    int idxs = 131072;
    bool search_ok(int p0) const { return attnl && didx && p0 + 1 > ITOP; }
    void attn_search(Card& K, const Block& b, const float* xa, int p0, int T) {
        k_layernorm_T<<<T, 1024, 0, K.st>>>(xa, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
        if (T == 1) mv2(K, b.iqb, K.iqx, K.iq);
        else mvT(K, b.iqb, K.iqx, N, T, K.iq, IH * ID);
        if (att3) k_iw<<<T, 32 * IH, 0, K.st>>>(b.iproj, xa, K.iw);
        else
            for (int t = 0; t < T; ++t) k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, xa + (size_t) t * N, K.iw + (size_t) t * IH);
        const float ws = 1.f / sqrtf((float) (IH * ID));
        const int n = p0 + T;
        const bool half = idxs > 0 && n <= 1 << 20 && p0 + 1 >= std::max(idxs, 4 * ITOP);   // (k_cand: 20 bits of a position)
        const int m = half ? n / 2 / IK3 * IK3 : 0, a = half && K.c ? m : 0, e = half && !K.c ? m : n;   // positions a .. e are mine (of e - a, a token's own end)
        const size_t ld = (size_t) (e - a + 255) / 256 * 256;
        const int B = std::max(1, (int) std::min<size_t>((size_t) T, K.iscore_n / ld));
        for (int t0 = 0; t0 < T; t0 += B) {
            const int tn = std::min(B, T - t0);
            k_idx_score_T3<<<dim3((e - a + IK3 - 1) / IK3, 1), IK3, 0, K.st>>>(K.iq + (size_t) t0 * IH * ID, K.iw + (size_t) t0 * IH, ws, b.Ki + (size_t) a * ID,
                                                                             half && !K.c ? m - 1 : p0 + t0 - a, 0, tn, K.iscore, (int) ld);
            for (int t = t0; t < t0 + tn; ++t) {
                const float* sc = K.iscore + (size_t) (t - t0) * ld;
                const int nn = half && !K.c ? m : p0 + t + 1 - a;
                int* const l = K.ilist + (size_t) t * ITOP;
                topk_list(K, nn, sc, l);
                if (!half) continue;
                const unsigned q = ++K.lseq;
                unsigned long long *const to = K.lsend + (size_t) (q % LX) * ITOP, *const from = K.lrecv + (size_t) (q % LX) * ITOP;
                k_cand<<<ITOP / 256, 256, 0, K.st>>>(l, sc, a, q, K.lmine, to);
                k_top2<<<1, 1024, 0, K.st>>>(K.c ? from : K.lmine, K.c ? K.lmine : from, q, l);
            }
        }
    }
    // list: the token's, from attn_search (nullptr: made here)
    void attn_core(Card& K, const Block& b, const float* xa, const float* ay, float* ao, int pos, const int* list = nullptr) {
        const uint8_t* fl = nullptr;
        if (K.kv_ram && pos + 1 <= ITOP) throw std::runtime_error("m5n: a short conversation in the long one's memory");   // (kv_fit moves it back before)
        if (!list && search_ok(pos)) attn_search(K, b, xa, pos, 1), list = K.ilist;
        if (!list && pos + 1 > ITOP) {
            k_layernorm<<<1, 1024, 0, K.st>>>(xa, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
            mv2(K, b.iqb, K.iqx, K.iq);
            k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, xa, K.iw);
            k_idx_score<<<(pos + 1 + 7) / 8, 256, 0, K.st>>>(K.iq, K.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, pos + 1, K.iscore);
            topk_flags(K, pos + 1);
            fl = K.iflag;
            if (attnl) flag_list(K, pos + 1, K.ilist), list = K.ilist;
        }
        if (list) {   // the ITOP flagged positions as a list, the attention over it
            const int* rl = list;   // the rows in b.K / b.V
            if (K.kv_ram) {
                k_row_map<<<1, 1024, 0, K.st>>>(list, b.tab, b.own, M.ring, ITOP, b.rst, K.islot, K.imiss, true);
                k_row_in<<<ITOP / 4, 256, 0, K.st>>>(K.imiss, b.rst, b.dK, b.dV, b.K, b.V);
                rl = K.islot;
            }
            k_attn_scl<<<ITOP / AKL, 256, 0, K.st>>>(ay, b.K, rl, K.sc, 1.f / 16.f, K.pmax);
            if (attnl == 2 && att3) {
                k_attn_el2<<<QHC, 256, 0, K.st>>>(list, K.sc, K.pmax, ITOP / AKL, K.asum);
                k_attn_vx2<<<dim3(HD / 32, QHC / 2), 64, 0, K.st>>>(b.V, rl, K.sc, K.asum, ao);
            } else if (attnl == 2) {
                k_attn_el<<<QHC, 256, 0, K.st>>>(list, K.sc, K.pmax, ITOP / AKL, K.asum);
                k_attn_vx<<<HD / 32, 256, 0, K.st>>>(b.V, rl, K.sc, K.asum, ao);
            } else
                k_attn_vl<<<QHC, 256, 0, K.st>>>(b.V, list, K.sc, K.pmax, ITOP / AKL, ao);
        } else if (attn2) {
            const int nk = pos + 1, nb = (nk + AKB - 1) / AKB;
            k_attn_sc<<<nb, 256, 0, K.st>>>(ay, b.K, nk, fl, K.sc, M.ctx, 1.f / 16.f, K.pmax);
            k_attn_v<<<QHC, 256, 0, K.st>>>(b.V, nk, K.sc, M.ctx, K.pmax, nb, ao);
        } else
            k_attn_f<<<QHC, HD, 0, K.st>>>(ay, b.K, b.V, pos + 1, fl, K.sc, M.ctx, 1.f / 16.f, ao);
    }
    // M5N_MIRROR=1 (21 Dec night, with M5N_GRAPHS): the picks already in VRAM run inside the graph, right behind the router: k_router3 reads
    // their slots from the host's table (mapped memory, up to date since the last MoE block), so the card no longer waits for the host
    // to answer. The host then does the Lru, copies the missing halves (UP parts first, then DOWN) and launches only those. The same
    // kernels on the same rows: the same bits
    int mirror = 1;
    int rts = 1;   // M5N_RTS: the router's product with x staged in shared memory (k_mv_bf16x4s; 0: k_mv_bf16x4b), the same bits
    bool mir_on() const { return mirror && router2 && ovl; }
    void mir_sync(Card& K) {   // the whole table after another path changed the Lru
        const size_t n = (size_t) (M.nmoe + 1) * NE;
        if (!K.tab) {
            CK(cudaHostAlloc((void**) &K.tab, n * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**) &K.tab_d, (void*) K.tab, 0));
            CK(cudaMalloc((void**) &K.mslot, 2 * TK * 4));
            K.mmiss = K.mslot + TK;
            CK(cudaEventCreateWithFlags(&K.evcu, cudaEventDisableTiming));
        }
        if (!K.mir_dirty) return;
        for (size_t i = 0; i < n; ++i) K.tab[i] = -1;
        for (const auto& [key, s] : K.lru.slot_of) K.tab[key] = s;
        K.mir_dirty = false;
    }
    // 23 Dec (writing, all the same bits): M5N_LDPAR: in the graphs a MoE block's latent down runs beside its router (a stream of its own) instead
    // of behind it; M5N_GDP4: k_gdp_core4 / k_gdp_core_T4; M5N_WDIR: a window's copied experts read their DOWN straight from RAM (dn_direct);
    // M5N_WMIR: a window's picks already in VRAM run in the graph behind the router (mirror)
    int ldpar = 1, gdp4 = 1, wdir = 1, wmir = 1;
    bool wmir_on() const { return wmir && mir_on() && wovl && wexp && g_dnc; }
    int dn_direct = 1;   // M5N_DN_DIRECT (22 Dec evening): see moe_host_mirror; 0: the copied experts' DOWN waits for its copy
    void moe_host_mirror(Card& K, const Block& b) {
        CK(cudaEventSynchronize(K.evsel));
        int picks[TK], got[TK], q[TK], nq = 0;
        std::memcpy(picks, (const void*) K.hsel, sizeof picks);
        Lru& U = K.lru;
        for (int k = 0; k < TK; ++k) got[k] = K.tab[b.mi * NE + picks[k]];
        ExpSet Q{};
        Q.km = 0;
        for (int k = 0; k < TK; ++k) {
            int s = got[k];
            if (s >= 0) ++U.hits;
            else {   // the coldest slot that holds none of this layer's picks (the card may be reading those)
                const int key = b.mi * NE + picks[k];
                for (const int cnd : U.lru) {
                    bool mine = false;
                    for (int j = 0; j < TK; ++j) mine |= got[j] == cnd;
                    if (!mine) { s = cnd; break; }
                }
                if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]), K.tab[U.owner[(size_t) s]] = -1;
                U.owner[(size_t) s] = key, U.slot_of[key] = s, K.tab[key] = s, got[k] = s;
                ++U.misses;
                Q.p[k] = K.pool + (size_t) s * HALF_EXP;
                Q.km |= (unsigned long long) k << (4 * nq);
                q[nq++] = k;
            }
            U.lru.splice(U.lru.end(), U.lru, U.it[(size_t) s]);
        }
        K.host_dirty = true;   // (M5N_DEVCACHE's copy of the Lru)
        if (!nq) return;
        for (int k = 0; k < TK; ++k)
            if (!Q.p[k]) Q.p[k] = K.pool;
        const size_t up = UP_QS + UP_SC;
        for (int i = 0; i < nq; ++i)
            CK(cudaMemcpyAsync((void*) Q.p[q[i]], K.hexp + ((size_t) b.mi * NE + picks[q[i]]) * HALF_EXP, up, cudaMemcpyHostToDevice, K.cst));
        CK(cudaEventRecord(K.evcu, K.cst));
        if (g_dnc && dn_direct) {
            // the copied experts' DOWN straight from the page-locked RAM: only the columns of their hidden units above 0 (~a fifth of
            // the bytes); the whole DOWN goes to its slot after that, behind the layer's back (token2g waits for the copies at its end)
            CK(cudaStreamWaitEvent(K.xst, K.evld, 0));
            CK(cudaStreamWaitEvent(K.xst, K.evcu, 0));
            exp_up(K, Q, nq, K.xst);
            ExpSet R = Q;
            if (!K.hexp_d) CK(cudaHostGetDevicePointer((void**) &K.hexp_d, K.hexp, 0));
            for (int i = 0; i < nq; ++i) R.p[q[i]] = K.hexp_d + ((size_t) b.mi * NE + picks[q[i]]) * HALF_EXP;
            exp_down(K, R, nq, K.xst);
            CK(cudaEventRecord(K.evexp, K.xst));
            CK(cudaStreamWaitEvent(K.st, K.evexp, 0));
            CK(cudaStreamWaitEvent(K.cst, K.evexp, 0));
            for (int i = 0; i < nq; ++i)
                CK(cudaMemcpyAsync((void*) (Q.p[q[i]] + up), K.hexp + ((size_t) b.mi * NE + picks[q[i]]) * HALF_EXP + up, HALF_EXP - up, cudaMemcpyHostToDevice, K.cst));
            K.dn_pending = true;
            return;
        }
        for (int i = 0; i < nq; ++i)
            CK(cudaMemcpyAsync((void*) (Q.p[q[i]] + up), K.hexp + ((size_t) b.mi * NE + picks[q[i]]) * HALF_EXP + up, HALF_EXP - up, cudaMemcpyHostToDevice, K.cst));
        CK(cudaEventRecord(K.evcp, K.cst));
        CK(cudaStreamWaitEvent(K.xst, K.evld, 0));
        CK(cudaStreamWaitEvent(K.xst, K.evcu, 0));
        exp_up(K, Q, nq, K.xst);
        CK(cudaStreamWaitEvent(K.xst, K.evcp, 0));
        exp_down(K, Q, nq, K.xst);
        CK(cudaEventRecord(K.evexp, K.xst));
        CK(cudaStreamWaitEvent(K.st, K.evexp, 0));
    }
    // a MoE block's routed experts as the host decides them (the router's picks out of evsel); K.st waits for them (evexp)
    void moe_host_experts(Card& K, const Block& b, int c, int pred_nl) {
        CK(cudaEventSynchronize(K.evsel));
        int picks[TK];
        std::memcpy(picks, (const void*) K.hsel, sizeof picks);
        if (g_trace && c == 0) {
            const int32_t mi = b.mi;
            std::fwrite(&mi, 4, 1, g_trace), std::fwrite(picks, 4, TK, g_trace);
        }
        bool miss[TK];
        const ExpSet P = experts(K, b.mi, picks, miss);
        if (pred_nl >= 0) {   // the next MoE block's predicted halves, copied in after this block's misses
            CK(cudaEventSynchronize(K.evpred));
            int pp[TK], cur[TK];
            std::memcpy(pp, (const void*) K.hsel2, sizeof pp);
            for (int k = 0; k < TK; ++k) cur[k] = b.mi * NE + picks[k];
            prefetch_experts(K, K.B[pred_nl].mi, pp, cur);
        }
        if (ovl) {   // the picks in VRAM at once on xst, the copied ones after evcp; K.st waits for all before the join
            ExpSet H = P, Q = P;
            int nh = 0, nq = 0;
            H.km = Q.km = 0;
            for (int k = 0; k < TK; ++k)
                if (miss[k]) Q.km |= (unsigned long long) k << (4 * nq++);
                else H.km |= (unsigned long long) k << (4 * nh++);
            CK(cudaStreamWaitEvent(K.xst, K.evld, 0));
            if (nh) exp_up(K, H, nh, K.xst), exp_down(K, H, nh, K.xst);
            if (nq) {
                CK(cudaStreamWaitEvent(K.xst, K.evcp, 0));
                exp_up(K, Q, nq, K.xst), exp_down(K, Q, nq, K.xst);
            }
            CK(cudaEventRecord(K.evexp, K.xst));
            CK(cudaStreamWaitEvent(K.st, K.evexp, 0));
        } else {
            CK(cudaStreamWaitEvent(K.st, K.evcp, 0));
            exp_up(K, P);
            exp_down(K, P);
        }
    }

    // phase 2 (19 Dec): one token at position pos on card c with the fused kernels (k_start, k_join, k_join_lat, k_gdp_conv_l2n),
    // k_mv2, the register experts and the 8-byte exchange. The same bits as token() (tools/test_m5n.sh: cmp the logits)
    void token2(int c, int pos, bool head = true) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        const bool dcs = devcache && ovl;   // M5N_DEVCACHE: the experts' cache on the card
        if (dcs) {
            if (K.host_dirty) cache_to_dev(K), K.host_dirty = false;
            K.dev_live = true;
        }
        const float eps = M.eps_rms;
        if (K.gcap) seg_begin(K);
        k_start<<<1, 1024, 0, K.st>>>(hemb, K.streams, HcRd{K.B[0].hca_r, K.B[0].attn_norm, K.xa}, eps);
        if (K.B[0].moe) k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, K.B[0].hcm_r, K.B[0].pre_norm, K.xr, eps);
        HcRd r1, r2;
        int pred_nl = -1;   // M5N_PREFETCH: the MoE block this block predicted (its router ran on these streams)
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            pred_nl = -1;
            if (b.moe) {
                const cudaStream_t s = ovl ? K.xst : K.st;
                if (ovl) {
                    CK(cudaEventRecord(K.evx, K.st));
                    CK(cudaStreamWaitEvent(K.xst, K.evx, 0));
                    if (K.gcap) K.xfork = true;
                }
                const bool l2 = K.gcap && ovl && ldpar;
                if (l2) {
                    CK(cudaStreamWaitEvent(K.lst, K.evx, 0));
                    mv2(K, b.ldown, K.xr, K.lat, 0, 0, K.lst);
                    rec(K, K.evld, K.lst);
                    CK(cudaEventRecord(K.evl2, K.lst));
                }
                if (router2 && b.router16.d) {   // (k_router's picks and weights, k_mv_bf16x4's sums)
                    if (rts) k_mv_bf16x4s<1><<<NE / 16, 512, N * 4, s>>>(b.router16.d, N, NE, K.xr, K.rl);
                    else k_mv_bf16x4b<<<NE / 8, 256, 0, s>>>(b.router16.d, N, NE, K.xr, K.rl);
                    if (K.gcap && mir_on())
                        k_router3<<<1, NE, 0, s>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel, K.tab_d + (size_t) b.mi * NE, K.mslot, K.mmiss);
                    else
                        k_router2<<<1, NE, 0, s>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel);
                } else {
                    router_mv(K, b, s);
                    k_router<<<1, NE, 0, s>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel);
                }
                rec(K, K.evsel, s);   // (M5N_GRAPHS: an event the host waits for out of the graph)
                if (dcs) {   // the card's cache: this layer's slots, and the copies of the missing halves beside the hits
                    k_cache_pick<<<1, 256, 0, K.xst>>>(K.dc, K.sel, b.mi);
                    CK(cudaEventRecord(K.evpick, K.xst));
                    CK(cudaStreamWaitEvent(K.cst2, K.evpick, 0));
                    k_cache_copy<<<dc_blocks, 256, 0, K.cst2>>>(K.dc, K.hexp_d, K.pool);
                    CK(cudaEventRecord(K.evcopy, K.cst2));
                }
                if (l2) CK(cudaStreamWaitEvent(K.xst, K.evl2, 0));
                else {
                    mv2(K, b.ldown, K.xr, K.lat, 0, 0, s);
                    rec(K, K.evld, s);    // (the experts on xst wait for the latent down: out of a graph, stream order no longer says it)
                }
                if (K.gcap && mir_on()) {   // M5N_MIRROR: the picks in VRAM at once, in the graph
                    ExpSet H{};
                    H.pool = K.pool, H.dslot = K.mslot, H.dmiss = K.mmiss, H.pass = 0;
                    exp_up(K, H, TK, K.xst), exp_down(K, H, TK, K.xst);
                }
                pred_nl = -1;
                if (ovl && prefetch && !dcs) {   // the next MoE block's router on these streams: its picks, copied in ahead
                    const int nl = next_moe_of(il);
                    if (nl >= 0 && K.B[nl].router16.d) {
                        const Block& nb = K.B[nl];
                        k_hc_read<<<1, 1024, 0, K.xst>>>(K.streams, nb.hcm_r, nb.pre_norm, K.xr2, eps);
                        CK(cudaEventRecord(K.evhr, K.xst));
                        k_mv_bf16x4b<<<NE / 8, 256, 0, K.xst>>>(nb.router16.d, N, NE, K.xr2, K.rl2);
                        k_router2<<<1, NE, 0, K.xst>>>(K.rl2, nb.rbias, M.wscale, K.sel2, K.wsel2, K.hsel2);
                        CK(cudaEventRecord(K.evpred, K.xst));
                        pred_nl = nl;
                    }
                }
            }
            if (b.kind == K_GDP) {
                mv2(K, b.gw, K.xa, K.gy);
                k_gdp_conv_l2n<<<(GCH_C / 128 + 7) / 8, 256, 0, K.st>>>(K.gy, b.conv_w, b.conv_st, K.gc, 1e-6f);
                if (gdp4) k_gdp_core4<64><<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, K.gc, K.gy + GCH_C + GZ_C, b.dtb, b.A, K.go);
                else k_gdp_core<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, K.gc, K.gy + GCH_C + GZ_C, b.dtb, b.A, K.go);
                k_gdp_out<<<1, 32 * GHC, 0, K.st>>>(K.go, K.gy + GCH_C, b.snorm, K.gn, eps);
                mv2(K, b.gwo, K.gn, K.part);
            } else if (K.gcap) {   // M5N_GRAPHS: the attention (it depends on pos) runs between two graphs
                seg_end(K, 1, il);
                seg_begin(K);
            } else
                attn_mixer(K, b, pos);
            if (b.dense || b.moe) {
                r1 = HcRd{b.hcf_r, b.ffn_norm, K.xf};
                r2 = HcRd{};
            } else
                next_reads(K, il, r1, r2);
            if (pred_nl >= 0) CK(cudaStreamWaitEvent(K.st, K.evhr, 0));   // (the early read is done before the join writes the streams)
            k_join<<<1, 1024, 0, K.st>>>(K.part, K.X8, c, K.streams, b.hca_m, b.hca_w, r1, r2, eps);
            if (b.dense) {
                mv2(K, b.fu, K.xf, K.sh, 1);
                mv2(K, b.fd, K.sh, K.part);
                next_reads(K, il, r1, r2);
                k_join<<<1, 1024, 0, K.st>>>(K.part, K.X8, c, K.streams, b.hcf_m, b.hcf_w, r1, r2, eps);
            } else if (b.moe) {
                mv2(K, b.su, K.xf, K.sh, 1);
                mv2(K, b.sd, K.sh, K.part);
                if (dcs) {   // the card decided (k_cache_pick): the picks in VRAM at once, the copied ones after k_cache_copy
                    ExpSet H{};
                    H.pool = K.pool, H.dslot = K.dc.dslot, H.dmiss = K.dc.dmiss, H.pass = 0;
                    exp_up(K, H, TK, K.xst), exp_down(K, H, TK, K.xst);
                    CK(cudaStreamWaitEvent(K.xst, K.evcopy, 0));
                    H.pass = 1;
                    exp_up(K, H, TK, K.xst), exp_down(K, H, TK, K.xst);
                    CK(cudaEventRecord(K.evexp, K.xst));
                    CK(cudaStreamWaitEvent(K.st, K.evexp, 0));
                } else if (K.gcap) {   // M5N_GRAPHS: the host decides between two graphs
                    seg_end(K, 2, il);
                    seg_begin(K);
                } else
                    moe_host_experts(K, b, c, pred_nl);
                k_join_lat<<<1, LAT, 0, K.st>>>(K.ey, K.X8, c, b.rnorm, K.latn, eps);
                mv2(K, b.lup, K.latn + LATC * c, K.part, 0, 1);
                next_reads(K, il, r1, r2);
                k_join<<<1, 1024, 0, K.st>>>(K.part, K.X8, c, K.streams, b.hcf_m, b.hcf_w, r1, r2, eps);
            }
            if (dump_layers && c == 0) dump_streams(K, il);
        }
        if (head) {   // (a prompt's positions before its last need no logits: the serving side's prefill skips the head)
            mv2(K, K.out, K.xa, K.logits);
            argmax(K, K.logits, VH * c, K.am);
            CK(cudaMemcpyAsync(am[c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
            if (!dump.empty()) CK(cudaMemcpyAsync(hlog + (size_t) VH * c, K.logits, (size_t) VH * 4, cudaMemcpyDeviceToHost, K.st));
        }
        if (K.gcap) {
            seg_end(K, 0, -1);
            return;
        }
        CK(cudaStreamSynchronize(K.st));
    }
    void xchg(Card& K, const float* part, int n, float* full) {
        const int c = K.c;
        k_put<<<1, 256, 0, K.st>>>(part, n, M.X.slot[c], M.X.flag[c], K.cnt);
        k_get<<<1, 1024, 0, K.st>>>(part, n, M.X.slot[1 - c], M.X.flag[1 - c], K.cnt, full, c);
    }
    // the picks' slots on card c (copies of the missing halves on its copy stream, then evcp)
    // (miss: which picks wait for a copy of this call)
    ExpSet experts(Card& K, int mi, const int* picks, bool* miss = nullptr) {
        host_cache(K);
        Lru& U = K.lru;
        ExpSet P{};
        int got[TK];
        bool ms[TK] = {};
        for (int k = 0; k < TK; ++k) {
            const int key = mi * NE + picks[k];
            int s = -1;
            for (int j = 0; j < k; ++j)
                if (picks[j] == picks[k]) s = got[j], ms[k] = ms[j];
            if (s < 0) {
                auto f = U.slot_of.find(key);
                if (f != U.slot_of.end()) {
                    s = f->second;
                    ++U.hits;
                    if (U.pend[(size_t) s] == mi) ms[k] = true, ++U.pf_used;   // copied in ahead: its copy may still run
                } else {
                    for (int cnd : U.lru) {   // the coldest slot not holding one of this layer's picks
                        bool mine = false;
                        for (int j = 0; j < k; ++j) mine |= got[j] == cnd;
                        if (!mine) { s = cnd; break; }
                    }
                    if (U.owner[s] >= 0) U.slot_of.erase(U.owner[s]);
                    U.owner[s] = key;
                    U.slot_of[key] = s;
                    CK(cudaMemcpyAsync(K.pool + (size_t) s * HALF_EXP, K.hexp + ((size_t) mi * NE + picks[k]) * HALF_EXP, HALF_EXP,
                                       cudaMemcpyHostToDevice, K.cst));
                    ++U.misses;
                    ms[k] = true;
                }
            }
            got[k] = s;
            U.lru.erase(U.it[s]);
            U.it[s] = U.lru.insert(U.lru.end(), s);
            P.p[k] = K.pool + (size_t) s * HALF_EXP;
        }
        for (int s : U.pend_list) U.pend[(size_t) s] = -1;   // this layer's prefetched halves: from now on plain slots
        U.pend_list.clear();
        if (miss) std::memcpy(miss, ms, sizeof ms);
        CK(cudaEventRecord(K.evcp, K.cst));
        return P;
    }

    // one token at position pos on card c (the embedding already in hemb)
    void token(int c, int pos) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        const float eps = M.eps_rms;
        CK(cudaMemcpyAsync(K.xa, hemb, N * 4, cudaMemcpyHostToDevice, K.st));
        for (int s = 0; s < HCS; ++s) CK(cudaMemcpyAsync(K.streams + s * N, K.xa, N * 4, cudaMemcpyDeviceToDevice, K.st));
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, b.hca_r, b.attn_norm, K.xa, eps);
            if (b.moe) {
                k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, b.hcm_r, b.pre_norm, K.xr, eps);
                router_mv(K, b);
                k_router<<<1, NE, 0, K.st>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel);
                CK(cudaEventRecord(K.evsel, K.st));
                mv(K, b.ldown, K.xr, K.lat);
            }
            if (b.kind == K_GDP) {
                mv(K, b.gw, K.xa, K.gy);
                k_gdp_conv<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(K.gy, b.conv_w, b.conv_st, K.gc);
                k_l2n128<<<(GHC + GR * GHC + 7) / 8, 256, 0, K.st>>>(K.gc, GHC + GR * GHC, 1e-6f);
                k_gdp_core<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, K.gc, K.gy + GCH_C + GZ_C, b.dtb, b.A, K.go);
                k_gdp_out<<<1, 32 * GHC, 0, K.st>>>(K.go, K.gy + GCH_C, b.snorm, K.gn, eps);
                mv(K, b.gwo, K.gn, K.part);
            } else {
                mv(K, b.aw, K.xa, K.ay);
                k_kv_store<<<1, HD, 0, K.st>>>(K.ay + QHC * HD, b.K, b.V, pos);
                k_layernorm<<<1, 128, 0, K.st>>>(K.ay + QHC * HD + 2 * HD, b.ikn_w, b.ikn_b, K.ik, ID, M.eps_ln);
                k_idx_store<<<1, ID, 0, K.st>>>(K.ik, b.Ki, pos);
                const uint8_t* fl = nullptr;
                if (pos + 1 > ITOP) {   // the indexer: only the ITOP best positions
                    k_layernorm<<<1, 1024, 0, K.st>>>(K.xa, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
                    mv(K, b.iqb, K.iqx, K.iq);
                    k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, K.xa, K.iw);
                    k_idx_score<<<(pos + 1 + 7) / 8, 256, 0, K.st>>>(K.iq, K.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, pos + 1, K.iscore);
                    k_topk_flags<<<1, 1024, 0, K.st>>>(K.iscore, pos + 1, ITOP, K.iflag);
                    fl = K.iflag;
                }
                k_attn_f<<<QHC, HD, 0, K.st>>>(K.ay, b.K, b.V, pos + 1, fl, K.sc, M.ctx, 1.f / 16.f, K.ao);
                mv(K, b.awo, K.ao, K.part);
            }
            xchg(K, K.part, N, K.full);
            k_hc_write<<<N / 256, 256, 0, K.st>>>(K.streams, b.hca_m, b.hca_w, K.full);
            if (b.dense) {
                k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, b.hcf_r, b.ffn_norm, K.xf, eps);
                mv(K, b.fu, K.xf, K.sh, 1);
                mv(K, b.fd, K.sh, K.part);
                xchg(K, K.part, N, K.full);
                k_hc_write<<<N / 256, 256, 0, K.st>>>(K.streams, b.hcf_m, b.hcf_w, K.full);
            } else if (b.moe) {
                k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, b.hcf_r, b.ffn_norm, K.xf, eps);
                mv(K, b.su, K.xf, K.sh, 1);
                mv(K, b.sd, K.sh, K.part);
                CK(cudaEventSynchronize(K.evsel));
                int picks[TK];
                std::memcpy(picks, (const void*) K.hsel, sizeof picks);
                const ExpSet P = experts(K, b.mi, picks);
                CK(cudaStreamWaitEvent(K.st, K.evcp, 0));
                k_exp_up<<<dim3(FEC / 8, TK), 256, 0, K.st>>>(P, K.lat, K.h);
                rows_only("M5N_OLD=1"), k_exp_down<<<dim3(LAT / 8, TK), 256, 0, K.st>>>(P, K.h, K.wsel, K.ey);
                k_exp_sum<<<(LAT + 255) / 256, 256, 0, K.st>>>(K.ey, K.latp);
                xchg(K, K.latp, LAT, K.latf);
                k_rms<<<1, 768, 0, K.st>>>(K.latf, b.rnorm, K.latn, LAT, eps);
                mv(K, b.lup, K.latn + LATC * c, K.part, 0, 1);
                xchg(K, K.part, N, K.full);
                k_hc_write<<<N / 256, 256, 0, K.st>>>(K.streams, b.hcf_m, b.hcf_w, K.full);
            }
            if (dump_layers && c == 0) {
                std::vector<float> s(HCS * N), row(HCS * N);
                CK(cudaMemcpyAsync(s.data(), K.streams, HCS * N * 4, cudaMemcpyDeviceToHost, K.st));
                CK(cudaStreamSynchronize(K.st));
                for (int i = 0; i < N; ++i)
                    for (int k = 0; k < HCS; ++k) row[i * HCS + k] = s[k * N + i];   // ggml: the stream fastest
                lay[il].insert(lay[il].end(), row.begin(), row.end());
            }
        }
        k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, K.head_r, K.out_norm, K.xa, eps);
        mv(K, K.out, K.xa, K.logits);
        argmax(K, K.logits, VH * c, K.am);
        CK(cudaMemcpyAsync(am[c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
        if (!dump.empty()) CK(cudaMemcpyAsync(hlog + (size_t) VH * c, K.logits, (size_t) VH * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
    }

    // ================================================================== phase 3 (19 Dec): the prompt read in chunks (Pf, m5n_pf.cuh)
    // Y[T][rows] (beta 0: =, 1: +=) = X[T][cols] (row stride ldx) . W^T through cuBLAS, W's BF16 rows widened to f32 in P.w32 first
    // 21 Dec (night), fast reading (M5N_PF_HALF=1; 0 = off: the FP32 path): the chunk's dense GEMMs in f16 (k_hgc, short sums; M5N_HG=0: cuBLAS Hgemm; f16 weights,
    // inputs, products and sums: the P100's double rate). fp32: this GEMM stays FP32 (the router and the indexer's query, whose picks
    // decide what is read). hgemm16: Y16[T][rows] = X . W^T in f16; with peer, in token slices as gemm_xchg's, each copied into the
    // other card's peer rows on P.cps while the next one computes (f16 sums cross as f16: half the bytes, nothing more rounded)
    int pf_half = 0;
    int hg = 2;        // M5N_HG: the fast read's dense GEMMs: 2 k_hgc (f16 sums of 128 columns, added up in f16), 3 k_hgc (added up in f32), 0 cuBLAS Hgemm (one f16 chain)
    int up64 = 1;      // M5N_UP64: its experts' UP in tiles of 64 picks (k_moe_up64, the same bits); 0 tiles of 32
    int dnr = 1;       // M5N_DNR: its experts' DOWN by row pairs (k_moe_dnr: skips single zero columns, sums of 512 columns); 0 k_moe_dnh0c
    int h_slice = 1024;   // the fewest tokens an f16 slice of an exchange has (nothing to keep bit for bit here)
    int pf_attnh = 1;  // M5N_PF_ATTNH: with M5N_PF_HALF, the chunk's attention through k_attn_H (0: k_attn_T4, f32)
    int pf_idxh = 1;   // M5N_PF_IDXH: ... its indexer scores through k_idx_score_H (0: T3, f32)
    int pf_moeh = 2;   // M5N_PF_MOEH: with M5N_PF_HALF, the chunk's experts in half2: 2 k_moe_half2, 1 k_moe_half (f32 sums every 8 blocks), 0 k_moe_gemm2 (f32)
    __half *h_w16[NC] = {}, *h_x16[NC] = {}, *h_y16[NC] = {}, *h_sd16[NC] = {};
    // the f16 buffers live in P.w32 (the f32 GEMMs' widened weights, twice the size of the f16 ones): h_w16 | h_x16 | h_y16, and
    // h_sd16 behind the first FSC rows of h_y16. The FP32 GEMMs left while reading fast (router, the indexer's query) widen small
    // matrices over h_w16's front, in stream order. h_sd16 is written by the other card between a MoE block's mixer exchange and
    // this card's next one: h_y16 then only holds su's FSC rows (gw's, read before that exchange, and the next gw's come after the join)
    void half_alloc(Card& K) {
        const int c = K.c;
        if (h_w16[c]) return;
        size_t mx = 0, mc = 0, mr = 0;
        for (const Block& b : K.B)
            for (const Mat16* m : {&b.gw, &b.gwo, &b.aw, &b.awo, &b.fu, &b.fd, &b.ldown, &b.lup, &b.su, &b.sd})
                mx = std::max(mx, (size_t) m->rows * m->cols), mc = std::max(mc, (size_t) m->cols), mr = std::max(mr, (size_t) m->rows);
        const size_t TC = (size_t) K.pf.TC, nx = TC * mc, ny = TC * std::max(mr, (size_t) FSC + N);
        __half* p = (__half*) K.pf.w32;
        if (mx + nx + ny > 2 * K.pf.w32_n && K.pf.pool) throw std::runtime_error("m5n: the read's f16 buffer");
        if (mx + nx + ny > 2 * K.pf.w32_n) CK(cudaMalloc((void**) &p, (mx + nx + ny) * 2));
        h_w16[c] = p, h_x16[c] = p + mx, h_y16[c] = p + mx + nx, h_sd16[c] = h_y16[c] + TC * FSC;
    }
    // 23 Dec, M5N_HG3: k_hg3, k_hgc<4, 1>'s bits with its operands in other register banks (bench/mb_pf3.cu, 125 W: 11.4 -> 12.0 TFLOPS)
    int hg3 = 1;
    template <class OUT>
    void hg_run(Card& K, const Mat16& W, const __half* x, int T, OUT* y, int ldy) {
        const dim3 g((T + 127) / 128, (W.rows + 127) / 128);
        if (hg == 2 && hg3 && W.cols % 64 == 0 && W.rows % 8 == 0 && ldy % 8 == 0) {
            if (W.fine) k_hg3<1, OUT, 1><<<g, 256, 0, K.st>>>(W.q, W.s, W.rows, W.cols, x, T, y, ldy);
            else k_hg3<1, OUT, 0><<<g, 256, 0, K.st>>>(W.q, W.s, W.rows, W.cols, x, T, y, ldy);
        } else if (hg == 2) k_hgc<4, 1, OUT><<<g, 256, 0, K.st>>>(W.q, W.s, W.rows, W.cols, x, T, y, ldy);
        else k_hgc<4, 2, OUT><<<g, 256, 0, K.st>>>(W.q, W.s, W.rows, W.cols, x, T, y, ldy);
    }
    void hgemm16(Card& K, const Mat16& W, const float* X, int ldx, int T, __half* Y16, __half* peer = nullptr) {
        Pf& P = K.pf;
        const int c = K.c, o = 1 - c;
        const size_t n = (size_t) W.rows * W.cols;
        const unsigned gb = (unsigned) std::min<size_t>((n + 255) / 256, 4096);
        const int own = hg >= 2 && W.q && W.cols % 32 == 0 ? hg : 0;
        if (own) {}   // (k_hgc reads the Q8_0 rows itself)
        else if (W.q) k_q8_f16<<<gb, 256, 0, K.st>>>(W.q, W.s, n, h_w16[c]);
        else k_bf16_f16<<<gb, 256, 0, K.st>>>(W.d, n, h_w16[c]);
        k_rows_f16<<<4096, 256, 0, K.st>>>(X, ldx, W.cols, T, h_x16[c]);
        const __half one = __float2half(1.f), zero = __float2half(0.f);
        const int S = peer && xs > 1 && T >= 2 * h_slice ? std::min(h_slice < 1024 ? 8 : std::min(xs, 8), T / h_slice) : 1, ts = (T + S - 1) / S;
        for (int s = 0; s < S; ++s) {
            const int t0 = s * ts, tn = std::min(ts, T - t0);
            if (tn <= 0) break;
            const __half* xt = h_x16[c] + (size_t) t0 * W.cols;
            __half* yt = Y16 + (size_t) t0 * W.rows;
            if (own) hg_run(K, W, xt, tn, yt, W.rows);
            else if (cublasHgemm(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, W.rows, tn, W.cols, &one, h_w16[c], W.cols, h_x16[c] + (size_t) t0 * W.cols, W.cols,
                            &zero, Y16 + (size_t) t0 * W.rows, W.rows) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("m5n: cublasHgemm failed");
            if (!peer) continue;
            CK(cudaEventRecord(P.ev_s[s], K.st));
            CK(cudaStreamWaitEvent(P.cps, P.ev_s[s], 0));
            CK(cudaMemcpyPeerAsync(peer + (size_t) t0 * W.rows, o, Y16 + (size_t) t0 * W.rows, c, (size_t) tn * W.rows * 2, P.cps));
        }
    }
    // P.part is about to be written again: this card's own copies out of it (P.cps) must be done (the exchange itself only waits
    // for the other card's; 21 Dec night: they always were, by milliseconds, but nothing guaranteed it)
    void part_free(Card& K) { CK(cudaStreamWaitEvent(K.st, K.pf.ev_cd, 0)); }
    // the end of an exchange whose copies ran on P.cps: both cards meet, K.st waits for the other card's; the buffer they landed in
    int xchg_meet(Card& K) {
        Pf& P = K.pf;
        const int o = 1 - K.c, b = (int) (P.xk % 2);
        CK(cudaEventRecord(P.ev_x[b], P.cps));
        CK(cudaEventRecord(P.ev_cd, P.cps));
        bar.wait(NC);
        CK(cudaStreamWaitEvent(K.st, M.cards[o].pf.ev_x[b], 0));
        ++P.xk;
        return b;
    }
    [[noreturn]] static void sgemm_failed(cublasStatus_t cs, int line) {
        const cudaError_t e = cudaGetLastError();
        throw std::runtime_error("m5n: cublasSgemm failed (status " + std::to_string((int) cs) + ", line " + std::to_string(line) + ", CUDA: " + cudaGetErrorName(e) + ")");
    }
    void gemm(Card& K, const Mat16& W, const float* X, int ldx, int T, float* Y, int ldy, float beta = 0.f, bool fp32 = false) {
        Pf& P = K.pf;
        const size_t n = (size_t) W.rows * W.cols;
        if (pf_half && !fp32) {
            half_alloc(K);
            if (hg >= 2 && W.q && W.cols % 32 == 0 && beta == 0.f && ldy % 4 == 0) {   // straight into the f32 rows
                k_rows_f16<<<4096, 256, 0, K.st>>>(X, ldx, W.cols, T, h_x16[K.c]);
                hg_run(K, W, h_x16[K.c], T, Y, ldy);
                return;
            }
            hgemm16(K, W, X, ldx, T, h_y16[K.c]);
            k_f16_acc<<<4096, 256, 0, K.st>>>(h_y16[K.c], W.rows, T, Y, ldy, beta);
            return;
        }
        if (W.q)   // 21 Dec: Q8_0 widened exactly (d * q)
            k_q8_f32<<<(unsigned) std::min<size_t>((n / 4 + 255) / 256, 4096), 256, 0, K.st>>>(W.q, W.s, n, P.w32);
        else
            k_bf16_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, K.st>>>(W.d, n, P.w32);
        const float one = 1.f;
        if (const cublasStatus_t cs = cublasSgemm(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, W.rows, T, W.cols, &one, P.w32, W.cols, X, ldx, &beta, Y, ldy); cs != CUBLAS_STATUS_SUCCESS)
                sgemm_failed(cs, __LINE__);
    }
    void gemm_f32(Card& K, const float* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy) {
        const float one = 1.f, zero = 0.f;
        if (const cublasStatus_t cs = cublasSgemm(K.pf.cb, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, W, cols, X, ldx, &zero, Y, ldy); cs != CUBLAS_STATUS_SUCCESS)
                sgemm_failed(cs, __LINE__);
    }
    // a chunk's exchange: this card's T x n floats into the other card's receive buffer (a peer copy), both cards meet on the host,
    // each stream waits for the other's copy; returns where the other card's partials landed on this card
    const float* xchg_pf(Card& K, const float* mine, int T, int n, bool lat) {
        Pf& P = K.pf;
        const int c = K.c, o = 1 - c, b = (int) (P.xk % 2);
        Card& O = M.cards[o];
        float* dst = lat ? O.pf.lrecv[b] : O.pf.recv[b];
        CK(cudaMemcpyPeerAsync(dst, o, mine, c, (size_t) T * n * 4, K.st));
        CK(cudaEventRecord(P.ev_x[b], K.st));
        bar.wait(NC);
        CK(cudaStreamWaitEvent(K.st, O.pf.ev_x[b], 0));
        ++P.xk;
        return lat ? P.lrecv[b] : P.recv[b];
    }
    // 21 Dec (late evening): the last GEMM before a chunk's exchange (Y = X . W^T + beta Y, Y rows of N: the part) in xs slices of
    // tokens, each slice copied into the other card's receive buffer on P.cps while the next slice computes (the exchange ran on
    // the compute stream after the whole GEMM: 4.5 s of a 48 s read of 33k tokens a card). Then as xchg_pf: both cards meet on the
    // host, each compute stream waits for the other's last copy. Every element is cuBLAS's sum for its row and token as before
    // (checked: the same logits). Returns where the other card's partials landed on this card
    int xs = 2;   // M5N_XS: slices of a chunk (1: one GEMM, then xchg_pf as before); 21 Dec: 2 (chunks of 2048) keeps the bits
    const float* gemm_xchg(Card& K, const Mat16& W, const float* X, int ldx, int T, float* Y, float beta) {
        part_free(K);
        if (xs <= 1 || T < 2 * 1024) {   // slices of 1024 tokens or more: cuBLAS takes the same kernel as for 2048 (the same bits; smaller ones differ)
            gemm(K, W, X, ldx, T, Y, N, beta);
            return xchg_pf(K, Y, T, N, false);
        }
        Pf& P = K.pf;
        const int c = K.c, o = 1 - c, b = (int) (P.xk % 2);
        Card& O = M.cards[o];
        float* dst = O.pf.recv[b];
        const size_t n = (size_t) W.rows * W.cols;
        if (W.q)
            k_q8_f32<<<(unsigned) std::min<size_t>((n / 4 + 255) / 256, 4096), 256, 0, K.st>>>(W.q, W.s, n, P.w32);
        else
            k_bf16_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, K.st>>>(W.d, n, P.w32);
        const int S = std::min({xs, 8, T / 1024}), ts = (T + S - 1) / S;
        const float one = 1.f;
        for (int s = 0; s < S; ++s) {
            const int t0 = s * ts, tn = std::min(ts, T - t0);
            if (tn <= 0) break;
            if (const cublasStatus_t cs = cublasSgemm(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, W.rows, tn, W.cols, &one, P.w32, W.cols, X + (size_t) t0 * ldx, ldx, &beta,
                            Y + (size_t) t0 * N, N); cs != CUBLAS_STATUS_SUCCESS)
                sgemm_failed(cs, __LINE__);
            CK(cudaEventRecord(P.ev_s[s], K.st));
            CK(cudaStreamWaitEvent(P.cps, P.ev_s[s], 0));
            CK(cudaMemcpyPeerAsync(dst + (size_t) t0 * N, o, Y + (size_t) t0 * N, c, (size_t) tn * N * 4, P.cps));
        }
        return P.recv[xchg_meet(K)];
    }
    // the next reads after block il for a chunk (into the chunk's rows)
    void next_reads_pf(Card& K, int il, HcRd& r1, HcRd& r2) {
        Pf& P = K.pf;
        r2 = HcRd{};
        if (il + 1 < M.nb) {
            const Block& n = K.B[il + 1];
            r1 = HcRd{n.hca_r, n.attn_norm, P.xa};
            if (n.moe) r2 = HcRd{n.hcm_r, n.pre_norm, P.xr};
        } else
            r1 = HcRd{K.head_r, K.out_norm, P.xa};
    }
    // a MoE block's experts for a chunk: the picks per expert on the host (the router's picks are the same on both cards), the
    // halves from VRAM slots where they are, the rest copied into staging (two halves of nstg, a copy overlapping the other half's
    // compute); each pick's output the token path's bits
    int pf_up = 8, pf_dn = 4;   // picks a tile of the chunk experts' kernels (fixed since the [pick][block][36] layout: 8 and 4)
    int pf_gemm = 2;   // the chunk's experts as a GEMM (1: k_moe_gemm, 2: k_moe_gemm2, the same bits, ~2x faster; 32 picks a tile; M5N_PF_GEMM=0: the token path's bits, k_exp_*_T)
    int gdp2 = 2;      // the chunk's GDP steps: 2 k_gdp_core_T3 (21 Dec: 2x faster, the same f32 sums in another order), 1 k_gdp_core_T2, 0 k_gdp_core_T (these two the same bits)
    int pf_zero = 1;       // M5N_PF_ZERO (22 Dec): the experts' DOWN skips the hidden units relu^2 left at 0 (86 % of them), the same bits; 0: all of them
    int pf_resfirst = 0;   // M5N_PF_RES=1: the chunk's resident experts first, in one launch (19 Dec night: 582 tok/s against 646, off)
    int attnT = 5;   // the chunk's attention: 5 two tiled matrix products (22 Dec, k_attn5_*: 3.5-4x faster, the same f32 sums in another order), 2 / 4 k_attn_T4 (heads a block), 0 k_attn_T
    int idx2 = 3;   // 3 (22 Dec): the chunk's indexer scores as a tiled matrix product (k_idx_score_T5: 1.6x faster, the same f32 sums in another order), 2 k_idx_score_T3 (21 Dec: a thread a key, no shuffles, 3.5x), 1 k_idx_score_T2 (IQB queries a key row), 0 k_idx_score_T; the same bits
    int tkl = 2;     // M5N_TKL: the chunk's top-ITOP lists: 2 k_topk_list_T2 (21 Dec: one pass over a sample's candidates), 1 k_topk_list_T; the same lists
    // M5N_IDXSPLIT (21 Dec): from this p0 on, each card scores and lists half of the chunk's tokens (card 0 the first half) and
    // copies its lists into the other card's; both cards computed every list the same way before (the same queries, keys and
    // kernels on both), so the lists and the bits stay. The copy comes before the attention that reads the lists; the attention's
    // join (xchg_pf) orders the next copy after the other card's attention. 0: every card all lists
    int idx_split = 8192;
    int pf_dn128 = 0;   // M5N_DN128=1: the chunk's DOWN experts with k_moe_gemm2<false, 128> (the same sums; 20 Dec: 648 tok/s either way, off)
    // warm: the last chunk of a prompt leaves its experts in the VRAM slots (copied from staging on the card), so the writing
    // after it starts with a warm cache as after a prompt read token by token
    int read_topk = TK, read_res = -1;   // M5N_READ_TOPK, M5N_READ_RES (lossy reading; see experts_pf)
    long rd_kept = 0, rd_all = 0;       // card 0: the picks kept / all while reading lossily
    // 23 Dec, M5N_RKEEP: which halves a read leaves in VRAM. A chunk of a few thousand tokens uses nearly every expert of a block, so by last use the
    // slots held every half of the last ~11 MoE blocks and none of the others: the writing after a read, and the next group or turn, copied nearly
    // all of the first 17 blocks' picks again. Now a block's halves are ranked by how often its last chunk picked them (a use rk_h tokens back
    // counts half); the first of each block stay (as many as the slots allow a block), the rest go first. Where a half is read from, not what: the same bits
    int rkeep = 1;
    float rk_h = 512.f;
    int rk_quota(const Card& K) const {   // halves a block may keep (lm_prefetch needs room for this block's and the next one's others)
        const int n = (int) K.lru.lru.size(), nb = std::max(3, M.nmoe);
        return std::max(TK, grp_nk[K.c] > 1 ? (n - 2 * NE) / (nb - 2) : n / nb);
    }
    int grp_nk[NC] = {1, 1};   // chunks of the group under way
    // score[e] > 0: used by the block's last chunk
    void rk_scores(const int* sel, int T, std::vector<float>& sc) const {
        sc.assign(NE, 0.f);
        const float q = exp2f(-1.f / rk_h);
        float w = 1.f;
        for (int t = T - 1; t >= 0; --t, w *= q)
            for (int k = 0; k < TK; ++k) sc[(size_t) sel[t * TK + k]] += w + 1e-20f;
    }
    // after a block's last chunk: its halves in VRAM in the order of their scores, the first quota of them kept (K.rk), the others the coldest
    void rk_layer(Card& K, const Block& b, const std::vector<float>& sc) {
        Lru& U = K.lru;
        const int Q = rk_quota(K);
        K.rk.resize((size_t) K.slots, -1);
        std::vector<std::pair<float, int>> v;   // (score, slot)
        int used = 0;
        for (int e = 0; e < NE; ++e) {
            used += sc[(size_t) e] > 0.f;
            auto f = U.slot_of.find(b.mi * NE + e);
            if (f != U.slot_of.end()) v.push_back({sc[(size_t) e], f->second});
        }
        std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        for (size_t i = 0; i < v.size(); ++i) {
            const int s = v[i].second;
            const bool use = v[i].first > 0.f;
            if (!use && used < Q) { K.rk[(size_t) s] = -1; continue; }   // (a short turn: what it did not use keeps its place)
            if (use && (int) i < Q) {
                K.rk[(size_t) s] = (int) i;
                U.lru.splice(U.lru.end(), U.lru, U.it[(size_t) s]);
            } else {   // the worst ends up the very first
                K.rk[(size_t) s] = -1;
                U.lru.splice(U.lru.begin(), U.lru, U.it[(size_t) s]);
            }
        }
    }
    // at the group's end: the kept halves of all blocks by their places, the best the most recent
    void rk_end(Card& K) {
        Lru& U = K.lru;
        if (K.rk.empty()) return;
        std::vector<std::pair<int, int>> v;
        for (const int s : U.lru)
            if (K.rk[(size_t) s] >= 0) v.push_back({K.rk[(size_t) s], s});
        std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        for (const auto& [r, s] : v) U.lru.splice(U.lru.end(), U.lru, U.it[(size_t) s]);
        K.rk.assign((size_t) K.slots, -1);
        K.host_dirty = K.mir_dirty = true;
    }
    void experts_pf(Card& K, const Block& b, int T, bool warm) {
        host_cache(K);
        Pf& P = K.pf;
        CK(cudaEventSynchronize(P.ev_sel));
        const int np = T * TK;
        static thread_local std::vector<int> cnt, pos;
        // 21 Dec (night), lossy reading only (both off by default: the exact path): M5N_READ_TOPK = k < TK keeps each token's first k
        // picks; M5N_READ_RES = r >= 0 keeps the picks whose half is in a VRAM slot and each token's first r others. The dropped
        // picks leave the GEMMs (their ey rows zero), the kept ones' weights are the router's over the kept picks only
        const bool lossy = read_topk < TK || read_res >= 0;
        if (lossy) {
            for (int t = 0; t < T; ++t) {
                int other = 0;
                for (int j = 0; j < TK; ++j) {
                    const int i = t * TK + j;
                    bool keep = j < read_topk;
                    if (keep && read_res >= 0 && !K.lru.slot_of.count(b.mi * NE + P.h_sel[i])) keep = other++ < read_res;
                    P.h_keep[i] = keep;
                    if (K.c == 0) rd_kept += keep, ++rd_all;
                }
            }
            CK(cudaMemcpyAsync(P.d_keep, P.h_keep, (size_t) np, cudaMemcpyHostToDevice, K.st));
            k_wsel_keep<<<(T + 127) / 128, 128, 0, K.st>>>(P.rl, P.sel, P.d_keep, M.wscale, T, P.wsel);
            CK(cudaMemsetAsync(P.ey, 0, (size_t) np * LAT * 4, K.st));
        }
        auto kept = [&](int i) { return !lossy || P.h_keep[i]; };
        cnt.assign(NE, 0);
        for (int i = 0; i < np; ++i)
            if (kept(i)) ++cnt[(size_t) P.h_sel[i]];
        std::vector<int> used;
        int nu = 0;
        P.h_ofs[0] = 0;
        pos.assign(NE, -1);
        for (int e = 0; e < NE; ++e)
            if (cnt[(size_t) e]) {
                pos[(size_t) e] = P.h_ofs[nu];
                P.h_ofs[nu + 1] = P.h_ofs[nu] + cnt[(size_t) e];
                used.push_back(e);
                ++nu;
            }
        for (int i = 0; i < np; ++i)
            if (kept(i)) P.h_rows[pos[(size_t) P.h_sel[i]]++] = i;   // picks in order within each expert
        if (lmpf_mi[K.c] == b.mi) {   // M5N_LM_PF: this block's halves copied ahead; their reads wait for the copies
            CK(cudaStreamWaitEvent(K.st, lmpf_ev[K.c], 0));
            lmpf_mi[K.c] = -1;
            lmpf_slots[K.c].clear();
        }
        // groups: up to nstg halves to copy each; a resident half goes with the group it falls in
        // (pf_resfirst, 19 Dec night: every resident half in group 0, which waits for no copy, then the copied ones nstg a group)
        struct G {
            std::vector<int> us;                       // the used experts (u) the group computes
            std::vector<std::pair<int, int>> copies;   // (expert, staging index)
        };
        std::vector<G> groups;
        G g{};
        if (pf_resfirst) {
            for (int u = 0; u < nu; ++u) {
                auto f = K.lru.slot_of.find(b.mi * NE + used[(size_t) u]);
                if (f != K.lru.slot_of.end()) P.h_base[u] = K.pool + (size_t) f->second * HALF_EXP, g.us.push_back(u);
            }
            groups.push_back(std::move(g));
            g = G{};
        }
        for (int u = 0; u < nu; ++u) {
            const int e = used[(size_t) u];
            auto f = K.lru.slot_of.find(b.mi * NE + e);
            if (f != K.lru.slot_of.end()) {
                if (pf_resfirst) continue;
                P.h_base[u] = K.pool + (size_t) f->second * HALF_EXP;
            } else {
                if ((int) g.copies.size() == P.nstg) {
                    groups.push_back(std::move(g));
                    g = G{};
                }
                const int half = (int) (groups.size() % 2);
                const int idx = (int) g.copies.size();
                P.h_base[u] = P.stg + ((size_t) half * P.nstg + idx) * HALF_EXP;
                g.copies.push_back({e, idx});
            }
            g.us.push_back(u);
        }
        groups.push_back(std::move(g));
        // warm: the copied halves take the coldest slots no resident half of this layer sits in, then every used half is the
        // most recent (the same decisions on both cards: the same picks, the same LRU)
        std::unordered_map<int, int> warm_dst;
        const bool ranked = warm && rkeep && K.rk_last;
        std::vector<float> score;
        std::vector<char> no_slot((size_t) nu, 0);
        if (ranked) {
            rk_scores(P.h_sel, T, score);
            const int Q = rk_quota(K);
            if (nu > Q) {   // the halves this block will not keep are not copied out of the staging
                std::vector<int> o((size_t) nu);
                for (int u = 0; u < nu; ++u) o[(size_t) u] = u;
                std::nth_element(o.begin(), o.begin() + Q, o.end(), [&](int x, int y) {
                    const float a = score[(size_t) used[(size_t) x]], c = score[(size_t) used[(size_t) y]];
                    return a > c || (a == c && x < y);
                });
                for (int i = Q; i < nu; ++i) no_slot[(size_t) o[(size_t) i]] = 1;
            }
        }
        if (warm) {
            Lru& U = K.lru;
            std::vector<char> keep((size_t) K.slots, 0);
            std::vector<int> mine((size_t) nu, -1);
            for (const int s : lmpf_slots[K.c]) keep[(size_t) s] = 1;   // (the next block's halves on their way: M5N_LM_PF)
            for (int u = 0; u < nu; ++u) {
                auto f = U.slot_of.find(b.mi * NE + used[(size_t) u]);
                if (f != U.slot_of.end()) keep[(size_t) f->second] = 1, mine[(size_t) u] = f->second;
            }
            auto it = U.lru.begin();
            for (int u = 0; u < nu; ++u) {
                if (mine[(size_t) u] >= 0 || no_slot[(size_t) u]) continue;
                while (it != U.lru.end() && keep[(size_t) *it]) ++it;
                if (it == U.lru.end()) break;
                const int s = *it++;
                keep[(size_t) s] = 1;
                mine[(size_t) u] = s;
                warm_dst[used[(size_t) u]] = s;
            }
            for (int u = 0; u < nu; ++u) {
                const int s = mine[(size_t) u];
                if (s < 0) continue;
                const int key = b.mi * NE + used[(size_t) u];
                if (U.owner[(size_t) s] != key) {
                    if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
                    U.owner[(size_t) s] = key;
                    U.slot_of[key] = s;
                }
                U.lru.erase(U.it[(size_t) s]);
                U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
            }
            if (ranked) rk_layer(K, b, score);
        }
        CK(cudaMemcpyAsync(P.d_base, P.h_base, (size_t) nu * sizeof(void*), cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_ofs, P.h_ofs, (size_t) (nu + 1) * 4, cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_rows, P.h_rows, (size_t) np * 4, cudaMemcpyHostToDevice, K.st));
        // tiles of 8 picks (up) and 4 (down) of each used expert, group by group
        std::vector<int> gtu(groups.size() + 1), gtd(groups.size() + 1), gtn(groups.size() + 1);
        int ntu = 0, ntd = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            gtu[gi] = ntu, gtd[gi] = ntd;
            for (const int u : groups[gi].us) {
                const int o = P.h_ofs[u], cn = P.h_ofs[u + 1] - o;
                {
                    const int tu = pf_gemm ? GBM : pf_up;
                    for (int f = 0; f < cn; f += tu) P.h_tup[ntu++] = PfTile{u, o + f, std::min(tu, cn - f), 0};
                }
                if (!pf_gemm)
                    for (int f = 0; f < cn; f += pf_dn) P.h_tdn[ntd++] = PfTile{u, o + f, std::min(pf_dn, cn - f), 0};
                else   // the fast read's UP: tiles of 64 picks first (k_moe_up64), what is left of an expert (32 or fewer) after them
                    for (int f = 0; f < cn && cn - f > G2M; f += G2W) P.h_tdn[ntd++] = PfTile{u, o + f, std::min(G2W, cn - f), 0};
            }
            gtn[gi] = ntd;
            if (pf_gemm)
                for (const int u : groups[gi].us) {
                    const int o = P.h_ofs[u], cn = P.h_ofs[u + 1] - o, r = cn % G2W;
                    if (r > 0 && r <= G2M) P.h_tdn[ntd++] = PfTile{u, o + cn - r, r, 0};
                }
        }
        gtu[groups.size()] = ntu, gtd[groups.size()] = ntd;
        CK(cudaMemcpyAsync(P.d_tup, P.h_tup, (size_t) ntu * sizeof(PfTile), cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_tdn, P.h_tdn, (size_t) ntd * sizeof(PfTile), cudaMemcpyHostToDevice, K.st));
        const PfExp E{P.d_base, P.d_ofs, P.d_rows};
        const bool mh = pf_half && pf_moeh && pf_gemm == 2;   // the experts in half2 pairs (the latents rounded once, UP's outputs f16)
        if (mh) {
            half_alloc(K);
            k_rows_f16<<<4096, 256, 0, K.st>>>(P.lat, LAT, LAT, T, h_x16[K.c]);
        }
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const G& x = groups[gi];
            const int half = (int) (gi % 2);
            CK(cudaStreamWaitEvent(K.cst, P.ev_use[half], 0));
            for (const auto& [e, idx] : x.copies)
                CK(cudaMemcpyAsync(P.stg + ((size_t) half * P.nstg + idx) * HALF_EXP, K.hexp + ((size_t) b.mi * NE + e) * HALF_EXP, HALF_EXP,
                                   cudaMemcpyHostToDevice, K.cst));
            CK(cudaEventRecord(P.ev_cp[half], K.cst));
            CK(cudaStreamWaitEvent(K.st, P.ev_cp[half], 0));
            const int nup = gtu[gi + 1] - gtu[gi], ndn = gtd[gi + 1] - gtd[gi];
            if (mh && pf_moeh == 2 && nup > 0) {
                if (up64) {
                    const int nw = gtn[gi] - gtd[gi], nn = gtd[gi + 1] - gtn[gi];
                    if (nw > 0) k_moe_up64<<<dim3(nw, FEC / G2N), 256, 0, K.st>>>(E, P.d_tdn, gtd[gi], h_x16[K.c], P.eh);
                    if (nn > 0) k_moe_half2<true><<<dim3(nn, FEC / G2N), 128, 0, K.st>>>(E, P.d_tdn, gtn[gi], h_x16[K.c], nullptr, P.eh);
                } else k_moe_half2<true><<<dim3(nup, FEC / G2N), 128, 0, K.st>>>(E, P.d_tup, gtu[gi], h_x16[K.c], nullptr, P.eh);
                if (dnr && pf_zero && g_dnc) k_moe_dnr<16><<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], (const __half*) P.eh, P.wsel, P.ey);
                else if (pf_zero && g_dnc) k_moe_dnh0c<0><<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], (const __half*) P.eh, P.wsel, P.ey);
                else if (pf_zero) k_moe_dnh0<<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], (const __half*) P.eh, P.wsel, P.ey);
                else rows_only("M5N_PF_ZERO=0"), k_moe_half2<false><<<dim3(nup, LAT / G2N), 128, 0, K.st>>>(E, P.d_tup, gtu[gi], (const __half*) P.eh, P.wsel, P.ey);
            } else if (mh && nup > 0) {
                rows_only("M5N_PF_MOEH=1");
                k_moe_half<true><<<dim3(nup, FEC / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], h_x16[K.c], nullptr, P.eh);
                k_moe_half<false><<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], (const __half*) P.eh, P.wsel, P.ey);
            } else if (pf_gemm == 2 && nup > 0) {
                static_assert(G2M == GBM, "k_moe_gemm2 takes k_moe_gemm's tiles");
                k_moe_gemm2<true><<<dim3(nup, FEC / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, nullptr, P.eh);
                if (pf_zero && g_dnc)
                    k_moe_dn0c<<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
                else if (rows_only("M5N_PF_ZERO=0"), pf_zero)
                    k_moe_dn0<<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
                else if (pf_dn128)
                    k_moe_gemm2<false, 128><<<dim3(nup, LAT / 128), 128, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
                else
                    k_moe_gemm2<false><<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
            } else if (pf_gemm && nup > 0) {
                rows_only("M5N_PF_GEMM=1");
                k_moe_gemm<true><<<dim3(nup, FEC / GBN), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, nullptr, P.eh);
                k_moe_gemm<false><<<dim3(nup, LAT / GBN), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
            } else if (nup > 0) {
                k_exp_up_T<8, 8><<<nup, 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, P.eh);
            }
            if (!pf_gemm && ndn > 0) {
                rows_only("M5N_PF_GEMM=0");
                k_exp_down_T<4, 8><<<ndn, 256, 4 * DNB * XP * 4, K.st>>>(E, P.d_tdn, gtd[gi], P.eh, P.wsel, P.ey);
            }
            for (const auto& [e, idx] : x.copies)   // warm: the staged half into its new slot, before the staging is reused
                if (warm_dst.count(e))
                    CK(cudaMemcpyAsync(K.pool + (size_t) warm_dst[e] * HALF_EXP, P.stg + ((size_t) half * P.nstg + idx) * HALF_EXP, HALF_EXP,
                                       cudaMemcpyDeviceToDevice, K.st));
            CK(cudaEventRecord(P.ev_use[half], K.st));
        }
    }
    // tokens p0 .. p0 + T of the conversation on card c (their embeddings in P.emb's host copy hembT); head: the last token's logits
    // and greedy next token (am[c]); the K/V rows, GDP states and conv states move on as after T single tokens
    float* hembT = nullptr;   // page-locked [TC][N]
    void chunk(int c, int p0, int T, bool head) {
        Card& K = M.cards[c];
        Pf& P = K.pf;
        CK(cudaSetDevice(c));
        chunk_start(K, hembT, T, P.st, P.xa, P.xr);
        K.rk_last = head, grp_nk[c] = 1;
        kv_read_from(K, p0, p0 + T);
        for (int il = 0; il < M.nb; ++il) chunk_layer(K, il, p0, T, head);
        if (head) chunk_head(K, P.xa, T);
        CK(cudaStreamSynchronize(K.st));
        kv_read_done(K);
        if (head && rkeep) rk_end(K);
    }
    // a chunk's embeddings (host rows e) to its HC streams st and its first block's reads xa, xr
    void chunk_start(Card& K, const float* e, int T, float* st, float* xa, float* xr) {
        Pf& P = K.pf;
        const float eps = M.eps_rms;
        CK(cudaMemcpyAsync(P.emb, e, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_start_T<<<T, 1024, 0, K.st>>>(P.emb, st, HcRd{K.B[0].hca_r, K.B[0].attn_norm, xa}, eps);
        if (K.B[0].moe) k_hc_read_T<<<T, 1024, 0, K.st>>>(st, HcRd{K.B[0].hcm_r, K.B[0].pre_norm, xr}, eps);
    }
    // the head over a chunk's last row of xa: the logits and the greedy next token (am[c])
    void chunk_head(Card& K, const float* xa, int T) {
        const int c = K.c;
        mv2(K, K.out, xa + (size_t) (T - 1) * N, K.logits);
        argmax(K, K.logits, VH * c, K.am);
        CK(cudaMemcpyAsync(am[c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
    }
    int gconv = 1;   // M5N_GCONV: a chunk's GDP convolution with its tokens side by side (22 Dec, k_gdp_conv_P: 4x faster, the same bits); 0: one after another
    void gdp_conv(Card& K, Block& b, int T) {
        Pf& P = K.pf;
        if (gconv && T >= 8) {
            k_gdp_conv_P<<<dim3((GCH_C + 255) / 256, (T + GCS - 1) / GCS), 256, 0, K.st>>>(P.gy, b.conv_w, b.conv_st, P.gc, T);
            k_gdp_conv_st<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(P.gy, b.conv_st, T);
        } else
            k_gdp_conv_T<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(P.gy, b.conv_w, b.conv_st, P.gc, T);
    }
    // 22 Dec (evening), the same bits: the router's picks and the latents are the same on both cards, so each computes them for half the
    // chunk's tokens and copies its rows over while the mixer runs (M5N_RSPLIT); chunk 0's picks are lm_prefetch's (M5N_RT_KEEP).
    // cuBLAS takes another kernel for these two products of 2,048 tokens or fewer (other last bits, 1e-6): M5N_RSPLIT=1 splits the fast read
    // only, the FP32 read keeps its bits; 2: both; 0: neither
    int rsplit = 1, rt_keep = 1;
    bool rsplit_on(int T) const { return (rsplit > 1 || (rsplit && pf_half)) && T >= 2048 && read_topk >= TK && read_res < 0; }
    struct RtKept { int mi = -1, T = 0; const float *xr = nullptr, *wsel = nullptr; const int *sel = nullptr, *h_sel = nullptr; } rtk[NC];
    void chunk_picks(Card& K, Block& b, int T, bool& split, bool& kept) {
        Pf& P = K.pf;
        const int c = K.c, o = 1 - c;
        const bool lossy = read_topk < TK || read_res >= 0;
        RtKept& R = rtk[c];
        kept = rt_keep && !lossy && R.mi == b.mi && R.xr == P.xr && R.T == T;
        split = rsplit_on(T);
        R.mi = -1;
        if (split) CK(cudaEventRecord(P.ev_rf, K.st));   // every read of the last chunk's picks and latents is queued before this
        const int m = (T / 2 + 127) / 128 * 128, ra = split && c ? m : 0, rb = split && !c ? m : T, n = rb - ra;
        if (kept) {
            if (R.sel != P.sel) {
                CK(cudaMemcpyAsync(P.sel, R.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToDevice, K.st));
                CK(cudaMemcpyAsync(P.wsel, R.wsel, (size_t) T * TK * 4, cudaMemcpyDeviceToDevice, K.st));
                std::memcpy(P.h_sel, R.h_sel, (size_t) T * TK * 4);
            }
            CK(cudaEventRecord(P.ev_sel, K.st));
        } else {
            const float* x = P.xr + (size_t) ra * N;
            float* rl = P.rl + (size_t) ra * NE;
            if (b.router16.d) gemm(K, b.router16, x, N, n, rl, NE, 0.f, true);
            else gemm_f32(K, b.router, NE, N, x, N, n, rl, NE);
            k_router_T<<<n, NE, 0, K.st>>>(rl, b.rbias, M.wscale, P.sel + (size_t) ra * TK, P.wsel + (size_t) ra * TK);
            if (!split) {
                CK(cudaMemcpyAsync(P.h_sel, P.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
                CK(cudaEventRecord(P.ev_sel, K.st));
            }
        }
        gemm(K, b.ldown, P.xr + (size_t) ra * N, N, n, P.lat + (size_t) ra * LAT, LAT);
        if (!split) return;
        Pf& O = M.cards[o].pf;
        CK(cudaEventRecord(P.ev_rh, K.st));
        bar.wait(NC);
        CK(cudaStreamWaitEvent(P.cps, P.ev_rh, 0));
        CK(cudaStreamWaitEvent(P.cps, O.ev_rf, 0));
        if (!kept) {
            CK(cudaMemcpyPeerAsync(O.sel + (size_t) ra * TK, o, P.sel + (size_t) ra * TK, c, (size_t) n * TK * 4, P.cps));
            CK(cudaMemcpyPeerAsync(O.wsel + (size_t) ra * TK, o, P.wsel + (size_t) ra * TK, c, (size_t) n * TK * 4, P.cps));
        }
        CK(cudaMemcpyPeerAsync(O.lat + (size_t) ra * LAT, o, P.lat + (size_t) ra * LAT, c, (size_t) n * LAT * 4, P.cps));
        CK(cudaEventRecord(P.ev_rx, P.cps));
    }
    void chunk_picks_meet(Card& K, int T, bool split, bool kept) {   // the other card's rows are here
        if (!split) return;
        Pf& P = K.pf;
        bar.wait(NC);
        CK(cudaStreamWaitEvent(K.st, M.cards[1 - K.c].pf.ev_rx, 0));
        if (kept) return;
        CK(cudaMemcpyAsync(P.h_sel, P.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaEventRecord(P.ev_sel, K.st));
    }
    // 23 Dec, M5N_GDPB: the chunk's GDP steps 8 tokens at a time (k_gdp_pre + k_gdp_core8): the same recurrence with its f32 sums in another order.
    // The coefficients lie in the attention blocks' rows (P.ay), free in a GDP block
    int gdpb = 0;
    void gdp_core(Card& K, const Block& b, int T) {
        Pf& P = K.pf;
        static_assert(GPRE * 4 * GHC / 8 <= AROWS_C, "k_gdp_pre's rows do not fit P.ay");
        const int T8 = T / 8 * 8;
        if (gdpb && T8) {
            k_gdp_pre<<<dim3(T8 / 8, GHC), 192, 0, K.st>>>(P.gc, P.gy, b.dtb, b.A, (float4*) P.ay, T8);
            k_gdp_core8<<<dim3(GHC, 4), 128, 0, K.st>>>(b.S, P.gc, (const float4*) P.ay, P.go, T8);
            if (T > T8)
                k_gdp_core_T3<<<dim3(GHC, 4), 128, 0, K.st>>>(b.S, P.gc + (size_t) T8 * GCH_C, P.gy + (size_t) T8 * GROWS_C, b.dtb, b.A, P.go + (size_t) T8 * GZ_C, T - T8);
        } else if (gdp2 == 2) k_gdp_core_T3<<<dim3(GHC, 4), 128, 0, K.st>>>(b.S, P.gc, P.gy, b.dtb, b.A, P.go, T);
        else if (gdp2) k_gdp_core_T2<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, P.gc, P.gy, b.dtb, b.A, P.go, T);
        else k_gdp_core_T<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, P.gc, P.gy, b.dtb, b.A, P.go, T);
    }
    // M5N_KVRAM, a read: it works on the whole rows of one attention block at a time, brought from RAM into a buffer (two arrays under the read's own
    // buffers) while the blocks before it run; its new rows go back to RAM behind the block's last chunk (card 0 copies the K rows, card 1 the V rows).
    // A next turn of up to kvr_max tokens takes the rows its lists name through the ring instead
    int kvr_max = 256, kvr_g = 8;
    int kv_have = 0;   // the conversation's positions (the serving side sets it before kv_need / kv_fit / a read)
    int kv_next(int il) const {
        for (++il; il < M.nb; ++il)
            if (M.cards[0].B[(size_t) il].kind == K_MQA) return il;
        return -1;
    }
    void kv_load(Card& K, int il) {   // block il's rows below the read's first position into the buffer, behind what kr.st holds
        Card::KvRead& R = K.kr;
        R.il = il, R.wait = true;
        if (R.p0 > 0) {
            CK(cudaMemcpyAsync(R.K, M.hK[(size_t) il], (size_t) R.p0 * HD * 2, cudaMemcpyHostToDevice, R.st));
            CK(cudaMemcpyAsync(R.V, M.hV[(size_t) il], (size_t) R.p0 * HD * 2, cudaMemcpyHostToDevice, R.st));
        }
        CK(cudaEventRecord(R.ld, R.st));
    }
    void kv_read_from(Card& K, int p0, int end) {   // a group of chunks p0 .. end starts
        if (!K.kv_ram) return;
        K.kr.p0 = p0, K.kr.end = end;
        if (!K.kr.ring) kv_load(K, kv_next(-1));
    }
    void kv_read_done(Card& K) {   // its last copies to RAM are there
        if (!K.kv_ram || K.kr.ring) return;
        CK(cudaStreamSynchronize(K.kr.st));
        K.kr.il = -1;
    }
    void kv_rows(Card& K, const Block& b, __half*& k, __half*& v) {
        if (!K.kv_ram) { k = b.K, v = b.V; return; }
        if (K.kr.ring) { k = b.dK, v = b.dV; return; }
        Card::KvRead& R = K.kr;
        const int il = (int) (&b - K.B.data());
        if (R.il != il) kv_load(K, il);
        if (R.wait) CK(cudaStreamWaitEvent(K.st, R.ld, 0));
        R.wait = false;
        k = R.K, v = R.V;
    }
    void kv_rows_done(Card& K, const Block& b, int at) {   // the block's chunks up to position `at` are queued
        Card::KvRead& R = K.kr;
        if (!K.kv_ram || R.ring || at < R.end) return;
        const int il = (int) (&b - K.B.data()), nx = kv_next(il);
        CK(cudaEventRecord(R.done, K.st));
        CK(cudaStreamWaitEvent(R.st, R.done, 0));
        const size_t o = (size_t) R.p0 * HD, n = (size_t) (R.end - R.p0) * HD * 2;
        if (K.c == 0) CK(cudaMemcpyAsync(M.hK[(size_t) il] + o, R.K + o, n, cudaMemcpyDeviceToHost, R.st));
        else CK(cudaMemcpyAsync(M.hV[(size_t) il] + o, R.V + o, n, cudaMemcpyDeviceToHost, R.st));
        if (nx >= 0) kv_load(K, nx);
    }
    // a chunk's router and mixer of block b up to the mixer's last GEMM: that matrix lw, its input lx, its row stride lld
    void chunk_mixer(Card& K, Block& b, int p0, int T, const Mat16*& lw, const float*& lx, int& lld) {
        Pf& P = K.pf;
        const int c = K.c;
        const float eps = M.eps_rms;
        bool rsp = false, rkp = false;
        if (b.moe) chunk_picks(K, b, T, rsp, rkp);
        if (b.kind == K_GDP) {
            gemm(K, b.gw, P.xa, N, T, P.gy, GROWS_C);
            gdp_conv(K, b, T);
            k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256, 0, K.st>>>(P.gc, 1e-6f);
            gdp_core(K, b, T);
            k_gdp_out_T<<<T, 32 * GHC, 0, K.st>>>(P.go, P.gy, b.snorm, P.gn, eps);
            lw = &b.gwo, lx = P.gn, lld = GZ_C;
        } else {
            gemm(K, b.aw, P.xa, N, T, P.ay, AROWS_C);
            __half *kK, *kV;   // the rows of all positions
            kv_rows(K, b, kK, kV);
            k_kv_T<<<T, 256, 0, K.st>>>(P.ay, kK, kV, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0, K.kv_ram ? b.tab : nullptr);
            if (p0 + T > ITOP) {   // the indexer for the tokens past ITOP positions
                float* iqx = P.xf;   // (free until the join below writes the FFN read)
                k_layernorm_T<<<T, 1024, 0, K.st>>>(P.xa, b.iqn_w, b.iqn_b, iqx, N, M.eps_ln);
                gemm(K, b.iqb, iqx, N, T, P.iq, IH * ID, 0.f, true);
                gemm_f32(K, b.iproj, IH, N, P.xa, N, T, P.iw, IH);
                int ra = std::max(0, ITOP - p0), rb = T;   // this card's rows of lists
                const bool split = idx_split > 0 && p0 >= idx_split && T - ra >= 2;
                if (split) (c == 0 ? rb : ra) = ra + (T - ra) / 2;
                for (int t0 = ra; t0 < rb; t0 += P.nq) {
                    const int nq = std::min(P.nq, rb - t0), nmax = p0 + t0 + nq;
                    if (idx2 == 3)
                        k_idx_score_T5<<<dim3((nmax + IK5 - 1) / IK5, (nq + IQ5 - 1) / IQ5), 256, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, nq, P.isc, P.ictx);
                    else if (pf_half && pf_idxh)
                        k_idx_score_H<<<dim3((nmax + IK3 - 1) / IK3, (nq + IQ3 - 1) / IQ3), IK3, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, nq, P.isc, P.ictx);
                    else if (idx2 == 2)
                        k_idx_score_T3<<<dim3((nmax + IK3 - 1) / IK3, (nq + IQ3 - 1) / IQ3), IK3, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, nq, P.isc, P.ictx);
                    else if (idx2)
                        k_idx_score_T2<<<dim3((nmax + 63) / 64, (nq + IQB - 1) / IQB), 256, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, nq, P.isc, P.ictx);
                    else
                        k_idx_score_T<<<dim3((nmax + 7) / 8, nq), 256, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, P.isc, P.ictx);
                    if (tkl == 2)
                        k_topk_list_T2<<<nq, 1024, 0, K.st>>>(P.isc, P.ictx, p0, t0, P.list, P.tkc);
                    else
                        k_topk_list_T<<<nq, 1024, 0, K.st>>>(P.isc, P.ictx, p0, t0, P.list);
                }
                if (split) {   // my rows into the other card's lists, then its rows here
                    const int o = 1 - c;
                    Card& O = M.cards[o];
                    CK(cudaMemcpyPeerAsync(O.pf.list + (size_t) ra * ITOP, o, P.list + (size_t) ra * ITOP, c, (size_t) (rb - ra) * ITOP * 4, K.st));
                    CK(cudaEventRecord(P.ev_l, K.st));
                    bar.wait(NC);
                    CK(cudaStreamWaitEvent(K.st, O.pf.ev_l, 0));
                }
            }
            const auto attn = [&](const __half* kk, const __half* kv, int t0, int tn) {   // tokens t0 .. t0 + tn over the rows kk, kv
                const float* ay = P.ay + (size_t) t0 * AROWS_C;
                const int* l = P.list + (size_t) t0 * ITOP;
                float* ao = P.ao + (size_t) t0 * QHC * HD;
                const int p = p0 + t0;
                if (attnT == 5) {   // (the scores in P.mix: free while a block's mixer is the attention)
                    float *const S = P.mix, *const sum = S + (size_t) tn * QHC * ITOP;
                    k_attn5_s<<<dim3(ITOP / A5K, tn), 128, 0, K.st>>>(ay, kk, l, p, 1.f / 16.f, S);
                    k_attn5_e<<<dim3(QHC, tn), 256, 0, K.st>>>(S, p, sum);
                    k_attn5_v<<<tn, 128, 0, K.st>>>(S, sum, kv, l, p, ao);
                } else if (pf_half && pf_attnh)
                    k_attn_H<<<tn, 256, 0, K.st>>>(ay, kk, kv, l, p, 1.f / 16.f, ao);
                else if (attnT == 4)
                    k_attn_T4<4><<<dim3(QHC / 4, tn), 256, 0, K.st>>>(ay, kk, kv, l, p, 1.f / 16.f, ao);
                else if (attnT == 2)
                    k_attn_T4<2><<<dim3(QHC / 2, tn), 256, 0, K.st>>>(ay, kk, kv, l, p, 1.f / 16.f, ao);
                else
                    k_attn_T<<<dim3(QHC, tn), 256, 0, K.st>>>(ay, kk, kv, l, p, 1.f / 16.f, ao);
            };
            if (K.kv_ram && K.kr.ring) {   // a short next turn: kvr_g tokens at a time through the ring (its free part widened to their lists)
                const int G = std::min(kvr_g, M.ring / ITOP - 1), F = G * ITOP;   // (F + ITOP <= the ring: k_row_map frees a list's worth behind the free part)
                k_ring_free<<<4, 256, 0, K.st>>>(b.tab, b.own, M.ring, F, b.rst);
                for (int t0 = 0; t0 < T; t0 += G) {
                    const int g = std::min(G, T - t0);
                    int* const l = P.list + (size_t) t0 * ITOP;
                    for (int i = 0; i < g; ++i) k_row_map<<<1, 1024, 0, K.st>>>(l + (size_t) i * ITOP, b.tab, b.own, M.ring, F, b.rst, l + (size_t) i * ITOP, K.imiss, i == 0);
                    k_row_in<<<g * ITOP / 4, 256, 0, K.st>>>(K.imiss, b.rst, b.dK, b.dV, b.K, b.V);
                    attn(b.K, b.V, t0, g);
                }
            } else
                attn(kK, kV, 0, T);
            kv_rows_done(K, b, p0 + T);
            lw = &b.awo, lx = P.ao, lld = QHC * HD;
        }
        if (b.moe) chunk_picks_meet(K, T, rsp, rkp);
    }
    // 22 Dec, M5N_LM_TAIL: the last block over a chunk whose output nobody reads (every chunk but the one with the prompt's last token):
    // only what later tokens need of it, its GDP / conv state or its K/V and indexer rows. The same kernels on the same rows: the same bits
    int lm_tail = 1;
    void chunk_state(Card& K, Block& b, int p0, int T) {
        Pf& P = K.pf;
        if (b.kind == K_GDP) {
            gemm(K, b.gw, P.xa, N, T, P.gy, GROWS_C);
            gdp_conv(K, b, T);
            k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256, 0, K.st>>>(P.gc, 1e-6f);
            gdp_core(K, b, T);
        } else {
            gemm(K, b.aw, P.xa, N, T, P.ay, AROWS_C);
            __half *kK, *kV;
            kv_rows(K, b, kK, kV);
            k_kv_T<<<T, 256, 0, K.st>>>(P.ay, kK, kV, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0, K.kv_ram ? b.tab : nullptr);
            kv_rows_done(K, b, p0 + T);
        }
    }
    // block il over a chunk (its HC streams and reads in P.st, P.xa, P.xr); warm: copied experts stay in VRAM slots
    void chunk_layer(Card& K, int il, int p0, int T, bool warm) {
        Pf& P = K.pf;
        const int c = K.c;
        const float eps = M.eps_rms;
        HcRd r1, r2;
        const Mat16* lw = nullptr;   // the mixer's last GEMM (its input lx, row stride lld): gemm_xchg once the reads are set
        const float* lx = nullptr;
        int lld = 0;
        {
            Block& b = K.B[il];
            chunk_mixer(K, b, p0, T, lw, lx, lld);
            if (b.dense || b.moe) r1 = HcRd{b.hcf_r, b.ffn_norm, P.xf}, r2 = HcRd{};
            else next_reads_pf(K, il, r1, r2);
            const float* th = nullptr;
            Card& O = M.cards[1 - c];
            __half *const pA = (__half*) P.part, *const pB = pA + (size_t) T * N;   // M5N_PF_HALF: the part's f16 addends
            if (pf_half) {
                half_alloc(K);
                part_free(K);
                hgemm16(K, *lw, lx, lld, T, pA, (__half*) O.pf.recv[P.xk % 2]);
                k_join_H<<<T, 1024, 0, K.st>>>(pA, nullptr, (const __half*) P.recv[xchg_meet(K)], nullptr, P.st, b.hca_m, b.hca_w, r1, r2, eps);
            } else {
                th = gemm_xchg(K, *lw, lx, lld, T, P.part, 0.f);
                k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hca_m, b.hca_w, r1, r2, eps);
            }
            if (b.dense) {
                gemm(K, b.fu, P.xf, N, T, P.sh, FDC);
                k_relu2c<<<4096, 256, 0, K.st>>>(P.sh, (size_t) T * FDC);
                next_reads_pf(K, il, r1, r2);
                if (pf_half) {
                    part_free(K);
                    hgemm16(K, b.fd, P.sh, FDC, T, pA, (__half*) O.pf.recv[P.xk % 2]);
                    k_join_H<<<T, 1024, 0, K.st>>>(pA, nullptr, (const __half*) P.recv[xchg_meet(K)], nullptr, P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                } else {
                    th = gemm_xchg(K, b.fd, P.sh, FDC, T, P.part, 0.f);
                    k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                }
            } else if (b.moe) {
                gemm(K, b.su, P.xf, N, T, P.sh, FSC);
                k_relu2c<<<4096, 256, 0, K.st>>>(P.sh, (size_t) T * FSC);
                // 21 Dec: the shared expert's down GEMM last, into the sliced exchange: part = latent_up, then += shared down
                // (acc + part where it was part + acc: one float addition either way)
                if (pf_half) {   // the shared expert's half crosses while the routed experts compute (h_sd16: read by the join
                    // below, written again only after the next block's exchange, which waits for that join)
                    part_free(K);
                    hgemm16(K, b.sd, P.sh, FSC, T, pA, h_sd16[1 - c]);
                }
                experts_pf(K, b, T, warm);
                k_lat_sum_T<<<T, LAT, 0, K.st>>>(P.ey, P.latp);
                th = xchg_pf(K, P.latp, T, LAT, true);
                k_lat_norm_T<<<T, LAT, 0, K.st>>>(P.latp, th, c, b.rnorm, P.latn, eps);
                next_reads_pf(K, il, r1, r2);
                if (pf_half) {
                    hgemm16(K, b.lup, P.latn + LATC * c, LAT, T, pB, (__half*) O.pf.recv[P.xk % 2]);
                    k_join_H<<<T, 1024, 0, K.st>>>(pA, pB, h_sd16[c], (const __half*) P.recv[xchg_meet(K)], P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                } else {
                    part_free(K);
                    gemm(K, b.lup, P.latn + LATC * c, LAT, T, P.part, N, 0.f);
                    th = gemm_xchg(K, b.sd, P.sh, FSC, T, P.part, 1.f);
                    k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                }
            }
        }
    }

    // ================================================================== 20 Dec (evening): the prompt layer by layer (M5N_LM)
    // A group of chunks goes through block il chunk by chunk before block il + 1: a block's experts are copied from the host once
    // a group (the first chunk's copies stay in VRAM slots, warm) instead of once a chunk. The same kernels on the same rows in
    // the same order within each block (GDP and conv states, K/V rows move on chunk by chunk as before): the same bits. Each chunk
    // keeps its HC streams and next reads (st, xa, xr: 5 rows of N a token) between blocks; chunk 0 in P's own, the others in a
    // run of expert slots borrowed from the pool's end for the group (their halves dropped, given back empty and coldest).
    // 21 Dec (night): how many chunks the next group takes of the rem left: lm, but the last two groups share what is left evenly
    // (17 chunks at lm 4: 4 4 4 3 2, not 4 4 4 4 1: a lone chunk has nothing to compute while its experts cross PCIe). M5N_LM_EVEN=0: lm
    int lm_even = 1;
    int lm_take(int rem) const {
        const int m = lm_room();
        return lm_even && rem > m && rem < 2 * m ? (rem + 1) / 2 : std::min(rem, m);
    }
    // the most chunks (up to lm) whose rows between blocks fit in half the slots left beside a long context's K/V rows
    int lm_room() const {
        const Card& K = M.cards[0];
        const int in = (int) K.lru.lru.size(), room = std::min(in / 2, K.slots - K.pf.held - K.kv_top);
        int m = lm;
        for (; m > 1; --m) {
            const size_t fl = (size_t) (m - 1) * 5 * K.pf.TC * N + (lm_pipe > 0 && m >= std::max(2, lm_pipe) ? pipe_floats(K.pf.TC) : 0);
            if ((int) ((fl * 4 + HALF_EXP - 1) / HALF_EXP) <= room) break;
        }
        return m;
    }
    // 23 Dec (night), M5N_KVGROW (default on): the context's K/V rows take expert slots only as the conversation grows. Their addresses are fixed
    // (kv_place), so no kernel and no captured graph knows of it; the bits are the same, only which halves are in VRAM differs.
    // kv_set(cap): rows below cap are in use from now on. The slots under them leave the Lru: the coldest halves of all are dropped, and a taken
    // slot with a warmer half hands it to a slot that loses a cold one (a copy within the card), as if the pool had always been smaller. Rows that
    // are no longer in use give their slots back, empty and the coldest. Both cards idle, no read under way
    const int kv_step = env("M5N_KV_STEP") ? std::max(256, atoi(env("M5N_KV_STEP")) / 256 * 256) : 4096;   // positions the rows grow by (a multiple of the score kernels' blocks)
    // M5N_KVRAM: a conversation of more than `ram_on` positions has its K/V rows in RAM; b.K / b.V then hold the ring cache, whose first content is the rows
    // that lay there (and back, when a shorter conversation follows)
    void kv_set(int cap) {
        const double t0 = now_s();
        const int was = M.cards[0].kv_cap;
        const bool ram = M.kvram && cap > M.ram_on;
        const int have = std::min({kv_have, was, cap});
        size_t moved = 0;
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            CK(cudaDeviceSynchronize());
            host_cache(K);
            Lru& U = K.lru;
            if (K.kv_ram && ram && cap < was)
                for (auto& b : K.B)
                    if (b.tab) k_ring_trim<<<16, 256, 0, K.st>>>(b.own, M.ring, cap);
            if (ram && !K.kv_ram && have > 0)   // the rows go to RAM (card 0 the K rows, card 1 the V rows), before anything moves into their slots
                for (int il = 0; il < M.nb; ++il)
                    if (const Block& b = K.B[(size_t) il]; b.kind == K_MQA)
                        CK(cudaMemcpyAsync((c ? M.hV : M.hK)[(size_t) il], c ? b.V : b.K, (size_t) have * HD * 2, cudaMemcpyDeviceToHost, K.st));
            const size_t ns = (size_t) K.slots;
            std::vector<char> off(ns, 0), in(ns, 0), mark(ns, 0);
            const auto rows = [&](const void* p, int dim, int cap) {
                const size_t lo = (size_t) ((const uint8_t*) p - K.pool), hi = lo + (size_t) cap * dim * 2;
                for (size_t s = lo / HALF_EXP; s * HALF_EXP < hi; ++s) off[s] = 1;
            };
            if (cap > 0)
                for (int il = 0; il < M.nb; ++il)
                    if (const Block& b = K.B[(size_t) il]; b.kind == K_MQA) {
                        rows(b.K, HD, ram ? M.ring : cap), rows(b.V, HD, ram ? M.ring : cap), rows(b.Ki, ID, cap);
                        if (ram) rows(b.tab, 2, cap);
                    }
            for (const int s : U.pend_list) U.pend[(size_t) s] = -1;
            U.pend_list.clear();
            for (const int s : U.lru) in[(size_t) s] = 1;
            for (int s = K.slots - 1; s >= 0; --s)
                if (K.off[(size_t) s] && !off[(size_t) s]) U.owner[(size_t) s] = -1, U.it[(size_t) s] = U.lru.insert(U.lru.begin(), s), in[(size_t) s] = 1;
            std::vector<int> take, dst;
            for (int s = 0; s < K.slots; ++s)
                if (off[(size_t) s] && !K.off[(size_t) s]) {
                    if (!in[(size_t) s]) throw std::runtime_error("m5n: the context grows while a read holds its slots");
                    take.push_back(s), mark[(size_t) s] = 1;
                }
            if (take.size() + (size_t) 2 * TK > U.lru.size()) throw std::runtime_error("m5n: no expert slots left for the context");
            size_t i = 0, j = 0;
            for (auto it = U.lru.begin(); it != U.lru.end() && i < take.size(); ++it, ++i)
                if (!mark[(size_t) *it]) dst.push_back(*it);
            i = 0;
            for (auto it = U.lru.begin(); it != U.lru.end(); ++i) {
                const auto at = it++;
                const int s = *at, key = U.owner[(size_t) s];
                if (i < take.size() || !mark[(size_t) s] || key < 0) continue;
                const int d = dst[j++];
                if (U.owner[(size_t) d] >= 0) U.slot_of.erase(U.owner[(size_t) d]);
                U.owner[(size_t) d] = key, U.slot_of[key] = d, U.owner[(size_t) s] = -1;
                U.lru.splice(at, U.lru, U.it[(size_t) d]);   // in its place among the uses
                CK(cudaMemcpyAsync(K.pool + (size_t) d * HALF_EXP, K.pool + (size_t) s * HALF_EXP, HALF_EXP, cudaMemcpyDeviceToDevice, K.st));
                ++moved;
            }
            for (const int s : take) {
                if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
                U.owner[(size_t) s] = -1;
                U.lru.erase(U.it[(size_t) s]);
            }
            for (int il = 0; il < M.nb && M.kvram; ++il) {
                const Block& b = K.B[(size_t) il];
                if (b.kind != K_MQA) continue;
                if (ram && !K.kv_ram) {   // the first rows stay as the ring's first ones
                    CK(cudaMemsetAsync(b.tab, 255, (size_t) cap * 4, K.st));
                    k_ring_start<<<16, 256, 0, K.st>>>(b.tab, b.own, M.ring, have, b.rst);
                } else if (ram && cap > was)
                    CK(cudaMemsetAsync(b.tab + was, 255, (size_t) (cap - was) * 4, K.st));
                else if (!ram && K.kv_ram && have > 0) {
                    CK(cudaMemcpyAsync(b.K, M.hK[(size_t) il], (size_t) have * HD * 2, cudaMemcpyHostToDevice, K.st));
                    CK(cudaMemcpyAsync(b.V, M.hV[(size_t) il], (size_t) have * HD * 2, cudaMemcpyHostToDevice, K.st));
                }
            }
            K.kv_ram = ram;
            CK(cudaStreamSynchronize(K.st));
            K.off.swap(off);
            K.kv_cap = cap, K.kv_top = 0;
            for (int s = 0; s < K.slots; ++s)
                if (K.off[(size_t) s]) K.kv_top = s + 1;
            K.host_dirty = K.mir_dirty = true;
        }
        std::fprintf(stderr, "m5n: the context's rows %d -> %d positions%s, %zu expert slots (%zu halves moved) in %.1f ms\n", was, cap,
                     ram ? " (K/V in RAM)" : "", M.cards[0].lru.lru.size(), moved / NC, (now_s() - t0) * 1e3);
    }
    void kv_need(int n) {   // the next pass writes rows below n
        if (M.kvgrow && n > M.cards[0].kv_cap && M.cards[0].kv_cap < M.ctx) kv_set(std::min(M.ctx, (n + kv_step - 1) / kv_step * kv_step));
    }
    void kv_fit(int n) {   // a prompt that ends at n: room for it and a start of the reply; a much shorter conversation than before gives slots back
        if (!M.kvgrow) return;
        const int cap = std::min(M.ctx, (n + kv_step / 4 + kv_step - 1) / kv_step * kv_step), now = M.cards[0].kv_cap;
        if (cap > now || cap + 2 * kv_step <= now || (M.kvram && (cap > M.ram_on) != (now > M.ram_on))) kv_set(cap);
    }
    void lru_empty(Card& K) {   // every slot empty (those under rows in use stay off)
        Lru& U = K.lru;
        U.slot_of.clear(), U.lru.clear(), U.init(K.slots);
        for (int s = 0; s < K.slots; ++s)
            if (K.off[(size_t) s]) U.lru.erase(U.it[(size_t) s]);
        K.host_dirty = K.mir_dirty = true;
    }
    int lm = 6;   // M5N_LM: the most chunks a group (1: chunk by chunk as before; 20 Dec cold reads at 125 W, chunks of 2048: 4k 551 -> 717, 33k 532 -> 642;
                  // 4 until 21 Dec night: 33k 725 -> 746 tok/s, fast reading 1,083 -> 1,125; 9: 750 and 1,142, but a stopped read ends only at a group's end;
                  // 22 Dec, chunks of 4096, 33k: 3 chunks 922 tok/s, 4 940, 6 980, 8 980 (M5N_PF_HALF 1,333, 1,383, 1,445, 1,445; that evening 6 and 9 chunks 1,487 both))
    // M5N_LM_PF (default on): after chunk 0 of a group runs block il, block il + 1's router input for chunk 0 is ready (the
    // shortcut read xr): its picks' halves not in VRAM go into the coldest slots on the copy stream while the group's other
    // chunks run block il; block il + 1's expert reads wait for them (lmpf_ev). Only where the halves are read from: the same bits.
    int lm_pf = 1;
    int run_copy = 1;   // M5N_RUN_COPY: halves next to each other in RAM and in their slots cross in one copy
    int lmpf_mi[NC] = {-1, -1};
    std::vector<int> lmpf_slots[NC];
    cudaEvent_t lmpf_ev[NC] = {}, lmpf_go[NC] = {};
    cudaStream_t lmpf_st[NC] = {};   // its own copy stream (a chunk's staging copies on cst do not queue behind it)
    void lm_prefetch(Card& K, int nl, int T) {
        Pf& P = K.pf;
        const int c = K.c;
        const Block& b = K.B[nl];
        if (!lmpf_ev[c]) {
            CK(cudaEventCreateWithFlags(&lmpf_ev[c], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&lmpf_go[c], cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&lmpf_st[c], cudaStreamNonBlocking));
        }
        const bool two = rsplit_on(T);   // (cuBLAS's bits depend on the number of tokens: chunk_picks' halves)
        const int m = two ? (T / 2 + 127) / 128 * 128 : T;
        for (int t0 = 0; t0 < T; t0 += m) {
            const int n = std::min(m, T - t0);
            if (b.router16.d) gemm(K, b.router16, P.xr + (size_t) t0 * N, N, n, P.rl + (size_t) t0 * NE, NE, 0.f, true);
            else gemm_f32(K, b.router, NE, N, P.xr + (size_t) t0 * N, N, n, P.rl + (size_t) t0 * NE, NE);
        }
        k_router_T<<<T, NE, 0, K.st>>>(P.rl, b.rbias, M.wscale, P.sel, P.wsel);
        CK(cudaMemcpyAsync(P.h_sel, P.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaEventRecord(lmpf_go[c], K.st));   // (also: every read of block il's halves so far is queued before this)
        CK(cudaEventSynchronize(lmpf_go[c]));
        host_cache(K);
        std::vector<char> want(NE, 0);
        for (int i = 0; i < T * TK; ++i) want[(size_t) P.h_sel[i]] = 1;
        Lru& U = K.lru;
        std::vector<char> keep((size_t) K.slots, 0);
        std::vector<int> miss;
        for (int e = 0; e < NE; ++e) {
            if (!want[(size_t) e]) continue;
            auto f = U.slot_of.find(b.mi * NE + e);
            if (f != U.slot_of.end()) {
                keep[(size_t) f->second] = 1;
                U.lru.erase(U.it[(size_t) f->second]);
                U.it[(size_t) f->second] = U.lru.insert(U.lru.end(), f->second);
            } else
                miss.push_back(e);
        }
        CK(cudaStreamWaitEvent(lmpf_st[c], lmpf_go[c], 0));
        auto it = U.lru.begin();
        int rs = -1, rk = 0, rn = 0;   // a run of neighbours, in VRAM and in RAM: one copy
        const auto flush = [&] {
            if (rn) CK(cudaMemcpyAsync(K.pool + (size_t) rs * HALF_EXP, K.hexp + (size_t) rk * HALF_EXP, (size_t) rn * HALF_EXP, cudaMemcpyHostToDevice, lmpf_st[c]));
            rn = 0;
        };
        for (const int e : miss) {
            while (it != U.lru.end() && keep[(size_t) *it]) ++it;
            if (it == U.lru.end()) break;
            const int s = *it++;
            keep[(size_t) s] = 1;
            const int key = b.mi * NE + e;
            if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
            U.owner[(size_t) s] = key;
            U.slot_of[key] = s;
            U.lru.erase(U.it[(size_t) s]);
            U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
            lmpf_slots[c].push_back(s);
            if (!(run_copy && rn && s == rs + rn && key == rk + rn)) flush(), rs = s, rk = key;
            ++rn;
        }
        flush();
        CK(cudaEventRecord(lmpf_ev[c], lmpf_st[c]));
        lmpf_mi[c] = b.mi;
    }
    float* hembG = nullptr;   // page-locked [hembG_n][N]
    size_t hembG_n = 0;
    int lm_borrow(Card& K, size_t bytes) {   // the slots at the pool's end for bytes; how many
        Lru& U = K.lru;
        const int k = (int) ((bytes + HALF_EXP - 1) / HALF_EXP);
        if (k <= 0) return 0;
        const int top = K.slots - K.pf.held;   // (the slots under a read's own buffers stay theirs)
        if (k > (int) U.lru.size() / 2 || top - k < K.kv_top) throw std::runtime_error("m5n: a read needs more than half the expert slots (a shorter context, or lower M5N_LM / M5N_CHUNK)");
        for (int s = top - k; s < top; ++s) {
            if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
            U.owner[(size_t) s] = -1;
            if (!U.pend.empty()) U.pend[(size_t) s] = -1;
            U.lru.erase(U.it[(size_t) s]);
        }
        U.pend_list.erase(std::remove_if(U.pend_list.begin(), U.pend_list.end(), [&](int s) { return s >= top - k && s < top; }), U.pend_list.end());
        K.host_dirty = K.mir_dirty = true;
        return k;
    }
    void lm_return(Card& K, int k) {   // the borrowed slots back, empty, the coldest
        Lru& U = K.lru;
        const int top = K.slots - K.pf.held;
        for (int s = top - 1; s >= top - k; --s) U.it[(size_t) s] = U.lru.insert(U.lru.begin(), s);
        K.host_dirty = K.mir_dirty = true;
    }
    // 22 Dec, M5N_PF_POOL: a chunk's buffers (~1.3 GiB for 4,096 tokens) are needed only while a prompt is read, so they are no longer allocated beside
    // the expert slots: a read borrows the pool's last slots for them (as many as its chunks need: a short next turn takes few) and gives
    // them back at its end, empty and the coldest. Writing has those slots for experts: +7 % of them (at 8k), the same bits
    struct ReadHold {
        Engine* E = nullptr;
        ReadHold(Engine& e, int n) : E(&e) { e.read_begin(n); }
        ~ReadHold() { E->read_end(); }
        ReadHold(const ReadHold&) = delete;
    };
    void read_begin(int n) {   // a read of n tokens starts (both cards idle)
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            Pf& P = K.pf;
            if (!P.pool || P.held) continue;
            CK(cudaSetDevice(c));
            CK(cudaDeviceSynchronize());   // (no copy into these slots is under way)
            const int TC = std::min(P.TCm, std::max(256, (n + 255) / 256 * 256));
            const int ic = M.kvgrow ? K.kv_cap : M.ctx;
            K.kr.ring = K.kv_ram && (attnT == 5 || (pf_half && pf_attnh)) && n <= kvr_max && kv_have >= ITOP;
            const size_t pb = pf_layout(K, ic, TC, pf_half != 0, nullptr), kb = K.kv_ram && !K.kr.ring ? (size_t) ic * HD * 2 : 0;
            const int k = lm_borrow(K, pb + 2 * kb);
            pf_layout(K, ic, TC, pf_half != 0, K.pool + (size_t) (K.slots - k) * HALF_EXP);
            if (kb) K.kr.K = (__half*) (K.pool + (size_t) (K.slots - k) * HALF_EXP + pb), K.kr.V = K.kr.K + (size_t) ic * HD;
            P.held = k;
            h_w16[c] = nullptr;   // (half_alloc: again from w32)
        }
    }
    void read_end() {
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            if (!K.pf.pool || !K.pf.held) continue;
            cudaSetDevice(c);
            cudaDeviceSynchronize();
            const int k = K.pf.held;
            K.pf.held = 0;
            lm_return(K, k);
        }
    }
    // block il's GDP state (S, then the conv state) into snapshot buffer buf at its place in copy_states' layout
    void snap_layer(Card& K, int buf, int il) {
        const size_t s = (size_t) GHC * GV * GK * 4, v = (size_t) GCH_C * 3 * 4;
        size_t off = 0;
        for (int i = 0; i < il; ++i)
            if (K.B[i].kind == K_GDP) off += s + v;
        uint8_t* p = (uint8_t*) K.snapbuf[(size_t) buf] + off;
        CK(cudaMemcpyAsync(p, K.B[il].S, s, cudaMemcpyDeviceToDevice, K.st));
        CK(cudaMemcpyAsync(p + s, K.B[il].conv_st, v, cudaMemcpyDeviceToDevice, K.st));
    }
    // 22 Dec, M5N_LM_PIPE (default: groups of 4 chunks or more): a group's chunk steps q = il * nk + j in four stages, so that the cards
    // exchange one chunk's sums while they compute another's (they waited ~2 s of a 32 s read for each other's copies):
    //   A(q)   router and mixer, its sums on their way (recvA)      B1(q)  join A; the FFN up to the routed experts, their sum (lrecv)
    //   B2(q)  the FFN's last GEMMs, their sums (recvD)              D(q)   join them: the chunk's streams and next reads
    // in the order A(q + 1), B2(q), B1(q + 1), D(q), on into the next block (A(il + 1, j) needs D(il, j), nk steps before). The same kernels
    // on the same rows, GDP / conv states and K/V rows in the chunks' order: the same bits. A block without a feed-forward part ends with its
    // B1. Receive buffers in pairs (q % 2): one is written again two steps later, by a stream that has waited (evA of step q + 1 or q + 2)
    // for a copy the reader sent after it had read the buffer
    struct Pipe {
        float *partA = nullptr, *partD = nullptr, *recvA[2] = {}, *recvD[2] = {};
        __half *partS[2] = {}, *sd[2] = {};
        float *rl = nullptr, *wsel = nullptr;   // the next block's router ahead (lm_prefetch) while a chunk's own picks wait in P's
        int *sel = nullptr, *h_sel = nullptr;
        cudaEvent_t evA[2]{}, evL[2]{}, evD[2]{}, evS[2]{}, go{};
    } pp[NC];
    int lm_pipe = 4;   // M5N_LM_PIPE: the fewest chunks of a group that go through the pipeline (0: none). 125 W, cold, the same bits: 33k 744 -> 774 tok/s, with M5N_PF_HALF 1109 -> 1160; 4k (3 chunks, the last of 102 tokens) loses 3-8 %
    size_t pipe_floats(int TC) const { return (size_t) (pf_half ? 5 : 6) * TC * N + (size_t) TC * (NE + 2 * TK); }   // (f16: 10 half rows of N a token)
    void pipe_init(Card& K, float* mem) {
        Pipe& Q = pp[K.c];
        const size_t r = (size_t) K.pf.TC * N;
        if (!Q.go) {
            for (cudaEvent_t* e : {&Q.evA[0], &Q.evA[1], &Q.evL[0], &Q.evL[1], &Q.evD[0], &Q.evD[1], &Q.evS[0], &Q.evS[1], &Q.go})
                CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            CK(cudaHostAlloc((void**) &Q.h_sel, (size_t) K.pf.TCm * TK * 4, cudaHostAllocPortable));
        }
        Q.rl = mem + (size_t) (pf_half ? 5 : 6) * r, Q.wsel = Q.rl + (size_t) K.pf.TC * NE, Q.sel = (int*) (Q.wsel + (size_t) K.pf.TC * TK);
        if (pf_half) {
            __half* h = (__half*) mem;
            Q.partA = (float*) h, Q.partD = (float*) (h + r), Q.partS[0] = h + 2 * r, Q.partS[1] = h + 3 * r;
            for (int i = 0; i < 2; ++i) Q.recvA[i] = (float*) (h + (4 + i) * r), Q.recvD[i] = (float*) (h + (6 + i) * r);
            Q.sd[0] = h + 8 * r, Q.sd[1] = h + 9 * r;
        } else {
            Q.partA = mem, Q.partD = mem + r;
            for (int i = 0; i < 2; ++i) Q.recvA[i] = mem + (2 + i) * r, Q.recvD[i] = mem + (4 + i) * r;
        }
    }
    // Y (this card's sums: = X . W^T, or += with beta 1) and its copy to dst on the other card, slice after slice on P.cps; ev: copied
    void send_gemm(Card& K, const Mat16& W, const float* X, int ldx, int T, float* Y, float beta, float* dst, cudaEvent_t ev) {
        Pf& P = K.pf;
        const int c = K.c, o = 1 - c;
        if (pf_half) {
            hgemm16(K, W, X, ldx, T, (__half*) Y, (__half*) dst);
            CK(cudaEventRecord(ev, P.cps));
            return;
        }
        const size_t n = (size_t) W.rows * W.cols;
        if (W.q) k_q8_f32<<<(unsigned) std::min<size_t>((n / 4 + 255) / 256, 4096), 256, 0, K.st>>>(W.q, W.s, n, P.w32);
        else k_bf16_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, K.st>>>(W.d, n, P.w32);
        const int S = xs <= 1 ? 1 : std::max(1, std::min({xs, 8, T / 1024})), ts = (T + S - 1) / S;   // (gemm_xchg's slices)
        const float one = 1.f;
        for (int i = 0; i < S; ++i) {
            const int t0 = i * ts, tn = std::min(ts, T - t0);
            if (tn <= 0) break;
            if (const cublasStatus_t cs = cublasSgemm(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, W.rows, tn, W.cols, &one, P.w32, W.cols, X + (size_t) t0 * ldx, ldx, &beta,
                            Y + (size_t) t0 * N, N); cs != CUBLAS_STATUS_SUCCESS)
                sgemm_failed(cs, __LINE__);
            CK(cudaEventRecord(P.ev_s[i], K.st));
            CK(cudaStreamWaitEvent(P.cps, P.ev_s[i], 0));
            CK(cudaMemcpyPeerAsync(dst + (size_t) t0 * N, o, Y + (size_t) t0 * N, c, (size_t) tn * N * 4, P.cps));
        }
        CK(cudaEventRecord(ev, P.cps));
    }
    // both cards have started the copy ev[c] stands for: K.st waits for the other card's
    void pipe_meet(Card& K, cudaEvent_t other) {
        bar.wait(NC);
        CK(cudaStreamWaitEvent(K.st, other, 0));
    }
    void pipe_A(Card& K, int il, int p0, int T, int q) {
        Pipe &Q = pp[K.c], &O = pp[1 - K.c];
        const Mat16* lw = nullptr;
        const float* lx = nullptr;
        int lld = 0;
        if (pf_half) half_alloc(K);
        chunk_mixer(K, K.B[il], p0, T, lw, lx, lld);
        CK(cudaStreamWaitEvent(K.st, Q.evA[(q + 1) & 1], 0));   // (step q - 1's copies out of partA done)
        send_gemm(K, *lw, lx, lld, T, Q.partA, 0.f, O.recvA[q & 1], Q.evA[q & 1]);
    }
    void pipe_B1(Card& K, int il, int T, int q) {
        Pf& P = K.pf;
        Pipe &Q = pp[K.c], &O = pp[1 - K.c];
        Block& b = K.B[il];
        const int c = K.c, o = 1 - c, h = q & 1;
        const float eps = M.eps_rms;
        HcRd r1{b.hcf_r, b.ffn_norm, P.xf}, r2{};
        const bool ffn = b.dense || b.moe;
        if (!ffn) next_reads_pf(K, il, r1, r2);   // (a block that is its mixer only: this join ends it, no B2 and no D)
        pipe_meet(K, O.evA[h]);
        if (pf_half) k_join_H<<<T, 1024, 0, K.st>>>((const __half*) Q.partA, nullptr, (const __half*) Q.recvA[h], nullptr, P.st, b.hca_m, b.hca_w, r1, r2, eps);
        else k_join_T<<<T, 1024, 0, K.st>>>(Q.partA, Q.recvA[h], c, P.st, b.hca_m, b.hca_w, r1, r2, eps);
        if (!ffn) return;
        const int F = b.dense ? FDC : FSC;
        gemm(K, b.dense ? b.fu : b.su, P.xf, N, T, P.sh, F);
        k_relu2c<<<4096, 256, 0, K.st>>>(P.sh, (size_t) T * F);
        if (b.dense) return;
        if (pf_half) {   // the shared expert's sums cross while the routed experts compute
            CK(cudaStreamWaitEvent(K.st, Q.evS[h], 0));
            hgemm16(K, b.sd, P.sh, FSC, T, Q.partS[h], O.sd[h]);
            CK(cudaEventRecord(Q.evS[h], P.cps));
        }
        experts_pf(K, b, T, true);
        CK(cudaStreamWaitEvent(K.st, Q.evL[1 - h], 0));   // (the last copy out of latp done)
        k_lat_sum_T<<<T, LAT, 0, K.st>>>(P.ey, P.latp);
        CK(cudaEventRecord(Q.go, K.st));
        CK(cudaStreamWaitEvent(P.cps, Q.go, 0));
        CK(cudaMemcpyPeerAsync(M.cards[o].pf.lrecv[h], o, P.latp, c, (size_t) T * LAT * 4, P.cps));
        CK(cudaEventRecord(Q.evL[h], P.cps));
    }
    void pipe_B2(Card& K, int il, int T, int q) {
        Pf& P = K.pf;
        Pipe &Q = pp[K.c], &O = pp[1 - K.c];
        Block& b = K.B[il];
        const int c = K.c, h = q & 1;
        if (!b.dense && !b.moe) return;
        if (b.dense) {
            CK(cudaStreamWaitEvent(K.st, Q.evD[1 - h], 0));
            send_gemm(K, b.fd, P.sh, FDC, T, Q.partD, 0.f, O.recvD[h], Q.evD[h]);
            return;
        }
        pipe_meet(K, O.evL[h]);
        k_lat_norm_T<<<T, LAT, 0, K.st>>>(P.latp, P.lrecv[h], c, b.rnorm, P.latn, M.eps_rms);
        CK(cudaStreamWaitEvent(K.st, Q.evD[1 - h], 0));
        if (pf_half) {
            send_gemm(K, b.lup, P.latn + LATC * c, LAT, T, Q.partD, 0.f, O.recvD[h], Q.evD[h]);
        } else {
            gemm(K, b.lup, P.latn + LATC * c, LAT, T, Q.partD, N, 0.f);
            send_gemm(K, b.sd, P.sh, FSC, T, Q.partD, 1.f, O.recvD[h], Q.evD[h]);
        }
    }
    void pipe_D(Card& K, int il, int T, int q) {
        Pf& P = K.pf;
        Pipe &Q = pp[K.c], &O = pp[1 - K.c];
        Block& b = K.B[il];
        const int c = K.c, h = q & 1;
        if (!b.dense && !b.moe) return;
        HcRd r1, r2;
        next_reads_pf(K, il, r1, r2);
        pipe_meet(K, O.evD[h]);   // (the shared expert's sums went before these on the same copy stream)
        if (!pf_half) k_join_T<<<T, 1024, 0, K.st>>>(Q.partD, Q.recvD[h], c, P.st, b.hcf_m, b.hcf_w, r1, r2, M.eps_rms);
        else if (b.dense) k_join_H<<<T, 1024, 0, K.st>>>((const __half*) Q.partD, nullptr, (const __half*) Q.recvD[h], nullptr, P.st, b.hcf_m, b.hcf_w, r1, r2, M.eps_rms);
        else k_join_H<<<T, 1024, 0, K.st>>>(Q.partS[h], (const __half*) Q.partD, Q.sd[h], (const __half*) Q.recvD[h], P.st, b.hcf_m, b.hcf_w, r1, r2, M.eps_rms);
    }
    // chunks of lengths Ts[0 .. nk) from p0 on card c (their embeddings in hembG, TC rows apart)
    void group(int c, int p0, const int* Ts, int nk, bool head, const std::function<void(int, int)>& layer_done,
               const std::vector<std::pair<int, int>>* gs = nullptr) {
        Card& K = M.cards[c];
        Pf& P = K.pf;
        CK(cudaSetDevice(c));
        const size_t per = (size_t) 5 * P.TC * N;   // st (HCS rows), xa, xr
        grp_nk[c] = nk;
        const bool pipe = lm_pipe > 0 && nk >= std::max(2, lm_pipe);
        const int k = lm_borrow(K, ((size_t) (nk - 1) * per + (pipe ? pipe_floats(P.TC) : 0)) * 4);
        float* const st0 = P.st, *const xa0 = P.xa, *const xr0 = P.xr;
        float* base = (float*) (K.pool + (size_t) (K.slots - P.held - k) * HALF_EXP);
        std::vector<float*> st(nk), xa(nk), xr(nk);
        std::vector<int> p(nk);
        for (int j = 0, q = p0; j < nk; q += Ts[j], ++j) {
            p[j] = q;
            if (j == 0) st[j] = st0, xa[j] = xa0, xr[j] = xr0;
            else {
                float* b = base + (size_t) (j - 1) * per;
                st[j] = b, xa[j] = b + (size_t) HCS * P.TC * N, xr[j] = b + (size_t) (HCS + 1) * P.TC * N;
            }
            chunk_start(K, hembG + (size_t) j * P.TC * N, Ts[j], st[j], xa[j], xr[j]);
        }
        kv_read_from(K, p0, p[nk - 1] + Ts[nk - 1]);
        rtk[c].mi = -1;
        if (lm_pf && nk > 1 && K.B[0].moe) lm_prefetch(K, 0, Ts[0]), rtk[c] = {K.B[0].mi, Ts[0], P.xr, P.wsel, P.sel, P.h_sel};   // (block 0: chunk 0's read xr is P.xr)
        const auto tail = [&](int il, int j) { return lm_tail && il == M.nb - 1 && !(head && j == nk - 1); };
        const auto pf_next = [&](int il) { return lm_pf && nk > 1 && il + 1 < M.nb && K.B[il + 1].moe && (head || !lm_tail || il + 1 < M.nb - 1); };
        if (pipe) {
            pipe_init(K, base + (size_t) (nk - 1) * per);
            bar.wait(NC);   // (both cards' buffers set)
            const int nq = M.nb * nk;
            auto at = [&](int q) {   // chunk step q's rows
                const int j = q % nk;
                P.st = st[j], P.xa = xa[j], P.xr = xr[j];
                return j;
            };
            auto A = [&](int q) {
                const int il = q / nk, j = at(q);
                if (tail(il, j)) chunk_state(K, K.B[il], p[j], Ts[j]);
                else {
                    if (q > 0 && tail((q - 1) / nk, (q - 1) % nk))   // the step before made no copies: wait for the last ones of both parities
                        for (int h = 0; h < 2; ++h)
                            for (cudaEvent_t ev : {pp[c].evA[h], pp[c].evL[h], pp[c].evD[h], pp[c].evS[h]}) CK(cudaStreamWaitEvent(K.st, ev, 0));
                    pipe_A(K, il, p[j], Ts[j], q);
                }
                if (gs && K.B[il].kind == K_GDP)   // a snapshot at this chunk's end: block il's state after it
                    for (const auto& [jj, buf] : *gs)
                        if (jj == j) snap_layer(K, buf, il);
            };
            auto D = [&](int q) {
                const int il = q / nk, j = at(q);
                if (!tail(il, j)) pipe_D(K, il, Ts[j], q);
                if (j == 0 && pf_next(il)) {
                    Pipe& Q = pp[c];
                    auto swp = [&] { std::swap(P.rl, Q.rl), std::swap(P.wsel, Q.wsel), std::swap(P.sel, Q.sel), std::swap(P.h_sel, Q.h_sel); };
                    swp();
                    lm_prefetch(K, il + 1, Ts[0]);
                    swp();
                    rtk[c] = {K.B[il + 1].mi, Ts[0], P.xr, Q.wsel, Q.sel, Q.h_sel};
                }
                if (j == nk - 1 && c == 0 && layer_done) layer_done(il, nk);
            };
            A(0);
            K.rk_last = nk == 1;
            pipe_B1(K, 0, Ts[at(0)], 0);
            for (int q = 0; q < nq; ++q) {
                const bool more = q + 1 < nq, early = q % nk == 0 && nk < 4;   // (few chunks: the next block's halves start to cross sooner)
                if (more) A(q + 1);
                if (!tail(q / nk, q % nk)) pipe_B2(K, q / nk, Ts[at(q)], q);
                if (early) D(q);
                K.rk_last = (q + 1) % nk == nk - 1;
                if (more && !tail((q + 1) / nk, (q + 1) % nk)) pipe_B1(K, (q + 1) / nk, Ts[at(q + 1)], q + 1);
                if (!early) D(q);
            }
        } else
        for (int il = 0; il < M.nb; ++il) {
            for (int j = 0; j < nk; ++j) {
                P.st = st[j], P.xa = xa[j], P.xr = xr[j];
                if (tail(il, j)) chunk_state(K, K.B[il], p[j], Ts[j]);
                else K.rk_last = j == nk - 1, chunk_layer(K, il, p[j], Ts[j], true);
                if (gs && K.B[il].kind == K_GDP)   // a snapshot at this chunk's end: block il's state after it
                    for (const auto& [jj, buf] : *gs)
                        if (jj == j) snap_layer(K, buf, il);
                if (j == 0 && pf_next(il)) lm_prefetch(K, il + 1, Ts[0]);
            }
            if (c == 0 && layer_done) layer_done(il, nk);   // (progress; the card's queue runs on)
        }
        P.st = st0, P.xa = xa0, P.xr = xr0;
        if (nk > 1 && (head || !lm_tail))   // the last chunk's reads where chunk_logits and the head look (P.xa)
            CK(cudaMemcpyAsync(P.xa, xa[nk - 1], (size_t) Ts[nk - 1] * N * 4, cudaMemcpyDeviceToDevice, K.st));
        if (head) chunk_head(K, P.xa, Ts[nk - 1]);
        CK(cudaStreamSynchronize(K.st));
        kv_read_done(K);
        if (rkeep) rk_end(K);
        lm_return(K, k);
    }
    // both cards; the next greedy token after the last chunk (head) or -1
    int run_group(const int* toks, int p0, const int* Ts, int nk, bool head, const std::function<void(int, int)>& layer_done = nullptr,
                  const std::vector<std::pair<int, int>>* gs = nullptr) {
        const int TC = M.cards[0].pf.TC;
        if (hembG_n < (size_t) nk * TC) {
            if (hembG) CK(cudaFreeHost(hembG));
            hembG_n = (size_t) nk * TC;
            CK(cudaHostAlloc((void**) &hembG, hembG_n * N * 4, cudaHostAllocPortable));
        }
        for (int j = 0, i = 0; j < nk; i += Ts[j], ++j)
            for (int t = 0; t < Ts[j]; ++t) emb_row(toks[i + t], p0 + i + t, hembG + ((size_t) j * TC + t) * N);
        g_pool.both([&](int c) { group(c, p0, Ts, nk, head, layer_done, gs); });
        return head ? (am[0][0] >= am[1][0] ? f2i(am[0][1]) : f2i(am[1][1])) : -1;
    }
    // tokens t0 .. t0 + n of the last chunk: rec[3 t] = -log p of next[t], the top token, the next token (the test CLI's M5N_NLL; the head in
    // f32 by slices of rows, the scratch of the chunk's own GEMMs)
    void chunk_nll(int t0, int n, const int* next, float* rec) {
        static NllRec h[NC][1024];
        constexpr int R = 8192;
        for (int at = 0; at < n; at += 1024) {
            const int tn = std::min(1024, n - at);
            g_pool.both([&](int c) {
                Card& K = M.cards[c];
                static NllRec* d[NC] = {};
                static int* dn[NC] = {};
                if (!d[c]) { CK(cudaMalloc((void**) &d[c], sizeof(NllRec) * 1024)); CK(cudaMalloc((void**) &dn[c], 4096)); }
                CK(cudaMemcpy(dn[c], next + at, (size_t) tn * 4, cudaMemcpyHostToDevice));
                const float one = 1.f, zero = 0.f;
                for (int r = 0; r < VH; r += R) {
                    const size_t nw = (size_t) R * N, o = (size_t) r * N;
                    if (K.out.q) k_q8_f32<<<4096, 256, 0, K.st>>>(K.out.q + o, K.out.s + o / 32, nw, K.pf.w32);
                    else k_bf16_f32<<<4096, 256, 0, K.st>>>(K.out.d + o, nw, K.pf.w32);
                    if (const cublasStatus_t cs = cublasSgemm(K.pf.cb, CUBLAS_OP_T, CUBLAS_OP_N, R, tn, N, &one, K.pf.w32, N, K.pf.xa + (size_t) (t0 + at) * N, N, &zero, K.pf.sh, R);
                        cs != CUBLAS_STATUS_SUCCESS) sgemm_failed(cs, __LINE__);
                    k_nll<<<tn, 256, 0, K.st>>>(K.pf.sh, R, VH * c + r, dn[c], d[c], r == 0);
                }
                CK(cudaMemcpyAsync(h[c], d[c], sizeof(NllRec) * tn, cudaMemcpyDeviceToHost, K.st));
                CK(cudaStreamSynchronize(K.st));
            });
            for (int t = 0; t < tn; ++t) {
                const NllRec &a = h[0][t], &b = h[1][t];
                float* q = rec + 3 * (at + t);
                q[0] = (float) (std::log(a.z + b.z) - (double) (a.pad ? a.ln : b.ln)), q[1] = (float) (a.mx >= b.mx ? a.top : b.top), q[2] = (float) next[at + t];
            }
        }
    }
    // a chunk's token t's logits (both halves into hlog; the test CLI's prompt logits)
    void chunk_logits(int t) {
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            mv2(K, K.out, K.pf.xa + (size_t) t * N, K.logits);
            CK(cudaMemcpyAsync(hlog + (size_t) VH * c, K.logits, (size_t) VH * 4, cudaMemcpyDeviceToHost, K.st));
            CK(cudaStreamSynchronize(K.st));
        }
    }
    // 20 Dec: pictures (the serving side's GENI). A token id at or above IMAGE_TOK is a picture's cell: its input vector is the
    // encoder's row for that position (m5n_vis: Pixtral-style rows, [IMG_BREAK] rows included), not a row of the token table
    std::vector<q4e::Image> imgs;
    // token tok at conversation position pos as the f32 input vector d
    void emb_row(int tok, int pos, float* d) const {
        if (tok >= q4e::IMAGE_TOK) {
            for (const q4e::Image& im : imgs)
                if (pos >= im.cell && pos < im.cell + im.n) {
                    if (!im.rows) break;
                    std::memcpy(d, im.rows + (size_t) (pos - im.cell) * N, (size_t) N * 4);
                    return;
                }
            throw std::runtime_error("m5n: picture cell at " + std::to_string(pos) + " without its row");
        }
        if (tok < 0 || tok >= VOCAB) throw std::runtime_error("m5n: token " + std::to_string(tok) + " outside the vocabulary");
        M.emb_f32(tok, d);
    }
    void set_chunk_emb(const int* toks, int p0, int T) {
        for (int t = 0; t < T; ++t) emb_row(toks[t], p0 + t, hembT + (size_t) t * N);
    }
    // both cards read toks[0 .. T) at positions p0 ..; the next greedy token after the last (head) or -1
    int run_chunk(const int* toks, int p0, int T, bool head) {
        set_chunk_emb(toks, p0, T);
        g_pool.both([&](int c) { chunk(c, p0, T, head); });
        return head ? (am[0][0] >= am[1][0] ? f2i(am[0][1]) : f2i(am[1][1])) : -1;
    }

    // ================================================================== phase 4 (19 Dec): verify windows (Win, m5n_win.cuh)
    float* hembW = nullptr;      // page-locked [TWMAX][N]: a window's embeddings
    float amw[NC][TWMAX][2] = {};
    int mvt_sh_max = env("M5N_MVT_SH") ? atoi(env("M5N_MVT_SH")) : 0;   // 19 Dec: through the read-only cache, unrolled, was faster (101.8 vs 89.6)
    // y[t] (+)= W . x[t] for t < T, the token path's bits (k_mvT); RPW by rows as mv2
    void mvT(Card& K, const Mat16& m, const float* x, int ldx, int T, float* y, int ldy, int act = 0, int acc = 0, cudaStream_t s = nullptr) {
        if (!s) s = K.st;
        const int rpw = m.rows >= mv_big ? 4 : m.rows >= mv_mid ? 2 : 1;
        const int g = (m.rows + 8 * rpw - 1) / (8 * rpw);
        if (m.q) {   // 21 Dec: Q8_0 rows (k_mvTq: each vector the token path's Q8_0 bits); 4 rows a warp for T <= 2 from mvq_mid rows, else 2
            if (mvs && (T == 1 ? mvs_run<1>(m, x, ldx, y, ldy, act, acc, s) : T == 2 ? mvs_run<2>(m, x, ldx, y, ldy, act, acc, s)
                        : T == 3 ? mvs_run<3>(m, x, ldx, y, ldy, act, acc, s) : mvs_run<4>(m, x, ldx, y, ldy, act, acc, s))) return;
            const int rq = m.rows >= mvq_mid ? mvtq_r : 2, gq = (m.rows + 8 * rq - 1) / (8 * rq);
#define M5N_MVTQ(TT) do { if (rq == 4) k_mvTq<TT, 4><<<gq, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc); \
                          else k_mvTq<TT, 2><<<gq, 256, 0, s>>>(m.q, m.s, m.cols, m.rows, x, ldx, y, ldy, act, acc); } while (0)
            switch (T) {
                case 1: M5N_MVTQ(1); break;
                case 2: M5N_MVTQ(2); break;
                case 3: M5N_MVTQ(3); break;
                default: M5N_MVTQ(4); break;
            }
#undef M5N_MVTQ
            return;
        }
        const bool sh = mvt_sh_max > 0;   // M5N_MVT_SH=0: the vectors through the read-only cache instead of shared memory
#define M5N_MVT(TT, RR)                                                                                       \
    do {                                                                                                      \
        if (sh) k_mvT<TT, RR, true><<<g, 256, 0, s>>>(m.d, m.cols, m.rows, x, ldx, y, ldy, act, acc);   \
        else k_mvT<TT, RR, false><<<g, 256, 0, s>>>(m.d, m.cols, m.rows, x, ldx, y, ldy, act, acc);     \
    } while (0)
#define M5N_MVT_R(TT) do { if (rpw == 4) M5N_MVT(TT, 4); else if (rpw == 2) M5N_MVT(TT, 2); else M5N_MVT(TT, 1); } while (0)
        switch (T) {
            case 1: M5N_MVT_R(1); break;
            case 2: M5N_MVT_R(2); break;
            case 3: M5N_MVT_R(3); break;
            default: M5N_MVT_R(4); break;
        }
#undef M5N_MVT_R
#undef M5N_MVT
    }
    void next_reads_w(Card& K, int il, HcRd& r1, HcRd& r2) {
        Win& W = K.win;
        r2 = HcRd{};
        if (il + 1 < M.nb) {
            const Block& n = K.B[il + 1];
            r1 = HcRd{n.hca_r, n.attn_norm, W.xa};
            if (n.moe) r2 = HcRd{n.hcm_r, n.pre_norm, W.xr};
        } else
            r1 = HcRd{K.head_r, K.out_norm, W.xa};
    }
    // a window's experts: the distinct picks in pick order through the LRU (misses copied into the coldest slots no pick of the
    // window holds, as the token path), then phase 3's tile kernels over the slots (the token path's bits)
    // 21 Dec night: wexp (M5N_WEXP): the window's experts through k_exp_up_W / k_exp_down_W (1 or 2 picks a tile) instead of
    // k_exp_up_T / k_exp_down_T; wovl (M5N_WOVL): the MoE blocks' router and experts on xst beside the mixer, as M5N_OVL. The same bits
    int wexp = 1, wovl = 1;
    // hits_run (M5N_WMIR): the picks in VRAM run in the graph already, K.tab is kept up to date; false: no expert was missing, nothing was launched
    bool experts_w(Card& K, const Block& b, int T, cudaStream_t s = nullptr, bool hits_run = false) {
        if (!s) s = K.st;
        if (hits_run) K.host_dirty = true;
        else host_cache(K);
        Win& W = K.win;
        Lru& U = K.lru;
        CK(cudaEventSynchronize(K.evsel));
        const int np = T * TK;
        int ue[TWMAX * TK], us[TWMAX * TK], cnt[TWMAX * TK];
        int nu = 0;
        int uof[TWMAX * TK];   // a pick's expert index u
        bool cp[TWMAX * TK] = {};   // expert u was not in VRAM: it runs after the copies
        for (int i = 0; i < np; ++i) {
            const int e = W.hsel[i];
            int u = 0;
            while (u < nu && ue[u] != e) ++u;
            if (u == nu) ue[nu] = e, us[nu] = -1, cnt[nu] = 0, ++nu;
            ++cnt[u];
            uof[i] = u;
        }
        const bool direct = wdir && wexp && g_dnc;   // the copied experts' DOWN from the page-locked RAM (moe_host_mirror's way)
        const size_t first = direct ? UP_QS + UP_SC : HALF_EXP;
        static thread_local std::vector<char> mine;
        mine.assign((size_t) K.slots, 0);
        for (int u = 0; u < nu; ++u) {
            auto f = U.slot_of.find(b.mi * NE + ue[u]);
            if (f != U.slot_of.end()) us[u] = f->second, mine[(size_t) f->second] = 1, ++U.hits;
        }
        auto it = U.lru.begin();
        bool any = false;
        for (int u = 0; u < nu; ++u) {
            if (us[u] >= 0) continue;
            while (it != U.lru.end() && mine[(size_t) *it]) ++it;
            if (it == U.lru.end()) throw std::runtime_error("m5n: a window needs more expert slots than the card has");
            const int s = *it++;
            mine[(size_t) s] = 1;
            const int key = b.mi * NE + ue[u];
            if (U.owner[(size_t) s] >= 0) {
                U.slot_of.erase(U.owner[(size_t) s]);
                if (hits_run) K.tab[U.owner[(size_t) s]] = -1;
            }
            U.owner[(size_t) s] = key;
            U.slot_of[key] = s;
            if (hits_run) K.tab[key] = s;
            us[u] = s, cp[u] = true, any = true;
            ++U.misses;
            CK(cudaMemcpyAsync(K.pool + (size_t) s * HALF_EXP, K.hexp + ((size_t) b.mi * NE + ue[u]) * HALF_EXP, first, cudaMemcpyHostToDevice, K.cst));
        }
        CK(cudaEventRecord(K.evcp, K.cst));
        for (int i = 0; i < np; ++i) {   // the most recent in pick order
            const int s = us[uof[i]];
            U.lru.erase(U.it[(size_t) s]);
            U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
        }
        if (hits_run && !any) return false;
        // the tables, packed: base [TWMAX TK] | ofs [TWMAX TK + 1] | rows [np] | up tiles | down tiles
        uint8_t* hp = W.h_pack;
        const uint8_t** base = (const uint8_t**) hp;
        int* ofs = (int*) (hp + 512);
        int* rows = (int*) (hp + 768);
        PfTile* tup = (PfTile*) (hp + 1024);
        PfTile* tdn = (PfTile*) (hp + 1024 + 16 * 64);
        ofs[0] = 0;
        for (int u = 0; u < nu; ++u) base[u] = K.pool + (size_t) us[u] * HALF_EXP, ofs[u + 1] = ofs[u] + cnt[u];
        int fill[TWMAX * TK];
        for (int u = 0; u < nu; ++u) fill[u] = ofs[u];
        for (int i = 0; i < np; ++i) rows[fill[uof[i]]++] = i;
        if (wexp) {   // up tiles' room: the single picks; down tiles': the pairs
            // the experts in VRAM first (they run while the others are copied), then the copied ones: h1 / h2 of the n1 / n2 tiles
            int n1 = 0, n2 = 0, h1 = 0, h2 = 0;
            for (int w = 0; w < 2; ++w) {
                for (int u = 0; u < nu; ++u)
                    if (cp[u] == (w == 1))
                        for (int f = 0; f < cnt[u]; f += 2) {
                            if (cnt[u] - f >= 2) tdn[n2++] = PfTile{u, ofs[u] + f, 2, 0};
                            else tup[n1++] = PfTile{u, ofs[u] + f, 1, 0};
                        }
                if (w == 0) h1 = n1, h2 = n2;
            }
            constexpr int BD = 1024 + 32 * 64;   // the bases the copied experts' DOWN reads
            if (direct) {
                if (!K.hexp_d) CK(cudaHostGetDevicePointer((void**) &K.hexp_d, K.hexp, 0));
                for (int u = 0; u < nu; ++u) ((const uint8_t**) (hp + BD))[u] = cp[u] ? K.hexp_d + ((size_t) b.mi * NE + ue[u]) * HALF_EXP : base[u];
            }
            CK(cudaMemcpyAsync(W.d_pack, W.h_pack, direct ? BD + 512 : BD, cudaMemcpyHostToDevice, s));
            const PfExp E{(const uint8_t* const*) W.d_pack, (const int*) (W.d_pack + 512), (const int*) (W.d_pack + 768)};
            const PfExp Ed{(const uint8_t* const*) (W.d_pack + (direct ? BD : 0)), E.ofs, E.rows};
            const PfTile *t1 = (const PfTile*) (W.d_pack + 1024), *t2 = (const PfTile*) (W.d_pack + 1024 + 16 * 64);
            auto run = [&](const PfTile* a, int na, const PfTile* b2, int nb2) {
                if (na) k_exp_up_W<1, 8><<<dim3(na, FEC / 64), 256, 0, s>>>(E, a, W.lat, W.eh);
                if (nb2) k_exp_up_W<2, 8><<<dim3(nb2, FEC / 64), 256, 0, s>>>(E, b2, W.lat, W.eh);
                if (g_dnc) {
                    if (na) k_exp_dnc_W<1><<<dim3(na, LAT / 128), 256, 0, s>>>(Ed, a, W.eh, W.wsel, W.ey);
                    if (nb2) k_exp_dnc_W<2><<<dim3(nb2, LAT / 128), 256, 0, s>>>(Ed, b2, W.eh, W.wsel, W.ey);
                    return;
                }
                if (na) k_exp_down_W<1, 4><<<dim3(na, LAT / 32), 256, 0, s>>>(E, a, W.eh, W.wsel, W.ey);
                if (nb2) k_exp_down_W<2, 8><<<dim3(nb2, LAT / 32), 128, 0, s>>>(E, b2, W.eh, W.wsel, W.ey);
            };
            if (h1 + h2 && !hits_run) run(t1, h1, t2, h2);
            if (n1 + n2 > h1 + h2) {
                CK(cudaStreamWaitEvent(s, K.evcp, 0));
                run(t1 + h1, n1 - h1, t2 + h2, n2 - h2);
                if (direct) {   // their DOWN into the slots behind the layer's back (dn_settle at the window's end)
                    CK(cudaEventRecord(K.evexp, s));
                    CK(cudaStreamWaitEvent(K.cst, K.evexp, 0));
                    for (int u = 0; u < nu; ++u)
                        if (cp[u]) CK(cudaMemcpyAsync((void*) (base[u] + first), K.hexp + ((size_t) b.mi * NE + ue[u]) * HALF_EXP + first, HALF_EXP - first, cudaMemcpyHostToDevice, K.cst));
                    K.dn_pending = true;
                }
            }
            return true;
        }
        rows_only("M5N_WEXP=0");
        int ntu = 0, ntd = 0;
        for (int u = 0; u < nu; ++u) {
            for (int f = 0; f < cnt[u]; f += 8) tup[ntu++] = PfTile{u, ofs[u] + f, std::min(8, cnt[u] - f), 0};
            for (int f = 0; f < cnt[u]; f += 4) tdn[ntd++] = PfTile{u, ofs[u] + f, std::min(4, cnt[u] - f), 0};
        }
        CK(cudaMemcpyAsync(W.d_pack, W.h_pack, 1024 + 32 * 64, cudaMemcpyHostToDevice, s));
        CK(cudaStreamWaitEvent(s, K.evcp, 0));
        const PfExp E{(const uint8_t* const*) W.d_pack, (const int*) (W.d_pack + 512), (const int*) (W.d_pack + 768)};
        // a window has few tiles: each tile's rows over 16 (up) / 8 (down) blocks
        k_exp_up_T<8, 8><<<dim3(ntu, 16), 256, 0, s>>>(E, (const PfTile*) (W.d_pack + 1024), 0, W.lat, W.eh);
        k_exp_down_T<4, 8><<<dim3(ntd, 8), 256, 4 * DNB * XP * 4, s>>>(E, (const PfTile*) (W.d_pack + 1024 + 16 * 64), 0, W.eh, W.wsel, W.ey);
        return true;
    }
    void window_attn(Card& K, const Block& b, int p0, int T) {   // an attention block's mixer for a window at p0
        Win& W = K.win;
        mvT(K, b.aw, W.xa, N, T, W.ay, AROWS_C);
        k_kv_T<<<T, 256, 0, K.st>>>(W.ay, K.kv_ram ? b.dK : b.K, K.kv_ram ? b.dV : b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0, K.kv_ram ? b.tab : nullptr);
        if (p0 + T <= ITOP)
            k_attn_T<<<dim3(QHC, T), 256, 0, K.st>>>(W.ay, b.K, b.V, nullptr, p0, 1.f / 16.f, W.ao);
        else {   // the token path's attention a query (its indexer past ITOP; 21 Dec: attn_core's list attention, the same bits)
            const bool one = search_ok(p0);   // (23 Dec: the queries' searches together)
            if (one) attn_search(K, b, W.xa, p0, T);
            for (int t = 0; t < T; ++t)
                attn_core(K, b, W.xa + (size_t) t * N, W.ay + (size_t) t * AROWS_C, W.ao + (size_t) t * QHC * HD, p0 + t, one ? K.ilist + (size_t) t * ITOP : nullptr);
        }
        mvT(K, b.awo, W.ao, QHC * HD, T, W.part, N);
    }
    void window_moe(Card& K, const Block& b, int T, bool wm = false) {   // a MoE block's routed experts, on xst (wovl) or in K.st
        if (!wovl) {
            experts_w(K, b, T, K.st);
            return;
        }
        CK(cudaStreamWaitEvent(K.xst, K.evld, 0));
        if (!experts_w(K, b, T, K.xst, wm)) return;   // (M5N_WMIR: every pick was in VRAM, nothing to wait for)
        CK(cudaEventRecord(K.evexp, K.xst));
        CK(cudaStreamWaitEvent(K.st, K.evexp, 0));
    }
    void dn_settle(Card& K) {   // the DOWN copies no stream waits for are in their slots
        if (K.dn_pending) { CK(cudaStreamSynchronize(K.cst)); K.dn_pending = false; }
    }
    // M5N_WGRAPH=1 (21 Dec night): a window through graphs, captured a window size at its first use, as token2g
    int wgraph = 1;
    void window_any(int c, int p0, int T) {
        if (!wgraph || dump_layers || g_trace) return window(c, p0, T);
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        const bool wm = wmir_on();
        if (wm) mir_sync(K);
        if (K.wsegs[T].empty()) {
            std::swap(K.gsegs, K.wsegs[T]);
            K.gcap = true;
            window(c, p0, T);
            K.gcap = false;
            std::swap(K.gsegs, K.wsegs[T]);
        }
        for (const auto& g : K.wsegs[T]) {
            CK(cudaGraphLaunch(g.ex, K.st));
            if (g.type == 1) window_attn(K, K.B[(size_t) g.il], p0, T);
            else if (g.type == 2) window_moe(K, K.B[(size_t) g.il], T, wm);
        }
        CK(cudaStreamSynchronize(K.st));
        dn_settle(K);
    }
    // tokens hembW[0 .. T) at positions p0 .. on card c: every position's logits (W.logits) and greedy token (amw[c][t]); the
    // GDP states after each position kept (W.ssave / csave) for keep()
    void window(int c, int p0, int T) {
        Card& K = M.cards[c];
        Win& W = K.win;
        CK(cudaSetDevice(c));
        const float eps = M.eps_rms;
        if (K.gcap) seg_begin(K);
        k_start_T<<<T, 1024, 0, K.st>>>(hembW, W.st, HcRd{K.B[0].hca_r, K.B[0].attn_norm, W.xa}, eps);
        if (K.B[0].moe) k_hc_read_T<<<T, 1024, 0, K.st>>>(W.st, HcRd{K.B[0].hcm_r, K.B[0].pre_norm, W.xr}, eps);
        HcRd r1, r2;
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            if (b.moe) {
                const cudaStream_t s = wovl ? K.xst : K.st;
                if (wovl) {
                    CK(cudaEventRecord(K.evx, K.st));
                    CK(cudaStreamWaitEvent(K.xst, K.evx, 0));
                    if (K.gcap) K.xfork = true;
                }
                const bool l2 = K.gcap && wovl && ldpar, wm = K.gcap && wmir_on();
                if (l2) {
                    CK(cudaStreamWaitEvent(K.lst, K.evx, 0));
                    mvT(K, b.ldown, W.xr, N, T, W.lat, LAT, 0, 0, K.lst);
                    rec(K, K.evld, K.lst);
                    CK(cudaEventRecord(K.evl2, K.lst));
                }
                if (b.router16.d && rts) {
#define M5N_RT(TT) k_mv_bf16x4sT<TT><<<NE / 16, 512, TT * N * 4, s>>>(b.router16.d, N, NE, W.xr, W.rl)
                    if (T == 1) M5N_RT(1); else if (T == 2) M5N_RT(2); else if (T == 3) M5N_RT(3); else M5N_RT(4);
#undef M5N_RT
                } else if (b.router16.d) {
#define M5N_RT(TT) k_mv_bf16x4T<TT><<<NE / 8, 256, 0, s>>>(b.router16.d, N, NE, W.xr, W.rl)
                    if (T == 1) M5N_RT(1); else if (T == 2) M5N_RT(2); else if (T == 3) M5N_RT(3); else M5N_RT(4);
#undef M5N_RT
                } else
                    for (int t = 0; t < T; ++t) k_mv_f32<<<NE / 8, 256, N * 4, s>>>(b.router, N, NE, W.xr + (size_t) t * N, W.rl + (size_t) t * NE);
                if (wm)
                    k_router3_T<<<T, NE, 0, s>>>(W.rl, b.rbias, M.wscale, W.sel, W.wsel, W.hsel, K.tab_d + (size_t) b.mi * NE, W.mslot, W.mmiss);
                else {
                    k_router_T<<<T, NE, 0, s>>>(W.rl, b.rbias, M.wscale, W.sel, W.wsel);
                    CK(cudaMemcpyAsync(W.hsel, W.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, s));
                }
                rec(K, K.evsel, s);
                if (l2) CK(cudaStreamWaitEvent(K.xst, K.evl2, 0));
                else {
                    mvT(K, b.ldown, W.xr, N, T, W.lat, LAT, 0, 0, s);
                    if (wovl) rec(K, K.evld, s);
                }
                if (wm) {   // the picks in VRAM at once, in the graph (the host adds the others: experts_w)
                    k_exp_up_M<8><<<dim3(FEC / 64, T * TK), 256, 0, s>>>(W.sel, W.mslot, W.mmiss, T * TK, K.pool, W.lat, W.eh);
                    k_exp_dnc_M<<<dim3(LAT / 128, T * TK), 256, 0, s>>>(W.sel, W.mslot, W.mmiss, T * TK, K.pool, W.eh, W.wsel, W.ey);
                }
            }
            if (b.kind == K_GDP) {
                mvT(K, b.gw, W.xa, N, T, W.gy, GROWS_C);
                k_gdp_conv_T<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(W.gy, b.conv_w, b.conv_st, W.gc, T, W.csave[(size_t) il]);
                k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256, 0, K.st>>>(W.gc, 1e-6f);
                if (gdp4) k_gdp_core_T4<64><<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, W.gc, W.gy, b.dtb, b.A, W.go, T, W.ssave[(size_t) il]);
                else k_gdp_core_T<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, W.gc, W.gy, b.dtb, b.A, W.go, T, W.ssave[(size_t) il]);
                k_gdp_out_T<<<T, 32 * GHC, 0, K.st>>>(W.go, W.gy, b.snorm, W.gn, eps);
                mvT(K, b.gwo, W.gn, GZ_C, T, W.part, N);
            } else {
                if (K.gcap) {   // (it depends on p0: between two graphs)
                    seg_end(K, 1, il);
                    seg_begin(K);
                } else
                    window_attn(K, b, p0, T);
            }
            if (b.dense || b.moe) r1 = HcRd{b.hcf_r, b.ffn_norm, W.xf}, r2 = HcRd{};
            else next_reads_w(K, il, r1, r2);
            k_join_w<<<T, 1024, 0, K.st>>>(W.part, K.X8, c, W.st, b.hca_m, b.hca_w, r1, r2, eps);
            k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
            if (b.dense) {
                mvT(K, b.fu, W.xf, N, T, W.sh, FDC, 1);
                mvT(K, b.fd, W.sh, FDC, T, W.part, N);
                next_reads_w(K, il, r1, r2);
                k_join_w<<<T, 1024, 0, K.st>>>(W.part, K.X8, c, W.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
            } else if (b.moe) {
                mvT(K, b.su, W.xf, N, T, W.sh, FSC, 1);
                mvT(K, b.sd, W.sh, FSC, T, W.part, N);
                if (K.gcap) {
                    seg_end(K, 2, il);
                    seg_begin(K);
                } else
                    window_moe(K, b, T);
                k_join_lat_w<<<T, LAT, 0, K.st>>>(W.ey, K.X8, c, b.rnorm, W.latn, eps);
                k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
                mvT(K, b.lup, W.latn + LATC * c, LAT, T, W.part, N, 0, 1);
                next_reads_w(K, il, r1, r2);
                k_join_w<<<T, 1024, 0, K.st>>>(W.part, K.X8, c, W.st, b.hcf_m, b.hcf_w, r1, r2, eps);
                k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
            }
        }
        mvT(K, K.out, W.xa, N, T, W.logits, VH);
        for (int t = 0; t < T; ++t) argmax(K, W.logits + (size_t) t * VH, VH * c, W.am + 2 * t);
        CK(cudaMemcpyAsync(amw[c], W.am, (size_t) T * 8, cudaMemcpyDeviceToHost, K.st));
        if (K.gcap) {
            seg_end(K, 0, -1);
            return;
        }
        CK(cudaStreamSynchronize(K.st));
        dn_settle(K);
    }
    // both cards read toks[0 .. T) at positions p0 ..; next[t] = the greedy token after position p0 + t
    void run_window(const int* toks, int p0, int T, int* next) {
        for (int t = 0; t < T; ++t) M.emb_f32(toks[t], hembW + (size_t) t * N);
        g_pool.both([&](int c) { window_any(c, p0, T); });
        for (int t = 0; t < T; ++t) next[t] = amw[0][t][0] >= amw[1][t][0] ? f2i(amw[0][t][1]) : f2i(amw[1][t][1]);
    }
    // keep a window's positions 0 .. a (of T): the GDP states as after position a (K/V rows past it are written again later)
    void window_keep(int a, int T) {
        if (a >= T - 1) return;
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            for (int il = 0; il < M.nb; ++il) {
                Block& b = K.B[il];
                if (b.kind != K_GDP) continue;
                CK(cudaMemcpyAsync(b.S, K.win.ssave[(size_t) il] + (size_t) a * GHC * GV * GK, (size_t) GHC * GV * GK * 4, cudaMemcpyDeviceToDevice, K.st));
                CK(cudaMemcpyAsync(b.conv_st, K.win.csave[(size_t) il] + (size_t) a * GCH_C * 3, (size_t) GCH_C * 3 * 4, cudaMemcpyDeviceToDevice, K.st));
            }
            CK(cudaStreamSynchronize(K.st));
        }
    }
    // window row t's logits (both halves into hlog)
    void window_logits(int t) {
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(hlog + (size_t) VH * c, M.cards[c].win.logits + (size_t) t * VH, (size_t) VH * 4, cudaMemcpyDeviceToHost));
        }
    }

    // ================================================================== phase 4: the MTP head's drafts
    float* hembM = nullptr;   // page-locked [TWMAX][N]: the head's token embeddings
    float amm[NC][2] = {};
    // the head over T rows at positions p0 ..: e = hembM rows, h = rows of stride ldh on this card; K/V rows of the head written; the
    // last row's draft hidden in mtp.mfin row T - 1 and its greedy token in amm[c]
    void mtp_window(int c, int p0, int T, const float* h, int ldh) {
        Card& K = M.cards[c];
        Win& W = K.win;
        Mtp& Mt = K.mtp;
        Block& b = Mt.b;
        CK(cudaSetDevice(c));
        const float eps = M.eps_rms;
        k_mtp_in<<<T, 1024, 0, K.st>>>(hembM, h, ldh, Mt.enorm, Mt.hnorm, Mt.me, eps);
        mvT(K, Mt.eh, Mt.me, 2 * N, T, Mt.mx, N);
        k_norm2_T<<<T, 1024, 0, K.st>>>(Mt.mx, b.attn_norm, Mt.mcur, b.pre_norm, Mt.mrt, eps);
        if (b.router16.d) {
#define M5N_RT(TT) k_mv_bf16x4T<TT><<<NE / 8, 256, 0, K.st>>>(b.router16.d, N, NE, Mt.mrt, W.rl)
            if (T == 1) M5N_RT(1); else if (T == 2) M5N_RT(2); else if (T == 3) M5N_RT(3); else M5N_RT(4);
#undef M5N_RT
        } else
            for (int t = 0; t < T; ++t) k_mv_f32<<<NE / 8, 256, N * 4, K.st>>>(b.router, N, NE, Mt.mrt + (size_t) t * N, W.rl + (size_t) t * NE);
        k_router_T<<<T, NE, 0, K.st>>>(W.rl, b.rbias, M.wscale, W.sel, W.wsel);
        CK(cudaMemcpyAsync(W.hsel, W.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
        CK(cudaEventRecord(K.evsel, K.st));
        mvT(K, b.ldown, Mt.mrt, N, T, W.lat, LAT);
        mvT(K, b.aw, Mt.mcur, N, T, W.ay, AROWS_C);
        k_kv_T<<<T, 256, 0, K.st>>>(W.ay, b.K, b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0, nullptr);
        if (p0 + T <= ITOP)
            k_attn_T<<<dim3(QHC, T), 256, 0, K.st>>>(W.ay, b.K, b.V, nullptr, p0, 1.f / 16.f, W.ao);
        else
            for (int t = 0; t < T; ++t) {
                const int n = p0 + t + 1;
                const uint8_t* fl = nullptr;
                if (n > ITOP) {
                    k_layernorm<<<1, 1024, 0, K.st>>>(Mt.mcur + (size_t) t * N, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
                    mv2(K, b.iqb, K.iqx, K.iq);
                    k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, Mt.mcur + (size_t) t * N, K.iw);
                    k_idx_score<<<(n + 7) / 8, 256, 0, K.st>>>(K.iq, K.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, n, K.iscore);
                    topk_flags(K, n);
                    fl = K.iflag;
                }
                k_attn_f<<<QHC, HD, 0, K.st>>>(W.ay + (size_t) t * AROWS_C, b.K, b.V, n, fl, K.sc, M.ctx, 1.f / 16.f, W.ao + (size_t) t * QHC * HD);
            }
        mvT(K, b.awo, W.ao, QHC * HD, T, W.part, N);
        k_mtp_join<<<T, 1024, 0, K.st>>>(W.part, K.X8, c, Mt.mx, Mt.mres, b.ffn_norm, Mt.mcur2, eps);   // res = x + attention
        k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
        mvT(K, b.su, Mt.mcur2, N, T, W.sh, FSC, 1);
        mvT(K, b.sd, W.sh, FSC, T, W.part, N);
        experts_w(K, b, T);
        k_join_lat_w<<<T, LAT, 0, K.st>>>(W.ey, K.X8, c, b.rnorm, W.latn, eps);
        k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
        mvT(K, b.lup, W.latn + LATC * c, LAT, T, W.part, N, 0, 1);
        k_mtp_join<<<T, 1024, 0, K.st>>>(W.part, K.X8, c, Mt.mres, Mt.mx, Mt.shnorm, Mt.mfin, eps);   // out = res + MoE; fin = rms(out) norm
        k_cnt_inc<<<1, 1, 0, K.st>>>(K.X8.cnt);
        mv2(K, K.out, Mt.mfin + (size_t) (T - 1) * N, Mt.mlog);
        argmax(K, Mt.mlog, VH * c, Mt.mam);
        CK(cudaMemcpyAsync(amm[c], Mt.mam, 8, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
        dn_settle(K);
    }
    // both cards: the head over etoks[0 .. T) at positions p0 .. with h = hrow[c] (stride ldh); the last row's draft token
    int run_mtp(const int* etoks, int p0, int T, const float* const* hrow, int ldh) {
        for (int t = 0; t < T; ++t) M.emb_f32(etoks[t], hembM + (size_t) t * N);
        g_pool.both([&](int c) { mtp_window(c, p0, T, hrow[c], ldh); });
        return amm[0][0] >= amm[1][0] ? f2i(amm[0][1]) : f2i(amm[1][1]);
    }
    int mtp_n = 0;      // rows in the head's K/V
    int mtp_last = 0;   // the fold's last row (where its draft hidden is) for the first mtp_more step
    // the head over T kept positions (etoks: the token after each; hrow: the trunk's hidden rows): d[0] = its draft. A full memory
    // keeps its last quarter
    int mtp_fold(const int* etoks, int T, const float* const* hrow, int ldh) {
        if (mtp_n + T + TWMAX > M.mtp_rows) {
            const int keep = std::min(mtp_n, M.mtp_rows / 4), at = mtp_n - keep;
            for (int c = 0; c < NC && at >= keep; ++c) {
                Card& K = M.cards[c];
                Block& b = K.mtp.b;
                CK(cudaSetDevice(c));
                CK(cudaMemcpyAsync(b.K, b.K + (size_t) at * HD, (size_t) keep * HD * 2, cudaMemcpyDeviceToDevice, K.st));
                CK(cudaMemcpyAsync(b.V, b.V + (size_t) at * HD, (size_t) keep * HD * 2, cudaMemcpyDeviceToDevice, K.st));
                CK(cudaMemcpyAsync(b.Ki, b.Ki + (size_t) at * ID, (size_t) keep * ID * 2, cudaMemcpyDeviceToDevice, K.st));
            }
            mtp_n = at >= keep ? keep : 0;
        }
        const int d = run_mtp(etoks, mtp_n, T, hrow, ldh);
        mtp_n += T, mtp_last = T - 1;
        return d;
    }
    // k drafts after a fold: d[0] = the fold's token, then the head on its own hidden, a token at a time (rows the next fold writes over)
    void mtp_more(int* d, int k) {
        for (int j = 1; j < k; ++j) {
            const float* h[NC];
            for (int c = 0; c < NC; ++c) h[c] = M.cards[c].mtp.mfin + (size_t) (j == 1 ? mtp_last : 0) * N;
            d[j] = run_mtp(&d[j - 1], mtp_n + j - 1, 1, h, N);
        }
    }

    void set_emb(int tok, int pos = -1) { emb_row(tok, pos, hemb); }
};

}  // namespace m5n

using namespace m5n;

static size_t snap_bytes(const Model& M) {
    size_t n = 0;
    for (const Block& b : M.cards[0].B)
        if (b.kind == K_GDP) n += ((size_t) GHC * GV * GK + (size_t) GCH_C * 3) * 4;
    return n;
}
// phase 4's window rows on card c (TWMAX tokens) and the GDP states after each window position
static void alloc_win(Model& M, int c) {
    Card& K = M.cards[c];
    Win& W = K.win;
    CK(cudaSetDevice(c));
    const size_t T = TWMAX;
    const size_t before = K.vram;
    auto f = [&](size_t n) { return (float*) dalloc(K, n * 4); };
    W.st = f(T * HCS * N), W.xa = f(T * N), W.xr = f(T * N), W.xf = f(T * N), W.gy = f(T * GROWS_C), W.gc = f(T * GCH_C);
    W.go = f(T * GZ_C), W.gn = f(T * GZ_C), W.ay = f(T * AROWS_C), W.ao = f(T * QHC * HD), W.part = f(T * N), W.rl = f(T * NE);
    W.wsel = f(T * TK), W.lat = f(T * LAT), W.latn = f(T * LAT), W.sh = f(T * FDC), W.eh = f(T * TK * FEC), W.ey = f(T * TK * LAT);
    W.logits = f(T * VH), W.am = f(T * 2);
    W.sel = (int*) dalloc(K, T * TK * 4), W.mslot = (int*) dalloc(K, T * TK * 4), W.mmiss = (int*) dalloc(K, T * TK * 4);
    CK(cudaHostAlloc((void**) &W.hsel, T * TK * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &W.h_pack, 4096, cudaHostAllocPortable));
    W.d_pack = (uint8_t*) dalloc(K, 4096);
    W.ssave.assign((size_t) M.nb, nullptr), W.csave.assign((size_t) M.nb, nullptr);
    for (int il = 0; il < M.nb; ++il)
        if (K.B[(size_t) il].kind == K_GDP) W.ssave[(size_t) il] = f(T * GHC * GV * GK), W.csave[(size_t) il] = f(T * GCH_C * 3);
    W.on = true;
    if (c == 0) std::fprintf(stderr, "m5n: verify windows of up to %d tokens: %.0f MiB a card\n", TWMAX, (K.vram - before) / 1048576.0);
}
// phase 3's buffers on card c for chunks of TC tokens (M5N_PF_STG: the staging halves a group, 32)
static void alloc_pf(Model& M, int c, int TC) {
    Card& K = M.cards[c];
    Pf& P = K.pf;
    CK(cudaSetDevice(c));
    P.TC = P.TCm = TC;
    if (const char* v = env("M5N_PF_STG")) P.nstg = std::max(4, atoi(v));
    P.pool = (!env("M5N_PF_POOL") || atoi(env("M5N_PF_POOL")) != 0) && M.mtp_il < 0;   // (the MTP head reads a chunk's rows after the read)
    const size_t T = (size_t) TC;
    const size_t before = K.vram;
    if (!P.pool) pf_layout(K, M.ctx, TC, false, (uint8_t*) dalloc(K, pf_layout(K, M.ctx, TC, false, nullptr)));
    P.d_keep = (uint8_t*) dalloc(K, T * TK);
    CK(cudaHostAlloc((void**) &P.h_keep, T * TK, cudaHostAllocPortable));
    P.d_base = (const uint8_t**) dalloc(K, NE * sizeof(void*));
    P.d_ofs = (int*) dalloc(K, (NE + 1) * 4), P.d_rows = (int*) dalloc(K, T * TK * 4);
    CK(cudaHostAlloc((void**) &P.h_sel, T * TK * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &P.h_rows, T * TK * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &P.h_ofs, (NE + 1) * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &P.h_base, NE * sizeof(void*), cudaHostAllocPortable));
    {
        const size_t nu = T * TK / 8 + NE + 1, nd = T * TK / 4 + NE + 1;
        P.d_tup = (PfTile*) dalloc(K, nu * sizeof(PfTile)), P.d_tdn = (PfTile*) dalloc(K, nd * sizeof(PfTile));
        CK(cudaHostAlloc((void**) &P.h_tup, nu * sizeof(PfTile), cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &P.h_tdn, nd * sizeof(PfTile), cudaHostAllocPortable));
    }
    for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&P.ev_x[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&P.ev_cp[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&P.ev_use[i], cudaEventDisableTiming));
        CK(cudaEventRecord(P.ev_use[i], K.st));
    }
    CK(cudaEventCreateWithFlags(&P.ev_sel, cudaEventDisableTiming));
    for (cudaEvent_t* e : {&P.ev_rf, &P.ev_rh, &P.ev_rx}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&P.ev_l, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&P.cps, cudaStreamNonBlocking));
    for (auto& e : P.ev_s) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&P.ev_cd, cudaEventDisableTiming));
    if (cublasCreate(&P.cb) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("m5n: cublasCreate failed");
    cublasSetStream(P.cb, K.st);
    CK(cudaStreamSynchronize(K.st));
    if (c == 0)
        std::fprintf(stderr, "m5n: chunks of %d tokens, read in %s: %.0f MiB a card%s (staging %d halves a group)\n", TC, pf_half_env() ? "FP16" : "FP32",
                     (P.pool ? pf_layout(K, M.ctx, TC, pf_half_env() != 0, nullptr) : K.vram - before) / 1048576.0,
                     P.pool ? ", from the expert slots while a prompt is read" : "", P.nstg);
}
// #76: ggml-org's mtp-<model file name> beside the model is its MTP layer since the re-upload of 18-19 Dec; read through
// gguf_min's Q4E_EXTRA_GGUF (only the tensors the model lacks, so the 5b23cec upload with its own blk.40 takes nothing from it)
static void mtp_beside(const std::string& model) {
    if (std::getenv("Q4E_EXTRA_GGUF")) return;
    const size_t sl = model.rfind('/');
    const std::string dir = sl == std::string::npos ? "" : model.substr(0, sl + 1), base = sl == std::string::npos ? model : model.substr(sl + 1);
    const std::string mtp = dir + "mtp-" + base;
    if (access(mtp.c_str(), R_OK) == 0) {
        setenv("Q4E_EXTRA_GGUF", mtp.c_str(), 1);
        std::fprintf(stderr, "m5n: the MTP layer from %s when the model lacks one\n", mtp.c_str());
    }
}
// the model on both cards: weights, the experts' halves in page-locked RAM, the exchange, the VRAM slots (all free VRAM but
// 900 MiB, the snapshots' room and `slots` when > 0 aside)
// M5N_KVGROW: the K/V rows' addresses, one array after the other from the pool's first byte; the bytes
static size_t kv_place(Model& M, Card& K, bool set) {
    size_t o = 0;
    const auto at = [&](int rows, int dim) { uint8_t* q = set ? K.pool + o : nullptr; o += ((size_t) rows * dim * 2 + 255) / 256 * 256; return (__half*) q; };
    const int r = M.kvram ? M.ram_on : M.ctx;   // (M5N_KVRAM: as many as ever lie here; the ring is the first of them)
    for (int il = 0; il < M.nb; ++il) {
        Block& b = K.B[(size_t) il];
        if (b.kind != K_MQA) continue;
        __half *k = at(r, HD), *v = at(r, HD), *ki = at(M.ctx, ID), *tb = M.kvram ? at(M.ctx, 2) : nullptr;
        if (set) b.K = k, b.V = v, b.Ki = ki, b.tab = (int*) tb;
    }
    return o;
}
// M5N_KVRAM: page-locked RAM for a full context's K/V rows (8 KB a position, the K rows on card 0's node, the V rows on card 1's) and each card's
// rings; without that much free RAM the rows stay on the cards
static void kv_ram_alloc(Model& M) {
    int na = 0;
    for (const Block& b : M.cards[0].B) na += b.kind == K_MQA;
    const size_t per = (size_t) M.ctx * HD * 2, need = per * 2 * (size_t) na;
    size_t av = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char l[128];
        while (std::fgets(l, sizeof l, f))
            if (std::sscanf(l, "MemAvailable: %zu kB", &av) == 1) break;
        std::fclose(f);
    }
    bool ok = av * 1024 > need + ((size_t) 4 << 30);
    M.hK.assign((size_t) M.nb, nullptr), M.hV.assign((size_t) M.nb, nullptr);
    if (ok) {
        std::atomic<bool> fail{false};
        std::vector<std::thread> th;
        for (int c = 0; c < NC; ++c)
            th.emplace_back([&, c]() {
                bind_node(c);
                CK(cudaSetDevice(c));
                for (int il = 0; il < M.nb && !fail; ++il)
                    if (M.cards[0].B[(size_t) il].kind == K_MQA && cudaHostAlloc((void**) &(c ? M.hV : M.hK)[(size_t) il], per, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
                        fail = true, cudaGetLastError();
            });
        for (auto& t : th) t.join();
        ok = !fail;
    }
    if (!ok) {
        for (auto* v : {&M.hK, &M.hV})
            for (__half*& p : *v)
                if (p) cudaFreeHost(p), p = nullptr;
        M.kvram = false;
        std::fprintf(stderr, "m5n: %.1f GB of RAM for the context's K/V rows are not free (%.1f GB are): the rows stay on the cards\n", need / 1e9, av * 1024 / 1e9);
        return;
    }
    for (int c = 0; c < NC; ++c) {
        CK(cudaSetDevice(c));
        Card& K = M.cards[c];
        K.islot = (int*) dalloc(K, ITOP * 4), K.imiss = (int2*) dalloc(K, (size_t) 8 * ITOP * 8);
        CK(cudaStreamCreateWithFlags(&K.kr.st, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&K.kr.ld, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&K.kr.done, cudaEventDisableTiming));
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[(size_t) il];
            if (b.kind != K_MQA) continue;
            CK(cudaHostGetDevicePointer((void**) &b.dK, M.hK[(size_t) il], 0));
            CK(cudaHostGetDevicePointer((void**) &b.dV, M.hV[(size_t) il], 0));
            b.own = (int*) dalloc(K, (size_t) M.ring * 4);
            b.rst = (RowSt*) dalloc(K, sizeof(RowSt));
        }
    }
    std::fprintf(stderr, "m5n: the K/V rows past %d positions in RAM: %.1f GB for %d\n", M.ram_on, need / 1e9, M.ctx);
}
static void load_model(Model& M, int ctx, int slots, int nsnap, int chunk = 0, bool win = false) {
    const double t0 = now_s();
    M.ctx = ctx;
    M.kvgrow = slots <= 0 && !(env("M5N_KVGROW") && atoi(env("M5N_KVGROW")) == 0);
    if (const char* v = env("M5N_Q8")) g_q8 = atoi(v) != 0;
    // #76: the re-upload has 40 blocks and no nextn_predict_layers; its MTP layer (blk.40.*) comes from mtp-*.gguf through
    // Q4E_EXTRA_GGUF (set beside the model by main() when the file is there)
    const int nextn = M.g.has("nemochonk.nextn_predict_layers") ? (int) M.g.i("nemochonk.nextn_predict_layers") : 0;
    M.nb = (int) M.g.i("nemochonk.block_count") - nextn;
    const bool mtp_off = env("M5N_MTP") && std::string(env("M5N_MTP")) == "0";
    if (!mtp_off && (nextn >= 1 || M.g.find(bn(M.nb, "nextn.eh_proj.weight")))) M.mtp_il = M.nb;
    if (!mtp_off && M.mtp_il < 0)
        std::fprintf(stderr, "m5n: no MTP layer (put ggml-org's mtp-*.gguf beside the model, or set Q4E_EXTRA_GGUF): writing without MTP\n");
    M.eps_rms = (float) M.g.f("nemochonk.attention.layer_norm_rms_epsilon");
    M.eps_ln = (float) M.g.f("nemochonk.attention.layer_norm_epsilon");
    M.wscale = (float) M.g.f("nemochonk.expert_weights_scale");
    if (M.g.i("nemochonk.embedding_length") != N || M.g.i("nemochonk.expert_count") != NE ||
        M.g.i("nemochonk.expert_used_count") != TK || M.g.i("nemochonk.moe_latent_size") != LAT || M.g.i("nemochonk.ssm.group_count") != GH)
        throw std::runtime_error("m5n: this GGUF's shapes are not Mistral 5 Nano's");
    const auto efl = M.g.ia("nemochonk.expert_feed_forward_length");
    for (int il = 0; il < M.nb; ++il)
        if (efl[il] > 0) M.moe_blocks.push_back(il);
    M.nmoe = (int) M.moe_blocks.size();
    const GTensor& te = M.g.t("token_embd.weight");
    M.emb = (const uint16_t*) te.data;
    if (te.type == q4e::G_Q8_0 && g_q8) {   // 21 Dec: the re-upload's Q8_0 token table as stored, copied to RAM (856 MB), widened exactly
        if (te.ne[0] != N || te.row_bytes() != (size_t) N / 32 * 34) throw std::runtime_error("m5n: token_embd's Q8_0 rows");
        static std::vector<uint8_t> emb_q8;
        if (!env("M5N_EMB_RAM") || atoi(env("M5N_EMB_RAM")) != 0) {
            emb_q8.assign(te.data, te.data + (size_t) VOCAB * te.row_bytes());
            M.emb8 = emb_q8.data();
        } else
            M.emb8 = te.data;
        M.emb = nullptr;
    } else if (te.type != q4e::G_BF16) {   // #76 (M5N_Q8=0): the Q8_0 token table rounded to BF16 rows in RAM once (1.6 GB)
        static std::vector<uint16_t> emb_q8;
        emb_q8 = bf16_rows_cols(te, 0, VOCAB, 0, N);
        M.emb = emb_q8.data();
    } else if (!env("M5N_EMB_RAM") || atoi(env("M5N_EMB_RAM")) != 0) {   // 20 Dec evening: the token table (1.6 GB) copied out of the mapping once, so a
        // new token's row is no page fault on the model file between two tokens (the cards waited ~0.7 ms a token); M5N_EMB_RAM=0: the mapping
        static std::vector<uint16_t> emb_ram;
        emb_ram.assign(M.emb, M.emb + (size_t) VOCAB * N);
        M.emb = emb_ram.data();
    }
    std::fprintf(stderr, "m5n: %d blocks, %d MoE, ctx %d, eps %g / %g, scale %.3f\n", M.nb, M.nmoe, ctx, M.eps_rms, M.eps_ln, M.wscale);
    if (te.type == q4e::G_Q8_0)
        std::fprintf(stderr, g_q8 ? "m5n: this upload keeps the dense weights in Q8_0: used as stored (d * q, exact), ~half the bytes of BF16\n"
                                  : "m5n: this upload keeps the dense weights in Q8_0: M5N_Q8=0 rounds them to BF16 (#76's first way)\n");

    // the exchange (mapped, portable)
    for (int c = 0; c < NC; ++c) {
        float* s;
        unsigned* f;
        CK(cudaHostAlloc((void**) &s, (size_t) XR * XN * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &f, 64, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(f, 0, 64);
        M.X.slot[c] = s;
        M.X.flag[c] = f;
    }
    if (const char* v = env("M5N_KVRING")) M.ring = std::max(16384, atoi(v) / 4096 * 4096);
    if (const char* v = env("M5N_KVRAM_ON")) M.ram_on = atoi(v) / 4096 * 4096;
    M.ram_on = std::max(M.ram_on, M.ring);
    M.kvram = M.kvgrow && ctx > M.ram_on && M.mtp_il < 0 && !(env("M5N_KVRAM") && atoi(env("M5N_KVRAM")) == 0) && !(env("M5N_ATTNL") && atoi(env("M5N_ATTNL")) != 2) &&
              !(env("M5N_PF_POOL") && atoi(env("M5N_PF_POOL")) == 0);
    std::vector<std::thread> th;
    for (int c = 0; c < NC; ++c)
        th.emplace_back([&, c]() {
            bind_node(c);
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            K.c = c;
            CK(cudaStreamCreateWithFlags(&K.st, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&K.cst, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&K.xst, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&K.evx, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evexp, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evpred, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evhr, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&K.cst2, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&K.evpick, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evcopy, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evld, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evj, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evl2, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&K.lst, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&K.evsel, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.evcp, cudaEventDisableTiming));
            int mi = 0;
            load_card(M, c);
            if (M.mtp_il >= 0) load_mtp(M, c);
            for (int il = 0; il < M.nb; ++il)
                if (K.B[il].moe) K.B[il].mi = mi++;
            load_experts(M, c);
        });
    for (auto& t : th) t.join();
    th.clear();
    if (M.kvram) kv_ram_alloc(M);
    setup_x8(M);   // (phase 1 kernels use M.X; the sweep may switch between the two)
    for (int c = 0; c < NC; ++c) {   // the serving side's snapshots of the recurrent states (GDP's S and conv), before the slots
        CK(cudaSetDevice(c));
        Card& K = M.cards[c];
        for (int i = 0; i < nsnap; ++i) K.snapbuf.push_back((float*) dalloc(K, snap_bytes(M)));
    }
    if (chunk > 0)
        for (int c = 0; c < NC; ++c) alloc_pf(M, c, chunk);
    if (win)
        for (int c = 0; c < NC; ++c) alloc_win(M, c);
    for (int c = 0; c < NC; ++c) {
        CK(cudaSetDevice(c));
        Card& K = M.cards[c];
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const size_t margin = (size_t) 900 << 20;
        int s = slots > 0 ? slots : (int) ((fr > margin ? fr - margin : 0) / HALF_EXP);
        const int kvs = M.kvgrow ? (int) ((kv_place(M, K, false) + HALF_EXP - 1) / HALF_EXP) : 0;   // slots under a full context's rows
        s = std::min(s, M.nmoe * NE + kvs);
        if (M.kvgrow && s - kvs < KV_MIN_SLOTS)
            throw std::runtime_error("a context of " + std::to_string(ctx) + " positions leaves " + std::to_string(std::max(0, s - kvs)) + " expert slots a card (of at least " +
                                     std::to_string(KV_MIN_SLOTS) + "): the most here is " +
                                     std::to_string(std::max<long>(0, (long) ((double) (s - KV_MIN_SLOTS) / kvs * ctx)) / 4096 * 4096));
        K.slots = s;
        K.pool = (uint8_t*) dalloc(K, (size_t) s * HALF_EXP);
        K.lru.init(s);
        std::fprintf(stderr, "m5n: card %d: %.2f GiB of weights, %d expert slots (%.1f %% of %d)", c, (K.vram - (size_t) s * HALF_EXP) / 1073741824.0,
                     s, 100.0 * s / (M.nmoe * NE), M.nmoe * NE);
        if (kvs) std::fprintf(stderr, " in an empty context, %d (%.1f %%) in a full one (%d positions)", s - kvs, 100.0 * (s - kvs) / (M.nmoe * NE), ctx);
        std::fprintf(stderr, "\n");
    }
    for (int c = 0; c < NC; ++c) {   // the two halves must take the same decisions
        if (M.cards[c].slots != M.cards[0].slots) {
            const int s = std::min(M.cards[0].slots, M.cards[1].slots);
            for (int k = 0; k < NC; ++k) M.cards[k].slots = s, M.cards[k].lru = Lru(), M.cards[k].lru.init(s);
        }
    }
    for (int c = 0; c < NC; ++c) {
        M.cards[c].off.assign((size_t) M.cards[c].slots, 0);
        if (M.kvgrow) kv_place(M, M.cards[c], true);
    }
    std::fprintf(stderr, "m5n: loaded in %.1f s\n", now_s() - t0);
}
static void engine_env(Engine& E) {
    if (const char* v = env("M5N_PF_UP")) E.pf_up = atoi(v) == 16 ? 16 : 8;
    if (const char* v = env("M5N_PF_GEMM")) E.pf_gemm = atoi(v);
    if (const char* v = env("M5N_PF_DN")) E.pf_dn = atoi(v) == 6 ? 6 : 4;
    if (const char* v = env("M5N_DEC")) E.dec = atoi(v);
    if (const char* v = env("M5N_MVU")) E.mv_unr = atoi(v);
    if (const char* v = env("M5N_MVQG")) E.mvq_g = atoi(v);
    if (const char* v = env("M5N_MVS")) E.mvs = atoi(v);
    if (const char* v = env("M5N_MIRROR")) E.mirror = atoi(v);
    if (const char* v = env("M5N_WEXP")) E.wexp = atoi(v);
    if (const char* v = env("M5N_DN_DIRECT")) E.dn_direct = atoi(v);
    if (const char* v = env("M5N_WGRAPH")) E.wgraph = atoi(v);
    if (const char* v = env("M5N_WOVL")) E.wovl = atoi(v);
    if (const char* v = env("M5N_LDPAR")) E.ldpar = atoi(v);
    if (const char* v = env("M5N_GDP4")) E.gdp4 = atoi(v);
    if (const char* v = env("M5N_WDIR")) E.wdir = atoi(v);
    if (const char* v = env("M5N_WMIR")) E.wmir = atoi(v);
    if (const char* v = env("M5N_GDPB")) E.gdpb = atoi(v);
    if (const char* v = env("M5N_HG3")) E.hg3 = atoi(v);
    if (const char* v = env("M5N_RKEEP")) E.rkeep = atoi(v);
    if (const char* v = env("M5N_RKEEP_H")) E.rk_h = std::max(1.f, (float) atof(v));
    if (const char* v = env("M5N_RTS")) E.rts = atoi(v);
    if (const char* v = env("M5N_MVQ_MID")) E.mvq_mid = atoi(v);
    if (const char* v = env("M5N_MVTQ_R")) E.mvtq_r = atoi(v) == 2 ? 2 : 4;
    if (const char* v = env("M5N_XS")) E.xs = std::max(1, atoi(v));
    if (const char* v = env("M5N_READ_TOPK")) E.read_topk = std::min(TK, std::max(1, atoi(v)));
    if (const char* v = env("M5N_READ_RES")) E.read_res = atoi(v);
    E.pf_half = pf_half_env();
    if (const char* v = env("M5N_HG")) E.hg = atoi(v);
    if (const char* v = env("M5N_UP64")) E.up64 = atoi(v);
    if (const char* v = env("M5N_RUN_COPY")) E.run_copy = atoi(v);
    if (const char* v = env("M5N_DNR")) E.dnr = atoi(v);
    if (const char* v = env("M5N_RSPLIT")) E.rsplit = atoi(v);
    if (const char* v = env("M5N_RT_KEEP")) E.rt_keep = atoi(v);
    if (const char* v = env("M5N_PF_MOEH")) E.pf_moeh = atoi(v);
    if (const char* v = env("M5N_PF_ATTNH")) E.pf_attnh = atoi(v);
    if (const char* v = env("M5N_PF_IDXH")) E.pf_idxh = atoi(v);
    if (const char* v = env("M5N_MVB")) E.mv_blk = std::max(32, std::min(256, atoi(v)));
    if (const char* v = env("M5N_LM")) E.lm = std::max(1, std::min(64, atoi(v)));
    if (const char* v = env("M5N_LM_PF")) E.lm_pf = atoi(v);
    if (const char* v = env("M5N_LM_EVEN")) E.lm_even = atoi(v);
    if (const char* v = env("M5N_LM_PIPE")) E.lm_pipe = atoi(v);
    if (const char* v = env("M5N_LM_TAIL")) E.lm_tail = atoi(v);
    if (const char* v = env("M5N_PF_ZERO")) E.pf_zero = atoi(v);
    if (const char* v = env("M5N_OVL")) E.ovl = atoi(v);
    if (const char* v = env("M5N_GDP2")) E.gdp2 = atoi(v);
    if (const char* v = env("M5N_ATTN2")) E.attn2 = atoi(v);
    if (const char* v = env("M5N_IDXS")) E.idxs = atoi(v);
    if (const char* v = env("M5N_ATT3")) E.att3 = atoi(v);
    if (const char* v = env("M5N_KVR_MAX")) E.kvr_max = atoi(v);
    if (const char* v = env("M5N_ATTNL")) E.attnl = atoi(v);
    if (const char* v = env("M5N_DIDX")) E.didx = atoi(v);
    if (const char* v = env("M5N_TOPK2")) E.topk2 = atoi(v);
    if (const char* v = env("M5N_ATTNT")) E.attnT = atoi(v);
    if (const char* v = env("M5N_IDX2")) E.idx2 = atoi(v);
    if (const char* v = env("M5N_TKL")) E.tkl = atoi(v);
    if (const char* v = env("M5N_IDXSPLIT")) E.idx_split = atoi(v);
    if (const char* v = env("M5N_MV3")) E.mv3 = atoi(v);
    if (const char* v = env("M5N_ROUTER2")) E.router2 = atoi(v);
    if (const char* v = env("M5N_DN128")) E.pf_dn128 = atoi(v);
    if (const char* v = env("M5N_PREFETCH")) E.prefetch = atoi(v);
    if (const char* v = env("M5N_DEVCACHE")) E.devcache = atoi(v);
    if (const char* v = env("M5N_GRAPHS")) E.graphs = atoi(v);
    if (const char* v = env("M5N_DC_BLOCKS")) E.dc_blocks = std::max(1, atoi(v));
    if (const char* v = env("M5N_PF_RES")) E.pf_resfirst = atoi(v);
    if (const char* v = env("M5N_BAL")) g_bal = atoi(v);
    if (const char* v = env("M5N_RPW_UP")) E.rpw_up = atoi(v);
    if (const char* v = env("M5N_RPW_DN")) E.rpw_dn = atoi(v);
    if (const char* v = env("M5N_MV")) {
        if (std::string(v) == "old") E.mv_old = true;
        else std::sscanf(v, "%d,%d", &E.mv_big, &E.mv_mid);   // M5N_MV=BIG,MID: the row counts for 4 and 2 rows a warp
    }
}

// ------------------------------------------------------------------ serving (19 Dec): q4e's line protocol (q4e_serve.cpp, unchanged
// from engine-q4e) with this engine underneath, one conversation, one token a window (no drafts yet). The recurrent states (GDP's
// S and conv) go back only to a snapshot: one every M5N_SNAP_EVERY positions while a prompt is read and one at each prompt's end
// (M5N_SNAPS of them a card, the earliest dropped first); K/V rows past a rewind are written again. Since 24 Dec other conversations wait in RAM
// (m5n_park.cuh)
#include "m5n_park.cuh"
#include "m5n_vit.cuh"
struct M5nServe : q4e::ServeEngine {
    Model& M;
    Engine& E;
    int ctx;
    std::vector<int> toks;
    int pending = -1;
    int snap_every = 4096;
    int chunk_min = 16;   // fewer tokens than this read one at a time (M5N_CHUNK_MIN)
    Park pk;              // the conversations kept in RAM
    Stage stage;          // their way there
    struct Snap {
        int pos = -1, buf = -1;
        Park::Ram ram{};   // its copy there, when it has one
    };
    std::vector<Snap> snaps;
    std::shared_ptr<Park::Conv> link;   // the parked conversation that this one came from, or went into last
    int low = 0, pend = 0;              // the rows below `low` are still the ones `link` has; where the last prompt ended
    std::vector<float> hl;
    M5nServe(Model& m, Engine& e, int c) : M(m), E(e), ctx(c), hl((size_t) VOCAB) {
        if (const char* v = env("M5N_SNAP_EVERY")) snap_every = std::max(256, atoi(v));
        if (const char* v = env("M5N_CHUNK_MIN")) chunk_min = std::max(1, atoi(v));
        for (int il = 0; il < M.nb; ++il)
            if (M.cards[0].B[(size_t) il].kind == K_MQA) mqa.push_back(il);
        pk.bytes[0] = mqa.size() * PARK_BB, pk.bytes[1] = NC * snap_bytes(M);
    }
    // ------------------------------------------------------------------ conversations kept in RAM (m5n_park.cuh)
    std::vector<int> mqa;   // the attention blocks
    void park_setup(long mib) {   // --conversation-cache-mib (0 or less: not given); M5N_PARK_MIB wins
        if (mib <= 0) mib = 8192;
        if (const char* v = env("M5N_PARK_MIB")) mib = std::max(0, atoi(v));
        if (M.cards[0].snapbuf.size() < 6) mib = 0;   // (a conversation comes back with up to 5 of them)
        pk.budget = (size_t) mib << 20, pk.keep_free = (size_t) (env("M5N_PARK_FREE") ? std::max(0, atoi(env("M5N_PARK_FREE"))) : 6144) << 20;
        if (const char* v = env("M5N_PARK_MIN")) pk.min_len = std::max(1, atoi(v));
        if (pk.on()) stage.setup(std::max(pk.bytes[0], pk.bytes[1]));
        if (pk.on()) std::fprintf(stderr, "m5n serve: other conversations wait in up to %ld MiB of RAM (M5N_PARK_MIB)\n", mib);
    }
    long conversation_cache_mib() const override { return (long) (pk.budget >> 20); }
    void cards_wait() {
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
    }
    // the rows of positions a .. b - 1 and e's pieces: what the cards copy (parts) and what RAM does (rc: past M5N_KVRAM_ON the K/V rows are there).
    // Both cards have all rows: saved, one card's are enough (the V rows from card 1, the rest from card 0)
    void park_rows(const Park::Conv& e, int a, int b, bool save, std::vector<Stage::Part>& parts, RamCopy& rc) {
        const bool ram = M.cards[0].kv_ram;
        for (int i = a / PARK_POS; i * PARK_POS < b; ++i) {
            const int lo = std::max(a, i * PARK_POS), hi = std::min(b, (i + 1) * PARK_POS);
            parts.push_back({e.rows[(size_t) i]->p, {}});
            for (size_t m = 0; m < mqa.size(); ++m)
                for (int j = 0; j < 3; ++j) {
                    const size_t il = (size_t) mqa[m], row = (size_t) (j == 2 ? ID : HD) * 2, n = (size_t) (hi - lo) * row;
                    const size_t o = m * PARK_BB + (size_t) j * PARK_KB + (size_t) (lo - i * PARK_POS) * row;
                    if (ram && j < 2) {
                        uint8_t *h = parts.back().p + o, *r = (uint8_t*) (j ? M.hV : M.hK)[il] + (size_t) lo * row;
                        rc.add(save ? h : r, save ? r : h, n);
                        continue;
                    }
                    for (int c = 0; c < NC; ++c) {
                        if (save && c != (j == 1)) continue;
                        const Block& bl = M.cards[c].B[il];
                        parts.back().copy.push_back({c, (uint8_t*) (j == 0 ? bl.K : j == 1 ? bl.V : bl.Ki) + (size_t) lo * row, o, n});
                    }
                }
        }
    }
    // the states in snapshot buffer buf (-1: the engine's own, now) and r
    void park_states(const Park::Ram& r, int buf, std::vector<Stage::Part>& parts) {
        const size_t n = snap_bytes(M), s = (size_t) GHC * GV * GK * 4, v = (size_t) GCH_C * 3 * 4;
        parts.push_back({r->p, {}});
        auto& L = parts.back().copy;
        for (int c = 0; c < NC; ++c) {
            size_t o = (size_t) c * n;
            if (buf >= 0) {
                L.push_back({c, (uint8_t*) M.cards[c].snapbuf[(size_t) buf], o, n});
                continue;
            }
            for (const Block& b : M.cards[c].B)
                if (b.kind == K_GDP) L.push_back({c, (uint8_t*) b.S, o, s}), L.push_back({c, (uint8_t*) b.conv_st, o + s, v}), o += s + v;
        }
    }
    void park_copy(const std::vector<Stage::Part>& parts, RamCopy& rc, bool save) {
        stage.run(parts, save, [&](int c) { return M.cards[c].st; });
        rc.run();
        cards_wait();
    }
    // the engine's own conversation into the pool: into the one it came from when it only went on from its last prompt's end, else as a new one
    // (with that one's pieces below the fork). `need` is about to come back: it stays as it is. Both cards idle
    bool park(const Park::Conv* need) {
        const double t0 = now_s();
        const int len = (int) toks.size();
        const bool same = link && link.get() != need && low >= link->pend;
        std::vector<Park::Ram> rows;
        int have = 0;
        if (link) {
            have = std::min(low, (int) link->toks.size());
            rows.assign(link->rows.begin(), link->rows.begin() + (have + PARK_POS - 1) / PARK_POS);
            if (have % PARK_POS && (!same || rows.back().use_count() > 2)) rows.pop_back(), have -= have % PARK_POS;   // (no one else's piece is written)
        }
        std::vector<Snap*> keep;   // the first snapshot and the last three; and the end
        std::sort(snaps.begin(), snaps.end(), [](const Snap& a, const Snap& b) { return a.pos < b.pos; });
        for (size_t i = 0; i < snaps.size(); ++i)
            if (i == 0 || i + 3 >= snaps.size()) keep.push_back(&snaps[i]);
        const bool end = keep.empty() || keep.back()->pos != len;
        const size_t np = (size_t) (len + PARK_POS - 1) / PARK_POS;
        if (np * pk.bytes[0] + (keep.size() + end) * pk.bytes[1] > pk.budget) {
            std::fprintf(stderr, "m5n serve: a conversation of %d tokens is too long for M5N_PARK_MIB: not kept\n", len);
            return false;
        }
        const auto get = [&](int kind) {
            Park::Ram r;
            while (!(r = pk.take(kind)) && pk.drop_one(toks, same ? link.get() : nullptr, need))
                if (link && !same && std::find(pk.conv.begin(), pk.conv.end(), link) == pk.conv.end()) link.reset();
            return r;
        };
        const int at = have;
        while (rows.size() < np) {
            rows.push_back(get(0));
            if (!rows.back()) break;
        }
        std::vector<Park::Ram> st;
        for (size_t i = 0; i < keep.size() + end && rows.size() == np && rows.back(); ++i) {
            st.push_back(i < keep.size() && keep[i]->ram ? keep[i]->ram : get(1));
            if (!st.back()) break;
        }
        if (st.size() != keep.size() + end || !st.back()) {
            std::fprintf(stderr, "m5n serve: no room in RAM for a conversation of %d tokens: not kept\n", len);
            return false;
        }
        std::shared_ptr<Park::Conv> e = same ? link : std::make_shared<Park::Conv>();
        e->rows = std::move(rows), e->toks = toks, e->pend = pend;
        std::vector<Park::Snap> sn;
        std::vector<Stage::Part> parts;
        RamCopy rc;
        for (size_t i = 0; i < st.size(); ++i) {
            const bool own = i == keep.size();
            if (own || !keep[i]->ram) park_states(st[i], own ? -1 : keep[i]->buf, parts);
            if (!own) keep[i]->ram = st[i];
            sn.push_back({own ? len : keep[i]->pos, st[i]});
        }
        e->snaps = std::move(sn);
        park_rows(*e, at, len, true, parts, rc);
        park_copy(parts, rc, true);
        if (!same) pk.conv.push_back(e);
        e->used = ++pk.tick, link = e, low = len;
        std::fprintf(stderr, "m5n serve: a conversation of %d tokens kept in RAM (%d of them new) in %.0f ms; %zu there, %.1f GB\n", len, len - at, (now_s() - t0) * 1e3,
                     pk.conv.size(), (pk.held - pk.spare[0].size() * pk.bytes[0] - pk.spare[1].size() * pk.bytes[1]) / 1e9);
        return true;
    }
    // e back on the cards up to position k (one of its snapshots) for a prompt of n tokens
    void unpark(const std::shared_ptr<Park::Conv>& e, int k, int n) {
        const double t0 = now_s();
        E.kv_have = 0;   // (nothing of the rows there now is needed)
        if (M.cards[0].kv_ram) E.kv_set(0);   // the ring starts empty
        E.kv_fit(n);
        toks.assign(e->toks.begin(), e->toks.begin() + k);
        snaps.clear();
        std::vector<Stage::Part> parts;
        RamCopy rc;
        for (const Park::Snap& x : e->snaps)
            if (x.pos <= k) {
                const int buf = (int) snaps.size();
                park_states(x.r, buf, parts);
                snaps.push_back(Snap{x.pos, buf, x.r});
            }
        park_rows(*e, 0, k, false, parts, rc);
        park_copy(parts, rc, false);
        copy_states(snaps.back().buf, false);
        pending = -1, link = e, low = k, pend = k, e->used = ++pk.tick;
        std::fprintf(stderr, "m5n serve: a parked conversation is back at %d of its %zu tokens in %.0f ms\n", k, e->toks.size(), (now_s() - t0) * 1e3);
    }
    // before a request reads: a parked conversation that holds more of its prompt comes back; the engine's own one is kept when the prompt leaves it
    // before its last prompt's end (a next turn goes on from there, so nothing moves)
    void batch_adopt(const int* ids, int n) override {
        if (!pk.on() || n < 2) return;
        const int s = Park::common(toks, ids, n - 1);
        int own = s == (int) toks.size() ? s : 0, k = 0;
        for (const Snap& x : snaps)
            if (x.pos <= s) own = std::max(own, x.pos);
        std::shared_ptr<Park::Conv> e;
        for (const auto& x : pk.conv)
            if (const int r = Park::resume(*x, Park::common(x->toks, ids, n - 1)); r > k || (e && r == k && x->used > e->used)) e = x, k = r;
        const bool back = e && k >= own + pk.min_gain;
        if (pend - (back ? 0 : own) >= pk.min_len && (int) toks.size() >= pk.min_len) park(back ? e.get() : nullptr);
        if (back) unpark(e, k, n);
    }
    int vocab() const override { return VOCAB; }
    int max_context() const override { return ctx; }
    bool is_eos(int t) const override { return t == 2; }
    // 21 Dec: verify windows of up to wmax tokens (TWMAX with --lookup: prompt-lookup drafts; phase 4's window path, the token
    // path's bits for every row), else one token a window as before
    int wmax = 1, win_n = 0;
    int win_tok[TWMAX] = {};
    int max_window() const override { return wmax; }
    // 22 Dec: which drafts are worth a wider window, from two sources: the conversation (prompt lookup) and the model's MTP head. A
    // window of T tokens costs c[T] ms and the head fold + (k - 1) step ms for k drafts (measured as the reply runs); a lookup draft
    // that continues a match of m tokens stands with the chance hit[m] / all[m], the head's draft j with mh[j] / ma[j] (counted as
    // the reply runs, from a prior). Taken is what gives the most tokens a ms, often nothing; a head that does not pay rests, and is
    // tried again for a few rounds after 32, 64, .. 512 tokens. The written tokens are the same whatever is offered
    // The first c[] are what windows cost at the server's contexts: a prior that is too cheap offers drafts that do not pay in a first reply
    struct DraftPolicy {
        double c[TWMAX + 1] = {0, 11.2, 15.5, 20, 24}, hit[17], all[17], mh[TWMAX], ma[TWMAX], fold = 1.5, step = 1.3;
        std::vector<int> last;
        size_t at = 0;
        int m = 0, T = 0, src = 0;        // the last window: its drafts' source (0 none, 1 lookup, 2 the head)
        double t0 = 0;
        int probe = 0, wait = 32;         // rounds the head is tried for whatever its record; the rest after a try that failed
        size_t next_try = 0;
        long n_lk = 0, a_lk = 0, n_mt = 0, a_mt = 0, rounds = 0;
        DraftPolicy() {
            for (int i = 0; i < 17; ++i) all[i] = 8, hit[i] = 8 * (i < 3 ? 0.25 : i < 5 ? 0.45 : i < 8 ? 0.65 : i < 12 ? 0.8 : 0.92);
            start();
        }
        static int bk(int m) { return std::min(m, 16); }
        void start() {   // a new reply: the head's record starts from the prior, a first try right away
            for (int i = 0; i < TWMAX; ++i) ma[i] = 4, mh[i] = 4 * 0.55;
            probe = 8, wait = 32, next_try = 0, T = 0;
        }
        std::vector<int> next(const std::vector<int>& ctx, int K, int rows, const std::function<void(int*, int, double*)>& head) {
            const double now = now_s() * 1e3;
            if (T > 0 && ctx.size() > at && ctx.size() <= at + last.size() + 1) {   // the window before this one: its time, its drafts
                const double dt = now - t0;
                if (dt > 0.3 * c[T] && dt < 3 * c[T]) c[T] += 0.05 * (dt - c[T]);
                const int a = (int) (ctx.size() - at) - 1;
                for (int i = 0; i < (int) last.size() && i <= a; ++i) {
                    if (src == 1) {
                        const int b = bk(m + i);
                        all[b] = all[b] * 0.98 + 1, hit[b] = hit[b] * 0.98 + (i < a ? 1 : 0);
                    } else
                        ma[i] = ma[i] * 0.93 + 1, mh[i] = mh[i] * 0.93 + (i < a ? 1 : 0);
                }
                if (src == 1) n_lk += (long) last.size(), a_lk += a;
                if (src == 2) n_mt += (long) last.size(), a_mt += a;
            }
            ++rounds;
            int mm = 0;
            std::vector<int> d = K > 0 ? q4e::lookup_drafts(ctx, K, 2, 16, &mm) : std::vector<int>{};
            int best = 0;
            const double r1 = 1 / c[1];
            double r = r1, e = 1, ch = 1;
            for (int k = 1; k <= (int) d.size() && k < TWMAX; ++k) {
                const int b = bk(mm + k - 1);
                ch *= hit[b] / all[b], e += ch;
                if (e / c[k + 1] > r) r = e / c[k + 1], best = k;
            }
            d.resize((size_t) best);
            src = best ? 1 : 0;
            if (rows > 0 && K > 0) {
                int bm = 0;
                double rm = r;
                e = ch = 1;
                for (int k = 1; k <= K && k < TWMAX; ++k) {
                    ch *= mh[k - 1] / ma[k - 1], e += ch;
                    const double q = e / (c[k + 1] + fold + (k - 1) * step);
                    if (q > rm) rm = q, bm = k;
                }
                if (bm > 0) wait = 32;
                else if (!best && probe > 0) {
                    bm = 1;
                    if (--probe == 0) next_try = ctx.size() + (size_t) wait, wait = std::min(2 * wait, 512);
                } else if (!best && ctx.size() >= next_try) {
                    ma[0] = 4, mh[0] = 4 * 0.5, probe = 7, bm = 1;
                }
                if (bm > 0) {
                    double t[2] = {};
                    d.assign((size_t) bm, 0);
                    head(d.data(), bm, t);
                    fold += 0.05 * (std::min(t[0], 3 * fold) - fold);
                    if (bm > 1) step += 0.05 * (std::min(t[1] / (bm - 1), 3 * step) - step);
                    best = bm, src = 2;
                }
            }
            last = d, at = ctx.size(), m = mm, T = 1 + best, t0 = now_s() * 1e3;
            return d;
        }
    } dp;
    int mt_rows = 0;       // the trunk's hidden rows of the last commit, not read by the head yet
    bool mt_win = false;   // ... in the window's rows (else the one-token path's)
    bool mt_on = false;
    // k drafts of the MTP head: it reads the last commit's rows with the tokens after them (the end of ctx), then goes on by itself
    void head_drafts(const std::vector<int>& ctx, int* d, int k, double* t) {
        const float* h[NC] = {mt_win ? M.cards[0].win.xa : M.cards[0].xa, mt_win ? M.cards[1].win.xa : M.cards[1].xa};
        const double t0 = now_s();
        d[0] = E.mtp_fold(ctx.data() + ctx.size() - (size_t) mt_rows, mt_rows, h, N);
        const double t1 = now_s();
        E.mtp_more(d, k);
        t[0] = (t1 - t0) * 1e3, t[1] = (now_s() - t1) * 1e3;
        mt_rows = 0;
    }
    std::function<std::vector<int>(const std::vector<int>&, int)> own_drafts(int lookup) override {
        if (wmax < 2 || (env("M5N_LOOKUP_POLICY") && atoi(env("M5N_LOOKUP_POLICY")) == 0)) return nullptr;
        return [this, lookup](const std::vector<int>& ctx, int room) {
            return dp.next(ctx, std::min({lookup, room, wmax - 1}), mt_on ? mt_rows : 0, [&](int* d, int k, double* t) { head_drafts(ctx, d, k, t); });
        };
    }
    const std::vector<int>& tokens() const override { return toks; }
    std::string info() const override { return "model=mistral5-nano engine_build=m5n"; }
    // pictures (GENI): a run of [IMG] tokens a picture in the server's ids, the rows m5n_vis made (the model's width)
    int image_pad() const override { return 10; }
    int image_width() const override { return N; }
    void set_images(const std::vector<q4e::Image>& images) override { E.imgs = images; }
    // ------------------------------------------------------------------ a picture's rows on the cards (24 Dec, m5n_vit.cuh)
    // VIS PIXELS<tab>OUT (paths): PIXELS as m5n_vis --pixels writes it (int32 'SVP1', gx, gy patches, 14; then gy * 14 rows of gx * 14 pixels, 3
    // normalized floats each); the rows go to OUT as the record GENI reads. The answer: VIS <rows> <ms>, or ERR <why> with nothing changed
    std::unique_ptr<vit::Vit> vis;
    std::string own_command(const std::string& line) override {
        if (line.compare(0, 4, "VIS ") != 0) return "";
        const double t0 = now_s();
        std::vector<float> pix, rows;
        int gx = 0, gy = 0, n = 0, k[NC] = {}, got = 0;
        std::string out;
        try {
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("expected PIXELS<tab>OUT");
            out = line.substr(tab + 1);
            if (!M.cards[0].pf.cb) throw std::runtime_error("no chunk reader (M5N_CHUNK=0)");
            if (!vis) {
                if (!env("M5N_MMPROJ")) throw std::runtime_error("M5N_MMPROJ (the mmproj GGUF) is not set");
                vis.reset(new vit::Vit(env("M5N_MMPROJ")));
            }
            std::ifstream f(line.substr(4, tab - 4), std::ios::binary);
            int32_t h[4] = {};
            if (!f.read((char*) h, 16) || h[0] != 0x31505653 || h[3] != vit::PS) throw std::runtime_error("cannot read the pixels");
            gx = h[1], gy = h[2];
            if (const char* why = vit::Vit::bad_grid(gx, gy)) throw std::runtime_error(why);
            pix.resize((size_t) gx * gy * vit::PIX);
            if (!f.read((char*) pix.data(), (std::streamsize) (pix.size() * 4))) throw std::runtime_error("short pixels");
            n = vit::Vit::rows_of(gx, gy);
            rows.resize((size_t) n * vit::OUT);
            if (!vis->ram && mem_available() < vis->ram_n + ((size_t) 4 << 30)) throw std::runtime_error("too little free RAM for the encoder's weights");
            vis->load();
            for (got = 0; got < NC; ++got) {   // expert slots for the work (both cards idle)
                Card& K = M.cards[got];
                CK(cudaSetDevice(got));
                CK(cudaDeviceSynchronize());
                k[got] = E.lm_borrow(K, vis->need((gy / 2 + 1) / 2 * 2 * gx, gx * gy));
            }
        } catch (const std::exception& ex) {
            for (int c = 0; c < got; ++c) E.lm_return(M.cards[c], k[c]);
            return std::string("ERR VIS: ") + ex.what();
        }
        g_pool.both([&](int c) {
            Card& K = M.cards[c];
            auto& d = vis->dv[c];
            d.st = K.st, d.cp = K.pf.cps, d.cb = K.pf.cb;
            vis->run(c, NC, pix.data(), gx, gy, rows.data(), K.pool + (size_t) (K.slots - K.pf.held - k[c]) * HALF_EXP, [&] { E.bar.wait(NC); });
        });
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaDeviceSynchronize());
            E.lm_return(M.cards[c], k[c]);
        }
        const int32_t h[5] = {0x31455653, n, n, 1, vit::OUT};
        std::ofstream f(out, std::ios::binary);
        f.write((const char*) h, sizeof h);
        f.write((const char*) rows.data(), (std::streamsize) (rows.size() * 4));
        f.close();
        if (!f) return "ERR VIS: cannot write the rows";
        char b[64];
        std::snprintf(b, sizeof b, "VIS %d %.0f", n, 1000 * (now_s() - t0));
        return b;
    }

    // the token at the next position on both cards; the greedy next token (head) or -1
    int step(int tok, bool head) {
        const int pos = (int) toks.size();
        E.kv_have = pos;
        E.kv_need(pos + 1);
        E.set_emb(tok, pos);
        g_pool.both([&](int c) { E.token_any(c, pos, head); });
        return head ? (E.am[0][0] >= E.am[1][0] ? f2i(E.am[0][1]) : f2i(E.am[1][1])) : -1;
    }
    void copy_states(int buf, bool save) {
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            Card& K = M.cards[c];
            float* p = K.snapbuf[(size_t) buf];
            for (auto& b : K.B) {
                if (b.kind != K_GDP) continue;
                const size_t s = (size_t) GHC * GV * GK * 4, v = (size_t) GCH_C * 3 * 4;
                if (save) {
                    CK(cudaMemcpyAsync(p, b.S, s, cudaMemcpyDeviceToDevice, K.st));
                    CK(cudaMemcpyAsync((uint8_t*) p + s, b.conv_st, v, cudaMemcpyDeviceToDevice, K.st));
                } else {
                    CK(cudaMemcpyAsync(b.S, p, s, cudaMemcpyDeviceToDevice, K.st));
                    CK(cudaMemcpyAsync(b.conv_st, (uint8_t*) p + s, v, cudaMemcpyDeviceToDevice, K.st));
                }
                p = (float*) ((uint8_t*) p + s + v);
            }
            CK(cudaStreamSynchronize(K.st));
        }
    }
    void snapshot() {
        const int buf = snap_take((int) toks.size());
        if (buf >= 0) copy_states(buf, true);
    }
    // a buffer for a snapshot at pos, recorded (the earliest position's when all are taken); -1: none (no buffers, or one at pos)
    int snap_take(int pos) {
        const int nb = (int) M.cards[0].snapbuf.size();
        if (nb == 0) return -1;
        for (const Snap& s : snaps)
            if (s.pos == pos) return -1;
        int buf = -1;
        std::vector<bool> used((size_t) nb, false);
        for (const Snap& s : snaps) used[(size_t) s.buf] = true;
        for (int i = 0; i < nb && buf < 0; ++i)
            if (!used[(size_t) i]) buf = i;
        if (buf < 0) {   // all taken: the earliest position's goes
            size_t lo = 0;
            for (size_t i = 1; i < snaps.size(); ++i)
                if (snaps[i].pos < snaps[lo].pos) lo = i;
            buf = snaps[lo].buf;
            snaps.erase(snaps.begin() + (long) lo);
        }
        snaps.push_back(Snap{pos, buf});
        return buf;
    }
    int rewind(int p) override {
        pending = -1;
        mt_rows = 0;
        if (p >= (int) toks.size()) return (int) toks.size();
        int best = -1;
        for (size_t i = 0; i < snaps.size(); ++i)
            if (snaps[i].pos <= p && (best < 0 || snaps[i].pos > snaps[(size_t) best].pos)) best = (int) i;
        int kept = 0;
        if (best >= 0) {
            kept = snaps[(size_t) best].pos;
            copy_states(snaps[(size_t) best].buf, false);
        } else {
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(c));
                for (auto& b : M.cards[c].B)
                    if (b.kind == K_GDP) {
                        CK(cudaMemset(b.conv_st, 0, (size_t) GCH_C * 3 * 4));
                        CK(cudaMemset(b.S, 0, (size_t) GHC * GV * GK * 4));
                    }
                CK(cudaDeviceSynchronize());
            }
        }
        snaps.erase(std::remove_if(snaps.begin(), snaps.end(), [&](const Snap& s) { return s.pos > kept; }), snaps.end());
        toks.resize((size_t) kept);
        low = std::min(low, kept);
        std::fprintf(stderr, "m5n serve: back to position %d (asked %d), %zu snapshots kept\n", kept, p, snaps.size());
        return kept;
    }
    // tests of writing and next turns deep in a context without reading it again: M5N_STATE_SAVE=FILE keeps the conversation after a prompt of
    // 100,000 tokens or more (its tokens, snapshots, K/V and indexer rows: 10 KB a token), M5N_STATE_LOAD=FILE starts the server with it
    void state_io(const char* path, bool save) {
        const double t0 = now_s();
        std::FILE* f = std::fopen(path, save ? "wb" : "rb");
        if (!f) throw std::runtime_error(std::string("cannot open ") + path);
        const size_t B = (size_t) 64 << 20;
        uint8_t* h = nullptr;
        CK(cudaHostAlloc((void**) &h, B, cudaHostAllocPortable));
        const auto io = [&](void* p, size_t n) { if ((save ? std::fwrite(p, 1, n, f) : std::fread(p, 1, n, f)) != n) throw std::runtime_error(std::string(path) + ": short"); };
        const auto rows = [&](int c0, int c1, const std::function<uint8_t*(int)>& at, size_t n) {   // n bytes of card c0 (save) / into cards c0 .. c1 (load)
            for (size_t o = 0; o < n; o += B) {
                const size_t k = std::min(B, n - o);
                if (save) { CK(cudaSetDevice(c0)); CK(cudaMemcpy(h, at(c0) + o, k, cudaMemcpyDeviceToHost)); }
                io(h, k);
                if (!save) for (int c = c0; c <= c1; ++c) { CK(cudaSetDevice(c)); CK(cudaMemcpy(at(c) + o, h, k, cudaMemcpyHostToDevice)); }
            }
        };
        int hd[4] = {0x6d356e31, (int) toks.size(), (int) snaps.size(), M.nb};
        io(hd, sizeof hd);
        if (hd[0] != 0x6d356e31 || hd[3] != M.nb || hd[1] > ctx) throw std::runtime_error(std::string(path) + ": not a state of this model and context");
        toks.resize((size_t) hd[1]), snaps.resize((size_t) hd[2]);
        io(toks.data(), toks.size() * 4);
        for (Snap& sn : snaps) io(&sn.pos, 4), io(&sn.buf, 4);
        if (!save) E.kv_have = 0, E.kv_fit((int) toks.size());
        const bool ram = M.cards[0].kv_ram;
        for (const Snap& sn : snaps)
            for (int c = 0; c < NC; ++c) rows(c, c, [&](int k) { return (uint8_t*) M.cards[k].snapbuf[(size_t) sn.buf]; }, snap_bytes(M));
        for (int il = 0; il < M.nb; ++il)
            if (M.cards[0].B[(size_t) il].kind == K_MQA)
                for (int j = 0; j < 3; ++j)
                    if (ram && j < 2) io((j ? M.hV : M.hK)[(size_t) il], toks.size() * HD * 2);
                    else rows(0, NC - 1, [&](int c) { const Block& b = M.cards[c].B[(size_t) il]; return (uint8_t*) (j == 0 ? b.K : j == 1 ? b.V : b.Ki); }, toks.size() * (j == 2 ? ID : HD) * 2);
        CK(cudaFreeHost(h));
        std::fclose(f);
        if (!save) {
            for (const Snap& sn : snaps)
                if (sn.pos == (int) toks.size()) copy_states(sn.buf, false);
            pend = (int) toks.size();
        }
        std::fprintf(stderr, "m5n serve: a conversation of %zu tokens %s in %.1f s\n", toks.size(), save ? "saved" : "loaded", now_s() - t0);
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        const int next = read_prompt(ids, n, chunk_done);
        pend = (int) toks.size();
        return next;
    }
    int read_prompt(const int* ids, int n, const std::function<bool(int)>& chunk_done) {
        pending = -1;
        if (const char* lf = env("M5N_LIVE"))   // (tests: NAME=VALUE lines read again before every prompt)
            if (std::FILE* f = std::fopen(lf, "r")) {
                char l[256];
                while (std::fgets(l, sizeof l, f))
                    if (char* q = std::strchr(l, '=')) *q = 0, q[1 + std::strcspn(q + 1, "\n")] = 0, setenv(l, q + 1, 1);
                std::fclose(f);
                engine_env(E);
            }
        if (dp.rounds)
            std::fprintf(stderr, "m5n serve: drafts of the last reply: %ld rounds; from the conversation %ld of %ld stood, from the MTP head %ld of %ld; "
                                 "a window of 1-4 tokens %.1f %.1f %.1f %.1f ms, the head %.1f + %.1f ms\n",
                         dp.rounds, dp.a_lk, dp.n_lk, dp.a_mt, dp.n_mt, dp.c[1], dp.c[2], dp.c[3], dp.c[4], dp.fold, dp.step);
        dp.start();
        dp.n_lk = dp.a_lk = dp.n_mt = dp.a_mt = dp.rounds = 0;
        mt_rows = 0, E.mtp_n = 0;   // the head's memory starts with the reply
        ReadPower::Hold power_hold(n);   // M5N_READ_POWER: the higher limit while a long read runs (q4e's)
        int next = -1;
        const int TC = M.cards[0].pf.TCm;
        E.kv_have = (int) toks.size();
        E.kv_fit((int) toks.size() + n);
        std::unique_ptr<Engine::ReadHold> hold;
        if (TC > 0 && n >= chunk_min) hold.reset(new Engine::ReadHold(E, n));
        for (int i = 0; i < n;) {
            const int pos = (int) toks.size();
            int T = n - i;
            if (TC > 0 && T >= chunk_min && E.lm > 1) {   // M5N_LM: up to lm of the chunks below as a group, layer by layer; the
                // snapshots where the chunk loop takes them, each written block by block as its chunk passes (snap_layer)
                int Ts[64], nk = 0, q = 0;
                std::vector<std::pair<int, int>> gs;   // (chunk, snapshot buffer)
                const int lmx = E.lm_take((n - i + TC - 1) / TC);
                while (nk < lmx && n - i - q >= chunk_min) {
                    const int pc = pos + q, snap_at = (pc / snap_every + 1) * snap_every;
                    int t = std::min(n - i - q, TC);
                    if (pc + t > snap_at) t = snap_at - pc;
                    Ts[nk++] = t, q += t;
                    if (i + q < n && (pos + q) % snap_every == 0) {
                        const int buf = snap_take(pos + q);
                        if (buf >= 0) gs.push_back({nk - 1, buf});
                    }
                }
                if (pos + q > ctx) throw std::runtime_error("the prompt is longer than the context");
                const bool last = i + q == n;
                bool stop = false;
                next = E.run_group(ids + i, pos, Ts, nk, last, [&](int il, int) {   // progress a block; a stop waits for the group
                    if (il + 1 < M.nb && !chunk_done(i + (int) ((long long) q * (il + 1) / M.nb))) stop = true;
                }, &gs);
                toks.insert(toks.end(), ids + i, ids + i + q);
                i += q;
                if (!chunk_done(i) || stop) return -1;
                continue;
            }
            if (TC > 0 && T >= chunk_min) {   // a chunk (phase 3): up to TC tokens, cut at the next snapshot's position
                T = std::min(T, TC);
                const int snap_at = (pos / snap_every + 1) * snap_every;
                if (pos + T > snap_at) T = snap_at - pos;
                if (pos + T > ctx) throw std::runtime_error("the prompt is longer than the context");
                const bool last = i + T == n;
                next = E.run_chunk(ids + i, pos, T, last);
                toks.insert(toks.end(), ids + i, ids + i + T);
                i += T;
                if (!last && toks.size() % (size_t) snap_every == 0) snapshot();
                if (!chunk_done(i)) return -1;
                continue;
            }
            if (pos >= ctx) throw std::runtime_error("the prompt is longer than the context");
            const bool last = i == n - 1;
            next = step(ids[i], last);
            toks.push_back(ids[i]);
            ++i;
            if (!last && toks.size() % (size_t) snap_every == 0) snapshot();
            if ((i % 16 == 0 || last) && !chunk_done(i)) return -1;
        }
        snapshot();   // the prompt's end: where the next request of this conversation most likely goes on
        if (n >= 100000 && env("M5N_STATE_SAVE")) state_io(env("M5N_STATE_SAVE"), true);
        return next;
    }
    void verify(const int* win, int n, int* next) override {
        if (n < 1 || n > wmax) throw std::runtime_error("m5n: a window of " + std::to_string(n) + " tokens");
        if ((int) toks.size() + n > ctx) throw std::runtime_error("the context is full");
        if (n == 1) {
            next[0] = step(win[0], true);
            pending = win[0];
            win_n = 0;
            return;
        }
        E.kv_have = (int) toks.size();
        E.kv_need((int) toks.size() + n);
        E.run_window(win, (int) toks.size(), n, next);   // K/V rows and GDP states through all n; commit keeps the accepted ones
        std::copy(win, win + n, win_tok);
        win_n = n;
        pending = -1;
    }
    void commit(int a) override {
        if (win_n > 1) {
            if (a < 0 || a >= win_n) throw std::runtime_error("m5n: commit past its window");
            E.window_keep(a, win_n);   // the GDP states as after row a (K/V rows past it are written again later)
            toks.insert(toks.end(), win_tok, win_tok + a + 1);
            win_n = 0;
            mt_rows = a + 1, mt_win = true;
            return;
        }
        if (a != 0 || pending < 0) throw std::runtime_error("m5n: commit without its verify");
        toks.push_back(pending);
        pending = -1;
        mt_rows = 1, mt_win = false;
    }
    // 21 Dec: a sampled pick's candidates on the cards (q4e_serve's Picker::pick(e, ..)): row r's k highest (k_top_keys on each
    // card's half, the two lists merged here), and single raw logits by id (k_gather_row)
    unsigned long long *tk_d[NC][2] = {}, *tk_h[NC] = {};
    int *tg_id[NC] = {}, *tg_hid = nullptr;
    float *tg_out[NC] = {}, *tg_hout[NC] = {};
    static constexpr int TK_MAX = 1024;
    const float* row_dev(int c, int r) const {
        if (win_n > 1) return r >= 0 && r < win_n ? M.cards[c].win.logits + (size_t) r * VH : nullptr;
        return r == 0 ? M.cards[c].logits : nullptr;
    }
    void tk_alloc() {
        if (tk_h[0]) return;
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            for (int i = 0; i < 2; ++i) CK(cudaMalloc((void**) &tk_d[c][i], (size_t) (VH / 2048 + 1) * TK_MAX * 8));
            CK(cudaHostAlloc((void**) &tk_h[c], (size_t) TK_MAX * 8, cudaHostAllocPortable));
            CK(cudaMalloc((void**) &tg_id[c], TK_MAX * 4));
            CK(cudaMalloc((void**) &tg_out[c], TK_MAX * 4));
            CK(cudaHostAlloc((void**) &tg_hout[c], TK_MAX * 4, cudaHostAllocPortable));
        }
        CK(cudaHostAlloc((void**) &tg_hid, TK_MAX * 4, cudaHostAllocPortable));
    }
    int top_logits(int r, int k, float* vals, int* ids) override {
        if (k < 1 || k > TK_MAX || !row_dev(0, r)) return -1;
        tk_alloc();
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            int n = VH, blocks = (n + 2047) / 2048, cur = 0;
            k_top_keys<<<blocks, 1024, 0, K.st>>>(row_dev(c, r), nullptr, n, VH * c, k, tk_d[c][cur]);
            while (blocks > 1) {
                n = blocks * k, blocks = (n + 2047) / 2048;
                k_top_keys<<<blocks, 1024, 0, K.st>>>(nullptr, tk_d[c][cur], n, 0, k, tk_d[c][1 - cur]);
                cur = 1 - cur;
            }
            CK(cudaMemcpyAsync(tk_h[c], tk_d[c][cur], (size_t) k * 8, cudaMemcpyDeviceToHost, K.st));
        }
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
        int a = 0, b = 0;   // both lists descending: merge the first k
        for (int i = 0; i < k; ++i) {
            const unsigned long long key = (b >= k || (a < k && tk_h[0][a] > tk_h[1][b])) ? tk_h[0][a++] : tk_h[1][b++];
            const uint32_t o = (uint32_t) (key >> 32), u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
            std::memcpy(&vals[i], &u, 4);
            ids[i] = (int) ~(uint32_t) key;
        }
        return k;
    }
    bool logits_at(int r, const int* ids, int n, float* out) override {
        if (n < 0 || n > TK_MAX || !row_dev(0, r)) return false;
        if (n == 0) return true;
        tk_alloc();
        std::memcpy(tg_hid, ids, (size_t) n * 4);
        for (int c = 0; c < NC; ++c) {
            Card& K = M.cards[c];
            CK(cudaSetDevice(c));
            CK(cudaMemcpyAsync(tg_id[c], tg_hid, (size_t) n * 4, cudaMemcpyHostToDevice, K.st));
            k_gather_row<<<(n + 255) / 256, 256, 0, K.st>>>(row_dev(c, r), VH * c, VH, tg_id[c], n, tg_out[c]);
            CK(cudaMemcpyAsync(tg_hout[c], tg_out[c], (size_t) n * 4, cudaMemcpyDeviceToHost, K.st));
        }
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaStreamSynchronize(M.cards[c].st));
        }
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= VOCAB) return false;
            out[i] = tg_hout[ids[i] / VH][i];
        }
        return true;
    }
    const float* logits(int r) override {
        if (win_n > 1) {   // a window's row r (both halves)
            if (r < 0 || r >= win_n) return nullptr;
            E.window_logits(r);
            return E.hlog;
        }
        if (r != 0) return nullptr;
        for (int c = 0; c < NC; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemcpy(hl.data() + (size_t) VH * c, M.cards[c].logits, (size_t) VH * 4, cudaMemcpyDeviceToHost));
        }
        return hl.data();
    }
};

static int serve_main(int argc, char** argv) {
    const q4e::ServeArgs a = q4e::parse_serve_args(argc, argv);
    ReadPower::get().at_start();   // a limit left raised by an engine killed mid-read goes back
    const int nsnap = env("M5N_SNAPS") ? std::max(0, atoi(env("M5N_SNAPS"))) : 12;
    const int chunk = env("M5N_CHUNK") ? std::max(0, atoi(env("M5N_CHUNK"))) : 4096;   // 0: the prompt one token at a time; 22 Dec: 4096 (33k 922 -> 980 tok/s, fast 1,295 -> 1,445)
    mtp_beside(a.model);
    Model* M = new Model(a.model);
    const bool win = a.lookup > 0;   // 21 Dec: prompt-lookup drafts verified in windows of up to TWMAX tokens
    load_model(*M, a.max_ctx, -1, nsnap, chunk, win);
    Engine* E = new Engine(*M);
    engine_env(*E);
    if (chunk > 0) CK(cudaHostAlloc((void**) &E->hembT, (size_t) chunk * N * 4, cudaHostAllocPortable));
    if (win) CK(cudaHostAlloc((void**) &E->hembW, (size_t) TWMAX * N * 4, cudaHostAllocPortable));
    M5nServe S(*M, *E, a.max_ctx);
    S.park_setup(a.cache_mib);
    if (env("M5N_STATE_LOAD")) S.state_io(env("M5N_STATE_LOAD"), false);
    if (win) S.wmax = TWMAX;
    if (win && M->mtp_il >= 0) {
        CK(cudaHostAlloc((void**) &E->hembM, (size_t) TWMAX * N * 4, cudaHostAllocPortable));
        S.mt_on = true;
    }
    std::fprintf(stderr, "m5n serve: %s%s\n", win ? "drafts in windows of up to 4 tokens: from the conversation" : "one token a window",
                 S.mt_on ? " and from the MTP head" : "");
    return q4e::serve(S, a);
}

int main(int argc, char** argv) {
    if (q4e::wants_serve(argc, argv)) {
        try {
            return serve_main(argc, argv);
        } catch (const std::exception& ex) {
            std::printf("ERR %s\n", ex.what());
            std::fflush(stdout);
            std::fprintf(stderr, "m5n: %s\n", ex.what());
            return 1;
        }
    }
    std::string model, toks_path, dump;
    int gen = 0, slots = -1, ctx = 8192, last = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i + 1];
        else if (a == "--tokens") toks_path = argv[i + 1];
        else if (a == "--gen") gen = atoi(argv[i + 1]);
        else if (a == "--dump") dump = argv[i + 1];
        else if (a == "--slots") slots = atoi(argv[i + 1]);
        else if (a == "--ctx") ctx = atoi(argv[i + 1]);
        else if (a == "--last") last = atoi(argv[i + 1]);   // logits.bin: only the prompt's last N positions (0: all)
    }
    if (model.empty() || toks_path.empty()) {
        std::fprintf(stderr, "m5n --model NANO.gguf --tokens tokens.bin [--gen N] [--dump DIR] [--ctx C] [--slots S]\n"
                             "m5n --serve --native NANO.gguf [--max-context N]   (q4e's line protocol on stdin / stdout)\n");
        return 1;
    }
    std::vector<int> toks;
    {
        std::ifstream f(toks_path, std::ios::binary);
        int32_t t;
        while (f.read((char*) &t, 4)) toks.push_back(t);
    }
    const int chunk0 = env("M5N_CHUNK") ? std::max(0, atoi(env("M5N_CHUNK"))) : 0;   // the prompt in chunks of this many (phase 3)
    int chunk = chunk0;
    int wT = env("M5N_WIN") ? std::min(TWMAX, std::max(1, atoi(env("M5N_WIN")))) : 1;   // verify windows of wT tokens (phase 4 test)
    int mtpk = env("M5N_MTP_K") ? std::min(TWMAX - 1, std::max(0, atoi(env("M5N_MTP_K")))) : 0;   // MTP drafts a window (phase 4)
    if (mtpk > 0) wT = mtpk + 1;
    int drafts[TWMAX] = {}, nd = 0;   // the head's drafts for the next window
    mtp_beside(model);
    Model M(model);
    load_model(M, ctx, slots, 0, chunk, wT > 1);
    std::vector<std::thread> th;
    bool old = env("M5N_OLD") != nullptr;
    Engine E(M);
    E.kv_need(ctx);   // (the test program: the whole context's rows from the start)
    if (mtpk > 0) {
        if (M.mtp_il < 0) throw std::runtime_error("M5N_MTP_K needs the GGUF's MTP head (and M5N_MTP not 0)");
        CK(cudaHostAlloc((void**) &E.hembM, (size_t) TWMAX * N * 4, cudaHostAllocPortable));
    }
    if (const char* v = env("M5N_DEC")) E.dec = atoi(v);
    if (const char* v = env("M5N_MVU")) E.mv_unr = atoi(v);
    if (const char* v = env("M5N_MVQG")) E.mvq_g = atoi(v);
    if (const char* v = env("M5N_MVS")) E.mvs = atoi(v);
    if (const char* v = env("M5N_MIRROR")) E.mirror = atoi(v);
    if (const char* v = env("M5N_WEXP")) E.wexp = atoi(v);
    if (const char* v = env("M5N_DN_DIRECT")) E.dn_direct = atoi(v);
    if (const char* v = env("M5N_WGRAPH")) E.wgraph = atoi(v);
    if (const char* v = env("M5N_WOVL")) E.wovl = atoi(v);
    if (const char* v = env("M5N_LDPAR")) E.ldpar = atoi(v);
    if (const char* v = env("M5N_GDP4")) E.gdp4 = atoi(v);
    if (const char* v = env("M5N_WDIR")) E.wdir = atoi(v);
    if (const char* v = env("M5N_WMIR")) E.wmir = atoi(v);
    if (const char* v = env("M5N_GDPB")) E.gdpb = atoi(v);
    if (const char* v = env("M5N_HG3")) E.hg3 = atoi(v);
    if (const char* v = env("M5N_RKEEP")) E.rkeep = atoi(v);
    if (const char* v = env("M5N_RKEEP_H")) E.rk_h = std::max(1.f, (float) atof(v));
    if (const char* v = env("M5N_RTS")) E.rts = atoi(v);
    if (const char* v = env("M5N_MVQ_MID")) E.mvq_mid = atoi(v);
    if (const char* v = env("M5N_MVTQ_R")) E.mvtq_r = atoi(v) == 2 ? 2 : 4;
    if (const char* v = env("M5N_XS")) E.xs = std::max(1, atoi(v));
    if (const char* v = env("M5N_READ_TOPK")) E.read_topk = std::min(TK, std::max(1, atoi(v)));
    if (const char* v = env("M5N_READ_RES")) E.read_res = atoi(v);
    E.pf_half = pf_half_env();
    if (const char* v = env("M5N_HG")) E.hg = atoi(v);
    if (const char* v = env("M5N_UP64")) E.up64 = atoi(v);
    if (const char* v = env("M5N_RUN_COPY")) E.run_copy = atoi(v);
    if (const char* v = env("M5N_DNR")) E.dnr = atoi(v);
    if (const char* v = env("M5N_RSPLIT")) E.rsplit = atoi(v);
    if (const char* v = env("M5N_RT_KEEP")) E.rt_keep = atoi(v);
    if (const char* v = env("M5N_PF_MOEH")) E.pf_moeh = atoi(v);
    if (const char* v = env("M5N_PF_ATTNH")) E.pf_attnh = atoi(v);
    if (const char* v = env("M5N_PF_IDXH")) E.pf_idxh = atoi(v);
    if (const char* v = env("M5N_MVB")) E.mv_blk = std::max(32, std::min(256, atoi(v)));
    if (const char* v = env("M5N_LM")) E.lm = std::max(1, std::min(64, atoi(v)));
    if (const char* v = env("M5N_LM_PF")) E.lm_pf = atoi(v);
    if (const char* v = env("M5N_LM_EVEN")) E.lm_even = atoi(v);
    if (const char* v = env("M5N_LM_PIPE")) E.lm_pipe = atoi(v);
    if (const char* v = env("M5N_LM_TAIL")) E.lm_tail = atoi(v);
    if (const char* v = env("M5N_PF_ZERO")) E.pf_zero = atoi(v);
    if (const char* v = env("M5N_RPW_UP")) E.rpw_up = atoi(v);
    if (const char* v = env("M5N_RPW_DN")) E.rpw_dn = atoi(v);
    if (const char* v = env("M5N_MV")) {
        if (std::string(v) == "old") E.mv_old = true;
        else std::sscanf(v, "%d,%d", &E.mv_big, &E.mv_mid);   // M5N_MV=BIG,MID: the row counts for 4 and 2 rows a warp
    }
    E.dump = dump;
    E.dump_layers = !dump.empty() && env("M5N_DUMP_LAYERS");
    if (E.dump_layers) E.lay.resize(M.nb);
    // M5N_SWEEP="cfg;cfg;..." (19 Dec): the same prompt and writing once a configuration, the model loaded once; cfg: old | key=val,...
    // with dec, up, dn, mv (old or BIG/MID). Run r's logits in DUMP/logits.bin (r 0) or DUMP/logits.rR.bin, its tokens likewise.
    std::vector<std::string> sweep{""};
    if (const char* v = env("M5N_SWEEP")) {
        sweep.clear();
        std::string s = v, cur;
        for (char ch : s + ";")
            if (ch == ';') { if (!cur.empty()) sweep.push_back(cur); cur.clear(); }
            else cur += ch;
    }
    if (const char* v = env("M5N_PF_UP")) E.pf_up = atoi(v) == 16 ? 16 : 8;
    if (const char* v = env("M5N_PF_GEMM")) E.pf_gemm = atoi(v);
    if (const char* v = env("M5N_PF_DN")) E.pf_dn = atoi(v) == 6 ? 6 : 4;
    if (const char* v = env("M5N_PF_GEMM")) E.pf_gemm = atoi(v);
    if (const char* v = env("M5N_BAL")) g_bal = atoi(v);
    if (const char* v = env("M5N_OVL")) E.ovl = atoi(v);
    if (const char* v = env("M5N_ATTN2")) E.attn2 = atoi(v);
    if (const char* v = env("M5N_IDXS")) E.idxs = atoi(v);
    if (const char* v = env("M5N_ATT3")) E.att3 = atoi(v);
    if (const char* v = env("M5N_KVR_MAX")) E.kvr_max = atoi(v);
    if (const char* v = env("M5N_ATTNL")) E.attnl = atoi(v);
    if (const char* v = env("M5N_DIDX")) E.didx = atoi(v);
    if (const char* v = env("M5N_TOPK2")) E.topk2 = atoi(v);
    if (const char* v = env("M5N_ATTNT")) E.attnT = atoi(v);
    if (const char* v = env("M5N_IDX2")) E.idx2 = atoi(v);
    if (const char* v = env("M5N_TKL")) E.tkl = atoi(v);
    if (const char* v = env("M5N_IDXSPLIT")) E.idx_split = atoi(v);
    if (const char* v = env("M5N_MV3")) E.mv3 = atoi(v);
    if (const char* v = env("M5N_ROUTER2")) E.router2 = atoi(v);
    if (const char* v = env("M5N_DN128")) E.pf_dn128 = atoi(v);
    if (const char* v = env("M5N_PREFETCH")) E.prefetch = atoi(v);
    if (const char* v = env("M5N_DEVCACHE")) E.devcache = atoi(v);
    if (const char* v = env("M5N_GRAPHS")) E.graphs = atoi(v);
    if (const char* v = env("M5N_DC_BLOCKS")) E.dc_blocks = std::max(1, atoi(v));
    if (const char* v = env("M5N_PICK_TRACE")) g_trace = std::fopen(v, "wb");
    if (const char* v = env("M5N_PF_RES")) E.pf_resfirst = atoi(v);
    if (const char* v = env("M5N_GDP2")) E.gdp2 = atoi(v);
    const int bal0 = g_bal;
    struct { int dec, rpw_up, rpw_dn; bool mv_old; int mv_big, mv_mid, pf_up, pf_dn, pf_gemm, ovl, gdp2, pf_resfirst, attn2, topk2, attnT, idx2, tkl, idx_split, attnl, didx, mv3, router2, pf_dn128, prefetch, devcache, graphs; } const E0{E.dec, E.rpw_up, E.rpw_dn, E.mv_old, E.mv_big, E.mv_mid, E.pf_up, E.pf_dn, E.pf_gemm, E.ovl, E.gdp2, E.pf_resfirst, E.attn2, E.topk2, E.attnT, E.idx2, E.tkl, E.idx_split, E.attnl, E.didx, E.mv3, E.router2, E.pf_dn128, E.prefetch, E.devcache, E.graphs};
    const bool pool0 = g_pool.on;
    const int mvu0 = E.mv_unr, mvb0 = E.mv_blk, lm0 = E.lm, lp0 = E.lm_pf;
    for (size_t rep = 0; rep < sweep.size(); ++rep) {
        if (rep > 0) {   // a fresh conversation: the recurrent states to zero (K/V are written again position by position)
            for (int c = 0; c < NC; ++c) {
                CK(cudaSetDevice(c));
                for (auto& b : M.cards[c].B)
                    if (b.kind == K_GDP) {
                        CK(cudaMemset(b.conv_st, 0, (size_t) GCH_C * 3 * 4));
                        CK(cudaMemset(b.S, 0, (size_t) GHC * GV * GK * 4));
                    }
                CK(cudaDeviceSynchronize());
            }
            E.lay.assign(E.dump_layers ? M.nb : 0, {});
        }
        if (env("M5N_SWEEP_COLD"))   // every run from empty expert slots (cold reads compared in one process, at full CPU clock)
            for (int c = 0; c < NC; ++c) {
                E.lru_empty(M.cards[c]);
            }
        const std::string& cfg = sweep[rep];
        if (!cfg.empty()) {
            old = false;
            E.dec = E0.dec, E.rpw_up = E0.rpw_up, E.rpw_dn = E0.rpw_dn, E.mv_old = E0.mv_old, E.mv_big = E0.mv_big, E.mv_mid = E0.mv_mid;
            E.pf_up = E0.pf_up, E.pf_dn = E0.pf_dn, E.pf_gemm = E0.pf_gemm, E.ovl = E0.ovl, E.gdp2 = E0.gdp2, E.pf_resfirst = E0.pf_resfirst, E.attn2 = E0.attn2, E.topk2 = E0.topk2, E.attnT = E0.attnT, E.idx2 = E0.idx2, E.tkl = E0.tkl, E.idx_split = E0.idx_split, E.attnl = E0.attnl, E.didx = E0.didx, E.mv3 = E0.mv3, E.router2 = E0.router2, E.pf_dn128 = E0.pf_dn128, E.prefetch = E0.prefetch, E.devcache = E0.devcache, E.graphs = E0.graphs, g_bal = bal0;
            E.mv_unr = mvu0, E.mv_blk = mvb0, E.lm = lm0, E.lm_pf = lp0, g_pool.on = pool0;
            E.drop_graphs();   // (each run its own settings: captured again)
            std::string kv;
            for (char ch : cfg + ",")
                if (ch == ',') {
                    const size_t eq = kv.find('=');
                    const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
                    if (k == "old") old = true;
                    else if (k == "tok") {   // another prompt from this run on (a file as --tokens')
                        FILE* tf = std::fopen(v.c_str(), "rb");
                        if (!tf) throw std::runtime_error("m5n: cannot open " + v);
                        toks.clear();
                        for (int32_t x; std::fread(&x, 4, 1, tf) == 1;) toks.push_back(x);
                        std::fclose(tf);
                    } else if (k == "ch") chunk = std::min(chunk0, std::max(16, atoi(v.c_str())));   // chunks of this many from this run on
                    else if (k == "dec") E.dec = atoi(v.c_str());
                    else if (k == "up") E.rpw_up = atoi(v.c_str());
                    else if (k == "dn") E.rpw_dn = atoi(v.c_str());
                    else if (k == "pu") E.pf_up = atoi(v.c_str()) == 16 ? 16 : 8;
                    else if (k == "pg") E.pf_gemm = atoi(v.c_str());
                    else if (k == "ov") E.ovl = atoi(v.c_str());
                    else if (k == "bal") g_bal = atoi(v.c_str());
                    else if (k == "gc") E.gdp2 = atoi(v.c_str());
                    else if (k == "rf") E.pf_resfirst = atoi(v.c_str());
                    else if (k == "at") E.attn2 = atoi(v.c_str());
                    else if (k == "tk") E.topk2 = atoi(v.c_str());
                    else if (k == "aT") E.attnT = atoi(v.c_str());
                    else if (k == "ix") E.idx2 = atoi(v.c_str());
                    else if (k == "tl") E.tkl = atoi(v.c_str());
                    else if (k == "is") E.idx_split = atoi(v.c_str());
                    else if (k == "al") E.attnl = atoi(v.c_str());
                    else if (k == "di") E.didx = atoi(v.c_str());
                    else if (k == "m3") E.mv3 = atoi(v.c_str());
                    else if (k == "rt") E.router2 = atoi(v.c_str());
                    else if (k == "d1") E.pf_dn128 = atoi(v.c_str());
                    else if (k == "pf") E.prefetch = atoi(v.c_str());
                    else if (k == "dc") E.devcache = atoi(v.c_str());
                    else if (k == "gr") E.graphs = atoi(v.c_str());
                    else if (k == "mu") E.mv_unr = atoi(v.c_str());
                    else if (k == "qg") E.mvq_g = atoi(v.c_str());
                    else if (k == "ms") E.mvs = atoi(v.c_str());
                    else if (k == "mi") E.mirror = atoi(v.c_str());
                    else if (k == "we") E.wexp = atoi(v.c_str());
                    else if (k == "dd") E.dn_direct = atoi(v.c_str());
                    else if (k == "wg") E.wgraph = atoi(v.c_str());
                    else if (k == "l2") E.ldpar = atoi(v.c_str());
                    else if (k == "g4") E.gdp4 = atoi(v.c_str());
                    else if (k == "wd") E.wdir = atoi(v.c_str());
                    else if (k == "wm") E.wmir = atoi(v.c_str());
                    else if (k == "gb") E.gdpb = atoi(v.c_str());
                    else if (k == "h3") E.hg3 = atoi(v.c_str());
                    else if (k == "wt") wT = std::min(TWMAX, std::max(1, atoi(v.c_str())));   // (M5N_WIN for this run on; the process started with 2 or more)
                    else if (k == "kp") E.rkeep = atoi(v.c_str());
                    else if (k == "kh") E.rk_h = std::max(1.f, (float) atof(v.c_str()));
                    else if (k == "pp") E.lm_pipe = atoi(v.c_str());
                    else if (k == "lt") E.lm_tail = atoi(v.c_str());
                    else if (k == "pz") E.pf_zero = atoi(v.c_str());
                    else if (k == "mk") mtpk = std::min(TWMAX - 1, std::max(0, atoi(v.c_str()))), wT = mtpk + 1;   // (M5N_MTP_K for this run on)
                    else if (k == "wo") E.wovl = atoi(v.c_str());
                    else if (k == "rs") E.rts = atoi(v.c_str());
                    else if (k == "tr") E.mvtq_r = atoi(v.c_str()) == 2 ? 2 : 4;
                    else if (k == "xs") E.xs = std::max(1, atoi(v.c_str()));
                    else if (k == "kt") E.read_topk = std::min(TK, std::max(1, atoi(v.c_str())));
                    else if (k == "rr") E.read_res = atoi(v.c_str());
                    else if (k == "ph") E.pf_half = atoi(v.c_str());
                    else if (k == "hg") E.hg = atoi(v.c_str());
                    else if (k == "u6") E.up64 = atoi(v.c_str());
                    else if (k == "rc") E.run_copy = atoi(v.c_str());
                    else if (k == "dr") E.dnr = atoi(v.c_str());
                    else if (k == "rq") E.rsplit = atoi(v.c_str());
                    else if (k == "rk") E.rt_keep = atoi(v.c_str());
                    else if (k == "mh") E.pf_moeh = atoi(v.c_str());
                    else if (k == "ah") E.pf_attnh = atoi(v.c_str());
                    else if (k == "ih") E.pf_idxh = atoi(v.c_str());
                    else if (k == "mb") E.mv_blk = std::max(32, std::min(256, atoi(v.c_str())));
                    else if (k == "po") g_pool.on = atoi(v.c_str()) != 0;
                    else if (k == "lm") E.lm = std::max(1, std::min(64, atoi(v.c_str())));
                    else if (k == "lp") E.lm_pf = atoi(v.c_str());
                    else if (k == "le") E.lm_even = atoi(v.c_str());
                    else if (k == "hs") E.h_slice = std::max(128, atoi(v.c_str()));
                    else if (k == "db") E.dc_blocks = std::max(1, atoi(v.c_str()));
                    else if (k == "pd") E.pf_dn = atoi(v.c_str()) == 6 ? 6 : 4;
                    else if (k == "mv") {
                        if (v == "old") E.mv_old = true;
                        else E.mv_old = false, std::sscanf(v.c_str(), "%d/%d", &E.mv_big, &E.mv_mid);
                    } else if (!k.empty()) std::fprintf(stderr, "m5n: M5N_SWEEP: unknown key %s\n", k.c_str());
                    kv.clear();
                } else
                    kv += ch;
        }
        std::fprintf(stderr, "m5n: run %zu [%s]: %s; experts DEC %d, rows a warp up %d / down %d; matrix x vector %s (%d / %d)\n", rep,
                     cfg.c_str(), old ? "phase 1 kernels" : "phase 2 kernels", E.dec, E.rpw_up, E.rpw_dn, E.mv_old ? "old" : "k_mv2", E.mv_big,
                     E.mv_mid);
        const std::string suf = rep == 0 ? "" : ".r" + std::to_string(rep);
        FILE* flog = dump.empty() ? nullptr : std::fopen((dump + "/logits" + suf + ".bin").c_str(), "wb");
        FILE* fgen = dump.empty() || !env("M5N_GEN_LOGITS") ? nullptr : std::fopen((dump + "/gen_logits" + suf + ".bin").c_str(), "wb");
        // M5N_NLL=1 (with --dump and M5N_LM=1): nll.bin, 3 floats a prompt position (-log p of the text's next token, the top token, the
        // next token): how well a read predicts a real text
        FILE* fnll = dump.empty() || !env("M5N_NLL") ? nullptr : std::fopen((dump + "/nll" + suf + ".bin").c_str(), "wb");
        const int nll_from = env("M5N_NLL_FROM") ? atoi(env("M5N_NLL_FROM")) : 0;   // only the positions from here on
        E.mtp_n = 0, nd = 0;
        std::vector<int> outt;
        const int total = (int) toks.size() + gen;
        double tp = now_s(), tg = 0;
        int next = -1;
        const size_t h0 = M.cards[0].lru.hits, m0 = M.cards[0].lru.misses, pc0 = M.cards[0].lru.pf_copies, pu0 = M.cards[0].lru.pf_used;
        int pos0 = 0;
        if (chunk > 0 && !old) {   // the prompt in chunks; its logits a token at a time from the chunk's head reads
            if (!E.hembT) CK(cudaHostAlloc((void**) &E.hembT, (size_t) chunk0 * N * 4, cudaHostAllocPortable));
            Engine::ReadHold hold(E, chunk);
            for (int i = 0; i < (int) toks.size();) {
                if (E.lm > 1) {   // M5N_LM: groups of chunks layer by layer (logits only of the last chunk of a group: --last)
                    int Ts[64], nk = 0, q = 0;
                    const int lmx = E.lm_take(((int) toks.size() - i + chunk - 1) / chunk);
                    while (nk < lmx && i + q < (int) toks.size()) {
                        const int t = chunk_len((int) toks.size() - i - q, chunk);
                        Ts[nk++] = t, q += t;
                    }
                    const bool lastc = i + q == (int) toks.size();
                    const int nx = E.run_group(toks.data() + i, i, Ts, nk, lastc);
                    if (flog)
                        for (int t = 0; t < Ts[nk - 1]; ++t) {
                            const int p = i + q - Ts[nk - 1] + t;
                            if (last > 0 && p >= (int) toks.size() - last) {
                                E.chunk_logits(t);
                                std::fwrite(E.hlog, 4, VOCAB, flog);
                            }
                        }
                    i += q;
                    if (lastc) next = nx;
                    continue;
                }
                const int T = chunk_len((int) toks.size() - i, chunk);
                const bool lastc = i + T == (int) toks.size();
                const int nx = E.run_chunk(toks.data() + i, i, T, lastc);
                if (const int t0 = std::max(0, nll_from - i), tn = std::min(T, (int) toks.size() - 1 - i) - t0; fnll && tn > 0) {
                    std::vector<float> rec((size_t) tn * 3);
                    E.chunk_nll(t0, tn, toks.data() + i + t0 + 1, rec.data());
                    std::fwrite(rec.data(), 12, (size_t) tn, fnll);
                }
                if (flog && !fnll)
                    for (int t = 0; t < T; ++t)
                        if (last <= 0 || i + t >= (int) toks.size() - last) {
                            E.chunk_logits(t);
                            std::fwrite(E.hlog, 4, VOCAB, flog);
                        }
                i += T;
                if (lastc) next = nx;
            }
            std::fprintf(stderr, "m5n: prompt of %zu tokens in chunks of %d in %.2f s (%.1f tok/s), next %d\n", toks.size(), chunk, now_s() - tp,
                         toks.size() / (now_s() - tp), next);
            if (E.rd_all) std::fprintf(stderr, "m5n: lossy reading (topk %d, res %d): %ld of %ld picks kept (%.1f %%)\n", E.read_topk, E.read_res, E.rd_kept, E.rd_all, 100.0 * E.rd_kept / E.rd_all), E.rd_kept = E.rd_all = 0;
            if (gen > 0) outt.push_back(next);
            pos0 = (int) toks.size();
        }
        for (int pos = pos0; pos < total; ++pos) {
            const int tok = pos < (int) toks.size() ? toks[pos] : next;
            if (pos == (int) toks.size()) {
                tg = now_s();
                if (env("M5N_PROF") && rep + 1 == sweep.size())
                    for (int c = 0; c < NC; ++c) { CK(cudaSetDevice(c)); CK(cudaProfilerStart()); }   // nvprof --profile-from-start off: the writing only
            }
            if (wT > 1 && pos == (int) toks.size()) break;   // the writing in verify windows below
            E.set_emb(tok);
            g_pool.both([&](int c) {
                if (old) E.token(c, pos);
                else E.token_any(c, pos, true);
            });
            next = E.am[0][0] >= E.am[1][0] ? f2i(E.am[0][1]) : f2i(E.am[1][1]);
            if (mtpk > 0 && pos < (int) toks.size()) {   // the MTP head's K/V for the prompt: (h_pos, the token after it) at pos
                const float* h[NC] = {M.cards[0].xa, M.cards[1].xa};
                const int e = pos + 1 < (int) toks.size() ? toks[(size_t) pos + 1] : next;
                const int d0 = E.mtp_fold(&e, 1, h, N);
                if (pos == (int) toks.size() - 1) {   // the fold of the prompt's last position: the first drafts
                    drafts[0] = d0;
                    E.mtp_more(drafts, mtpk);
                    nd = mtpk;
                }
            }
            if (flog && pos < (int) toks.size() && (last <= 0 || pos >= (int) toks.size() - last)) std::fwrite(E.hlog, 4, VOCAB, flog);   // the prompt's positions only
            if (fgen && pos >= (int) toks.size()) std::fwrite(E.hlog, 4, VOCAB, fgen);   // M5N_GEN_LOGITS: the writing's positions too
            if (pos >= (int) toks.size() - 1 && pos < total - 1) outt.push_back(next);
            if (pos == (int) toks.size() - 1)
                std::fprintf(stderr, "m5n: prompt of %zu tokens in %.2f s (%.1f tok/s, one at a time), next %d\n", toks.size(), now_s() - tp,
                             toks.size() / (now_s() - tp), next);
        }
        if (wT > 1 && gen > 0) {   // the writing in verify windows: drafts from M5N_DRAFTS (a token run's out_tokens.bin), else none
            std::vector<int> ref;
            if (const char* df = env("M5N_DRAFTS")) {
                std::ifstream f(df, std::ios::binary);
                int32_t t;
                while (f.read((char*) &t, 4)) ref.push_back(t);
            }
            if (!E.hembW) CK(cudaHostAlloc((void**) &E.hembW, (size_t) TWMAX * N * 4, cudaHostAllocPortable));
            int pos = (int) toks.size(), rounds = 0, acc = 0, stood[TWMAX] = {}, off[TWMAX] = {};
            double tw = 0, th = 0;   // seconds in the windows and in the head
            int cur = outt.back();
            tg = now_s();
            while ((int) outt.size() < gen) {
                const int g = (int) outt.size();
                const int T = std::min(mtpk > 0 ? 1 + nd : wT, gen - g + 1);
                const double t1 = now_s();
                int win[TWMAX], nx[TWMAX];
                win[0] = cur;
                for (int i = 1; i < T; ++i) win[i] = mtpk > 0 ? drafts[i - 1] : g - 1 + i < (int) ref.size() ? ref[(size_t) (g - 1 + i)] : cur;
                E.run_window(win, pos, T, nx);
                int a = 0;
                while (a < T - 1 && nx[a] == win[a + 1]) ++a;
                E.window_keep(a, T);
                const double t2 = now_s();
                tw += t2 - t1;
                for (int i = 1; i < T; ++i) off[i] += a >= i - 1, stood[i] += a >= i;
                if (fgen)
                    for (int i = 0; i <= a; ++i) {
                        E.window_logits(i);
                        std::fwrite(E.hlog, 4, VOCAB, fgen);
                    }
                if (mtpk > 0) {   // the fold: the head over the accepted positions with the trunk's hidden rows, then the next drafts
                    int et[TWMAX];
                    for (int i = 0; i < a; ++i) et[i] = win[i + 1];
                    et[a] = nx[a];
                    const float* h[NC] = {M.cards[0].win.xa, M.cards[1].win.xa};
                    const double t3 = now_s();
                    drafts[0] = E.mtp_fold(et, a + 1, h, N);
                    E.mtp_more(drafts, mtpk);
                    nd = mtpk;
                    th += now_s() - t3;
                }
                pos += a + 1, ++rounds, acc += a;
                for (int i = 0; i <= a && (int) outt.size() < gen; ++i) outt.push_back(nx[i]);
                cur = nx[a];
            }
            std::fprintf(stderr, "m5n: windows of %d: %d rounds, %d drafts accepted (%.2f tokens a round); window %.2f ms, head %.2f ms a round; standing", wT, rounds,
                         acc, (double) (acc + rounds) / std::max(1, rounds), tw * 1e3 / std::max(1, rounds), th * 1e3 / std::max(1, rounds));
            for (int i = 1; i < wT; ++i) std::fprintf(stderr, " %d of %d", stood[i], off[i]);
            std::fprintf(stderr, "\n");
        }
        for (int c = 0; c < NC; ++c)   // (M5N_DEVCACHE: the card's counts)
            if (M.cards[c].dev_live) {
                CK(cudaSetDevice(c));
                E.cache_stats(M.cards[c]);
            }
        const size_t hh = M.cards[0].lru.hits - h0, mm = M.cards[0].lru.misses - m0;
        if (gen > 0)
            std::fprintf(stderr, "m5n: %d tokens written in %.2f s = %.2f tok/s; experts: %zu hits, %zu misses (%.1f %%)\n", gen, now_s() - tg,
                         gen / (now_s() - tg), hh, mm, 100.0 * hh / std::max<size_t>(1, hh + mm));
        if (gen > 0 && M.cards[0].lru.pf_copies > pc0)
            std::fprintf(stderr, "m5n: prefetch: %zu halves copied ahead, %zu of them used\n", M.cards[0].lru.pf_copies - pc0,
                         M.cards[0].lru.pf_used - pu0);
        if (flog) std::fclose(flog);
        if (fnll) std::fclose(fnll);
        if (fgen) std::fclose(fgen);
        std::printf("tokens%s:", suf.c_str());
        for (int t : outt) std::printf(" %d", t);
        std::printf("\n");
        std::fflush(stdout);
        if (!dump.empty()) {
            FILE* f = std::fopen((dump + "/out_tokens" + suf + ".bin").c_str(), "wb");
            std::fwrite(outt.data(), 4, outt.size(), f);
            std::fclose(f);
            if (E.dump_layers && rep == 0)
                for (int il = 0; il < M.nb; ++il) {
                    FILE* g = std::fopen((dump + "/l_out-" + std::to_string(il) + ".bin").c_str(), "wb");
                    std::fwrite(E.lay[il].data(), 4, E.lay[il].size(), g);
                    std::fclose(g);
                }
        }
    }
    if (g_trace) std::fclose(g_trace);
    return 0;
}
