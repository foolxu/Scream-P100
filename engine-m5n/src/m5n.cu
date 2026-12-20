// m5n.cu (18 Dec 2026): engine-m5n, our own engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B, MXFP4 experts) on two Tesla
// P100. Built on what q4e (Qwen4) and hy4 taught us: every layer runs on both cards (GDP heads 12 / 12, MQA q heads 8 / 8, every
// FFN's hidden width halved, latent_up's input halved, the output vocabulary halved), partial sums meet through page-locked
// mapped memory (card 0's + card 1's on both: the same bits), and the experts (48 GB, they do not fit) live as one half a card
// in page-locked RAM on the card's NUMA node and in that card's VRAM slots under one host LRU (both cards' copies take the same
// decisions from the same picks).
// Phase 1: one token at a time, correctness first (compare with llama.cpp: ref/ref_dump.cpp, tools/compare.py).
//   m5n --model NANO.gguf --tokens tokens.bin [--gen N] [--dump DIR] [--ctx C] [--slots S]
#include "gguf_min.hpp"
#include "m5n_kern.cuh"
#include "q4e_serve.hpp"
#include "m5n_pf.cuh"
#include "m5n_win.cuh"
#include "m5n_power.hpp"

#include <cublas_v2.h>

#include <cuda_profiler_api.h>
#include <pthread.h>
#include <sched.h>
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

// ------------------------------------------------------------------ weights
struct Mat16 {
    uint16_t* d = nullptr;
    int rows = 0, cols = 0;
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
    // the dense FFN
    Mat16 fu, fd;
    // MoE
    float *router = nullptr, *rbias = nullptr, *rnorm = nullptr;
    Mat16 router16;   // the router as BF16 when every F32 value is a BF16 (the same values; k_mv_bf16x4 keeps k_mv_f32's order)
    Mat16 ldown, lup, su, sd;
};

struct Lru {   // from hy4: the slots of one card, the same decisions on both cards
    std::unordered_map<int, int> slot_of;
    std::vector<int> owner;
    std::list<int> lru;
    std::vector<std::list<int>::iterator> it;
    size_t hits = 0, misses = 0;
    void init(int slots) {
        owner.assign(slots, -1);
        it.resize(slots);
        for (int s = 0; s < slots; ++s) it[s] = lru.insert(lru.end(), s);
    }
};

struct Pf {   // phase 3 (19 Dec): a chunk's buffers on one card (M5N_CHUNK tokens; 0: no chunked read)
    int TC = 0, nstg = 32, nq = 32;
    cublasHandle_t cb = nullptr;
    float *emb = nullptr, *st, *xa, *xr, *xf, *mix, *gy, *gc, *go, *gn, *eh, *ay, *ao, *part, *recv[2], *rl, *wsel, *lat, *latp, *latn, *lrecv[2], *sh,
        *ey, *w32, *iq, *iw, *isc;
    int *sel, *list;
    uint8_t* stg = nullptr;   // 2 x nstg expert halves (staging for the halves not in VRAM slots)
    const uint8_t** d_base = nullptr;
    int *d_ofs = nullptr, *d_rows = nullptr;
    int *h_sel = nullptr, *h_ofs = nullptr, *h_rows = nullptr;   // page-locked
    const uint8_t** h_base = nullptr;
    PfTile *d_tup = nullptr, *d_tdn = nullptr, *h_tup = nullptr, *h_tdn = nullptr;   // the experts' tiles (8 / 4 picks)
    cudaEvent_t ev_x[2]{}, ev_sel{}, ev_cp[2]{}, ev_use[2]{};
    unsigned xk = 0;          // the chunk exchanges so far (the receive buffer: xk % 2)
};

struct Win {   // phase 4 (19 Dec): a verify window's rows on one card (up to TWMAX tokens)
    bool on = false;
    float *st, *xa, *xr, *xf, *gy, *gc, *go, *gn, *ay, *ao, *part, *rl, *wsel, *lat, *latn, *sh, *eh, *ey, *logits, *am;
    int* sel;
    int* hsel = nullptr;   // page-locked: the window's picks [t][TK]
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
    cudaStream_t st{}, cst{}, xst{};   // xst: M5N_OVL's router and routed experts
    cudaEvent_t evsel{}, evcp{}, evx{}, evexp{};
    std::vector<Block> B;
    float *out_norm = nullptr, *head_r = nullptr;
    Mat16 out;
    // activations
    float *streams, *xa, *xr, *xf, *gy, *gc, *go, *gn, *ay, *ao, *ik, *sc, *iqx, *iq, *iw, *iscore, *part, *full, *rl, *lat, *latp, *latf, *latn, *h, *ey, *wsel, *sh,
        *logits, *am, *amp, *pmax;
    TopkSt* tk = nullptr;   // topk2's radix select state
    int* sel;
    uint8_t* iflag;
    int* hsel;   // mapped host
    unsigned* cnt;
    uint8_t* pool = nullptr;
    int slots = 0;
    Lru lru;
    uint8_t* hexp = nullptr;   // page-locked [moe layer][expert] halves
    size_t vram = 0;
    Xch X8{};                  // phase 2: the exchange in 8-byte words (P2P or mapped host memory)
    std::vector<float*> snapbuf;   // serving: snapshots of the recurrent states (every GDP block's S, then its conv state)
};

struct Shared {   // page-locked mapped: the exchange slots and counters
    float* slot[NC];
    volatile unsigned* flag[NC];
};

struct Model {
    GgufMin g;
    int nb = 0, nmoe = 0;
    float eps_rms = 1e-5f, eps_ln = 1e-6f, wscale = 3.16f;
    int ctx = 8192;
    Card cards[NC];
    Shared X{};
    const uint16_t* emb = nullptr;   // token_embd in the mapping
    std::vector<int> moe_blocks;
    int mtp_il = -1;   // the MTP head's block (blk.40) when the GGUF has one and M5N_MTP is not 0; its experts at mi = nmoe
    explicit Model(const std::string& p) : g(p) {}
};

// host staging: rows [r0, r0 + nr) and columns [c0, c0 + nc) of a BF16 matrix (ne0 = columns)
static std::vector<uint16_t> bf16_rows_cols(const GTensor& t, int64_t r0, int64_t nr, int64_t c0, int64_t nc) {
    if (t.type != q4e::G_BF16) throw std::runtime_error(t.name + " is not BF16");
    const int64_t cols = t.ne[0];
    std::vector<uint16_t> out((size_t) nr * nc);
    const uint16_t* src = (const uint16_t*) t.data;
    for (int64_t r = 0; r < nr; ++r) std::memcpy(out.data() + r * nc, src + (r0 + r) * cols + c0, nc * 2);
    return out;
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
static float* upf(Card& K, const float* h, size_t n) {
    float* d = (float*) dalloc(K, n * 4);
    CK(cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice));
    return d;
}
static float* upf(Card& K, const GTensor& t) {
    if (t.type != q4e::G_F32) throw std::runtime_error(t.name + " is not F32");
    size_t n = 1;
    for (int i = 0; i < 4; ++i) n *= (size_t) t.ne[i];
    return upf(K, (const float*) t.data, n);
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
            std::vector<uint16_t> m;
            m.reserve((size_t) GROWS_C * N);
            auto add = [&](const GTensor& t, int64_t r0, int64_t nr) {
                auto v = bf16_rows_cols(t, r0, nr, 0, N);
                m.insert(m.end(), v.begin(), v.end());
            };
            add(wq, (int64_t) GHC * c * GK, GQ_C);                                        // q: heads [12c, 12c + 12)
            for (int s = 0; s < GR; ++s) add(wk, ((int64_t) s * GH + GHC * c) * GK, GHC * GK);   // k: [step][head][128]
            for (int s = 0; s < GR; ++s) add(wv, ((int64_t) s * GH + GHC * c) * GV, GHC * GV);   // v: [step][head][64]
            add(wz, (int64_t) GHC * c * GV, GZ_C);                                        // z
            for (int s = 0; s < GR; ++s) add(wb, (int64_t) s * GH + GHC * c, GHC);          // beta: [step][head]
            add(wa, (int64_t) GHC * c, GHC);                                              // alpha
            b.gw = up16(K, m, GROWS_C, N);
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
            b.gwo = up16(K, bf16_rows_cols(g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) GZ_C * c, GZ_C), N, GZ_C);
            b.conv_st = zeros(K, (size_t) GCH_C * 3);
            b.S = zeros(K, (size_t) GHC * GV * GK);
        } else {
            std::vector<uint16_t> m;
            auto add = [&](const GTensor& t, int64_t r0, int64_t nr) {
                auto v = bf16_rows_cols(t, r0, nr, 0, N);
                m.insert(m.end(), v.begin(), v.end());
            };
            add(g.t(bn(il, "attn_q.weight")), (int64_t) QHC * c * HD, QHC * HD);
            add(g.t(bn(il, "attn_k.weight")), 0, HD);
            add(g.t(bn(il, "attn_v.weight")), 0, HD);
            add(g.t(bn(il, "indexer.attn_k.weight")), 0, ID);
            b.aw = up16(K, m, AROWS_C, N);
            b.iqb = up16(K, bf16_rows_cols(g.t(bn(il, "indexer.attn_q_b.weight")), 0, IH * ID, 0, N), IH * ID, N);
            b.iproj = upf(K, g.t(bn(il, "indexer.proj.weight")));
            b.iqn_w = upf(K, g.t(bn(il, "indexer.q_norm.weight")));
            b.iqn_b = upf(K, g.t(bn(il, "indexer.q_norm.bias")));
            b.ikn_w = upf(K, g.t(bn(il, "indexer.k_norm.weight")));
            b.ikn_b = upf(K, g.t(bn(il, "indexer.k_norm.bias")));
            b.awo = up16(K, bf16_rows_cols(g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) QHC * HD * c, QHC * HD), N, QHC * HD);
            b.K = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
            b.V = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
            b.Ki = (__half*) dalloc(K, (size_t) M.ctx * ID * 2);
        }
        if (b.dense || b.moe) {
            b.hcf_r = upf(K, g.t(bn(il, "hc_ffn_read.weight")));
            b.hcf_m = upf(K, g.t(bn(il, "hc_ffn_mix.weight")));
            b.hcf_w = upf(K, g.t(bn(il, "hc_ffn_write.weight")));
            b.ffn_norm = upf(K, g.t(bn(il, "ffn_norm.weight")));
        }
        if (b.dense) {
            b.fu = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_up.weight")), (int64_t) FDC * c, FDC, 0, N), FDC, N);
            b.fd = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_down.weight")), 0, N, (int64_t) FDC * c, FDC), N, FDC);
        }
        if (b.moe) {
            b.hcm_r = upf(K, g.t(bn(il, "hc_moe_read.weight")));
            b.pre_norm = upf(K, g.t(bn(il, "ffn_pre_exp_norm.weight")));
            {
                const GTensor& rt = g.t(bn(il, "ffn_gate_inp.weight"));
                const uint32_t* rv = (const uint32_t*) rt.data;
                const size_t rn = (size_t) rt.ne[0] * rt.ne[1];
                bool exact = !env("M5N_ROUTER_F32");
                for (size_t i = 0; exact && i < rn; ++i) exact = (rv[i] & 0xffffu) == 0;
                if (exact) {
                    std::vector<uint16_t> r16(rn);
                    for (size_t i = 0; i < rn; ++i) r16[i] = (uint16_t) (rv[i] >> 16);
                    b.router16 = up16(K, r16, (int) rt.ne[1], (int) rt.ne[0]);
                } else
                    b.router = upf(K, rt);
                if (c == 0 && il == M.moe_blocks[0])
                    std::fprintf(stderr, "m5n: the router %s\n", exact ? "as BF16 (every value is a BF16)" : "in F32");
            }
            b.rbias = upf(K, g.t(bn(il, "exp_probs_b.bias")));
            b.rnorm = upf(K, g.t(bn(il, "ffn_routed_norm.weight")));
            b.ldown = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_latent_down.weight")), 0, LAT, 0, N), LAT, N);
            b.lup = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_latent_up.weight")), 0, N, (int64_t) LATC * c, LATC), N, LATC);
            b.su = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_up_shexp.weight")), (int64_t) FSC * c, FSC, 0, N), FSC, N);
            b.sd = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_down_shexp.weight")), 0, N, (int64_t) FSC * c, FSC), N, FSC);
        }
    }
    K.out_norm = upf(K, g.t("output_norm.weight"));
    K.head_r = upf(K, g.t("hc_head_read.weight"));
    K.out = up16(K, bf16_rows_cols(g.t("output.weight"), (int64_t) VH * c, VH, 0, N), VH, N);
    // activations
    auto f = [&](size_t n) { return zeros(K, n); };
    K.streams = f(HCS * N); K.xa = f(N); K.xr = f(N); K.xf = f(N);
    K.gy = f(GROWS_C); K.gc = f(GCH_C); K.go = f(GZ_C); K.gn = f(GZ_C);
    K.ay = f(AROWS_C); K.ao = f(QHC * HD); K.ik = f(ID); K.sc = f((size_t) QHC * M.ctx); K.pmax = f((size_t) QHC * (M.ctx / AKB + 1)); K.tk = (TopkSt*) f((sizeof(TopkSt) + 3) / 4);
    K.iqx = f(N); K.iq = f(IH * ID); K.iw = f(IH); K.iscore = f(M.ctx); K.iflag = (uint8_t*) dalloc(K, M.ctx);
    K.part = f(N); K.full = f(N); K.rl = f(NE); K.lat = f(LAT); K.latp = f(LAT); K.latf = f(LAT); K.latn = f(LAT);
    K.h = f((size_t) TK * FEC); K.ey = f((size_t) TK * LAT); K.wsel = f(TK); K.sh = f(FDC); K.logits = f(VH); K.am = f(2); K.amp = f(2 * AMB);
    K.sel = (int*) dalloc(K, TK * 4);
    K.cnt = (unsigned*) dalloc(K, 64);
    CK(cudaMemset(K.cnt, 0, 64));
    CK(cudaHostAlloc((void**) &K.hsel, 64, cudaHostAllocMapped | cudaHostAllocPortable));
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
    std::vector<uint16_t> m;
    auto add = [&](const GTensor& t, int64_t r0, int64_t nr) {
        auto v = bf16_rows_cols(t, r0, nr, 0, N);
        m.insert(m.end(), v.begin(), v.end());
    };
    add(g.t(bn(il, "attn_q.weight")), (int64_t) QHC * c * HD, QHC * HD);
    add(g.t(bn(il, "attn_k.weight")), 0, HD);
    add(g.t(bn(il, "attn_v.weight")), 0, HD);
    add(g.t(bn(il, "indexer.attn_k.weight")), 0, ID);
    b.aw = up16(K, m, AROWS_C, N);
    b.iqb = up16(K, bf16_rows_cols(g.t(bn(il, "indexer.attn_q_b.weight")), 0, IH * ID, 0, N), IH * ID, N);
    b.iproj = upf(K, g.t(bn(il, "indexer.proj.weight")));
    b.iqn_w = upf(K, g.t(bn(il, "indexer.q_norm.weight")));
    b.iqn_b = upf(K, g.t(bn(il, "indexer.q_norm.bias")));
    b.ikn_w = upf(K, g.t(bn(il, "indexer.k_norm.weight")));
    b.ikn_b = upf(K, g.t(bn(il, "indexer.k_norm.bias")));
    b.awo = up16(K, bf16_rows_cols(g.t(bn(il, "attn_output.weight")), 0, N, (int64_t) QHC * HD * c, QHC * HD), N, QHC * HD);
    b.K = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
    b.V = (__half*) dalloc(K, (size_t) M.ctx * HD * 2);
    b.Ki = (__half*) dalloc(K, (size_t) M.ctx * ID * 2);
    b.ffn_norm = upf(K, g.t(bn(il, "ffn_norm.weight")));
    b.pre_norm = upf(K, g.t(bn(il, "ffn_pre_exp_norm.weight")));
    {
        const GTensor& rt = g.t(bn(il, "ffn_gate_inp.weight"));
        const uint32_t* rv = (const uint32_t*) rt.data;
        const size_t rn = (size_t) rt.ne[0] * rt.ne[1];
        bool exact = !env("M5N_ROUTER_F32");
        for (size_t i = 0; exact && i < rn; ++i) exact = (rv[i] & 0xffffu) == 0;
        if (exact) {
            std::vector<uint16_t> r16(rn);
            for (size_t i = 0; i < rn; ++i) r16[i] = (uint16_t) (rv[i] >> 16);
            b.router16 = up16(K, r16, (int) rt.ne[1], (int) rt.ne[0]);
        } else
            b.router = upf(K, rt);
    }
    b.rbias = upf(K, g.t(bn(il, "exp_probs_b.bias")));
    b.rnorm = upf(K, g.t(bn(il, "ffn_routed_norm.weight")));
    b.ldown = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_latent_down.weight")), 0, LAT, 0, N), LAT, N);
    b.lup = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_latent_up.weight")), 0, N, (int64_t) LATC * c, LATC), N, LATC);
    b.su = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_up_shexp.weight")), (int64_t) FSC * c, FSC, 0, N), FSC, N);
    b.sd = up16(K, bf16_rows_cols(g.t(bn(il, "ffn_down_shexp.weight")), 0, N, (int64_t) FSC * c, FSC), N, FSC);
    {
        const GTensor& t = g.t(bn(il, "nextn.eh_proj.weight"));
        T.eh = up16(K, bf16_rows_cols(t, 0, N, 0, 2 * N), N, 2 * N);
    }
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
__global__ void k_probe(unsigned long long* dst, int n, unsigned long long base) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = base + (unsigned long long) i * 2654435761ull;
}
static void setup_x8(Model& M) {
    const size_t words = (size_t) XR8 * XS, bytes = words * 8;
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
    }
    for (int c = 0; c < NC; ++c) {
        CK(cudaSetDevice(c));
        Card& K = M.cards[c];
        K.X8.send = inbox[1 - c];
        K.X8.recv = inbox[c];
        K.X8.cnt = (unsigned*) dalloc(K, 64);
        CK(cudaMemset(K.X8.cnt, 0, 64));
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
// night, d_long: 7.34 s against 7.21, and writing after it hit 77 % of the experts against 87 %: the last chunk warms the cache)
static int g_bal = 0;
static int chunk_len(int rest, int cmax) {
    if (!g_bal) return std::min(rest, cmax);
    const int n = (rest + cmax - 1) / cmax;
    return (rest + n - 1) / n;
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
        k_mv_bf16<<<(m.rows + 7) / 8, 256, m.cols * 4, K.st>>>(m.d, m.cols, m.rows, x, y, act, acc);
    }
    // phase 2: RPW rows a warp (the same bits); rows >= mv_big: 4, >= mv_mid: 2, else 1 (M5N_MV=old: k_mv_bf16)
    int mv_big = 32768, mv_mid = 4096;
    bool mv_old = false;
    int mv3 = 1;   // M5N_MV3=0: k_mv2; 1: k_mv3 (x through L1, unrolled 4; k_mv2's bits)
    int router2 = 1;   // M5N_ROUTER2=0: k_mv_bf16x4 + k_router (router2: x through L1, a warp merge instead of 10 block rounds; the same picks)
    void mv2(Card& K, const Mat16& m, const float* x, float* y, int act = 0, int acc = 0, cudaStream_t s = nullptr) {
        if (mv_old) return mv(K, m, x, y, act, acc);
        const size_t sh = (size_t) m.cols * 4;
        if (!s) s = K.st;
        if (mv3) {   // x through L1, the loop unrolled 4 deep (the same bits)
            if (m.rows >= mv_big)
                k_mv3<4, 4><<<(m.rows + 31) / 32, 256, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
            else if (m.rows >= mv_mid)
                k_mv3<2, 4><<<(m.rows + 15) / 16, 256, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
            else
                k_mv3<1, 4><<<(m.rows + 7) / 8, 256, 0, s>>>(m.d, m.cols, m.rows, x, y, act, acc);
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
    int dec = 1, rpw_up = 8, rpw_dn = 8;
    // M5N_OVL=1 (19 Dec night): a MoE block's router, latent down and routed experts on a second stream, beside the mixer (they need
    // only the block's input); the experts whose halves are in VRAM start at once, the copied ones after their copies. The same
    // kernels and inputs: the same bits.
    int ovl = 1;
    int attn2 = 1;   // the token path's attention as k_attn_sc + k_attn_v (k_attn_f's bits, 19 Dec night; M5N_ATTN2=0: k_attn_f)
    // the indexer's flags: the ITOP largest of n scores (topk2: k_topk_hist / k_topk_sel / k_topk_flag2 / k_topk_ties, the same set;
    // M5N_TOPK2=0: k_topk_flags's one block)
    int topk2 = 1;
    void topk_flags(Card& K, int n) {
        if (!topk2 || (topk2 == 1 && n <= 8192)) {   // (19 Dec night: at 4k the one block is as fast; 1: from 8192 on, 2: always)
            k_topk_flags<<<1, 1024, 0, K.st>>>(K.iscore, n, ITOP, K.iflag);
            return;
        }
        CK(cudaMemsetAsync(K.tk, 0, sizeof(TopkSt), K.st));
        const int nbk = std::min((n + 255) / 256, 112);
        for (int j = 0; j < 3; ++j) {
            k_topk_hist<<<nbk, 256, 0, K.st>>>(K.iscore, n, K.tk, j);
            k_topk_sel<<<1, 1024, 0, K.st>>>(K.tk, ITOP, j);
        }
        k_topk_flag2<<<nbk, 256, 0, K.st>>>(K.iscore, n, K.tk, K.iflag);
        k_topk_ties<<<1, 1024, 0, K.st>>>(K.iscore, n, K.tk, K.iflag);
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
            if (rpw_up == 4) M5N_UP(1, 4); else if (rpw_up == 16) M5N_UP(1, 16); else M5N_UP(1, 8);
        }
#undef M5N_UP
    }
    void exp_down(Card& K, const ExpSet& P, int ny = TK, cudaStream_t s = nullptr) {
        if (!s) s = K.st;
#define M5N_DN(D, R) k_exp_down2<D, R><<<dim3(LAT / (8 * R), ny), 256, 0, s>>>(P, K.h, K.wsel, K.ey)
        if (dec == 0) {
            if (rpw_dn == 4) M5N_DN(0, 4); else if (rpw_dn == 16) M5N_DN(0, 16); else M5N_DN(0, 8);
        } else {
            if (rpw_dn == 4) M5N_DN(1, 4); else if (rpw_dn == 16) M5N_DN(1, 16); else M5N_DN(1, 8);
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

    // phase 2 (19 Dec): one token at position pos on card c with the fused kernels (k_start, k_join, k_join_lat, k_gdp_conv_l2n),
    // k_mv2, the register experts and the 8-byte exchange. The same bits as token() (tools/test_m5n.sh: cmp the logits)
    void token2(int c, int pos, bool head = true) {
        Card& K = M.cards[c];
        CK(cudaSetDevice(c));
        const float eps = M.eps_rms;
        k_start<<<1, 1024, 0, K.st>>>(hemb, K.streams, HcRd{K.B[0].hca_r, K.B[0].attn_norm, K.xa}, eps);
        if (K.B[0].moe) k_hc_read<<<1, 1024, 0, K.st>>>(K.streams, K.B[0].hcm_r, K.B[0].pre_norm, K.xr, eps);
        HcRd r1, r2;
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            if (b.moe) {
                const cudaStream_t s = ovl ? K.xst : K.st;
                if (ovl) {
                    CK(cudaEventRecord(K.evx, K.st));
                    CK(cudaStreamWaitEvent(K.xst, K.evx, 0));
                }
                if (router2 && b.router16.d) {   // (k_router's picks and weights, k_mv_bf16x4's sums)
                    k_mv_bf16x4b<<<NE / 8, 256, 0, s>>>(b.router16.d, N, NE, K.xr, K.rl);
                    k_router2<<<1, NE, 0, s>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel);
                } else {
                    router_mv(K, b, s);
                    k_router<<<1, NE, 0, s>>>(K.rl, b.rbias, M.wscale, K.sel, K.wsel, K.hsel);
                }
                CK(cudaEventRecord(K.evsel, s));
                mv2(K, b.ldown, K.xr, K.lat, 0, 0, s);
            }
            if (b.kind == K_GDP) {
                mv2(K, b.gw, K.xa, K.gy);
                k_gdp_conv_l2n<<<(GCH_C / 128 + 7) / 8, 256, 0, K.st>>>(K.gy, b.conv_w, b.conv_st, K.gc, 1e-6f);
                k_gdp_core<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, K.gc, K.gy + GCH_C + GZ_C, b.dtb, b.A, K.go);
                k_gdp_out<<<1, 32 * GHC, 0, K.st>>>(K.go, K.gy + GCH_C, b.snorm, K.gn, eps);
                mv2(K, b.gwo, K.gn, K.part);
            } else {
                mv2(K, b.aw, K.xa, K.ay);
                k_kv_store<<<1, HD, 0, K.st>>>(K.ay + QHC * HD, b.K, b.V, pos);
                k_layernorm<<<1, 128, 0, K.st>>>(K.ay + QHC * HD + 2 * HD, b.ikn_w, b.ikn_b, K.ik, ID, M.eps_ln);
                k_idx_store<<<1, ID, 0, K.st>>>(K.ik, b.Ki, pos);
                const uint8_t* fl = nullptr;
                if (pos + 1 > ITOP) {
                    k_layernorm<<<1, 1024, 0, K.st>>>(K.xa, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
                    mv2(K, b.iqb, K.iqx, K.iq);
                    k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, K.xa, K.iw);
                    k_idx_score<<<(pos + 1 + 7) / 8, 256, 0, K.st>>>(K.iq, K.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, pos + 1, K.iscore);
                    topk_flags(K, pos + 1);
                    fl = K.iflag;
                }
                if (attn2) {
                    const int nk = pos + 1, nb = (nk + AKB - 1) / AKB;
                    k_attn_sc<<<nb, 256, 0, K.st>>>(K.ay, b.K, nk, fl, K.sc, M.ctx, 1.f / 16.f, K.pmax);
                    k_attn_v<<<QHC, 256, 0, K.st>>>(b.V, nk, K.sc, M.ctx, K.pmax, nb, K.ao);
                } else
                    k_attn_f<<<QHC, HD, 0, K.st>>>(K.ay, b.K, b.V, pos + 1, fl, K.sc, M.ctx, 1.f / 16.f, K.ao);
                mv2(K, b.awo, K.ao, K.part);
            }
            if (b.dense || b.moe) {
                r1 = HcRd{b.hcf_r, b.ffn_norm, K.xf};
                r2 = HcRd{};
            } else
                next_reads(K, il, r1, r2);
            k_join<<<1, 1024, 0, K.st>>>(K.part, K.X8, c, K.streams, b.hca_m, b.hca_w, r1, r2, eps);
            if (b.dense) {
                mv2(K, b.fu, K.xf, K.sh, 1);
                mv2(K, b.fd, K.sh, K.part);
                next_reads(K, il, r1, r2);
                k_join<<<1, 1024, 0, K.st>>>(K.part, K.X8, c, K.streams, b.hcf_m, b.hcf_w, r1, r2, eps);
            } else if (b.moe) {
                mv2(K, b.su, K.xf, K.sh, 1);
                mv2(K, b.sd, K.sh, K.part);
                CK(cudaEventSynchronize(K.evsel));
                int picks[TK];
                std::memcpy(picks, (const void*) K.hsel, sizeof picks);
                bool miss[TK];
                const ExpSet P = experts(K, b.mi, picks, miss);
                if (ovl) {   // the picks in VRAM at once on xst, the copied ones after evcp; K.st waits for all before the join
                    ExpSet H = P, Q = P;
                    int nh = 0, nq = 0;
                    H.km = Q.km = 0;
                    for (int k = 0; k < TK; ++k)
                        if (miss[k]) Q.km |= (unsigned long long) k << (4 * nq++);
                        else H.km |= (unsigned long long) k << (4 * nh++);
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
                k_exp_down<<<dim3(LAT / 8, TK), 256, 0, K.st>>>(P, K.h, K.wsel, K.ey);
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
    void gemm(Card& K, const Mat16& W, const float* X, int ldx, int T, float* Y, int ldy, float beta = 0.f) {
        Pf& P = K.pf;
        const size_t n = (size_t) W.rows * W.cols;
        k_bf16_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 4096), 256, 0, K.st>>>(W.d, n, P.w32);
        const float one = 1.f;
        if (cublasSgemm(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, W.rows, T, W.cols, &one, P.w32, W.cols, X, ldx, &beta, Y, ldy) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("m5n: cublasSgemm failed");
    }
    void gemm_f32(Card& K, const float* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy) {
        const float one = 1.f, zero = 0.f;
        if (cublasSgemm(K.pf.cb, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, W, cols, X, ldx, &zero, Y, ldy) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("m5n: cublasSgemm failed");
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
    int gdp2 = 1;      // the chunk's GDP steps with k_gdp_core_T2 (the same bits as k_gdp_core_T; M5N_GDP2=0: the old one)
    int pf_resfirst = 0;   // M5N_PF_RES=1: the chunk's resident experts first, in one launch (19 Dec night: 582 tok/s against 646, off)
    int attnT = 2;   // the chunk's attention: 2 / 4 query heads a block (k_attn_T4, k_attn_T's bits), 1: k_attn_T (M5N_ATTNT)
    int idx2 = 1;    // the chunk's indexer scores with k_idx_score_T2 (IQB queries a key row, the same bits; M5N_IDX2=0: k_idx_score_T)
    // warm: the last chunk of a prompt leaves its experts in the VRAM slots (copied from staging on the card), so the writing
    // after it starts with a warm cache as after a prompt read token by token
    void experts_pf(Card& K, const Block& b, int T, bool warm) {
        Pf& P = K.pf;
        CK(cudaEventSynchronize(P.ev_sel));
        const int np = T * TK;
        static thread_local std::vector<int> cnt, pos;
        cnt.assign(NE, 0);
        for (int i = 0; i < np; ++i) ++cnt[(size_t) P.h_sel[i]];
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
        for (int i = 0; i < np; ++i) P.h_rows[pos[(size_t) P.h_sel[i]]++] = i;   // picks in order within each expert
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
        if (warm) {
            Lru& U = K.lru;
            std::vector<char> keep((size_t) K.slots, 0);
            std::vector<int> mine((size_t) nu, -1);
            for (int u = 0; u < nu; ++u) {
                auto f = U.slot_of.find(b.mi * NE + used[(size_t) u]);
                if (f != U.slot_of.end()) keep[(size_t) f->second] = 1, mine[(size_t) u] = f->second;
            }
            auto it = U.lru.begin();
            for (int u = 0; u < nu; ++u) {
                if (mine[(size_t) u] >= 0) continue;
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
        }
        CK(cudaMemcpyAsync(P.d_base, P.h_base, (size_t) nu * sizeof(void*), cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_ofs, P.h_ofs, (size_t) (nu + 1) * 4, cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_rows, P.h_rows, (size_t) np * 4, cudaMemcpyHostToDevice, K.st));
        // tiles of 8 picks (up) and 4 (down) of each used expert, group by group
        std::vector<int> gtu(groups.size() + 1), gtd(groups.size() + 1);
        int ntu = 0, ntd = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            gtu[gi] = ntu, gtd[gi] = ntd;
            for (const int u : groups[gi].us) {
                const int o = P.h_ofs[u], cn = P.h_ofs[u + 1] - o;
                {
                    const int tu = pf_gemm ? GBM : pf_up;
                    for (int f = 0; f < cn; f += tu) P.h_tup[ntu++] = PfTile{u, o + f, std::min(tu, cn - f), 0};
                }
                for (int f = 0; f < cn; f += pf_dn) P.h_tdn[ntd++] = PfTile{u, o + f, std::min(pf_dn, cn - f), 0};
            }
        }
        gtu[groups.size()] = ntu, gtd[groups.size()] = ntd;
        CK(cudaMemcpyAsync(P.d_tup, P.h_tup, (size_t) ntu * sizeof(PfTile), cudaMemcpyHostToDevice, K.st));
        CK(cudaMemcpyAsync(P.d_tdn, P.h_tdn, (size_t) ntd * sizeof(PfTile), cudaMemcpyHostToDevice, K.st));
        const PfExp E{P.d_base, P.d_ofs, P.d_rows};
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
            if (pf_gemm == 2 && nup > 0) {
                static_assert(G2M == GBM, "k_moe_gemm2 takes k_moe_gemm's tiles");
                k_moe_gemm2<true><<<dim3(nup, FEC / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, nullptr, P.eh);
                k_moe_gemm2<false><<<dim3(nup, LAT / G2N), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
            } else if (pf_gemm && nup > 0) {
                k_moe_gemm<true><<<dim3(nup, FEC / GBN), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, nullptr, P.eh);
                k_moe_gemm<false><<<dim3(nup, LAT / GBN), 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.eh, P.wsel, P.ey);
            } else if (nup > 0) {
                k_exp_up_T<8, 8><<<nup, 256, 0, K.st>>>(E, P.d_tup, gtu[gi], P.lat, P.eh);
            }
            if (!pf_gemm && ndn > 0) {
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
        const float eps = M.eps_rms;
        CK(cudaMemcpyAsync(P.emb, hembT, (size_t) T * N * 4, cudaMemcpyHostToDevice, K.st));
        k_start_T<<<T, 1024, 0, K.st>>>(P.emb, P.st, HcRd{K.B[0].hca_r, K.B[0].attn_norm, P.xa}, eps);
        if (K.B[0].moe) k_hc_read_T<<<T, 1024, 0, K.st>>>(P.st, HcRd{K.B[0].hcm_r, K.B[0].pre_norm, P.xr}, eps);
        HcRd r1, r2;
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            if (b.moe) {
                if (b.router16.d) gemm(K, b.router16, P.xr, N, T, P.rl, NE);
                else gemm_f32(K, b.router, NE, N, P.xr, N, T, P.rl, NE);
                k_router_T<<<T, NE, 0, K.st>>>(P.rl, b.rbias, M.wscale, P.sel, P.wsel);
                CK(cudaMemcpyAsync(P.h_sel, P.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
                CK(cudaEventRecord(P.ev_sel, K.st));
                gemm(K, b.ldown, P.xr, N, T, P.lat, LAT);
            }
            if (b.kind == K_GDP) {
                gemm(K, b.gw, P.xa, N, T, P.gy, GROWS_C);
                k_gdp_conv_T<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(P.gy, b.conv_w, b.conv_st, P.gc, T);
                k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256, 0, K.st>>>(P.gc, 1e-6f);
                if (gdp2)
                    k_gdp_core_T2<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, P.gc, P.gy, b.dtb, b.A, P.go, T);
                else
                    k_gdp_core_T<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, P.gc, P.gy, b.dtb, b.A, P.go, T);
                k_gdp_out_T<<<T, 32 * GHC, 0, K.st>>>(P.go, P.gy, b.snorm, P.gn, eps);
                gemm(K, b.gwo, P.gn, GZ_C, T, P.part, N);
            } else {
                gemm(K, b.aw, P.xa, N, T, P.ay, AROWS_C);
                k_kv_T<<<T, 256, 0, K.st>>>(P.ay, b.K, b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0);
                if (p0 + T > ITOP) {   // the indexer for the tokens past ITOP positions
                    float* iqx = P.xf;   // (free until the join below writes the FFN read)
                    k_layernorm_T<<<T, 1024, 0, K.st>>>(P.xa, b.iqn_w, b.iqn_b, iqx, N, M.eps_ln);
                    gemm(K, b.iqb, iqx, N, T, P.iq, IH * ID);
                    gemm_f32(K, b.iproj, IH, N, P.xa, N, T, P.iw, IH);
                    for (int t0 = std::max(0, ITOP - p0); t0 < T; t0 += P.nq) {
                        const int nq = std::min(P.nq, T - t0), nmax = p0 + t0 + nq;
                        if (idx2)
                            k_idx_score_T2<<<dim3((nmax + 63) / 64, (nq + IQB - 1) / IQB), 256, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, nq, P.isc, M.ctx);
                        else
                            k_idx_score_T<<<dim3((nmax + 7) / 8, nq), 256, 0, K.st>>>(P.iq, P.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, p0, t0, P.isc, M.ctx);
                        k_topk_list_T<<<nq, 1024, 0, K.st>>>(P.isc, M.ctx, p0, t0, P.list);
                    }
                }
                if (attnT == 4)
                    k_attn_T4<4><<<dim3(QHC / 4, T), 256, 0, K.st>>>(P.ay, b.K, b.V, P.list, p0, 1.f / 16.f, P.ao);
                else if (attnT == 2)
                    k_attn_T4<2><<<dim3(QHC / 2, T), 256, 0, K.st>>>(P.ay, b.K, b.V, P.list, p0, 1.f / 16.f, P.ao);
                else
                    k_attn_T<<<dim3(QHC, T), 256, 0, K.st>>>(P.ay, b.K, b.V, P.list, p0, 1.f / 16.f, P.ao);
                gemm(K, b.awo, P.ao, QHC * HD, T, P.part, N);
            }
            if (b.dense || b.moe) r1 = HcRd{b.hcf_r, b.ffn_norm, P.xf}, r2 = HcRd{};
            else next_reads_pf(K, il, r1, r2);
            const float* th = xchg_pf(K, P.part, T, N, false);
            k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hca_m, b.hca_w, r1, r2, eps);
            if (b.dense) {
                gemm(K, b.fu, P.xf, N, T, P.sh, FDC);
                k_relu2c<<<4096, 256, 0, K.st>>>(P.sh, (size_t) T * FDC);
                gemm(K, b.fd, P.sh, FDC, T, P.part, N);
                next_reads_pf(K, il, r1, r2);
                th = xchg_pf(K, P.part, T, N, false);
                k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
            } else if (b.moe) {
                gemm(K, b.su, P.xf, N, T, P.sh, FSC);
                k_relu2c<<<4096, 256, 0, K.st>>>(P.sh, (size_t) T * FSC);
                gemm(K, b.sd, P.sh, FSC, T, P.part, N);
                experts_pf(K, b, T, head);
                k_lat_sum_T<<<T, LAT, 0, K.st>>>(P.ey, P.latp);
                th = xchg_pf(K, P.latp, T, LAT, true);
                k_lat_norm_T<<<T, LAT, 0, K.st>>>(P.latp, th, c, b.rnorm, P.latn, eps);
                gemm(K, b.lup, P.latn + LATC * c, LAT, T, P.part, N, 1.f);
                next_reads_pf(K, il, r1, r2);
                th = xchg_pf(K, P.part, T, N, false);
                k_join_T<<<T, 1024, 0, K.st>>>(P.part, th, c, P.st, b.hcf_m, b.hcf_w, r1, r2, eps);
            }
        }
        if (head) {
            mv2(K, K.out, P.xa + (size_t) (T - 1) * N, K.logits);
            argmax(K, K.logits, VH * c, K.am);
            CK(cudaMemcpyAsync(am[c], K.am, 8, cudaMemcpyDeviceToHost, K.st));
        }
        CK(cudaStreamSynchronize(K.st));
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
        const uint16_t* r = M.emb + (size_t) tok * N;
        for (int i = 0; i < N; ++i) d[i] = bf2f_host(r[i]);
    }
    void set_chunk_emb(const int* toks, int p0, int T) {
        for (int t = 0; t < T; ++t) emb_row(toks[t], p0 + t, hembT + (size_t) t * N);
    }
    // both cards read toks[0 .. T) at positions p0 ..; the next greedy token after the last (head) or -1
    int run_chunk(const int* toks, int p0, int T, bool head) {
        set_chunk_emb(toks, p0, T);
        std::thread t1([&]() {
            bind_node(1);
            chunk(1, p0, T, head);
        });
        {
            static thread_local bool bound = false;   // this thread drives card 0 (bound to its node once)
            if (!bound) bind_node(0), bound = true;
            chunk(0, p0, T, head);
        }
        t1.join();
        return head ? (am[0][0] >= am[1][0] ? f2i(am[0][1]) : f2i(am[1][1])) : -1;
    }

    // ================================================================== phase 4 (19 Dec): verify windows (Win, m5n_win.cuh)
    float* hembW = nullptr;      // page-locked [TWMAX][N]: a window's embeddings
    float amw[NC][TWMAX][2] = {};
    int mvt_sh_max = env("M5N_MVT_SH") ? atoi(env("M5N_MVT_SH")) : 0;   // 19 Dec: through the read-only cache, unrolled, was faster (101.8 vs 89.6)
    // y[t] (+)= W . x[t] for t < T, the token path's bits (k_mvT); RPW by rows as mv2
    void mvT(Card& K, const Mat16& m, const float* x, int ldx, int T, float* y, int ldy, int act = 0, int acc = 0) {
        const int rpw = m.rows >= mv_big ? 4 : m.rows >= mv_mid ? 2 : 1;
        const int g = (m.rows + 8 * rpw - 1) / (8 * rpw);
        const bool sh = mvt_sh_max > 0;   // M5N_MVT_SH=0: the vectors through the read-only cache instead of shared memory
#define M5N_MVT(TT, RR)                                                                                       \
    do {                                                                                                      \
        if (sh) k_mvT<TT, RR, true><<<g, 256, 0, K.st>>>(m.d, m.cols, m.rows, x, ldx, y, ldy, act, acc);   \
        else k_mvT<TT, RR, false><<<g, 256, 0, K.st>>>(m.d, m.cols, m.rows, x, ldx, y, ldy, act, acc);     \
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
    void experts_w(Card& K, const Block& b, int T) {
        Win& W = K.win;
        Lru& U = K.lru;
        CK(cudaEventSynchronize(K.evsel));
        const int np = T * TK;
        int ue[TWMAX * TK], us[TWMAX * TK], cnt[TWMAX * TK];
        int nu = 0;
        int uof[TWMAX * TK];   // a pick's expert index u
        for (int i = 0; i < np; ++i) {
            const int e = W.hsel[i];
            int u = 0;
            while (u < nu && ue[u] != e) ++u;
            if (u == nu) ue[nu] = e, us[nu] = -1, cnt[nu] = 0, ++nu;
            ++cnt[u];
            uof[i] = u;
        }
        std::vector<char> mine((size_t) K.slots, 0);
        for (int u = 0; u < nu; ++u) {
            auto f = U.slot_of.find(b.mi * NE + ue[u]);
            if (f != U.slot_of.end()) us[u] = f->second, mine[(size_t) f->second] = 1, ++U.hits;
        }
        auto it = U.lru.begin();
        for (int u = 0; u < nu; ++u) {
            if (us[u] >= 0) continue;
            while (it != U.lru.end() && mine[(size_t) *it]) ++it;
            if (it == U.lru.end()) throw std::runtime_error("m5n: a window needs more expert slots than the card has");
            const int s = *it++;
            mine[(size_t) s] = 1;
            const int key = b.mi * NE + ue[u];
            if (U.owner[(size_t) s] >= 0) U.slot_of.erase(U.owner[(size_t) s]);
            U.owner[(size_t) s] = key;
            U.slot_of[key] = s;
            us[u] = s;
            ++U.misses;
            CK(cudaMemcpyAsync(K.pool + (size_t) s * HALF_EXP, K.hexp + ((size_t) b.mi * NE + ue[u]) * HALF_EXP, HALF_EXP, cudaMemcpyHostToDevice, K.cst));
        }
        CK(cudaEventRecord(K.evcp, K.cst));
        for (int i = 0; i < np; ++i) {   // the most recent in pick order
            const int s = us[uof[i]];
            U.lru.erase(U.it[(size_t) s]);
            U.it[(size_t) s] = U.lru.insert(U.lru.end(), s);
        }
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
        int ntu = 0, ntd = 0;
        for (int u = 0; u < nu; ++u) {
            for (int f = 0; f < cnt[u]; f += 8) tup[ntu++] = PfTile{u, ofs[u] + f, std::min(8, cnt[u] - f), 0};
            for (int f = 0; f < cnt[u]; f += 4) tdn[ntd++] = PfTile{u, ofs[u] + f, std::min(4, cnt[u] - f), 0};
        }
        CK(cudaMemcpyAsync(W.d_pack, W.h_pack, 1024 + 32 * 64, cudaMemcpyHostToDevice, K.st));
        CK(cudaStreamWaitEvent(K.st, K.evcp, 0));
        const PfExp E{(const uint8_t* const*) W.d_pack, (const int*) (W.d_pack + 512), (const int*) (W.d_pack + 768)};
        // a window has few tiles: each tile's rows over 16 (up) / 8 (down) blocks
        k_exp_up_T<8, 8><<<dim3(ntu, 16), 256, 0, K.st>>>(E, (const PfTile*) (W.d_pack + 1024), 0, W.lat, W.eh);
        k_exp_down_T<4, 8><<<dim3(ntd, 8), 256, 4 * DNB * XP * 4, K.st>>>(E, (const PfTile*) (W.d_pack + 1024 + 16 * 64), 0, W.eh, W.wsel, W.ey);
    }
    // tokens hembW[0 .. T) at positions p0 .. on card c: every position's logits (W.logits) and greedy token (amw[c][t]); the
    // GDP states after each position kept (W.ssave / csave) for keep()
    void window(int c, int p0, int T) {
        Card& K = M.cards[c];
        Win& W = K.win;
        CK(cudaSetDevice(c));
        const float eps = M.eps_rms;
        k_start_T<<<T, 1024, 0, K.st>>>(hembW, W.st, HcRd{K.B[0].hca_r, K.B[0].attn_norm, W.xa}, eps);
        if (K.B[0].moe) k_hc_read_T<<<T, 1024, 0, K.st>>>(W.st, HcRd{K.B[0].hcm_r, K.B[0].pre_norm, W.xr}, eps);
        HcRd r1, r2;
        for (int il = 0; il < M.nb; ++il) {
            Block& b = K.B[il];
            if (b.moe) {
                if (b.router16.d) {
#define M5N_RT(TT) k_mv_bf16x4T<TT><<<NE / 8, 256, 0, K.st>>>(b.router16.d, N, NE, W.xr, W.rl)
                    if (T == 1) M5N_RT(1); else if (T == 2) M5N_RT(2); else if (T == 3) M5N_RT(3); else M5N_RT(4);
#undef M5N_RT
                } else
                    for (int t = 0; t < T; ++t) k_mv_f32<<<NE / 8, 256, N * 4, K.st>>>(b.router, N, NE, W.xr + (size_t) t * N, W.rl + (size_t) t * NE);
                k_router_T<<<T, NE, 0, K.st>>>(W.rl, b.rbias, M.wscale, W.sel, W.wsel);
                CK(cudaMemcpyAsync(W.hsel, W.sel, (size_t) T * TK * 4, cudaMemcpyDeviceToHost, K.st));
                CK(cudaEventRecord(K.evsel, K.st));
                mvT(K, b.ldown, W.xr, N, T, W.lat, LAT);
            }
            if (b.kind == K_GDP) {
                mvT(K, b.gw, W.xa, N, T, W.gy, GROWS_C);
                k_gdp_conv_T<<<(GCH_C + 255) / 256, 256, 0, K.st>>>(W.gy, b.conv_w, b.conv_st, W.gc, T, W.csave[(size_t) il]);
                k_l2n_T<<<dim3((GHC + GR * GHC + 7) / 8, T), 256, 0, K.st>>>(W.gc, 1e-6f);
                k_gdp_core_T<<<dim3(GHC, 4), 64, 0, K.st>>>(b.S, W.gc, W.gy, b.dtb, b.A, W.go, T, W.ssave[(size_t) il]);
                k_gdp_out_T<<<T, 32 * GHC, 0, K.st>>>(W.go, W.gy, b.snorm, W.gn, eps);
                mvT(K, b.gwo, W.gn, GZ_C, T, W.part, N);
            } else {
                mvT(K, b.aw, W.xa, N, T, W.ay, AROWS_C);
                k_kv_T<<<T, 256, 0, K.st>>>(W.ay, b.K, b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0);
                if (p0 + T <= ITOP)
                    k_attn_T<<<dim3(QHC, T), 256, 0, K.st>>>(W.ay, b.K, b.V, nullptr, p0, 1.f / 16.f, W.ao);
                else
                    for (int t = 0; t < T; ++t) {   // the token path's kernels a query (its indexer past ITOP)
                        const int n = p0 + t + 1;
                        const uint8_t* fl = nullptr;
                        if (n > ITOP) {
                            k_layernorm<<<1, 1024, 0, K.st>>>(W.xa + (size_t) t * N, b.iqn_w, b.iqn_b, K.iqx, N, M.eps_ln);
                            mv2(K, b.iqb, K.iqx, K.iq);
                            k_mv_f32<<<1, 256, N * 4, K.st>>>(b.iproj, N, IH, W.xa + (size_t) t * N, K.iw);
                            k_idx_score<<<(n + 7) / 8, 256, 0, K.st>>>(K.iq, K.iw, 1.f / sqrtf((float) (IH * ID)), b.Ki, n, K.iscore);
                            topk_flags(K, n);
                            fl = K.iflag;
                        }
                        k_attn_f<<<QHC, HD, 0, K.st>>>(W.ay + (size_t) t * AROWS_C, b.K, b.V, n, fl, K.sc, M.ctx, 1.f / 16.f,
                                                         W.ao + (size_t) t * QHC * HD);
                    }
                mvT(K, b.awo, W.ao, QHC * HD, T, W.part, N);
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
                experts_w(K, b, T);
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
        CK(cudaStreamSynchronize(K.st));
    }
    // both cards read toks[0 .. T) at positions p0 ..; next[t] = the greedy token after position p0 + t
    void run_window(const int* toks, int p0, int T, int* next) {
        for (int t = 0; t < T; ++t) {
            const uint16_t* r = M.emb + (size_t) toks[t] * N;
            float* d = hembW + (size_t) t * N;
            for (int i = 0; i < N; ++i) d[i] = bf2f_host(r[i]);
        }
        std::thread t1([&]() {
            bind_node(1);
            window(1, p0, T);
        });
        {
            static thread_local bool bound = false;
            if (!bound) bind_node(0), bound = true;
            window(0, p0, T);
        }
        t1.join();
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
        k_kv_T<<<T, 256, 0, K.st>>>(W.ay, b.K, b.V, b.Ki, b.ikn_w, b.ikn_b, M.eps_ln, p0);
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
    }
    // both cards: the head over etoks[0 .. T) at positions p0 .. with h = hrow[c] (stride ldh); the last row's draft token
    int run_mtp(const int* etoks, int p0, int T, const float* const* hrow, int ldh) {
        for (int t = 0; t < T; ++t) {
            const uint16_t* r = M.emb + (size_t) etoks[t] * N;
            float* d = hembM + (size_t) t * N;
            for (int i = 0; i < N; ++i) d[i] = bf2f_host(r[i]);
        }
        std::thread t1([&]() {
            bind_node(1);
            mtp_window(1, p0, T, hrow[1], ldh);
        });
        {
            static thread_local bool bound = false;
            if (!bound) bind_node(0), bound = true;
            mtp_window(0, p0, T, hrow[0], ldh);
        }
        t1.join();
        return amm[0][0] >= amm[1][0] ? f2i(amm[0][1]) : f2i(amm[1][1]);
    }
    // k drafts after a fold: d[0] = the fold's token, then the head on its own hidden, a token at a time from position p
    void mtp_more(int* d, int k, int p) {
        for (int j = 1; j < k; ++j) {
            const float* h[NC];
            for (int c = 0; c < NC; ++c) h[c] = M.cards[c].mtp.mfin + (size_t) (j == 1 ? mtp_last : 0) * N;
            d[j] = run_mtp(&d[j - 1], p + j - 1, 1, h, N);
            mtp_last = 0;
        }
    }
    int mtp_last = 0;   // the fold's last row (where its draft hidden is) for the first mtp_more step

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
    W.sel = (int*) dalloc(K, T * TK * 4);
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
    P.TC = TC;
    if (const char* v = env("M5N_PF_STG")) P.nstg = std::max(4, atoi(v));
    const size_t T = (size_t) TC;
    const size_t before = K.vram;
    auto f = [&](size_t n) { return (float*) dalloc(K, n * 4); };
    P.emb = f(T * N), P.st = f(T * HCS * N), P.xa = f(T * N), P.xr = f(T * N), P.xf = f(T * N);
    const size_t gdp = T * (GROWS_C + GCH_C + 2 * GZ_C), ex = T * TK * FEC;
    P.mix = f(std::max(gdp, ex));   // GDP's rows while the mixer runs, the experts' hidden rows after it
    P.gy = P.mix, P.gc = P.gy + T * GROWS_C, P.go = P.gc + T * GCH_C, P.gn = P.go + T * GZ_C, P.eh = P.mix;
    P.ay = f(T * AROWS_C), P.ao = f(T * QHC * HD), P.part = f(T * N), P.recv[0] = f(T * N), P.recv[1] = f(T * N);
    P.rl = f(T * NE), P.wsel = f(T * TK), P.lat = f(T * LAT), P.latp = f(T * LAT), P.latn = f(T * LAT);
    P.lrecv[0] = f(T * LAT), P.lrecv[1] = f(T * LAT), P.sh = f(T * FDC), P.ey = f(T * TK * LAT);
    size_t mx = (size_t) VH * 0;
    for (const Block& b : K.B)
        for (const Mat16* m : {&b.gw, &b.gwo, &b.aw, &b.iqb, &b.awo, &b.fu, &b.fd, &b.ldown, &b.lup, &b.su, &b.sd, &b.router16})
            mx = std::max(mx, (size_t) m->rows * m->cols);
    P.w32 = f(mx);
    P.iq = f(T * IH * ID), P.iw = f(T * IH), P.isc = f((size_t) P.nq * M.ctx);
    P.sel = (int*) dalloc(K, T * TK * 4), P.list = (int*) dalloc(K, T * ITOP * 4);
    P.stg = (uint8_t*) dalloc(K, (size_t) 2 * P.nstg * HALF_EXP);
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
    if (cublasCreate(&P.cb) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("m5n: cublasCreate failed");
    cublasSetStream(P.cb, K.st);
    CK(cudaStreamSynchronize(K.st));
    if (c == 0)
        std::fprintf(stderr, "m5n: chunks of %d tokens: %.0f MiB a card (staging %d halves a group)\n", TC, (K.vram - before) / 1048576.0, P.nstg);
}
// the model on both cards: weights, the experts' halves in page-locked RAM, the exchange, the VRAM slots (all free VRAM but
// 900 MiB, the snapshots' room and `slots` when > 0 aside)
static void load_model(Model& M, int ctx, int slots, int nsnap, int chunk = 0, bool win = false) {
    const double t0 = now_s();
    M.ctx = ctx;
    M.nb = (int) M.g.i("nemochonk.block_count") - (int) M.g.i("nemochonk.nextn_predict_layers");
    if (M.g.i("nemochonk.nextn_predict_layers") >= 1 && !(env("M5N_MTP") && std::string(env("M5N_MTP")) == "0")) M.mtp_il = M.nb;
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
    M.emb = (const uint16_t*) M.g.t("token_embd.weight").data;
    std::fprintf(stderr, "m5n: %d blocks, %d MoE, ctx %d, eps %g / %g, scale %.3f\n", M.nb, M.nmoe, ctx, M.eps_rms, M.eps_ln, M.wscale);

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
        s = std::min(s, M.nmoe * NE);
        K.slots = s;
        K.pool = (uint8_t*) dalloc(K, (size_t) s * HALF_EXP);
        K.lru.init(s);
        std::fprintf(stderr, "m5n: card %d: %.2f GiB of weights, %d expert slots (%.1f %% of %d)\n", c, (K.vram - (size_t) s * HALF_EXP) / 1073741824.0,
                     s, 100.0 * s / (M.nmoe * NE), M.nmoe * NE);
    }
    for (int c = 0; c < NC; ++c) {   // the two halves must take the same decisions
        if (M.cards[c].slots != M.cards[0].slots) {
            const int s = std::min(M.cards[0].slots, M.cards[1].slots);
            for (int k = 0; k < NC; ++k) M.cards[k].slots = s, M.cards[k].lru = Lru(), M.cards[k].lru.init(s);
        }
    }
    std::fprintf(stderr, "m5n: loaded in %.1f s\n", now_s() - t0);
}
static void engine_env(Engine& E) {
    if (const char* v = env("M5N_PF_UP")) E.pf_up = atoi(v) == 16 ? 16 : 8;
    if (const char* v = env("M5N_PF_GEMM")) E.pf_gemm = atoi(v);
    if (const char* v = env("M5N_PF_DN")) E.pf_dn = atoi(v) == 6 ? 6 : 4;
    if (const char* v = env("M5N_DEC")) E.dec = atoi(v) ? 1 : 0;
    if (const char* v = env("M5N_OVL")) E.ovl = atoi(v);
    if (const char* v = env("M5N_GDP2")) E.gdp2 = atoi(v);
    if (const char* v = env("M5N_ATTN2")) E.attn2 = atoi(v);
    if (const char* v = env("M5N_TOPK2")) E.topk2 = atoi(v);
    if (const char* v = env("M5N_ATTNT")) E.attnT = atoi(v);
    if (const char* v = env("M5N_IDX2")) E.idx2 = atoi(v);
    if (const char* v = env("M5N_MV3")) E.mv3 = atoi(v);
    if (const char* v = env("M5N_ROUTER2")) E.router2 = atoi(v);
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
// (M5N_SNAPS of them a card, the earliest dropped first); K/V rows past a rewind are written again.
struct M5nServe : q4e::ServeEngine {
    Model& M;
    Engine& E;
    int ctx;
    std::vector<int> toks;
    int pending = -1;
    int snap_every = 4096;
    int chunk_min = 16;   // fewer tokens than this read one at a time (M5N_CHUNK_MIN)
    struct Snap {
        int pos = -1, buf = -1;
    };
    std::vector<Snap> snaps;
    std::vector<float> hl;
    M5nServe(Model& m, Engine& e, int c) : M(m), E(e), ctx(c), hl((size_t) VOCAB) {
        if (const char* v = env("M5N_SNAP_EVERY")) snap_every = std::max(256, atoi(v));
        if (const char* v = env("M5N_CHUNK_MIN")) chunk_min = std::max(1, atoi(v));
    }
    int vocab() const override { return VOCAB; }
    int max_context() const override { return ctx; }
    bool is_eos(int t) const override { return t == 2; }
    int max_window() const override { return 1; }
    const std::vector<int>& tokens() const override { return toks; }
    std::string info() const override { return "model=mistral5-nano engine_build=m5n"; }
    // pictures (GENI): a run of [IMG] tokens a picture in the server's ids, the rows m5n_vis made (the model's width)
    int image_pad() const override { return 10; }
    int image_width() const override { return N; }
    void set_images(const std::vector<q4e::Image>& images) override { E.imgs = images; }

    // the token at the next position on both cards; the greedy next token (head) or -1
    int step(int tok, bool head) {
        const int pos = (int) toks.size();
        E.set_emb(tok, pos);
        std::thread t1([&]() {
            bind_node(1);
            E.token2(1, pos, head);
        });
        {
            static thread_local bool bound = false;   // this thread drives card 0 (bound to its node once)
            if (!bound) bind_node(0), bound = true;
            E.token2(0, pos, head);
        }
        t1.join();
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
        const int pos = (int) toks.size();
        const int nb = (int) M.cards[0].snapbuf.size();
        if (nb == 0) return;
        for (const Snap& s : snaps)
            if (s.pos == pos) return;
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
        copy_states(buf, true);
        snaps.push_back(Snap{pos, buf});
    }
    int rewind(int p) override {
        pending = -1;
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
        std::fprintf(stderr, "m5n serve: back to position %d (asked %d), %zu snapshots kept\n", kept, p, snaps.size());
        return kept;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        pending = -1;
        ReadPower::Hold power_hold(n);   // M5N_READ_POWER: the higher limit while a long read runs (q4e's)
        int next = -1;
        const int TC = M.cards[0].pf.TC;
        for (int i = 0; i < n;) {
            const int pos = (int) toks.size();
            int T = n - i;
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
        return next;
    }
    void verify(const int* win, int n, int* next) override {
        if (n != 1) throw std::runtime_error("m5n verifies one token a window");
        if ((int) toks.size() >= ctx) throw std::runtime_error("the context is full");
        next[0] = step(win[0], true);
        pending = win[0];
    }
    void commit(int a) override {
        if (a != 0 || pending < 0) throw std::runtime_error("m5n: commit without its verify");
        toks.push_back(pending);
        pending = -1;
    }
    const float* logits(int r) override {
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
    const int chunk = env("M5N_CHUNK") ? std::max(0, atoi(env("M5N_CHUNK"))) : 1024;   // 0: the prompt one token at a time
    Model* M = new Model(a.model);
    load_model(*M, a.max_ctx, -1, nsnap, chunk);
    Engine* E = new Engine(*M);
    engine_env(*E);
    if (chunk > 0) CK(cudaHostAlloc((void**) &E->hembT, (size_t) chunk * N * 4, cudaHostAllocPortable));
    M5nServe S(*M, *E, a.max_ctx);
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
    const int chunk = env("M5N_CHUNK") ? std::max(0, atoi(env("M5N_CHUNK"))) : 0;   // the prompt in chunks of this many (phase 3)
    int wT = env("M5N_WIN") ? std::min(TWMAX, std::max(1, atoi(env("M5N_WIN")))) : 1;   // verify windows of wT tokens (phase 4 test)
    const int mtpk = env("M5N_MTP_K") ? std::min(TWMAX - 1, std::max(0, atoi(env("M5N_MTP_K")))) : 0;   // MTP drafts a window (phase 4)
    if (mtpk > 0) wT = mtpk + 1;
    int drafts[TWMAX] = {};
    Model M(model);
    load_model(M, ctx, slots, 0, chunk, wT > 1);
    std::vector<std::thread> th;
    bool old = env("M5N_OLD") != nullptr;
    Engine E(M);
    if (mtpk > 0) {
        if (M.mtp_il < 0) throw std::runtime_error("M5N_MTP_K needs the GGUF's MTP head (and M5N_MTP not 0)");
        CK(cudaHostAlloc((void**) &E.hembM, (size_t) TWMAX * N * 4, cudaHostAllocPortable));
    }
    if (const char* v = env("M5N_DEC")) E.dec = atoi(v) ? 1 : 0;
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
    if (const char* v = env("M5N_TOPK2")) E.topk2 = atoi(v);
    if (const char* v = env("M5N_ATTNT")) E.attnT = atoi(v);
    if (const char* v = env("M5N_IDX2")) E.idx2 = atoi(v);
    if (const char* v = env("M5N_MV3")) E.mv3 = atoi(v);
    if (const char* v = env("M5N_ROUTER2")) E.router2 = atoi(v);
    if (const char* v = env("M5N_PF_RES")) E.pf_resfirst = atoi(v);
    if (const char* v = env("M5N_GDP2")) E.gdp2 = atoi(v);
    const int bal0 = g_bal;
    struct { int dec, rpw_up, rpw_dn; bool mv_old; int mv_big, mv_mid, pf_up, pf_dn, pf_gemm, ovl, gdp2, pf_resfirst, attn2, topk2, attnT, idx2, mv3, router2; } const E0{E.dec, E.rpw_up, E.rpw_dn, E.mv_old, E.mv_big, E.mv_mid, E.pf_up, E.pf_dn, E.pf_gemm, E.ovl, E.gdp2, E.pf_resfirst, E.attn2, E.topk2, E.attnT, E.idx2, E.mv3, E.router2};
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
        const std::string& cfg = sweep[rep];
        if (!cfg.empty()) {
            old = false;
            E.dec = E0.dec, E.rpw_up = E0.rpw_up, E.rpw_dn = E0.rpw_dn, E.mv_old = E0.mv_old, E.mv_big = E0.mv_big, E.mv_mid = E0.mv_mid;
            E.pf_up = E0.pf_up, E.pf_dn = E0.pf_dn, E.pf_gemm = E0.pf_gemm, E.ovl = E0.ovl, E.gdp2 = E0.gdp2, E.pf_resfirst = E0.pf_resfirst, E.attn2 = E0.attn2, E.topk2 = E0.topk2, E.attnT = E0.attnT, E.idx2 = E0.idx2, E.mv3 = E0.mv3, E.router2 = E0.router2, g_bal = bal0;
            std::string kv;
            for (char ch : cfg + ",")
                if (ch == ',') {
                    const size_t eq = kv.find('=');
                    const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
                    if (k == "old") old = true;
                    else if (k == "dec") E.dec = atoi(v.c_str()) ? 1 : 0;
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
                    else if (k == "m3") E.mv3 = atoi(v.c_str());
                    else if (k == "rt") E.router2 = atoi(v.c_str());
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
        std::vector<int> outt;
        const int total = (int) toks.size() + gen;
        double tp = now_s(), tg = 0;
        int next = -1;
        const size_t h0 = M.cards[0].lru.hits, m0 = M.cards[0].lru.misses;
        int pos0 = 0;
        if (chunk > 0 && !old) {   // the prompt in chunks; its logits a token at a time from the chunk's head reads
            if (!E.hembT) CK(cudaHostAlloc((void**) &E.hembT, (size_t) chunk * N * 4, cudaHostAllocPortable));
            for (int i = 0; i < (int) toks.size();) {
                const int T = chunk_len((int) toks.size() - i, chunk);
                const bool lastc = i + T == (int) toks.size();
                const int nx = E.run_chunk(toks.data() + i, i, T, lastc);
                if (flog)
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
            for (int c = 0; c < NC; ++c)
                th.emplace_back([&, c]() {
                    bind_node(c);
                    if (old) E.token(c, pos);
                    else E.token2(c, pos);
                });
            for (auto& t : th) t.join();
            th.clear();
            next = E.am[0][0] >= E.am[1][0] ? f2i(E.am[0][1]) : f2i(E.am[1][1]);
            if (mtpk > 0 && pos < (int) toks.size()) {   // the MTP head's K/V for the prompt: (h_pos, the token after it) at pos
                const float* h[NC] = {M.cards[0].xa, M.cards[1].xa};
                const int e = pos + 1 < (int) toks.size() ? toks[(size_t) pos + 1] : next;
                const int d0 = E.run_mtp(&e, pos, 1, h, N);
                if (pos == (int) toks.size() - 1) {   // the fold of the prompt's last position: the first drafts
                    drafts[0] = d0;
                    E.mtp_last = 0;
                    E.mtp_more(drafts, mtpk, pos + 1);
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
            int pos = (int) toks.size(), rounds = 0, acc = 0;
            int cur = outt.back();
            tg = now_s();
            while ((int) outt.size() < gen) {
                const int g = (int) outt.size();
                const int T = std::min(wT, gen - g + 1);
                int win[TWMAX], nx[TWMAX];
                win[0] = cur;
                for (int i = 1; i < T; ++i) win[i] = mtpk > 0 ? drafts[i - 1] : g - 1 + i < (int) ref.size() ? ref[(size_t) (g - 1 + i)] : cur;
                E.run_window(win, pos, T, nx);
                int a = 0;
                while (a < T - 1 && nx[a] == win[a + 1]) ++a;
                E.window_keep(a, T);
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
                    drafts[0] = E.run_mtp(et, pos, a + 1, h, N);
                    E.mtp_last = a;
                    E.mtp_more(drafts, mtpk, pos + a + 1);
                }
                pos += a + 1, ++rounds, acc += a;
                for (int i = 0; i <= a && (int) outt.size() < gen; ++i) outt.push_back(nx[i]);
                cur = nx[a];
            }
            std::fprintf(stderr, "m5n: windows of %d: %d rounds, %d drafts accepted (%.2f tokens a round)\n", wT, rounds, acc,
                         (double) (acc + rounds) / std::max(1, rounds));
        }
        const size_t hh = M.cards[0].lru.hits - h0, mm = M.cards[0].lru.misses - m0;
        if (gen > 0)
            std::fprintf(stderr, "m5n: %d tokens written in %.2f s = %.2f tok/s; experts: %zu hits, %zu misses (%.1f %%)\n", gen, now_s() - tg,
                         gen / (now_s() - tg), hh, mm, 100.0 * hh / std::max<size_t>(1, hh + mm));
        if (flog) std::fclose(flog);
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
    return 0;
}
