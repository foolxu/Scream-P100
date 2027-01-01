// q4e: our own engine for Qwen4-35B-A3B on two Tesla P100 16 GB (4 Dec 2026). Phase 1: correctness.
//
// Every layer runs on both cards at once, each with half of it:
//   - GDN: value heads {8c..8c+7, 16+8c..16+8c+7} and key heads 8c..8c+7;
//   - attention: query heads 8c..8c+7 and KV head c;
//   - MoE: rows 256c..256c+255 of every expert's gate and up, the same columns of its down; the shared expert likewise;
//   - the output head: vocabulary rows by halves.
// The token mixer's output projection and the MoE's down give each card a partial sum; the two are added on the host
// (card 0's + card 1's, the same bits on both) and sent back. The hyper-connection mixers, the router and PLE run on
// both cards on the full residual, so the two cards' residuals stay the same bits.
//
//   q4e --model FIRST_SHARD.gguf --prompts TOKENS.json --dump PREFIX [--greedy N]
// TOKENS.json: [[ids of prompt 0], [ids of prompt 1], ...]; writes PREFIX.<n> (the first answer token's logits, f32, the whole
// vocabulary) and, with --greedy, PREFIX.<n>.tok (N greedy tokens).
#include <cuda_fp16.h>
#include "q4e_sm52.cuh"   // __hfma2 on Maxwell (sm_52 builds only)
#include <cuda_runtime.h>

// Kepler port (CUDA 11.8): the 3-argument cudaGraphInstantiate(exec, graph, flags) arrived in
// CUDA 12; 11.8 exposes the same flags argument through cudaGraphInstantiateWithFlags (11.4+).
// Map the newer spelling onto it so the graph call sites below compile unchanged on both toolkits.
#if CUDART_VERSION < 12000
#define cudaGraphInstantiate(e, g, f) cudaGraphInstantiateWithFlags(e, g, f)
#endif

#ifdef _WIN32
#include "win_compat.hpp"   // Windows: mmap/munmap/mbind/open/fstat shims + exe_path (see docs/WINDOWS.md)
#else
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>
#include "win_compat.hpp"   // POSIX: only the portable exe_path helper
#endif

// the build's SM (build.sh: -DQ4E_ARCH=61 for Quadro P5000, 60 otherwise). The prompt path's tiles are f32 from sm_61:
// GP104's FP16 arithmetic runs at 1/64 of its FP32 rate, so the P100's f16 k_gemm is the wrong tool there.
#ifndef Q4E_ARCH
#define Q4E_ARCH 60
#endif
// a comparison build for the P5000 (-DQ4E_F16=1 on sm_61): the P100's f16 prompt kernels and tiles, slow on GP104 but bit for
// bit the P100 release's (the reference the f32 path is held to at rounding level). The shipped build leaves it 0.
#ifndef Q4E_F16
#define Q4E_F16 0
#endif
// 1 in the Quadro P5000 build only (engine-q4e/build.sh --p5000): new P5000-specific code is guarded by this, not by Q4E_ARCH
#ifndef Q4E_P5000
#define Q4E_P5000 0
#endif
// 1 on sm_61 unless the comparison build asks for the P100's f16 path: the prompt products and tiles follow it. Titan Xp has
// its own f32 prompt path (Q4E_TITAN, build.sh ARCH=sm_61): the two are never on together.
#ifndef Q4E_F32
#if defined(Q4E_TITAN)
#define Q4E_F32 0
#else
#define Q4E_F32 (Q4E_ARCH >= 61 && !Q4E_F16)
#endif
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf_min.hpp"
#include "q4e_fast.cuh"
#include "q4e_kern.cuh"
#include "q4e_win.cuh"
#include "q4e_turbo.cuh"
#include "q4e_moe_t.cuh"     // the experts, a block an SM (Q4E_ON=moet)
#include "q4e_gdnstate.cuh"
#include "q4e_chain.cuh"   // a window in fewer launches (Q4E_ON=joint,kdense,khead,kple)
#include "q4e_draft.cuh"     // the draft layer's head (Q4E_ON=dhead)
#include "q4e_park.hpp"      // the parked conversations' memory in pieces
#include "q4e_couple.cuh"    // both heads with the reply's noise (Q4E_ON=couple)
#include "q4e_attn1.cuh"     // a short context's attention in one launch (Q4E_ON=att1)
#include "q4e_long.hpp"      // a long context's attention in three launches (Q4E_ON=lqsa)
#include "q4e_head.hpp"      // the output heads in two steps (Q4E_ON=qhead)
#include "q4e_leap.hpp"      // two steps in a launch, the second one's weights in registers before its input is ready (Q4E_ON=leap)
#include "q4e_exchange.cuh"
#include "q4e_mixer1.cuh"   // a mixer in one launch (Q4E_ON=hcm)
#include "q4e_g3fit.hpp"
#include "q4e_top.cuh"
#include "q4e_serve.hpp"
#include "q4e_d2.hpp"
#include "q4e_vit.hpp"       // the picture encoder (Q4E_VIT, the command VIS)
#include "q4e_draft_rate.hpp"
#include "q4e_second.hpp"   // card 1's launches from a thread of their own (Q4E_ON=twohost)

namespace q4e {

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(e_) + " at " #x); \
    } while (0)

constexpr int NL = 40, NEXP = 256, TOPK = 8, FF = 512, FFH = FF / 2, NVH = 32, NKH = 16, HS = 128, NQH = 16, HD = 256;
constexpr int VOCAB = 248320;
constexpr float EPS = 1e-6f, ROPE_BASE = 1e7f;
#ifndef Q4E_MAXPOS
#define Q4E_MAXPOS 32768
#endif
// positions a conversation, set before an Engine is made (Q4E_CTX, serve --max-context; a multiple of 256, default Q4E_MAXPOS). K/V is
// f16 (5 Dec: 11 attention layers x 1 KB a position a card, 0.37 GB at 32768; was f32), QSA's pooled keys f16 (their values were f16
// already), the raw keys in mapped host memory; QSA from 2051 on
inline int MAXPOS = Q4E_MAXPOS;
inline int ctx_round(long n) { return (int) std::max(4096L, (n + 255) / 256 * 256); }
// conversation slots the K/V's allocation leaves room for (serve --batch, set before an Engine is made): KV_SLOTS - 1 extra slots,
// extra slot s of slot_ctx_of(KV_SLOT_CTXS, s) positions (their K/V, pooled keys and recurrent states on the cards)
inline int KV_SLOTS = 1;
inline std::vector<int> KV_SLOT_CTXS{16384};
// extra slot s's positions (s >= 1) from a list of sizes, one a slot from slot 1 on (the last for every slot past the list)
inline int slot_ctx_of(const std::vector<int>& v, int s) {
    if (v.empty()) return 16384;
    return v[(size_t) std::min(std::max(s, 1), (int) v.size()) - 1];
}
// Q4E_SLOT_CTX (10 Dec): one size for every extra slot ("8192"), or a size a slot from slot 1 on ("40960,8192"; the last one
// for the slots past the list), so one extra slot can hold a long conversation (an agent's) beside short ones. Each a multiple
// of 256, at least 4096
inline std::vector<int> slot_ctx_env(int def) {
    std::vector<int> v;
    if (const char* e = std::getenv("Q4E_SLOT_CTX")) {
        const char* p = e;
        while (*p) {
            char* end = nullptr;
            const long n = std::strtol(p, &end, 10);
            if (end == p) throw std::runtime_error(std::string("q4e: Q4E_SLOT_CTX: sizes separated by commas, not ") + e);
            v.push_back((int) std::max(4096L, n / 256 * 256));
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    }
    if (v.empty()) v.push_back(def);
    return v;
}
// pictures (serve --vision, set before an Engine is made): slot 0's rotary table on each card, MAXPOS + 1 x 3 ints (9.4 MB at 768k)
inline bool VISION = false;
// the dense attention kernels without QSA (k_attn_dec2 without graphs, k_w_attn with Q4E_OFF=attn3) keep scores for this many positions
constexpr int DENSE_MAX = 32768;

// ------------------------------------------------------------------ host side: slicing GGUF tensors
struct Mat {
    uint8_t* d = nullptr;
    size_t rb = 0;   // bytes a row
    int ncols = 0, nrows = 0, type = -1;
    int8_t* q8 = nullptr;    // Q8_0 repacked: the values (nrows x ncols)
    __half* q8d = nullptr;   // and the scales (nrows x ncols / 32)
};

size_t row_bytes(int type, int64_t ncols) {
    const GTypeInfo ti = gtype_info((uint32_t) type);
    return (size_t) (ncols / ti.block) * ti.bytes;
}

// rows [r0, r0 + n) for each range, of expert e (or the whole 2-D tensor)
std::vector<uint8_t> take_rows(const GTensor& t, const std::vector<std::pair<int, int>>& ranges, int e = 0) {
    const size_t rb = t.row_bytes();
    const uint8_t* base = t.data + (size_t) e * t.ne[1] * rb;
    std::vector<uint8_t> out;
    for (auto [r0, n] : ranges) {
        if (r0 + n > t.ne[1]) throw std::runtime_error("take_rows: " + t.name + " has " + std::to_string(t.ne[1]) + " rows");
        out.insert(out.end(), base + (size_t) r0 * rb, base + (size_t) (r0 + n) * rb);
    }
    return out;
}
// columns of every row: the column ranges (whole blocks) one after another
std::vector<uint8_t> take_cols(const GTensor& t, const std::vector<std::pair<int, int>>& ranges0, int e = 0) {
    // adjacent ranges merged (ggml-org's Q4_K ssm_out: 128-column heads, in groups of 8 = whole blocks)
    std::vector<std::pair<int, int>> ranges;
    for (auto [c0, n] : ranges0)
        if (!ranges.empty() && ranges.back().first + ranges.back().second == c0) ranges.back().second += n;
        else ranges.push_back({c0, n});
    const size_t rb = t.row_bytes();
    const GTypeInfo ti = gtype_info(t.type);
    const uint8_t* base = t.data + (size_t) e * t.ne[1] * rb;
    std::vector<uint8_t> out;
    for (int64_t r = 0; r < t.ne[1]; ++r)
        for (auto [c0, n] : ranges) {
            if (c0 % ti.block || n % ti.block) throw std::runtime_error("take_cols: " + t.name + ": not whole blocks");
            const uint8_t* p = base + (size_t) r * rb + (size_t) (c0 / ti.block) * ti.bytes;
            out.insert(out.end(), p, p + (size_t) (n / ti.block) * ti.bytes);
        }
    return out;
}

uint8_t* upload(const void* p, size_t n) {
    uint8_t* d;
    CK(cudaMalloc(&d, n ? n : 1));
    if (n) CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
    return d;
}
float* upload_f(const std::vector<float>& v) { return (float*) upload(v.data(), v.size() * 4); }
void deq_k_row(int type, const uint8_t* row, int n, float* y);   // below
std::vector<float> f32_of(const GTensor& t) {
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2];
    std::vector<float> v(n);
    if (t.type == G_F32) {
        std::memcpy(v.data(), t.data, n * 4);
    } else if (t.type == G_F16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, t.data + 2 * i, 2);
            __half_raw r;
            r.x = h;
            v[i] = __half2float(__half(r));
        }
    } else if (t.type == G_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, t.data + 2 * i, 2);
            const uint32_t u = (uint32_t) h << 16;
            std::memcpy(&v[i], &u, 4);
        }
    } else if (t.type == G_Q4_K || t.type == G_Q5_K || t.type == G_Q6_K) {   // ggml-org's GGUF
        const int64_t nr = n / t.ne[0];
        for (int64_t r = 0; r < nr; ++r) deq_k_row((int) t.type, t.data + r * t.row_bytes(), (int) t.ne[0], v.data() + r * t.ne[0]);
    } else if (t.type == G_Q8_0) {
        for (int64_t b = 0; b < n / 32; ++b) {
            uint16_t h;
            std::memcpy(&h, t.data + 34 * b, 2);
            __half_raw r;
            r.x = h;
            const float d = __half2float(__half(r));
            for (int j = 0; j < 32; ++j) v[32 * b + j] = d * (float) (int8_t) t.data[34 * b + 2 + j];
        }
    } else {
        throw std::runtime_error("f32_of: " + t.name + " is type " + std::to_string(t.type));
    }
    return v;
}
// Q6_K superblocks of 210 bytes -> 224 (16-byte aligned loads, q4e_fast.cuh)
std::vector<uint8_t> pad_q6k(const std::vector<uint8_t>& b) {
    const size_t n = b.size() / 210;
    std::vector<uint8_t> o(n * Q6K_SB, 0);
    for (size_t i = 0; i < n; ++i) std::memcpy(o.data() + i * Q6K_SB, b.data() + i * 210, 210);
    return o;
}
// Q6_KX (12 Dec, q4e_fast.cuh): the experts' Q6_K without the pad. Rows of nsb superblocks: each superblock's first 208 bytes, then
// the row's nsb d (gate|up); q6x_down: experts of `rows` rows of one superblock, each expert's rows' 208 bytes then their d
std::vector<uint8_t> q6x_rows(const std::vector<uint8_t>& b, int nsb) {
    const size_t rb = (size_t) nsb * 210, n = b.size() / rb;
    std::vector<uint8_t> o(b.size());
    for (size_t r = 0; r < n; ++r)
        for (int s = 0; s < nsb; ++s) {
            const uint8_t* src = b.data() + r * rb + (size_t) s * 210;
            uint8_t* row = o.data() + r * rb;
            std::memcpy(row + (size_t) Q6X_SB * s, src, Q6X_SB);
            std::memcpy(row + (size_t) Q6X_SB * nsb + 2 * s, src + Q6X_SB, 2);
        }
    return o;
}
std::vector<uint8_t> q6x_down(const std::vector<uint8_t>& b, int rows) {
    const size_t eb = (size_t) rows * 210, ne = b.size() / eb;
    std::vector<uint8_t> o(b.size());
    for (size_t e = 0; e < ne; ++e)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* src = b.data() + e * eb + (size_t) r * 210;
            uint8_t* ex = o.data() + e * eb;
            std::memcpy(ex + (size_t) Q6X_SB * r, src, Q6X_SB);
            std::memcpy(ex + (size_t) Q6X_SB * rows + 2 * r, src + Q6X_SB, 2);
        }
    return o;
}
// Q4E_OFF=q6x: the experts' Q6_K padded to 224 as before
inline bool q6x_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_OFF"); return !(e && ("," + std::string(e) + ",").find(",q6x,") != std::string::npos); }();
    return v;
}

float h2f_host(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
void kq_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) sc = q[j] & 63, m = q[j + 4] & 63;
    else sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}
// one row of a K-quant (Q4_K, Q5_K, Q6_K as in the file) to floats
void deq_k_row(int type, const uint8_t* row, int n, float* y) {
    for (int sb = 0; sb < n / 256; ++sb, y += 256) {
        if (type == T_Q4_K || type == T_Q5_K) {
            const uint8_t* b = row + sb * (type == T_Q4_K ? 144 : 176);
            const float d = h2f_host(b), dm = h2f_host(b + 2);
            const uint8_t* qh = b + 16;
            const uint8_t* qs = b + (type == T_Q4_K ? 16 : 48);
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1;
                kq_scale_min(2 * j, b + 4, sc0, m0);
                kq_scale_min(2 * j + 1, b + 4, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    int lo = qs[32 * j + l] & 0xF, hi = qs[32 * j + l] >> 4;
                    if (type == T_Q5_K) lo |= ((qh[l] >> (2 * j)) & 1) << 4, hi |= ((qh[l] >> (2 * j + 1)) & 1) << 4;
                    y[64 * j + l] = d * sc0 * lo - dm * m0;
                    y[64 * j + 32 + l] = d * sc1 * hi - dm * m1;
                }
            }
        } else if (type == T_Q6_K) {
            const uint8_t* b = row + sb * 210;
            const float d = h2f_host(b + 208);
            for (int n2 = 0; n2 < 2; ++n2) {
                const uint8_t* ql = b + 64 * n2;
                const uint8_t* qh = b + 128 + 32 * n2;
                const int8_t* sc = (const int8_t*) (b + 192 + 8 * n2);
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    y[128 * n2 + l] = d * sc[is] * (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    y[128 * n2 + 32 + l] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    y[128 * n2 + 64 + l] = d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    y[128 * n2 + 96 + l] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            }
        } else {
            throw std::runtime_error("deq_k_row: type " + std::to_string(type));
        }
    }
}
// rows of a K-quant matrix (ncols a row) as Q8_0 rows: amax / 127 a block of 32, round to nearest (the drafter's layer only)
std::vector<uint8_t> k_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols) {
    const size_t rb = row_bytes(type, ncols), nr = bytes.size() / rb;
    std::vector<uint8_t> o(nr * (ncols / 32) * 34);
    std::vector<float> y(ncols);
    for (size_t r = 0; r < nr; ++r) {
        deq_k_row(type, bytes.data() + r * rb, ncols, y.data());
        for (int b = 0; b < ncols / 32; ++b) {
            float amax = 0.f;
            for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(y[32 * b + l]));
            const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            uint8_t* blk = o.data() + (r * (ncols / 32) + b) * 34;
            const __half hd = __float2half(dd);
            std::memcpy(blk, &hd, 2);
            for (int l = 0; l < 32; ++l) blk[2 + l] = (uint8_t) (int8_t) std::lround(y[32 * b + l] * id);
        }
    }
    return o;
}
bool g_dense_q8 = false;   // while the MTP layer loads: its K-quant dense matrices become Q8_0 (q4e's window kernels are Q8_0)

// ggml-org's GGUF: dense matrices in BF16 or K-quants, which the window kernels read as Q8_0 (Unsloth's are Q8_0, but for the
// MTP layer's K-quants: g_dense_q8 above, the same conversion)
std::vector<uint8_t> any_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols);
inline bool dense_as_q8(const std::string& n) {
    for (const char* x : {"ple_", "indexer", "_exps", "gate_inp", "token_embd"})
        if (n.find(x) != std::string::npos) return false;
    return n != "output.weight";
}
Mat mat(const GTensor& t, const std::vector<uint8_t>& bytes, int ncols) {
    if (g_dense_q8 && (t.type == G_Q4_K || t.type == G_Q5_K || t.type == G_Q6_K)) {
        GTensor q = t;
        q.type = G_Q8_0;
        return mat(q, k_to_q8((int) t.type, bytes, ncols), ncols);
    }
    if ((t.type == G_BF16 || t.type == G_Q4_K || t.type == G_Q5_K || t.type == G_Q6_K) && ncols % 32 == 0 && dense_as_q8(t.name)) {
        GTensor q = t;
        q.type = G_Q8_0;
        return mat(q, any_to_q8((int) t.type, bytes, ncols), ncols);
    }
    Mat m;
    m.type = (int) t.type;
    m.ncols = ncols;
    m.rb = row_bytes(m.type, ncols);
    m.nrows = (int) (bytes.size() / m.rb);
    if (m.type == T_Q6_K) {
        const std::vector<uint8_t> pb = pad_q6k(bytes);
        m.rb = (size_t) (ncols / 256) * Q6K_SB;
        m.d = upload(pb.data(), pb.size());
        return m;
    }
    if (m.type == T_Q8_0) {   // values and scales apart (k_mv_q8)
        const size_t nb = bytes.size() / 34;
        std::vector<int8_t> q(nb * 32);
        std::vector<__half> d(nb);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(&d[b], bytes.data() + 34 * b, 2);
            std::memcpy(&q[32 * b], bytes.data() + 34 * b + 2, 32);
        }
        m.q8 = (int8_t*) upload(q.data(), q.size());
        m.q8d = (__half*) upload(d.data(), d.size() * 2);
        pf::g3_add(m.q8, pf::g3_max_q8(d.data(), nb), pf::G3_LIM_Q8);
        return m;
    }
    m.d = upload(bytes.data(), bytes.size());
    return m;
}
Mat mat_all(const GTensor& t) { return mat(t, take_rows(t, {{0, (int) t.ne[1]}}), (int) t.ne[0]); }

// host dequantization of one IQ4_NL row (token embeddings, PLE rows)
void iq4nl_row(const uint8_t* row, int n, float* y) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 18 * b;
        uint16_t hb;
        std::memcpy(&hb, p, 2);
        __half_raw r;
        r.x = hb;
        const float d = __half2float(__half(r));
        for (int l = 0; l < 16; ++l) {
            y[32 * b + l] = d * kv[p[2 + l] & 0xF];
            y[32 * b + l + 16] = d * kv[p[2 + l] >> 4];
        }
    }
}

// ------------------------------------------------------------------ ggml-org's GGUF (Dec 8, 2026)
// table rows in Q5_0 (ggml-org's PLE) and Q4_K (ggml-org's token_embd), besides IQ4_NL (Unsloth)
void q5_0_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 22 * b;
        const float d = h2f_host(p);
        uint32_t qh;
        std::memcpy(&qh, p + 2, 4);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = ((qs[j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16;
            const int x1 = ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
            y[32 * b + j] = d * x0;
            y[32 * b + j + 16] = d * x1;
        }
    }
}
// Unsloth's UD-Q5_K_XL: the PLE table in Q5_1 (x * d + m, as ggml's dequantize_row_q5_1), the token table in Q6_K
void q5_1_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 24 * b;
        const float d = h2f_host(p), m = h2f_host(p + 2);
        uint32_t qh;
        std::memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10);
            const int x1 = (qs[j] >> 4) | ((qh >> (j + 12)) & 0x10);
            y[32 * b + j] = x0 * d + m;
            y[32 * b + j + 16] = x1 * d + m;
        }
    }
}
void q8_0_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const float d = h2f_host(row + 34 * b);
        for (int l = 0; l < 32; ++l) y[32 * b + l] = d * (float) (int8_t) row[34 * b + 2 + l];
    }
}
void table_row(int type, const uint8_t* row, int n, float* y) {
    if (type == T_IQ4_NL) iq4nl_row(row, n, y);
    else if (type == (int) G_Q5_0) q5_0_row(row, n, y);
    else if (type == (int) G_Q5_1) q5_1_row(row, n, y);
    else if (type == T_Q8_0) q8_0_row(row, n, y);
    else deq_k_row(type, row, n, y);
}
// one row of any type in the file (BF16, F32, Q8_0, K-quants) as floats
void row_f32(int st, const uint8_t* row, int ncols, float* f) {
    if (st == T_BF16) {
        for (int i = 0; i < ncols; ++i) {
            const uint32_t u = (uint32_t) (row[2 * i] | (row[2 * i + 1] << 8)) << 16;
            std::memcpy(&f[i], &u, 4);
        }
    } else if (st == T_F32) {
        std::memcpy(f, row, (size_t) ncols * 4);
    } else if (st == T_Q8_0) {
        for (int b = 0; b < ncols / 32; ++b) {
            const float d = h2f_host(row + 34 * b);
            for (int j = 0; j < 32; ++j) f[32 * b + j] = d * (float) (int8_t) row[34 * b + 2 + j];
        }
    } else {
        deq_k_row(st, row, ncols, f);
    }
}
// rows of any type -> Q8_0: K-quants with k_to_q8, BF16 and F32 the same way (amax / 127 per block of 32)
std::vector<uint8_t> any_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols) {
    if (type == T_Q8_0) return bytes;
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) return k_to_q8(type, bytes, ncols);
    const size_t rb = row_bytes(type, ncols), nr = bytes.size() / rb;
    std::vector<uint8_t> o(nr * (ncols / 32) * 34);
    std::vector<float> y(ncols);
    for (size_t r = 0; r < nr; ++r) {
        row_f32(type, bytes.data() + r * rb, ncols, y.data());
        for (int b = 0; b < ncols / 32; ++b) {
            float amax = 0.f;
            for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(y[32 * b + l]));
            const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            uint8_t* blk = o.data() + (r * (ncols / 32) + b) * 34;
            const __half hd = __float2half(dd);
            std::memcpy(blk, &hd, 2);
            for (int l = 0; l < 32; ++l) blk[2 + l] = (uint8_t) (int8_t) std::lround(y[32 * b + l] * id);
        }
    }
    return o;
}
#ifdef Q4E_TITAN
// ------------------------------------------------------------------ Titan Xp: sm_61, 12 GB cards (Dec 8-9, 2026; ARCH=sm_61)
// draft windows of at most Q4E_SNAP_T tokens (GDN snapshots are written only there); with prompt lookup
// (Q4E_LOOKUP, drafts up to 15) back to TMAX
inline int titan_graph_t() {   // Q4E_GRAPH_T: graphs for windows up to this size
    static const int v = [] {
        const char* e = std::getenv("Q4E_GRAPH_T");
        return e ? std::max(1, std::min(TS, std::atoi(e))) : TS;
    }();
    return v;
}
inline int titan_moe_shape() {   // Q4E_PF32_MOE: the f32 expert tile shape
    static const int v = [] { const char* e = std::getenv("Q4E_PF32_MOE"); return e ? std::max(0, std::min(3, std::atoi(e))) : 0; }();
    return v;
}
inline bool titan_pf32() {   // Q4E_PF32: the prompt-path product in f32 (on by default; 0: the f16 one)
    static const bool v = [] { const char* e = std::getenv("Q4E_PF32"); return !(e && std::string(e) == "0"); }();
    return v;
}
inline int titan_snap_t() {
    static const int v = [] {
        const char* e = std::getenv("Q4E_SNAP_T");
        if (!e || std::getenv("Q4E_LOOKUP")) return TMAX;
        return std::max(2, std::min(TMAX, std::atoi(e)));
    }();
    return v;
}
// Q6_K -> Q5_K (rows of ncols values)
// Q5_K as llama.cpp's quantize_row_q5_K_ref (ggml-quants.c, MIT): each block of 32 gets its scale and minimum from
// make_qkx2_quants (a search over 16 scales, error weighted by av_x + |x|), then 6-bit scales and minimums
static inline int q5k_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}
static float q5k_make_qkx2(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min, uint8_t* Laux,
                           float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        const float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min), scale = 1 / iscale, best_error = 0;
    for (int i = 0; i < n; ++i) {
        const int l = q5k_nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t) std::max(0, std::min(nmax, l));
        const float diff = scale * L[i] + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = q5k_nearest_int(iscale * (x[i] - min));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = (uint8_t) l;
            const float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D, this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                const float diff = this_scale * Laux[i] + this_min - x[i];
                cur_error += weights[i] * diff * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}
void q5k_quant_row(const float* x, int n, uint8_t* out) {
    for (int sb = 0; sb < n / 256; ++sb, x += 256, out += 176) {
        uint8_t L[256], Laux[32];
        float mins[8], scales[8], weights[32], max_scale = 0, max_min = 0;
        for (int j = 0; j < 8; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            const float av_x = std::sqrt(sum_x2 / 32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = q5k_make_qkx2(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15);
            max_scale = std::max(max_scale, scales[j]);
            max_min = std::max(max_min, mins[j]);
        }
        std::memset(out, 0, 176);
        uint8_t* s = out + 4;
        const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f, inv_min = max_min > 0 ? 63.f / max_min : 0.f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t ls = (uint8_t) std::min(63, q5k_nearest_int(inv_scale * scales[j]));
            const uint8_t lm = (uint8_t) std::min(63, q5k_nearest_int(inv_min * mins[j]));
            if (j < 4) {
                s[j] = ls;
                s[j + 4] = lm;
            } else {
                s[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                s[j - 4] |= (ls >> 4) << 6;
                s[j] |= (lm >> 4) << 6;
            }
        }
        const __half hd = __float2half(max_scale / 63.f), hm = __float2half(max_min / 63.f);
        std::memcpy(out, &hd, 2);
        std::memcpy(out + 2, &hm, 2);
        const float d0 = __half2float(hd), dm0 = __half2float(hm);
        for (int j = 0; j < 8; ++j) {
            int sc, m;
            kq_scale_min(j, s, sc, m);
            const float d = d0 * sc;
            if (!d) continue;
            const float dm = dm0 * m;
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = (uint8_t) std::max(0, std::min(31, q5k_nearest_int((x[32 * j + ii] + dm) / d)));
        }
        uint8_t *qh = out + 16, *ql = out + 48;
        uint8_t m1 = 1, m2 = 2;
        for (int nn = 0; nn < 256; nn += 64) {
            for (int j = 0; j < 32; ++j) {
                int l1 = L[nn + j], l2 = L[nn + j + 32];
                if (l1 > 15) l1 -= 16, qh[j] |= m1;
                if (l2 > 15) l2 -= 16, qh[j] |= m2;
                ql[j] = (uint8_t) (l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
            ql += 32;
        }
    }
}
std::vector<uint8_t> q6k_to_q5k(const std::vector<uint8_t>& src, int ncols, float* err) {
    const size_t nr = src.size() / row_bytes(T_Q6_K, ncols), sb = row_bytes(T_Q6_K, ncols), rb = row_bytes(T_Q5_K, ncols);
    std::vector<uint8_t> out(nr * rb);
    std::vector<float> es(8, 0.f), ms(8, 0.f);
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&, t] {
            std::vector<float> f(ncols), g(ncols);
            for (size_t r = t; r < nr; r += 8) {
                deq_k_row(T_Q6_K, src.data() + r * sb, ncols, f.data());
                q5k_quant_row(f.data(), ncols, out.data() + r * rb);
                if (err) {
                    deq_k_row(T_Q5_K, out.data() + r * rb, ncols, g.data());
                    for (int i = 0; i < ncols; ++i) es[t] = std::max(es[t], std::fabs(g[i] - f[i])), ms[t] = std::max(ms[t], std::fabs(f[i]));
                }
            }
        });
    for (auto& x : th) x.join();
    if (err) *err = *std::max_element(es.begin(), es.end()) / std::max(*std::max_element(ms.begin(), ms.end()), 1e-20f);
    return out;
}
#endif  // Q4E_TITAN

// ------------------------------------------------------------------ the model on one card
struct Layer {
    bool attn = false;
    float *hca_norm = nullptr, *hcf_norm = nullptr;
    Mat hca_di, hca_up, hcf_di, hcf_up;
    // GDN (qkvzba: the q | k | v | z rows and then the beta | alpha rows, one matrix)
    Mat qkvz, ba, ssm_out, qkvzba;
    float *conv_w = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float *conv_st = nullptr, *S = nullptr;
    float *snapS = nullptr, *snapC = nullptr, *snapP = nullptr;   // the recurrent states after each token of a draft window but its last
    // attention (wqkv: [q | gate] of the 8 heads, k, v in one matrix)
    Mat wq, wk, wv, wo, wqkv;
    float *q_norm = nullptr, *k_norm = nullptr;
    __half *Kc = nullptr, *Vc = nullptr;   // Engine::alloc_kv: every position, or a cache of blocks (kt: host memory, the slots)
    KvTier kt;
    // QSA's indexer: q 512 and k 128 rows (BF16 as F32), its norms; the raw keys a position (mapped host memory) and the pooled keys
    // a block
    Mat idx_q, idx_k;
    Mat idx_qk;   // I1 (7 Dec): BF16 weights kept as one matrix, q's 512 rows then k's 128 (idx_q and idx_k are views of it; F32 if not BF16)
    float *idx_qn = nullptr, *idx_kn = nullptr;
    __half *Kraw = nullptr, *Kpool = nullptr;
    // PLE
    bool ple = false;
    Mat ple_key, ple_value, ple_key_f, ple_value_f;   // _f: F32 copies, only of weights that are not BF16 (I1)
    float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr, *ple_hist = nullptr;
    // MoE
    Mat router, sh_gate_inp, sh_gate, sh_up, sh_down, sh_gu;   // sh_gu: gate rows then up rows (the window's one matmul)
    uint16_t* router_bf = nullptr;   // Q4E_ON=rbf: the router's rows as BF16, when every F32 of them is one (else nullptr)
    uint8_t *gate_e = nullptr, *up_e = nullptr, *down_e = nullptr;
    size_t gu_rb = 0, gu_eb = 0, d_rb = 0, d_eb = 0;
    int gu_type = -1, d_type = -1;
};

struct Card {
    int dev = 0, c = 0;
    cudaStream_t st{};
    cudaStream_t st2{};             // the window graphs' second branch (the shared expert's gate|up beside the routed experts)
    cudaEvent_t evf{}, evj{};
    cudaEvent_t evf2{}, evj2{};     // the L2 prefetches on the second stream (Engine::l2_side)
    cudaEvent_t evf3{}, evj3{};     // QSA's indexer on the second stream, beside the attention's projections
    cudaStream_t st3{};             // two tiers: k_kv_claim beside the attention's projections (6 Dec)
    cudaEvent_t evf4{}, evj4{};
    cudaEvent_t evj5{};             // Q4E_ON=idxpar: the indexer's keys on the third stream, beside its q on the second
    cudaEvent_t evg{}, evh{};       // Q4E_ON=fork0, forkp: the empty launch beside a graph (Engine::beside)
    int* kv_idn = nullptr;         // two tiers: KvTier::idn, the card's layers' one
    std::vector<Layer> L;
    float *head_norm = nullptr;
    Mat head_down, head_up, out;
    // activations
    float *res, *xn, *li, *lo, *gate, *mixed, *part, *full, *emb, *ple_emb, *rs, *sqp;
    float *qkvz_y, *ba_y, *conv_y, *gdn_o;
    float *qf, *kv, *att, *att_sc;
    float *rlog, *wsel, *moe_h, *sh_a, *sh_b, *sh_h, *sh_y, *sh_g;
    int* sel;
    float *ple_k, *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gn;
    float* logits;
    // the token's inputs and the exchange
    int* d_pos = nullptr;          // this token's position
    int* rtab = nullptr;           // slot 0's rotary table with an image (q4e_win.cuh RotTab; --vision: MAXPOS + 1 x 3 ints)
    unsigned* cnt = nullptr;       // this card's exchange count
    float* am = nullptr;           // its half's argmax: value, index (as float bits)
    float* x_slot = nullptr;       // where its partials go (host: mapped; p2p: in the other card)
    volatile unsigned* x_flag = nullptr;
    float* r_slot = nullptr;       // where the other card's land, as this card reads them
    volatile unsigned* r_flag = nullptr;
    unsigned long long *x_slot8 = nullptr, *r_slot8 = nullptr;   // the 8-byte words' slots (mapped host memory)
    // q4e_exchange.cuh (27 Dec): the other card's inbox and this card's [XR][TMAX][N] (on a 64 KiB page's start), this card's own rows [TMAX][N], the router's
    // logits [TMAX][NEXP]: XNIL wherever nothing is on its way. xi: the exchanges launched since the window's (the MTP layer's) start; xdone: the launch that
    // made the rows has done their exchange and combine
    unsigned *x_nil = nullptr, *r_nil = nullptr, *o_nil = nullptr, *l_nil = nullptr;
    mutable int xi = 0;
    mutable bool xdone = false;
    long long* xt = nullptr;        // Q4E_XT=1: k_w_xchg8's cycle stamps a exchange (put, the wait, the kernel)
    float* x_fw = nullptr;          // k_w_joint: where this card's words go (XR slots of TMAX x N in the other card's memory; null without P2P)
    unsigned* r_fw = nullptr;       // where the other card's land; XNONE until then
    unsigned* d_jb = nullptr;       // k_w_joint's counters
    unsigned* d_gb = nullptr;       // k_w_gdn_out's
    // Q4E_ON=leapflow (q4e_flow.cuh): li's parts and the norms, all XNONE between launches; the recurrence's result in two buffers, a launch uses one and clears the other, and its launches
    unsigned *f_lip = nullptr, *f_rsm = nullptr, *g_gf = nullptr, *g_gr = nullptr;
    float* g_or = nullptr;   // k_w_rec's o (two buffers of its copies, all XNONE at first) and its launch counters
    unsigned* f_mix5 = nullptr;   // Q4E_ON=mix5 (q4e_mix5.cuh, with leap): its words
    float* f_none = nullptr;      // zeros: "the partial sums" of a mixer without an exchange in front (Q4E_ON=solo)
    float *g_ox = nullptr, *m_hx = nullptr;   // m_hx, m_mf: the same for the experts' gate | up
    unsigned* m_mf = nullptr;
    float* m_hz = nullptr;   // Q4E_ON=moez (q4e_moe_z.cuh, with leapmoe): the same, its own
    unsigned* m_mz = nullptr;
    float* d_dtab = nullptr;        // k_d_head: its blocks' results [TMAX][DH_BLOCKS][4], behind them its count
    unsigned *d_hmc = nullptr, *d_mcnt = nullptr;   // k_hcM's meeting (0 before and after a launch); the row tickets of k_moe_gu_t / k_moe_down_t (32 words, never reset)
    unsigned long long* d_hbest = nullptr;   // k_w_head: a token's best so far, and the blocks that are done
    unsigned* d_hdone = nullptr;
    HeadCopy hq, hdq;               // Q4E_ON=qhead: the output matrix in 4 bits, the draft list's rows in 2; each launch's own words; the last window's x, for the logits (need_logits)
    unsigned *hq_w = nullptr, *hdq_w = nullptr, *hq_o = nullptr, *hdq_o = nullptr;   // (.. _o: the other card's)
    float* w_hx = nullptr;
    bool hout[TS + 1] = {};         // windows of T: the head is not in the graph, main_head launches it
    NoiseKey *d_nk = nullptr, *h_nk = nullptr;   // the reply's noise (Q4E_ON=couple; temp 0: none)
    int* d_dids = nullptr;          // dids on the card
    cudaGraphExec_t gexec = nullptr;
    // the window (up to TMAX tokens): d_T its size; buffers [t][...]
    int* d_T = nullptr;
    unsigned* d_rcnt = nullptr;     // k_router's count of finished blocks
    float* ck = nullptr;            // a copy of the recurrent states (Engine::save_ckpt)
    unsigned* d_gcnt = nullptr;     // k_w_getc's
    int* d_snap = nullptr;          // 1: the window keeps snapshots of the recurrent states (a draft window)
    int* h_snap = nullptr;
    SnapCopy* d_ctab = nullptr;     // k_commit's table: every GDN layer's S and conv state, PLE's history
    int n_ctab = 0;
    SnapCopy *d_gtab = nullptr, *d_gtab1 = nullptr, *d_ctabl = nullptr;   // the same with the recurrence's log: k_gdn_replay's entries (S), k_commit's (the others)
    int n_gtab = 0, n_ctabl = 0;
    unsigned long long* g_xw = nullptr;   // k_w_gdn_s's exchange words and its blocks' counts (nullptr: the card has too few SMs for it)
    unsigned* g_xn = nullptr;
    cudaGraphExec_t wexec = nullptr, wexec_t[TS + 1] = {};   // T <= TMAX; exactly T (1..TS)
    cudaGraphExec_t wexecL = nullptr, wexecL_t[TS + 1] = {};   // the same with QSA's selection (windows that reach QSA_LONG)
    bool rec_w[2][TS + 1] = {};                                 // [QSA's selection][T]: windows that move the state to the other buffer (k_w_rec)
    // conversation slots (Q4E_SLOTS > 1, the windows of several conversations): a slot's state a layer (nullptr where the layer
    // has none); slot 0 is the Layer fields, the others their own (K/V for Q4E_SLOT_CTX positions). A multi window has rows of
    // slot after slot, its layout in d_mt (the MTP layer's, positions one on: d_mtm); its kernels find each row's slot's state in
    // d_sp. mtex / mtmex: the graphs of multi windows of T rows (any layout), the window's and the MTP layer's (the fold, a chain step)
    int nsl = 1;                      // slots
    bool slot_tiers = false;          // any slot's K/V in two tiers (the multi windows' claim/fill/copy)
    SPtr* d_sp = nullptr;             // [(NL + 1) x nsl]: each layer's slots' states, the MTP layer's last
    std::vector<SPtr> h_sp;           // d_sp's host copy
    std::vector<int*> srt;            // slot s >= 1's rotary table (--vision: its positions + 1 x 3 ints; slot 0's is rtab)
    MTab *d_mt = nullptr, *d_mtm = nullptr, *h_mt = nullptr, *h_mtm = nullptr;
    cudaGraphExec_t mtex[TS + 1] = {}, mtmex[TS + 1] = {};
    struct Slot {
        std::vector<__half*> Kc, Vc, Kraw, Kpool;
        std::vector<float*> S, conv, ple;
        std::vector<KvTier> kt;         // an extra slot's tier a layer (empty / bt null: slot 0's or card-resident)
        __half *mKc = nullptr, *mVc = nullptr, *mKraw = nullptr, *mKpool = nullptr;   // the MTP layer's
        KvTier mkt;                     // the MTP layer's tier
        int* idn = nullptr;             // an extra host-tiered slot's KvTier::idn, shared by its layers (one word a card)
        bool pool_host = false;          // its indexer's pooled keys in mapped host memory (host-tiered slots when the cards lack room)
        int ctx = 0;                    // its positions
        SnapCopy* ctab = nullptr;       // k_commit's table for its states (the snapshots' rows from its base in the window)
        int nctab = 0;
    };
    std::vector<Slot> slots;
    int *d_one = nullptr, *d_zero = nullptr;
    // the drafter: the GGUF's MTP layer (blk.40) on both cards as a layer, its input projection and head; the draft vocabulary's half
    Layer mtp;
    Mat eh, hh_down, hh_up, dout;   // eh: [e_norm ; h_norm_s] (4096) -> 2048 a stream; dout: the draft vocabulary's output rows (Q6_K)
    float *enorm = nullptr, *hnorm = nullptr, *hh_norm = nullptr;
    std::vector<int> dids;          // the draft vocabulary ids this card's dout rows stand for
    std::vector<int> dids0;         // its last rows' words as they were loaded (Q4E_DRAFT_DYN)
    int nd = 0;
    float *m_e, *m_h, *m_x, *m_out, *m_logits, *m_am;   // [t][N] embeddings, [t][D] h rows, [s][t][2N] the projection's input, [t][D] its residual out
    cudaGraphExec_t mexec = nullptr, mexec_t[TS + 1] = {};
    cudaGraphExec_t mexecL = nullptr, mexecL_t[TS + 1] = {};
    float* h_me = nullptr;
    float* h_mam = nullptr;
    // the fold (the MTP layer right after a verify window, on the card): the argmax rows' exchange slots (this card's, the other's:
    // XR x TMAX x 2 words), its count, each row's token, the token table through the mapping, the MTP layer's position
    unsigned long long *f_own = nullptr, *f_peer = nullptr;
    unsigned* f_cnt = nullptr;
    int* f_tok = nullptr;
    int* h_ftok = nullptr;
    const uint8_t* d_tokt = nullptr;
    int* h_pos1 = nullptr;
    int* h_zero = nullptr;
    int* d_iota = nullptr;   // 0, 1, .. HC TMAX: a kernel's token count where it differs from d_T (eh_proj over T x HC rows)
    int *j_exp = nullptr, *j_n = nullptr, *j_p = nullptr, *j_num = nullptr;   // k_moe_jobs' jobs (the big windows' gate|up)
    float* w_sx = nullptr;   // the window tokens' 32-value sums of mixed (k_w_sx, for k_w_moe_gue)
    float *w_emb, *w_ple, *w_res, *w_sqp, *w_xn, *w_li, *w_lip, *w_rs, *w_mixed, *w_part, *w_full;
    float* w_injp = nullptr;   // the inject of the mixer before (k_hcA<CB> -> k_hcB<CB>)
    float* w_lo = nullptr;     // silu(li), made by k_hcA's last block for k_hcB
    float* w_apart = nullptr;  // k_w_attn3's blocks' parts [t][block][head][m, l, 256]
    float2* w_rot = nullptr;   // Q4E_ON=att1: the window's rotations [t][32], the same in every layer
    SelBuf selb;               // QSA's selection over many blocks (k_sel_*)
    float *w_iqk = nullptr, *w_ik = nullptr, *w_iq = nullptr, *w_isc = nullptr;   // QSA: the indexer's q, k a token, q roped, the blocks' scores
    float* w_iqkk = nullptr;   // I1: the indexer's q | k a token [t][640] from one projection
    int *w_pl = nullptr, *w_pln = nullptr;                       // QSA: a token's positions, their count (0: dense)
    int* w_rl = nullptr;                                         // Q4E_ON=kvrows: the lists' rows as k_kv_fill resolved them
    unsigned* d_hcnt = nullptr;
    float *w_qkvz, *w_cy, *w_go, *w_qkv, *w_att, *w_sc;
    float *w_rlog, *w_wsel, *w_h, *w_shgu, *w_shh;
    int* w_sel;
    int* w_seldump = nullptr;   // Q4E_SELDUMP: every layer's picks of the last window (NL x TMAX x TOPK)
    float *w_pk, *w_pkn, *w_pqn, *w_pv, *w_pg, *w_pgn;
    float *w_logits, *w_am;
    float *h_wemb = nullptr, *h_wple = nullptr, *h_wam = nullptr;
    int* h_wT = nullptr;
    // page-locked host staging
    float *h_emb = nullptr, *h_pe = nullptr, *h_am = nullptr;
    int* h_pos = nullptr;
};

template <class F>
void dispatch(int type, F&& f) {
    switch (type) {
        case T_F32: f(std::integral_constant<int, T_F32>{}); break;
        case T_F16: f(std::integral_constant<int, T_F16>{}); break;
        case T_BF16: f(std::integral_constant<int, T_BF16>{}); break;
        case T_Q8_0: f(std::integral_constant<int, T_Q8_0>{}); break;
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_IQ4_NL: f(std::integral_constant<int, T_IQ4_NL>{}); break;
        default: throw std::runtime_error("q4e: no kernel for type " + std::to_string(type));
    }
}
// IQ3_S superblocks (110 bytes: d | qs[64] | qh[8] | signs[32] | scales[4]) into q4e's 112 (qs | signs | qh | scales | d | pad 2,
// q4e_iq.cuh): a quarter's bytes in aligned loads
std::vector<uint8_t> repack_iq3s(const std::vector<uint8_t>& in) {
    if (in.size() % 110) throw std::runtime_error("q4e: IQ3_S bytes not whole superblocks");
    const size_t n = in.size() / 110;
    std::vector<uint8_t> out(n * IQ3S_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + 110 * i;
        uint8_t* d = out.data() + IQ3S_SB * i;
        std::memcpy(d + IQ3S_QS, s + 2, 64);
        std::memcpy(d + IQ3S_SG, s + 74, 32);
        std::memcpy(d + IQ3S_QH, s + 66, 8);
        std::memcpy(d + IQ3S_SC, s + 106, 4);
        std::memcpy(d + IQ3S_D, s, 2);
    }
    return out;
}
// IQ3_XXS superblocks (98 bytes: d | qs[64] | 8 x (4 x 7-bit sign index, 4-bit scale)) as IQ3_S rows: signs expanded to bytes
// (ggml's ksigns_iq2xs), scale nibbles as IQ3_S's 1 + 2 sc, times 1/4 in the kernels (ggml's d (0.5 + sc) 0.5), qh 0, pad bit 0 = 1: the
// kernels read the grid rows 512 + qs (iq3xxs_grid, q4e_iq.cuh)
std::vector<uint8_t> repack_iq3xxs(const std::vector<uint8_t>& in) {
    if (in.size() % 98) throw std::runtime_error("q4e: IQ3_XXS bytes not whole superblocks");
    const size_t n = in.size() / 98;
    std::vector<uint8_t> out(n * IQ3S_SB, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* s = in.data() + 98 * i;
        uint8_t* d = out.data() + IQ3S_SB * i;
        std::memcpy(d + IQ3S_QS, s + 2, 64);
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t a;
            std::memcpy(&a, s + 66 + 4 * ib, 4);
            d[IQ3S_SC + (ib >> 1)] |= (uint8_t) ((a >> 28) << (4 * (ib & 1)));
            for (int l = 0; l < 4; ++l) {
                const uint32_t k = (a >> (7 * l)) & 127u;
                d[IQ3S_SG + 4 * ib + l] = (uint8_t) (k | ((__builtin_popcount(k) & 1) << 7));
            }
        }
        std::memcpy(d + IQ3S_D, s, 2);   // d as is: the kernels' f32 factor 1/4 for the pad's mark (d / 4 would be an f16 subnormal)
        d[IQ3S_D + 2] = 1;
    }
    return out;
}
// the gate/up experts' types: the K-quants, and IQ3_S / IQ4_XS (Unsloth's UD-Q3_K_XL, 12 Dec 2026)
template <class F>
void dispatch_exp(int type, F&& f) {
    switch (type) {
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_Q6_KX: f(std::integral_constant<int, T_Q6_KX>{}); break;
        case T_IQ3_S: f(std::integral_constant<int, T_IQ3_S>{}); break;
        case T_IQ4_XS: f(std::integral_constant<int, T_IQ4_XS>{}); break;
        default: throw std::runtime_error("q4e: no expert kernel for type " + std::to_string(type));
    }
}
// the down experts' types: dispatch's, and T_Q6_KX (the experts' Q6_K without the pad, 12 Dec)
template <class F>
void dispatch_dn(int type, F&& f) {
    if (type == T_Q6_KX) f(std::integral_constant<int, T_Q6_KX>{});
    else if (type == T_IQ3_S) f(std::integral_constant<int, T_IQ3_S>{});   // UD-Q2_K_XL's down experts (the generic kernels)
    else if (type == T_IQ4_XS) f(std::integral_constant<int, T_IQ4_XS>{});
    else dispatch(type, f);
}
// rows a warp so that a matrix takes about 160 blocks of 8 warps (the vector is staged once a block)
int rows_per_warp(int nrows) { return std::max(1, nrows / (8 * 160)); }
int blocks_for(int nrows, int rpw) { return (nrows + 8 * rpw - 1) / (8 * rpw); }

void mv(const Card& k, const Mat& m, const float* x, float* y, float scale = 1.f, bool acc = false) {
    const int rpw = rows_per_warp(m.nrows), nb = blocks_for(m.nrows, rpw);
    if (m.q8 && m.ncols % 128 == 0) {
        k_mv_q8s<<<nb, 256, m.ncols * 4, k.st>>>(m.q8, m.q8d, m.ncols, x, y, m.nrows, rpw, scale, acc ? 1 : 0);
        return;
    }
    if (m.q8) {
        k_mv_q8<<<(m.nrows + 7) / 8, 256, 0, k.st>>>(m.q8, m.q8d, m.ncols, x, y, m.nrows, scale, acc ? 1 : 0);
        return;
    }
    if (m.type == T_F32 && scale == 1.f && !acc && m.ncols % 4 == 0) {
        k_mv_f32s<<<nb, 256, m.ncols * 4, k.st>>>((const float*) m.d, m.ncols, x, y, m.nrows, rpw);
        return;
    }
    if ((m.type == T_Q4_K || m.type == T_Q5_K || m.type == T_Q6_K) && m.ncols % 256 == 0) {
        dispatch(m.type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            if constexpr (TY == T_Q4_K || TY == T_Q5_K || TY == T_Q6_K)
                k_mv_k2<TY><<<nb, 256, (m.ncols + m.ncols / 64) * 4, k.st>>>(m.d, m.rb, m.ncols, x, y, m.nrows, rpw, scale, acc ? 1 : 0);
        });
        return;
    }
    if (m.type == T_Q6_K) throw std::runtime_error("q4e: a Q6_K matrix needs whole superblocks a row");
    dispatch(m.type, [&](auto ty) {
        k_mv<decltype(ty)::value><<<(m.nrows + 7) / 8, 256, 0, k.st>>>(m.d, m.rb, m.ncols, x, y, m.nrows, scale, acc ? 1 : 0);
    });
}

// a failed allocation says who asked, how much, and what the card had left (13 Dec, issue #56: "out of memory at
// cudaMalloc(&p, n * 4)" did not say which of 45 allocations it was)
void dev_malloc(void** p, size_t bytes, const char* who) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) return;
    cudaGetLastError();
    int dev = -1;
    size_t f = 0, t = 0;
    cudaGetDevice(&dev);
    cudaMemGetInfo(&f, &t);
    char b[256];
    std::snprintf(b, sizeof b, "cuda: %s: %.1f MB for %s on card %d, %.1f MB free", cudaGetErrorString(e), bytes / 1e6, who, dev, f / 1e6);
    throw std::runtime_error(b);
}
float* dalloc(size_t n, const char* who = __builtin_FUNCTION()) {
    float* p;
    dev_malloc((void**) &p, n * 4, who);
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
__half* halloc(size_t n, const char* who = __builtin_FUNCTION()) {
    __half* p;
    dev_malloc((void**) &p, n * 2, who);
    CK(cudaMemset(p, 0, n * 2));
    return p;
}
// Q4E_MEMLOG=1 (13 Dec): the cards' free memory at a few points of a request, on stderr
inline bool memlog_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_MEMLOG"); return e && std::string(e) == "1"; }();
    return v;
}
inline void memlog(const char* what) {
    if (!memlog_on()) return;
    int cur = 0;
    cudaGetDevice(&cur);
    std::string s;
    for (int d = 0; d < 2; ++d) {
        size_t f = 0, t = 0;
        if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) continue;
        char b[48];
        std::snprintf(b, sizeof b, "%s card %d %.1f MB", s.empty() ? "" : ",", d, f / 1e6);
        s += b;
    }
    cudaSetDevice(cur);
    std::fprintf(stderr, "q4e: memory free (%s):%s\n", what, s.c_str());
}
// Q4E_NUMA=1 (7 Dec, N1; off by default): a card's own page-locked host memory (the K/V's host tier, QSA's raw keys, the parked
// conversations) on the NUMA node the card hangs off (its PCI device's numa_node), as most two-socket P100 boards have one card a
// socket: the card's reads and writes there do not cross the sockets' link, and a node does not fill while the other stays free.
// Pages asked for that node, then pinned. -1: no node known (one socket, or off)
inline int card_node() {
    static const bool on = [] { const char* e = std::getenv("Q4E_NUMA"); return e && std::string(e) == "1"; }();
    if (!on) return -1;
    int dev = 0;
    char bus[32] = {};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) return -1;
    for (char& ch : bus) ch = (char) std::tolower((unsigned char) ch);
    std::ifstream f(std::string("/sys/bus/pci/devices/") + bus + "/numa_node");
    int node = -1;
    return f >> node ? node : -1;
}
// 30 Dec: a node that is full of page cache (the model's file, read a minute ago) is not full, but with MPOL_PREFERRED Linux takes the other node's free memory instead of giving
// the cache back: a part of a card's K/V tier then lay across the sockets' link, another part after every load, and reading and writing were up to a quarter slower for as long
// as the engine ran. So strictly this node (MPOL_BIND: the cache goes first) whenever its free and cached memory hold the bytes and 3 GiB more. Q4E_NUMA_STRICT=0: as before
inline bool node_holds(int node, size_t bytes) {
    static const bool off = [] { const char* e = std::getenv("Q4E_NUMA_STRICT"); return e && std::string(e) == "0"; }();
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    size_t have = 0;
    for (std::string l; !off && std::getline(f, l);) {
        char key[64];
        size_t v = 0;
        if (std::sscanf(l.c_str(), "Node %*d %63s %zu", key, &v) == 2 && (!std::strcmp(key, "MemFree:") || !std::strcmp(key, "Active(file):") || !std::strcmp(key, "Inactive(file):"))) have += v * 1024;
    }
    return have >= bytes + ((size_t) 3 << 30);
}
// what host_alloc has put on its card's node so far, from a page in every 2 MiB: bytes asked for, bytes there
struct NodeBytes { double all = 0, own = 0; };
inline NodeBytes& node_bytes(int node) {
    static NodeBytes b[256];
    return b[node];
}
inline void node_count(int node, const void* p, size_t bytes) {
    std::vector<void*> a(std::max<size_t>(1, bytes >> 21));
    std::vector<int> st(a.size(), -1);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (void*) (((uintptr_t) p + bytes / a.size() * i) & ~(uintptr_t) 4095);
    if (syscall(SYS_move_pages, 0, (unsigned long) a.size(), a.data(), nullptr, st.data(), 0) != 0) return;
    size_t in = 0;
    for (const int x : st) in += x == node;
    node_bytes(node).all += (double) bytes, node_bytes(node).own += (double) bytes * (double) in / (double) a.size();
}
// page-locked host memory (cudaHostAlloc's flags: Portable, Mapped) of the current card, on its node with Q4E_NUMA=1
void* host_alloc(size_t bytes, unsigned flags) {
    void* h = nullptr;
    const int node = card_node();
    if (node < 0 || node >= 256) {
        CK(cudaHostAlloc(&h, bytes, flags));
        return h;
    }
    h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (h == MAP_FAILED) throw std::runtime_error("q4e: no host memory for " + std::to_string(bytes) + " bytes");
    unsigned long mask[4] = {};
    mask[node / 64] |= 1ul << (node % 64);
    syscall(SYS_mbind, h, bytes, node_holds(node, bytes) ? 2 /* MPOL_BIND */ : 1 /* MPOL_PREFERRED */, mask, 256ul, 0u);
    CK(cudaHostRegister(h, bytes, cudaHostRegisterPortable | ((flags & cudaHostAllocMapped) ? cudaHostRegisterMapped : 0u)));
    node_count(node, h, bytes);
    return h;
}
// Registered host memory (host_alloc with Q4E_NUMA=1) has the host's address on the card only where the card can use it
// (cudaDevAttrCanUseHostPointerForRegisteredMem: Pascal, not the Tesla M40 / sm_52). There the card's address of a mapped buffer
// is another one, and host code that parks, brings back or moves a conversation reaches the buffer through hhost() (17 Dec: on
// two M40s a memcpy from a raw-key buffer's card address ended the engine at the second conversation).
inline std::map<uintptr_t, std::pair<uintptr_t, size_t>>& hmap_table() {   // card address -> host address, bytes
    static std::map<uintptr_t, std::pair<uintptr_t, size_t>> m;
    return m;
}
// the host's address of a mapped buffer (or a place in it) given by its card address; any other pointer as it is
inline void* hhost(const void* d) {
    const auto& m = hmap_table();
    if (m.empty() || !d) return (void*) d;
    auto it = m.upper_bound((uintptr_t) d);
    if (it == m.begin()) return (void*) d;
    --it;
    const uintptr_t off = (uintptr_t) d - it->first;
    return off < it->second.second ? (void*) (it->second.first + off) : (void*) d;
}
// Q4E_PAGEABLE_CCACHE=1: the conversations parked in the park pool (conversation cache) live in ordinary pageable host memory
// instead of CUDA's page-locked allocation. mmap commits pages only as conversations are parked and the OS can swap them;
// CUDA copies through this memory take its pageable staging path. Off (unset): the pool is page-locked as before.
inline bool pageable_ccache() {
    static const bool on = [] { const char* e = std::getenv("Q4E_PAGEABLE_CCACHE"); return e && std::string(e) == "1"; }();
    return on;
}
// the park pool's bytes for a card: page-locked (cudaHostAllocPortable) unless Q4E_PAGEABLE_CCACHE=1, then pageable anonymous
// memory (on Q4E_NUMA=1's card node, as host_alloc does for its page-locked allocations)
uint8_t* ccache_alloc(size_t bytes) {
    if (!pageable_ccache()) return (uint8_t*) host_alloc(bytes, cudaHostAllocPortable);
    void* h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (h == MAP_FAILED) throw std::runtime_error("q4e: no pageable host memory for " + std::to_string(bytes) + " bytes");
    const int node = card_node();
    if (node >= 0 && node < 256) {
        unsigned long mask[4] = {};
        mask[node / 64] |= 1ul << (node % 64);
        syscall(SYS_mbind, h, bytes, 1 /* MPOL_PREFERRED */, mask, 256ul, 0u);
    }
    return (uint8_t*) h;
}
// f16 in mapped page-locked host memory, the device's pointer (QSA's raw keys: written a position, read back at most 3 a block)
__half* hmapped(size_t n) {
    void* h = host_alloc(n * 2, cudaHostAllocMapped | cudaHostAllocPortable);
    std::memset(h, 0, n * 2);
    void* d;
    CK(cudaHostGetDevicePointer(&d, h, 0));
    if (d != h) hmap_table()[(uintptr_t) d] = {(uintptr_t) h, n * 2};
    return (__half*) d;
}

std::string blk(int il, const char* name) { return "blk." + std::to_string(il) + "." + name; }

// one layer's weights for card k (il = NL: the MTP layer, blk.40)
void load_layer(Card& k, const GgufMin& g, Layer& L, int il, const std::vector<int>& vh, const std::vector<int>& kh) {
    const int c = k.c;
    L.attn = (il + 1) % 4 == 0 || il == NL;   // the MTP layer (blk.40) is attention
    L.hca_norm = upload_f(f32_of(g.t(blk(il, "hc_attn_norm.weight"))));
    L.hcf_norm = upload_f(f32_of(g.t(blk(il, "hc_ffn_norm.weight"))));
    L.hca_di = mat_all(g.t(blk(il, "hc_attn_down_inject.weight")));
    L.hca_up = mat_all(g.t(blk(il, "hc_attn_up.weight")));
    L.hcf_di = mat_all(g.t(blk(il, "hc_ffn_down_inject.weight")));
    L.hcf_up = mat_all(g.t(blk(il, "hc_ffn_up.weight")));
    if (!L.attn) {
        const GTensor& w = g.t(blk(il, "attn_qkv_gate.weight"));   // rows: q 2048 | k 2048 | v 4096 | z 4096
        std::vector<std::pair<int, int>> r;
        for (int h : kh) r.push_back({h * HS, HS});
        for (int h : kh) r.push_back({NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + NVH * HS + h * HS, HS});
        const GTensor& ba = g.t(blk(il, "ssm_beta_alpha.weight"));   // rows: beta 32 | alpha 32
        std::vector<std::pair<int, int>> rb;
        for (int h : vh) rb.push_back({h, 1});
        for (int h : vh) rb.push_back({NVH + h, 1});
        std::vector<uint8_t> both = take_rows(w, r), bab = take_rows(ba, rb);
        {   // ggml-org's qkv_gate (Q4_K/Q6_K) and beta|alpha (BF16), each from its own type to Q8_0
            both = any_to_q8((int) w.type, both, N);
            bab = any_to_q8((int) ba.type, bab, N);
            both.insert(both.end(), bab.begin(), bab.end());
            GTensor wq8 = w;
            wq8.type = G_Q8_0;
            L.qkvzba = mat(wq8, both, N);
        }
        // conv weights [8192 channels][4] -> this card's q | k | v channels
        const std::vector<float> cw = f32_of(g.t(blk(il, "ssm_conv1d.weight")));
        std::vector<float> cl;
        auto addch = [&](int ch0) { cl.insert(cl.end(), cw.begin() + 4 * ch0, cw.begin() + 4 * (ch0 + HS)); };
        for (int h : kh) addch(h * HS);
        for (int h : kh) addch(NKH * HS + h * HS);
        for (int h : vh) addch(2 * NKH * HS + h * HS);
        L.conv_w = upload_f(cl);
        const std::vector<float> dt = f32_of(g.t(blk(il, "ssm_dt.bias"))), sa = f32_of(g.t(blk(il, "ssm_a")));
        std::vector<float> dl, al;
        for (int h : vh) dl.push_back(dt[h]), al.push_back(sa[h]);
        L.dt_bias = upload_f(dl);
        L.ssm_a = upload_f(al);
        L.ssm_norm = upload_f(f32_of(g.t(blk(il, "ssm_norm.weight"))));
        const GTensor& so = g.t(blk(il, "ssm_out.weight"));   // [4096 in] -> 2048 out: this card's heads' columns
        std::vector<std::pair<int, int>> cr;
        for (int h : vh) cr.push_back({h * HS, HS});
        L.ssm_out = mat(so, take_cols(so, cr), 16 * HS);
        L.conv_st = dalloc((size_t) 3 * (2 * 8 * HS + 16 * HS));
        L.S = dalloc((size_t) 16 * HS * HS + (size_t) (TMAX - 1) * GS_LG);   // (Q4E_ON=rec: the state goes from one of S and snapS to the other, the log lies behind the one it starts from)
#ifdef Q4E_TITAN
        L.snapS = dalloc((size_t) (titan_snap_t() - 1) * 16 * HS * HS);   // Q4E_SNAP_T
#else
        L.snapS = dalloc((size_t) (TMAX - 1) * 16 * HS * HS);
#endif
        L.snapC = dalloc((size_t) (TMAX - 1) * 3 * 4096);
    } else {
        const GTensor& wq = g.t(blk(il, "attn_q.weight"));   // [q | gate] a head: 512 rows
        const GTensor& wk = g.t(blk(il, "attn_k.weight"));
        const GTensor& wv = g.t(blk(il, "attn_v.weight"));
        std::vector<uint8_t> qkv = take_rows(wq, {{c * 8 * 2 * HD, 8 * 2 * HD}}), kb = take_rows(wk, {{c * HD, HD}}),
                             vb = take_rows(wv, {{c * HD, HD}});
        // ggml-org's q (Q4_K), k (Q4_K), v (Q6_K in 6 layers of 10), each from its own type to Q8_0
        qkv = any_to_q8((int) wq.type, qkv, N);
        kb = any_to_q8((int) wk.type, kb, N);
        vb = any_to_q8((int) wv.type, vb, N);
        qkv.insert(qkv.end(), kb.begin(), kb.end());
        qkv.insert(qkv.end(), vb.begin(), vb.end());
        GTensor wq8 = wq;
        wq8.type = G_Q8_0;
        L.wqkv = mat(wq8, qkv, N);
        const GTensor& wo = g.t(blk(il, "attn_output.weight"));
        L.wo = mat(wo, take_cols(wo, {{c * 8 * HD, 8 * HD}}), 8 * HD);
        L.q_norm = upload_f(f32_of(g.t(blk(il, "attn_q_norm.weight"))));
        L.k_norm = upload_f(f32_of(g.t(blk(il, "attn_k_norm.weight"))));
        if (g.find(blk(il, "indexer.q_proj.weight"))) {
            auto f32mat = [&](const std::vector<float>& f) {
                Mat m;
                m.type = T_F32;
                m.ncols = N;
                m.nrows = (int) (f.size() / N);
                m.rb = (size_t) N * 4;
                m.d = (uint8_t*) upload_f(f);
                return m;
            };
            const GTensor& tq = g.t(blk(il, "indexer.q_proj.weight"));
            const GTensor& tk = g.t(blk(il, "indexer.k_proj.weight"));
            if ((int) tq.type == T_BF16 && (int) tk.type == T_BF16 && tq.ne[0] == N && tk.ne[0] == N) {
                std::vector<uint8_t> b = take_rows(tq, {{0, (int) tq.ne[1]}});
                const std::vector<uint8_t> bk = take_rows(tk, {{0, (int) tk.ne[1]}});
                b.insert(b.end(), bk.begin(), bk.end());
                L.idx_qk = mat(tq, b, N);
                L.idx_q = L.idx_qk;
                L.idx_q.nrows = (int) tq.ne[1];
                L.idx_k = L.idx_qk;
                L.idx_k.d += (size_t) tq.ne[1] * L.idx_qk.rb;
                L.idx_k.nrows = (int) tk.ne[1];
            } else {
                L.idx_q = f32mat(f32_of(tq));
                L.idx_k = f32mat(f32_of(tk));
            }
            L.idx_qn = upload_f(f32_of(g.t(blk(il, "indexer.q_norm.weight"))));
            L.idx_kn = upload_f(f32_of(g.t(blk(il, "indexer.k_norm.weight"))));
        }
    }
    if (g.find(blk(il, "ple_key.weight"))) {
        L.ple = true;
        L.ple_key = mat_all(g.t(blk(il, "ple_key.weight")));
        // F32 copies only for weights that are not BF16 (I1, 7 Dec: the reader reads BF16 rows too; 80 MB a card more for the K/V)
        for (int which = 0; which < 2; ++which) {
            const GTensor& t = g.t(blk(il, which ? "ple_value.weight" : "ple_key.weight"));
            if ((int) t.type == T_BF16) continue;
            const std::vector<float> f = f32_of(t);
            Mat& m = which ? L.ple_value_f : L.ple_key_f;
            m.type = T_F32;
            m.ncols = (int) t.ne[0];
            m.nrows = (int) t.ne[1];
            m.rb = (size_t) t.ne[0] * 4;
            m.d = (uint8_t*) upload_f(f);
        }
        L.ple_value = mat_all(g.t(blk(il, "ple_value.weight")));
        L.ple_nk = upload_f(f32_of(g.t(blk(il, "ple_norm_key.weight"))));
        L.ple_nq = upload_f(f32_of(g.t(blk(il, "ple_norm_query.weight"))));
        L.ple_nc = upload_f(f32_of(g.t(blk(il, "ple_norm_conv.weight"))));
        L.ple_conv = upload_f(f32_of(g.t(blk(il, "ple_conv1d.weight"))));
        L.ple_hist = dalloc((size_t) 9 * D);
        L.snapP = dalloc((size_t) (TMAX - 1) * 9 * D);
    }
    // MoE
    {
        // the router's 256 rows and the shared expert's gate as row 256 (both F32)
        const GTensor& r = g.t(blk(il, "ffn_gate_inp.weight"));
        const GTensor& sgi = g.t(blk(il, "ffn_gate_inp_shexp.weight"));
        std::vector<uint8_t> rr = take_rows(r, {{0, NEXP}}), sr = take_rows(sgi, {{0, 1}});
        rr.insert(rr.end(), sr.begin(), sr.end());
        L.router = mat(r, rr, N);
        // Q4E_ON=rbf (8 Dec, off by default): k_router / k_router_sh read the rows' high halves when all the low halves are 0 (the
        // GGUF's F32 router is BF16 widened: the same values, 1 MB a layer instead of 2)
        static const bool rbf = [] {   // (on by default as Engine::on's DEF_ON: Q4E_OFF=rbf turns it off)
            auto has = [](const char* n) { const char* e = std::getenv(n); return e && ("," + std::string(e) + ",").find(",rbf,") != std::string::npos; };
            return has("Q4E_ON") || !has("Q4E_OFF");
        }();
        if (rbf && L.router.type == T_F32) {
            const uint32_t* f = (const uint32_t*) rr.data();
            const size_t n = rr.size() / 4;
            std::vector<uint16_t> hb(n);
            bool exact = true;
            for (size_t i = 0; i < n && exact; ++i) exact = !(f[i] & 0xFFFFu), hb[i] = (uint16_t) (f[i] >> 16);
            if (exact) {
                CK(cudaMalloc(&L.router_bf, n * 2));
                CK(cudaMemcpy(L.router_bf, hb.data(), n * 2, cudaMemcpyHostToDevice));
            } else if (il == 0)
                std::fprintf(stderr, "q4e: Q4E_ON=rbf: the router is not BF16 exactly, F32 kept\n");
        }
        const GTensor& sg = g.t(blk(il, "ffn_gate_shexp.weight"));
        L.sh_gate = mat(sg, take_rows(sg, {{c * FFH, FFH}}), N);
        const GTensor& su = g.t(blk(il, "ffn_up_shexp.weight"));
        L.sh_up = mat(su, take_rows(su, {{c * FFH, FFH}}), N);
        const GTensor& sd = g.t(blk(il, "ffn_down_shexp.weight"));
        L.sh_down = mat(sd, take_cols(sd, {{c * FFH, FFH}}), FFH);
        {
            std::vector<uint8_t> gu = take_rows(sg, {{c * FFH, FFH}}), ub = take_rows(su, {{c * FFH, FFH}});
            gu.insert(gu.end(), ub.begin(), ub.end());
            L.sh_gu = mat(sg, gu, N);
        }
        const GTensor& ge = g.t(blk(il, "ffn_gate_exps.weight"));
        const GTensor& ue = g.t(blk(il, "ffn_up_exps.weight"));
        const GTensor& de = g.t(blk(il, "ffn_down_exps.weight"));
        L.gu_type = ge.type == G_IQ3_XXS ? (int) T_IQ3_S : (int) ge.type;   // UD-Q2_K_XL: IQ3_XXS rows run as IQ3_S's (repack_iq3xxs)
        if (ue.type != ge.type) throw std::runtime_error("gate and up experts of different types");
        // Q6_K gate/up (UD-Q5_K_XL: 8 layers): superblocks padded to Q6K_SB like down's, as every expert kernel reads them; IQ3_S
        // (UD-Q3_K_XL) moved into 112-byte superblocks (repack_iq3s)
        // (12 Dec) Q6_K as T_Q6_KX unless Q4E_OFF=q6x: no pad, d apart (q6x_rows / q6x_down; ~0.4 GB a card in UD-Q5_K_XL)
        if (L.gu_type == T_Q6_K && q6x_on()) L.gu_type = T_Q6_KX;
        L.gu_rb = L.gu_type == T_Q6_KX ? ge.row_bytes() : L.gu_type == T_Q6_K ? (size_t) (N / 256) * Q6K_SB
                : L.gu_type == T_IQ3_S ? (size_t) (N / 256) * IQ3S_SB : ge.row_bytes();
        L.gu_eb = L.gu_rb * FFH;
#ifdef Q4E_TITAN
        // Q6_K down experts as Q5_K (which layers have them depends on the file): memory (Q4E_KEEP_Q6K=1: keep Q6_K)
        const bool titan_q5 = de.type == G_Q6_K && !std::getenv("Q4E_KEEP_Q6K");
        L.d_type = titan_q5 ? (int) T_Q5_K : (int) de.type;
#else
        L.d_type = (int) de.type;
#endif
        if (L.d_type == T_Q6_K && q6x_on()) L.d_type = T_Q6_KX;
        L.d_rb = L.d_type == T_Q6_KX ? Q6X_SB : L.d_type == T_Q6_K ? Q6K_SB : L.d_type == T_IQ3_S ? (size_t) (FFH / 256) * IQ3S_SB : row_bytes(L.d_type, FFH);
        L.d_eb = L.d_type == T_Q6_KX ? (size_t) N * 210 : L.d_rb * N;
        std::vector<uint8_t> gb, ub, db;
        gb.reserve(L.gu_eb * NEXP);
        ub.reserve(L.gu_eb * NEXP);
        db.reserve(L.d_eb * NEXP);
        for (int e = 0; e < NEXP; ++e) {
            auto a = take_rows(ge, {{c * FFH, FFH}}, e);
            gb.insert(gb.end(), a.begin(), a.end());
            auto b = take_rows(ue, {{c * FFH, FFH}}, e);
            ub.insert(ub.end(), b.begin(), b.end());
            auto d = take_cols(de, {{c * FFH, FFH}}, e);
#ifdef Q4E_TITAN
            if (titan_q5) {
                float err = 0.f;
                d = q6k_to_q5k(d, FFH, e == 0 ? &err : nullptr);
                if (e == 0 && c == 0) std::fprintf(stderr, "q4e titan: layer %d down experts Q6_K -> Q5_K, max error %.4f of max |w|\n", il, err);
            }
#endif
            db.insert(db.end(), d.begin(), d.end());
        }
        // (k_gemm3's short decoders: gate and up count together, the largest scale of both)
        const float g3u = std::max(pf::g3_max_kq((int) ge.type, gb.data(), gb.size()), pf::g3_max_kq((int) ue.type, ub.data(), ub.size()));
        const float g3d = pf::g3_max_kq(L.d_type, db.data(), db.size());
        if (L.gu_type == T_Q6_K) gb = pad_q6k(gb), ub = pad_q6k(ub);
        if (L.gu_type == T_Q6_KX) gb = q6x_rows(gb, N / 256), ub = q6x_rows(ub, N / 256);
        if (ge.type == G_IQ3_XXS) gb = repack_iq3xxs(gb), ub = repack_iq3xxs(ub);
        else if (L.gu_type == T_IQ3_S) gb = repack_iq3s(gb), ub = repack_iq3s(ub);
        L.gate_e = upload(gb.data(), gb.size());
        L.up_e = upload(ub.data(), ub.size());
        pf::g3_add(L.gate_e, g3u, pf::g3_lim(L.gu_type));
        if (L.d_type == T_Q6_K) db = pad_q6k(db);
        if (L.d_type == T_Q6_KX) db = q6x_down(db, N);
        if (L.d_type == T_IQ3_S) db = repack_iq3s(db);
        L.down_e = upload(db.data(), db.size());
        pf::g3_add(L.down_e, g3d, pf::g3_lim(L.d_type));
    }
}

// Q4E_ON=ipri (7 Dec, P2a): the second stream (the indexer's chain at depth, the shared expert, the L2 prefetches) at the highest
// priority, and the graphs run their nodes at their streams' priorities: the indexer's projection, scores and selection go ahead of
// the main stream's q k v projection instead of sharing the card with it (the chain waited on, ~90 against ~35 us a layer at
// 137k). The same kernels and values: the same bits
inline bool ipri() {
    static const bool v = [] { const char* e = std::getenv("Q4E_ON"); return e && ("," + std::string(e) + ",").find(",ipri,") != std::string::npos; }();
    return v;
}
inline unsigned long long graph_flags() { return ipri() ? cudaGraphInstantiateFlagUseNodePriority : 0ull; }

// Q4E_SCDUMP=file (8 Dec, a measurement; off by default): the first card's block scores of every window row and indexer layer
// (k_sc_dump), written at exit. Q4E_SCDUMP_FROM: rows from that position on; _NV: the most visible blocks a record holds (36,864);
// _N: records (1,280)
struct ScDump {
    const char* path = nullptr;
    int dev = -1, nrec = 0, rec = 0, from = 0;
    float* h = nullptr;
    unsigned* cnt = nullptr;
};
static ScDump g_scd;
static void scd_write() {
    CK(cudaSetDevice(g_scd.dev));
    CK(cudaDeviceSynchronize());
    unsigned n = 0;
    CK(cudaMemcpy(&n, g_scd.cnt, 4, cudaMemcpyDeviceToHost));
    n = std::min(n, (unsigned) g_scd.nrec);
    FILE* f = std::fopen(g_scd.path, "wb");
    if (!f) return;
    for (unsigned i = 0; i < n; ++i) {
        const float* o = g_scd.h + (size_t) i * g_scd.rec;
        std::fwrite(o, 4, 4 + (size_t) reinterpret_cast<const int*>(o)[2], f);
    }
    std::fclose(f);
    std::fprintf(stderr, "q4e: Q4E_SCDUMP: %u records to %s\n", n, g_scd.path);
}
static void scd_open(int dev) {
    const char* p = std::getenv("Q4E_SCDUMP");
    if (!p || g_scd.path) return;
    auto env = [](const char* n, int d) { const char* e = std::getenv(n); return e ? std::atoi(e) : d; };
    g_scd.path = p;
    g_scd.dev = dev;
    g_scd.from = env("Q4E_SCDUMP_FROM", 0);
    g_scd.rec = env("Q4E_SCDUMP_NV", 36864) + 4;
    g_scd.nrec = env("Q4E_SCDUMP_N", 1280);
    CK(cudaHostAlloc((void**) &g_scd.h, (size_t) g_scd.nrec * g_scd.rec * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaMalloc((void**) &g_scd.cnt, 4));
    CK(cudaMemset(g_scd.cnt, 0, 4));
    std::atexit(scd_write);
}

void load_card(Card& k, const GgufMin& g) {
    CK(cudaSetDevice(k.dev));
    CK(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking));
    if (ipri()) {
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&k.st2, cudaStreamNonBlocking, hi));
    } else {
        CK(cudaStreamCreateWithFlags(&k.st2, cudaStreamNonBlocking));
    }
    CK(cudaEventCreateWithFlags(&k.evf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evf2, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj2, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evf3, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj3, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&k.st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&k.evf4, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj4, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj5, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evg, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evh, cudaEventDisableTiming));
    const int c = k.c;
    k.L.resize(NL);
    // this card's GDN heads: value heads (global) and key heads
    std::vector<int> vh, kh;
    for (int j = 0; j < 8; ++j) vh.push_back(8 * c + j);
    for (int j = 0; j < 8; ++j) vh.push_back(16 + 8 * c + j);
    for (int j = 0; j < 8; ++j) kh.push_back(8 * c + j);
    for (int il = 0; il < NL; ++il) {
        load_layer(k, g, k.L[il], il, vh, kh);
        if (k.c == 0 && il % 8 == 7) std::fprintf(stderr, "q4e: layers 0-%d loaded\n", il);
    }
    // the MTP layer: its dense K-quant matrices as Q8_0 (they make drafts only: the window checks every one)
    g_dense_q8 = true;
#ifdef Q4E_TITAN
    const bool titan_mtp = !std::getenv("Q4E_NO_MTP_LAYER");   // Q4E_NO_MTP_LAYER=1: without the MTP layer (memory)
    if (titan_mtp) load_layer(k, g, k.mtp, NL, vh, kh);
    if (titan_mtp) {
#else
    load_layer(k, g, k.mtp, NL, vh, kh);
    {
#endif
        auto f = [&](const char* nm) { return blk(NL, nm); };
        const GTensor& eh = g.t(f("nextn.eh_proj.weight"));   // [4096 in] -> 2048
        k.eh = mat_all(eh);
        k.hh_down = mat_all(g.t(f("nextn.hc_head_down.weight")));
        k.hh_up = mat_all(g.t(f("nextn.hc_head_up.weight")));
        k.enorm = upload_f(f32_of(g.t(f("nextn.enorm.weight"))));
        k.hnorm = upload_f(f32_of(g.t(f("nextn.hnorm.weight"))));
        k.hh_norm = upload_f(f32_of(g.t(f("nextn.hc_head_norm.weight"))));
    }
    g_dense_q8 = false;
    k.head_norm = upload_f(f32_of(g.t("output_hc_norm.weight")));
    k.head_down = mat_all(g.t("output_hc_down.weight"));
    k.head_up = mat_all(g.t("output_hc_up.weight"));
    const GTensor& o = g.t("output.weight");
    k.out = mat(o, take_rows(o, {{c * VOCAB / 2, VOCAB / 2}}), N);
#ifdef Q4E_TITAN
    {   // how much VRAM is left after the weights
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "q4e titan: card %d after the weights: %.0f MiB free of %.0f\n", c, fr / 1048576.0, tot / 1048576.0);
    }
#endif
    // activations
    k.res = dalloc(D); k.xn = dalloc(D); k.li = dalloc(LR + HC); k.lo = dalloc(LR); k.gate = dalloc(D); k.mixed = dalloc(N);
    k.part = dalloc(N); k.full = dalloc(N); k.emb = dalloc(N); k.ple_emb = dalloc(N);
    k.qkvz_y = dalloc(6 * 1024 + 2 * 2048); k.ba_y = dalloc(32); k.conv_y = dalloc(4096); k.gdn_o = dalloc(2048);
    k.qf = dalloc(4096 + 2 * HD); k.kv = dalloc(2 * HD); k.rs = dalloc(HC); k.sqp = dalloc(32); k.att = dalloc(8 * HD); k.att_sc = dalloc((size_t) 8 * DENSE_MAX);
    k.rlog = dalloc(NEXP + 1); k.wsel = dalloc(TOPK); k.moe_h = dalloc(TOPK * FFH);
    k.sh_a = dalloc(FFH); k.sh_b = dalloc(FFH); k.sh_h = dalloc(FFH); k.sh_y = dalloc(N); k.sh_g = dalloc(1);
    CK(cudaMalloc(&k.sel, TOPK * sizeof(int)));
    k.ple_k = dalloc(D); k.ple_kn = dalloc(D); k.ple_qn = dalloc(D); k.ple_v = dalloc(N); k.ple_g = dalloc(D); k.ple_gn = dalloc(D);
    k.logits = dalloc(VOCAB / 2);
    // the window's buffers
    k.w_emb = dalloc(TMAX * N); k.w_ple = dalloc(TMAX * N); k.w_res = dalloc(TMAX * D); k.w_sqp = dalloc(TMAX * 32);
    k.w_xn = dalloc(TMAX * D); k.w_li = dalloc(TMAX * (LR + HC)); k.w_lip = dalloc(HC * TMAX * (LR + HC)); k.w_rs = dalloc(TMAX * HC); k.w_mixed = dalloc(TMAX * N);
    k.w_part = dalloc(TMAX * N); k.w_full = dalloc(TMAX * N); k.w_injp = dalloc(TMAX * HC); k.w_lo = dalloc(TMAX * (LR + LR / 8));
    k.w_apart = dalloc((size_t) TMAX * ATT_G * 8 * 258);
    k.w_rot = (float2*) dalloc(TMAX * 64);
    k.w_iqk = dalloc((size_t) TMAX * IDX_H * IDX_D);
    k.w_ik = dalloc((size_t) TMAX * IDX_D);
    k.w_iq = dalloc((size_t) TMAX * IDX_H * IDX_D);
    k.w_iqkk = dalloc((size_t) TMAX * (IDX_H * IDX_D + IDX_D));
    k.w_isc = dalloc((size_t) TMAX * (MAXPOS / 4));
    scd_open(k.dev);
    k.selb.h = (int*) dalloc((size_t) TMAX * SEL_BINS);
    k.selb.cnt = (int*) dalloc((size_t) TMAX * 4);
    k.selb.gt = (int*) dalloc((size_t) TMAX * QSA_TOP);
    k.selb.cand = (int2*) dalloc((size_t) TMAX * SEL_CAP * 2);
    k.selb.gm = dalloc((size_t) TMAX * (MAXPOS / 4 / SEL_G));
    k.selb.deep = sel_deep();
    CK(cudaMalloc(&k.w_pl, (size_t) TMAX * QSA_PL * 4));
    CK(cudaMalloc(&k.w_rl, (size_t) TMAX * QSA_PL * 4));
    CK(cudaMalloc(&k.w_pln, TMAX * 4));
    CK(cudaMemset(k.w_pln, 0, TMAX * 4));
    CK(cudaMalloc(&k.d_hcnt, 4));
    CK(cudaMemset(k.d_hcnt, 0, 4));
    k.w_qkvz = dalloc(TMAX * 6176); k.w_cy = dalloc(TMAX * 4096); k.w_go = dalloc(TMAX * 2048); k.w_qkv = dalloc(TMAX * 4608);
    k.w_att = dalloc(TMAX * 2048); k.w_sc = dalloc((size_t) TMAX * 8 * DENSE_MAX);
    k.w_rlog = dalloc(TMAX * (NEXP + 1)); k.w_wsel = dalloc(TMAX * TOPK); k.w_h = dalloc(TMAX * TOPK * FFH); k.w_shgu = dalloc(TMAX * 2 * FFH);
    k.w_shh = dalloc(TMAX * FFH);
    CK(cudaMalloc(&k.l_nil, (size_t) TMAX * NEXP * 4));
    CK(cudaMemset(k.l_nil, 0xff, (size_t) TMAX * NEXP * 4));
    CK(cudaMalloc(&k.w_sel, TMAX * TOPK * sizeof(int)));
    if (std::getenv("Q4E_SELDUMP")) CK(cudaMalloc(&k.w_seldump, (size_t) NL * TMAX * TOPK * sizeof(int)));
    k.w_pk = dalloc(TMAX * D); k.w_pkn = dalloc(TMAX * D); k.w_pqn = dalloc(TMAX * D); k.w_pv = dalloc(TMAX * N); k.w_pg = dalloc(TMAX * D);
    k.w_pgn = dalloc(TMAX * D);
    k.w_logits = dalloc((size_t) TMAX * (VOCAB / 2)); k.w_am = dalloc(2 * TMAX);
    k.m_e = dalloc(TMAX * N); k.m_h = dalloc(TMAX * D); k.m_x = dalloc((size_t) HC * TMAX * 2 * N); k.m_out = dalloc(TMAX * D);
    k.m_am = dalloc(3 * TMAX);
    CK(cudaHostAlloc(&k.h_me, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_mam, 3 * TMAX * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&k.f_own, (size_t) XR * TMAX * 2 * 8));
    CK(cudaMemset(k.f_own, 0, (size_t) XR * TMAX * 2 * 8));
    CK(cudaMalloc(&k.f_cnt, 4));
    CK(cudaMalloc(&k.j_exp, TMAX * TOPK * 4));
    CK(cudaMalloc(&k.j_n, TMAX * TOPK * 4));
    CK(cudaMalloc(&k.j_p, TMAX * TOPK * MJ * 4));
    CK(cudaMalloc(&k.j_num, 4));
    k.w_sx = dalloc((size_t) TMAX * (N / 32));
    CK(cudaMemset(k.f_cnt, 0, 4));
    CK(cudaMalloc(&k.f_tok, TMAX * 4));
    CK(cudaHostAlloc(&k.h_ftok, TMAX * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_pos1, 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_zero, 4, cudaHostAllocDefault));
    *k.h_zero = 0;
    {
        std::vector<int> io(HC * TMAX + 1);
        for (int i = 0; i <= HC * TMAX; ++i) io[i] = i;
        CK(cudaMalloc(&k.d_iota, io.size() * 4));
        CK(cudaMemcpy(k.d_iota, io.data(), io.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&k.d_T, 4));
    CK(cudaMalloc(&k.d_rcnt, 4));
    CK(cudaMemset(k.d_rcnt, 0, 4));
    if (const char* xe = std::getenv("Q4E_XT"); xe && std::string(xe) == "1") {
        CK(cudaMalloc(&k.xt, (size_t) 8192 * 3 * 8));
        CK(cudaMemset(k.xt, 0, (size_t) 8192 * 3 * 8));
    }
    CK(cudaMalloc(&k.d_gcnt, 4));
    CK(cudaMemset(k.d_gcnt, 0, 4));
    CK(cudaMalloc(&k.d_jb, 128 * 4));
    CK(cudaMemset(k.d_jb, 0, 128 * 4));
    CK(cudaMalloc(&k.d_gb, 64 * 4));
    CK(cudaMemset(k.d_gb, 0, 64 * 4));
    CK(cudaMalloc(&k.f_lip, (size_t) HC * TMAX * (LR + HC) * 4));
    CK(cudaMemset(k.f_lip, 0xff, (size_t) HC * TMAX * (LR + HC) * 4));
    CK(cudaMalloc(&k.f_rsm, TMAX * HC * 4));
    CK(cudaMemset(k.f_rsm, 0xff, TMAX * HC * 4));
    CK(cudaMalloc(&k.f_mix5, MIX5_WORDS * 4));
    mix5_reset(k.f_mix5);
    CK(cudaMalloc(&k.f_none, (size_t) MIX5_T * N * 4));
    CK(cudaMemset(k.f_none, 0, (size_t) MIX5_T * N * 4));
    CK(cudaMalloc(&k.g_gf, 64 * 4));
    CK(cudaMemset(k.g_gf, 0, 64 * 4));
    CK(cudaMalloc(&k.g_gr, 64 * 4));
    CK(cudaMemset(k.g_gr, 0, 64 * 4));
    CK(cudaMalloc(&k.g_or, leap_rec_words() * 4));
    CK(cudaMemset(k.g_or, 0xff, leap_rec_words() * 4));
    CK(cudaMalloc(&k.g_ox, (size_t) 2 * TMAX * N * 4));
    CK(cudaMemset(k.g_ox, 0xff, (size_t) 2 * TMAX * N * 4));
    CK(cudaMalloc(&k.m_hx, (size_t) 2 * 8 * N * 4));
    CK(cudaMemset(k.m_hx, 0xff, (size_t) 2 * 8 * N * 4));
    CK(cudaMalloc(&k.m_mf, 64 * 4));
    CK(cudaMemset(k.m_mf, 0, 64 * 4));
    CK(cudaMalloc(&k.m_hz, (size_t) 2 * 8 * N * 4));
    CK(cudaMemset(k.m_hz, 0xff, (size_t) 2 * 8 * N * 4));
    CK(cudaMalloc(&k.m_mz, 64 * 4));
    CK(cudaMemset(k.m_mz, 0, 64 * 4));
    CK(cudaMalloc(&k.d_dtab, (TMAX * DH_BLOCKS * 4 + 32) * 4));
    CK(cudaMemset(k.d_dtab, 0, (TMAX * DH_BLOCKS * 4 + 32) * 4));
    CK(cudaMalloc(&k.d_hmc, 128));
    CK(cudaMemset(k.d_hmc, 0, 128));
    CK(cudaMalloc(&k.d_mcnt, 128));
    CK(cudaMemset(k.d_mcnt, 0, 128));
    CK(cudaMalloc(&k.d_hbest, TMAX * 8));
    CK(cudaMemset(k.d_hbest, 0, TMAX * 8));
    CK(cudaMalloc(&k.d_hdone, 4));
    CK(cudaMemset(k.d_hdone, 0, 4));
    CK(cudaMalloc(&k.d_nk, sizeof(NoiseKey)));
    CK(cudaMemset(k.d_nk, 0, sizeof(NoiseKey)));
    CK(cudaHostAlloc(&k.h_nk, sizeof(NoiseKey), cudaHostAllocDefault));
    CK(cudaMalloc(&k.d_snap, 8));   // [1]: Engine::side at a window's start
    CK(cudaMemset(k.d_snap, 0, 8));
    CK(cudaHostAlloc(&k.h_snap, 8, cudaHostAllocDefault));
    {
        std::vector<SnapCopy> tab;
        for (auto& L : k.L) {
            if (L.snapS) tab.push_back({L.snapS, L.S, 16 * HS * HS});
            if (L.snapC) tab.push_back({L.snapC, L.conv_st, 3 * 4096});
            if (L.snapP) tab.push_back({L.snapP, L.ple_hist, 9 * D});
        }
        k.n_ctab = (int) tab.size();
        k.d_ctab = (SnapCopy*) upload(tab.data(), tab.size() * sizeof(SnapCopy));
        std::vector<SnapCopy> ts, tr;
        for (const auto& e : tab) (e.n == 16 * HS * HS ? ts : tr).push_back(e);
        k.n_gtab = (int) ts.size(), k.n_ctabl = (int) tr.size();
        k.d_gtab = (SnapCopy*) upload(ts.data(), ts.size() * sizeof(SnapCopy));
        for (auto& e : ts) e = SnapCopy{e.dst, const_cast<float*>(e.snap), e.n};   // (the state lies in snapS: Engine::side)
        k.d_gtab1 = (SnapCopy*) upload(ts.data(), ts.size() * sizeof(SnapCopy));
        k.d_ctabl = (SnapCopy*) upload(tr.data(), tr.size() * sizeof(SnapCopy));
        int sms = 0;
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, k.dev));
        if (sms >= GS_BLOCKS) {   // k_w_gdn_s's 32 blocks wait for each other, one an SM
            CK(cudaMalloc(&k.g_xw, GS_XW * 8));
            CK(cudaMemset(k.g_xw, 0, GS_XW * 8));
            CK(cudaMalloc(&k.g_xn, GS_BLOCKS * 4));
            CK(cudaMemset(k.g_xn, 0, GS_BLOCKS * 4));
        }
    }
    CK(cudaHostAlloc(&k.h_wemb, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wple, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wam, 2 * TMAX * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wT, 4, cudaHostAllocDefault));
}

// ------------------------------------------------------------------ section timing (Q4E_PROF=1: no graphs, card 0's events)
// Q4E_PROF=2: the attention sublayer's steps too (a:qkv, a:claim, a:prep, a:fill, a:attn, a:c, then w_attn: the output projection),
// and the indexer's (i:kproj, i:kp, i:qproj, i:prep, i:score, i:sel) where it runs in line (Q4E_OFF=idxside; with it beside the
// projections its time shows as the wait in a:fill or a:attn). Q4E_OFF=claimside for a:claim
struct Prof {
    bool on = false, fine = false;
    std::vector<std::pair<const char*, cudaEvent_t>> ev;
    std::vector<std::pair<std::string, double>> sum;
    int tokens = 0;
};
Prof g_prof;
void mark(const Card& kc, const char* name) {
    if (!g_prof.on || kc.c != 0) return;
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, kc.st));
    g_prof.ev.push_back({name, e});
}
inline void fmark(const Card& kc, const char* name) {
    if (g_prof.fine) mark(kc, name);
}
void prof_collect() {
    if (!g_prof.on || g_prof.ev.size() < 2) return;
    CK(cudaEventSynchronize(g_prof.ev.back().second));
    for (size_t i = 1; i < g_prof.ev.size(); ++i) {
        float ms;
        CK(cudaEventElapsedTime(&ms, g_prof.ev[i - 1].second, g_prof.ev[i].second));
        const std::string n = g_prof.ev[i].first;
        auto it = std::find_if(g_prof.sum.begin(), g_prof.sum.end(), [&](auto& x) { return x.first == n; });
        if (it == g_prof.sum.end()) g_prof.sum.push_back({n, ms});
        else it->second += ms;
    }
    for (auto& e : g_prof.ev) CK(cudaEventDestroy(e.second));
    g_prof.ev.clear();
    ++g_prof.tokens;
}
void prof_print() {
    if (!g_prof.on || !g_prof.tokens) return;
    double t = 0;
    for (auto& x : g_prof.sum) t += x.second;
    std::fprintf(stderr, "q4e: card 0, %d tokens, ms a token:", g_prof.tokens);
    for (auto& x : g_prof.sum) std::fprintf(stderr, " %s %.3f", x.first.c_str(), x.second / g_prof.tokens);
    std::fprintf(stderr, " | total %.3f\n", t / g_prof.tokens);
}

// ------------------------------------------------------------------ one token through the model
namespace pf {
struct Reader;   // q4e_pf_read.cuh: a prompt but its last token in chunks

// Some boards report peer access yet deliver nothing: with the IOMMU translating DMA (Ubuntu's default DMA-FQ, no
// iommu=pt), peer copies and peer stores land as zeros with no CUDA error; a board that drops peer traffic would too. p2p_probe turns peer access on, sends a
// pattern each way by copy and by a kernel's stores into the other card's memory, and checks every word; on a mismatch
// it turns peer access off again so cudaMemcpyPeer falls back to host memory (the same bits).
__global__ void k_p2p_store(unsigned* dst, const unsigned* src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
static bool p2p_probe(int d0, int d1) {
    if (const char* e = std::getenv("Q4E_P2P_PROBE"); e && std::string(e) == "0") return true;
    const int n = 1 << 18;   // 1 MiB
    std::vector<unsigned> h(n), back(n);
    for (int i = 0; i < n; ++i) h[i] = (unsigned) i * 2654435761u ^ 0x5bd1e995u;
    const int dev[2] = {d0, d1};
    unsigned *src[2], *dst[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        const cudaError_t pe = cudaDeviceEnablePeerAccess(dev[1 - c], 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return false; }
        CK(cudaMalloc(&src[c], (size_t) n * 4));
        CK(cudaMalloc(&dst[c], (size_t) n * 4));
        CK(cudaMemcpy(src[c], h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    }
    bool ok = true;
    for (int c = 0; c < 2 && ok; ++c) {
        const int o = 1 - c;
        CK(cudaSetDevice(dev[o]));
        CK(cudaMemset(dst[o], 0, (size_t) n * 4));
        CK(cudaMemcpyPeer(dst[o], dev[o], src[c], dev[c], (size_t) n * 4));   // a copy c -> o
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(back.data(), dst[o], (size_t) n * 4, cudaMemcpyDeviceToHost));
        ok = back == h;
        if (!ok) break;
        CK(cudaMemset(dst[o], 0, (size_t) n * 4));
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(dev[c]));
        k_p2p_store<<<64, 256>>>(dst[o], src[c], n);   // card c's stores into card o's memory
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(dev[o]));
        CK(cudaMemcpy(back.data(), dst[o], (size_t) n * 4, cudaMemcpyDeviceToHost));
        ok = back == h;
    }
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        CK(cudaFree(src[c]));
        CK(cudaFree(dst[c]));
        if (!ok) cudaDeviceDisablePeerAccess(dev[1 - c]);
    }
    cudaGetLastError();
    return ok;
}

// ---- the P2P check in a child process (13 Dec 2026). In a virtual machine or behind some PCIe switches, peer access can be
// reported and then fault (a CUDA error that ends the process: CK), hang (a copy or a store that never arrives) or deliver
// zeros (p2p_probe, #49). Users set Q4E_XCHG=host by hand for it (#56). Now a child process, forked before this process
// touches CUDA, runs p2p_probe and a ping-pong between the cards through each card's memory (P2P) and through mapped host
// memory, each with a time limit; the engine takes P2P only when the child says it worked, and goes through host memory
// when P2P is much slower there (a round trip over 1.25x host memory's and 1 us more; Q4E_XCHG=p2p keeps P2P anyway).
// Q4E_P2P_PROBE=0: no check (as before #49); Q4E_P2P_CHECK=0: the in-process probe only (as before today);
// Q4E_P2P_FAKE=crash|hang|zeros|slow (tests): the child acts out that failure.
struct P2PCheck {
    int status = -1;   // -1 not run, 0 P2P works, 1 the cards report no peer access, 2 zeros, 3 stores never arrived, 4 the
                       // child crashed, 5 it timed out, 6 it could not run, 7 a CUDA error while using peer access
    double p2p_us = 0, host_us = 0;   // a round trip (one 4-byte store each way)
    std::string why;
};
inline P2PCheck g_p2pchk;
// one thread a card: R rounds of a store into the other's flag and a wait for its answer (first: card 0 stores first). A wait
// longer than ~2 s ends the kernel with *fail set (no trap: the child reports it)
__global__ void k_pingpong(volatile unsigned* mine, volatile unsigned* theirs, int rounds, int first, unsigned* fail) {
    if (threadIdx.x || blockIdx.x) return;
    for (int r = 1; r <= rounds; ++r) {
        if (first) theirs[0] = (unsigned) r, __threadfence_system();
        const long long t0 = clock64();
        while (mine[0] != (unsigned) r)
            if (clock64() - t0 > 2500000000LL) { *fail = (unsigned) r; return; }
        if (!first) theirs[0] = (unsigned) r, __threadfence_system();
    }
}
#ifndef _WIN32   // the child-process P2P check needs fork()/waitpid() (POSIX only)
// the child's work; returns its exit code (0: P2P works; the round trips written to fd)
static int p2p_child(int fd) {
    const char* fake = std::getenv("Q4E_P2P_FAKE");
    const std::string fk = fake ? fake : "";
    if (fk == "crash") std::abort();
    if (fk == "hang") for (;;) pause();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 6;
    int a = 0, b = 0;
    if (cudaDeviceCanAccessPeer(&a, 0, 1) != cudaSuccess || cudaDeviceCanAccessPeer(&b, 1, 0) != cudaSuccess || !a || !b) return 1;
    if (fk == "zeros" || !p2p_probe(0, 1)) return 2;
    auto pingpong = [&](unsigned* f0, unsigned* f1, unsigned* g0, unsigned* g1, double& us) -> bool {
        // f0 / f1: card 0's / card 1's flag as each card writes the other's; g: the same flags as each card reads its own
        unsigned* fl[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMalloc(&fl[c], 4));
            CK(cudaMemset(fl[c], 0, 4));
        }
        const int R = 2000;
        for (int pass = 0; pass < 2; ++pass) {   // a warm-up, then the measured one
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemset(c ? g1 : g0, 0, 4));
                CK(cudaDeviceSynchronize());
            }
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaSetDevice(1));
            k_pingpong<<<1, 32>>>(g1, f0, R, 0, fl[1]);
            CK(cudaSetDevice(0));
            k_pingpong<<<1, 32>>>(g0, f1, R, 1, fl[0]);
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaDeviceSynchronize());
            }
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
            unsigned bad[2];
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(&bad[c], fl[c], 4, cudaMemcpyDeviceToHost));
            }
            if (bad[0] || bad[1]) return false;
        }
        return true;
    };
    // P2P: each card's flag in its own memory, the other card stores into it (peer access is on after p2p_probe)
    unsigned *d0, *d1;
    CK(cudaSetDevice(0));
    CK(cudaMalloc(&d0, 4));
    CK(cudaSetDevice(1));
    CK(cudaMalloc(&d1, 4));
    double pus = 0, hus = 0;
    if (!pingpong(d0, d1, d0, d1, pus)) return 3;
    // host memory: both flags in one mapped allocation
    unsigned* h;
    CK(cudaHostAlloc(&h, 256, cudaHostAllocMapped | cudaHostAllocPortable));
    unsigned *h0[2], *h1[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        uint8_t* dp;
        CK(cudaHostGetDevicePointer((void**) &dp, h, 0));
        h0[c] = (unsigned*) dp, h1[c] = (unsigned*) (dp + 128);
    }
    // card 0 reads h0 and stores h1; card 1 reads h1 and stores h0 (each card through its own device pointer)
    {
        unsigned* fl[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMalloc(&fl[c], 4));
            CK(cudaMemset(fl[c], 0, 4));
        }
        const int R = 2000;
        for (int pass = 0; pass < 2; ++pass) {
            h[0] = 0, h[32] = 0;
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaSetDevice(1));
            k_pingpong<<<1, 32>>>(h1[1], h0[1], R, 0, fl[1]);
            CK(cudaSetDevice(0));
            k_pingpong<<<1, 32>>>(h0[0], h1[0], R, 1, fl[0]);
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaDeviceSynchronize());
            }
            hus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
            unsigned bad[2];
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(&bad[c], fl[c], 4, cudaMemcpyDeviceToHost));
            }
            if (bad[0] || bad[1]) {   // (host memory's round trip unknown: no comparison, P2P stays)
                hus = 0;
                break;
            }
        }
    }
    if (fk == "slow") pus = 4 * hus + 5;
    char buf[64];
    const int len = std::snprintf(buf, sizeof buf, "%.3f %.3f\n", pus, hus);
    if (write(fd, buf, (size_t) len) != len) return 6;
    return 0;
}
// forks the child (before any CUDA call in this process) and waits for it (45 s at most); the answer in g_p2pchk
static void p2p_check() {
    if (const char* x = std::getenv("Q4E_XCHG"); x && std::string(x) == "host") return;
    if (const char* e = std::getenv("Q4E_P2P_PROBE"); e && std::string(e) == "0") return;
    if (const char* e = std::getenv("Q4E_P2P_CHECK"); e && std::string(e) == "0") return;
    int p[2];
    if (pipe(p) != 0) return;
    std::fflush(stdout);
    std::fflush(stderr);
    const auto t0 = std::chrono::steady_clock::now();
    const pid_t pid = fork();
    if (pid < 0) {
        close(p[0]);
        close(p[1]);
        return;
    }
    if (pid == 0) {
        close(p[0]);
        int code = 6;
        try {
            code = p2p_child(p[1]);
        } catch (const std::exception& e) {   // a CUDA error while using peer access: its text for the parent
            const std::string m = std::string("err ") + e.what() + "\n";
            if (write(p[1], m.data(), m.size()) < 0) {}
            code = 7;
        }
        std::_Exit(code);
    }
    close(p[1]);
    int st = 0;
    bool done = false;
    const int lim = std::getenv("Q4E_P2P_TIMEOUT") ? std::max(2, std::atoi(std::getenv("Q4E_P2P_TIMEOUT"))) : 45;   // seconds
    while (!done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(lim)) {
        const pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid) done = true;
        else std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    P2PCheck& r = g_p2pchk;
    if (!done) {
        kill(pid, SIGKILL);
        waitpid(pid, &st, 0);
        r.status = 5, r.why = "the check did not finish in " + std::to_string(lim) + " s (a peer copy or store hung)";
    } else if (WIFSIGNALED(st)) {
        r.status = 4, r.why = "the check's process died (signal " + std::to_string(WTERMSIG(st)) + ") while using peer access";
    } else {
        const int code = WIFEXITED(st) ? WEXITSTATUS(st) : 6;
        r.status = code >= 0 && code <= 7 ? code : 6;
        if (code == 7) {
            char buf[512] = {};
            const ssize_t got = read(p[0], buf, sizeof buf - 1);
            std::string m = got > 4 ? std::string(buf + 4, (size_t) got - 4) : "?";
            while (!m.empty() && m.back() == '\n') m.pop_back();
            r.why = "a CUDA error while using peer access (" + m + ")";
        } else if (code == 0) {
            char buf[64] = {};
            const ssize_t got = read(p[0], buf, sizeof buf - 1);
            if (got <= 0 || std::sscanf(buf, "%lf %lf", &r.p2p_us, &r.host_us) != 2) r.status = 6, r.why = "no answer from the check";
        } else if (code == 1) {
            r.why = "the cards report no peer access";
        } else if (code == 2) {
            r.why = "a test copy between the cards came back as zeros (with an Intel IOMMU translating DMA, iommu=pt on the kernel command "
                    "line usually fixes P2P)";
        } else if (code == 3) {
            r.why = "a card's stores into the other card's memory never arrived";
        } else {
            r.why = "the check could not run (exit " + std::to_string(code) + ")";
        }
    }
    close(p[0]);
    char ok[128];
    std::snprintf(ok, sizeof ok, "works, a round trip %.2f us card to card, %.2f us through host memory", r.p2p_us, r.host_us);
    std::fprintf(stderr, "q4e: P2P check (a child process, %.1f s): %s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r.status == 0 ? ok : r.why.c_str());
}
#else   // _WIN32: no fork() on Windows; skip the child, keep the in-process probe in setup_exchange()
static void p2p_check() {
    g_p2pchk.status = -1;
    g_p2pchk.why = "skipped on Windows (no fork)";
}
#endif
}
struct Engine {
    GgufMin g;
    Card k[2];
    const GTensor* tok_embd;
    const GTensor* ple_tab;
    const uint8_t *tok_data = nullptr, *ple_data = nullptr;   // the two tables' bytes (own memory, or the mapping)
    std::unique_ptr<uint8_t[]> tok_own, ple_own;
    std::vector<uint64_t> ple_mult, ple_off, ple_voc;
    int ple_eos = 248044;
    int ple_image = 248056;   // the image token: PLE's n-grams read an image cell as it (Strata, llama.cpp)
    std::vector<int> hist;   // the tokens so far (PLE's n-grams)
    // each slot's pictures (7 Dec; ids at or above IMAGE_TOK in its tokens): their cells, grids and, while a read needs them, rows.
    // They go where the slot's conversation goes (copy_slot, park_slot / unpark)
    std::vector<std::vector<Image>> sgeo = std::vector<std::vector<Image>>(1);
    bool p2p = false, use_graph = true;
    bool fold_ok = false;   // the fold can run: card to card, the token table registered for the cards
    // the fold's token rows to f32 on the card (k_fold_emb: IQ4_NL, Q6_K for UD-Q5_K_XL, or Q8_0 for UD 3.5)
    void fold_emb(Card& kc, int T) {
        if (tok_embd->type == G_Q6_K) k_fold_emb<1><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
        else if (tok_embd->type == G_Q8_0) k_fold_emb<2><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
        else k_fold_emb<0><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
    }
    // Q4E_DFLASH2 (21 Dec, q4e_d2.hpp): the DFlash 2 drafter beside the MTP layer; loaded before the windows' graphs are captured (they
    // copy its layers' mixed rows)
    std::unique_ptr<D2Drafter> d2;
    static inline D2Drafter* s_d2 = nullptr;
    cudaGraphExec_t d2_ge[2] = {};
    void load_d2(const std::string& gguf) {
        static_assert(D2N == N && D2T == TMAX, "q4e_d2.hpp's sizes");
        const int dev[2] = {k[0].dev, k[1].dev};
        const cudaStream_t st[2] = {k[0].st, k[1].st};
        d2 = std::make_unique<D2Drafter>(gguf, dev, st, p2p, VOCAB);
        for (int il = NL; il < 1000; ++il)
            if (d2->tap_of(il) >= 0) throw std::runtime_error("q4e: the drafter reads a layer the model does not have");
        s_d2 = d2.get();
        emb_row(d2->mask_token(), 0, d2->h_emb() + N);
        std::fprintf(stderr, "q4e: DFlash 2 drafter: %s, %.0f MB a card\n", gguf.c_str(), d2->bytes / 1e6);
    }
    void capture_d2() {   // the block, the draft vocabulary's head over its rows, their best candidates: a graph a card
        if (!d2) return;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
            d2->enqueue_body(kc.c, kc.st);
            if (kc.dout.q8)
                k_bq8<4, 16, D2DR><<<(kc.dout.nrows + 31) / 32, 256, 0, kc.st>>>(kc.dout.q8, kc.dout.q8d, kc.dout.ncols, d2->hidden(kc.c), N, kc.m_logits, kc.nd,
                                                                                 kc.dout.nrows, kc.d_iota + D2DR, 1.f, 0, nullptr, 0);
            else
                k_bk<T_Q6_K, 4, D2DR><<<(kc.nd + 127) / 128, 256, 0, kc.st>>>(kc.dout.d, kc.dout.rb, N, d2->hidden(kc.c), N, kc.m_logits, kc.nd, kc.nd, kc.d_iota + D2DR);
            d2->enqueue_tail(kc.c, kc.st, kc.m_logits, kc.nd);
            CK(cudaStreamEndCapture(kc.st, &gr));
            CK(cudaGraphInstantiate(&d2_ge[kc.c], gr, graph_flags()));
            CK(cudaGraphDestroy(gr));
        }
    }
    // a block for the token `tok` after the conversation h (engine slot s): d2->row() has its candidates then
    double d2_ms = 0;
    int d2_n = 0;
    void d2_block(int tok, const std::vector<int>& h, int s) {
        Acc acc{d2_ms, d2_n};
        emb_row(tok, (int) h.size(), d2->h_emb(), s);
        d2->inputs((int) h.size());
        for (auto& kc : k) {   // the graphs back to back: they exchange
            CK(cudaSetDevice(kc.dev));
            CK(cudaGraphLaunch(d2_ge[kc.c], kc.st));
        }
        for (auto& kc : k) d2->results(kc.c);
        sync();
    }
    pf::Reader* pf = nullptr;   // prompts of more than pf_min tokens: all but the last in chunks (nullptr: Q4E_PF=0)
    int pf_min = 32;

    // a tensor's bytes copied into the process's own memory (8 threads): the page cache gives the mapping's pages to other work on
    // the server, and a token reads 16 random rows of PLE's 10.7 GB table (4 Dec: decode 61 instead of 107 tok/s with cold pages)
    // pin (Q4E_TABLES_PIN=1, PLE's table; 17 Dec, two M40s in a server with 30 GB of RAM): the copy page-locked (host_alloc), so the
    // kernel cannot swap it out. There the model's 36 GB read at load filled the page cache and the kernel swapped the tables out: a
    // 36k read waited on the swap two thirds of its time (the cards idle) and took 94-158 s from run to run. The token table (1.1 GB)
    // stays in own memory: the fold page-locks and maps it itself.
    static bool tables_pin() { static const bool v = [] { const char* e = std::getenv("Q4E_TABLES_PIN"); return e && std::string(e) == "1"; }(); return v; }
    static const uint8_t* own_copy(const GTensor* t, std::unique_ptr<uint8_t[]>& own, bool pin = false) {
        uint8_t* dst;
        if (pin) dst = (uint8_t*) host_alloc(t->nbytes, cudaHostAllocPortable);   // (for the process's life)
        else own.reset(new uint8_t[t->nbytes]), dst = own.get();
        const size_t n = t->nbytes, part = (n + 7) / 8;
        std::vector<std::thread> th;
        for (size_t o = 0; o < n; o += part)
            th.emplace_back([&, o] { std::memcpy(dst + o, t->data + o, std::min(part, n - o)); });
        for (auto& x : th) x.join();
        return dst;
    }

    explicit Engine(const std::string& path) : g(path) {
        tok_embd = &g.t("token_embd.weight");
        ple_tab = &g.t("per_layer_token_embd.weight");
        tok_data = tok_embd->data;
        ple_data = ple_tab->data;
        if (const char* tr = std::getenv("Q4E_TABLES_RAM"); !tr || std::string(tr) != "0") {   // Q4E_TABLES_RAM=0: read the mapping
            const auto t0 = std::chrono::steady_clock::now();
            tok_data = own_copy(tok_embd, tok_own);
            ple_data = own_copy(ple_tab, ple_own, tables_pin());
            std::fprintf(stderr, "q4e: token and PLE tables in own memory%s (%.1f GB) in %.1f s\n",
                         tables_pin() ? ", PLE's page-locked" : "",
                         (tok_embd->nbytes + ple_tab->nbytes) / 1e9,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else {
            // PLE's rows are read at random: without this each missing one brings in the kernel's read-ahead (128 KiB) around it.
            // A hint: the same bytes, and nothing is lost where the kernel ignores it.
            const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE), lo = (uintptr_t) ple_data / page * page;
            const int rc = madvise((void*) lo, (uintptr_t) ple_data + ple_tab->nbytes - lo, MADV_RANDOM);
            ple_file = true;
            std::fprintf(stderr, "q4e: Q4E_TABLES_RAM=0: PLE's table (%.1f GB) read from its file, %s\n", ple_tab->nbytes / 1e9,
                         rc ? "with the kernel's read-ahead" : "a row at a time");
        }
        ple_mult = g.ua("qwen4exp.ple.layer_multipliers");
        ple_off = g.ua("qwen4exp.ple.head_offsets");
        ple_voc = g.ua("qwen4exp.ple.head_vocab_sizes");
        ple_eos = (int) g.i("qwen4exp.ple.eos_token_id");
        if (g.has("qwen4exp.ple.image_token_id")) ple_image = (int) g.i("qwen4exp.ple.image_token_id");
        const char* xm = std::getenv("Q4E_XCHG");
        // card to card by default (5 Dec: 8-byte words, the same bits, T 1 8.85 against 9.08 ms, T 3 13.51 / 13.96); Q4E_XCHG=host:
        // through page-locked host memory
        p2p = !(xm && std::string(xm) == "host");
        const char* gm = std::getenv("Q4E_GRAPH");
        use_graph = !(gm && std::string(gm) == "0");
        const char* pm = std::getenv("Q4E_PROF");
        g_prof.fine = pm && std::string(pm) == "2";
        g_prof.on = g_prof.fine || (pm && std::string(pm) == "1");
        if (g_prof.on) use_graph = false;
        // Q4E_PROF runs the windows' parts in turn, QSA's selection as in the long graphs: any depth (6 Dec); step() stays dense
        if (MAXPOS > DENSE_MAX && ((!use_graph && !g_prof.on) || off("attn3")))
            throw std::runtime_error("q4e: without graphs or with Q4E_OFF=attn3 the context is at most " + std::to_string(DENSE_MAX));
        for (int c = 0; c < 2; ++c) {
            k[c].c = c;
            k[c].dev = c;
            load_card(k[c], g);
            CK(cudaMalloc(&k[c].d_pos, 4));
            if (VISION) CK(cudaMalloc(&k[c].rtab, (size_t) (MAXPOS + 1) * 3 * 4));   // before the K/V takes what is left
            CK(cudaMalloc(&k[c].cnt, 4));
            CK(cudaMemset(k[c].cnt, 0, 4));
            CK(cudaMalloc(&k[c].am, 8));
            CK(cudaHostAlloc(&k[c].h_emb, N * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_pe, N * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_am, 8, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_pos, 4, cudaHostAllocDefault));
        }
        setup_exchange();
        if (const char* e = std::getenv("Q4E_CKP_LOAD"); !(e && std::string(e) == "0")) alloc_ckpt();
        alloc_kv();
        std::fprintf(stderr, "q4e: exchange through %s, %s\n", p2p ? "card to card (p2p)" : "page-locked host memory",
                     use_graph ? "one CUDA graph a card a token" : "no graphs");
        // the fold reads token rows on the card: the own copy of the token table page-locked and mapped (Q4E_FOLD=0: no fold).
        // Its row reader takes IQ4_NL (Unsloth), Q6_K (Unsloth's UD-Q5_K_XL, 12 Dec) and Q8_0 (Unsloth UD 3.5); another table (ggml-org's Q4_K token_embd):
        // no fold
        const char* fv = std::getenv("Q4E_FOLD");
        if (tok_own && use_graph && (tok_embd->type == G_IQ4_NL || tok_embd->type == G_Q6_K || tok_embd->type == G_Q8_0) && !(fv && std::string(fv) == "0")) {
            if (cudaHostRegister((void*) tok_data, tok_embd->nbytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    void* dp;
                    CK(cudaHostGetDevicePointer(&dp, (void*) tok_data, 0));
                    kc.d_tokt = (const uint8_t*) dp;
                }
                fold_ok = true;
            } else {
                cudaGetLastError();
                std::fprintf(stderr, "q4e: the token table could not be page-locked: no fold\n");
            }
        }
    }

    // K/V (f16) and QSA's keys of the attention layers (and the MTP layer's) for MAXPOS positions. The pooled keys always on the cards
    // (every token scores them all), the raw keys in mapped host memory. K/V on the cards when MAXPOS positions fit beside
    // Q4E_KV_KEEP_MIB (1500: the reader of 2048, its staging, the graphs, a checkpoint, room; 1200 left 0.02 GB at 768k); else two
    // tiers (5 Dec): every position in mapped host memory and a cache of blocks on the cards of as many positions as fit
    // (Q4E_KV_CACHE: at most that many, for tests)
    int kv_cache = 0;
    bool kv_tier = false;
    int kv_na = 0, kv_ni = 0;              // attention layers (with the MTP layer), with the indexer
    size_t kv_per = 0, kv_states = 0;       // K/V bytes a position of all layers, recurrent states of a slot on a card
    // the extra slots' K/V plan (alloc_kv): slot_host[s] 1: host-tiered (every position in mapped host memory, a card cache of
    // slot_cache[s] positions); 0: every position on the cards. slot_pool_host[s] 1: a host-tiered slot's pooled keys in mapped host
    // memory too (only when their card memory is needed for the caches); slot 0 always keeps its own Layers' fields
    std::vector<unsigned char> slot_host, slot_pool_host;
    std::vector<int> slot_cache;
    static bool kv_copy_on() {
        static const bool v = [] { const char* e = std::getenv("Q4E_KV_COPY"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // an extra slot's fixed card allocations (its pooled keys when pool_card, its recurrent states, its pictures' rotary table, the
    // MTP layer's K/V rows when all positions are on the cards else its block table's one block past the context)
    size_t extra_pool_bytes(int c) const { return (size_t) (c / 4) * IDX_D * 2 * kv_ni; }
    size_t extra_fixed_bytes(int c, bool pool_card, bool tiered) const {
        return (pool_card ? extra_pool_bytes(c) : 0) + kv_states + (VISION ? (size_t) (c + 1) * 12 : 0) +
               (tiered ? 0 : (size_t) 2 * HD * 2);
    }
    // a host-tiered slot's card allocations outside its card cache: the block tables (the MTP layer's one block past the context),
    // hands, fills' lists, its own idn
    size_t tier_fixed_meta_bytes(int c) const {
        size_t b = (size_t) c * kv_na + 4 + (size_t) 4 * kv_na + 4;
        if (kv_copy_on()) b += (size_t) (1 + 2 * KV_MISS) * 4 * kv_na;
        return b;
    }
    // a host-tiered slot's card cache of cache positions: K/V rows and their block slots' tables (own, ref)
    size_t tier_cache_bytes(int cache) const {
        return (size_t) cache * kv_per + (size_t) cache * kv_na + (size_t) (cache / 4) * kv_na;
    }
    size_t tier_block_bytes() const { return (size_t) 4 * kv_per + (size_t) 5 * kv_na; }
    void alloc_kv() {
        size_t fr = SIZE_MAX;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        int na = 0, ni = 0;
        for (Layer* L : layers_with_attn(k[0])) na += 1, ni += L->idx_k.d != nullptr;
        kv_na = na, kv_ni = ni;
        kv_states = 0;
        for (const Layer& L : k[0].L) {
            if (L.S) kv_states += (size_t) 16 * HS * HS * 4;
            if (L.conv_st) kv_states += (size_t) 3 * 4096 * 4;
            if (L.ple_hist) kv_states += (size_t) 9 * D * 4;
        }
        const size_t pool0 = (size_t) (MAXPOS / 4) * IDX_D * 2 * ni;
        const size_t per = (size_t) 2 * HD * 2 * na;
        kv_per = per;
        // the extra slots' room: their card K/V for c positions, pooled keys, recurrent states and picture table (Engine::slot_bytes);
        // fewer slots when the cache would be smaller than Q4E_KV_MIN_CACHE positions with them
        auto slot_b = [&](int c) { return extra_fixed_bytes(c, true, false) + (size_t) c * per; };
        const long minc = std::getenv("Q4E_KV_MIN_CACHE") ? std::atol(std::getenv("Q4E_KV_MIN_CACHE")) : 65536;
        const size_t keep = (size_t) (std::getenv("Q4E_KV_KEEP_MIB") ? std::atoi(std::getenv("Q4E_KV_KEEP_MIB")) : 1500) << 20;
        // two tiers: room for the reader of 4096 too (Q4E_KV_KEEP_TIER_MIB, 2000; 5 Dec: at 529k the read's copies from host memory
        // were ~0.38 ms a token with halves of 1024)
        const size_t kt = (size_t) (std::getenv("Q4E_KV_KEEP_TIER_MIB") ? std::atoi(std::getenv("Q4E_KV_KEEP_TIER_MIB")) : 2000) << 20;
        // the threshold with the real prompt chunk (Q4E_PF_CHUNK, 256..8192; 4096 by default as before; 12 Dec: in every build, as the
        // titan build had it, so UD-Q5_K_XL's small cache with chunks of 1024 is allowed)
        const int pfc = std::getenv("Q4E_PF_CHUNK") ? std::min(8192, std::max(256, std::atoi(std::getenv("Q4E_PF_CHUNK")))) : 4096;
        const long thresh = 4L * (KV_MISS + pfc);
        // Q4E_SLOT_TIER: auto (default: an extra slot on the cards when the whole slot fits beside slot 0's minimum cache,
        // host-tiered otherwise), host/1 (force host tiers for the extra slots) or card/0 (force card-resident extra slots)
        int force = 0;   // 0 auto, 1 host, -1 card
        if (const char* e = std::getenv("Q4E_SLOT_TIER")) {
            std::string v(e);
            for (char& ch : v) ch = (char) std::tolower((unsigned char) ch);
            if (v == "auto" || v == "") force = 0;
            else if (v == "host" || v == "1" || v == "on") force = 1;
            else if (v == "card" || v == "0" || v == "off") force = -1;
            else throw std::runtime_error("q4e: Q4E_SLOT_TIER: auto, host or card, not " + std::string(e));
        }
        auto ctx_of = [&](int s) { return s == 0 ? MAXPOS : std::min(slot_ctx_of(KV_SLOT_CTXS, s), MAXPOS) / 256 * 256; };
        auto old_cap = [&](int nsl, size_t& out_slots, size_t& out_res) {
            out_slots = 0;
            for (int s = 1; s < nsl; ++s) out_slots += slot_b(ctx_of(s));
            const size_t pool = pool0 + out_slots;
            long cap = fr > keep + pool ? (long) ((fr - keep - pool) / per) : 0;
            if (cap < MAXPOS) cap = fr > kt + pool ? (long) ((fr - kt - pool) / per) : 0;
            out_res = cap < MAXPOS ? kt : keep;
            return cap;
        };
        // the cache room for slot 0 and the host-tiered extras: their card caches split the room left after the fixed allocations
        // and reserve; slot 0 keeps Q4E_KV_MIN_CACHE positions and an extra slot the blocks its fill may take. false: the room is
        // less than the least caches take
        auto new_plan = [&](int nsl, const std::vector<unsigned char>& host, const std::vector<unsigned char>& pool_host,
                            long& c0, std::vector<int>& cache, size_t& extra_used) {
            size_t fixed = 0;
            for (int s = 1; s < nsl; ++s) {
                const int c = ctx_of(s);
                fixed += host[(size_t) s] ? extra_fixed_bytes(c, !pool_host[(size_t) s], true) + tier_fixed_meta_bytes(c) : slot_b(c);
            }
            const size_t avail = fr > pool0 + fixed + kt ? fr - pool0 - fixed - kt : 0;
            const size_t bcost = tier_block_bytes();
            std::vector<int> slots{0};
            std::vector<long> bmin, bmax;
            const long need0 = std::min<long>(std::max<long>(minc, thresh), MAXPOS);
            bmin.push_back((need0 + 3) / 4), bmax.push_back(MAXPOS / 4);
            for (int s = 1; s < nsl; ++s)
                if (host[(size_t) s]) {
                    slots.push_back(s);
                    const int c = ctx_of(s);
                    bmin.push_back((std::min<long>(4L * KV_MISS, c) + 3) / 4);
                    bmax.push_back(c / 4);
                }
            long base = 0;
            for (size_t i = 0; i < bmin.size(); ++i) base += bmin[i];
            const long total = (long) (avail / bcost);
            if (total < base) return false;
            long rem = total - base;
            std::vector<long> blocks = bmin;
            for (;;) {
                long active = 0;
                for (size_t i = 0; i < blocks.size(); ++i) active += blocks[i] < bmax[i];
                if (!active || rem <= 0) break;
                const long share = rem / active;
                if (share <= 0) {
                    for (size_t i = 0; i < blocks.size() && rem > 0; ++i)
                        if (blocks[i] < bmax[i]) ++blocks[i], --rem;
                    break;
                }
                long moved = 0;
                for (size_t i = 0; i < blocks.size(); ++i)
                    if (blocks[i] < bmax[i]) {
                        const long add = std::min({share, bmax[i] - blocks[i], rem - moved});
                        if (add > 0) blocks[i] += add, moved += add;
                    }
                if (!moved) break;
                rem -= moved;
            }
            cache.assign((size_t) nsl, 0);
            c0 = blocks[0] * 4;
            for (size_t i = 1; i < slots.size(); ++i) cache[(size_t) slots[i]] = (int) (blocks[i] * 4);
            extra_used = 0;
            for (int s = 1; s < nsl; ++s) {
                const int c = ctx_of(s);
                extra_used += host[(size_t) s] ? extra_fixed_bytes(c, !pool_host[(size_t) s], true) + tier_fixed_meta_bytes(c) +
                                                        tier_cache_bytes(cache[(size_t) s]) :
                                                 extra_fixed_bytes(c, true, false) + (size_t) c * per;
            }
            return true;
        };
        auto finish_plan = [&](int nsl, const std::vector<unsigned char>& host, const std::vector<unsigned char>& pool_host,
                               std::vector<int>& cache, long c0, size_t reserve, size_t extras) {
            const bool t = c0 < MAXPOS;
            kv_tier = t;
            kv_cache = t ? (int) c0 : MAXPOS;
            KV_SLOTS = nsl;
            slot_host.assign((size_t) nsl, 0);
            slot_pool_host.assign((size_t) nsl, 0);
            slot_cache.assign((size_t) nsl, 0);
            for (int s = 1; s < nsl; ++s) {
                slot_host[(size_t) s] = host[(size_t) s];
                slot_pool_host[(size_t) s] = host[(size_t) s] ? pool_host[(size_t) s] : 0;
                slot_cache[(size_t) s] = host[(size_t) s] ? cache[(size_t) s] : ctx_of(s);
            }
            slot_host[0] = 0, slot_pool_host[0] = 0, slot_cache[0] = kv_cache;
            if (kv_tier && kv_cache < thresh)
                throw std::runtime_error("q4e: room on the cards for " + std::to_string(kv_cache) + " positions of K/V only (--max-context " +
                                         std::to_string(MAXPOS) + ")");
            if (nsl > 1 || kv_tier)
                std::fprintf(stderr,
                             "q4e: K/V: %.2f GB free on the cards, %.2f GB pooled keys, %d slots (%.2f GB the extra ones beside slot 0), %.2f GB kept\n",
                             fr / 1e9, pool0 / 1e9, nsl, extras / 1e9, reserve / 1e9);
        };
        int nsl = KV_SLOTS;
        bool done_plan = false;
        if (nsl <= 1) {   // one slot: as before
            const size_t pool = pool0;
            long cap = fr > keep + pool ? (long) ((fr - keep - pool) / per) : 0;
            if (cap < MAXPOS) cap = fr > kt + pool ? (long) ((fr - kt - pool) / per) : 0;
            const size_t reserve = cap < MAXPOS ? kt : keep;
            if (const char* e = std::getenv("Q4E_KV_CACHE")) cap = std::min(cap, std::atol(e));
            cap = cap / 4 * 4;
            std::vector<unsigned char> h(1, 0), ph(1, 0);
            std::vector<int> cache(1, 0);
            finish_plan(1, h, ph, cache, cap, reserve, 0);
            done_plan = true;
        }
        while (!done_plan && nsl > 1) {
            std::vector<int> ctx((size_t) nsl, 0);
            for (int s = 1; s < nsl; ++s) ctx[(size_t) s] = ctx_of(s);
            if (force != 1) {   // cercle: every position of every slot on the cards beside keep
                size_t extra_full = 0;
                for (int s = 1; s < nsl; ++s) extra_full += slot_b(ctx[(size_t) s]);
                if (fr >= keep + pool0 + extra_full + (size_t) MAXPOS * per) {
                    std::vector<unsigned char> h((size_t) nsl, 0), ph((size_t) nsl, 0);
                    std::vector<int> cache((size_t) nsl, 0);
                    long c0 = MAXPOS;
                    if (const char* e = std::getenv("Q4E_KV_CACHE")) c0 = std::min<long>(c0, std::atol(e)) / 4 * 4;
                    for (int s = 1; s < nsl; ++s) cache[(size_t) s] = ctx[(size_t) s];
                    finish_plan(nsl, h, ph, cache, c0, keep, extra_full);
                    done_plan = true;
                    break;
                }
            }
            // auto: if the extra slots on the cards leave slot 0 its minimum cache, as before; else host-tier them (the largest
            // first). card: always as before (drop slots if slot 0's cache falls short).
            if (force != 1) {
                size_t sl = 0, res = kt;
                const long cap = old_cap(nsl, sl, res);
                long c = cap;
                if (const char* e = std::getenv("Q4E_KV_CACHE")) c = std::min(c, std::atol(e));
                c = c / 4 * 4;
                if (cap >= std::min<long>(minc, MAXPOS)) {
                    // old plan: slot 0's cache cap (clamped), extras all on the cards
                    std::vector<unsigned char> h((size_t) nsl, 0), ph((size_t) nsl, 0);
                    std::vector<int> cache((size_t) nsl, 0);
                    finish_plan(nsl, h, ph, cache, c, res, sl);
                    done_plan = true;
                    break;
                }
            }
            // host-tiered plan: start from forced host flags or auto with card slots; auto hosts larger slots when the least
            // caches do not fit; if a hosted slot's pooled keys are what does not fit, move those to host memory too; when no
            // more can be done, drop the last slot and try again.
            std::vector<unsigned char> h((size_t) nsl, 0), ph((size_t) nsl, 0);
            if (force == 1)
                for (int s = 1; s < nsl; ++s) h[(size_t) s] = 1;
            bool plan_ok = false;
            long c0 = 0;
            std::vector<int> cache;
            size_t extra_used = 0;
            for (;;) {
                if (new_plan(nsl, h, ph, c0, cache, extra_used)) {
                    // Q4E_KV_CACHE: at most that many for slot 0 (tests)
                    if (const char* e = std::getenv("Q4E_KV_CACHE")) {
                        long c = std::min<long>(c0, std::atol(e));
                        c0 = c / 4 * 4;
                    }
                    finish_plan(nsl, h, ph, cache, c0, kt, extra_used);
                    plan_ok = true;
                    break;
                }
                if (force == 0) {
                    int pick = -1;
                    for (int s = 1; s < nsl; ++s)
                        if (!h[(size_t) s] && (pick < 0 || ctx[(size_t) s] > ctx[(size_t) pick])) pick = s;
                    if (pick >= 0) {
                        h[(size_t) pick] = 1;
                        continue;
                    }
                }
                // a hosted slot's pooled keys to mapped host memory (the largest such slot first)
                int pickp = -1;
                for (int s = 1; s < nsl; ++s)
                    if (h[(size_t) s] && !ph[(size_t) s] && (pickp < 0 || ctx[(size_t) s] > ctx[(size_t) pickp])) pickp = s;
                if (pickp >= 0) {
                    ph[(size_t) pickp] = 1;
                    continue;
                }
                break;
            }
            if (plan_ok) {
                done_plan = true;
                break;
            }
            // not room for the least caches even with all extra slots host-tiered (or forced host): the last extra slot goes first
            --nsl;
        }
        if (!done_plan) {   // fell back to slot 0 alone (nsl <= 1)
            const size_t pool = pool0;
            long cap = fr > keep + pool ? (long) ((fr - keep - pool) / per) : 0;
            if (cap < MAXPOS) cap = fr > kt + pool ? (long) ((fr - kt - pool) / per) : 0;
            if (const char* e = std::getenv("Q4E_KV_CACHE")) cap = std::min(cap, std::atol(e));
            cap = cap / 4 * 4;
            std::vector<unsigned char> h(1, 0), ph(1, 0);
            std::vector<int> cache(1, (int) cap);
            finish_plan(1, h, ph, cache, cap, cap < MAXPOS ? kt : keep, 0);
        }
        // check the host-tiered extra slots' caches (their fill's blocks) before the allocation
        for (int s = 1; s < (int)slot_host.size(); ++s) {
            const int c = std::min(slot_ctx_of(KV_SLOT_CTXS, s), MAXPOS) / 256 * 256;
            if (slot_host[(size_t) s] && slot_cache[(size_t) s] < std::min<long>(4L * KV_MISS, c))
                throw std::runtime_error("q4e: room on the cards for " + std::to_string(slot_cache[(size_t) s]) +
                                         " positions of K/V for slot " + std::to_string(s) + " (needs at least " +
                                         std::to_string(std::min<long>(4L * KV_MISS, c)) + ")");
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (kv_tier) CK(cudaMalloc(&kc.kv_idn, 4));
            for (Layer* L : layers_with_attn(kc)) {
                const bool mtp = L == &kc.mtp;
                const int npos = MAXPOS + (mtp ? 1 : 0);   // the MTP layer's last pair is at MAXPOS (+1)
                const size_t cache_rows = (size_t) kv_cache * HD + (!kv_tier && mtp ? HD : 0);
                L->Kc = halloc(cache_rows);
                L->Vc = halloc(cache_rows);
                if (L->idx_k.d) {
                    L->Kraw = hmapped((size_t) npos * IDX_D);
                    L->Kpool = halloc((size_t) (MAXPOS / 4) * IDX_D);
                }
                KvTier& t = L->kt;
                t.npos = npos;
                if (!kv_tier) continue;
                t.Kh = hmapped((size_t) npos * HD);
                t.Vh = hmapped((size_t) npos * HD);
                t.cb = kv_cache / 4;
                t.idn = kc.kv_idn;
                CK(cudaMalloc(&t.bt, (size_t) ((t.npos + 3) / 4) * 4));
                CK(cudaMalloc(&t.own, (size_t) t.cb * 4));
                CK(cudaMalloc(&t.hand, 4));
                CK(cudaMalloc(&t.ref, (size_t) t.cb));
                k_kv_ident<<<256, 256>>>(t, (t.npos + 3) / 4);   // the identity (an empty conversation)
                if (kv_copy_on()) CK(cudaMalloc(&t.fl, (size_t) (1 + 2 * KV_MISS) * 4));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaDeviceSynchronize());
        }
        std::fprintf(stderr, "q4e: K/V for %d positions (%d layers): %s\n", MAXPOS, na,
                     kv_tier ? ("in host memory, a cache of " + std::to_string(kv_cache) + " on the cards").c_str() : "on the cards");
        // the rest of the per-slot plan
        for (int s = 1; s < (int)slot_host.size(); ++s) {
            const int c = std::min(slot_ctx_of(KV_SLOT_CTXS, s), MAXPOS) / 256 * 256;
            std::fprintf(stderr, "q4e: slot %d: %d positions, %s (cache %d)\n", s, c, slot_host[(size_t) s] ? "host K/V" : "card K/V",
                         slot_host[(size_t) s] ? slot_cache[(size_t) s] : c);
        }
    }
    // layer l's (0 .. NL - 1, NL: the MTP layer) tier and K / V in slot s (slot 0: the Layer's; an extra slot: its own)
    static const KvTier& slot_tier(const Card& kc, int l, int s) {
        if (s == 0) return l == NL ? kc.mtp.kt : kc.L[(size_t) l].kt;
        const Card::Slot& S = kc.slots[(size_t) s];
        return l == NL ? S.mkt : S.kt[(size_t) l];
    }
    // two tiers (6 Dec): the cache the identity again (KvTier::idn) for a conversation of npos positions, its rows copied from host
    // memory into their own blocks' slots; false (nothing done) without two tiers or when the conversation outgrew the cache
    bool kv_reident(int npos, bool rows = true) {   // (rows false: they are there already)
        if (!kv_tier || npos > kv_cache) return false;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (Layer* L : layers_with_attn(kc)) {
                if (rows && npos > 0) {
                    CK(cudaMemcpyAsync(L->Kc, L->kt.Kh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                    CK(cudaMemcpyAsync(L->Vc, L->kt.Vh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                }
                k_kv_ident<<<256, 256, 0, kc.st>>>(L->kt, (L->kt.npos + 3) / 4);
            }
        }
        sync();
        return true;
    }
    // the same for slot s (s >= 1: host-tiered by slot_host[s], cache slot_cache[s])
    bool kv_reident_slot(int s, int npos, bool rows = true) {
        if (s == 0) return kv_reident(npos, rows);
        if (s >= (int) slot_host.size() || !slot_host[(size_t) s] || npos > slot_cache[(size_t) s]) return false;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            Card::Slot& S = kc.slots[(size_t) s];
            for (size_t l = 0; l < S.Kc.size(); ++l) {
                if (!S.Kc[l]) continue;
                const KvTier& t = S.kt[l];
                if (rows && npos > 0) {
                    CK(cudaMemcpyAsync(S.Kc[l], t.Kh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                    CK(cudaMemcpyAsync(S.Vc[l], t.Vh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                }
                k_kv_ident<<<256, 256, 0, kc.st>>>(t, (t.npos + 3) / 4);
            }
            if (kc.mtp.attn && S.mKc) {
                const KvTier& t = S.mkt;
                if (rows && npos > 0) {
                    CK(cudaMemcpyAsync(S.mKc, t.Kh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                    CK(cudaMemcpyAsync(S.mVc, t.Vh, (size_t) npos * HD * 2, cudaMemcpyHostToDevice, kc.st));
                }
                k_kv_ident<<<256, 256, 0, kc.st>>>(t, (t.npos + 3) / 4);
            }
        }
        sync();
        return true;
    }
    // two tiers: every block in host memory only, the cache empty (a conversation longer than the cache came in)
    void kv_empty() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (Layer* L : layers_with_attn(kc)) {
                const KvTier& t = L->kt;
                if (!t.bt) continue;
                CK(cudaMemsetAsync(t.bt, 0xFF, (size_t) ((t.npos + 3) / 4) * 4, kc.st));
                CK(cudaMemsetAsync(t.own, 0xFF, (size_t) t.cb * 4, kc.st));
                CK(cudaMemsetAsync(t.ref, 0, (size_t) t.cb, kc.st));
                CK(cudaMemsetAsync(t.hand, 0, 4, kc.st));
            }
            if (kc.kv_idn) CK(cudaMemsetAsync(kc.kv_idn, 0, 4, kc.st));
        }
    }
    // the same for slot s >= 1
    void kv_empty_slot(int s) {
        if (s == 0) {
            kv_empty();
            return;
        }
        if (s >= (int) slot_host.size() || !slot_host[(size_t) s]) return;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            Card::Slot& S = kc.slots[(size_t) s];
            for (size_t l = 0; l < S.Kc.size(); ++l) {
                if (!S.Kc[l] || !S.kt[l].bt) continue;
                const KvTier& t = S.kt[l];
                CK(cudaMemsetAsync(t.bt, 0xFF, (size_t) ((t.npos + 3) / 4) * 4, kc.st));
                CK(cudaMemsetAsync(t.own, 0xFF, (size_t) t.cb * 4, kc.st));
                CK(cudaMemsetAsync(t.ref, 0, (size_t) t.cb, kc.st));
                CK(cudaMemsetAsync(t.hand, 0, 4, kc.st));
            }
            if (kc.mtp.attn && S.mKc && S.mkt.bt) {
                const KvTier& t = S.mkt;
                CK(cudaMemsetAsync(t.bt, 0xFF, (size_t) ((t.npos + 3) / 4) * 4, kc.st));
                CK(cudaMemsetAsync(t.own, 0xFF, (size_t) t.cb * 4, kc.st));
                CK(cudaMemsetAsync(t.ref, 0, (size_t) t.cb, kc.st));
                CK(cudaMemsetAsync(t.hand, 0, 4, kc.st));
            }
            if (S.idn) CK(cudaMemsetAsync(S.idn, 0, 4, kc.st));
        }
    }
    // two tiers: the caches still the identity (a sync)
    bool kv_ident() {
        if (!kv_tier) return false;
        sync();
        int v = 0;
        CK(cudaSetDevice(k[0].dev));
        CK(cudaMemcpy(&v, k[0].kv_idn, 4, cudaMemcpyDeviceToHost));
        return v != 0;
    }
    // the window's misses filled before its attention (Q4E_KV_FIRST=0: after it, as before 5 Dec)
    static bool kv_first() {
        static const bool v = [] { const char* e = std::getenv("Q4E_KV_FIRST"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // blocks k_kv_fill copies into the cache a window and layer at most (Q4E_KV_FILL; up to KV_MISS): KV_MISS when the fill runs
    // before the attention (the attention would read them from host memory anyway), 256 after it
    static int kv_fill_max() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_KV_FILL");
            return std::min(KV_MISS, e ? std::atoi(e) : kv_first() ? KV_MISS : 256);
        }();
        return v;
    }
    static std::vector<Layer*> layers_with_attn(Card& kc) {
        std::vector<Layer*> v;
        for (auto& L : kc.L)
            if (L.attn) v.push_back(&L);
        if (kc.mtp.attn) v.push_back(&kc.mtp);
        return v;
    }
    void setup_exchange() {
        const size_t sb = (size_t) XR * TMAX * N * 4;   // a window's partials (the single-token kernels use the first N of a slot)
        if (p2p && pf::g_p2pchk.status > 0) {   // the child's check (pf::p2p_check) found peer access unusable: not even turned on here
            p2p = false;
            std::fprintf(stderr, "q4e: no P2P (%s): exchanges through host memory\n", pf::g_p2pchk.why.c_str());
        }
        if (p2p) {   // card to card only where each card can reach the other's memory; else through host memory (the same bits)
            int a = 0, b = 0;
            CK(cudaDeviceCanAccessPeer(&a, k[0].dev, k[1].dev));
            CK(cudaDeviceCanAccessPeer(&b, k[1].dev, k[0].dev));
            const char* xm = std::getenv("Q4E_XCHG");
            const bool keep = xm && std::string(xm) == "p2p";   // Q4E_XCHG=p2p: card to card even when slower than host memory
            const pf::P2PCheck& chk = pf::g_p2pchk;
            if (a && b && !keep && chk.status == 0 && chk.host_us > 0 && chk.p2p_us > 1.25 * chk.host_us + 1.0) {
                p2p = false;
                std::fprintf(stderr, "q4e: P2P works but is slower than host memory here (a round trip %.2f against %.2f us): exchanges "
                                     "through host memory (Q4E_XCHG=p2p keeps P2P)\n", chk.p2p_us, chk.host_us);
            } else if (!a || !b) {
                p2p = false;
                std::fprintf(stderr, "q4e: the cards cannot reach each other's memory (no P2P): exchanges through host memory\n");
            } else if (!pf::p2p_probe(k[0].dev, k[1].dev)) {
                p2p = false;
                std::fprintf(stderr, "q4e: the cards report P2P but a test copy between them came back as zeros: exchanges through host "
                                     "memory (with an Intel IOMMU translating DMA, iommu=pt on the kernel command line usually fixes P2P)\n");
            }
        }
        if (!p2p) {
            // one mapped block: card 0's slots, card 1's slots, the two counters (each on its own 128 bytes)
            uint8_t* h;
            CK(cudaHostAlloc((void**) &h, 2 * sb + 256, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(h, 0, 2 * sb + 256);
            {   // the 8-byte words' slots: card 0's, card 1's
                const size_t s8 = (size_t) XR * TMAX * N * 8;
                uint8_t* h8;
                CK(cudaHostAlloc((void**) &h8, 2 * s8, cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset(h8, 0, 2 * s8);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(k[c].dev));
                    uint8_t* dp8;
                    CK(cudaHostGetDevicePointer((void**) &dp8, h8, 0));
                    k[c].x_slot8 = (unsigned long long*) (dp8 + c * s8);
                    k[c].r_slot8 = (unsigned long long*) (dp8 + (1 - c) * s8);
                }
            }
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(k[c].dev));
                uint8_t* dp;
                CK(cudaHostGetDevicePointer((void**) &dp, h, 0));
                k[c].x_slot = (float*) (dp + c * sb);
                k[c].x_flag = (volatile unsigned*) (dp + 2 * sb + 128 * c);
                k[c].r_slot = (float*) (dp + (1 - c) * sb);
                k[c].r_flag = (volatile unsigned*) (dp + 2 * sb + 128 * (1 - c));
            }
            {   // the fold's argmax rows (13 Dec): each card's in mapped host memory, which the other card writes and it reads, as the
                // 8-byte words' slots above (before, the fold ran only card to card: without P2P the MTP layer ran after each window,
                // a host step between them; Q4E_FOLD=0 still turns the fold off)
                const size_t fb = (size_t) XR * TMAX * 2 * 8;
                uint8_t* hf;
                CK(cudaHostAlloc((void**) &hf, 2 * fb, cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset(hf, 0, 2 * fb);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(k[c].dev));
                    uint8_t* dp;
                    CK(cudaHostGetDevicePointer((void**) &dp, hf, 0));
                    k[c].f_own = (unsigned long long*) (dp + c * fb);
                    k[c].f_peer = (unsigned long long*) (dp + (1 - c) * fb);
                }
            }
            return;
        }
        // p2p: each card's receive slots and counter in its own memory; the other card writes there (and the 8-byte words' slots)
        float* rs[2];
        unsigned* rf[2];
        unsigned long long* r8[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(k[c].dev));
            {   // p2p_probe may have turned it on already
                const cudaError_t pe = cudaDeviceEnablePeerAccess(k[1 - c].dev, 0);
                if (pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
                cudaGetLastError();
            }
            CK(cudaMalloc(&rs[c], sb));
            CK(cudaMalloc(&rf[c], 128));
            CK(cudaMemset(rf[c], 0, 128));
            CK(cudaMalloc(&r8[c], (size_t) XR * TMAX * N * 8));
            CK(cudaMemset(r8[c], 0, (size_t) XR * TMAX * N * 8));
            {   // q4e_exchange.cuh's words: 8 tokens a 64 KiB page, two pages a slot (a kernel that writes two pages of the other card at once is ~8x slower)
                uint8_t* raw;
                CK(cudaMalloc(&raw, sb + 0x10000));
                k[c].r_nil = (unsigned*) (((uintptr_t) raw + 0xffff) & ~(uintptr_t) 0xffff);
                CK(cudaMemset(k[c].r_nil, 0xff, sb));
                CK(cudaMalloc(&k[c].o_nil, (size_t) TMAX * N * 4));
                CK(cudaMemset(k[c].o_nil, 0xff, (size_t) TMAX * N * 4));
            }
            {   // k_w_joint's words, every slot on a 64 KiB boundary: 8 tokens a launch stay in one page
                uint8_t* p;
                CK(cudaMalloc(&p, (size_t) XR * TMAX * N * 4 + 65536));
                p = (uint8_t*) (((uintptr_t) p + 0xFFFF) & ~(uintptr_t) 0xFFFF);
                CK(cudaMemset(p, 0xFF, (size_t) XR * TMAX * N * 4));
                k[c].r_fw = (unsigned*) p;
            }
        }
        for (int c = 0; c < 2; ++c) {
            k[c].x_slot8 = r8[1 - c];
            k[c].r_slot8 = r8[c];
            k[c].x_fw = (float*) k[1 - c].r_fw;
            k[c].x_nil = k[1 - c].r_nil;
        }
        for (int c = 0; c < 2; ++c) {
            k[c].x_slot = rs[1 - c];
            k[c].x_flag = rf[1 - c];
            k[c].r_slot = rs[c];
            k[c].r_flag = rf[c];
            k[c].f_peer = k[1 - c].f_own;   // the fold's argmax rows go straight to the other card
        }
    }

    // a checkpoint of the recurrent states (GDN S and conv, PLE's history) after ck_pos tokens: a request that repeats or extends
    // the conversation up to there reads on from it (the K/V rows are kept by position anyway)
    int ck_pos = -1;
    int read_end = -1;   // slot 0's positions when its last prompt read ended (its checkpoint lies before the prompt's last tokens: reply_head)
    template <class F>
    void each_state(Card& kc, F f) {
        if (side) throw std::runtime_error("q4e: the recurrences' states are not where they are looked for");
        size_t o = 0;
        for (auto& L : kc.L) {
            if (L.conv_st) f(L.conv_st, o, (size_t) 3 * 4096), o += (size_t) 3 * 4096;
            if (L.S) f(L.S, o, (size_t) 16 * HS * HS), o += (size_t) 16 * HS * HS;
            if (L.ple_hist) f(L.ple_hist, o, (size_t) 9 * D), o += (size_t) 9 * D;
        }
    }
    // the checkpoint's room (~33 MB a card) is taken at load, before alloc_kv gives the rest to the K/V (13 Dec, issue #56: taken at
    // the end of the first prompt read it found no room on a card the K/V and the slots had filled; Q4E_CKP_LOAD=0: at first use)
    void alloc_ckpt() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (kc.ck) continue;
            size_t n = 0;
            each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
            kc.ck = dalloc(n);
        }
    }
    void save_ckpt() {
        settle();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (!kc.ck) {
                size_t n = 0;
                each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
                kc.ck = dalloc(n);
            }
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(kc.ck + o, st, m * 4, cudaMemcpyDeviceToDevice, kc.st)); });
        }
        ck_pos = (int) hist.size();
    }
    void load_ckpt() {
        side = 0;   // (all states are written)
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(st, kc.ck + o, m * 4, cudaMemcpyDeviceToDevice, kc.st)); });
        }
        hist.resize(ck_pos);
        cut_link(0, ck_pos);
    }
    // checkpoints in page-locked host memory (5 Dec, long contexts; 31 Dec: only without a pool of parked conversations, see save_point): a chunked read leaves one every Q4E_CKP_EVERY (65536) positions
    // (~33 MB a card), so a request that shares only the start of a long conversation reads on from the last one before it differs
    struct HostCkpt {
        int pos = 0;
        float* h[2] = {};
    };
    std::vector<HostCkpt> hck;
    // queued on each card's stream: the states as they are when the stream gets there (after hist.size() tokens)
    void save_hckpt() {
        settle();
        HostCkpt c;
        c.pos = (int) hist.size();
        for (int i = 0; i < 2; ++i) {
            Card& kc = k[i];
            CK(cudaSetDevice(kc.dev));
            size_t n = 0;
            each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
            CK(cudaHostAlloc(&c.h[i], n * 4, cudaHostAllocPortable));
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(c.h[i] + o, st, m * 4, cudaMemcpyDeviceToHost, kc.st)); });
        }
        hck.push_back(c);
    }
    // drop the host checkpoints past position p
    void drop_hckpt(int p) {
        if (hck.empty() || hck.back().pos <= p) return;
        sync();
        while (!hck.empty() && hck.back().pos > p) {
            for (float* h : hck.back().h) CK(cudaFreeHost(h));
            hck.pop_back();
        }
    }
    // the latest checkpoint at or before p, as load_best_ckpt would go back to it (0: none), without going there
    int best_ckpt(int p) const {
        int best = ck_pos >= 0 && ck_pos <= p ? ck_pos : 0;
        for (const auto& c : hck)
            if (c.pos <= p && c.pos > best) best = c.pos;
        for (const auto& c : points)
            if (c.pos <= p && c.pos > best) best = c.pos;
        return best;
    }
    // back to the latest checkpoint at or before p (the device's before the last prompt's reply, a host one, or a point); its position, -1: none
    int load_best_ckpt(int p) {
        int best = ck_pos >= 0 && ck_pos <= p ? ck_pos : -1;
        const HostCkpt* hb = nullptr;
        for (const auto& c : hck)
            if (c.pos <= p && c.pos > best) best = c.pos, hb = &c;
        const Point* pb = nullptr;
        for (const auto& c : points)
            if (c.pos <= p && c.pos > best) best = c.pos, pb = &c;
        if (best < 0) return -1;
        if (kv_tier && !kv_ident()) kv_reident(best);   // a shorter conversation goes on: the identity back if it fits the cache
        if (hb || pb) {
            side = 0;
            if (pb) park_states(0, pb->st, false);
            for (int i = 0; i < 2 && !pb; ++i) {
                Card& kc = k[i];
                CK(cudaSetDevice(kc.dev));
                each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(st, hb->h[i] + o, m * 4, cudaMemcpyHostToDevice, kc.st)); });
            }
            hist.resize(best);
            cut_link(0, best);
            if (ck_pos > best) ck_pos = -1;
        } else {
            load_ckpt();
        }
        drop_hckpt(best);
        while (!points.empty() && points.back().pos > best) points.pop_back();
        return best;
    }
    // extra slot s (not 0) empty: its tokens and recurrent states (K/V rows are written before they are read)
    void reset_slot(int s) {
        if (s == 0) throw std::runtime_error("q4e: reset_slot is for the extra slots");
        slot_hist(s).clear();
        cut_link(s, 0);
        set_slot_images(s, {});
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            const Card::Slot& S = kc.slots[(size_t) s];
            for (size_t l = 0; l < S.S.size(); ++l) {
                if (S.S[l]) CK(cudaMemsetAsync(S.S[l], 0, (size_t) 16 * HS * HS * 4, kc.st));
                if (S.conv[l]) CK(cudaMemsetAsync(S.conv[l], 0, (size_t) 3 * 4096 * 4, kc.st));
                if (S.ple[l]) CK(cudaMemsetAsync(S.ple[l], 0, (size_t) 9 * D * 4, kc.st));
            }
        }
        if (s < (int) slot_host.size() && slot_host[(size_t) s]) kv_reident_slot(s, 0);
        else sync();
    }
    // slot 0 holds another conversation now (Engine::copy_slot into it): its checkpoints are not of it
    void adopted() {
        ck_pos = read_end = -1;
        points.clear();
        drop_hckpt(-1);
    }
    void reset() {
        sync();   // (a commit may still run: the sets below do not wait for its stream)
        side = 0;
        hist.clear();
        cut_link(0, 0);
        set_slot_images(0, {});
        ck_pos = read_end = -1;
        points.clear();
        drop_hckpt(-1);
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (auto& L : kc.L) {
                if (L.conv_st) CK(cudaMemset(L.conv_st, 0, (size_t) 3 * 4096 * 4));
                if (L.S) CK(cudaMemset(L.S, 0, (size_t) 16 * HS * HS * 4));
                if (L.ple_hist) CK(cudaMemset(L.ple_hist, 0, (size_t) 9 * D * 4));
            }
        }
        if (kv_tier && !kv_ident()) kv_reident(0);
    }

    // this card's partial sum -> card 0's + card 1's in full
    static void exchange(const Card& kc) {
        k_put<<<1, 256, 0, kc.st>>>(kc.part, kc.x_slot, kc.x_flag, kc.cnt);
        k_get<<<1, 1024, 0, kc.st>>>(kc.part, kc.r_slot, kc.r_flag, kc.cnt, kc.full, kc.c);
    }

    // a hyper-connection mixer: res -> xn, mixed (and the inject logits in li[LR..LR+HC) when di has them)
    static void hc_mix(const Card& kc, const float* norm, const Mat& di, const Mat& up) {
        if (di.q8 && up.q8) {   // two kernels (q4e_fast.cuh)
            k_hc_xn<<<D / 256, 256, 0, kc.st>>>(kc.res, norm, kc.sqp, kc.xn, kc.rs, EPS);
            k_hc1g<<<(di.nrows + 1) / 2, 256, 0, kc.st>>>(kc.xn, di.q8, di.q8d, kc.li, di.nrows);
            mark(kc, "hc1");
            k_hc2<<<N / 8, 256, 0, kc.st>>>(kc.res, norm, kc.rs, kc.li, up.q8, up.q8d, kc.mixed);
            return;
        }
        k_rms<<<HC, 256, 0, kc.st>>>(kc.res, norm, kc.xn, N, N, EPS);
        mv(kc, di, kc.xn, kc.li, 1.f / HC);
        k_hc_lo<<<1, LR, 0, kc.st>>>(kc.li, kc.lo);
        mv(kc, up, kc.lo, kc.gate);
        k_hc_mixed<<<N / 256, 256, 0, kc.st>>>(kc.xn, kc.gate, kc.mixed);
    }

    // one card's token in parts: 0 the embedding (emb, ple_emb, d_pos already there), 1 + 2 il layer il's token mixer and its
    // exchange, 2 + 2 il its MoE and exchange, NPART - 1 the head (the half's logits and argmax). Without graphs the host puts the
    // two cards' parts in turn: a card's queue of launches is not deep enough for a whole token ahead of the other's.
    static constexpr int NPART = 2 * NL + 2;
    static void enqueue(const Card& kc) {
        for (int p = 0; p < NPART; ++p) enqueue_part(kc, p);
    }
    static void enqueue_part(const Card& kc, int p) {
        if (p == 0) {
            mark(kc, "start");
            k_res_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.emb, kc.sqp);
            return;
        }
        if (p == NPART - 1) {
            hc_mix(kc, kc.head_norm, kc.head_down, kc.head_up);
            mark(kc, "hc_mix");
            mv(kc, kc.out, kc.mixed, kc.logits);
            k_argmax<<<1, 1024, 0, kc.st>>>(kc.logits, VOCAB / 2, kc.c * (VOCAB / 2), kc.am);
            mark(kc, "head");
            return;
        }
        const int il = (p - 1) / 2;
        const Layer& L = kc.L[il];
        if ((p - 1) % 2 == 0) {
            if (L.ple) {
                mv(kc, L.ple_key, kc.ple_emb, kc.ple_k);
                mv(kc, L.ple_value, kc.ple_emb, kc.ple_v);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.ple_k, L.ple_nk, kc.ple_kn, N, N, EPS);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.res, L.ple_nq, kc.ple_qn, N, N, EPS);
                k_ple_gate<<<HC, 256, 0, kc.st>>>(kc.ple_kn, kc.ple_qn, kc.ple_v, kc.ple_g);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.ple_g, L.ple_nc, kc.ple_gn, N, N, EPS);
                k_ple_conv<<<D / 256, 256, 0, kc.st>>>(kc.ple_gn, L.ple_conv, L.ple_hist, kc.ple_g, kc.res);
                k_res_part<<<D / 256, 256, 0, kc.st>>>(kc.res, nullptr, kc.sqp);
            }
            mark(kc, "init_ple");
            hc_mix(kc, L.hca_norm, L.hca_di, L.hca_up);
            mark(kc, "hc_mix");
            if (!L.attn) {
                mv(kc, L.qkvzba, kc.mixed, kc.qkvz_y);   // q 1024 | k 1024 | v 2048 | z 2048 | beta 16 | alpha 16
                mark(kc, "gdn_in");
                k_gdn_conv_l2<<<32, 128, 0, kc.st>>>(kc.qkvz_y, L.conv_w, L.conv_st, kc.conv_y, EPS);
                k_gdn_core<<<16, 128, 0, kc.st>>>(L.S, kc.conv_y, kc.conv_y + 1024, kc.conv_y + 2048, kc.qkvz_y + 6144, L.dt_bias, L.ssm_a,
                                                  L.ssm_norm, kc.qkvz_y + 4096, kc.gdn_o, 16, EPS);
                mark(kc, "gdn_core");
                mv(kc, L.ssm_out, kc.gdn_o, kc.part);
                mark(kc, "gdn_out");
            } else {
                mv(kc, L.wqkv, kc.mixed, kc.qf);   // [q | gate] x 8 | k | v
                k_attn_prep<<<9, 256, 0, kc.st>>>(kc.qf, L.q_norm, L.k_norm, L.Kc, L.Vc, kc.d_pos, ROPE_BASE, EPS);
                k_attn_dec2<<<8, 256, 0, kc.st>>>(kc.qf, L.Kc, L.Vc, kc.d_pos, DENSE_MAX, 1.f / 16.f, kc.att_sc, kc.att);
                mv(kc, L.wo, kc.att, kc.part);
                mark(kc, "attn");
            }
            exchange(kc);
            mark(kc, "xchg");
            k_combine_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.full, kc.li + LR, kc.sqp);
        } else {
            hc_mix(kc, L.hcf_norm, L.hcf_di, L.hcf_up);
            mark(kc, "hc_mix");
            mv(kc, L.router, kc.mixed, kc.rlog);
            k_route3<<<1, 32, 0, kc.st>>>(kc.rlog, NEXP + 1, kc.sel, kc.wsel);
            mark(kc, "route");
            dispatch_exp(L.gu_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY))
                    k_moe_gu2<TY><<<blocks_for(TOPK * FFH, 2), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.sel, kc.mixed, kc.moe_h, FFH,
                                                                                TOPK, 2);
                else
                    k_moe_gu<TY><<<(TOPK * FFH + 7) / 8, 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.sel, kc.mixed, kc.moe_h, FFH,
                                                                          TOPK);
            });
            mark(kc, "moe_gu");
            CK(cudaMemsetAsync(kc.part, 0, N * 4, kc.st));
            dispatch_dn(L.d_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY))
                    k_moe_down2<TY><<<blocks_for(N, 2), 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.sel, kc.wsel, kc.moe_h, kc.part, 2);
                else
                    k_moe_down<TY><<<N / 8, 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.sel, kc.wsel, kc.moe_h, kc.part, FFH, TOPK);
            });
            mark(kc, "moe_down");
            if (L.sh_gate.q8 && L.sh_up.q8 && L.sh_down.q8) {
                k_sh_gu<<<FFH / 8, 256, 0, kc.st>>>(L.sh_gate.q8, L.sh_gate.q8d, L.sh_up.q8, L.sh_up.q8d, kc.mixed, kc.sh_h, FFH);
                k_mv_q8_gated<<<N / 8, 256, FFH * 4, kc.st>>>(L.sh_down.q8, L.sh_down.q8d, FFH, kc.sh_h, kc.part, N, kc.rlog + NEXP);
            } else {
                mv(kc, L.sh_gate, kc.mixed, kc.sh_a);
                mv(kc, L.sh_up, kc.mixed, kc.sh_b);
                k_swiglu<<<1, FFH, 0, kc.st>>>(kc.sh_a, kc.sh_b, kc.sh_h, FFH);
                mv(kc, L.sh_down, kc.sh_h, kc.sh_y);
                k_add_gated<<<N / 256, 256, 0, kc.st>>>(kc.part, kc.sh_y, kc.rlog + NEXP, N);
            }
            mark(kc, "shared");
            exchange(kc);
            mark(kc, "xchg");
            k_combine_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.full, kc.li + LR, kc.sqp);
        }
    }


    // ---------------------------------------------------------------- the window: up to TMAX tokens at once (q4e_win.cuh)
    static inline bool s_side = false;   // gq8 launches on the card's second stream
    static inline bool s_side3 = false;  // bf32 launches on the card's third stream (Q4E_ON=idxpar)
    static inline int s_T = 0;   // capturing the graph of windows of exactly s_T tokens (1..TS); 0: the graph of any T <= TMAX
    static inline bool s_long = false;   // capturing the graphs of windows that reach QSA_LONG (the indexer's q and selection in)
    static inline int s_nrec = 0;        // recurrences sent as k_w_rec since the capture began
    // Q4E_ON=rec (28 Dec 2026, 404 Engine): k_w_rec reads a layer's state from one of S and snapS and writes the other, so nothing is copied for the log. side: where the states are now (1: snapS), the
    // same for all layers of both cards. Whatever is not a window with k_w_rec (rec_w) reads and writes S: settle() first. 29 Dec: k_w_rec takes the side from the card's memory (d_snap[1]) and one graph
    // does for both; a second set of graphs took 0.28 GB a card, the room of two conversation slots
    int side = 0;
    void settle() {
        if (!side) return;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (auto& L : kc.L)
                if (L.S) CK(cudaMemcpyAsync(L.S, L.snapS, (size_t) 16 * HS * HS * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
        side = 0;
    }
    static inline int s_multi = 0;       // capturing a window of several conversations (its layout in the card's d_mt; 0: one)
    static inline bool s_mpos = false;   // ... the MTP layer's (d_mtm)
    static const MTab* mtab(const Card& kc) { return s_mpos ? kc.d_mtm : kc.d_mt; }
    static int nsm() {
        static const int n = [] {
            int v = 0;
            CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0));
            return v;
        }();
        return n;
    }
    template <class K>
    static int occupancy(K kern, int threads, size_t sm) {
        int b = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, sm));
        return std::max(b, 1);
    }
    template <class F>
    static void with_T(F f) {
        switch (s_T) {
            case 1: f(std::integral_constant<int, 1>{}); break;
            case 2: f(std::integral_constant<int, 2>{}); break;
            case 3: f(std::integral_constant<int, 3>{}); break;
            case 4: f(std::integral_constant<int, 4>{}); break;
            case 5: f(std::integral_constant<int, 5>{}); break;
            case 6: f(std::integral_constant<int, 6>{}); break;
            case 7: f(std::integral_constant<int, 7>{}); break;
            case 8: f(std::integral_constant<int, 8>{}); break;
            case 9: f(std::integral_constant<int, 9>{}); break;
            case 10: f(std::integral_constant<int, 10>{}); break;
            case 11: f(std::integral_constant<int, 11>{}); break;
            case 12: f(std::integral_constant<int, 12>{}); break;
            case 13: f(std::integral_constant<int, 13>{}); break;
            case 14: f(std::integral_constant<int, 14>{}); break;
            case 15: f(std::integral_constant<int, 15>{}); break;
            case 16: f(std::integral_constant<int, 16>{}); break;
            default: throw std::runtime_error("q4e: no small graph for this window size");
        }
    }
    // with_T for a count n of 1..TS other than the window's
    template <class F>
    static void with_n(int n, F f) {
        const int s = s_T;
        s_T = n;
        with_T(f);
        s_T = s;
    }
    // k_gq8 (mb_bq8.cu, 4 Dec: 1 row a warp, 2 at T = 5; at most the blocks that fit at once, the warps loop)
    // DC: Q4E_ON=i2f (28 Dec, 404 Engine; the same bits): its bytes become floats by I2F, one issue slot a weight instead of three (q4e_kern.cuh s8x4d)
    template <int T, int DC = 0>
    static void gq8(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale, int acc, const float* gs, int gstride) {
        if constexpr (DC == 0)
            if (on("i2f")) return gq8<T, dc_of(T)>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride);
        constexpr int RPW = T == 5 ? 2 : 1;
        const size_t sm = (size_t) T * (2048 + 256) * 4;
        if constexpr (T >= 3) {   // Q4E_ON=gq8w (8 Dec, off by default): blocks of 16 warps (the same rows a warp, the same sums)
            if (on("gq8w")) {
                static const int bps16 = occupancy(k_gq8<RPW, 2048, T, false, 16, DC>, 512, sm);
                const int grid = std::min((m.nrows + 16 * RPW - 1) / (16 * RPW), nsm() * bps16);
                k_gq8<RPW, 2048, T, false, 16, DC><<<grid, 512, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs,
                                                                                             gstride);
                return;
            }
        }
        static const int bps = occupancy(k_gq8<RPW, 2048, T, false, 8, DC>, 256, sm);
        const int grid = std::min((m.nrows + 8 * RPW - 1) / (8 * RPW), nsm() * bps);
        k_gq8<RPW, 2048, T, false, 8, DC><<<grid, 256, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs, gstride);
    }
    // gq8 on NG groups of T tokens at once (6 Dec): blocks (x, 1, group), as many of each group's at once as the SMs hold together,
    // so the groups read the same rows at about the same time (from memory once, the others from L2)
    template <int T, int DC = 0>
    static void gq8z(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale, int acc, const float* gs, int gstride,
                     int NG) {
        if constexpr (DC == 0)
            if (on("i2f")) return gq8z<T, dc_of(T)>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride, NG);
        constexpr int RPW = T == 5 ? 2 : 1;
        const size_t sm = (size_t) T * (2048 + 256) * 4;
        if constexpr (T >= 3) {   // (Q4E_ON=gq8w, as gq8)
            if (on("gq8w")) {
                static const int bps16 = occupancy(k_gq8<RPW, 2048, T, true, 16, DC>, 512, sm);
                const int grid = std::min((m.nrows + 16 * RPW - 1) / (16 * RPW), std::max(1, nsm() * bps16 / NG));
                k_gq8<RPW, 2048, T, true, 16, DC><<<dim3(grid, 1, NG), 512, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale,
                                                                                                       acc, gs, gstride);
                return;
            }
        }
        static const int bps = occupancy(k_gq8<RPW, 2048, T, true, 8, DC>, 256, sm);
        const int grid = std::min((m.nrows + 8 * RPW - 1) / (8 * RPW), std::max(1, nsm() * bps / NG));
        k_gq8<RPW, 2048, T, true, 8, DC><<<dim3(grid, 1, NG), 256, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs, gstride);
    }
    // a window of T tokens as NG equal groups of TN <= TG (0: none); else ZN groups of TB (hc_part's largest parts) and one of ZR
    template <int T>
    struct GqZ {
        static constexpr int NG = T % 2 == 0 && T / 2 <= TG ? 2 : T % 3 == 0 && T / 3 <= TG ? 3 : T % 4 == 0 && T / 4 <= TG ? 4 : 0;
        static constexpr int TN = NG ? T / NG : 1;
        static constexpr int NP = (T + TG - 1) / TG, TB = (T + NP - 1) / NP, ZN = T / TB, ZR = T - ZN * TB;
    };
    static void bq8(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale = 1.f, int acc = 0,
                    const float* gs = nullptr, int gstride = 0) {
        if (!m.q8) throw std::runtime_error("q4e: the window needs Q8_0 here");
        if (((s_T >= 1 && s_T <= 6) || s_T == 8) && m.ncols == 2048 && m.nrows >= 2048 && !s_side && scale == 1.f && !acc && !gs && on("kdense")) {
            with_T([&](auto tt) {   // Q4E_ON=kdense: a block an SM, the rows spread evenly (the same sums)
                // MSVC C2672: inner lambdas must derive their constants from their own parameter types, not capture an outer constexpr
                auto go = [&](auto wpb, auto t) {
                    constexpr int T = decltype(t)::value;
                    constexpr int NG = T <= TG ? 1 : 2, TN = T / NG;
                    constexpr int WPB = decltype(wpb)::value, RPW = 2;
                    const dim3 g(std::min((m.nrows + WPB * RPW - 1) / (WPB * RPW), nsm() / NG), NG);
                    const size_t sm = (size_t) TN * (N + N / 8) * 4;
                    k_w_dense<TN, WPB, RPW, false, dc_of(TN), true><<<g, WPB * 32, sm, kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, nullptr);
                };
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= 6 || T == 8) {
                    // warps a block so that the rows come out in whole turns on 56 SMs: the output matrices' 2,048 (one turn), the attention's 4,608 (two), the
                    // recurrence's 6,176 (two)
                    if (m.nrows <= 56 * 38) go(std::integral_constant<int, 19>{}, tt);
                    else if (m.nrows <= 56 * 84) go(std::integral_constant<int, 21>{}, tt);
                    else go(std::integral_constant<int, 28>{}, tt);
                }
            });
            return;
        }
        if (s_T && m.ncols == 2048) {
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= TG) {
                    gq8<T>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride);
                } else if (GqZ<T>::NG && T >= envn("Q4E_GQ8Z_MIN", 6) && !off("gq8z")) {   // equal groups in one launch (gq8z; the same sums)
                    gq8z<GqZ<T>::TN>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride, GqZ<T>::NG);
                } else if (!GqZ<T>::NG && GqZ<T>::ZN >= 2 && T >= envn("Q4E_GQ8Z_MIN", 6) && !off("gq8z")) {   // 11, 13, 14: ZN groups at once, then the rest
                    if constexpr (!GqZ<T>::NG && GqZ<T>::ZN >= 2 && GqZ<T>::ZR >= 1) {
                        constexpr int t0 = GqZ<T>::ZN * GqZ<T>::TB;
                        gq8z<GqZ<T>::TB>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride, GqZ<T>::ZN);
                        gq8<GqZ<T>::ZR>(kc, m, X + (size_t) t0 * ldx, ldx, Y + (size_t) t0 * ldy, ldy, scale, acc, gs ? gs + (size_t) t0 * gstride : nullptr,
                                        gstride);
                    }
                } else if (T >= envn("Q4E_GQ8P_MIN", 7)) {   // 6 Dec: k_gq8 on even parts of <= TG tokens, as hc_part (the same sums a
                    // token; k_bq8<4, 16, 16> took 161 us a call at T 16: one block an SM and a barrier pair a chunk of 512). po99, ms:
                    // T 7 27.18 -> 26.06, 8 29.13 -> 27.90, 10 37.96 -> 35.59, 12 45.67 -> 43.41, 16 54.24 -> 53.61; T 6 lost 0.8
                    constexpr int NP = HcParts<T>::NP;
                    for (int i = 0, t0 = 0; i < NP; ++i) {
                        const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                        with_n(n, [&](auto nn) {
                            constexpr int TN = decltype(nn)::value;
                            if constexpr (TN <= TG)
                                gq8<TN>(kc, m, X + (size_t) t0 * ldx, ldx, Y + (size_t) t0 * ldy, ldy, scale, acc, gs ? gs + (size_t) t0 * gstride : nullptr,
                                        gstride);
                        });
                        t0 += n;
                    }
                } else {   // k_bq8 (the same sums) with T known
                    if (m.nrows >= 2048)
                        k_bq8<4, 16, T><<<(m.nrows + 31) / 32, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                               scale, acc, gs, gstride);
                    else if (m.nrows >= 512)
                        k_bq8<2, 16, T><<<(m.nrows + 15) / 16, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                               scale, acc, gs, gstride);
                    else
                        k_bq8<1, 16, T><<<(m.nrows + 7) / 8, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                             scale, acc, gs, gstride);
                }
            });
            return;
        }
        const bool small = s_T > 0;
        if (m.ncols % 512 == 0) {
            if (small) {   // T exact (the same sums as any T)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if (m.nrows >= 2048)
                        k_bq8<4, 16, T><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                    else if (m.nrows >= 512)
                        k_bq8<2, 16, T><<<(m.nrows + 15) / 16, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                    else
                        k_bq8<1, 16, T><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                });
            } else if (m.nrows >= 2048)
                k_bq8<4, 16><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
            else if (m.nrows >= 512)
                k_bq8<2, 16><<<(m.nrows + 15) / 16, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
            else
                k_bq8<1, 16><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
        } else if (m.ncols == 256) {
            if (small)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    k_bq8<1, 8, T><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                });
            else
                k_bq8<1, 8><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
        } else {
            throw std::runtime_error("q4e: no window kernel for Q8_0 with " + std::to_string(m.ncols) + " columns");
        }
    }
    static void bf32(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.ncols % KC) throw std::runtime_error("q4e: F32 window matrix columns");
        if (s_T) {   // T exact
            cudaStream_t st = s_side3 ? kc.st3 : s_side ? kc.st2 : kc.st;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if (m.nrows >= 2048) k_bf32<4, T><<<(m.nrows + 31) / 32, 256, 0, st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
                else k_bf32<1, T><<<(m.nrows + 7) / 8, 256, 0, st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
            });
        } else if (m.nrows >= 2048) {
            k_bf32<4><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        } else {
            k_bf32<1><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        }
    }
    // the indexer's projections: BF16 rows by bbf16, F32 rows by bf32 (I1: the same values and sums)
    static void ibf(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.type == T_BF16) bbf16(kc, m, X, ldx, Y, ldy);
        else bf32(kc, m, X, ldx, Y, ldy);
    }
    // bf32's products for a BF16 matrix (k_bbf16: the same values and sums, half the bytes)
    static void bbf16(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.type != T_BF16 || m.ncols % KC) throw std::runtime_error("q4e: a BF16 window matrix");
        const uint16_t* W = (const uint16_t*) m.d;
        if (s_T) {   // (on the indexer's streams when they are on: I1)
            cudaStream_t st = s_side3 ? kc.st3 : s_side ? kc.st2 : kc.st;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if (m.nrows >= 2048) k_bbf16<4, T><<<(m.nrows + 31) / 32, 256, 0, st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
                else k_bbf16<1, T><<<(m.nrows + 7) / 8, 256, 0, st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
            });
        } else if (m.nrows >= 2048) {
            k_bbf16<4><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        } else {
            k_bbf16<1><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        }
    }
    static void w_exchange(const Card& kc) {
        static const bool none = [] { const char* e = std::getenv("Q4E_NOXCHG"); return e && std::string(e) == "1"; }();
        if (none) {   // Q4E_NOXCHG=1: timing only (wrong answers): no exchange, each card's own partials
            CK(cudaMemcpyAsync(kc.w_full, kc.w_part, (size_t) TMAX * N * 4, cudaMemcpyDeviceToDevice, kc.st));
            return;
        }
        k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
        k_w_get<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
    }
    // the exchange, then res += out 2 sigmoid(inject) and the sums of squares (k_w_getc in the exact-T graphs)
    // the small graphs: a weight range prefetched into L2 on the second stream from here on (Q4E_ON=l2 turns it on); joined at
    // the part's end (l2_join), so nothing waits for it before then
    static inline bool s_l2 = false;
    static void l2_side(const Card& kc, const void* p, size_t n) {
        if (!s_T || !p || !on("l2")) return;   // Q4E_ON=l2 (4 Dec: 10.1 against 9.2 ms at T = 1, off by default)
        CK(cudaEventRecord(kc.evf2, kc.st));
        CK(cudaStreamWaitEvent(kc.st2, kc.evf2, 0));
        k_l2<<<64, 256, 0, kc.st2>>>((const char*) p, n);
        CK(cudaEventRecord(kc.evj2, kc.st2));
        s_l2 = true;
    }
    static void l2_join(const Card& kc) {
        if (!s_l2) return;
        CK(cudaStreamWaitEvent(kc.st, kc.evj2, 0));
        s_l2 = false;
    }
    // ---- q4e_exchange.cuh (27 Dec, 404 Engine; card to card only, the same bits). Q4E_ON=xnil: a word is its own flag, the exchange and the combine are one
    // launch (k_w_xc) at every window size. With Q4E_ON=xnil,xfuse the windows of up to 8 tokens have both in the last blocks of the launch that makes the rows
    // (k_gq8x, k_w_moe_down3x): 160 launches a window less
    static bool xn_on(const Card& kc) {
        static const bool none = [] { const char* e = std::getenv("Q4E_NOXCHG"); return e && std::string(e) == "1"; }();
        return kc.x_nil && s_T > 0 && !kc.xt && !none && !skip("combine") && !on("cb") && !on("getc") && !on("getc1") && on("xnil");
    }
    static bool xf_on(const Card& kc) { return xn_on(kc) && s_T <= XPAGE_T && on("xfuse"); }
    // where the next exchange's words start. The slot is fixed in the graph: a window's 80 exchanges take 0, 1, 2, 3, 0 .., the MTP layer's two 0, 1, so
    // whatever graphs follow each other a slot comes again 2 exchanges later at the earliest (q4e_exchange.cuh: why that is enough)
    static size_t xn_slot(const Card& kc) { return (size_t) (kc.xi++ % XR) * TMAX * N; }
    // k_gq8x for tokens t0 .. t0 + NG TT - 1 (gq8's and gq8z's shapes)
    template <int TT, int NG>
    static void gq8x(const Card& kc, const Mat& m, const float* X, int t0, size_t o) {
        constexpr int RPW = TT == 5 ? 2 : 1, WPB = TT >= 3 ? 16 : 8, NT = WPB * 32, RB = WPB * RPW;
        constexpr size_t sm = (size_t) TT * (2048 + 256) * 4;
        static const int bps = occupancy(k_gq8x<RPW, TT, NG, WPB>, NT, sm);
        const int gy = std::min(N / RB, std::max(TT * N / NT, nsm() * bps / NG)), np = N / (gy * RB), rl = gq8x_rl(N - np * gy * RB, gy);
        const size_t rt = (size_t) t0 * N;
        k_gq8x<RPW, TT, NG, WPB><<<dim3(NG, gy), NT, sm, kc.st>>>(m.q8, m.q8d, X + rt, np, rl, kc.o_nil + rt, kc.x_nil + o + rt, kc.r_nil + o + rt,
                                                                  kc.w_res + (size_t) t0 * D, kc.w_li + (size_t) t0 * (LR + HC), kc.w_sqp + t0 * 32);
    }
    // a token mixer's last product (its rows went to w_part) with the exchange and the combine; false: not in this window
    static bool x_dense(const Card& kc, const Mat& m, const float* X) {
        if (!xf_on(kc) || !m.q8 || m.ncols != N || m.nrows != N) return false;
        const size_t o = xn_slot(kc);
        with_T([&](auto tt) {
            constexpr int T = decltype(tt)::value;
            if constexpr (T <= 5) {
                gq8x<T, 1>(kc, m, X, 0, o);
            } else if constexpr (T == 6 || T == 8) {
                gq8x<T / 2, 2>(kc, m, X, 0, o);
            } else if constexpr (T == 7) {
                gq8x<4, 1>(kc, m, X, 0, o);
                gq8x<3, 1>(kc, m, X, 4, o);
            }
        });
        kc.xdone = true;
        return true;
    }
    // Q4E_ON=joint: an exchange with a mixer behind it, its combine and that mixer are one launch, which the next w_hc_mix makes (k_w_joint; windows of up
    // to 8, cards that reach each other's memory). s_part: the part being made; its place in the chain picks the slot. A card each: without graphs the cards
    // take turns a part
    static inline bool s_joint[2] = {false, false};
    static inline int s_part = 0, s_jslot[2] = {0, 0};
    static bool noxchg() {
        static const bool none = [] { const char* e = std::getenv("Q4E_NOXCHG"); return e && std::string(e) == "1"; }();
        return none;
    }
    static bool joint_on(const Card& kc) {   // an exchange with a mixer behind it goes into the joint launch
        return s_T >= 1 && s_T <= 8 && kc.x_fw && !noxchg() && !skip("combine") && !skip("hc") && on("joint") && joint_fits();
    }
    // the joint launch's 56 blocks wait for each other: all must be on the card at once. One an SM (GP100), or two (Q4E_TITAN: k_w_joint's bound, 48 registers a thread; GP102, 30 SMs)
#ifdef Q4E_TITAN
    static constexpr int JLB = 2;   // up's rows behind the second meeting: with 48 registers di's and up's do not fit side by side (Titan Xp, 30 Dec: 3 rows 31.4 us, 34.4 with LB 3)
    static bool joint_fits() {
        static const bool v = [] {
            bool ok = true;
            auto fit = [&](auto tt) {
                constexpr int T = decltype(tt)::value;
                ok = ok && nsm() * occupancy(k_w_joint<T, 0, JLB>, JW * 32, JointT<T>::SM) >= JRG * HC;
            };
            fit(std::integral_constant<int, 1>{}), fit(std::integral_constant<int, 2>{}), fit(std::integral_constant<int, 3>{}), fit(std::integral_constant<int, 4>{});
            fit(std::integral_constant<int, 5>{}), fit(std::integral_constant<int, 6>{}), fit(std::integral_constant<int, 7>{}), fit(std::integral_constant<int, 8>{});
            return ok;
        }();
        return v;
    }
#else
    static constexpr int JLB = 3;
    static bool joint_fits() { return nsm() >= JRG * HC; }
#endif
    // Q4E_ON=leap (28 Dec, q4e_leap.cuh; with joint): the step behind a mixer in the mixer's launch (leapin: the recurrence's and the attention's input matrix, leaprt: the router),
    // the recurrence with its output matrix (leapout, with gdns and its log; leapput: that matrix's rows straight into the other card's slot). leapflow: these launches without meetings
    // (q4e_flow.cuh; not part of "leap"). leapatt, with leapflow: the attention's parts added up and its output matrix in one launch
    static bool leap(const char* what) { return on(what) || (on("leap") && !off(what)); }   // (Q4E_OFF=leapmoe: "leap" without that one)
    static bool flow() { return on("leapflow"); }
    // Q4E_ON=solo (28 Dec, with mix5): the mixers without an exchange in front of them (the first layer's, the one behind PLE, the draft layer's first) and the two in front of a head in
    // k_w_mix5 as well, and the draft layer's last exchange in its mixer's launch
    static bool solo_on(const Card& kc) { return s_T >= 1 && s_T <= MIX5_T && !s_multi && on("solo") && on("mix5") && flow() && leap("leapin") && joint_on(kc) && kc.f_none && nsm() == 56; }
    static inline bool s_rot[2] = {false, false}, s_lrot[2] = {false, false};    // the graph being made has made its rotations (k_w_rot; k_l_rot)
    static inline bool s_sent[2] = {false, false};   // the coming joint launch finds its card's rows sent on already
    static void w_exchange_combine(const Card& kc, const Mat* next = nullptr, bool mixer_next = false) {
        const bool none = noxchg();
        if (kc.xdone) {   // (x_dense, k_w_moe_down3x)
            kc.xdone = false;
            mark(kc, "w_xchg");
            return;
        }
        if (mixer_next && joint_on(kc)) {
            s_joint[kc.c] = true, s_jslot[kc.c] = s_part % XR;
            return;
        }
        if (xn_on(kc)) {   // a page of the other card (8 tokens) a launch
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);
            const size_t o = xn_slot(kc);
            for (int t = 0; t < s_T; t += XPAGE_T) {
                const size_t rt = (size_t) t * N;
                k_w_xc<<<dim3(N / 256, std::min(XPAGE_T, s_T - t)), 256, 0, kc.st>>>(kc.w_part + rt, kc.x_nil + o + rt, kc.r_nil + o + rt, kc.w_res + (size_t) t * D,
                                                                                    kc.w_li + (size_t) t * (LR + HC), kc.w_sqp + t * 32);
            }
            mark(kc, "w_xchg");
            return;
        }
        if (s_T && s_T <= TG && !none && !skip("combine") && on("getc1")) {   // Q4E_ON=getc1: k_w_put + k_w_getc1 (one block; slower, 4 Dec)
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= TG) k_w_getc1<T><<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
            });
            return;
        }
        if (s_T && !none && !skip("combine") && on("getc")) {   // Q4E_ON=getc: k_w_getc (D / 256 x T blocks, slower: 4 Dec)
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            k_w_getc<<<dim3(D / 256, s_T), 256, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.d_gcnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
            return;
        }
        if (none) {
            w_exchange(kc);
        } else if (kc.x_slot8 && s_T >= 1 && s_T <= 3 && !off("xw8")) {
            // 8-byte words in the windows of 1..3 (4 Dec: T = 1 9.04 against 9.24 ms, T = 3 13.95 / 14.07, T = 5 20.73 / 20.50);
            // Q4E_OFF=xw8: the flag and the fence everywhere
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);
            const bool cb_next = mixer_next && s_T <= TG && !skip("combine") && !skip("hc") && on("cb");
            // the exchange and the combine in one kernel at T 1 (5 Dec, the same bits: T 1 8.48-8.55 against 8.64-8.66 ms; at T 2 / 3 one
            // block makes the combine too slowly: +0.17 / +0.64 ms); Q4E_OFF=xc: k_w_xchg8 + k_w_combine
            if (s_T == 1 && !off("xone") && !off("xc") && !skip("combine") && !cb_next) {
                k_w_xchg8c<1><<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.r_slot8, kc.cnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
                mark(kc, "w_xchg");
                return;
            }
            if (!off("xone")) {   // put and get in one kernel (Q4E_OFF=xone: two)
                k_w_xchg8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.r_slot8, kc.cnt, kc.w_full, kc.c, kc.d_T, kc.xt);
            } else {
                k_w_put8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.cnt, kc.d_T);
                k_w_get8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot8, kc.cnt, kc.w_full, kc.c, kc.d_T);
            }
        } else if (s_T && !off("xone")) {
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);
            k_w_xchg<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
        } else {
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);   // the next mixer's di, while k_w_get waits
            k_w_get<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
        }
        mark(kc, "w_xchg");
        // Q4E_ON=cb: the combine inside the next mixer (k_hcA / k_hcB <CB>, the same bits; 4 Dec: slower, every k_hcA block makes
        // its stream's combine: T = 5 21.6 against 20.4 ms)
        if (mixer_next && s_T && s_T <= TG && !none && !skip("combine") && !skip("hc") && on("cb")) {
            s_cb = true;
            return;
        }
        if (!skip("combine")) k_w_combine<<<dim3(D / 256, tg()), 256, 0, kc.st>>>(kc.w_res, kc.w_full, kc.w_li, kc.w_sqp, kc.d_T);
    }
    static inline bool s_cb = false;   // the exchange left its combine to the next mixer (k_hcA / k_hcB <CB>)
    // k_hcA on TT tokens (or NG groups of TT, ZG): 32 warps a block put di's 260 rows on 32 of the 56 blocks (32 rows each), four hold
    // the last 4 and 20 none. Q4E_ON=hca20 (28 Dec): 13 x 4 blocks of 20 warps, 20 rows on each of 52 SMs; the same sums
    template <int TT, bool ZG = false, int DC = 0>   // DC: gq8's (Q4E_ON=i2f)
    static void hca_go(const Card& kc, const float* res, const float* norm, const float* sqp, const Mat& di, float* lip, int gx, int NG = 1) {
        if constexpr (DC == 0)
            if (on("i2f")) return hca_go<TT, ZG, dc_of(TT)>(kc, res, norm, sqp, di, lip, gx, NG);
        const size_t sm = (size_t) TT * (N + N / 8) * 4;
        if (on("hca20"))
            k_hcA<1, TT, false, 20, ZG, false, DC><<<dim3((di.nrows + 19) / 20, HC, NG), 640, sm, kc.st>>>(res, norm, sqp, EPS, di.q8, di.q8d, di.nrows, lip);
        else
            k_hcA<1, TT, false, 32, ZG, false, DC><<<dim3(gx, HC, NG), 1024, sm, kc.st>>>(res, norm, sqp, EPS, di.q8, di.q8d, di.nrows, lip);
    }
    // k_hcB on tokens t0 .. (ZG: on NG groups of TT)
    template <int TT, bool ZG = false, int DC = 0>
    static void hcb_go(const Card& kc, const float* norm, const Mat& up, int t0, int NG = 1) {
        if constexpr (DC == 0)
            if (on("i2f")) return hcb_go<TT, ZG, dc_of(TT)>(kc, norm, up, t0, NG);
        const size_t o = t0;
        k_hcB<TT, 16, false, ZG, false, DC><<<dim3(N / 16, 1, NG), 128, 0, kc.st>>>(kc.w_res + o * D, norm, kc.w_sqp + o * 32, EPS, kc.w_lip + o * (LR + HC),
                                                                                kc.w_li + o * (LR + HC), up.q8, up.q8d, kc.w_mixed + o * N);
    }
    // k_hcA + k_hcB (blocks of 32 warps) on tokens t0 .. t0 + TT - 1 of the window: their sums are every token's own, so a window cut
    // in parts gives the same bits
    template <int TT>
    static void hc_part(const Card& kc, const float* norm, const Mat& di, const Mat& up, int t0) {
        hca_go<TT>(kc, kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, di, kc.w_lip + (size_t) t0 * (LR + HC), 14);
        hcb_go<TT>(kc, norm, up, t0);
    }
    template <int TT>
    static void hca_part(const Card& kc, const float* norm, const Mat& di, int t0) {   // hc_part's k_hcA alone
        hca_go<TT>(kc, kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, di, kc.w_lip + (size_t) t0 * (LR + HC), 14);
    }
    // dn / rn: the step behind this mixer; true: it is in the mixer's launch (Q4E_ON=leap), nothing is left of it to launch
    static bool w_hc_mix(const Card& kc, const float* norm, const Mat& di, const Mat& up, const DenseNext* dn = nullptr, const RouteNext* rn = nullptr) {
        if (s_joint[kc.c]) {
            const bool sent = s_sent[kc.c];
            s_joint[kc.c] = false, s_sent[kc.c] = false;
            const size_t o = (size_t) s_jslot[kc.c] * TMAX * N;
            const JointCall j{kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.w_part, kc.x_fw + o, kc.r_fw + o, kc.c, kc.d_jb, sent,
                              flow() ? kc.f_lip : nullptr, kc.f_rsm, on("mix5") ? kc.f_mix5 : nullptr};
            if (nsm() >= JRG * HC) {   // (their blocks take an SM each)
                if (dn && leap("leapin") && leap_dense(s_T, j, *dn, kc.st)) return true;
                if (rn && leap("leaprt") && leap_route(s_T, j, *rn, kc.st)) return true;
            }
            if (solo_on(kc) && leap_mix(s_T, j, kc.st)) return false;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= 8) {
                    const size_t sm = JointT<T>::SM;
                    const dim3 g(JRG, HC);
                    if (sent) {   // (leapput)
                        k_w_joint<T, 0, JLB, true><<<g, JW * 32, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                                          kc.w_part, kc.x_fw + o, kc.r_fw + o, kc.c, kc.d_jb);
                        return;
                    }
                    k_w_joint<T, 0, JLB><<<g, JW * 32, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                          kc.w_part, kc.x_fw + o, kc.r_fw + o, kc.c, kc.d_jb);
                }
            });
            return false;
        }
        const bool cb = s_cb;
        s_cb = false;
        if (solo_on(kc) && !cb && !rn && di.q8 && up.q8) {
            const JointCall j{kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.f_none, nullptr, (unsigned*) kc.f_none, kc.c, kc.d_jb, false,
                              kc.f_lip, kc.f_rsm, kc.f_mix5};
            if (dn && leap_dense(s_T, j, *dn, kc.st)) return true;
            if (leap_mix(s_T, j, kc.st)) return false;
        }
        // Q4E_ON=hcm (28 Dec, 404 Engine; the same bits): both halves in one launch, 52 blocks of 20 rows, an SM each. hcm2: its loops unrolled and up's
        // rows asked for earlier (tools/sim: 1 - 2 us a mixer less)
        if (s_T && s_T <= TS && !cb && (on("hcm") || on("hcm2")) && di.q8 && up.q8 && di.nrows <= 260 && nsm() >= 13 * HC) {
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= TS) {
                    constexpr int RW = HcM<T>::RW;
                    if (on("hcm2"))
                        k_hcM<T, RW, RW == 1 ? 4 : 2, RW == 1 ? 2 : 1, 2, 2, 1><<<dim3(13, HC), HcM<T>::TH, 0, kc.st>>>(
                            kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, up.q8, up.q8d, kc.w_lip, kc.w_li, kc.w_mixed, kc.d_hmc);
                    else
                        k_hcM<T><<<dim3(13, HC), HcM<T>::TH, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, up.q8, up.q8d, kc.w_lip, kc.w_li,
                                                                         kc.w_mixed, kc.d_hmc);
                }
            });
            return false;
        }
        if (s_T > TG && s_T <= TS && !cb && !off("hcz") && s_T >= envn("Q4E_HCZ_MIN", 6)) {   // 6 Dec: a window of NG equal groups (GqZ):
            // k_hcA and k_hcB each one launch over the groups (blockIdx.z), the groups reading di / up at about the same time (the same
            // bits as the parts; Q4E_OFF=hcz)
            bool done = false;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T > TG && GqZ<T>::NG > 0) {
                    constexpr int TN = GqZ<T>::TN, NG = GqZ<T>::NG;
                    hca_go<TN, true>(kc, kc.w_res, norm, kc.w_sqp, di, kc.w_lip, (di.nrows + 31) / 32, NG);
                    hcb_go<TN, true>(kc, norm, up, 0, NG);
                    done = true;
                } else if constexpr (T > TG && GqZ<T>::ZN >= 2 && GqZ<T>::ZR >= 1) {   // 11, 13, 14: ZN groups of TB at once, then the rest
                    constexpr int TB = GqZ<T>::TB, ZN = GqZ<T>::ZN, ZR = GqZ<T>::ZR, t0 = ZN * TB;
                    hca_go<TB, true>(kc, kc.w_res, norm, kc.w_sqp, di, kc.w_lip, (di.nrows + 31) / 32, ZN);
                    hca_part<ZR>(kc, norm, di, t0);
                    hcb_go<TB, true>(kc, norm, up, 0, ZN);
                    hcb_go<ZR>(kc, norm, up, t0);
                    done = true;
                }
            });
            if (done) return false;
        }
        if (s_T > TG && s_T <= TS && !cb && !off("hcp")) {   // 6 Dec: k_hcAP + k_hcBP, the parts below as passes of one launch each
            // (the same bits; Q4E_OFF=hcp: the parts). po99: k_hcAP up to Q4E_HCPA_MAX (8; T 6 / 7 -0.3 / -0.4 ms, from 10 +0.2),
            // k_hcBP up to Q4E_HCPB_MAX (7: 145-189 registers a thread; T 7 -0.8 ms, T 16 +4.7)
            const bool pa = s_T <= envn("Q4E_HCPA_MAX", 8), pb = s_T <= envn("Q4E_HCPB_MAX", 7);
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T > TG) {
                    constexpr int NP = HcParts<T>::NP;
                    if (pa) {
                        const size_t sm = (size_t) HcParts<T>::PM * (N + N / 8) * 4;
                        k_hcAP<T><<<dim3((di.nrows + 31) / 32, HC), 1024, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                    } else {
                        for (int i = 0, t0 = 0; i < NP; ++i) {
                            const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                            with_n(n, [&](auto nn) {
                                constexpr int TN = decltype(nn)::value;
                                if constexpr (TN <= TG) hca_part<TN>(kc, norm, di, t0);
                            });
                            t0 += n;
                        }
                    }
                    if (pb) {
                        k_hcBP<T><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    } else {
                        for (int i = 0, t0 = 0; i < NP; ++i) {
                            const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                            with_n(n, [&](auto nn) {
                                constexpr int TN = decltype(nn)::value;
                                if constexpr (TN <= TG)
                                    k_hcB<TN, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS,
                                                                             kc.w_lip + (size_t) t0 * (LR + HC), kc.w_li + (size_t) t0 * (LR + HC), up.q8,
                                                                             up.q8d, kc.w_mixed + (size_t) t0 * N);
                            });
                            t0 += n;
                        }
                    }
                }
            });
            return false;
        }
        if (s_T > TG && s_T <= TS && !cb && !off("hcparts")) {   // windows of TG + 1 .. TS in even parts of <= TG (Q4E_OFF=hcparts)
            const int np = (s_T + TG - 1) / TG, base = s_T / np, rem = s_T % np;
            // k_hcA in the parts (its x is T x 9 KB of shared memory), then one k_hcB over the whole window: up read once, not once
            // a part (5 Dec, the same bits: each token's sums are its own; after TK-P100's look at the big windows); Q4E_ON=hcbone (5 Dec:
            // slower, T 16 58.1 against 56.7 ms, T 12 50.2 / 46.8: one block's 16 tokens are too much work a thread)
            // Q4E_HCB_MAX=b (6..16): k_hcB in its own even parts of <= b tokens (up read T / b times instead of T / 5)
            static const int hb = [] { const char* v = std::getenv("Q4E_HCB_MAX"); return v ? std::max(1, std::min(TS, std::atoi(v))) : TG; }();
            const bool bone = on("hcbone"), bsplit = !bone && hb > TG, aonly = bone || bsplit;
            for (int i = 0, t0 = 0; i < np; ++i) {
                const int n = base + (i < rem);
                switch (n) {
                    case 1: aonly ? hca_part<1>(kc, norm, di, t0) : hc_part<1>(kc, norm, di, up, t0); break;
                    case 2: aonly ? hca_part<2>(kc, norm, di, t0) : hc_part<2>(kc, norm, di, up, t0); break;
                    case 3: aonly ? hca_part<3>(kc, norm, di, t0) : hc_part<3>(kc, norm, di, up, t0); break;
                    case 4: aonly ? hca_part<4>(kc, norm, di, t0) : hc_part<4>(kc, norm, di, up, t0); break;
                    default: aonly ? hca_part<5>(kc, norm, di, t0) : hc_part<5>(kc, norm, di, up, t0); break;
                }
                t0 += n;
            }
            if (bsplit) {
                const int nb = (s_T + hb - 1) / hb, bb = s_T / nb, br = s_T % nb;
                for (int i = 0, t0 = 0; i < nb; ++i) {
                    const int n = bb + (i < br);
                    with_n(n, [&](auto tt) {
                        constexpr int TT = decltype(tt)::value;
                        k_hcB<TT, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS,
                                                                 kc.w_lip + (size_t) t0 * (LR + HC), kc.w_li + (size_t) t0 * (LR + HC), up.q8, up.q8d,
                                                                 kc.w_mixed + (size_t) t0 * N);
                    });
                    t0 += n;
                }
            }
            if (bone)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T > TG)
                        k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                });
            return false;
        }
        if (s_T && s_T <= TG) {   // k_hcA + k_hcB: the same bits as below (mb_hc.cu, 4 Dec: 31 -> 20 us at T = 1, 55 -> 37 at T = 4)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value, RA = T == 3 ? 2 : 1;
                if constexpr (T <= TG) {
                    const size_t sm = (size_t) T * (N + N / 8) * 4;
                    static const int bps = occupancy(k_hcA<RA, T>, 256, sm);
                    const int full = (di.nrows + 8 * RA - 1) / (8 * RA);
                    const int gx = T >= 4 ? std::min(full, std::max(1, nsm() * bps / HC)) : full;
                    if (cb) {
                        static const int bpc = occupancy(k_hcA<RA, T, true>, 256, sm);
                        const int gxc = T >= 4 ? std::min(full, std::max(1, nsm() * bpc / HC)) : full;
                        k_hcA<RA, T, true><<<dim3(gxc, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip,
                                                                               kc.w_full, kc.w_li, kc.w_sqp, kc.w_injp);
                        k_hcB<T, 16, true><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                                      kc.w_full, kc.w_injp);
                    } else if (on("hclo")) {   // Q4E_ON=hclo: k_hcA's last block makes silu(li) once (4 Dec: no faster)
                        k_hcA<RA, T><<<dim3(gx, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, nullptr,
                                                                        nullptr, nullptr, nullptr, kc.d_hcnt, kc.w_lo, kc.w_li);
                        k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                                nullptr, nullptr, kc.w_lo);
                    } else if ((T >= 2 || on("hca32t1") || on("hca20")) && !off("hca32")) {   // Q4E_ON=hca32t1: these blocks at T 1 too   // blocks of 32 warps, 14 a stream (mb_hc, 4 Dec: T = 5 23.5 -> 15.4 us)
                        hca_go<T>(kc, kc.w_res, norm, kc.w_sqp, di, kc.w_lip, 14);
                        hcb_go<T>(kc, norm, up, 0);
                    } else {
                        if (on("i2f"))
                            k_hcA<RA, T, false, 8, false, false, dc_of(T)><<<dim3(gx, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows,
                                                                                                          kc.w_lip);
                        else
                            k_hcA<RA, T><<<dim3(gx, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                        hcb_go<T>(kc, norm, up, 0);
                    }
                }
            });
            return false;
        }
        if (cb) throw std::runtime_error("q4e: a combine left to a mixer without k_hcA");
        k_w_xn<<<dim3(D / 256, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, kc.w_xn, kc.w_rs, EPS, kc.d_T);
        // li: the 4 streams' columns apart (4 x more blocks, rows of N), then added in order
        if (s_T) {   // the windows of TG + 1 .. TS: T known
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                k_bq8<1, 16, T><<<dim3((di.nrows + 7) / 8, HC), 256, 0, kc.st>>>(di.q8, di.q8d, N, kc.w_xn, D, kc.w_lip, LR + HC, di.nrows, kc.d_T,
                                                                                  1.f / HC, 0, nullptr, 0, D, (size_t) TMAX * (LR + HC));
                k_w_lisum<<<8, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, di.nrows, kc.d_T);
                k_w_hc2c<T><<<N / 32, 256, 0, kc.st>>>(kc.w_res, norm, kc.w_rs, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.d_T);
            });
            return false;
        }
        k_bq8<1, 16><<<dim3((di.nrows + 7) / 8, HC), 256, 0, kc.st>>>(di.q8, di.q8d, N, kc.w_xn, D, kc.w_lip, LR + HC, di.nrows, kc.d_T, 1.f / HC, 0,
                                                                       nullptr, 0, D, (size_t) TMAX * (LR + HC));
        k_w_lisum<<<8, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, di.nrows, kc.d_T);
        k_w_hc2c<<<N / 32, 256, 0, kc.st>>>(kc.w_res, norm, kc.w_rs, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.d_T);
        return false;
    }
    // Q4E_SKIP=moe,shared,route,gdn,attn,head,hc,combine: timing only (wrong answers), those pieces left out of the window graphs
    // Q4E_OFF=getc,gdn,shdown: the small graphs without that fused kernel (the same bits either way)
    // the lists as they are now: Q4E_ON / Q4E_OFF, and what a line of Q4E_SWEEP adds to them (read where a graph is made or a kernel is launched)
    static std::string& sw_on() { static std::string v = [] { const char* e = std::getenv("Q4E_ON"); return std::string(e ? e : ""); }(); return v; }
    static std::string& sw_off() { static std::string v = [] { const char* e = std::getenv("Q4E_OFF"); return std::string(e ? e : ""); }(); return v; }
    // a name in a list, or NAME@A-B: only for windows of A to B rows (28 Dec)
    static bool in_list(const std::string& v, const char* what) {
        const size_t n = std::strlen(what);
        for (size_t i = 0; i < v.size();) {
            const size_t j = std::min(v.find(',', i), v.size());
            if (j - i >= n && v.compare(i, n, what) == 0) {
                int a = 0, b = 0;
                if (j - i == n) return true;
                if (v[i + n] == '@' && std::sscanf(v.c_str() + i + n + 1, "%d-%d", &a, &b) == 2 && s_T >= a && s_T <= b) return true;
            }
            i = j + 1;
        }
        return false;
    }
    static bool off(const char* what) { return in_list(sw_off(), what); }
    // 8 Dec: the exact levers measured faster are on by default (DEF_ON; Q4E_OFF=name turns one off), Q4E_ON lists the others
    static constexpr const char* DEF_ON = "scorep,kvrows,selfast,msel,mscore,nosync,dwave,rbf,gq8w,a3p";
    static bool on(const char* what) {
        static const std::string def = DEF_ON;
        return in_list(sw_on(), what) || (in_list(def, what) && !off(what));
    }
    // the per-token kernels' rows of blocks: TMAX (a block past T returns), or with Q4E_ON=tgrid (7 Dec, P1) a graph of exactly T
    // rows launches T (an exact T graph: 480 empty blocks of k_w_combine less at T 1 .. 30 at T 15, 80 times a window). The same
    // blocks do the work: the same bits
    static int tg() { return s_T && on("tgrid") ? s_T : TMAX; }
    static int envn(const char* name, int def) {   // an integer setting read where a graph is made
        const char* v = std::getenv(name);
        return v ? std::atoi(v) : def;
    }
    // the windows of one conversation keep the recurrence's states by a log (k_w_gdn_s<T, true>, k_gdn_replay), not by snapshots
    // (Q4E_ON=gdns: the kernel; Q4E_OFF=gdnlog: with snapshots all the same). T: the window's rows, for commit(), which runs after it
    static bool gdn_log(const Card& kc, int T = -1) {
        const int was = s_T;
        if (T >= 0) s_T = T;
        const bool v = kc.g_xw && s_T && !off("gdn") && on("gdns") && !off("gdnlog");
        s_T = was;
        return v;
    }
    static bool skip(const char* what) {   // (read where a graph is made: a line of Q4E_SWEEP may set it)
        const char* e = std::getenv("Q4E_SKIP");
        return e && *e && in_list(e, what);
    }
    // Q4E_ON=qhead (28 Dec 2026, 404 Engine; q4e_head.cuh): the winner by a pass over 4 bits a weight and the file's weights for the few rows left. The logits themselves are made when somebody asks
    static inline bool s_hout = false;
    static bool qhead_ok(const Card& kc, int T) { return T >= 1 && T <= 5 && nsm() == 56 && kc.x_fw && kc.hq.P && on("qhead") && on("khead") && !kc.out.q8 && kc.out.type == T_Q6_K; }
    void head_copies() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (nsm() != 56 || !on("qhead") || !kc.x_fw || kc.out.q8 || kc.out.type != T_Q6_K) continue;
            if (!kc.hq.P) {
                kc.hq = head_copy(kc.out.d, VOCAB / 2, nullptr, false, kc.st);
                CK(cudaMalloc(&kc.hq_w, HEAD_WORDS * 4));
                CK(cudaMalloc(&kc.hdq_w, HEAD_WORDS * 4));
                CK(cudaMalloc(&kc.w_hx, 5 * N * 4));
                head_reset(kc.hq_w), head_reset(kc.hdq_w);
            }
            if (!kc.hdq.P && kc.dout.d && !kc.dout.q8 && kc.dout.type == T_Q6_K && kc.d_dids) kc.hdq = head_copy(kc.dout.d, kc.nd, kc.d_dids, true, kc.st);
        }
        for (int c = 0; c < 2; ++c) k[c].hq_o = k[c ^ 1].hq_w, k[c].hdq_o = k[c ^ 1].hdq_w;
        CK(cudaSetDevice(k[0].dev));
    }
    int hx_T = 0;            // the last window's rows whose logits do not exist (w_hx has what they are made of)
    bool want_lg = false;    // this reply's host reads logits: the whole head at once
    void main_head(Card& kc, int T, bool full) {   // behind a window's graph that has no head
        CK(cudaSetDevice(kc.dev));
        const int M = VOCAB / 2;
        const HeadCall h{kc.hq, kc.out.d, kc.c * M, kc.w_mixed, kc.w_am, kc.w_hx, kc.hq_w, kc.hq_o, kc.d_hbest, kc.d_hdone, kc.d_pos, couple(kc) ? (const void*) kc.d_nk : (const void*) kc.f_none};
        if (!full && head_go(T, h, false, kc.st)) return;
        s_T = T;
        with_T([&](auto tt) {
            constexpr int TN = decltype(tt)::value;
            if constexpr (TN <= 5) {
                const dim3 g(nsm(), 1);
                const size_t sm = (size_t) TN * (N / 64) * 68 * 4;
                if (couple(kc)) k_w_head_n<TN><<<g, 640, sm, kc.st>>>(kc.out.d, kc.w_mixed, N, kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_hbest, kc.d_hdone, kc.d_pos, kc.d_nk);
                else k_w_head<TN><<<g, 640, sm, kc.st>>>(kc.out.d, kc.w_mixed, N, kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_hbest, kc.d_hdone);
            }
        });
    }
    void need_logits(bool keep = true) {   // before anybody reads w_logits
        if (!hx_T) return;
        const int was = s_T, T = hx_T, M = VOCAB / 2;
        hx_T = 0, want_lg = want_lg || keep, s_T = T;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            with_T([&](auto tt) {
                constexpr int TN = decltype(tt)::value;
                if constexpr (TN <= 5) k_w_head<TN><<<dim3(nsm(), 1), 640, (size_t) TN * (N / 64) * 68 * 4, kc.st>>>(kc.out.d, kc.w_hx, N, kc.w_logits, M, M, kc.c * M, kc.w_am + TMAX, kc.d_hbest, kc.d_hdone);
            });
        }
        s_T = was;
        sync();
        CK(cudaSetDevice(k[0].dev));
    }
    static void enqueue_wpart(const Card& kc, int p, const Layer* Lover = nullptr) {
        s_part = p;
        const dim3 g32(D / 256, tg());
        if (p == 0) {
            kc.xi = 0;
            s_rot[kc.c] = s_lrot[kc.c] = false;
            mark(kc, "start");
            k_w_init<<<g32, 256, 0, kc.st>>>(kc.w_emb, kc.w_res, kc.w_sqp, kc.d_T);
            return;
        }
        if (p == NPART - 1) {
            if (!skip("hc")) w_hc_mix(kc, kc.head_norm, kc.head_down, kc.head_up);
            mark(kc, "w_hc_mix");
            const int M = VOCAB / 2;
            if (skip("head")) return;
            if (s_hout && qhead_ok(kc, s_T)) return;   // (Q4E_ON=qhead: main_head launches it behind the graph)
            if (!kc.out.q8 && kc.out.type == T_Q6_K && s_T >= 1 && s_T <= 8 && on("khead")) {   // Q4E_ON=khead: the logits and their argmax in one launch
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T <= 8) {
                        constexpr int NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG;   // (7: two groups of 4, the eighth row is nobody's)
                        const dim3 g(nsm() / NG, NG);
                        const size_t sm = (size_t) TN * (N / 64) * 68 * 4;
                        if (couple(kc)) k_w_head_n<TN><<<g, 640, sm, kc.st>>>(kc.out.d, kc.w_mixed, N, kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_hbest, kc.d_hdone, kc.d_pos, kc.d_nk);
                        else k_w_head<TN><<<g, 640, sm, kc.st>>>(kc.out.d, kc.w_mixed, N, kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_hbest, kc.d_hdone);
                    }
                });
                mark(kc, "w_head");
                return;
            }
            if (kc.out.q8)   // a Q8_0 head (UD-Q5_K_XL): the window's Q8_0 product
                bq8(kc, kc.out, kc.w_mixed, N, kc.w_logits, M);
            else if (s_T >= 3 && !off("bkexact"))   // 5 Dec: the exact T from 3 on (T 3 / 5 -0.07 / -0.2 ms); T 1 lost 0.09 ms with it
                with_T([&](auto tt) {   // T exact: G x T sums a lane (Q4E_OFF=bkexact: room for 8)
                    constexpr int T = decltype(tt)::value;
                    k_bk<T_Q6_K, 4, T><<<(M + 127) / 128, 256, 0, kc.st>>>(kc.out.d, kc.out.rb, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
                });
            else if (s_T && s_T <= 8)
                k_bk<T_Q6_K, 4, 8><<<(M + 127) / 128, 256, 0, kc.st>>>(kc.out.d, kc.out.rb, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
            else k_bk<T_Q6_K, 4><<<(M + 127) / 128, 256, 0, kc.st>>>(kc.out.d, kc.out.rb, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
            k_w_argmax<<<tg(), 1024, 0, kc.st>>>(kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_T);
            mark(kc, "w_head");
            return;
        }
        const int il = (p - 1) / 2;
        const Layer& L = Lover ? *Lover : kc.L[il];
        if ((p - 1) % 2 == 0) {
            if (L.ple && s_T >= 1 && s_T <= 8 && !s_multi && L.ple_key.type == T_BF16 && L.ple_value.type == T_BF16 && on("kple")) {   // Q4E_ON=kple: 3 launches, not 8
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T <= 8) {
                        constexpr int NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG;
                        const dim3 g(nsm() / NG, NG), gn(HC, T);
                        const size_t sm = (size_t) TN * (N + N / 8) * 4;
                        k_w_ple_p<TN><<<g, 608, sm, kc.st>>>((const uint16_t*) L.ple_key.d, (const uint16_t*) L.ple_value.d, kc.w_ple, kc.w_pk, D, kc.w_pv, N);
                        k_w_ple_n<<<gn, 256, 0, kc.st>>>(kc.w_pk, kc.w_res, kc.w_pv, L.ple_nk, L.ple_nq, L.ple_nc, kc.w_pg, kc.w_pgn, EPS);
                        k_w_ple_c<T><<<D / 256, 256, 0, kc.st>>>(kc.w_pgn, L.ple_conv, L.ple_hist, kc.w_pg, kc.w_res, kc.w_sqp, L.snapP, kc.d_snap);
                    }
                });
            } else if (L.ple) {
                // the BF16 rows read as they are (5 Dec; the same bits; Q4E_OFF=pbf: the F32 copies)
                if (L.ple_key.type == T_BF16 && L.ple_value.type == T_BF16 && (!off("pbf") || !L.ple_key_f.d)) {
                    bbf16(kc, L.ple_key, kc.w_ple, N, kc.w_pk, D);
                    bbf16(kc, L.ple_value, kc.w_ple, N, kc.w_pv, N);
                } else {
                    bf32(kc, L.ple_key_f, kc.w_ple, N, kc.w_pk, D);
                    bf32(kc, L.ple_value_f, kc.w_ple, N, kc.w_pv, N);
                }
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pk, L.ple_nk, kc.w_pkn, EPS, kc.d_T);
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_res, L.ple_nq, kc.w_pqn, EPS, kc.d_T);
                k_w_ple_gate<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pkn, kc.w_pqn, kc.w_pv, kc.w_pg, kc.d_T);
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pg, L.ple_nc, kc.w_pgn, EPS, kc.d_T);
                if (s_multi)   // each slot's rows over its history (blocks y: the layout's entries)
                    k_w_ple_conv<true><<<dim3(D / 256, kc.nsl), 256, 0, kc.st>>>(kc.w_pgn, L.ple_conv, nullptr, kc.w_pg, kc.w_res, kc.d_T, L.snapP, kc.d_snap,
                                                                            mtab(kc), kc.d_sp + (size_t) il * kc.nsl);
                else
                    k_w_ple_conv<<<D / 256, 256, 0, kc.st>>>(kc.w_pgn, L.ple_conv, L.ple_hist, kc.w_pg, kc.w_res, kc.d_T, L.snapP, kc.d_snap);
                k_w_part<<<g32, 256, 0, kc.st>>>(kc.w_res, kc.w_sqp, kc.d_T);
            }
            mark(kc, "w_ple");
            bool in_done = false;   // the input matrix went with the mixer (Q4E_ON=leapin)
            if (!skip("hc")) {
                const Mat& im = L.attn ? L.wqkv : L.qkvzba;
                const DenseNext dn{im.q8, im.q8d, L.attn ? kc.w_qkv : kc.w_qkvz, L.attn ? 4608 : 6176, im.nrows};
                in_done = w_hc_mix(kc, L.hca_norm, L.hca_di, L.hca_up, im.q8 && im.ncols == N && !s_multi ? &dn : nullptr);
            }
            if (s_d2 && !Lover && s_d2->tap_of(il) >= 0) s_d2->enqueue_tap(kc.c, s_d2->tap_of(il), kc.w_mixed, s_T ? s_T : TMAX, kc.st);
            mark(kc, "w_hc_mix");
            if (!L.attn) {
                if (!in_done) bq8(kc, L.qkvzba, kc.w_mixed, N, kc.w_qkvz, 6176);
                mark(kc, "w_gdn_in");
                const bool gdnf = s_T && !off("gdn") && !s_multi;
                float *const stS = L.S, *const stN = L.snapS;   // where the states are, and the other buffer (k_w_rec: the other way round when d_snap[1] says so)
                if (s_multi && !skip("gdn"))   // each slot's rows over its state and conv (blocks y: the layout's entries; T: at most)
                    with_T([&](auto tt) {
                        constexpr int T = decltype(tt)::value;
                        k_w_gdn<T, 96, true><<<dim3(16, kc.nsl), 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, nullptr, L.snapC, nullptr, L.dt_bias, L.ssm_a,
                                                                               L.ssm_norm, kc.w_go, 16, EPS, stN, kc.d_snap, mtab(kc),
                                                                               kc.d_sp + (size_t) il * kc.nsl);
                    });
                bool out_done = false;   // Q4E_ON=leapout: k_w_gdn_out, the rows sent on when the joint launch comes next (leapput)
                if (gdnf && !skip("gdn") && !skip("moe") && gdn_log(kc) && leap("leapout") && L.ssm_out.q8 && L.ssm_out.nrows == N && L.ssm_out.ncols == N && nsm() >= 56) {
                    const bool put = joint_on(kc) && leap("leapput");
                    const GdnCall g{kc.w_qkvz, L.conv_w, L.conv_st, L.snapC, stS, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go, EPS, stN, kc.d_snap, kc.g_xw, kc.g_xn, L.ssm_out.q8,
                                    L.ssm_out.q8d, kc.w_part, N, put ? kc.x_fw + (size_t) (s_part % XR) * TMAX * N : nullptr, kc.d_gb, flow() ? kc.g_ox : nullptr,
                                    kc.g_gf, on("rec") && s_T >= 2 && s_T <= 5 && put && flow() ? kc.g_or : nullptr, kc.g_gr};
                    s_nrec += g.oc != nullptr;
                    out_done = leap_gdn_out(s_T, g, kc.st);
                    if (out_done) s_sent[kc.c] = put;
                }
                if (!out_done) l2_side(kc, L.ssm_out.q8, (size_t) L.ssm_out.nrows * L.ssm_out.ncols);   // while the recurrence runs on 16 blocks
                if (gdnf && !out_done && !skip("gdn"))   // k_w_gdn: conv + recurrence in one kernel, the same bits
                    with_T([&](auto tt) {
                        constexpr int T = decltype(tt)::value;
                        if (gdn_log(kc))   // 27 Dec: half a head an SM, 32 SMs, the same bits (Q4E_ON=gdns; Q4E_OFF=gdnlog: with k_w_gdn's snapshots)
                            k_w_gdn_s<T, true><<<GS_BLOCKS, GS_THREADS, 0, kc.st>>>(kc.w_qkvz, L.conv_w, L.conv_st, L.snapC, stS, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go,
                                                                                    EPS, stN, kc.d_snap, kc.g_xw, kc.g_xn);
                        else if (kc.g_xw && on("gdns"))
                            k_w_gdn_s<T><<<GS_BLOCKS, GS_THREADS, 0, kc.st>>>(kc.w_qkvz, L.conv_w, L.conv_st, L.snapC, stS, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go, EPS,
                                                                              stN, kc.d_snap, kc.g_xw, kc.g_xn);
                        else if (!off("gdnsm"))   // 96 of the state column's rows in registers, 32 in shared memory (Q4E_OFF=gdnsm: all 128)
                            k_w_gdn<T, 96><<<16, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, L.snapC, stS, L.dt_bias, L.ssm_a, L.ssm_norm,
                                                                  kc.w_go, 16, EPS, stN, kc.d_snap);
                        else
                            k_w_gdn<T><<<16, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, L.snapC, stS, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go,
                                                              16, EPS, stN, kc.d_snap);
                    });
                if (!gdnf && !s_multi && !skip("gdn")) k_w_gdn_conv<<<32, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, kc.w_cy, EPS, kc.d_T, L.snapC, kc.d_snap);
                if (!gdnf && !s_multi && !skip("gdn")) k_w_gdn_core<<<16, 128, 0, kc.st>>>(L.S, L.S, kc.w_cy, kc.w_qkvz, 6176, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go, 16, EPS, kc.d_T,
                                                    L.snapS, kc.d_snap);
                mark(kc, "w_gdn_core");
                if (!out_done && !x_dense(kc, L.ssm_out, kc.w_go)) bq8(kc, L.ssm_out, kc.w_go, 2048, kc.w_part, N);
                mark(kc, "w_gdn_out");
            } else {
                // two tiers: the window's blocks' slots (k_kv_claim) on a third stream beside the projections, joined before attn_prep
                // (6 Dec: one warp in line before it; with the cache the identity it only looks; Q4E_OFF=claimside: in line)
                const bool cside = L.kt.bt && !skip("attn") && !s_multi && !off("claimside");
                if (cside) {
                    CK(cudaEventRecord(kc.evf4, kc.st));
                    CK(cudaStreamWaitEvent(kc.st3, kc.evf4, 0));
                    k_kv_claim<<<1, 32, 0, kc.st3>>>(L.Kc, L.Vc, L.kt, kc.d_pos, kc.d_T);
                    CK(cudaEventRecord(kc.evj4, kc.st3));
                }
                const bool qsa = L.idx_k.d && !off("qsa") && !off("attn3");
                // QSA's keys always; its q and each token's positions in the long graphs (dense up to 2051). In the small graphs on the
                // second stream beside the attention's projections (Q4E_OFF=idxside: in line): joined before k_w_attn3 (long graphs) or
                // before the exchange (the keys are for the next windows)
                // Q4E_ON=lqsa (28 Dec, 404 Engine; the same bits): in the long graphs of one conversation in one tier the norms and scores, the lists and the attention's parts are three launches
                // made for a P100 (q4e_long.hpp), in line behind both projections: no second stream
                const bool lqsa = qsa && s_long && !s_multi && L.idx_qk.d && !off("i1") && !skip("attn") && s_T >= 1 && s_T <= LONG_T && !L.kt.bt && MAXPOS / 4 <= LONG_NV && nsm() >= 56 &&
                                  !off("attn3") && !skip("a3") && !skip("iscore") && !skip("isel") && !(g_scd.path && kc.dev == g_scd.dev) && on("lqsa");
                const bool iside = qsa && !skip("attn") && s_T && !s_multi && !off("idxside") && !lqsa;
                // Q4E_ON=idxpar (off by default): in the long graphs the keys (their projection and k_idx_kp) on the third stream beside
                // the q's projection and k_idx_prep on the second, joined before the scores (the same kernels and values)
                // I1 (7 Dec; Q4E_OFF=i1: as before): in the long graphs of one conversation the indexer's q and keys from one BF16
                // projection (k_bbf16 over idx_qk's 640 rows) and their norms and RoPE in one launch (k_idx_kpq): two launches instead
                // of four on the indexer's chain, half the bytes (the same values)
                const bool fuse = qsa && s_long && !s_multi && L.idx_qk.d && !off("i1") && !skip("attn");
                const bool ipar = iside && s_long && on("idxpar") && !fuse;
                // Q4E_PROF=2: the indexer's steps where it runs in line
                auto imark = [&](const char* n) { if (!iside) fmark(kc, n); };
                if (lqsa) ibf(kc, L.idx_qk, kc.w_mixed, N, kc.w_iqkk, IDX_H * IDX_D + IDX_D);
                else if (qsa && !skip("attn")) {
                    cudaStream_t ist = iside ? kc.st2 : kc.st;
                    // Q4E_ON=ifirst (8 Dec, off by default): I1's projection on the main stream before the fork, alone on the card, then the
                    // rest of the chain beside the q k v projection (nvprof, 36k: it started ~15 us after the q k v projection had taken the
                    // SMs and took 15 / 33 us at T 1 / 2 beside it, while the main stream then waited ~56 us for the selection). The same
                    // kernels and values
                    const bool ifirst = fuse && iside && on("ifirst");
                    if (ifirst) ibf(kc, L.idx_qk, kc.w_mixed, N, kc.w_iqkk, IDX_H * IDX_D + IDX_D);
                    if (iside) {
                        CK(cudaEventRecord(kc.evf3, kc.st));
                        CK(cudaStreamWaitEvent(kc.st2, kc.evf3, 0));
                        s_side = true;
                    }
                    if (ipar) {
                        CK(cudaStreamWaitEvent(kc.st3, kc.evf3, 0));
                        s_side3 = true;
                    }
                    if (fuse) {
                        if (!ifirst) ibf(kc, L.idx_qk, kc.w_mixed, N, kc.w_iqkk, IDX_H * IDX_D + IDX_D);
                        imark("i:kproj");
                        k_idx_kpq<<<dim3(IDX_H + 1, s_T ? s_T : TMAX), IDX_D, 0, ist>>>(kc.w_iqkk, IDX_H * IDX_D + IDX_D, L.idx_qn, L.idx_kn, kc.d_pos,
                                                                                        ROPE_BASE, EPS, kc.w_iq, L.Kraw, L.Kpool, kc.d_T);
                        imark("i:kp");
                    } else {
                        ibf(kc, L.idx_k, kc.w_mixed, N, kc.w_ik, IDX_D);
                        imark("i:kproj");
                    }
                    if (s_multi) {   // each row's keys, q and selection at its slot's position (the scores of a slot's rows from one read of its keys)
                        ibf(kc, L.idx_q, kc.w_mixed, N, kc.w_iqk, IDX_H * IDX_D);
                        const MTab* mt = mtab(kc);
                        const SPtr* sp = kc.d_sp + (size_t) (Lover ? NL : il) * kc.nsl;
                        k_idx_kp<true><<<s_T, IDX_D, 0, kc.st>>>(kc.w_ik, L.idx_kn, kc.d_pos, ROPE_BASE, EPS, nullptr, nullptr, kc.d_T, mt, sp);
                        k_idx_prep<true><<<dim3(IDX_H, s_T), IDX_D, 0, kc.st>>>(kc.w_iqk, L.idx_qn, kc.d_pos, ROPE_BASE, EPS, kc.w_iq, kc.d_T, mt, sp);
                        // Q4E_ON=mscore (7 Dec, step 4): k_idx_score_p<T, true> (the next tile in flight, scorep's; the same scores)
                        if (!(on("mscore") && idx_score_pm(s_T, kc.w_iq, kc.w_isc, MAXPOS / 4, kc.nsl, mt, sp, kc.st)))
                            k_idx_score_w<true><<<dim3(std::max(MAXPOS / 256 / kc.nsl, 1), kc.nsl), 256, (size_t) TMAX * IDX_H * IDX_D * 4, kc.st>>>(
                                kc.w_iq, nullptr, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, nullptr, mt, sp);
                        // Q4E_ON=msel (7 Dec, step 4): k_idx_selq's three passes from registers (SELR=2's, the same lists) for rows of
                        // up to SELR_MAX visible blocks, the cap from the deepest a row can be (slot 0's context); else k_idx_sel
                        // (a deeper slot 0, 768k: its rows past SELR_MAX in a second launch of k_idx_sel, which skips the others)
                        const int vmax = MAXPOS / 4;
                        if (on("msel") && vmax <= 1024 * 16)
                            k_idx_selq<16, true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt);
                        else if (on("msel")) {
                            k_idx_selq<32, true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, SELR_MAX + 1, mt);
                            if (vmax > SELR_MAX)
                                k_idx_sel<true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt, SELR_MAX + 1);
                        } else
                            k_idx_sel<true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt);
                    } else {
                        if (!fuse) {
                            k_idx_kp<<<s_T ? s_T : TMAX, IDX_D, 0, ipar ? kc.st3 : ist>>>(kc.w_ik, L.idx_kn, kc.d_pos, ROPE_BASE, EPS, L.Kraw, L.Kpool, kc.d_T);
                            imark("i:kp");
                        }
                        if (ipar) {
                            s_side3 = false;
                            CK(cudaEventRecord(kc.evj5, kc.st3));
                        }
                        if (s_long) {
                            if (!fuse) {
                                ibf(kc, L.idx_q, kc.w_mixed, N, kc.w_iqk, IDX_H * IDX_D);
                                imark("i:qproj");
                                k_idx_prep<<<dim3(IDX_H, s_T ? s_T : TMAX), IDX_D, 0, ist>>>(kc.w_iqk, L.idx_qn, kc.d_pos, ROPE_BASE, EPS, kc.w_iq, kc.d_T);
                                imark("i:prep");
                            }
                            if (ipar) CK(cudaStreamWaitEvent(kc.st2, kc.evj5, 0));   // the scores read this window's keys
                            // the keys read once a window (k_idx_score_w, the same scores; Q4E_OFF=idxw: once a token).
                            // Q4E_IDX_GRID=n (off by default): over a grid of n blocks instead of MAXPOS / 256, of which all past the
                            // visible tiles only start and return (a block holds 25 to 41 KB of shared memory: one or two run on an SM
                            // at once, so 112 blocks already fill the card)
                            const int ig = envn("Q4E_IDX_GRID", 0);
                            if (skip("iscore"))   // (timing only, 8 Dec: Q4E_SKIP=iscore / isel / a3, the depth's parts in the graphs)
                                ;
                            else if (off("idxw"))
                                k_idx_score<<<dim3(MAXPOS / 256, s_T ? s_T : TMAX), 256, 0, ist>>>(kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T);
                            // Q4E_ON=scorep (off by default): windows of 1 .. 8 tokens with k_idx_score_p (its next tile in flight; the same scores)
                            else if (on("scorep") && idx_score_p(s_T, kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, bound_on() ? kc.selb.gm : nullptr,
                                                                 MAXPOS / 256, ist))
                                ;
                            else if (ig > 0)
                                k_idx_score_w<false, true><<<std::min(ig, MAXPOS / 256), 256, (size_t) (s_T ? s_T : TMAX) * IDX_H * IDX_D * 4, ist>>>(
                                    kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, bound_on() ? kc.selb.gm : nullptr);
                            else
                                k_idx_score_w<<<MAXPOS / 256, 256, (size_t) (s_T ? s_T : TMAX) * IDX_H * IDX_D * 4, ist>>>(kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc,
                                                                                                                  MAXPOS / 4, kc.d_T,
                                                                                                                  bound_on() ? kc.selb.gm : nullptr);
                            imark("i:score");
                            // the one-block selection: k_idx_sel, with Q4E_SELR=1 k_idx_selr (idx_sel1; the same lists)
                            if (skip("isel"))
                                ;
                            else if (off("selmb")) {   // one block a token (Q4E_OFF=selmb)
                                idx_sel1(s_T ? s_T : TMAX, ist, kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, MAXPOS / 4);
                            } else {   // tokens before sel_deep() blocks one block each, deeper ones over many blocks (the same selection)
                                idx_sel1(s_T ? s_T : TMAX, ist, kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, kc.selb.deep, MAXPOS / 4);
                                const dim3 gs(SEL_NB, s_T ? s_T : TMAX);
                                if (skip("deep"))   // (timing only, 8 Dec: the deep path's launches, which return at once before sel_deep())
                                    ;
                                else if (bound_on() && !off("idxw"))   // from the score kernel's group maxima (k_sel_bound: the same lists)
                                    k_sel_bound<<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.selb.gm, MAXPOS / 4 / SEL_G, kc.d_pos, kc.d_T, kc.selb);
                                else {
                                    k_sel_hist<<<gs, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, kc.selb);
                                    k_sel_cand<<<gs, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, kc.selb);
                                }
                                // Q4E_ON=selfast (off by default): the lists written from a bitmap of the taken blocks (the same lists)
                                if (skip("deep"))
                                    ;
                                else if (on("selfast"))
                                    k_sel_fin<true><<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, kc.selb);
                                else
                                    k_sel_fin<<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, kc.selb);
                            }
                            imark("i:sel");
                            if (g_scd.path && kc.dev == g_scd.dev)
                                k_sc_dump<<<s_T ? s_T : TMAX, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, Lover ? NL : il, g_scd.h, g_scd.cnt,
                                                                            g_scd.nrec, g_scd.rec, g_scd.from);
                        }
                    }
                    if (iside) {
                        s_side = false;
                        CK(cudaEventRecord(kc.evj3, kc.st2));
                    }
                }
                if (!in_done) bq8(kc, L.wqkv, kc.w_mixed, N, kc.w_qkv, 4608);
                fmark(kc, "a:qkv");
                l2_side(kc, L.wo.q8, (size_t) L.wo.nrows * L.wo.ncols);   // while the attention runs on 8 blocks a token
                // Q4E_ON=att1 (28 Dec, 404 Engine; the same bits): every key read, one tier: q, k and the parts in one launch (q4e_attn1.cuh)
                const bool att1 = s_T >= 1 && s_T <= 8 && !s_multi && !(qsa && s_long) && !L.kt.bt && !off("attn3") && !skip("a3") && nsm() >= 56 && on("att1");
                // several conversations: each row's slot's K / V (slot 0's: the Layer's, its two tiers too; its rows come first)
                const MTab* mt = s_multi ? mtab(kc) : nullptr;
                const SPtr* msp = s_multi ? kc.d_sp + (size_t) (Lover ? NL : il) * kc.nsl : nullptr;
                if (!skip("attn") && s_multi) {
                    if (kc.slot_tiers) k_kv_claim_mt<<<TMAX, 32, 0, kc.st>>>(mt, msp);   // every slot's window blocks
                    k_w_attn_prep<true><<<dim3(9, s_T), 256, 0, kc.st>>>(kc.w_qkv, L.q_norm, L.k_norm, nullptr, nullptr, kc.d_pos, ROPE_BASE, EPS, kc.d_T, L.kt,
                                                                   mt, msp);
                } else if (!skip("attn")) {
                    if (cside) CK(cudaStreamWaitEvent(kc.st, kc.evj4, 0));
                    else if (L.kt.bt) k_kv_claim<<<1, 32, 0, kc.st>>>(L.Kc, L.Vc, L.kt, kc.d_pos, kc.d_T);   // two tiers: the blocks' slots first
                    fmark(kc, "a:claim");
                    if (att1) {
                        if (!s_rot[kc.c]) k_w_rot<<<1, 32 * s_T, 0, kc.st>>>(kc.d_pos, ROPE_BASE, kc.w_rot);
                        s_rot[kc.c] = true;
                        with_T([&](auto tt) {
                            constexpr int T = decltype(tt)::value;
                            if constexpr (T <= 8)
                                k_w_att1<T><<<dim3(ATT_G, A1<T>::NG), A1<T>::NT, 0, kc.st>>>(kc.w_qkv, L.q_norm, L.k_norm, kc.w_rot, L.Kc, L.Vc, kc.d_pos, EPS, 1.f / 16.f, kc.w_apart);
                        });
                    } else if (lqsa) {
                        float2* rot = kc.w_rot + 8 * 32;   // (k_w_rot's are the first 8 rows)
                        if (!s_lrot[kc.c]) k_l_rot<<<1, 32 * (s_T + 3), 0, kc.st>>>(kc.d_pos, ROPE_BASE, rot);
                        s_lrot[kc.c] = true;
                        long_att(s_T, {kc.w_iqkk, kc.w_qkv, L.idx_qn, L.idx_kn, L.q_norm, L.k_norm, L.Kraw, L.Kpool, L.Kc, L.Vc, rot, kc.d_pos, EPS, 1.f / 16.f, kc.w_isc, MAXPOS / 4, kc.w_pl, kc.w_pln,
                                       kc.w_apart}, kc.st);
                    } else
                        k_w_attn_prep<<<dim3(9, tg()), 256, 0, kc.st>>>(kc.w_qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, kc.d_pos, ROPE_BASE, EPS, kc.d_T, L.kt);
                    fmark(kc, "a:prep");
                }
                const bool sel = qsa && s_long;
                bool wo_done = false;   // Q4E_ON=leapatt (with leapflow): the parts' sum and wo in one launch
                if (iside && sel) CK(cudaStreamWaitEvent(kc.st, kc.evj3, 0));
                if (!skip("attn") && s_multi) {   // each row over its slot's K / V and its selection
                    int* pl = qsa ? kc.w_pl : nullptr;
                    int* pln = qsa ? kc.w_pln : nullptr;
                    // every slot's rows: the selected blocks into its cache first, as one conversation's windows do
                    auto fill = [&] {
                        if (!kc.slot_tiers || !qsa || skip("fill")) return;
                        k_kv_fill_mt<<<TMAX, 1024, 0, kc.st>>>(mt, msp, pl, pln, QSA_PL, kv_fill_max());
                        if (kv_copy_on()) k_kv_copy_mt<<<dim3(16, TMAX), 256, 0, kc.st>>>(mt, msp);
                    };
                    if (kv_first()) fill();
                    if (on("a3p") && att_kh())
                        k_w_attn3p<false, true><<<dim3(ATT_G, s_T), 256, 0, kc.st>>>(kc.w_qkv, nullptr, nullptr, kc.d_pos, pl, pln, QSA_PL, 1.f / 16.f,
                                                                                    kc.w_apart, kc.d_T, L.kt, mt, msp);
                    else
                        w_attn3<true>(dim3(ATT_G, s_T), kc.st, kc.w_qkv, nullptr, nullptr, kc.d_pos, pl, pln, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, L.kt,
                                      mt, msp);
                    k_w_attn3c<true><<<dim3(8, s_T), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, pl, pln, kc.w_qkv, kc.w_att, kc.d_T, mt);
                    if (!kv_first()) fill();
                } else if (!skip("attn") && !off("attn3")) {   // k_w_attn3: the 8 heads together, tiles of 32 positions over the blocks
                    // two tiers: the selected blocks read from host memory into the cache (the next windows mostly pick the same); with
                    // Q4E_KV_FIRST (default; 5 Dec) before this window's attention, which then reads them from the card once
                    // instead of from host memory for every token that picked them (the same rows: the same sums)
                    // Q4E_ON=kvrows (6 Dec, off by default; the same bits): past the identity the fill, when it runs first, leaves every
                    // row of the lists resolved (the card's row or host memory's), and the attention reads the card's rows as in one
                    // tier instead of looking each one up in the block table (131k lookups a token)
                    KvTier akt = L.kt;
                    if (on("kvrows") && sel && L.kt.bt && kv_first()) akt.rl = kc.w_rl;
                    auto fill = [&] {
                        if (!L.kt.bt || !sel || skip("fill")) return;   // (Q4E_SKIP=fill: timing only, 8 Dec)
                        k_kv_fill<<<1, 1024, 0, kc.st>>>(L.Kc, L.Vc, akt, kc.w_pl, kc.w_pln, QSA_PL, kc.d_T, kv_fill_max());
                        if (L.kt.fl) k_kv_copy<<<32, 256, 0, kc.st>>>(L.Kc, L.Vc, L.kt);
                    };
                    if (kv_first()) fill();
                    fmark(kc, "a:fill");   // with the indexer on the second stream the wait for it too
                    // Q4E_ON=a3p (8 Dec, off by default): k_w_attn3p, the next tile's rows loaded while the current one is summed (the same parts)
                    if (skip("a3") || att1 || lqsa)
                        ;
                    else if (on("a3p") && att_kh())
                        k_w_attn3p<false><<<dim3(ATT_G, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_qkv, L.Kc, L.Vc, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                        sel ? kc.w_pln : nullptr, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, akt);
                    else
                        w_attn3(dim3(ATT_G, s_T ? s_T : TMAX), kc.st, kc.w_qkv, L.Kc, L.Vc, kc.d_pos, sel ? kc.w_pl : nullptr,
                                sel ? kc.w_pln : nullptr, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, akt);
                    fmark(kc, "a:attn");
                    if (skip("a3"))
                        ;
                    else if (flow() && s_T >= 1 && s_T <= 8 && on("leapatt") && L.wo.q8 && L.wo.nrows == N && L.wo.ncols == N && nsm() >= 56) {
                        const bool put = joint_on(kc) && leap("leapput");
                        const AttCall a{kc.w_apart, kc.d_pos, sel ? kc.w_pl : nullptr, sel ? kc.w_pln : nullptr, kc.w_qkv, kc.g_ox, L.wo.q8, L.wo.q8d, kc.w_part, N,
                                        put ? kc.x_fw + (size_t) (s_part % XR) * TMAX * N : nullptr, kc.g_gf};
                        wo_done = leap_att_out(s_T, a, kc.st);
                        s_sent[kc.c] = put;
                    } else if (off("a3cs"))
                        k_w_attn3c<false, false><<<dim3(8, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                            sel ? kc.w_pln : nullptr, kc.w_qkv, kc.w_att, kc.d_T);
                    else
                        k_w_attn3c<<<dim3(8, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                 sel ? kc.w_pln : nullptr, kc.w_qkv, kc.w_att, kc.d_T);
                    if (!kv_first()) fill();
                    fmark(kc, "a:c");
                } else if (!skip("attn")) {
                    k_w_attn<<<dim3(8, TMAX), 256, 0, kc.st>>>(kc.w_qkv, L.Kc, L.Vc, kc.d_pos, DENSE_MAX, 1.f / 16.f, kc.w_sc, kc.w_att, kc.d_T);
                }
                if (!wo_done && !x_dense(kc, L.wo, kc.w_att)) bq8(kc, L.wo, kc.w_att, 2048, kc.w_part, N);
                if (iside && !sel) CK(cudaStreamWaitEvent(kc.st, kc.evj3, 0));
                mark(kc, "w_attn");
            }
            w_exchange_combine(kc, &L.hcf_di, true);   // the MoE half starts with its mixer
            l2_join(kc);
        } else {
            bool rt_done = false;   // the router and the shared expert's gate | up went with the mixer (Q4E_ON=leaprt)
            if (!skip("hc")) {
                const RouteNext rn{L.router_bf, L.sh_gu.q8, L.sh_gu.q8d, kc.w_rlog + NEXP, NEXP + 1, kc.l_nil, kc.w_sel, kc.w_wsel, kc.w_shh};
                rt_done = w_hc_mix(kc, L.hcf_norm, L.hcf_di, L.hcf_up, nullptr, L.router_bf && L.sh_gu.q8 && !skip("route") && !skip("shared") ? &rn : nullptr);
            }
            mark(kc, "w_hc_mix");
            // the shared expert's gate|up and swiglu on the second stream, beside the router and the routed experts (small graphs;
            // its down stays after the experts' down, so the sums are the same)
            static const bool side_on = [] { const char* e = std::getenv("Q4E_SIDE"); return !e || std::string(e) != "0"; }();
            static const int rw = [] { const char* v = std::getenv("Q4E_ROUTER_W"); return v ? std::atoi(v) : 0; }();
            const bool krouter = s_T && s_T <= TG;
            // the windows of up to TG: the router and the shared expert's gate|up + swiglu in one kernel, no second stream (5 Dec;
            // the same bits; Q4E_OFF=rsh: k_router and the second stream)
            // Q4E_ON=routerw (27 Dec, 404 Engine; the same bits): one launch for windows of Q4E_ROUTERW_MIN (4) to 8 tokens too: k_router_w, 54 blocks, one an SM
            const bool rww = !rt_done && s_T >= std::max(1, envn("Q4E_ROUTERW_MIN", 4)) && s_T <= 8 && rw != 4 && L.router_bf && L.sh_gu.q8 && !skip("route") &&
                             !skip("shared") && on("routerw");
            const bool rsh = rt_done || rww || (krouter && s_T <= 3 && rw != 4 && !skip("route") && !skip("shared") && !off("rsh"));   // 1..3: two blocks an SM
            const bool side = side_on && s_T > 0 && !skip("shared") && !rsh;
            if (rt_done)
                ;
            else if (rww)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    static_assert(NEXP + 1 == RW_ROWS && FFH == RW_FH, "k_router_w: 256 experts, 256 shared rows");
                    if constexpr (T <= 8)
                        k_router_w<T><<<RW_BLOCKS, 256, RwX<T>::SM, kc.st>>>(L.router_bf, kc.w_mixed, kc.w_rlog + NEXP, NEXP + 1, kc.l_nil, kc.w_sel, kc.w_wsel,
                                                                             L.sh_gu.q8, L.sh_gu.q8d, kc.w_shh);
                });
            else if (rsh)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T <= TG) {
                        const size_t sm = (size_t) T * (2048 + 256) * 4;
                        // a warp pair a router row (65 blocks of 4 rows, the same sums; Q4E_ON=rpair; 5 Dec: no faster than a warp a row,
                        // 33 blocks of 8: T 1 8.42-8.45 both, T 2 10.56 against 10.54)
                        // Q4E_ON=rt / rt1 (28 Dec, 404 Engine; q4e_turbo.cuh, the same bits): half the code to fetch; rt1: the shared rows' chunks in a loop too
                        if (L.router_bf && (on("rt") || on("rt1"))) {
                            static_assert(NEXP == 256 && FFH == 256, "k_router_t: 256 experts, 256 shared rows");
                            if (on("rt1"))
                                k_router_t<T, true, true, 1><<<(NEXP + 1 + 7) / 8 + FFH / 8, 256, sm, kc.st>>>(L.router_bf, kc.w_mixed, kc.w_rlog, kc.d_rcnt, kc.w_sel, kc.w_wsel,
                                                                                                               L.sh_gu.q8, L.sh_gu.q8d, kc.w_shh);
                            else
                                k_router_t<T, true, true, 4><<<(NEXP + 1 + 7) / 8 + FFH / 8, 256, sm, kc.st>>>(L.router_bf, kc.w_mixed, kc.w_rlog, kc.d_rcnt, kc.w_sel, kc.w_wsel,
                                                                                                               L.sh_gu.q8, L.sh_gu.q8d, kc.w_shh);
                        } else if (on("rpair")) {
                            const int rb = (NEXP + 1 + 3) / 4;
                            k_router_sh<T, 4><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d,
                                                                                FFH, kc.w_shh);
                        } else {
                            const int rb = (NEXP + 1 + 7) / 8;
                            // Q4E_ON=rbf: the router's BF16 rows when the layer has them (the same sums).
                            // Two plain calls, not a nested generic lambda: MSVC does not accept a constexpr
                            // captured from an enclosing lambda as a template argument (error C2672); gcc does.
                            if (L.router_bf) {
                                k_router_sh<T, 8, true><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router_bf,
                                                                                       kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel,
                                                                                       kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d, FFH, kc.w_shh);
                            } else {
                                k_router_sh<T, 8, false><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router.d,
                                                                                       kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel,
                                                                                       kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d, FFH, kc.w_shh);
                            }
                        }
                    }
                });
            if (side) {
                CK(cudaEventRecord(kc.evf, kc.st));
                CK(cudaStreamWaitEvent(kc.st2, kc.evf, 0));
                s_side = true;
                bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                s_side = false;
                k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st2>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                CK(cudaEventRecord(kc.evj, kc.st2));
            }
            if (krouter && !rsh && !skip("route"))   // k_router: the same bits as k_bf32 + k_route3
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    // Q4E_ROUTER_W=4: 4 warps (rows) a block; 8 by default (one wave of blocks even with T x 8 KB of x each; 5 Dec: T 5
                    // 18.98 against 19.94 ms, T 4 16.38 / 16.68, T 1 8.78 / 8.83)
                    if constexpr (T <= TG) {
                        if (rw != 4 && L.router_bf)   // (Q4E_ON=rbf)
                            k_router<T, 8, true><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router_bf, kc.w_mixed, N, kc.w_rlog,
                                                                                       NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                        else if (rw != 4)
                            k_router<T, 8><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                 NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                        else
                            k_router<T, 4><<<(NEXP + 1 + 3) / 4, 128, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                 NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                    }
                });
            // the windows of TG + 1 .. Q4E_ROUTERP_MAX (8): k_routerP, k_bf32's sums and the picks in one kernel (6 Dec, the same bits;
            // po99: T 6..8 -0.4..-0.5 ms; from 10 on +0.2..+0.5: 128 registers at T 16)
            const bool krp = !rsh && !krouter && s_T > TG && s_T <= std::min(TS, envn("Q4E_ROUTERP_MAX", 8)) && L.router.type == T_F32;
            if (krp && !skip("route"))
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T > TG)
                        k_routerP<T><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1,
                                                                          kc.d_rcnt, kc.w_sel, kc.w_wsel);
                });
            if (!krouter && !krp && !rsh && !skip("route")) bf32(kc, L.router, kc.w_mixed, N, kc.w_rlog, NEXP + 1);
            if (!krouter && !krp && !rsh && !skip("route")) k_route3<<<tg(), 32, 0, kc.st>>>(kc.w_rlog, NEXP + 1, kc.w_sel, kc.w_wsel);   // rows past T: harmless picks
            mark(kc, "w_route");
            if (kc.w_seldump && !Lover)
                CK(cudaMemcpyAsync(kc.w_seldump + (size_t) il * TMAX * TOPK, kc.w_sel, TMAX * TOPK * sizeof(int), cudaMemcpyDeviceToDevice, kc.st));
            bool moe_done = false;   // Q4E_ON=leapmoe: the experts' gate | up and down (with the shared expert's down) in one launch; with leapflow and moem an expert that several tokens have picked is read once
            if (rsh && !skip("moe") && !skip("shared") && !off("shdown") && leap("leapmoe")) {
                const MoeCall m{L.gu_type, L.d_type, L.gate_e, L.up_e, L.down_e, kc.w_sel, kc.w_wsel, kc.w_mixed, kc.w_h, kc.w_part, L.sh_down.q8, L.sh_down.q8d, kc.w_shh,
                                kc.w_rlog + NEXP, NEXP + 1, kc.d_mcnt, kc.d_gb + 1, flow() ? kc.m_hx : nullptr, kc.m_mf, on("moem"), on("moez") ? kc.m_hz : nullptr, kc.m_mz};
                moe_done = L.sh_down.q8 && leap_moe(s_T, m, nsm(), kc.st);
            }
            if (!skip("moe") && !moe_done) dispatch_exp(L.gu_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY)) {
                    // the row groups of a token cut to the blocks that fit on the card at once (each block loops over its groups: no
                    // second wave of a few blocks; 126 registers, 2 blocks an SM at RPW 2); Q4E_OFF=moewave: the full grid
                    auto gy = [&](auto kern, int rpw) {
                        const int bps = occupancy(kern, 256, 0);
                        const int full = blocks_for(TOPK * FFH, rpw);
                        // only the big windows gain (5 Dec: T 8 31.5 against 32.1 ms, T 16 58.9 / 60.3; T 3..5 lost 0.2-0.5 ms)
                        // Q4E_MOEWAVE_T: the least window with the capped grid (7 since 6 Dec, po99: T 7 27.18 -> 26.54 ms; at 6 T 6 lost 0.6)
                        const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                        return off("moewave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                    };
                    if (!q6t(TY) && s_T >= 6 && on("moee")) {   // big windows: jobs, each row decoded once (k_w_moe_gue: the same bits)
                        if constexpr (!q6t(TY)) {
                            k_moe_jobs<<<1, TMAX * TOPK, 0, kc.st>>>(kc.w_sel, s_T * TOPK, kc.j_exp, kc.j_n, kc.j_p, kc.j_num);
                            k_w_sx<<<s_T, N / 32, 0, kc.st>>>(kc.w_mixed, kc.w_sx, kc.d_T);
                            k_w_moe_gue<TY><<<dim3(s_T * TOPK, FFH / 8), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n, kc.j_p,
                                                                                         kc.j_num, kc.w_mixed, kc.w_sx, kc.w_h, FFH);
                        }
                    } else if (s_T >= 6 && on("moejobs")) {   // the big windows: an expert read once for up to MJ of its tokens (5 Dec, the
                        // same sums a token; after TK-P100's FNX_ROUTE_SPLIT; Q4E_ON=moejobs; 5 Dec: slower, T 16 60.9 against 58.2 ms,
                        // T 8 32.8 / 30.9: a job's block holds an SM with 36 KB and stages its tokens for each of 16 row groups)
                        k_moe_jobs<<<1, TMAX * TOPK, 0, kc.st>>>(kc.w_sel, s_T * TOPK, kc.j_exp, kc.j_n, kc.j_p, kc.j_num);
                        if (TY == T_Q5_K)
                            k_w_moe_guj<TY, 1><<<dim3(s_T * TOPK, (FFH + 7) / 8), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n,
                                                                                                kc.j_p, kc.j_num, kc.w_mixed, kc.w_h, FFH);
                        else
                            k_w_moe_guj<TY, 2><<<dim3(s_T * TOPK, (FFH + 15) / 16), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n,
                                                                                                 kc.j_p, kc.j_num, kc.w_mixed, kc.w_h, FFH);
                    } else if (s_T && s_T <= 8 && (TY == T_Q4_K || TY == T_Q5_K) && (on("moet") || on("moetg"))) {   // Q4E_ON=moet (28 Dec, 404 Engine; the same bits;
                        // moetg: gate | up alone, moetd: down alone, moetd5 / moetd6: down of Q5_K / Q6_K alone)
                        if constexpr (TY == T_Q4_K || TY == T_Q5_K)
                            k_moe_gu_t<TY><<<nsm(), 512, 0, kc.st>>>(L.gate_e, L.up_e, kc.w_sel, kc.w_mixed, kc.w_h, s_T, xp_inv(s_T), kc.d_mcnt);
                    } else if (s_T && TY == T_Q5_K)   // k_w_moe_gu3, the same bits; a row a warp for Q5_K (mb_moe.cu, 4 Dec: 28.3 -> 23.2 us at T = 1)
                        k_w_moe_gu3<TY, 1><<<dim3(s_T, gy(k_w_moe_gu3<TY, 1>, 1)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                                 kc.w_mixed, kc.w_h, FFH);
                    else if (s_T)
                        k_w_moe_gu3<TY, 2><<<dim3(s_T, gy(k_w_moe_gu3<TY, 2>, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                                 kc.w_mixed, kc.w_h, FFH);
                    else
                        k_w_moe_gu<TY><<<dim3(TMAX, blocks_for(TOPK * FFH, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                             kc.w_mixed, kc.w_h, FFH, 2, kc.d_T);
                } else if (s_T) {   // IQ3_S / IQ4_XS (UD-Q3_K_XL): k_w_moe_gu3's rows, the grid capped as the K-quants' from Q4E_MOEWAVE_T;
                    // Q4E_IQ_RPW=1|2|4 rows a warp (default: 1 in windows of one token, 2 in bigger ones; 12 Dec, two P100: T 1 8.32 /
                    // 8.44 ms with 1 / 2, T 16 49.15 / 47.87; 4 spills), IQ3_S's grid in shared memory unless Q4E_OFF=iqsmem (the same
                    // bits every way: 32 of 32 files)
                    static const int iqe = [] { const char* v = std::getenv("Q4E_IQ_RPW"); const int r = v ? std::atoi(v) : 0; return r == 1 || r == 2 || r == 4 ? r : 0; }();
                    const int iqr = iqe ? iqe : (s_T == 1 ? 1 : 2);
                    const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                    const bool gs = !off("iqsmem");
                    auto go = [&](auto kern, int rpw) {
                        const int bps = occupancy(kern, 256, 0);
                        const int full = blocks_for(TOPK * FFH, rpw);
                        const int gyn = off("moewave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                        kern<<<dim3(s_T, gyn), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel, kc.w_mixed, kc.w_h, FFH);
                    };
                    if (iqr == 1) gs ? go(k_w_moe_gu3<TY, 1, true>, 1) : go(k_w_moe_gu3<TY, 1, false>, 1);
                    else if (iqr == 4) gs ? go(k_w_moe_gu3<TY, 4, true>, 4) : go(k_w_moe_gu3<TY, 4, false>, 4);
                    else gs ? go(k_w_moe_gu3<TY, 2, true>, 2) : go(k_w_moe_gu3<TY, 2, false>, 2);
                } else {   // the T-agnostic graph: the same sums a token (iq_qdot)
                    k_w_moe_gu<TY><<<dim3(TMAX, blocks_for(TOPK * FFH, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                         kc.w_mixed, kc.w_h, FFH, 2, kc.d_T);
                }
            });
            mark(kc, "w_moe_gu");
            // the small graphs: no k_w_zero, the shared expert's down inside k_w_moe_down3 (after the second stream's gate|up)
            const bool fused = s_T && !skip("moe") && !skip("shared") && !off("shdown");
            if (!fused) k_w_zero<<<dim3(N / 256, tg()), 256, 0, kc.st>>>(kc.w_part, N, kc.d_T);
            if (fused) {
                if (side) {
                    CK(cudaStreamWaitEvent(kc.st, kc.evj, 0));
                } else if (!rsh) {
                    bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                    k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                }
            }
            if (!skip("moe") && !moe_done) dispatch_dn(L.d_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY) || TY == T_IQ3_S || TY == T_IQ4_XS) {   // IQ: UD-Q2_K_XL's down experts
                    // Q4E_ON=dwave (7 Dec, P1b): windows of Q4E_MOEWAVE_T (7) and more cap the row groups to the blocks that fit at once,
                    // as k_w_moe_gu3's (each block loops over its groups: no second wave)
                    auto dgy = [&](auto kern) {
                        const int bps = occupancy(kern, 256, 0);
                        const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                        const int full = blocks_for(N, 2);
                        return !on("dwave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                    };
                    if (s_T && s_T <= 8 && (TY == T_Q6_KX || TY == T_Q5_K) && (on("moet") || on("moetd") || on(TY == T_Q5_K ? "moetd5" : "moetd6"))) {   // (goes before xfuse: the exchange is a launch of its own then)
                        if constexpr (TY == T_Q6_KX || TY == T_Q5_K) {
                            if (fused)
                                k_moe_down_t<TY, true><<<nsm(), 512, 0, kc.st>>>(L.down_e, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, L.sh_down.q8, L.sh_down.q8d, kc.w_shh,
                                                                                 kc.w_rlog + NEXP, NEXP + 1, s_T, xp_inv(s_T), kc.d_mcnt);
                            else
                                k_moe_down_t<TY, false><<<nsm(), 512, 0, kc.st>>>(L.down_e, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, nullptr, nullptr, nullptr, nullptr, 0,
                                                                                  s_T, xp_inv(s_T), kc.d_mcnt);
                        }
                    } else if (fused && xf_on(kc)) {   // with the exchange and the combine in its last blocks
                        const size_t o = xn_slot(kc);
                        k_w_moe_down3x<TY, 2><<<dim3(s_T, dgy(k_w_moe_down3x<TY, 2>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, L.sh_down.q8, L.sh_down.q8d, kc.w_shh, kc.w_rlog + NEXP, NEXP + 1, kc.o_nil,
                            kc.x_nil + o, kc.r_nil + o, kc.w_res, kc.w_li, kc.w_sqp);
                        kc.xdone = true;
                    } else if (fused)   // k_w_moe_down3: the same bits
                        k_w_moe_down3<TY, 2, true><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, true>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, L.sh_down.q8, L.sh_down.q8d, kc.w_shh, kc.w_rlog + NEXP,
                            NEXP + 1);
                    else if (s_T)
                        k_w_moe_down3<TY, 2, false><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, false>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, nullptr, nullptr, nullptr, nullptr, 0);
                    else
                        k_w_moe_down<TY><<<dim3(TMAX, blocks_for(N, 2)), 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h,
                                                                                         kc.w_part, 2, kc.d_T);
                } else
                    throw std::runtime_error("q4e: window experts must be K-quants");
            });
            mark(kc, "w_moe_down");
            if (!skip("shared") && !fused) {
                if (side) {
                    CK(cudaStreamWaitEvent(kc.st, kc.evj, 0));
                } else if (!rsh) {
                    bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                    k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                }
                bq8(kc, L.sh_down, kc.w_shh, FFH, kc.w_part, N, 1.f, 1, kc.w_rlog + NEXP, NEXP + 1);
            }
            mark(kc, "w_shared");
            // the next part starts with its mixer, but for PLE's layer (PLE reads res first) and the MTP layer (m_out copies res first)
            w_exchange_combine(kc, Lover ? &kc.hh_down : il + 1 < NL ? &kc.L[il + 1].hca_di : &kc.head_down,
                               Lover ? solo_on(kc) : il + 1 >= NL || !kc.L[il + 1].ple);
            l2_join(kc);
        }
    }
    // ---- conversation slots (the windows of several conversations; one conversation runs the graphs above, unchanged)
    int nslot = 1;
    std::vector<int> sctx{MAXPOS};         // slot s's positions (slot 0: MAXPOS; the extra slots' can differ, Q4E_SLOT_CTX)
    int scap(int s) const { return s == 0 ? MAXPOS : sctx[(size_t) s]; }
    std::vector<std::vector<int>> shist;   // slot s >= 1's tokens (slot 0's: hist)
    std::vector<int>& slot_hist(int s) { return s == 0 ? hist : shist[s]; }
    const std::vector<int>& slot_hist(int s) const { return s == 0 ? hist : shist[s]; }
    // an extra slot s's bytes on a card as alloc_kv planned it (its planned card cache and tiers if host-tiered, or its K/V
    // for ctx positions on the cards, the indexer's pooled keys, the recurrent states, the picture table)
    size_t slot_bytes(int s, int ctx) const {
        if (s > 0 && (int) slot_host.size() > s && slot_host[(size_t) s]) {
            const bool ph = (int) slot_pool_host.size() > s && slot_pool_host[(size_t) s];
            return extra_fixed_bytes(ctx, !ph, true) + tier_fixed_meta_bytes(ctx) + tier_cache_bytes(slot_cache[(size_t) s]);
        }
        return extra_fixed_bytes(ctx, true, false) + (size_t) ctx * kv_per;
    }
    // n slots, extra slot s with K/V for slot_ctx_of(ctxs, s) positions (slot 0: the Layer fields, the two tiers' when K/V has them;
    // the others on the cards, or in two tiers when alloc_kv chose host memory for them with a card cache)
    void setup_slots(int n, const std::vector<int>& ctxs) {
        nslot = std::max(1, std::min(n, TMAX));
        sctx.assign((size_t) nslot, MAXPOS);
        for (int s = 1; s < nslot; ++s) sctx[(size_t) s] = std::min(slot_ctx_of(ctxs, s), MAXPOS) / 256 * 256;
        shist.assign(nslot, {});
        plink.clear();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            kc.slots.assign(nslot, {});
            for (int s = 0; s < nslot; ++s) {
                Card::Slot& S = kc.slots[s];
                const bool own = s == 0;
                const int slot_ctx = scap(s);
                const bool host = !own && (int) slot_host.size() > s && slot_host[(size_t) s];
                const bool pool_host = host && (int) slot_pool_host.size() > s && slot_pool_host[(size_t) s];
                const int cache = host ? slot_cache[(size_t) s] : slot_ctx;
                S.ctx = slot_ctx;
                S.pool_host = pool_host;
                if (host) CK(cudaMalloc(&S.idn, 4));
                S.kt.assign(kc.L.size(), KvTier{});
                for (size_t l = 0; l < kc.L.size(); ++l) S.kt[l].npos = slot_ctx;
                S.mkt.npos = slot_ctx + 1;   // the MTP layer's last pair is one position on
                auto alloc_tier = [&](KvTier& t, __half*& K, __half*& V, int npos) {
                    t.Kh = hmapped((size_t) npos * HD);
                    t.Vh = hmapped((size_t) npos * HD);
                    K = halloc((size_t) cache * HD);
                    V = halloc((size_t) cache * HD);
                    t.cb = cache / 4;
                    t.npos = npos;
                    t.idn = S.idn;
                    CK(cudaMalloc(&t.bt, (size_t) ((npos + 3) / 4) * 4));
                    CK(cudaMalloc(&t.own, (size_t) t.cb * 4));
                    CK(cudaMalloc(&t.hand, 4));
                    CK(cudaMalloc(&t.ref, (size_t) t.cb));
                    k_kv_ident<<<256, 256, 0, kc.st>>>(t, (npos + 3) / 4);
                    if (kv_copy_on()) CK(cudaMalloc(&t.fl, (size_t) (1 + 2 * KV_MISS) * 4));
                };
                for (size_t l = 0; l < kc.L.size(); ++l) {
                    const Layer& L = kc.L[l];
                    __half* kcptr = nullptr;
                    if (L.Kc) {
                        if (own) {
                            kcptr = L.Kc;
                            S.Kc.push_back(L.Kc);
                            S.Vc.push_back(L.Vc);
                        } else if (host) {
                            __half* vcptr = nullptr;
                            alloc_tier(S.kt[l], kcptr, vcptr, slot_ctx);
                            S.Kc.push_back(kcptr);
                            S.Vc.push_back(vcptr);
                        } else {
                            kcptr = halloc((size_t) slot_ctx * HD);
                            S.Kc.push_back(kcptr);
                            S.Vc.push_back(halloc((size_t) slot_ctx * HD));
                        }
                    } else {
                        S.Kc.push_back(nullptr);
                        S.Vc.push_back(nullptr);
                    }
                    S.Kraw.push_back(L.Kraw ? (own ? L.Kraw : hmapped((size_t) slot_ctx * IDX_D)) : nullptr);
                    S.Kpool.push_back(L.Kpool ? (own ? L.Kpool : (pool_host ? hmapped((size_t) (slot_ctx / 4) * IDX_D)
                                                                            : halloc((size_t) (slot_ctx / 4) * IDX_D))) : nullptr);
                    S.S.push_back(L.S ? (own ? L.S : dalloc((size_t) 16 * HS * HS)) : nullptr);
                    S.conv.push_back(L.conv_st ? (own ? L.conv_st : dalloc((size_t) 3 * 4096)) : nullptr);
                    S.ple.push_back(L.ple_hist ? (own ? L.ple_hist : dalloc((size_t) 9 * D)) : nullptr);
                }
                if (kc.mtp.Kc) {
                    if (own) {
                        S.mKc = kc.mtp.Kc;
                        S.mVc = kc.mtp.Vc;
                        S.mkt = kc.mtp.kt;
                    } else if (host) {
                        alloc_tier(S.mkt, S.mKc, S.mVc, slot_ctx + 1);
                    } else {
                        S.mKc = halloc((size_t) (slot_ctx + 1) * HD);
                        S.mVc = halloc((size_t) (slot_ctx + 1) * HD);
                        S.mkt.npos = slot_ctx + 1;
                    }
                    if (kc.mtp.Kraw) S.mKraw = own ? kc.mtp.Kraw : hmapped((size_t) (slot_ctx + 1) * IDX_D);
                    if (kc.mtp.Kpool) S.mKpool = own ? kc.mtp.Kpool : (pool_host ? hmapped((size_t) (slot_ctx / 4) * IDX_D)
                                                                               : halloc((size_t) (slot_ctx / 4) * IDX_D));
                }
                if (own) {
                    S.ctab = kc.d_ctab, S.nctab = kc.n_ctab;
                } else {   // the snapshots' buffers are the window's (a slot's rows from its base), the states its own
                    std::vector<SnapCopy> tab;
                    for (size_t l = 0; l < kc.L.size(); ++l) {
                        const Layer& L = kc.L[l];
                        if (L.snapS) tab.push_back({L.snapS, S.S[l], 16 * HS * HS});
                        if (L.snapC) tab.push_back({L.snapC, S.conv[l], 3 * 4096});
                        if (L.snapP) tab.push_back({L.snapP, S.ple[l], 9 * D});
                    }
                    S.nctab = (int) tab.size();
                    S.ctab = (SnapCopy*) upload(tab.data(), tab.size() * sizeof(SnapCopy));
                }
            }
            kc.nsl = nslot;
            kc.slot_tiers = kv_tier;
            for (int s = 1; s < nslot; ++s) kc.slot_tiers = kc.slot_tiers || ((int) slot_host.size() > s && slot_host[(size_t) s]);
            std::vector<SPtr> tab((size_t) (NL + 1) * nslot);
            for (int s = 0; s < nslot; ++s) {
                const Card::Slot& S = kc.slots[s];
                for (int l = 0; l < NL; ++l) {
                    SPtr sp;
                    sp.S = S.S[l], sp.conv = S.conv[l], sp.ple = S.ple[l];
                    sp.Kc = S.Kc[l], sp.Vc = S.Vc[l], sp.Kraw = S.Kraw[l], sp.Kpool = S.Kpool[l];
                    sp.kt = slot_tier(kc, l, s);
                    tab[(size_t) l * nslot + s] = sp;
                }
                SPtr sp;
                sp.Kc = S.mKc, sp.Vc = S.mVc, sp.Kraw = S.mKraw, sp.Kpool = S.mKpool;
                sp.kt = slot_tier(kc, NL, s);
                tab[(size_t) NL * nslot + s] = sp;
            }
            kc.d_sp = (SPtr*) upload(tab.data(), tab.size() * sizeof(SPtr));
            kc.h_sp = tab;   // (set_slot_images points a slot's rtab at its table)
            sgeo.resize((size_t) nslot);
            kc.srt.assign((size_t) nslot, nullptr);
            for (int s = 1; s < nslot && VISION; ++s) CK(cudaMalloc(&kc.srt[(size_t) s], (size_t) (scap(s) + 1) * 3 * 4));
            CK(cudaMalloc(&kc.d_mt, sizeof(MTab)));
            CK(cudaMalloc(&kc.d_mtm, sizeof(MTab)));
            CK(cudaMemset(kc.d_mt, 0, sizeof(MTab)));
            CK(cudaMemset(kc.d_mtm, 0, sizeof(MTab)));
            CK(cudaHostAlloc(&kc.h_mt, sizeof(MTab), cudaHostAllocDefault));
            CK(cudaHostAlloc(&kc.h_mtm, sizeof(MTab), cudaHostAllocDefault));
            const int one = 1, zero = 0;
            CK(cudaMalloc(&kc.d_one, 4));
            CK(cudaMalloc(&kc.d_zero, 4));
            CK(cudaMemcpy(kc.d_one, &one, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(kc.d_zero, &zero, 4, cudaMemcpyHostToDevice));
        }
        if (nslot > 1) {
            size_t fr, tot;
            CK(cudaMemGetInfo(&fr, &tot));
            std::string sizes;
            for (int s = 1; s < nslot; ++s) sizes += (s > 1 ? "," : "") + std::to_string(scap(s));
            std::fprintf(stderr, "q4e: %d conversation slots (the extra ones %s positions), %.2f GB left on card 1\n", nslot, sizes.c_str(), fr / 1e9);
        }
    }
    // slot `from`'s state (its first npos positions) into slot `to` (npos within both), and its tokens
    void copy_slot(int from, int to, int npos) {
        settle();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            const Card::Slot &A = kc.slots[from], &B = kc.slots[to];
            auto cp = [&](auto* d, const auto* sr, size_t n) {
                if (d && sr && n) CK(cudaMemcpyAsync(d, sr, n * sizeof(*d), cudaMemcpyDefault, kc.st));
            };
            // K / V rows 0 .. npos: a slot with two tiers has every row in host memory (attn_prep writes them through), so they come
            // from there; into it they go there and, when they fit the cache, into their own blocks' slots too (the identity, 6 Dec),
            // else its cache is emptied (every block read from host memory until a window takes it)
            auto kv = [&](int l, __half* dK, __half* dV, const __half* sK, const __half* sV) {
                const KvTier& dt = slot_tier(kc, l, to), &st = slot_tier(kc, l, from);
                cp(dt.bt ? dt.Kh : dK, st.bt ? st.Kh : sK, (size_t) npos * HD);
                cp(dt.bt ? dt.Vh : dV, st.bt ? st.Vh : sV, (size_t) npos * HD);
                if (!dt.bt) return;
                if (npos <= dt.cb * 4) {
                    cp(dK, st.bt ? st.Kh : sK, (size_t) npos * HD);
                    cp(dV, st.bt ? st.Vh : sV, (size_t) npos * HD);
                    k_kv_ident<<<256, 256, 0, kc.st>>>(dt, (dt.npos + 3) / 4);
                    return;
                }
                CK(cudaMemsetAsync(dt.bt, 0xFF, (size_t) ((dt.npos + 3) / 4) * 4, kc.st));
                CK(cudaMemsetAsync(dt.own, 0xFF, (size_t) dt.cb * 4, kc.st));
                CK(cudaMemsetAsync(dt.ref, 0, (size_t) dt.cb, kc.st));
                CK(cudaMemsetAsync(dt.hand, 0, 4, kc.st));
                CK(cudaMemsetAsync(dt.idn, 0, 4, kc.st));
            };
            if (A.mKc) kv(NL, B.mKc, B.mVc, A.mKc, A.mVc);
            cp(B.mKraw, A.mKraw, (size_t) npos * IDX_D);
            cp(B.mKpool, A.mKpool, (size_t) (npos / 4) * IDX_D);
            for (size_t l = 0; l < A.Kc.size(); ++l) {
                if (A.Kc[l]) kv((int) l, B.Kc[l], B.Vc[l], A.Kc[l], A.Vc[l]);
                cp(B.Kraw[l], A.Kraw[l], (size_t) npos * IDX_D);
                cp(B.Kpool[l], A.Kpool[l], (size_t) (npos / 4) * IDX_D);
                cp(B.S[l], A.S[l], (size_t) 16 * HS * HS);
                cp(B.conv[l], A.conv[l], (size_t) 3 * 4096);
                cp(B.ple[l], A.ple[l], (size_t) 9 * D);
            }
            CK(cudaStreamSynchronize(kc.st));
        }
        slot_hist(to) = slot_hist(from);
        {   // the parked pieces of its rows too
            ParkLink L = park_link(from);
            park_link(to) = std::move(L);
        }
        set_slot_images(to, geo_upto(from, npos));   // its pictures' positions go with it
    }
    // ---- parked conversations (6 Dec; Q4E_PARK_MIB a card, 4000): a slot's conversation copied to page-locked host memory before
    // something writes over it, and back into a slot when a prompt starts with all of it (Strata's conversation cache does this for
    // its engine). 29 Dec: in pieces of PARK_POS positions that conversations share (q4e_park.hpp): no gaps to close, and of a
    // conversation that went on only the new positions are copied. The pools are page-locked at load (or at the first park:
    // page-locking each one's own took ~125 ms of its ~130)
    struct Parked {
        std::vector<int> toks;
        std::vector<Image> geo;                  // its pictures (no rows)
        std::vector<ParkPool::Piece> rows, st;   // its positions' pieces; its recurrent states, one run of bytes over these
        long used = 0;               // the last park or bring back (the oldest goes first)
        long turn = 0;               // the prompt read then (park_turn)
        bool pin = false;            // never thrown out to make room (a decoding conversation parked for a moment; read_through_slot0 clears it)
        bool keep = false;           // pin='s prefix itself (Strata): never thrown out to make room either, and no read clears it
        long mark = 0;               // when a request last gave it as its shared start (pin=; 0: never)
        enum Kind { END, STEP, ASK, POINT } kind = END;   // a conversation's end; a prompt as read, its last message a tool's result or a question; a point
        bool aside = false;          // a point or a dead branch: a prompt goes on from there only when it goes back
        long id = 0, up = 0;         // its number; the longest other parked one that it goes on from (0: none), and that one's tokens
        int uplen = 0;
        double base = 0;             // shelf_clock at its last use
        std::vector<uint64_t> sums;  // Q4E_PARK_CHECK=1
    };
    static constexpr int PARK_LAG = 64;   // the MTP layer's rows follow the tokens (its last pairs wait for the next one): a conversation's last positions are copied once more when it has gone on
    ParkPool ppool;   // (before everything that holds pieces: they go back to it)
    ParkCopy pcopy;
    std::vector<Parked> park;
    uint8_t* park_pool[2] = {};
    size_t park_state = 0;   // a conversation's recurrent states, bytes a card
    // slot s's rows 0 .. low - 1 are the ones in these pieces: its conversation as it was parked, or came back, last; it has only gone on since
    struct ParkLink {
        std::vector<ParkPool::Piece> rows;
        int low = 0;
    };
    std::vector<ParkLink> plink;
    ParkLink& park_link(int s) {
        if ((int) plink.size() <= s) plink.resize((size_t) s + 1);
        return plink[(size_t) s];
    }
    void cut_link(int s, int n) {   // slot s goes back to its first n positions: the ones behind them are written again
        if ((int) plink.size() <= s || plink[(size_t) s].low <= n) return;
        ParkLink& L = plink[(size_t) s];
        L.low = n, L.rows.resize((size_t) ((n + PARK_POS - 1) / PARK_POS));
    }
    long park_clock = 0;
    long park_guard = -1;   // the used stamp of the parked conversation park_touch marked: the next park_slot does not throw it out
    // --conversation-cache-mib (serve_main sets it from the args before the first park_cap()): q4e's conversation cache IS the
    // park pool, so a flag above 0 sets its budget. The templates pass 0 ("not given": the flag used to be ignored, and a 0
    // here must not turn parking off); Q4E_PARK_MIB wins when both are set (said once); neither: 4000 a card, as before
    static inline long cache_flag_mib = -1;
    static void set_cache_mib(long mib) { cache_flag_mib = mib; }
    // the parked entry that holds pin='s keep: the one that IS the prefix (-1: none yet, or pin= off). A whole conversation that starts
    // with it is no use to the next branch (its recurrent states are those of its end, park_find needs all of its tokens)
    int park_keep_target() const {
        for (size_t i = 0; i < park.size(); ++i)
            if (!pin_prefix.empty() && park[i].toks == pin_prefix) return (int) i;
        return -1;
    }
    // pin=N (a request's hint, Strata's semantics): the first N tokens are a shared read-only prefix (a long document many
    // short queries branch from). What makes the branches cheap is the prefix itself, in two parts: the read that passes the
    // boundary takes a point there (pin_boundary: the chunk ends at N and save_point), so a branch from this conversation reads
    // only its question, and the point is parked as an entry of its own (park_points: the rows 0..N and the states at N),
    // which park_find gives every branch off it even after another conversation has used slot 0. The keep is that entry's,
    // not its branches' (they go out by their worth). It is taken here, when pin= arrives and an entry already is the prefix
    // (park_keep_target), or in park_slot when the prefix's point parks. (31 Dec) The prefixes marked before stay as well, the
    // instructions of several programs side by side: the latest ones, as many as fit into a quarter of the pool together. Until
    // now exactly one was kept, and a program's background task took the keep from the program's own instructions
    std::vector<int> pin_prefix;
    void set_pin_prefix(const int* ids, int n) {
        if (n == (int) pin_prefix.size() && std::equal(ids, ids + n, pin_prefix.begin())) return;
        pin_prefix.assign(ids, ids + n);
        const int t = park_keep_target();
        if (t >= 0) park_mark(park[(size_t) t]);
    }
    void park_mark(Parked& p) {
        p.mark = ++park_clock;
        std::vector<Parked*> v;
        for (Parked& q : park) {
            q.keep = false;   // (keep is set only here: read_through_slot0's pins are another flag)
            if (q.mark) v.push_back(&q);
        }
        std::sort(v.begin(), v.end(), [](const Parked* a, const Parked* b) { return a->mark > b->mark; });
        int n = 0;
        for (Parked* q : v) {
            const int m = (int) (q->rows.size() + q->st.size());
            if (q != v[0] && n + m > ppool.total / 4) continue;
            q->keep = true, n += m;
        }
    }
    // the absolute position of pin='s prefix end when the read of ids[0..n) at pos0 passes it: the chunk that would cross it ends
    // there and a point is taken there (Strata's checkpoint at the boundary: a branch from this conversation then reads only its
    // question). (31 Dec) Also a read that starts behind the conversation's beginning, at a point before the prefix's end. -1: this
    // read does not pass the boundary (no pin=, another prompt, the prefix already read)
    int pin_boundary(const int* ids, int n, int pos0) const {
        const int np = (int) pin_prefix.size();
        if (np <= pos0 || np > pos0 + n || pos0 > (int) hist.size()) return -1;
        if (!std::equal(pin_prefix.begin(), pin_prefix.begin() + pos0, hist.begin()) || !std::equal(pin_prefix.begin() + pos0, pin_prefix.end(), ids)) return -1;
        return np;
    }
    static size_t park_cap() {
        static const size_t v = [] {
            const char* env = std::getenv("Q4E_PARK_MIB");
            if (env) {
                const long m = std::atol(env);
                if (cache_flag_mib > 0 && m != cache_flag_mib)
                    std::fprintf(stderr, "q4e serve: --conversation-cache-mib %ld ignored: Q4E_PARK_MIB=%ld wins\n", cache_flag_mib, m);
                return (size_t) m << 20;
            }
            return (size_t) (cache_flag_mib > 0 ? cache_flag_mib : 4000) << 20;
        }();
        return v;
    }
    // f(first row, bytes a position, pooled, host, cache) for slot s's rows on card kc: each layer's K and V (a slot in two tiers: its
    // host rows, which hold every row; cache: where the card keeps the first ones), raw keys, pooled keys (a row a block of 4
    // positions), then the MTP layer's. host: the rows are in (mapped) host memory, copied by the CPU
    template <class F>
    void each_rows(Card& kc, int s, F f) {
        const Card::Slot& S = kc.slots[(size_t) s];
        // the host arrays (two tiers' rows, QSA's raw keys) by their host address (hhost: on an M40 not the card's)
        auto kv = [&](__half* K, __half* V, const KvTier& t) {
            if (!K) return;
            const bool h = t.bt != nullptr;
            f((uint8_t*) (h ? hhost(t.Kh) : (void*) K), (size_t) HD * 2, false, h, h ? (uint8_t*) K : nullptr);
            f((uint8_t*) (h ? hhost(t.Vh) : (void*) V), (size_t) HD * 2, false, h, h ? (uint8_t*) V : nullptr);
        };
        auto keys = [&](__half* raw, __half* pool) {
            if (raw) f((uint8_t*) hhost(raw), (size_t) IDX_D * 2, false, true, (uint8_t*) nullptr);
            if (pool) f((uint8_t*) (S.pool_host ? hhost(pool) : (void*) pool), (size_t) IDX_D * 2 / 4, true, S.pool_host, (uint8_t*) nullptr);
        };
        for (size_t l = 0; l < kc.L.size(); ++l) kv(S.Kc[l], S.Vc[l], slot_tier(kc, (int) l, s)), keys(S.Kraw[l], S.Kpool[l]);
        kv(S.mKc, S.mVc, slot_tier(kc, NL, s)), keys(S.mKraw, S.mKpool);
    }
    // f(card address, bytes) for slot s's recurrent states: each layer's S, conv and PLE history
    template <class F>
    void each_slot_state(Card& kc, int s, F f) {
        const Card::Slot& S = kc.slots[(size_t) s];
        for (size_t l = 0; l < kc.L.size(); ++l) {
            if (S.S[l]) f((void*) S.S[l], (size_t) 16 * HS * HS * 4);
            if (S.conv[l]) f((void*) S.conv[l], (size_t) 3 * 4096 * 4);
            if (S.ple[l]) f((void*) S.ple[l], (size_t) 9 * D * 4);
        }
    }
    // the pools, and the size of their pieces (both cards hold the same rows and states); false: no parking
    bool park_ready() {
        if (!park_cap() || k[0].slots.empty()) return false;
        if (ppool.bytes) return ppool.total > 0;
        size_t piece[2] = {}, st[2] = {};
        for (auto& kc : k) {
            each_rows(kc, 0, [&](uint8_t*, size_t b, bool, bool, uint8_t*) { piece[kc.c] += b * PARK_POS; });
            each_slot_state(kc, 0, [&](void*, size_t n) { st[kc.c] += n; });
        }
        if (piece[0] != piece[1] || st[0] != st[1]) throw std::runtime_error("q4e: the two cards' slots are not alike");
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            pcopy.place(kc.c, card_node());
            park_pool[kc.c] = ccache_alloc(park_cap());
        }
        park_state = st[0];
        ppool.setup(park_cap(), piece[0]);
        return ppool.total > 0;
    }
    int park_nst() const { return (int) ((park_state + ppool.bytes - 1) / ppool.bytes); }   // the pieces a conversation's states take
    // slot s's rows a .. b - 1 into (save) or out of a conversation's pieces, without the pieces skip(i) names; cached: also into the
    // card's cache, straight from the pieces. The host's copies have begun when this comes back (pcopy.wait() ends them), the cards' are on their streams:
    // whole pieces that lie side by side in the pool in one 2-D copy an array (a call takes this processor 5 to 10 us, and a long conversation has some thousands)
    template <class SK>
    void park_rows(int s, const std::vector<ParkPool::Piece>& rows, int a, int b, bool save, bool cached, SK skip) {
        auto span = [&](int i, bool pooled, size_t& x, size_t& y) {   // piece i's rows between a and b
            const int p0 = i * PARK_POS, lo = std::max(a, p0), hi = std::min(b, p0 + PARK_POS);
            x = (size_t) (pooled ? lo / 4 * 4 : lo), y = (size_t) (pooled ? hi / 4 * 4 : hi);
        };
        for (auto& kc : k)
            for (int i = a / PARK_POS; i * PARK_POS < b; ++i) {
                if (skip(i)) continue;
                uint8_t* h = park_pool[kc.c] + (size_t) rows[(size_t) i]->id * ppool.bytes;
                each_rows(kc, s, [&](uint8_t* r, size_t bp, bool pooled, bool host, uint8_t*) {
                    size_t x, y;
                    span(i, pooled, x, y);
                    uint8_t *q = r + x * bp, *p = h + (x - (size_t) i * PARK_POS) * bp;
                    if (host && y > x) pcopy.add(kc.c, save ? p : q, save ? q : p, (y - x) * bp);
                    h += (size_t) PARK_POS * bp;
                });
            }
        pcopy.start();
        const cudaMemcpyKind way = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (int i = a / PARK_POS, n; i * PARK_POS < b; i += n) {
                const bool sk = skip(i);
                n = 1;
                if (sk && !cached) continue;
                if (i * PARK_POS >= a)
                    while ((i + n + 1) * PARK_POS <= b && rows[(size_t) (i + n)]->id == rows[(size_t) i]->id + n && skip(i + n) == sk) ++n;
                uint8_t* h = park_pool[kc.c] + (size_t) rows[(size_t) i]->id * ppool.bytes;
                each_rows(kc, s, [&](uint8_t* r, size_t bp, bool pooled, bool host, uint8_t* cache) {
                    const size_t w = (size_t) PARK_POS * bp;
                    size_t x, y;
                    span(i, pooled, x, y);
                    uint8_t *q = r + x * bp, *p = h + (x - (size_t) i * PARK_POS) * bp;
                    if (n > 1) {
                        if (!sk && !host) CK(cudaMemcpy2DAsync(save ? p : q, save ? ppool.bytes : w, save ? q : p, save ? w : ppool.bytes, w, (size_t) n, way, kc.st));
                        if (cached && cache) CK(cudaMemcpy2DAsync(cache + x * bp, w, p, ppool.bytes, w, (size_t) n, cudaMemcpyHostToDevice, kc.st));
                    } else if (y > x) {
                        if (!sk && !host) CK(cudaMemcpyAsync(save ? p : q, save ? q : p, (y - x) * bp, way, kc.st));
                        if (cached && cache) CK(cudaMemcpyAsync(cache + x * bp, p, (y - x) * bp, cudaMemcpyHostToDevice, kc.st));
                    }
                    h += w;
                });
            }
        }
    }
    // slot s's recurrent states into (save) or out of their pieces, on the cards' streams; saved from ck when given: each card's states as a checkpoint holds them (each_state's order)
    void park_states(int s, const std::vector<ParkPool::Piece>& st, bool save, const float* const* ck = nullptr) {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            std::map<const void*, size_t> cko;
            if (ck) each_state(kc, [&](float* p, size_t o, size_t) { cko[p] = o; });
            size_t o = 0;
            each_slot_state(kc, s, [&](void* d, size_t n) {
                const uint8_t* const from = ck ? (const uint8_t*) (ck[kc.c] + cko.at(d)) : (const uint8_t*) d;
                for (size_t x = 0; x < n;) {
                    const size_t at = (o + x) % ppool.bytes, m = std::min(n - x, ppool.bytes - at);
                    uint8_t* const h = park_pool[kc.c] + (size_t) st[(o + x) / ppool.bytes]->id * ppool.bytes + at;
                    if (save) CK(cudaMemcpyAsync(h, from + x, m, ck ? cudaMemcpyDefault : cudaMemcpyDeviceToHost, kc.st));
                    else CK(cudaMemcpyAsync((uint8_t*) d + x, h, m, cudaMemcpyHostToDevice, kc.st));
                    x += m;
                }
                o += n;
            });
        }
    }
    // Q4E_PARK_CHECK=1 (a test): a parked conversation keeps the sums of its rows and states as the slot held them, a sum a piece and array; brought back, the slot's are summed again
    static bool park_checks() {
        static const bool on = [] { const char* e = std::getenv("Q4E_PARK_CHECK"); return e && std::string(e) == "1"; }();
        return on;
    }
    static uint64_t bytes_sum(const uint8_t* p, size_t n) {
        uint64_t h = 0xCBF29CE484222325ull, v;
        for (; n >= 8; p += 8, n -= 8) std::memcpy(&v, p, 8), h = (h ^ v) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
        for (; n; ++p, --n) h = (h ^ *p) * 0x100000001B3ull;
        return h;
    }
    std::vector<uint64_t> park_sums(int s, int npos, const float* const* ck = nullptr, const std::vector<ParkPool::Piece>* pt = nullptr) {
        sync();
        std::vector<uint64_t> v;
        std::vector<uint8_t> t;
        auto add = [&](const uint8_t* p, size_t n, bool host) {
            if (n && !host) {
                t.resize(n);
                CK(cudaMemcpy(t.data(), p, n, cudaMemcpyDefault));
                p = t.data();
            }
            v.push_back(bytes_sum(p, n));
        };
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            int na = 0;
            each_rows(kc, s, [&](uint8_t*, size_t, bool, bool, uint8_t*) { ++na; });
            for (int p0 = 0; p0 < npos; p0 += PARK_POS) {
                int j = 0;
                each_rows(kc, s, [&](uint8_t* r, size_t bp, bool pooled, bool host, uint8_t*) {
                    const int hi = std::min(j++ >= na - 4 ? std::max(p0, npos - PARK_LAG) : npos, p0 + PARK_POS);   // (the last four arrays are the MTP layer's)
                    add(r + (size_t) p0 * bp, (size_t) ((pooled ? hi / 4 * 4 : hi) - p0) * bp, host);
                });
            }
            std::map<const void*, size_t> cko;
            if (ck) each_state(kc, [&](float* p, size_t o, size_t) { cko[p] = o; });
            size_t so = 0;
            each_slot_state(kc, s, [&](void* d, size_t n) {
                if (pt) {   // (a point's states: in its pieces since the read)
                    std::vector<uint8_t> u(n);
                    for (size_t x = 0; x < n; ++x) u[x] = park_pool[kc.c][(size_t) (*pt)[(so + x) / ppool.bytes]->id * ppool.bytes + (so + x) % ppool.bytes];
                    add(u.data(), n, true);
                } else add(ck ? (const uint8_t*) (ck[kc.c] + cko.at(d)) : (const uint8_t*) d, n, false);
                so += n;
            });
        }
        return v;
    }
    void park_check(int s, const Parked& p, bool cached) {
        if (!park_checks()) return;
        const int npos = (int) p.toks.size();
        const std::vector<uint64_t> v = park_sums(s, npos);
        size_t bad = v.size() == p.sums.size() ? 0 : v.size(), cbad = 0;
        for (size_t i = 0; i < std::min(v.size(), p.sums.size()); ++i) bad += v[i] != p.sums[i];
        std::vector<uint8_t> t;
        if (cached)
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                each_rows(kc, s, [&](uint8_t* r, size_t bp, bool, bool, uint8_t* cache) {
                    if (!cache) return;
                    t.resize((size_t) npos * bp);
                    CK(cudaMemcpy(t.data(), cache, t.size(), cudaMemcpyDeviceToHost));
                    cbad += std::memcmp(t.data(), r, t.size()) != 0;
                });
            }
        std::fprintf(stderr, "q4e: park check: %d tokens into slot %d: %zu of %zu sums differ, %zu cached arrays differ%s\n", npos, s, bad, v.size(), cbad, cached ? "" : " (none cached)");
    }
    // what parking slot s's first npos positions takes: the pieces it has already (its link's), the first position to copy, the pieces to take for the others
    struct ParkPlan {
        std::vector<ParkPool::Piece> rows;
        int from = 0, need = 0;
    };
    ParkPlan park_plan(int s, int npos) {
        ParkPlan P;
        const ParkLink& L = park_link(s);
        const int low = std::min(L.low, npos), np = (npos + PARK_POS - 1) / PARK_POS;
        const int full = low == npos ? np : low / PARK_POS;   // (all of it is there: the last piece may go on behind it)
        P.rows.assign(L.rows.begin(), L.rows.begin() + full);
        P.from = low;
        if (low < npos && low % PARK_POS) {
            if (L.rows[(size_t) full]->top == low) P.rows.push_back(L.rows[(size_t) full]);   // nobody has gone on in this piece yet
            else P.from = full * PARK_POS;                                                    // another conversation has: one of its own
        }
        P.from = low == npos ? npos : std::max(0, P.from - PARK_LAG);
        P.need = np - (int) P.rows.size();
        return P;
    }
    static void park_tops(const std::vector<ParkPool::Piece>& rows, int from, int npos) {
        for (size_t i = (size_t) (from / PARK_POS); i < rows.size(); ++i) rows[i]->top = std::max(rows[i]->top, std::min(npos, ((int) i + 1) * PARK_POS));
    }
    // ---- who goes when there is no room (31 Dec 2026). Until now first the older forms of the conversation being parked, then the oldest. With
    // shared pieces an older form gives back little but its states, and it is what a prompt that differs near its end goes on from: a voice
    // assistant whose requests of ~41,000 tokens each ended another way had the point at 36,864 thrown out by its own next turn, and from
    // then on read every one of them whole, 17 s. Now each parked conversation has a worth: the tokens a prompt would have to read again
    // without it (those behind the longest other one it goes on from) for each piece it gives back, counted from a clock that moves to the
    // worth of whatever went last (GreedyDual): what is cheap to read again or takes much room goes first, and what is not used ages. One
    // that costs more than PARK_CHEAP tokens and was used lately goes only when nothing else is left.
    long shelf_ids = 0;
    double shelf_clock = 0;
    static constexpr int PARK_NEAR = 64;      // a conversation that goes on so few tokens behind a parked one is not parked beside it: they are read again sooner than copied
    static constexpr int PARK_CHEAP = 4096;   // what is parked only for the case that a prompt goes back (points, prompts as read, dead branches) throws out what costs at most so many tokens, or
    static constexpr int PARK_STALE = 64;     // was not used during so many prompts
    long park_turn = 0;                       // prompts read
    // parked conversation a starts with all of b: both hold the piece of b's last position, or their tokens say so
    static bool park_starts(const Parked& a, const Parked& b) {
        const size_t n = b.toks.size(), i = (n - 1) / PARK_POS;
        if (a.toks.size() < n) return false;
        if (i < a.rows.size() && i < b.rows.size() && a.rows[i] == b.rows[i]) return true;
        return a.toks[n - 1] == b.toks[n - 1] && a.toks[n / 2] == b.toks[n / 2] && std::equal(b.toks.begin(), b.toks.end(), a.toks.begin());
    }
    void shelf_add(Parked&& p) {
        p.id = ++shelf_ids, p.up = 0, p.uplen = 0, p.base = shelf_clock, p.turn = park_turn;
        const int n = (int) p.toks.size();
        for (Parked& q : park) {
            const int m = (int) q.toks.size();
            if (m < n && m > p.uplen && park_starts(p, q)) p.up = q.id, p.uplen = m;
            else if (m > n && n > q.uplen && park_starts(q, p)) q.up = p.id, q.uplen = n;
        }
        park.push_back(std::move(p));
    }
    void shelf_drop(size_t i) {
        const long id = park[i].id, up = park[i].up;
        const int ul = park[i].uplen;
        park.erase(park.begin() + (long) i);
        for (Parked& q : park)
            if (q.up == id) q.up = up, q.uplen = ul;   // (every other start of q that long is one of the dropped one's too)
    }
    void shelf_use(Parked& p) { p.used = ++park_clock, p.base = shelf_clock, p.turn = park_turn; }
    static int shelf_loss(const Parked& p) { return (int) p.toks.size() - p.uplen; }
    // the pieces that are p's alone: they come free when it goes (conversations share pieces from the start on, so p's own rows are its last ones)
    static int shelf_frees(const Parked& p) {
        int n = 0;
        for (size_t i = p.rows.size(); i-- > 0 && p.rows[i].use_count() == 1;) ++n;
        for (const auto& x : p.st) n += x.use_count() == 1;
        return n;
    }
    static int shelf_gives(const Parked& p) { return std::max(1, shelf_frees(p)); }
    // the pieces that come free when all go that shelf_room may throw out for a light one
    int shelf_most(long guard) const {
        std::vector<int> held((size_t) ppool.total, 0), uses((size_t) ppool.total, 0);
        for (const Parked& q : park) {
            if (q.pin || q.keep || q.used == guard || !shelf_light(q)) continue;
            for (const auto* v : {&q.rows, &q.st})
                for (const auto& x : *v) ++held[(size_t) x->id], uses[(size_t) x->id] = (int) x.use_count();
        }
        int n = 0;
        for (size_t i = 0; i < held.size(); ++i) n += held[i] && held[i] == uses[i];
        return n;
    }
    // loss tokens to read again for pieces given back; aside: a quarter of it (a point, a dead branch, or one that shelf_passed names)
    static double shelf_rate(int loss, int pieces, bool aside) { return (aside ? 0.25 : 1.0) * loss / pieces; }
    // is little lost with p? (what is parked only for the case that a prompt goes back throws out nothing else)
    bool shelf_light(const Parked& p) const { return shelf_loss(p) <= PARK_CHEAP || park_turn - p.turn > PARK_STALE; }
    // the ones no next turn needs, because it goes on from a longer one: that is the last prompt or its conversation's end; but a client that
    // writes a turn without its thinking goes back to the prompt before it, so a prompt's own reply does not stand for the prompt, and one
    // that does so once the turn is over goes back past all of its steps with tools, so those do not stand for the question's prompt
    std::vector<char> shelf_passed() const {
        std::map<long, size_t> at;
        for (size_t i = 0; i < park.size(); ++i) at[park[i].id] = i;
        std::vector<char> v(park.size(), 0);
        for (const Parked& r : park) {
            if (r.kind == Parked::POINT || !r.up || (r.kind == Parked::END && park[at[r.up]].kind != Parked::END)) continue;
            const char w = r.kind == Parked::ASK ? 2 : 1;
            for (long id = r.up; id;) {
                const size_t i = at[id];
                if (v[i] >= w || (w == 1 && park[i].kind == Parked::ASK)) break;
                v[i] = w, id = park[i].up;
            }
        }
        return v;
    }
    // a prompt's last message, before the opening of the reply at n: a tool's result, or a question?
    static Parked::Kind park_kind(const std::vector<int>& h, int n) {
        int i = n;
        while (i > 0 && h[(size_t) i - 1] != 248045) --i;   // <|im_start|>, then the role
        return i > 0 && i < n && h[(size_t) i] == 13766 ? Parked::STEP : Parked::ASK;
    }
    // free pieces for one more; the light ones go first, by worth, then, unless light, the others. light: only for one of worth mine at least.
    // 1: there are; 0: what is left is worth more (the clock moves on all the same, so that it ages); -1: nothing more can go
    int shelf_room(int need, double mine, bool light, long guard) {
        if (light && (int) ppool.spare.size() < need && (int) ppool.spare.size() + shelf_most(guard) < need) return -1;   // (they would go for nothing)
        while ((int) ppool.spare.size() < need) {
            const std::vector<char> passed = shelf_passed();
            long o = -1;
            double w = 0;
            bool heavy = false;
            for (size_t i = 0; i < park.size(); ++i) {
                const Parked& q = park[i];
                const bool h = !shelf_light(q);
                if (q.pin || q.keep || q.used == guard || (h && (light || (o >= 0 && !heavy)))) continue;
                const double v = q.base + shelf_rate(shelf_loss(q), shelf_gives(q), q.aside || passed[i]);
                if (o < 0 || (heavy && !h) || v < w) o = (long) i, w = v, heavy = h;
            }
            if (o < 0) return -1;
            if (light && w >= mine) {
                shelf_clock = std::max(shelf_clock, mine);
                return 0;
            }
            shelf_clock = std::max(shelf_clock, w);
            std::fprintf(stderr, "q4e: parked conversation of %zu tokens thrown out (%d of them behind the next one it goes on from; %d pieces)\n",
                         park[(size_t) o].toks.size(), shelf_loss(park[(size_t) o]), shelf_gives(park[(size_t) o]));
            shelf_drop((size_t) o);
        }
        return 1;
    }
    // the tokens of the longest parked conversation that h[0 .. n) starts with
    int park_upto(const std::vector<int>& h, int n) const {
        int len = 0;
        park_find(h.data(), n, len);
        return len;
    }
    // ---- points (31 Dec): slot 0's recurrent states along a chunked read, straight into pieces of the pool. Their rows are the conversation's
    // own, so a point costs its states (~38 MB a card), and once the read has ended each is a parked conversation of its own: park_find
    // gives it to every prompt that starts with it, whatever slot 0 has held since. Slot 0 keeps them too as long as it holds the
    // conversation (the pieces are shared; points_thin: a few of them): when the pool has no room for the rows of a conversation of some
    // hundred thousand tokens beside the other agents', a prompt that goes back in it still finds the states there
    struct Point {
        int pos = 0;
        std::vector<ParkPool::Piece> st;
        Parked::Kind kind = Parked::POINT;
        std::vector<uint64_t> sums;   // Q4E_PARK_CHECK=1
    };
    std::vector<Point> points;   // by position
    static bool point_in(const std::vector<Parked>& park, const Point& p) {   // is it a parked conversation already?
        for (const Parked& q : park)
            if (!q.st.empty() && q.st[0] == p.st[0]) return true;
        return false;
    }
    // at most 12 of them, and 5 % of the pool; the last question's prompt stays (a client that leaves the thinking out once the turn is over
    // goes back there), and of the others those that lie far behind the one before, measured by their distance to the end n
    void points_thin(std::vector<Point>& v, int n) const {
        const size_t most = (size_t) std::max(0, std::min(12, ppool.total / 20 / std::max(1, park_nst())));
        while (v.size() > most) {
            size_t o = 0, ask = v.size();
            for (size_t i = 0; i < v.size() && most; ++i)
                if (v[i].kind == Parked::ASK) ask = i;
            double w = -1;
            for (size_t i = 0; i < v.size(); ++i) {
                const double x = (double) (v[i].pos - (i ? v[i - 1].pos : 0)) / (n - v[i].pos + PARK_CHEAP);
                if (i != ask && (w < 0 || x < w)) o = i, w = x;
            }
            v.erase(v.begin() + (long) o);
        }
    }
    // what the pool holds of parked conversation b's earlier positions, for slot 0 when b goes there
    std::vector<Point> points_of(const Parked& b) const {
        std::vector<Point> v;
        for (const Parked& q : park) {
            if (q.id == b.id || q.toks.size() >= b.toks.size() || q.st.empty() || !park_starts(b, q)) continue;
            v.emplace_back();
            v.back().pos = (int) q.toks.size(), v.back().st = q.st, v.back().kind = q.kind;
        }
        std::sort(v.begin(), v.end(), [](const Point& x, const Point& y) { return x.pos < y.pos; });
        points_thin(v, (int) b.toks.size());
        return v;
    }
    // slot 0's checkpoint as a point: a prompt just read whose rows found no room in the pool
    void point_ckpt() {
        if (!park_ready() || ck_pos <= 0 || ck_pos > (int) hist.size() || ppool.total / 20 < park_nst()) return;
        size_t at = points.size();
        while (at > 0 && points[at - 1].pos >= ck_pos) --at;
        const int ns = park_nst(), back = at ? points[at - 1].pos : 0;
        if ((at < points.size() && points[at].pos == ck_pos) || shelf_room(ns, shelf_clock + shelf_rate(ck_pos - back, ns, false), true, -1) <= 0) return;
        Point p;
        p.pos = ck_pos, p.kind = park_kind(hist, ck_pos);
        while ((int) p.st.size() < ns) p.st.push_back(ppool.take());
        const float* const ck[2] = {k[0].ck, k[1].ck};
        park_states(0, p.st, true, ck);
        points.insert(points.begin() + (long) at, std::move(p));
        points_thin(points, (int) hist.size());
    }
    // is one due at b, the end of the chunk a .. b of a read that goes to end? One every Q4E_CKP_EVERY positions (65536; with the pool 4096
    // near the end, and twice as far apart each time the distance to it doubles: a prompt that leaves this one d tokens before its end
    // reads up to ~3 d)
    bool ckpt_due(int a, int b, int end) {
        static const char* const e = std::getenv("Q4E_CKP_EVERY");
        const bool pool = park_ready();
        long ce = e ? std::atol(e) : pool ? 4096 : 65536;
        if (ce <= 0) return false;
        if (pool) {
            if (end - b < 1024) return false;   // (the prompt itself is parked)
            while (end - b >= 2 * ce) ce *= 2;
        }
        return b / ce > a / ce;
    }
    // queued on each card's stream, as save_hckpt: the states as they are when the stream gets there. must: pin='s boundary
    void save_point(bool must) {
        if (!park_ready()) return save_hckpt();
        settle();
        const int ns = park_nst(), n = (int) hist.size(), back = std::max(points.empty() ? 0 : points.back().pos, park_upto(hist, n));
        if (n - back < PARK_NEAR && !must) return;
        if (shelf_room(ns, shelf_clock + shelf_rate(n - back, ns, true), !must, -1) <= 0) return;
        Point p;
        p.pos = n;
        while ((int) p.st.size() < ns) p.st.push_back(ppool.take());
        park_states(0, p.st, true);
        points.push_back(std::move(p));
    }
    // the read has ended, or was stopped (the cards are done with it), or slot 0's conversation has just been parked: its points parked
    void park_points(long guard = -1) {
        while (!points.empty() && points.back().pos > (int) hist.size()) points.pop_back();
        for (Point& p : points)
            if (!point_in(park, p)) park_guard = guard, park_one(0, false, false, false, &p);
        points_thin(points, (int) hist.size());
    }
    // the prompt goes on from all of slot 0's conversation: its end parked when it is a good way (Q4E_PARK_STEP, 512 tokens) behind the last
    // parked one (a long reply), for a next prompt that goes back behind this one's start
    void park_end() {
        static const int step = std::getenv("Q4E_PARK_STEP") ? std::atoi(std::getenv("Q4E_PARK_STEP")) : 512;
        const int n = (int) hist.size();
        if (step > 0 && n >= step && park_cap() && n - park_upto(hist, n) >= step) park_slot(0, false, true);
    }
    // slot 0 right after a prompt read, before a token was written (park_slot: a read prompt)
    bool park_as_read(int s) const {
        static const bool rck = [] { const char* e = std::getenv("Q4E_PARK_READ_CKPT"); return !(e && std::string(e) == "0"); }();
        return rck && s == 0 && ck_pos > 0 && read_end == (int) hist.size() && !k[0].slots.empty();
    }
    // slot s's conversation into the parked ones (none shorter than Q4E_PARK_MIN, 256; not twice, nor one that ends up to PARK_NEAR tokens
    // behind a parked one). Those of the least worth go to make room (shelf_room); one that is pinned or kept stays, and with only those left
    // the new one is not parked, said on stderr.
    // at_ckpt (slot 0): as it was at its checkpoint (ck_pos, before the opening of the prompt's reply: its rows up to there and the
    // recurrent states the checkpoint holds), so the same prompt sent again, or one that goes on with the reply written another way,
    // reads only what is new
    // pt: slot 0's first pt->pos tokens with the states a point took there (the read went on past it; the rows have not moved); the one at
    // the end of pin='s prefix is the entry that is kept
    // soft (17 Dec): a conversation the next prompt goes on from up to 90 % or more of it (a turn cut at the thinking budget and sent
    // again with a wrap-up, a tool call written again). These three are parked for the case that a prompt goes back there: what they throw
    // out is cheap to read again or has not been used for long (shelf_light), never the conversation of another agent at work (17 Dec: in
    // two_agents.py with a small pool, the prompt park of the turn a swap had brought in threw out the one the swap had just parked)
    // whole: parked whole whatever the checkpoint and whatever goes for it (read_through_slot0 and batch_grow look it up again by all its tokens)
    void park_slot(int s, bool at_ckpt = false, bool soft = false, bool whole = false) {
        const long guard = park_guard;   // (one park_slot only, whatever it does)
        const bool in = park_one(s, at_ckpt, soft, whole);
        if (s != 0) return;
        if (in) park_points(guard);   // (their rows are in the pool with it)
        else if (at_ckpt) point_ckpt();
    }
    // true: the pool has it, now or already
    bool park_one(int s, bool at_ckpt, bool soft, bool whole, const Point* pt = nullptr) {
        settle();
        const long guard = park_guard;
        park_guard = -1;
        static const int pmin = std::getenv("Q4E_PARK_MIN") ? std::atoi(std::getenv("Q4E_PARK_MIN")) : 256;
        // a read prompt (23 Dec): slot 0 parked right after a prompt read, before a token was written, is parked as at_ckpt: the same prompt
        // comes back when its request lost slot 0 to another conversation between the read and the first token (a BGEN refused, the request
        // tried again). Parked whole, it was as long as the prompt, and park_find's "n - 1 tokens at most" passed it over: 234,341 tokens read
        // again whole, 130 s, with the conversation in the pool. Q4E_PARK_READ_CKPT=0: as before
        const bool read_ck = park_as_read(s) && !whole && !pt && !at_ckpt;
        if (read_ck) at_ckpt = true;
        if (at_ckpt && (s != 0 || ck_pos < 0 || ck_pos > (int) hist.size())) return false;
        if (pt && (s != 0 || pt->pos <= 0 || pt->pos > (int) hist.size())) return false;
        const int cut = pt ? pt->pos : at_ckpt ? ck_pos : (int) slot_hist(s).size();
        const std::vector<int> h(slot_hist(s).begin(), slot_hist(s).begin() + cut);
        const int npos = (int) h.size();
        if (npos < pmin || !park_ready()) return false;
        const bool keep = pt && h == pin_prefix;
        for (Parked& p : park)
            if (p.toks == h) {
                shelf_use(p);
                if (keep) park_mark(p);
                return true;
            }
        int up = 0;
        if (const int ui = park_find(h.data(), npos, up); ui >= 0 && npos - up <= PARK_NEAR && !whole && !keep) return shelf_use(park[(size_t) ui]), true;
        ParkPlan P = park_plan(s, npos);
        const int np = (npos + PARK_POS - 1) / PARK_POS, ns = park_nst(), need = P.need + (pt ? 0 : ns);
        if (np + ns > ppool.total) return false;
        const auto pt0 = std::chrono::steady_clock::now();
        sync();
        // Room (11 Dec, two Hermes agents at once: of 9 prompts of the agent with the shorter conversation, 7 were read again whole,
        // ~35-49 s each, both thrown out of a pool they fitted in together; 31 Dec: by worth). Never a pinned one, nor a kept one (pin='s
        // prefix), nor the one park_touch has just marked (a prompt goes on from it after this parking)
        const bool light = (at_ckpt && !read_ck) || (pt && !keep) || soft, aside = (pt && !keep && pt->kind == Parked::POINT) || soft;
        int room = shelf_room(need, shelf_clock + shelf_rate(npos - up, P.need + ns, aside), light, guard);
        if (room < 0 && !light) {   // the pieces only the other slots still hold (their conversations' parked forms are gone): those are copied whole at their next parking
            for (size_t t = 0; t < plink.size(); ++t)
                if ((int) t != s) plink[t] = ParkLink{};
            room = (int) ppool.spare.size() >= need;
        }
        if (room <= 0) {
            // everything that could go is pinned or kept: said only when one of those is what stands in the way
            const size_t kept_n =
                (size_t) std::count_if(park.begin(), park.end(), [](const Parked& p) { return p.pin || p.keep; });
            if (kept_n && !light)
                std::fprintf(stderr, "q4e: slot %d's conversation (%d tokens, %.1f MB a card) not parked: no room, and "
                                     "the %zu parked conversations left are pinned or kept\n",
                             s, npos, park_bytes(npos) / 1e6, kept_n);
            return false;
        }
        Parked p;
        p.toks = h, p.geo = geo_upto(s, npos), p.used = ++park_clock, p.aside = aside;
        p.kind = pt ? pt->kind : at_ckpt ? park_kind(h, npos) : Parked::END;
        p.rows = std::move(P.rows);
        while ((int) p.rows.size() < np) p.rows.push_back(ppool.take());
        const float* const ck[2] = {k[0].ck, k[1].ck};
        if (pt) p.st = pt->st;   // (the same pieces)
        else
            while ((int) p.st.size() < ns) p.st.push_back(ppool.take());
        if (park_checks()) p.sums = park_sums(s, npos, at_ckpt ? ck : nullptr, pt ? &p.st : nullptr);
        park_rows(s, p.rows, P.from, npos, true, false, [](int) { return false; });
        if (!pt) park_states(s, p.st, true, at_ckpt ? ck : nullptr);
        pcopy.wait();   // (the cards' writes to the host rows are done: sync above)
        sync();
        park_tops(p.rows, P.from, npos);
        ParkLink& L = park_link(s);
        if (npos >= L.low) L.rows = p.rows, L.low = npos;
        shelf_add(std::move(p));
        if (keep) park_mark(park.back());   // pin='s prefix as an entry of its own (park_find gives it to every branch off the prefix)
        std::fprintf(stderr, "q4e: slot %d's conversation (%d tokens%s, %.1f MB a card; %d copied) parked in %.1f ms; %zu parked, %.2f GB\n", s, npos,
                     at_ckpt ? ", its prompt" : keep ? ", pin='s prefix" : pt ? ", a point" : "", park_bytes(npos) / 1e6, npos - P.from,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count(), park.size(), ppool.used() / 1e9);
        return true;
    }
    // the parked conversation that ids starts with, the longest (-1: none); its length in len
    int park_find(const int* ids, int n, int& len) const {
        std::vector<int> o;
        for (size_t i = 0; i < park.size(); ++i)
            if (!park[i].toks.empty() && (int) park[i].toks.size() <= n) o.push_back((int) i);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return park[(size_t) a].toks.size() > park[(size_t) b].toks.size(); });
        for (int i : o) {
            const std::vector<int>& t = park[(size_t) i].toks;
            if (t.back() != ids[t.size() - 1] || t[t.size() / 2] != ids[t.size() / 2] || !std::equal(t.begin(), t.end(), ids)) continue;   // (the ends first: many share their instructions)
            len = (int) t.size();
            return i;
        }
        len = 0;
        return -1;
    }
    // parked conversation i counts as used now: a park_slot before its unpark throws the others out first. park_slot moves the
    // indices (it erases the oldest), so the conversation is looked up again after it
    void park_touch(int i) { shelf_use(park[(size_t) i]), park_guard = park_clock; }   // (and the next park_slot keeps it)
    // the parked conversation that is exactly toks (-1: none); pinned, or not, so no park_slot throws it out meanwhile
    int park_exact(const std::vector<int>& toks) const {
        int len = 0;
        const int i = park_find(toks.data(), (int) toks.size(), len);
        return i >= 0 && len == (int) toks.size() ? i : -1;
    }
    void park_pin(int i, bool on) { park[(size_t) i].pin = on; }
    // a card's bytes a conversation of npos positions takes parked (what it shares with others counted too)
    size_t park_bytes(int npos) { return park_ready() ? (size_t) ((npos + PARK_POS - 1) / PARK_POS + park_nst()) * ppool.bytes : 0; }
    // parked conversation i into slot s (slot 0 in two tiers: its host rows, and into its cache when they fit there, else an empty cache)
    void unpark(int i, int s) {
        settle();
        const auto t0 = std::chrono::steady_clock::now();
        Parked& p = park[(size_t) i];
        const int npos = (int) p.toks.size();
        if (npos > scap(s)) throw std::runtime_error("q4e: a parked conversation longer than the slot");
        std::vector<Point> own;
        if (s == 0) own = points_of(p);
        sync();
        const bool tiered = s == 0 ? kv_tier : ((int) slot_host.size() > s && slot_host[(size_t) s]);
        const bool ident = tiered && npos <= (s == 0 ? kv_cache : slot_cache[(size_t) s]);   // (6 Dec: the cache the identity again, with the rows)
        const ParkLink L = park_link(s);   // rows the slot has already (what the two conversations share) stay where they are
        int kept = 0;
        auto there = [&](int j) {
            return (size_t) j < L.rows.size() && L.rows[(size_t) j] == p.rows[(size_t) j] && std::min((j + 1) * PARK_POS, npos) <= L.low - PARK_LAG;
        };
        for (int j = 0; j * PARK_POS < npos; ++j) kept += there(j);
        park_states(s, p.st, false);
        park_rows(s, p.rows, 0, npos, false, ident, there);
        pcopy.wait();
        sync();   // (the cards read the cached rows straight from the pieces)
        if (tiered && !(ident && kv_reident_slot(s, npos, false))) kv_empty_slot(s);
        sync();
        slot_hist(s) = p.toks;
        set_slot_images(s, p.geo);
        if (s == 0) adopted(), points = std::move(own);
        shelf_use(p), p.aside = false;
        plink[(size_t) s].rows = p.rows, plink[(size_t) s].low = npos;
        park_check(s, p, ident);
        std::fprintf(stderr, "q4e: a parked conversation (%d tokens, %d of its %zu pieces there already) into slot %d in %.1f ms\n", npos, kept, p.rows.size(), s,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    // ---- a parked conversation into slot 0 in place of slot 0's own (17 Dec 2026, Q4E_PARK_SWAP=0: off). Three Hermes agents at
    // 330-390k tokens each and a pool of 12000 MiB a card: two parked conversations fit, and slot 0 holds the third. But slot 0's
    // conversation was parked before the next one came out of the pool, so for that moment the pool had to hold all three, and
    // each turn's parking threw out the conversation the turn after it needed (13-16 Dec: 420 prompts of up to 368k tokens read
    // again whole, 9.7 hours of reading). 29 Dec: piece by piece, slot 0's rows into free pieces, then the other's rows of the same positions
    // into slot 0, and its pieces are free for the next ones. The same bytes as unpark. Only when parking slot 0's conversation the usual way
    // would throw out something. 31 Dec: when the exchange itself lacks room, what goes, in this order: the parked one's own points and earlier
    // prompts (their states stay, as slot 0's points: it is about to be there itself); its longer forms; of the two conversations' points all but the last
    // question's prompt; what else is cheap to read again; the last points
    bool park_swap(int& i) {   // (i follows the conversation when others go)
        static const bool on = [] { const char* e = std::getenv("Q4E_PARK_SWAP"); return !(e && std::string(e) == "0"); }();
        static const int pmin = std::getenv("Q4E_PARK_MIN") ? std::atoi(std::getenv("Q4E_PARK_MIN")) : 256;
        if (!on || !kv_tier || !park_ready() || i < 0 || i >= (int) park.size() || park[(size_t) i].pin || park[(size_t) i].keep) return false;
        settle();
        const bool rc = park_as_read(0);   // (a prompt just read: as its checkpoint has it, see park_slot)
        const int na = rc ? ck_pos : (int) hist.size(), nb = (int) park[(size_t) i].toks.size();
        if (na < pmin) return false;
        const std::vector<int> h(hist.begin(), hist.begin() + na);
        if (na - park_upto(h, na) <= PARK_NEAR) return false;   // parked already, or as good as: park_slot makes no room
        ParkPlan P = park_plan(0, na);
        const int npa = (na + PARK_POS - 1) / PARK_POS, npb = (int) park[(size_t) i].rows.size(), have = (int) P.rows.size(), ns = park_nst(), all = std::max(npa, npb);
        if ((int) ppool.spare.size() >= P.need + ns) return false;   // the usual way throws out nothing
        // the exchange tried on paper: a free piece whenever slot 0's conversation needs one; how many are missing
        auto lack = [&] {
            const Parked& B = park[(size_t) i];
            long av = (long) ppool.spare.size(), low = 0;
            for (int j = 0; j < all; ++j) {
                if (j >= have && j < npa) low = std::min(low, --av);
                if (j < npb && B.rows[(size_t) j].use_count() == 1) ++av;
            }
            return (int) std::max(-low, (long) ns - av);
        };
        std::vector<Point> own = points_of(park[(size_t) i]);
        if (lack() > 0) {
            size_t room = ppool.spare.size();   // what the usual parking frees without throwing out another conversation
            for (size_t j = 0; j < park.size(); ++j) {
                const Parked& q = park[j];
                if ((int) j != i && !q.pin && !q.keep && shelf_light(q)) room += (size_t) shelf_frees(q);
            }
            if (room >= (size_t) (P.need + ns)) return false;
            const long id = park[(size_t) i].id, used = park[(size_t) i].used;
            auto find = [&] {
                for (size_t j = 0; j < park.size(); ++j)
                    if (park[j].id == id) i = (int) j;
            };
            for (size_t j = park.size(); j-- > 0;) {
                const Parked& q = park[j];
                if (q.id == id || q.pin || q.keep || !park_starts(park[(size_t) i], q)) continue;
                shelf_drop(j), find();
            }
            auto few = [](std::vector<Point>& v) {   // the last question's prompt, else the last one
                if (v.empty()) return;
                size_t o = v.size() - 1;
                while (o > 0 && v[o].kind != Parked::ASK) --o;
                if (v[o].kind != Parked::ASK) o = v.size() - 1;
                const Point p = v[o];
                v.assign(1, p);
            };
            for (size_t j = park.size(); j-- > 0 && lack() > 0;) {   // the forms that went on from it another way (the prompt leaves them there)
                const Parked &q = park[j], &B = park[(size_t) i];
                if (q.id == id || q.pin || q.keep || (q.toks.size() - B.toks.size()) * 4 > B.toks.size() || !park_starts(q, B)) continue;
                shelf_drop(j), find();
            }
            if (lack() > 0) few(own), few(points);
            if (const int l = lack(); l > 0) shelf_room((int) ppool.spare.size() + l, 1e300, true, used), find();
            if (lack() > 0) own.clear(), points.clear();
            if (lack() > 0) return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        sync();
        Parked a, b = std::move(park[(size_t) i]);
        shelf_drop((size_t) i);
        a.toks = h, a.geo = geo_upto(0, na), a.rows = P.rows;
        P.rows.clear();
        const ParkLink L = park_link(0);
        const bool ident = nb <= kv_cache;
        const float* const ck[2] = {k[0].ck, k[1].ck};
        if (park_checks()) {
            a.sums = park_sums(0, na, rc ? ck : nullptr);
            for (Point& p : points) p.sums = park_sums(0, p.pos, nullptr, &p.st);
        }
        ParkLink still;   // the first pieces of b that others hold too (its instructions): still parked when b is in slot 0
        while ((still.low + PARK_POS) <= nb && b.rows[still.rows.size()].use_count() > 1) still.rows.push_back(b.rows[still.rows.size()]), still.low += PARK_POS;
        auto there = [&](int j) {
            return (size_t) j < L.rows.size() && L.rows[(size_t) j] == b.rows[(size_t) j] && std::min((j + 1) * PARK_POS, nb) <= L.low - PARK_LAG;
        };
        for (int j = 0; j < all;) {
            int e = j, t = 0;   // as many pieces at a time as there are free ones now, at least one
            for (; e < all && e - j < 64; ++e)
                if (e >= have && e < npa) {
                    if (t == (int) ppool.spare.size()) break;
                    ++t;
                }
            for (int x = std::max(j, have); x < std::min(e, npa); ++x) a.rows.push_back(ppool.take());
            const int a0 = std::max(P.from, j * PARK_POS), a1 = std::min(na, e * PARK_POS), b0 = j * PARK_POS, b1 = std::min(nb, e * PARK_POS);
            if (a0 < a1) park_rows(0, a.rows, a0, a1, true, false, [](int) { return false; }), pcopy.wait();
            if (b0 < b1) park_rows(0, b.rows, b0, b1, false, ident, there), pcopy.wait();
            sync();   // (the cards are done with the pieces)
            for (int x = j; x < std::min(e, npb); ++x) b.rows[(size_t) x].reset();
            j = e;
        }
        while ((int) a.st.size() < ns) a.st.push_back(ppool.take());
        park_states(0, a.st, true, rc ? ck : nullptr);
        park_states(0, b.st, false);   // (behind it on each card's stream)
        sync();
        park_tops(a.rows, P.from, na);
        a.used = ++park_clock, a.kind = rc ? park_kind(h, na) : Parked::END;
        for (Point& p : points) {   // (their rows are its first ones)
            if (p.pos < pmin || p.pos >= na || point_in(park, p)) continue;
            Parked q;
            q.toks.assign(h.begin(), h.begin() + p.pos), q.geo = geo_upto(0, p.pos), q.st = std::move(p.st), q.sums = std::move(p.sums);
            q.rows.assign(a.rows.begin(), a.rows.begin() + (p.pos + PARK_POS - 1) / PARK_POS);
            q.used = ++park_clock, q.kind = p.kind, q.aside = p.kind == Parked::POINT;
            shelf_add(std::move(q));
        }
        shelf_add(std::move(a));
        if (!(ident && kv_reident_slot(0, nb, false))) kv_empty();
        sync();
        hist = b.toks;
        set_slot_images(0, b.geo);
        adopted(), points = std::move(own);
        plink[0] = std::move(still);
        park_check(0, b, ident);
        std::fprintf(stderr, "q4e: slot 0's conversation (%d tokens) parked and a parked one (%d tokens) into slot 0 in %.1f ms, piece by "
                             "piece (parking first would have thrown out another)\n", na, nb,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }
    double t_cap = 0;   // seconds in capture_multi
    int n_cap = 0;
    // the graphs of multi windows of 1 .. TS rows (any layout: the kernels read it from d_mt / d_mtm), the window's and, with the
    // drafter, the MTP layer's; the indexer's selection always in (a slot may be past QSA_LONG)
    void capture_multi() {
        Acc acc{t_cap, n_cap};
        for (int m = 0; m < 2; ++m) {
            if (m && !k[0].dout.d && !k[0].dout.q8) break;   // no drafter (its head: rows of Q6_K, or Q8_0 as in UD-Q4_K_M and UD-Q5_K_XL)
            for (int T = 1; T <= TS; ++T) {
                s_T = T, s_multi = 1, s_long = true, s_mpos = m;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    if (m) enqueue_mtp(kc);
                    else
                        for (int p = 0; p < NPART; ++p) enqueue_wpart(kc, p);
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    CK(cudaGraphInstantiate(m ? &kc.mtmex[T] : &kc.mtex[T], gr, graph_flags()));
                    CK(cudaGraphDestroy(gr));
                }
            }
        }
        s_T = 0, s_multi = 0, s_long = false, s_mpos = false;
    }
    // one token of each of slots 0 .. n - 1 (toks[s] at the slot's next position); next[s]: the greedy token after it
    void window_multi(const int* toks, int n, int* next) {
        settle();
        if (n < 2 || n > nslot) throw std::runtime_error("q4e: a multi window takes 2 .. Q4E_SLOTS slots");
        window_lay(std::vector<int>((size_t) n, 1), toks, next, false);
    }
    // a multi window's layout on the host (k[0]'s h_mt, or h_mtm for the MTP layer): lay[s] rows of slot s, the first at pos[s]; its
    // rows (0: an empty layout)
    int lay_tab(MTab& m, const std::vector<int>& lay, const int* pos) const {
        if ((int) lay.size() > nslot) throw std::runtime_error("q4e: a layout of more slots than there are");
        m.n = 0, m.r0 = 0, m.p0 = 0;
        int row = 0, b = 0;
        for (int s = 0; s < (int) lay.size(); ++s) {
            const int r = lay[(size_t) s];
            if (r <= 0) continue;
            if (row + r > TS) throw std::runtime_error("q4e: a multi window of more than TS rows");
            const int e = m.n++;
            m.slot[e] = s, m.o[e] = row, m.r[e] = r, m.b[e] = b, m.pos[e] = pos[s];
            for (int j = 0; j < r; ++j) m.re[row + j] = e;
            if (s == 0) m.r0 = r, m.p0 = pos[s];
            row += r, b += r - 1;
        }
        return row;
    }
    // rows of several slots in one window: slot s's lay[s] tokens (toks: slot after slot) at its next positions, each row's sums as
    // in a window of that slot alone; next: each row's greedy token. snap: a draft window (each slot's rows but its last keep
    // snapshots; commit_lay picks). fold_md: the MTP layer right after it over every row (row j's pair: its argmax, its h, at the
    // position after it), as window()'s fold: row j's draft in fold_md[j], its probability in mprob[j], its MTP residual in m_out
    void window_lay(const std::vector<int>& lay, const int* toks, int* next, bool snap, int* fold_md = nullptr) {
        settle();
        hx_T = 0;
        Acc accw{t_win, n_win};
        const int n = (int) lay.size();
        std::vector<int> pos((size_t) n, 0), mpos((size_t) n, 0);
        for (int s = 0, row = 0; s < n; ++s) {
            auto& h = slot_hist(s);
            if ((int) h.size() + lay[s] > scap(s)) throw std::runtime_error("q4e: a slot is full");
            pos[(size_t) s] = (int) h.size(), mpos[(size_t) s] = (int) h.size() + 1;
            ple_ask(toks + row, lay[s], h);
            for (int j = 0; j < lay[s]; ++j, ++row) {
                emb_row(toks[row], (int) h.size(), k[0].h_wemb + row * N, s);
                ple_rows(toks[row], k[0].h_wple + row * N, h);
                h.push_back(toks[row]);
            }
        }
        const int T = lay_tab(*k[0].h_mt, lay, pos.data());
        lay_tab(*k[0].h_mtm, lay, mpos.data());
        if (T < 1) throw std::runtime_error("q4e: an empty multi window");
        std::memcpy(k[1].h_wemb, k[0].h_wemb, (size_t) T * N * 4);
        std::memcpy(k[1].h_wple, k[0].h_wple, (size_t) T * N * 4);
        *k[1].h_mt = *k[0].h_mt, *k[1].h_mtm = *k[0].h_mtm;
        const bool fold = fold_md != nullptr;
        if (fold && (!fold_ok || !k[0].mtmex[T])) throw std::runtime_error("q4e: no fold here");
        for (auto& kc : k) {
            *kc.h_wT = T;
            *kc.h_snap = snap ? 1 : 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.w_emb, kc.h_wemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.w_ple, kc.h_wple, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mt, kc.h_mt, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mtm, kc.h_mtm, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
        }
        for (auto& kc : k) {   // the graphs back to back, after both cards' copies
            CK(cudaSetDevice(kc.dev));
            CK(cudaGraphLaunch(kc.mtex[T], kc.st));
        }
        if (fold)   // the rows' tokens, their embeddings, the h rows, the MTP layer's graph: no host step between
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                k_fold_tok<<<1, 32, 0, kc.st>>>(kc.w_am, kc.f_peer, kc.f_own, kc.f_cnt, kc.c, T, kc.f_tok);
                fold_emb(kc, T);
                CK(cudaMemcpyAsync(kc.m_h, kc.w_res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, kc.st));
                CK(cudaMemcpyAsync(kc.d_snap, kc.h_zero, 4, cudaMemcpyHostToDevice, kc.st));
                CK(cudaGraphLaunch(kc.mtmex[T], kc.st));
            }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_wam, kc.w_am, 2 * T * 4, cudaMemcpyDeviceToHost, kc.st));
            if (fold) {
                CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
                CK(cudaMemcpyAsync(kc.h_ftok, kc.f_tok, T * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        CK(cudaSetDevice(k[0].dev));
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_wam[2 * t], v1 = k[1].h_wam[2 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_wam[2 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_wam[2 * t + 1], 4);
            next[t] = v1 > v0 ? i1 : i0;
        }
        if (fold) {
            mprob.resize(TMAX);
            for (int t = 0; t < T; ++t) {
                if (k[0].h_ftok[t] != next[t] || k[1].h_ftok[t] != next[t])
                    throw std::runtime_error("q4e: the fold's token of row " + std::to_string(t) + " is not the window's");
                fold_md[t] = draft_of(t, mprob[t]);
            }
        }
    }
    // after a draft window_lay: slot s keeps its first keep[s] + 1 rows (its states as after them; its other rows are dropped)
    void commit_lay(const std::vector<int>& lay, const int* keep) {
        settle();
        int b = 0;
        for (int s = 0; s < (int) lay.size(); ++s) {
            const int r = lay[s];
            if (r <= 0) continue;
            if (keep[s] < 0 || keep[s] >= r) throw std::runtime_error("q4e: commit_lay keeps a slot's rows 0 .. its count - 1");
            auto& h = slot_hist(s);
            h.resize(h.size() - (size_t) (r - 1 - keep[s]));
            if (keep[s] < r - 1)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    k_commit<<<dim3(32, kc.slots[s].nctab), 256, 0, kc.st>>>(kc.slots[s].ctab, b + keep[s]);
                }
            b += r - 1;
        }
    }
    // the MTP layer over one row of each slot with lay[s] 1 (slot after slot: toks, and m_h's rows, which the caller sets), slot s's
    // at position pos[s]; each row's draft and its probability (mprob), its MTP residual in m_out
    void mtp_lay(const std::vector<int>& lay, const int* toks, const int* pos, int* draft) {
        Acc acc{t_mtp, n_mtp};
        const int T = lay_tab(*k[0].h_mtm, lay, pos);
        if (T < 1 || !k[0].mtmex[T]) throw std::runtime_error("q4e: no MTP window of that layout");
        for (int s = 0, t = 0; s < (int) lay.size(); ++s)   // row t: slot s's pair j, its token at pos[s] + j
            for (int j = 0; j < lay[(size_t) s]; ++j, ++t) emb_row(toks[t], pos[s] + j, k[0].h_me + t * N, s);
        std::memcpy(k[1].h_me, k[0].h_me, (size_t) T * N * 4);
        *k[1].h_mtm = *k[0].h_mtm;
        for (auto& kc : k) {
            *kc.h_wT = T;
            *kc.h_snap = 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.m_e, kc.h_me, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mtm, kc.h_mtm, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaGraphLaunch(kc.mtmex[T], kc.st));
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        mprob.resize(TMAX);
        for (int t = 0; t < T; ++t) draft[t] = draft_of(t, mprob[t]);
    }
    // row t's draft from the MTP layer's argmax halves (h_mam), its probability over the draft vocabulary in p
    int draft_of(int t, float& p) const {
        const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
        int i0, i1;
        std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
        std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
        const float m = std::max(v0, v1);   // 1 / sum_c S_c exp(v_c - max)
        p = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
        return v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
    }
    // A test of the launch path, the kernels stay (28 Dec 2026, 404 Engine). In the trace of 27 Dec every kernel before a window's first fork and after its last join
    // ran about 0.65 us longer a KB of its code than the same kernel between them: 0.33 ms of 12.9 at 3 rows (results/trace-1227, design/launches/tools/slow.py).
    // Q4E_ON=fork0: an empty launch on the second stream beside the whole graph; Q4E_ON=forkp: a fork and its join in front of the graph's work and again behind it
    template <class F>
    static void beside(const Card& kc, F f) {
        auto fork = [&] {
            CK(cudaEventRecord(kc.evg, kc.st));
            CK(cudaStreamWaitEvent(kc.st2, kc.evg, 0));
            k_w_nop<<<1, 32, 0, kc.st2>>>();
            CK(cudaEventRecord(kc.evh, kc.st2));
        };
        auto join = [&] {
            CK(cudaStreamWaitEvent(kc.st, kc.evh, 0));
            k_w_nop<<<1, 32, 0, kc.st>>>();
        };
        auto pair = [&] { k_w_nop<<<1, 32, 0, kc.st>>>(), fork(), k_w_nop<<<1, 32, 0, kc.st>>>(), join(); };
        const bool a = on("fork0"), b = !a && on("forkp");
        if (a) fork();
        if (b) pair();
        f();
        if (a) join();
        if (b) pair();
    }
    void capture_win() {
        head_copies();
        s_hout = true;
        settle();
        for (int lg = 0; lg < 2; ++lg)
            for (int T = 0; T <= TS; ++T) {
#ifdef Q4E_TITAN
                if (T > titan_graph_t()) continue;   // Q4E_GRAPH_T
#endif
                s_T = T;
                s_long = lg;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    s_nrec = 0;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    beside(kc, [&] {
                        for (int p = 0; p < NPART; ++p) enqueue_wpart(kc, p);
                    });
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    if (s_nrec && s_nrec != kc.n_gtab) throw std::runtime_error("q4e: only some of a window's recurrences move their state");
                    kc.rec_w[lg][T] = s_nrec > 0, kc.hout[T] = qhead_ok(kc, T);
                    if (std::getenv("Q4E_GNODES") && kc.c == 0) {   // the window graph's nodes (kernels, copies, event waits), a T
                        size_t nn = 0;
                        CK(cudaGraphGetNodes(gr, nullptr, &nn));
                        std::fprintf(stderr, "q4e: window graph T %d%s: %zu nodes", T, lg ? " (long)" : "", nn);
                    }
                    size_t fr0 = 0, fr1 = 0, tot = 0;
                    CK(cudaMemGetInfo(&fr0, &tot));
                    CK(cudaGraphInstantiate(lg ? (T ? &kc.wexecL_t[T] : &kc.wexecL) : (T ? &kc.wexec_t[T] : &kc.wexec), gr, graph_flags()));
                    CK(cudaMemGetInfo(&fr1, &tot));
                    if (std::getenv("Q4E_GNODES") && kc.c == 0) std::fprintf(stderr, ", %.1f MB\n", ((double) fr0 - (double) fr1) / 1e6);
                    CK(cudaGraphDestroy(gr));
                }
            }
        s_T = 0;
        s_long = false;
        s_hout = false;
    }
    // T tokens at positions pos0.. through the model; next[t]: the greedy token after toks[t]; last: the last token's logits
    // after a draft window of T tokens (snap): keep the recurrent states of its first keep + 1 tokens, and PLE's history
    void commit(int keep, int T, int pos_after) {
        hist.resize(pos_after);
        if (keep >= T - 1) return;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (gdn_log(kc, T <= TS ? T : 0)) {   // the recurrence's states made again from the window's start and its log, the others' copies
                k_gdn_replay<<<dim3(16, kc.n_gtab), 256, 0, kc.st>>>(side ? kc.d_gtab1 : kc.d_gtab, keep);
                k_commit<<<dim3(32, kc.n_ctabl), 256, 0, kc.st>>>(kc.d_ctabl, keep);
            } else {
                k_commit<<<dim3(32, kc.n_ctab), 256, 0, kc.st>>>(kc.d_ctab, keep);
            }
        }
    }
    void sync() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
    }
    // Q4E_ON=twohost (28 Dec 2026, 404 Engine): both cards get their window at the same moment, card 1 from the helper thread (q4e_second.hpp). One thread sends card 0's graph first
    // (0.3 - 0.7 ms) and card 0 waits that long in its first exchange. The same work on the same streams in the same order: the same bits
    Second second;
    bool two_hosts() const {
#ifdef Q4E_TITAN
        return false;
#else
        return on("twohost") && k[0].wexec && k[1].wexec;
#endif
    }
    double t_prep = 0, t_wait = 0;   // window(): the host's part before the launches, the wait after them (seconds)
    std::FILE* xdump = std::getenv("Q4E_XDUMP") ? std::fopen(std::getenv("Q4E_XDUMP"), "wb") : nullptr;
    std::vector<float> xd;
    // fold_md (the fold, 5 Dec): the MTP layer right after the window on the cards, over its T rows' pairs (row j's argmax, h of row
    // j) at positions pos0 + 1.., as the catch-up after the window would read them for the rows the window keeps (a later round
    // writes over the rest); fold_md[j] and mprob[j]: row j's draft, as mtp_window gives them
    void window(const int* toks, int T, int pos0, int* next, std::vector<float>* last, bool snap = false, int* fold_md = nullptr) {
        Acc accw{t_win, n_win};
        const auto wt0 = std::chrono::steady_clock::now();
        if (T < 1 || T > TMAX) throw std::runtime_error("q4e: window size");
        ple_ask(toks, T, hist);
        for (int t = 0; t < T; ++t) {
            emb_row(toks[t], pos0 + t, k[0].h_wemb + t * N);
            ple_rows(toks[t], k[0].h_wple + t * N);
            hist.push_back(toks[t]);
        }
        std::memcpy(k[1].h_wemb, k[0].h_wemb, (size_t) T * N * 4);
        std::memcpy(k[1].h_wple, k[0].h_wple, (size_t) T * N * 4);
        const bool fold = fold_md != nullptr;
        const bool two = two_hosts() && !(T <= TS && k[0].hout[T]);   // each card's work of this window sent by a thread of its own, all of it at once
        const bool full = last || want_lg;   // (qhead)
        auto feed = [&](Card& kc) {   // the inputs
            *kc.h_pos = pos0;
            *kc.h_wT = T;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.w_emb, kc.h_wemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.w_ple, kc.h_wple, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            kc.h_snap[0] = snap ? 1 : 0, kc.h_snap[1] = side;
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 8, cudaMemcpyHostToDevice, kc.st));
        };
        const bool lg = pos0 + T - 1 >= QSA_LONG;   // a token of the window attends to QSA's selection
        if (T > TS || !k[0].wexec || !gdn_log(k[0], T) || !k[0].rec_w[lg][T]) settle();   // (before the inputs: they tell the cards the side)
        const bool lg1 = pos0 + T >= QSA_LONG;   // the MTP rows' last position pos0 + T
        auto fold_go = [&](Card& kc) {   // the rows' tokens, their embeddings, the h rows, the MTP layer's position, its graph: no host step between
            CK(cudaSetDevice(kc.dev));
            if (xdump && kc.c == 0) { xd.resize(2 * (size_t) T * N); CK(cudaMemcpyAsync(xd.data(), kc.w_mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, kc.st)); }   // (Q4E_XDUMP)
            k_fold_tok<<<1, 32, 0, kc.st>>>(kc.w_am, kc.f_peer, kc.f_own, kc.f_cnt, kc.c, T, kc.f_tok);
            fold_emb(kc, T);
            CK(cudaMemcpyAsync(kc.m_h, kc.w_res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, kc.st));
            *kc.h_pos1 = pos0 + 1;
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos1, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_zero, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaGraphLaunch(lg1 ? kc.mexecL_t[T] : kc.mexec_t[T], kc.st));
        };
        if (last) last->resize(VOCAB);
        auto back = [&](Card& kc) {   // what the host reads
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_wam, kc.w_am, 2 * T * 4, cudaMemcpyDeviceToHost, kc.st));
            if (fold) {
                CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
                CK(cudaMemcpyAsync(kc.h_ftok, kc.f_tok, T * 4, cudaMemcpyDeviceToHost, kc.st));
            }
            if (last)
                CK(cudaMemcpyAsync(last->data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) (T - 1) * (VOCAB / 2), (VOCAB / 2) * 4,
                                   cudaMemcpyDeviceToHost, kc.st));
        };
        const char* no_fold = "q4e: no fold here";
        if (!two)
            for (auto& kc : k) feed(kc);
        const auto wt1 = std::chrono::steady_clock::now();
        auto graph_of = [&](Card& kc) { return lg ? (T <= TS ? kc.wexecL_t[T] : kc.wexecL) : (T <= TS ? kc.wexec_t[T] : kc.wexec); };
        bool launched = false;   // sm_35 port: the base graph's generic (s_T=0) kernels fault on Kepler, so a TITAN
        if (two) {
            if (fold && (!fold_ok || T > TS || !k[0].mexec_t[T])) throw std::runtime_error(no_fold);
            second.both([&](int c) {
                Card& kc = k[c];
                feed(kc);
                CK(cudaGraphLaunch(graph_of(kc), kc.st));
                if (fold) fold_go(kc);
                back(kc);
            });
            launched = true;
        } else
        for (auto& kc : k)   // the graphs back to back, after both cards' copies
            if (kc.wexec) {
                CK(cudaSetDevice(kc.dev));
#ifdef Q4E_TITAN
                if (T > titan_graph_t()) continue;   // build: run the parts below instead of the base graph
                CK(cudaGraphLaunch(lg ? kc.wexecL_t[T] : kc.wexec_t[T], kc.st));
#else
                CK(cudaGraphLaunch(graph_of(kc), kc.st));
#endif
                launched = true;
            }
#ifdef Q4E_TITAN
        s_T = T;   // the direct path runs the specialized kernels for every window (with_T covers 1..16)
#else
        s_T = T <= TS ? T : 0;
#endif
        s_long = lg;
        s_nrec = 0;
        s_hout = true;
        const bool hout = launched ? T <= TS && k[0].hout[T] : qhead_ok(k[0], s_T);
        if (!launched)   // Q4E_PROF / Q4E_GRAPH=0 / a window above Q4E_GRAPH_T: the parts in turn, timed
            for (int p = 0; p < NPART; ++p)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    enqueue_wpart(kc, p);
                }
        s_hout = false;
        if (hout)
            for (auto& kc : k) main_head(kc, T, full);
        hx_T = hout && !full ? T : 0;
        if (launched ? T <= TS && k[0].rec_w[lg][T] : s_nrec > 0) side ^= 1;
        if (fold && !two) {
            if (!fold_ok || T > TS || !k[0].wexec || !k[0].mexec_t[T]) throw std::runtime_error(no_fold);
            for (auto& kc : k) fold_go(kc);
        }
        // the copies after both launches: a copy to pageable memory waits for its card, and a card waits for the other
        if (!two)
            for (auto& kc : k) back(kc);
        const auto wt2 = std::chrono::steady_clock::now();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        t_prep += std::chrono::duration<double>(wt1 - wt0).count();
        t_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - wt2).count();
        CK(cudaSetDevice(k[0].dev));
        prof_collect();
        if (xdump && fold) {   // Q4E_XDUMP=FILE: a folded window's rows, what the output head reads and what the draft head reads: T, then [2 T][N] floats
            CK(cudaMemcpy(xd.data() + (size_t) T * N, k[0].w_mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost));
            std::fwrite(&T, 4, 1, xdump), std::fwrite(xd.data(), 4, 2 * (size_t) T * N, xdump), std::fflush(xdump);
        }
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_wam[2 * t], v1 = k[1].h_wam[2 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_wam[2 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_wam[2 * t + 1], 4);
            next[t] = v1 > v0 ? i1 : i0;
        }
        if (fold) {
            mprob.resize(TMAX);
            for (int t = 0; t < T; ++t) {
                if (k[0].h_ftok[t] != next[t] || k[1].h_ftok[t] != next[t])
                    throw std::runtime_error("q4e: the fold's token of row " + std::to_string(t) + " is not the window's");
                const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
                int i0, i1;
                std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
                std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
                fold_md[t] = v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
                const float m = std::max(v0, v1);
                mprob[t] = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
            }
        }
    }

    // ---------------------------------------------------------------- the drafter: the MTP layer over a window (q4e_win.cuh k_mtp_in)
    // m_e: the tokens' embeddings, m_h: the h rows (the residual the main model left at the position before each); out: m_out
    // (this layer's residual, for the next draft) and m_am (each token's draft: the best of this card's draft vocabulary half)
    static void enqueue_mtp(const Card& kc) {
        // eh_proj once over the T x HC rows [t][s] (the matrix read once, not a stream at a time: row t HC + s lands at w_res's
        // t D + s N; the same sums, 5 Dec) for windows of up to TS / HC; Q4E_OFF=ehone: a stream at a time
        const bool one = s_T >= 1 && HC * s_T <= TS && !off("ehone");
        // Q4E_ON=ehtwo (27 Dec, 404 Engine; the same sums): 5 to 8 rows in two such launches (k_bq8 keeps the sums of at most 16): the matrix read twice, not
        // four times
        const bool two = !one && s_T >= 1 && s_T <= 8 && !off("ehone") && on("ehtwo");
        kc.xi = 0;
        s_rot[kc.c] = s_lrot[kc.c] = false;
        k_mtp_in<<<dim3(HC + 1, tg()), 256, 0, kc.st>>>(kc.m_e, kc.m_h, kc.enorm, kc.hnorm, kc.m_x, EPS, kc.d_T, one || two ? 1 : 0);
        // Q4E_ON=ehw (28 Dec, q4e_eh.cuh; the same bits): the four streams' common half once, all rows in one wave (3 rows: 182 -> 43 us)
        const bool ehw = (one || two) && kc.eh.q8 && kc.eh.nrows == N && kc.eh.ncols == 2 * N && nsm() == 56 && on("ehw") && leap_eh(s_T, kc.eh.q8, kc.eh.q8d, kc.m_x, kc.w_res, kc.st);
        if (ehw) {
        } else if (one)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value, T4 = HC * T;
                if constexpr (T4 <= TS)
                    k_bq8<4, 16, T4><<<(kc.eh.nrows + 31) / 32, 256, 0, kc.st>>>(kc.eh.q8, kc.eh.q8d, kc.eh.ncols, kc.m_x, 2 * N, kc.w_res, N, kc.eh.nrows,
                                                                                 kc.d_iota + T4, 1.f, 0, nullptr, 0);
            });
        else if (two)
            for (int i = 0, na = (s_T + 1) / 2, nb = s_T - na; i < 2; ++i)
                with_n(i ? nb : na, [&](auto nn) {
                    constexpr int T4 = HC * decltype(nn)::value;
                    const size_t t0 = i ? na : 0;
                    if constexpr (T4 <= TS)
                        k_bq8<4, 16, T4><<<(kc.eh.nrows + 31) / 32, 256, 0, kc.st>>>(kc.eh.q8, kc.eh.q8d, kc.eh.ncols, kc.m_x + t0 * HC * 2 * N, 2 * N,
                                                                                     kc.w_res + t0 * D, N, kc.eh.nrows, kc.d_iota + T4, 1.f, 0, nullptr, 0);
                });
        else
            for (int c = 0; c < HC; ++c) bq8(kc, kc.eh, kc.m_x + (size_t) c * TMAX * 2 * N, 2 * N, kc.w_res + c * N, D);
        if (!solo_on(kc)) k_w_part<<<dim3(D / 256, tg()), 256, 0, kc.st>>>(kc.w_res, kc.w_sqp, kc.d_T);
        enqueue_wpart(kc, 1, &kc.mtp);
        enqueue_wpart(kc, 2, &kc.mtp);
        const bool jn = s_joint[kc.c];   // (solo: the exchange waits for the mixer's launch, and the residual is whole behind that)
        if (!jn) CK(cudaMemcpyAsync(kc.m_out, kc.w_res, (size_t) tg() * D * 4, cudaMemcpyDeviceToDevice, kc.st));
        w_hc_mix(kc, kc.hh_norm, kc.hh_down, kc.hh_up);
        if (jn) CK(cudaMemcpyAsync(kc.m_out, kc.w_res, (size_t) tg() * D * 4, cudaMemcpyDeviceToDevice, kc.st));
        // Q4E_ON=dhead (28 Dec, 404 Engine): the head and k_w_argmax_p in one launch, the logits not kept (Q4E_TREESTAT reads them). The same drafts; their
        // probabilities to the last bits
        if (kc.hdq.P && s_T >= 1 && on("qhead") && on("dhead") && !s_multi && !std::getenv("Q4E_TREESTAT") &&
            head_go(s_T, HeadCall{kc.hdq, kc.dout.d, 0, kc.w_mixed, kc.m_am, nullptr, kc.hdq_w, kc.hdq_o, kc.d_hbest, kc.d_hdone, kc.d_pos, couple(kc) ? (const void*) kc.d_nk : (const void*) kc.f_none}, true, kc.st)) return;
        if (!kc.dout.q8 && kc.dout.type == T_Q6_K && s_T >= 1 && s_T <= 8 && on("dhead") && !std::getenv("Q4E_TREESTAT")) {
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= 8) {
                    constexpr int NG = T <= TG ? 1 : 2, TN = (T + NG - 1) / NG;   // (7: two groups of 4, the eighth row is nobody's)
                    const size_t sm = (size_t) TN * (N / 64) * 68 * 4;
                    if (couple(kc))
                        k_d_head_n<TN><<<dim3(std::min(nsm(), DH_BLOCKS) / NG, NG), 640, sm, kc.st>>>(kc.dout.d, kc.w_mixed, N, kc.nd, kc.m_am, kc.d_dtab,
                                                                                                    (unsigned*) (kc.d_dtab + TMAX * DH_BLOCKS * 4), kc.d_dids, kc.d_pos, kc.d_nk);
                    else
                    k_d_head<TN><<<dim3(std::min(nsm(), DH_BLOCKS) / NG, NG), 640, sm, kc.st>>>(kc.dout.d, kc.w_mixed, N, kc.nd, kc.m_am, kc.d_dtab,
                                                                                              (unsigned*) (kc.d_dtab + TMAX * DH_BLOCKS * 4));
                }
            });
            return;
        }
        if (kc.dout.q8)   // a Q8_0 head (UD-Q5_K_XL): the draft rows the same way
            bq8(kc, kc.dout, kc.w_mixed, N, kc.m_logits, kc.nd);
        else if (s_T >= 3)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                k_bk<T_Q6_K, 4, T><<<(kc.nd + 127) / 128, 256, 0, kc.st>>>(kc.dout.d, kc.dout.rb, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
            });
        else if (s_T)
            k_bk<T_Q6_K, 4, 8><<<(kc.nd + 127) / 128, 256, 0, kc.st>>>(kc.dout.d, kc.dout.rb, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
        else k_bk<T_Q6_K, 4><<<(kc.nd + 127) / 128, 256, 0, kc.st>>>(kc.dout.d, kc.dout.rb, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
        k_w_argmax_p<<<tg(), 1024, 0, kc.st>>>(kc.m_logits, kc.nd, kc.nd, kc.m_am, kc.d_T);
    }
    void capture_mtp() {
        for (int lg = 0; lg < 2; ++lg)
            for (int T = 0; T <= TS; ++T) {
#ifdef Q4E_TITAN
                if (T > titan_graph_t()) continue;   // Q4E_GRAPH_T
#endif
                s_T = T;
                s_long = lg;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    beside(kc, [&] { enqueue_mtp(kc); });
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    CK(cudaGraphInstantiate(lg ? (T ? &kc.mexecL_t[T] : &kc.mexecL) : (T ? &kc.mexec_t[T] : &kc.mexec), gr, graph_flags()));
                    CK(cudaGraphDestroy(gr));
                }
            }
        s_T = 0;
        s_long = false;
    }
    // the window and MTP graphs once more, after a change of the switch lists (Q4E_SWEEP)
    void recapture(bool mtp) {
        settle();
        sync();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            auto drop = [](cudaGraphExec_t& g) {
                if (g) CK(cudaGraphExecDestroy(g));
                g = nullptr;
            };
            drop(kc.wexec), drop(kc.wexecL), drop(kc.mexec), drop(kc.mexecL);
            for (int T = 0; T <= TS; ++T) drop(kc.wexec_t[T]), drop(kc.wexecL_t[T]), drop(kc.mexec_t[T]), drop(kc.mexecL_t[T]);
        }
        capture_win();
        if (mtp) capture_mtp();
    }
    // Q4E_ON=couple,khead,dhead (28 Dec 2026, 404 Engine; q4e_noise.hpp): a reply at a temperature: the windows answer with the drawn token and the draft layer guesses that one. The
    // same graphs for every reply: the temperature and the key are read from the card's memory, temperature 0 gives the kernels' answers without it
    static bool couple(const Card& kc) { return on("couple") && !s_multi && kc.d_nk && (kc.nd + 3) / 4 <= CP_TURNS * (std::min(nsm(), DH_BLOCKS) / 2) * 20; }
    bool noise(float temp, uint64_t seed) {   // from the next window on; false: this engine's heads do not know it
        want_lg = false;
        if (!on("couple") || !on("khead") || !on("dhead") || k[0].out.q8 || k[0].out.type != T_Q6_K) return false;
        for (auto& kc : k) {
            *kc.h_nk = NoiseKey{temp, (uint32_t) seed, (uint32_t) (seed >> 32), 0};
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.d_nk, kc.h_nk, sizeof(NoiseKey), cudaMemcpyHostToDevice, kc.st));
        }
        CK(cudaSetDevice(k[0].dev));
        return true;
    }
    // the draft vocabulary (uint32 ids) by halves: card c's output rows for its half
    void load_drafter(const std::string& vocab_path) {
        std::ifstream f(vocab_path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("q4e: no draft vocabulary " + vocab_path);
        std::vector<uint32_t> v((size_t) f.tellg() / 4);
        f.seekg(0);
        f.read((char*) v.data(), (std::streamsize) v.size() * 4);
        const GTensor& o = g.t("output.weight");
        const size_t half = (v.size() + 1) / 2;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            kc.dids.assign(v.begin() + kc.c * half, v.begin() + std::min(v.size(), (kc.c + 1) * half));
            kc.nd = (int) kc.dids.size();
            std::vector<std::pair<int, int>> rows;
            for (int id : kc.dids) rows.push_back({id, 1});
            kc.dout = mat(o, take_rows(o, rows), N);
            if (kc.hdq.P) {
                CK(cudaFree(kc.hdq.P));
                CK(cudaFree(kc.hdq.se));
                kc.hdq = HeadCopy{};
            }
            kc.m_logits = dalloc((size_t) TMAX * kc.nd);
            CK(cudaMalloc(&kc.d_dids, kc.dids.size() * 4));
            CK(cudaMemcpy(kc.d_dids, kc.dids.data(), kc.dids.size() * 4, cudaMemcpyHostToDevice));
        }
        const char* e = std::getenv("Q4E_DRAFT_DYN");
        dyn = std::max(0, std::min(e ? std::atoi(e) : 0, std::min(k[0].nd, k[1].nd) / 2));
        for (auto& kc : k)
            if (!kc.dout.d || !kc.out.d || kc.dout.rb != kc.out.rb) dyn = 0;
        dv_in.assign(VOCAB, 0), dv_at = 0;
        for (auto& kc : k)
            for (int id : kc.dids) dv_in[(size_t) id] = 1;
        for (auto& kc : k) kc.dids0.assign(kc.dids.end() - dyn, kc.dids.end());
        std::fprintf(stderr, "q4e: drafter: the MTP layer, %zu draft tokens%s\n", v.size(),
                     dyn ? (", " + std::to_string(2 * dyn) + " of them for the chat's own words").c_str() : "");
    }
    // the chat's own words in the draft list (28 Dec 2026, 404 Engine; Q4E_DRAFT_DYN=n rows a card, 0: off). The draft layer can offer only
    // the words of its list (49k of 248k); what it lacks most is what the chat itself brings: names, the identifiers of the user's code. The
    // last n rows of each card's half of the list take such words as they come up (a prompt's, then each window's), the oldest leaving
    // first; a row is copied from the output matrix of the card that holds it, between two windows. A list made for this has its least
    // used words at the end of each half (data/draft_vocab_turbo.bin). Drafts only: the replies stay
    int dyn = 0;
    std::vector<uint8_t> dv_in;   // the word is in the list now
    // the list as it was loaded (the command line's prompts are chats of their own: none may profit from the words of the one before)
    void dyn_reset() {
        if (!dyn) return;
        for (auto& kc : k)
            for (int i = 0; i < dyn; ++i) dv_in[(size_t) kc.dids[(size_t) (kc.nd - dyn + i)]] = 0;
        for (auto& kc : k)
            for (int i = 0; i < dyn; ++i) dv_in[(size_t) kc.dids0[(size_t) i]] = 1;
        for (auto& kc : k)
            for (int i = 0; i < dyn; ++i)
                if (kc.dids[(size_t) (kc.nd - dyn + i)] != kc.dids0[(size_t) i]) dyn_put(kc, kc.nd - dyn + i, kc.dids0[(size_t) i]);
        dv_at = 0;
        CK(cudaSetDevice(k[0].dev));
    }
    void dyn_put(Card& kc, int r, int t) {   // row r of the card's half of the list: word t
        Card& from = k[t / (VOCAB / 2)];
        kc.dids[(size_t) r] = t;
        const uint8_t* src = from.out.d + (size_t) (t % (VOCAB / 2)) * from.out.rb;
        uint8_t* dst = kc.dout.d + (size_t) r * kc.dout.rb;
        CK(cudaSetDevice(kc.dev));
        if (from.dev == kc.dev) CK(cudaMemcpyAsync(dst, src, kc.dout.rb, cudaMemcpyDeviceToDevice, kc.st));
        else CK(cudaMemcpyPeerAsync(dst, kc.dev, src, from.dev, kc.dout.rb, kc.st));
        CK(cudaMemcpyAsync(kc.d_dids + r, &kc.dids[(size_t) r], 4, cudaMemcpyHostToDevice, kc.st));
        if (kc.hdq.P) head_put(kc.hdq, kc.dout.d, r, t, true, kc.st);
    }
    size_t dv_at = 0;             // the slot to take next: card dv_at % 2, its row nd - dyn + dv_at / 2
    void dyn_words(const int* ids, int n) {
        if (!dyn || n <= 0) return;
        std::vector<int> add;   // newest first, at most as many as there are slots
        for (int i = n - 1; i >= 0 && (int) add.size() < 2 * dyn; --i) {
            const int t = ids[i];
            if (t < 0 || t >= VOCAB || dv_in[(size_t) t]) continue;
            dv_in[(size_t) t] = 1;
            add.push_back(t);
        }
        if (add.empty()) return;
        for (size_t j = add.size(); j-- > 0;) {
            const int t = add[j];
            Card& kc = k[dv_at % 2];
            const int r = kc.nd - dyn + (int) (dv_at / 2);
            dv_at = (dv_at + 1) % (size_t) (2 * dyn);
            dv_in[(size_t) kc.dids[(size_t) r]] = 0;
            dyn_put(kc, r, t);
        }
        CK(cudaSetDevice(k[0].dev));
    }
    // the MTP layer over T (token, h) pairs at positions pos0..; m_h must hold the h rows already; returns each pair's draft
    std::vector<float> mprob;   // mtp_window's drafts' probabilities (the gate: Q4E_DRAFT_MIN_P)
    double t_mtp = 0, t_win = 0;   // host seconds in the drafter's windows and the main windows (Q4E_MTP)
    int n_mtp = 0, n_win = 0;
    struct Acc {
        double& a;
        int& n;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Acc() {
            a += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++n;
        }
    };
    void mtp_window(const int* toks, int T, int pos0, int* draft) {
        Acc acc{t_mtp, n_mtp};
        for (int t = 0; t < T; ++t) emb_row(toks[t], pos0 + t, k[0].h_me + t * N);   // (pairs: the token at pos0 + t)
        std::memcpy(k[1].h_me, k[0].h_me, (size_t) T * N * 4);
        const bool two = two_hosts();
        auto go = [&](Card& kc) {
            *kc.h_pos = pos0;
            *kc.h_wT = T;
            *kc.h_snap = 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.m_e, kc.h_me, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
            const bool lg = pos0 + T - 1 >= QSA_LONG;
#ifdef Q4E_TITAN
            CK(cudaGraphLaunch(lg ? (T <= titan_graph_t() ? kc.mexecL_t[T] : kc.mexecL) : (T <= titan_graph_t() ? kc.mexec_t[T] : kc.mexec), kc.st));
#else
            CK(cudaGraphLaunch(lg ? (T <= TS ? kc.mexecL_t[T] : kc.mexecL) : (T <= TS ? kc.mexec_t[T] : kc.mexec), kc.st));
#endif
            if (two) CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
        };
        if (two) second.both([&](int c) { go(k[c]); });
        else {
            for (auto& kc : k) go(kc);
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        mprob.resize(TMAX);
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
            draft[t] = v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
            // the draft's probability over the draft vocabulary: 1 / sum_c S_c exp(v_c - max)
            const float m = std::max(v0, v1);
            mprob[t] = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
        }
    }
    // device copies of residual rows on both cards (src, dst: [row][D] buffers)
    void copy_rows(float* Card::*dst, int d0, float* Card::*src, int s0, int n) {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.*dst + (size_t) d0 * D, kc.*src + (size_t) s0 * D, (size_t) n * D * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
    }

    void capture() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
            enqueue(kc);
            CK(cudaStreamEndCapture(kc.st, &gr));
            CK(cudaGraphInstantiate(&kc.gexec, gr, graph_flags()));
            CK(cudaGraphDestroy(gr));
        }
    }

    // Q4E_TABLES_RAM=0: a row that is not in the page cache is a read from the disk, and ple_rows would wait for them one at a time.
    // This asks for the rows of n tokens after history h at once (MADV_WILLNEED starts the reads and returns), so they overlap; the
    // rows are the ones ple_rows takes, and a hint changes no byte. With the table in the engine's own memory: nothing.
    bool ple_file = false;
    std::vector<uintptr_t> ple_pages;
    void ple_ask(const int* toks, int n, const std::vector<int>& h) {
        if (!ple_file) return;
        const long nh = (long) h.size();
        auto at = [&](long i) {
            const int t = i < 0 ? -1 : i < nh ? h[(size_t) i] : toks[i - nh];
            return t >= IMAGE_TOK ? ple_image : t;
        };
        static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
        const size_t rb = ple_tab->row_bytes();
        ple_pages.clear();
        for (long p = nh; p < nh + n; ++p) {
            int ctx[3] = {at(p), 0, 0};
            bool cut = false;
            for (int s = 1; s < 3; ++s) {
                const int t = cut ? -1 : at(p - s);
                cut = cut || t < 0 || t == ple_eos;
                ctx[s] = cut ? ple_eos : t;
            }
            for (int m = 2; m <= 3; ++m) {
                uint64_t mixed = (uint64_t) (int64_t) ctx[0] * ple_mult[0];
                for (int j = 1; j < m; ++j) mixed ^= (uint64_t) (int64_t) ctx[j] * ple_mult[j];
                for (int gi = 0; gi < 8; ++gi) {
                    const int hd = (m - 2) * 8 + gi;
                    const uintptr_t a = (uintptr_t) (ple_data + (mixed % ple_voc[hd] + ple_off[hd]) * rb);
                    for (uintptr_t q = a / page * page; q < a + rb; q += page) ple_pages.push_back(q);
                }
            }
        }
        std::sort(ple_pages.begin(), ple_pages.end());
        for (size_t i = 0; i < ple_pages.size();) {   // neighbouring pages in one call
            size_t j = i + 1;
            while (j < ple_pages.size() && ple_pages[j] <= ple_pages[j - 1] + page) ++j;
            madvise((void*) ple_pages[i], ple_pages[j - 1] + page - ple_pages[i], MADV_WILLNEED);
            i = j;
        }
    }
    void ple_rows(int tok, float* e) { ple_rows(tok, e, hist); }
    void ple_rows(int tok, float* e, const std::vector<int>& h) {
        // the token and its two predecessors; an EOS (or the sequence start) cuts the window; an image cell is the image token
        auto pt = [&](int t) { return t >= IMAGE_TOK ? ple_image : t; };
        int ctx[3];
        ctx[0] = pt(tok);
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int i = (int) h.size() - s;
            const int t = cut || i < 0 ? -1 : pt(h[i]);
            cut = cut || t < 0 || t == ple_eos;
            ctx[s] = cut ? ple_eos : t;
        }
        const size_t rb = ple_tab->row_bytes();
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t) (int64_t) ctx[0] * ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) (int64_t) ctx[j] * ple_mult[j];
            for (int gi = 0; gi < 8; ++gi) {
                const int h = (n - 2) * 8 + gi;
                const uint64_t row = mixed % ple_voc[h] + ple_off[h];
                table_row((int) ple_tab->type, ple_data + row * rb, 128, e + h * 128);
            }
        }
    }
    // a token's input vector: its row of the token table, or for an image cell (slot's, at `cell`) the picture's encoder row
    void emb_row(int tok, int cell, float* y, int slot = 0) const {
        if (tok >= IMAGE_TOK) {
            for (const Image& im : sgeo[(size_t) slot])
                if (cell >= im.cell && cell < im.cell + im.n) {
                    if (!im.rows) break;
                    std::memcpy(y, im.rows + (size_t) (cell - im.cell) * N, (size_t) N * 4);
                    return;
                }
            throw std::runtime_error("q4e: image cell " + std::to_string(cell) + " without its row");
        }
        if (tok < 0 || tok >= VOCAB) throw std::runtime_error("q4e: token " + std::to_string(tok) + " outside the vocabulary");
        table_row((int) tok_embd->type, tok_data + (size_t) tok * tok_embd->row_bytes(), N, y);
    }
    // slot s's pictures (in order, cells of its conversation as the request numbers them): the rows for the reads, and the rotary
    // table of the slot's whole context on both cards (as Strata's set_images); none: a cell's position is the cell again
    void set_slot_images(int s, const std::vector<Image>& images) {
        const int cap = scap(s);
        int end = 0;
        for (const Image& im : images) {
            if (im.nx < 1 || im.ny < 1 || im.n != im.nx * im.ny) throw std::runtime_error("q4e: an image's cells are not its grid");
            if (im.cell < end || im.cell + im.n > cap) throw std::runtime_error("q4e: images out of order or past the slot's context");
            end = im.cell + im.n;
        }
        if (!images.empty() && !k[0].rtab) throw std::runtime_error("q4e: images need --vision");
        std::vector<Image>& g = sgeo[(size_t) s];
        const bool same = g.size() == images.size() && std::equal(images.begin(), images.end(), g.begin(), [](const Image& a, const Image& b) {
                              return a.cell == b.cell && a.n == b.n && a.nx == b.nx && a.ny == b.ny;
                          });
        g = images;
        if (same) return;   // the rows change, the positions do not
        std::vector<int> tab;
        if (!images.empty()) {
            tab.resize((size_t) (cap + 1) * 3);
            int p = 0;
            size_t i = 0;
            for (int c = 0; c < cap;) {
                if (i < images.size() && c == images[i].cell) {
                    const Image& im = images[i++];
                    for (int j = 0; j < im.n; ++j) {
                        tab[(size_t) (c + j) * 3] = p;
                        tab[(size_t) (c + j) * 3 + 1] = p + j / im.nx;
                        tab[(size_t) (c + j) * 3 + 2] = p + j % im.nx;
                    }
                    c += im.n;
                    p += std::max(im.nx, im.ny);
                } else {
                    tab[(size_t) c * 3] = tab[(size_t) c * 3 + 1] = tab[(size_t) c * 3 + 2] = p++;
                    ++c;
                }
            }
            tab[(size_t) cap * 3] = tab[(size_t) cap * 3 + 1] = tab[(size_t) cap * 3 + 2] = p;   // the MTP layer's pair past the slot
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
            int* dt = s == 0 ? kc.rtab : kc.srt[(size_t) s];
            if (!tab.empty()) CK(cudaMemcpy(dt, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
            if (s == 0) {
                const RotTab rt{tab.empty() ? 0 : 1, kc.rtab};
                CK(cudaMemcpyToSymbol(c_rot, &rt, sizeof rt));
            }
            if (kc.d_sp)   // the slot's entry in every layer's slot table (the multi windows)
                for (int l = 0; l <= NL; ++l) {
                    const size_t e = (size_t) l * kc.nsl + s;
                    kc.h_sp[e].rtab = tab.empty() ? nullptr : dt;
                    CK(cudaMemcpy(kc.d_sp + e, &kc.h_sp[e], sizeof(SPtr), cudaMemcpyHostToDevice));
                }
        }
    }
    void set_images(const std::vector<Image>& images) { set_slot_images(0, images); }
    void drop_rows(int s) {   // the request's rows go away; the grids (the positions) stay
        for (Image& im : sgeo[(size_t) s]) im.rows = nullptr;
    }
    // slot s's pictures up to position npos, rows left out (for its conversation's copy elsewhere)
    std::vector<Image> geo_upto(int s, int npos) const {
        std::vector<Image> v;
        for (Image im : sgeo[(size_t) s])
            if (im.cell < npos) im.rows = nullptr, v.push_back(im);
        return v;
    }

    // one token at position pos; returns the greedy next token; with out, the whole vocabulary's logits too
    int step(int tok, int pos, std::vector<float>* out) {
        settle();
        if (!use_graph && MAXPOS > DENSE_MAX)   // Q4E_PROF past DENSE_MAX: windows only (--window)
            throw std::runtime_error("q4e: without graphs a token alone is dense: the context is at most " + std::to_string(DENSE_MAX));
        emb_row(tok, pos, k[0].h_emb);
        ple_ask(&tok, 1, hist);
        ple_rows(tok, k[0].h_pe);
        std::memcpy(k[1].h_emb, k[0].h_emb, N * 4);
        std::memcpy(k[1].h_pe, k[0].h_pe, N * 4);
        for (auto& kc : k) {
            *kc.h_pos = pos;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.emb, kc.h_emb, N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.ple_emb, kc.h_pe, N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            if (use_graph) CK(cudaGraphLaunch(kc.gexec, kc.st));
        }
        if (!use_graph)
            for (int p = 0; p < NPART; ++p)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    enqueue_part(kc, p);
                }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_am, kc.am, 8, cudaMemcpyDeviceToHost, kc.st));
        }
        hist.push_back(tok);
        if (out) {
            out->resize(VOCAB);
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                CK(cudaMemcpyAsync(out->data() + kc.c * (VOCAB / 2), kc.logits, (VOCAB / 2) * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        CK(cudaSetDevice(k[0].dev));
        prof_collect();
        const float v0 = k[0].h_am[0], v1 = k[1].h_am[0];
        int i0, i1;
        std::memcpy(&i0, &k[0].h_am[1], 4);
        std::memcpy(&i1, &k[1].h_am[1], 4);
        return v1 > v0 ? i1 : i0;
    }
};
}  // namespace q4e

#include "q4e_pf_read.cuh"

namespace q4e {
// prompt lookup: the longest n-gram (nmax .. nmin tokens) ending ctx that occurs earlier in ctx, its latest occurrence; up to k of
// the tokens that followed it there
std::vector<int> lookup(const std::vector<int>& ctx, int k, int nmin = 2, int nmax = 4) {
    const int L = (int) ctx.size();
    for (int n = std::min(nmax, L - 1); n >= nmin; --n) {
        for (int st = L - n - 1; st >= 0; --st) {   // ctx[st .. st + n) == the last n
            bool eq = true;
            for (int j = 0; j < n && eq; ++j) eq = ctx[st + j] == ctx[L - n + j];
            if (!eq) continue;
            std::vector<int> d;
            for (int j = st + n; j < L && (int) d.size() < k; ++j) d.push_back(ctx[j]);
            if (!d.empty()) return d;
        }
    }
    return {};
}

std::vector<std::vector<int>> read_prompts(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    std::vector<std::vector<int>> out;
    int depth = 0;
    std::string num;
    for (char ch : s) {
        if (ch == '[') {
            ++depth;
            if (depth == 2) out.emplace_back();
        } else if (ch == ']' || ch == ',') {
            if (!num.empty()) {
                out.back().push_back(std::stoi(num));
                num.clear();
            }
            if (ch == ']') --depth;
        } else if ((ch >= '0' && ch <= '9') || ch == '-') {
            num += ch;
        }
    }
    return out;
}


// ---------------------------------------------------------------- serving (q4e_serve.hpp, SERVE.md): Strata's engine protocol
// over Engine. The MTP layer catches up after a window only when the next token is known (the next verify or draft call),
// so a sampled token gets the right pair too.
class Served : public ServeEngine {
  public:
    Served(Engine& en, bool mtp) : en(en), mtp(mtp), nx(TMAX), md(TMAX), lg(VOCAB) {}
    int vocab() const override { return VOCAB; }
    int max_context() const override { return MAXPOS; }
    bool noise(float temp, uint64_t seed) override {
        en.sync();   // (the page-locked copy of the last call is read by then)
        return en.noise(temp, seed);
    }
    int image_pad() const override { return VISION ? en.ple_image : -1; }
    int image_width() const override { return VISION ? N : 0; }
    // the next read's pictures: the read gives them to the slot it reads in (prefill: engine slot 0, read_in_slot: its slot),
    // after the conversations moved; the rows go after the read
    void set_images(const std::vector<Image>& images) override { pimg = images; }
    // VIS: a picture's rows on both cards, in the reader's scratch (Reader::quiet) and on streams of their own; the weights wait in page-locked RAM
    std::unique_ptr<Vit> vit;
    cudaStream_t vst[2] = {}, vcp[2] = {};   // [card] the encoder's work, its copies
    void start_pictures(const std::string& mmproj) {
        if (!en.pf) throw std::runtime_error("the picture encoder works in the chunked read's memory (Q4E_PF)");
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<Vit> v(new Vit(mmproj));
        v->load();
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(en.k[c].dev));
            CK(cudaStreamCreateWithFlags(&vst[c], cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&vcp[c], cudaStreamNonBlocking));
        }
        CK(cudaSetDevice(en.k[0].dev));
        std::fprintf(stderr, "q4e: pictures on the cards (VIS): %.2f GB of weights in page-locked RAM (%.1f s), up to %.2f GB a card lent by the reader\n", v->ram_bytes() / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), std::min(en.pf->pool_n[0], en.pf->pool_n[1]) / 1e9);
        vit = std::move(v);
    }
    bool pictures() const override { return vit != nullptr; }
    void picture(const std::string& pixels, const std::string& rows, int& nx, int& ny) override {
        struct File {
            std::FILE* f;
            ~File() {
                if (f) std::fclose(f);
            }
        } in{std::fopen(pixels.c_str(), "rb")};
        int32_t h[3] = {};
        if (!in.f || std::fread(h, 4, 3, in.f) != 3 || h[0] != 0x31424752) throw std::runtime_error(pixels + " is not a prepared picture");
        if (const char* why = Vit::bad_grid(h[1], h[2])) throw std::runtime_error(why);
        Vit::Card k[2];
        for (int c = 0; c < 2; ++c) k[c] = {en.k[c].dev, vst[c], vcp[c], en.pf->pool[c], en.pf->pool_n[c]};
        if (Vit::need(h[1], h[2], 2) > std::min(k[0].bytes, k[1].bytes)) throw std::runtime_error("a picture of " + std::to_string(Vit::rows(h[1], h[2])) + " rows needs more memory than the reader lends");
        std::vector<uint8_t> px((size_t) h[1] * h[2] * 768);
        if (std::fread(px.data(), 1, px.size(), in.f) != px.size()) throw std::runtime_error(pixels + " is too short");
        nx = h[1] / 2, ny = h[2] / 2;
        std::vector<float> out((size_t) nx * ny * Vit::width());
        en.pf->quiet();
        vit->run(k, 2, px.data(), h[1], h[2], out.data());
        CK(cudaSetDevice(en.k[0].dev));
        const int32_t hd[5] = {0x31455653, nx * ny, nx, ny, Vit::width()};
        File to{std::fopen(rows.c_str(), "wb")};
        const bool ok = to.f && std::fwrite(hd, sizeof hd, 1, to.f) == 1 && std::fwrite(out.data(), 4, out.size(), to.f) == out.size() && std::fflush(to.f) == 0;
        if (!ok) throw std::runtime_error("cannot write " + rows);
    }
    void set_pin_prefix(const int* ids, int n) override { en.set_pin_prefix(ids, n); }
    std::vector<Image> pimg;
    bool is_eos(int t) const override { return t == 248046 || t == 248044; }
    int max_window() const override { return TMAX; }
    const std::vector<int>& tokens() const override { return en.hist; }
    int rewind(int p) override {
        if (p >= (int) en.hist.size()) return (int) en.hist.size();
        pend.on = false;
        folded = false;
        d0 = -1;
        const int b = en.load_best_ckpt(p);   // the checkpoint before the last prompt's last token, or a chunked read's latest before p
        if (b >= 0) return b;
        en.reset();
        return 0;
    }
    // where the opening of the reply begins in a prompt's last tokens (<|im_start|>assistant and its <think> ...; the messages that
    // begin in the last TMAX tokens): the prompt's checkpoint goes there (31 Dec). It lay before the last token until now, and a prompt
    // whose reply came back written another way went on from nothing: one program's empty closing message parted 6 tokens before the end,
    // and all of its 41,000 tokens were read again. Q4E_REPLY_HEAD=0: as before
    static int reply_head(const int* ids, int n) {
        static const bool on = [] { const char* e = std::getenv("Q4E_REPLY_HEAD"); return !(e && std::string(e) == "0"); }();
        int at = n - 1;
        for (int i = n - 1; on && i >= 0 && i >= n - TMAX; --i)
            if (ids[i] == 248045) at = i;   // <|im_start|>
        return at;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        en.settle();
        en.read_end = -1, ++en.park_turn;
        mout_gone();
        d2_reply();
        drate.reply(), have_com = false;
        if (n <= 0) throw std::runtime_error("q4e serve: an empty prompt read");
        en.dyn_words(ids, n);
        if (prof.rounds) {   // Q4E_SERVE_PROF=1: the last reply's rounds, ms a round
            std::fprintf(stderr, "q4e serve prof: %d rounds: drafts %.2f, catch-up %.2f, window %.2f (host prep %.2f, wait %.2f), commit %.2f, "
                                 "outside the engine %.2f ms a round\n", prof.rounds, prof.dr / prof.rounds, prof.cu / prof.rounds, prof.ver / prof.rounds,
                         1e3 * en.t_prep / prof.rounds, 1e3 * en.t_wait / prof.rounds, prof.com / prof.rounds, prof.out / prof.rounds);
            prof = {};
            en.t_prep = en.t_wait = 0;
        }
        en.set_slot_images(0, pimg);
        struct Rows {   // the request's rows go when the read ends, however it ends
            Engine& en;
            ~Rows() { en.drop_rows(0); }
        } rows_go{en};
        catch_up(ids[0]);
        const int pos0 = (int) en.hist.size();
        if (pos0 + n > MAXPOS) throw std::runtime_error("q4e serve: past the KV's " + std::to_string(MAXPOS) + " positions");
        const int head = reply_head(ids, n);
        int nxt = -1, start = 0;
        if (en.pf && head >= en.pf_min) {   // all but the last few tokens in chunks (with the MTP layer's cache of their pairs)
            il_ok = reading0;   // a batch slot's read: the other slots' windows may go between its chunks (none at its end)
            struct Il {
                bool& f;
                ~Il() { f = false; }
            } il_end{il_ok};
            if (!en.pf->read(ids, head, pos0, chunk_done)) {
                pend.on = false;
                d0 = -1;
                en.park_points();
                return -1;
            }
            start = head;
        }
        // windows of TMAX up to the opening of the reply, a checkpoint, then the rest in one (the same bits as any split). The last token
        // read alone (the rest kept: a parked prompt back, the same prompt again) checkpoints too when there is none just before it:
        // Strata's server cuts a reply at its thinking budget and sends the prompt again with the thinking, which goes back there
        // (11 Dec: without it a parked prompt that came back read all 15,845 tokens again, 9 s, instead of the thinking's 1,007)
        bool ck_new = false;
        memlog("the read done");
        for (int i = start; i < n;) {
            if (i == head && en.ck_pos != pos0 + head) en.save_ckpt(), ck_new = true, memlog("the checkpoint saved");
            const int T = i < head ? std::min(TMAX, head - i) : n - i;   // (the last window from the checkpoint to the end: at most TMAX)
            en.window(ids + i, T, pos0 + i, nx.data(), nullptr);
            if (en.d2) en.d2->keep(0, T, en.hist);
            nxt = nx[T - 1];
            lrow = T - 1;
            if (mtp) {   // pairs (token at p + 1 + j, h of p + j); the last pair's token is the next one, known later
                en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                pend.on = true;
                pend.pos = pos0 + i + 1;
                pend.toks.assign(ids + i + 1, ids + i + T);
                if (i + T < n) catch_up(ids[i + T]);
            }
            if (!chunk_done(i + T)) {
                pend.on = false;
                d0 = -1;
                en.park_points();
                return -1;
            }
            i += T;
        }
        en.read_end = (int) en.hist.size();
        // the conversation as read up to the opening of the reply (its checkpoint) parked, for the same prompt sent again or a
        // longer one that goes on from it (Q4E_PARK_PROMPT_MAX: of up to so many positions; 32768 until 29 Dec, when its copy came down to its new rows and its states: then a longer
        // conversation whose reply did not come back as it was written was read again from the last 65536 on, or whole when another one had been in slot 0)
        static const int ppmax = std::getenv("Q4E_PARK_PROMPT_MAX") ? std::atoi(std::getenv("Q4E_PARK_PROMPT_MAX")) : INT_MAX;
        if (ck_new && en.ck_pos > 0 && en.ck_pos <= ppmax && !en.k[0].slots.empty()) en.park_slot(0, true);
        en.park_points();   // (their rows are the prompt's: only its states each)
        return nxt;
    }
    void verify(const int* win, int n, int* next) override {
        mout_gone();
        auto t0 = std::chrono::steady_clock::now();
        t_ver = t0;
        en.dyn_words(win, n);
        if (!drafted || n == 1) drate.none();   // (prompt lookup's drafts, or none)
        if (prof_on && prof.have_end) prof.out += ms(prof.end, t0);
        // a round whose drafts came from the prompt (no draft() call): the MTP layer skips its catch-up (Q4E_ON=cu keeps it); it
        // drafts again after a round without drafts. The answer is the same either way
        if (n > 1 && !drafted && !on_cu) {
            pend.on = false;
            d0 = -1;
        }
        // the fold: the MTP layer right after the window on the cards when the next round drafts with it (not after a round of the
        // prompt's drafts, as above); no catch-up then
        nofold = d2r.hot;
        folded = mtp && en.fold_ok && n <= TS && !(n > 1 && !drafted && !on_cu) && !nofold;
        drafted = false;
        catch_up(win[0]);
        auto t1 = std::chrono::steady_clock::now();
        vpos = (int) en.hist.size();
        vwin.assign(win, win + n);
        en.window(win, n, vpos, next, nullptr, n > 1, folded ? fmd.data() : nullptr);
        lrow = 0;
        vnext.assign(next, next + n);
        if (prof_on) prof.cu += ms(t0, t1), prof.ver += ms(t1, std::chrono::steady_clock::now()), ++prof.rounds;
    }
    void commit(int a) override {
        auto t0 = std::chrono::steady_clock::now();
        const int n = (int) vwin.size();
        en.commit(a, n, vpos + a + 1);
        if (en.d2) en.d2->keep(0, a + 1, en.hist), d2_kept(a);
        // Q4E_ON=nosync (7 Dec, P1c): no wait here; k_commit's copies (a rejected draft's snapshots, ~30 MB) run while the host
        // sends the tokens and makes the next round's inputs: everything after them is on the same streams (the same bits)
        if (!Engine::on("nosync")) en.sync();
        if (prof_on) {
            prof.end = std::chrono::steady_clock::now();
            prof.have_end = true;
            prof.com += ms(t0, prof.end);
        }
        if (by_rate) {   // the round for the draft rule: from the last commit's end (the chain, the window, the tokens out)
            const auto t1 = std::chrono::steady_clock::now();
            drate.done(n, a, ms(t_ver, t1), have_com ? ms(t_com, t1) : ms(t_ver, t1), folded, n > 1 && copied);
            t_com = t1, have_com = true;
        }
        if (folded) {   // row a's draft and MTP residual came with the window
            pend.on = false;
            d0 = fmd[a];
            p0 = en.mprob[a];
            mrow = a;
            ftok = vnext[(size_t) a];
        } else if (nofold) {
            pend.on = false;
            d0 = -1;
        } else if (mtp) {
            en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, a + 1);
            pend.on = true;
            pend.pos = vpos + 1;
            pend.toks.assign(vwin.begin() + 1, vwin.begin() + 1 + a);
        }
        folded = false;
    }
    // ---- batch slots (--batch): request slot p's conversation in engine slot es[p] (-1: none), owner[] the other way. A slot's
    // prompt is read in engine slot 0 (the graphs of one conversation work there); the decoding slots sit in engine slots
    // 0 .. n - 1 when they step (moved down if needed: a move only goes to a slot as large or larger)
    std::vector<int> es, owner;
    int last_n = 0;   // the last batch_step's slots (1: the one-conversation window)
    // a prompt read in engine slot 0 for a batch slot (batch_read): slot 0 is taken though no owner holds it yet (batch_grow moves
    // nothing in); il_ok: inside its chunked read, where the other slots' windows may go between the chunks (12 Dec 2026)
    bool reading0 = false, il_ok = false;
    bool batch_interleave_ok() const override { return il_ok; }
    bool batch_live(int p) const override { return !es.empty() && p >= 0 && p < (int) es.size() && es[p] > 0; }
    void batch_sync() override { en.sync(); }
    int batch_slots() const override { return en.nslot > 1 ? en.nslot : 0; }
    int cap(int k) const { return en.scap(k); }
    // the free extra slot that takes npos positions, the smallest such (the large ones stay free for long conversations); -1: none
    int free_fit(int npos) const {
        int best = -1;
        for (int k = 1; k < en.nslot; ++k)
            if (owner[k] < 0 && npos <= cap(k) && (best < 0 || cap(k) < cap(best))) best = k;
        return best;
    }
    // room a decoding conversation that moves out of slot 0 should find in its new slot beyond what it holds (Q4E_SLOT_SPARE, 2048
    // positions; 10 Dec: a move with 8 to spare filled the slot a few hundred tokens later)
    static int slot_spare() {
        static const int v = [] { const char* e = std::getenv("Q4E_SLOT_SPARE"); return e ? std::max(8, std::atoi(e)) : 2048; }();
        return v;
    }
    void move_engine(int from, int to) {
        en.copy_slot(from, to, (int) en.slot_hist(from).size());
        if (!sd0.empty()) sd0[to] = sd0[from], sp0[to] = sp0[from], smrow[to] = smrow[from], sd0[from] = -1, smrow[from] = -1;
        const int p = owner[from];
        owner[to] = p;
        if (p >= 0) es[p] = to;
        owner[from] = -1;
        if (from != 0) en.slot_hist(from).clear(), en.cut_link(from, 0), en.set_slot_images(from, {});
    }
    void batch_hold() override {
        if (owner.empty() || owner[0] < 0) return;
        const int n = (int) en.hist.size();
        int k = free_fit(n + slot_spare());   // a slot it can grow in, else the smallest that takes it
        if (k < 0) k = free_fit(n + 8);
        if (k >= 0) {
            en.park_slot(k);   // the free slot's conversation, before the move writes over it
            move_engine(0, k);
            pend.on = false;
            d0 = -1;
            return;
        }
        throw std::runtime_error("refused: the decoding slot in engine slot 0 (" + std::to_string(n) + " positions) has nowhere to go");
    }
    // ---- a decoding conversation that fills its extra slot (10 Dec; before, its reply ended there: "length", an agent's step cut
    // short): it goes on in engine slot 0 when that is free (slot 0's last conversation parked, its next turn finds it there), or
    // in place of slot 0's decoding conversation when that one fits this slot with room to spare (it moves here; this one is
    // parked and brought back into slot 0, whose K/V has every position). 1: room now; 0: neither yet (the serving loop holds the
    // conversation until slot 0 is free); -1: never (slot 0 itself is full: the context's end)
    int batch_grow(int p) override {
        if (es.empty() || es[p] < 0) return -1;
        const int k = es[p], h = (int) en.slot_hist(k).size();
        if (h + 2 <= cap(k)) return 1;
        if (k == 0) return -1;
        if (reading0) return 0;   // engine slot 0 reads a prompt (its windows between the read's chunks): held until the read ends
        if (owner[0] < 0) {
            if (!en.hist.empty()) en.park_slot(0);   // slot 0's last conversation (a finished request's)
            move_engine(k, 0);   // (its next draft goes with it: the MTP layer's K/V moved too)
            en.adopted();
            pend.on = false;
            d0 = -1;
            std::fprintf(stderr, "q4e serve: slot %d's conversation filled engine slot %d (%d positions): on in engine slot 0\n", p, k, h);
            return 1;
        }
        const int h0 = (int) en.hist.size();
        if (h0 + slot_spare() > cap(k)) return 0;
        // swap: this one parked, slot 0's moved over it, this one back into slot 0
        const std::vector<int> mine = en.slot_hist(k);
        en.park_slot(k, false, false, true);
        int plen = 0;
        const int pi = en.park_find(mine.data(), h, plen);
        if (pi < 0 || plen != h) return 0;   // (not parked: the host pool has no room for it)
        const int q = owner[0];
        move_engine(0, k);   // owner[k] = q
        en.unpark(pi, 0);    // (adopted)
        owner[0] = p, es[p] = 0;
        pend.on = false;
        d0 = -1;
        if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;
        mout_gone();
        std::fprintf(stderr, "q4e serve: slot %d's conversation filled engine slot %d (%d positions): on in engine slot 0, slot %d's "
                             "(%d positions) in engine slot %d\n", p, k, h, q, h0, k);
        return 1;
    }
    // before a prompt is read in engine slot 0 (GEN, BGEN): a free engine slot or a parked conversation that is the start of ids (a
    // request that went on in a slot and comes back to the one-conversation path, a conversation's next turn) comes into slot 0 first,
    // so only the rest is read; slot 0's own conversation is parked when the prompt does not go on with it. Slots keep their
    // conversation after their request ends, for this
    void batch_adopt(const int* ids, int n) override {
        if (es.empty()) es.assign(en.nslot, -1), owner.assign(en.nslot, -1);
        if (owner[0] >= 0) return;
        auto common = [&](const std::vector<int>& h) {
            int s = 0;
            while (s < (int) h.size() && s < n && h[s] == ids[s]) ++s;
            return s;
        };
        const int own = common(en.hist);
        // what slot 0 keeps of its own conversation: all of it when the prompt goes on past it, else what goes back to a checkpoint
        // (11 Dec: one that shares the prompt but has no checkpoint there keeps nothing; it beat the parked prompt, which then
        // was read again whole). The prompt's last token is always read, so a slot or a parked conversation is of use only up to
        // n - 1 tokens
        // (17 Dec) the prompt goes on from 90 % or more of slot 0's conversation: its tail is a dead branch, parked softly (31 Dec: not when
        // they share only their program's instructions, pin='s prefix: a short conversation is mostly those; and when they share half of what follows those)
        const long over = (long) own - (long) en.pin_prefix.size(), rest = (long) en.hist.size() - (long) en.pin_prefix.size();
        const bool soft = over > 0 && ((long) own * 10 >= (long) en.hist.size() * 9 || (!en.pin_prefix.empty() && over * 2 >= rest));
        const int upto = std::min(own, n - 1);
        const int keep = upto >= (int) en.hist.size() ? (int) en.hist.size() : en.best_ckpt(upto);
        int best = -1, bl = keep;
        for (int k = 1; k < en.nslot; ++k) {
            if (owner[k] >= 0) continue;
            const std::vector<int>& h = en.slot_hist(k);
            const int c = common(h);
            if (c == (int) h.size() && c <= n - 1 && c > bl + 64) best = k, bl = c;
        }
        int plen = 0;
        int pi = en.park_find(ids, n - 1, plen);
        bool from_park = pi >= 0 && plen > (best >= 0 ? bl : keep + 64);
        if (best < 0 && !from_park) {
            if (own < (int) en.hist.size()) en.park_slot(0, false, soft);   // the read keeps only the shared start of slot 0's conversation
            else en.park_end();
            return;
        }
        bool swapped = false;
        if (own < (int) en.hist.size()) {
            // (17 Dec) when parking slot 0's conversation first would throw out another one, the parked one comes in in its place
            if (from_park && !soft) swapped = en.park_swap(pi);
            // parking slot 0 can throw parked conversations out and moves the others' indices: the one found is the last to go, and
            // is looked up again (6 Dec: the index from before the parking went to unpark)
            if (!swapped) {
                if (from_park) en.park_touch(pi);
                en.park_slot(0, false, soft);
                if (from_park) {
                    pi = en.park_find(ids, n - 1, plen);
                    from_park = pi >= 0 && plen > (best >= 0 ? bl : keep + 64);
                    if (best < 0 && !from_park) return;
                }
            }
        }
        if (from_park) {
            if (!swapped) en.unpark(pi, 0);
            best = -1, bl = plen;
        } else {
            en.copy_slot(best, 0, (int) en.slot_hist(best).size());
            en.adopted();
        }
        pend.on = false;
        d0 = -1;
        mout_gone();
        if (!sd0.empty()) sd0[0] = -1;
        if (from_park) std::fprintf(stderr, "q4e serve: a parked conversation (%d tokens) into slot 0 for the next prompt\n", bl);
        else std::fprintf(stderr, "q4e serve: engine slot %d's conversation (%d tokens) into slot 0 for the next prompt\n", best, bl);
    }
    // a prompt read in free extra slot k through multi windows (16 tokens a window, the MTP layer's pairs after each), when engine
    // slot 0's conversation decodes and is too long for an extra slot: slower than slot 0's chunked read, but the other
    // conversations go on. What the slot holds (a finished conversation) or a parked conversation the prompt starts with is kept.
    // The window read's sums are the decode windows' (f32): a prompt read alone goes through the chunked read (f16 products), so
    // its first tokens can differ a little
    int read_in_slot(int p, int k, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) {
        en.settle();
        lanes_init();
        auto common = [&](const std::vector<int>& h) {
            int s = 0;
            while (s < (int) h.size() && s < n && h[s] == ids[s]) ++s;
            return s;
        };
        const std::vector<int>& hk = en.slot_hist(k);
        int plen = 0;
        int pi = en.park_find(ids, n - 1, plen);
        // (31 Dec: an empty slot too. move_engine leaves the states of a conversation that went on in slot 0, and the prompt was read on top of them)
        if (hk.empty() || !(common(hk) == (int) hk.size() && (int) hk.size() < n && (int) hk.size() >= plen)) {
            if (pi >= 0) en.park_touch(pi);
            en.park_slot(k);   // its conversation, before the read writes over it
            pi = en.park_find(ids, n - 1, plen);   // the parking moves the parked conversations' indices
            if (pi >= 0 && plen <= cap(k)) en.unpark(pi, k);
            else en.reset_slot(k);
        }
        en.set_slot_images(k, pimg);
        struct Rows {
            Engine& en;
            int k;
            ~Rows() { en.drop_rows(k); }
        } rows_go{en, k};
        kept = (int) en.slot_hist(k).size();
        std::vector<int> lay((size_t) k + 1, 0), nx(TMAX), md(TMAX), pos((size_t) k + 1, 0), mt;
        int first = -1;
        for (int i = kept; i < n;) {
            const int T = std::min(TS, n - i);
            lay[(size_t) k] = T;
            pos[(size_t) k] = (int) en.slot_hist(k).size() + 1;   // the MTP layer's pairs: (token at p + 1, h of p)
            en.window_lay(lay, ids + i, nx.data(), false);
            first = nx[(size_t) T - 1];
            if (mtp) {
                mt.assign(ids + i + 1, ids + i + T);
                mt.push_back(i + T < n ? ids[i + T] : first);   // the last pair's token: the greedy next one (a guess for a sampled reply)
                en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                en.mtp_lay(lay, mt.data(), pos.data(), md.data());
                sd0[k] = md[(size_t) T - 1], sp0[k] = en.mprob[(size_t) T - 1], smrow[k] = T - 1;
                for (int e = 0; e < en.nslot; ++e)
                    if (e != k) smrow[e] = -1;
            }
            lrow = T - 1;
            i += T;
            if (!chunk_done(i - kept)) return -1;
        }
        owner[k] = p, es[p] = k, last_n = 0;
        std::fprintf(stderr, "q4e serve: prompt of %d tokens (%d kept) read in engine slot %d's windows: slot 0 decodes %d positions\n", n, kept, k,
                     (int) en.hist.size());
        return first;
    }
    // ---- a prompt for free extra slot k read in engine slot 0's chunks while slot 0's conversation decodes and is too long for a
    // free slot (10 Dec): that conversation parked for the moment (pinned), the prompt read as a request alone (what a free slot
    // or the parked ones hold of it is kept), moved to slot k, slot 0's conversation back. The windows' read of the same prompt
    // in slot k (read_in_slot) takes ~3.5 ms a token while every conversation waits (an agent's 10k prompt: ~35 s); this,
    // ~0.6 ms a token and the two copies of slot 0's (~7 ms a 1,000 positions each). The prompt's MTP pair at its end has the
    // greedy next token, as read_in_slot's. -2: not taken (no room to park; the caller reads in the windows)
    int read_through_slot0(int p, int k, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) {
        en.settle();
        const int q = owner[0];
        const std::vector<int> mine = en.hist;
        if (en.park_bytes((int) mine.size()) > Engine::park_cap() / 2) return -2;   // (the prompt's own parking needs room too)
        en.park_slot(0, false, false, true);   // whole: park_exact below needs all its tokens
        int pa = en.park_exact(mine);
        if (pa < 0) return -2;
        en.park_pin(pa, true);
        const auto t0 = std::chrono::steady_clock::now();
        auto back = [&] {   // slot 0's conversation back where it was
            const int i = en.park_exact(mine);
            if (i < 0) throw std::runtime_error("q4e serve: slot 0's decoding conversation, parked for a read, is gone from the parked ones");
            en.park_pin(i, false);
            en.unpark(i, 0);   // (adopted)
            owner[0] = q, es[q] = 0;
            pend.on = false;
            d0 = -1;
            if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;
        };
        owner[0] = -1, es[q] = -1;
        pend.on = false;
        d0 = -1;
        mout_gone();
        batch_adopt(ids, n);   // what a free slot or the parked ones hold of the prompt into slot 0 (slot 0's own: parked above)
        int same = 0;
        while (same < (int) en.hist.size() && same < n && en.hist[same] == ids[same]) ++same;
        same = std::min(same, n - 1);
        kept = rewind(same);
        const int first = prefill(ids + kept, n - kept, chunk_done);
        if (first < 0) {
            back();
            return -1;
        }
        catch_up(first);   // the prompt's last MTP pair, with the greedy next token (a guess for a sampled reply)
        pend.on = false;
        d0 = -1;
        en.park_slot(k);   // the free slot's conversation, before the move writes over it
        move_engine(0, k);
        owner[k] = p, es[p] = k;
        if (!sd0.empty()) sd0[k] = -1, smrow[k] = -1;
        back();
        mout_gone();
        last_n = 0;   // batch_logits: the read's last row (no window since)
        std::fprintf(stderr, "q4e serve: prompt of %d tokens (%d kept) read in engine slot 0 for engine slot %d (slot 0's %zu positions parked "
                             "meanwhile), %.0f ms\n", n, kept, k, mine.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return first;
    }
    // the free extra slot that holds the start of ids (only the rest is read there), the longest such; -1: none
    int free_holding(const int* ids, int n, int& len) const {
        int best = -1;
        len = 0;
        for (int k = 1; k < en.nslot; ++k) {
            if (owner[k] >= 0 || n + 64 > cap(k)) continue;
            const std::vector<int>& h = en.slot_hist(k);
            if (h.empty() || (int) h.size() >= n || (int) h.size() <= len || !std::equal(h.begin(), h.end(), ids)) continue;
            best = k, len = (int) h.size();
        }
        return best;
    }
    int batch_read(int p, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) override {
        if (es.empty()) es.assign(en.nslot, -1), owner.assign(en.nslot, -1);
        if (n <= 0) throw std::runtime_error("q4e serve: an empty prompt read");
        en.dyn_words(ids, n);
        struct R0 {   // slot 0 taken while this read lasts (the chunked reads below are in slot 0; read_in_slot's windows set nothing)
            bool& f;
            ~R0() { f = false; }
        } r0_end{reading0};
        if (owner[0] >= 0) {   // slot 0 decodes: its conversation moves to a free slot, or the prompt is read in one
            // (10 Dec: the smallest free slot that takes it with room to grow, Q4E_SLOT_SPARE; else as before, the smallest that
            // takes it; a move first: the prompt is then read in slot 0's chunks)
            const int h = (int) en.hist.size();
            const int mv = free_fit(h + slot_spare());
            if (mv < 0) {
                // the slot that holds the prompt's start (a conversation's next turn), else the smallest with room to grow
                int have = 0, rd = free_holding(ids, n, have);
                if (rd < 0) rd = free_fit(n + slot_spare());
                if (rd < 0) rd = free_fit(n + 64);
                if (rd >= 0) {
                    int plen = 0;
                    en.park_find(ids, n - 1, plen);
                    have = std::max(have, plen);
                    // through slot 0's chunks when that is cheaper than the windows (Q4E_READ_PARK=0: never): ~3.5 ms a token in
                    // the windows against ~0.6 and slot 0's conversation parked and back (~16 us a position)
                    static const bool rp = [] { const char* v = std::getenv("Q4E_READ_PARK"); return !(v && std::string(v) == "0"); }();
                    if (rp && Engine::park_cap() && 3.5 * (n - have) > 0.6 * (n - have) + 0.016 * h + 20) {
                        reading0 = true;
                        const int r = read_through_slot0(p, rd, ids, n, kept, chunk_done);
                        reading0 = false;
                        if (r != -2) return r;
                    }
                    return read_in_slot(p, rd, ids, n, kept, chunk_done);
                }
            }
        }
        batch_hold();
        batch_adopt(ids, n);
        reading0 = true;
        // what engine slot 0's conversation (the last GEN's or a finished slot's) shares with the prompt is kept
        int same = 0;
        while (same < (int) en.hist.size() && same < n && en.hist[same] == ids[same]) ++same;
        same = std::min(same, n - 1);
        kept = rewind(same);
        const int first = prefill(ids + kept, n - kept, chunk_done);
        if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;   // slot 0's draft was its last conversation's
        if (first < 0) return -1;
        owner[0] = p, es[p] = 0, last_n = 0;
        return first;
    }
    void batch_step(const int* slots, const int* toks, int n, int* next) override {
        // a row each, the slots where they are (a layout with 0 rows for the engine slots not decoding)
        std::vector<int> rows((size_t) n, 1), keep((size_t) n, 0);
        batch_verify(slots, rows.data(), n, toks, next, en.fold_ok);   // (no catch-up without the fold: nothing drafts here)
        batch_commit(slots, n, keep.data());
    }
    const float* batch_logits(int p) override {
        // after the read: its last window's row; after batch_verify: the slot's first row
        en.need_logits();
        const int row = last_n == 0 ? lrow : last_n < 0 ? lrow0[es[p]] : es[p];
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) row * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    // slot p's row r of the last batch_verify (r = 0: batch_logits): a sampled conversation picks a row at a time over its drafts
    bool batch_drafts_sampled() const override { return true; }
    const float* batch_logits_row(int p, int r) override {
        if (last_n >= 0 || r == 0) return batch_logits(p);
        const int e = es[p];
        if (e < 0 || r < 0 || r >= (vlay.size() > (size_t) e ? vlay[(size_t) e] : 0))
            throw std::runtime_error("q4e: batch_logits_row(" + std::to_string(p) + ", " + std::to_string(r) + ") outside the slot's rows");
        en.need_logits();
        const int row = lrow0[e] + r;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) row * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    // ---- a sampled pick's candidates from the cards (q4e_top.cuh, 21 Dec)
    // ---- the DFlash 2 drafter's part of a round (one conversation). After Keoian's rules for the split engine (docs/QWEN4-35B.md): a
    // block where the MTP layer's first draft has a share of at least Q4E_D2_P1 (its drafts pay for the block and their rows only
    // where the next tokens can be told) and the reply's recent blocks kept at least Q4E_D2_KEEP drafts (decayed; the first two are
    // free, every Q4E_D2_TRIAL-th such round tries again). A draft stands while its share among its candidates is at least
    // Q4E_D2_QMIN and the product of the shares at least Q4E_D2_PMIN; the first is the surer of the two drafters'
    int mtp_cap = TMAX;   // --spec: the MTP chain's drafts
    int draft_cap() const override { return en.d2 ? D2DR : 0; }
    struct D2Reply {
        double keep = 0;
        int blocks = 0, waits = 0;
        bool on = false;   // this round's drafts are a block's
        // the blocks lead: they keep so many drafts (Q4E_D2_HOT, 3) that every round starts with one and the windows leave the MTP layer
        // out (its rows after a window cost about what a block does); its cache has holes there, as after prompt lookup's rounds
        bool hot = false;
        long kept = 0, offered = 0;
    } d2r;
    bool batch_block(int s, int cur, int room, std::vector<int>& out) override {
        const int none = 0;
        std::vector<std::vector<int>> nil;
        batch_mtp(&s, &cur, &none, 1, nil);   // (a prompt read's last pair, if it waits)
        const int e = es[s];
        return (d2r.hot || sd0[e] >= 0) && d2_try(e, cur, sd0[e], sp0[e], room, out);
    }
    static float envf(const char* n, float d) {
        const char* e = std::getenv(n);
        return e ? (float) std::atof(e) : d;
    }
    std::vector<std::pair<float, int>> d2c;
    bool d2_try(int e, int tok, int m0, float mp, int room, std::vector<int>& out) {
        static const float P1 = envf("Q4E_D2_P1", 0.95f), KEEP = envf("Q4E_D2_KEEP", 2.f), QMIN = envf("Q4E_D2_QMIN", 0.6f), PMIN = envf("Q4E_D2_PMIN", 0.55f);
        static const int TRIAL = std::max(1, (int) envf("Q4E_D2_TRIAL", 8)), CTX = (int) envf("Q4E_D2_CTX", 64);
        d2r.on = false;
        if (!en.d2 || room < 3 || (!d2r.hot && mp < P1)) return d2r.hot = false;
        if (!d2r.hot && d2r.blocks >= 2 && d2r.keep < KEEP && ++d2r.waits % TRIAL) return false;
        const auto& h = en.slot_hist(e);
        if (en.d2->ctx(h) < CTX || (int) h.size() + D2BLK >= MAXPOS) return d2r.hot = false;
        en.d2_block(tok, h, e);
        const std::vector<int>* ids[2] = {&en.k[0].dids, &en.k[1].dids};
        out.clear();
        int prev = tok;
        float cum = 1.f;
        for (int j = 0; j < D2DR && j < room; ++j) {
            en.d2->row(j, prev, ids, d2c);
            if (d2c.empty()) break;
            double z = 0;
            for (const auto& c : d2c) z += std::exp((double) c.first - d2c[0].first);
            float q = (float) (1.0 / z);
            int t = d2c[0].second;
            if (j == 0 && m0 >= 0 && q < mp) q = mp, t = m0;
            if ((j > 0 || m0 < 0) && (q < QMIN || cum * q < PMIN)) break;
            cum *= q;
            out.push_back(prev = t);
        }
        if (out.empty() && m0 >= 0) out.push_back(m0);
        d2r.on = true, d2r.offered += (long) out.size();
        return true;
    }
    void d2_kept(int a) {
        if (!d2r.on) return;
        d2r.on = false;
        d2r.keep = d2r.blocks ? 0.8 * d2r.keep + 0.2 * a : a;
        ++d2r.blocks, d2r.kept += a;
        static const float HOT = envf("Q4E_D2_HOT", 3.f);
        d2r.hot = d2r.keep >= HOT;
    }
    void d2_reply() {   // a new reply; Q4E_D2_STATS=1: the last one's blocks
        static const bool st = envf("Q4E_D2_STATS", 0) > 0;
        if (st && d2r.blocks)
            std::fprintf(stderr, "q4e: DFlash 2: %d blocks, %.2f drafts offered and %.2f kept a block, %.2f ms a block so far\n", d2r.blocks,
                         (double) d2r.offered / d2r.blocks, (double) d2r.kept / d2r.blocks, 1e3 * en.d2_ms / std::max(1, en.d2_n));
        d2r = {};
    }
    static constexpr int TOP_NB = (VOCAB / 2 + TOP_BLOCK - 1) / TOP_BLOCK;
    static constexpr size_t TOP_KEYS = (size_t) TMAX * 160 * TOP_NB;   // a card's keys a launch (16 rows of 160)
    static constexpr int TOP_IDS = 1024;                               // ids a launch, and values (rows x ids) TMAX x that
    struct TopCard {
        unsigned long long *d = nullptr, *h = nullptr;
        int* ids = nullptr;
        float *at = nullptr, *hat = nullptr;
    } tcs[2];
    int* top_hid = nullptr;
    int top_k = 0, top_n = 0, top_r0 = 0;
    std::vector<int> top_ids;
    struct TopBias {
        float* d[2] = {nullptr, nullptr};
        bool used = false;
    };
    std::vector<TopBias> tbias;
    int bias_load(const std::vector<std::pair<int, float>>& bias) override {
        int h = 0;
        while (h < (int) tbias.size() && tbias[(size_t) h].used) ++h;
        if (h == (int) tbias.size()) {
            TopBias b;
            for (auto& kc : en.k) {
                CK(cudaSetDevice(kc.dev));
                if (cudaMalloc((void**) &b.d[kc.c], (size_t) (VOCAB / 2) * 4) != cudaSuccess) {   // no room on the card: the host's picks
                    cudaGetLastError();
                    if (b.d[0]) {
                        CK(cudaSetDevice(en.k[0].dev));
                        CK(cudaFree(b.d[0]));
                    }
                    return -1;
                }
            }
            tbias.push_back(b);
        }
        std::vector<float> v((size_t) VOCAB, 0.f);
        for (const auto& [id, b] : bias) {
            if (id < 0 || id >= VOCAB) return -1;
            v[(size_t) id] = b;
        }
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            // on the engine's stream: a plain copy from pageable memory may still be on its way when it returns, and kc.st does not wait
            CK(cudaMemcpyAsync(tbias[(size_t) h].d[kc.c], v.data() + kc.c * (VOCAB / 2), (size_t) (VOCAB / 2) * 4, cudaMemcpyHostToDevice, kc.st));
        }
        tbias[(size_t) h].used = true;
        return h;
    }
    void bias_free(int h) override {
        if (h >= 0 && h < (int) tbias.size()) tbias[(size_t) h].used = false;
    }
    bool top_rows(int p, int r0, int nrows, int k, int bias, const std::vector<int>& ids) override {
        if (nrows < 1 || k < 1 || k > TOP_BLOCK || (size_t) nrows * k * TOP_NB > TOP_KEYS || (int) ids.size() > TOP_IDS) return false;
        int row = lrow + r0;   // (as logits / batch_logits / batch_logits_row)
        if (p >= 0) {
            const int e = es[p];
            if (r0 > 0 && (last_n >= 0 || e < 0 || r0 + nrows > (vlay.size() > (size_t) e ? vlay[(size_t) e] : 0))) return false;
            row = (last_n == 0 ? lrow : last_n < 0 ? lrow0[e] : e) + r0;
        }
        if (!top_hid) {
            for (auto& kc : en.k) {
                TopCard& t = tcs[kc.c];
                CK(cudaSetDevice(kc.dev));
                CK(cudaMalloc((void**) &t.d, TOP_KEYS * 8));
                CK(cudaMalloc((void**) &t.ids, TOP_IDS * 4));
                CK(cudaMalloc((void**) &t.at, (size_t) TMAX * TOP_IDS * 4));
                CK(cudaHostAlloc((void**) &t.h, TOP_KEYS * 8, cudaHostAllocPortable));
                CK(cudaHostAlloc((void**) &t.hat, (size_t) TMAX * TOP_IDS * 4, cudaHostAllocPortable));
            }
            CK(cudaHostAlloc((void**) &top_hid, TOP_IDS * 4, cudaHostAllocPortable));
        }
        en.need_logits();
        top_k = k, top_n = (int) ids.size(), top_r0 = r0, top_ids = ids;
        if (top_n) std::memcpy(top_hid, ids.data(), (size_t) top_n * 4);
        constexpr int M = VOCAB / 2;
        for (auto& kc : en.k) {
            TopCard& t = tcs[kc.c];
            CK(cudaSetDevice(kc.dev));
            const float* x = kc.w_logits + (size_t) row * M;
            const float* bd = bias >= 0 ? tbias[(size_t) bias].d[kc.c] : nullptr;
            k_top_rows<<<dim3(TOP_NB, nrows), 1024, 0, kc.st>>>(x, M, kc.c * M, bd, k, t.d);
            CK(cudaMemcpyAsync(t.h, t.d, (size_t) nrows * TOP_NB * k * 8, cudaMemcpyDeviceToHost, kc.st));
            if (top_n) {
                CK(cudaMemcpyAsync(t.ids, top_hid, (size_t) top_n * 4, cudaMemcpyHostToDevice, kc.st));
                k_top_at<<<dim3((top_n + 255) / 256, nrows), 256, 0, kc.st>>>(x, M, kc.c * M, bd, t.ids, top_n, t.at);
                CK(cudaMemcpyAsync(t.hat, t.at, (size_t) nrows * top_n * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        return true;
    }
    // the cards' lists of row r (each block's best top_k, descending) merged: its k best
    void top_row(int r, int k, std::vector<std::pair<float, int>>& out) override {
        out.clear();
        struct List {   // a block's keys left
            unsigned long long key;
            const unsigned long long *p, *end;
            bool operator<(const List& o) const { return key < o.key; }
        } hp[2 * TOP_NB];
        int n = 0;
        for (int c = 0; c < 2; ++c) {
            const unsigned long long* p = tcs[c].h + (size_t) (r - top_r0) * TOP_NB * top_k;
            for (int b = 0; b < TOP_NB; ++b, p += top_k) hp[n++] = {*p, p, p + top_k};
        }
        std::make_heap(hp, hp + n);
        while ((int) out.size() < k && n > 0 && hp[0].key) {
            std::pop_heap(hp, hp + n);
            List& q = hp[n - 1];
            out.emplace_back(top_value(q.key), top_id(q.key));
            if (++q.p == q.end) --n;
            else q.key = *q.p, std::push_heap(hp, hp + n);
        }
    }
    float top_at(int r, int j) override { return tcs[top_ids[(size_t) j] / (VOCAB / 2)].hat[(size_t) (r - top_r0) * top_n + j]; }
    // slot p's next draft from the window's fold is not for the token it goes on with (a sampled pick other than the row's greedy
    // token, whose pair the fold read): none from the draft layer next window (its chain would go on from the wrong token too)
    void batch_drop_draft(int p) override {
        if (es.empty() || es[p] < 0 || sd0.empty()) return;
        sd0[es[p]] = -1, smrow[es[p]] = -1;
    }
    // ---- drafts in the batch slots' windows: the slots stay in their engine slots (a layout's row count each, 0: not in the
    // window); per engine slot the draft layer's next draft (from the last window's fold or chain step), its probability and the
    // m_out row of its residual (-1: gone: another use of the draft layer wrote over m_out)
    std::vector<int> sd0, smrow, lrow0;   // lrow0: each engine slot's first row in the last batch_verify
    std::vector<float> sp0;
    std::vector<int> vlay, vfmd;          // the last batch_verify's layout, its fold's draft a row
    std::vector<float> vfp;
    bool batch_drafts() const override { return true; }
    void mout_gone() {   // another use of the draft layer wrote over m_out
        for (int& r : smrow) r = -1;
    }
    void lanes_init() {
        if ((int) sd0.size() == en.nslot) return;
        sd0.assign(en.nslot, -1), smrow.assign(en.nslot, -1), lrow0.assign(en.nslot, 0), sp0.assign(en.nslot, 0.f);
    }
    void batch_mtp(const int* slots, const int* cur, const int* want, int n, std::vector<std::vector<int>>& out) override {
        lanes_init();
        out.assign((size_t) n, {});
        if (!mtp) return;
        if (pend.on)   // slot 0's prompt read left its last pair for the draft layer, its token the slot's next: read it now
            for (int i = 0; i < n; ++i)
                if (es[slots[i]] == 0) {
                    mout_gone();
                    catch_up(cur[i]);
                    if (d0 >= 0) sd0[0] = d0, sp0[0] = p0, smrow[0] = mrow;
                    d0 = -1;
                    break;
                }
        std::vector<int> chain((size_t) n, 0);
        int most = 0;
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            if (want[i] <= 0 || sd0[e] < 0 || sp0[e] < min_p) continue;
            out[(size_t) i].push_back(sd0[e]);
            const int wi = std::min(want[i], mtp_cap);
            chain[(size_t) i] = wi > 1 && smrow[e] >= 0;
            most = std::max(most, wi);
        }
        std::vector<int> lay, toks, pos((size_t) en.nslot, 0), md(TMAX), order;
        for (int j = 1; j < most; ++j) {   // a draft-layer window of the slots still drafting: one row each, in engine slot order
            order.clear();
            for (int e = 0; e < en.nslot; ++e)
                for (int i = 0; i < n; ++i)
                    if (es[slots[i]] == e && chain[(size_t) i] && (int) out[(size_t) i].size() < want[i]) order.push_back(i);
            if (order.empty()) break;
            lay.assign((size_t) en.nslot, 0), toks.clear();
            int q = 0;
            for (int i : order) {
                const int e = es[slots[i]];
                lay[(size_t) e] = 1, toks.push_back(out[(size_t) i].back()), pos[(size_t) e] = (int) en.slot_hist(e).size() + j;
                en.copy_rows(&Card::m_h, q++, &Card::m_out, smrow[e], 1);
            }
            while (!lay.empty() && !lay.back()) lay.pop_back();
            en.mtp_lay(lay, toks.data(), pos.data(), md.data());
            for (int e = 0; e < en.nslot; ++e) smrow[e] = -1;   // m_out now holds this window's rows only
            q = 0;
            for (int i : order) {
                const int e = es[slots[i]];
                smrow[e] = q;
                if (en.mprob[(size_t) q] < min_p) chain[(size_t) i] = 0;
                else out[(size_t) i].push_back(md[(size_t) q]);
                ++q;
            }
        }
    }
    void batch_verify(const int* slots, const int* rows, int n, const int* toks, int* next, bool fold) override {
        lanes_init();
        pend.on = false;   // the one conversation's pending pairs (a slot's prompt read) are not caught up in a batched window
        d0 = -1;
        // the draft layer after the window: on the cards right after it (the fold), or, where the fold cannot run (no card-to-card
        // copies: Q4E_XCHG=host; Q4E_FOLD=0), over the kept rows in batch_commit, as the one conversation's catch-up (issue #46: the
        // window threw "no fold here" and the engine ended as soon as two conversations decoded at once)
        fold = fold && mtp && !(n == 1 && d2r.hot);
        vcu = fold && !en.fold_ok;
        fold = fold && en.fold_ok;
        vlay.assign((size_t) en.nslot, 0);
        std::vector<int> start((size_t) n, 0);
        for (int i = 0, o = 0; i < n; ++i) start[(size_t) i] = o, o += rows[i], vlay[(size_t) es[slots[i]]] = rows[i];
        std::vector<int> tk, nx(TMAX);
        int T = 0;
        for (int e = 0; e < en.nslot; ++e) {
            lrow0[e] = T;
            for (int i = 0; i < n; ++i)
                if (es[slots[i]] == e) tk.insert(tk.end(), toks + start[(size_t) i], toks + start[(size_t) i] + rows[i]);
            T += vlay[(size_t) e];
        }
        while (!vlay.empty() && !vlay.back()) vlay.pop_back();
        vfmd.assign(TMAX, -1);
        vfp.assign(TMAX, 0.f);
        const auto t0 = std::chrono::steady_clock::now();
        en.window_lay(vlay, tk.data(), nx.data(), true, fold ? vfmd.data() : nullptr);
        vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), vT = T, vn = n;
        if (vcu) vnx.assign(nx.begin(), nx.begin() + T);   // each row's greedy token: its pair's token in the catch-up
        else note_ms(fold, T, n, vms);
        if (fold) vfp.assign(en.mprob.begin(), en.mprob.end());
        for (int& r : smrow) r = -1;   // the fold wrote m_out's rows: batch_commit points each slot at its row
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            for (int r = 0; r < rows[i]; ++r) next[start[(size_t) i] + r] = nx[(size_t) (lrow0[e] + r)];
        }
        vfold = fold;
        last_n = -1;   // batch_logits: a slot's first row of this window
    }
    void batch_commit(const int* slots, int n, const int* keep) override {
        std::vector<int> kp(vlay.size(), 0);
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            kp[(size_t) e] = keep[i];
            const int r = lrow0[e] + keep[i];   // the fold's draft of the slot's last kept row (none without the fold)
            sd0[e] = vfmd[(size_t) r], sp0[e] = vfp[(size_t) r], smrow[e] = vfold ? r : -1;
        }
        en.commit_lay(vlay, kp.data());
        if (en.d2 && n == 1) {   // (windows of several conversations: the drafter waits until one decodes alone again)
            const int e = es[slots[0]];
            en.d2->keep(lrow0[(size_t) e], keep[0] + 1, en.slot_hist(e)), d2_kept(keep[0]);
        }
        if (vcu) batch_catch_up(kp);
        vkp = kp;
    }
    // sampled slots of the window go on with another token than their last kept row's greedy one: the draft layer reads each slot's
    // last pair again with its real next token (over the one the fold or the catch-up wrote there), so those slots have a first
    // draft next window and their cache holds the reply's own tokens. Until 21 Dec they went without (batch_drop_draft): a window of
    // one row after every such pick. The other slots' pairs go along (m_out holds one layout's rows). Drafts only: the replies stay
    std::vector<int> vkp;   // the last batch_commit's kept rows an engine slot (past the first)
    void batch_fix_drafts(const int* slots, int n, const int* nxt, const char* off) override {
        static const bool on = [] { const char* v = std::getenv("Q4E_FIX_DRAFTS"); return !(v && std::string(v) == "0"); }();
        if (!on || !mtp || (!vfold && !vcu)) return ServeEngine::batch_fix_drafts(slots, n, nxt, off);
        std::vector<int> lay((size_t) en.nslot, 0), toks, pos((size_t) en.nslot, 0), md(TMAX);
        for (int e = 0, q = 0; e < en.nslot; ++e)
            for (int i = 0; i < n; ++i)
                if (es[slots[i]] == e) {
                    lay[(size_t) e] = 1, toks.push_back(nxt[i]), pos[(size_t) e] = (int) en.slot_hist(e).size();
                    fix_row(q++, smrow[(size_t) e], lrow0[(size_t) e] + vkp[(size_t) e]);
                }
        while (!lay.empty() && !lay.back()) lay.pop_back();
        en.mtp_lay(lay, toks.data(), pos.data(), md.data());
        mout_gone();
        for (int e = 0, q = 0; e < (int) lay.size(); ++e)
            if (lay[(size_t) e]) sd0[(size_t) e] = md[(size_t) q], sp0[(size_t) e] = en.mprob[(size_t) q], smrow[(size_t) e] = q, ++q;
    }
    // without the fold: the draft layer reads each slot's kept rows' pairs (row j's greedy token, its h, at the position after it),
    // the rows the fold reads; a slot's last pair gives its next window's first draft. Its ms count with the window's for the plan
    void batch_catch_up(const std::vector<int>& kp) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int> lay(vlay.size(), 0), toks, pos(vlay.size(), 0), md(TMAX);
        for (int e = 0, q = 0; e < (int) vlay.size(); ++e) {
            if (vlay[(size_t) e] <= 0) continue;
            const int r = kp[(size_t) e] + 1;
            lay[(size_t) e] = r;
            pos[(size_t) e] = (int) en.slot_hist(e).size() - kp[(size_t) e];   // row 0's position + 1 (the slot kept r rows)
            toks.insert(toks.end(), vnx.begin() + lrow0[e], vnx.begin() + lrow0[e] + r);
            en.copy_rows(&Card::m_h, q, &Card::w_res, lrow0[e], r);
            q += r;
        }
        en.mtp_lay(lay, toks.data(), pos.data(), md.data());
        for (int e = 0, q = 0; e < (int) vlay.size(); ++e) {
            if (vlay[(size_t) e] <= 0) continue;
            q += lay[(size_t) e];
            sd0[e] = md[(size_t) (q - 1)], sp0[e] = en.mprob[(size_t) (q - 1)], smrow[e] = q - 1;
        }
        note_ms(true, vT, vn, vms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    // a window's ms for the plan (a graph's first launch is slower: not counted)
    void note_ms(bool fold, int T, int n, double ms) {
        const size_t f = fold, ti = (size_t) std::min(T, TMAX), ni = (size_t) std::min(n, TMAX);
        if (++wcnt[f][ti][ni] > 1) {
            double& m = wms[f][ti][ni];
            m = m > 0 ? 0.9 * m + 0.1 * ms : ms;
            wscale[f][ni] = 0.95 * wscale[f][ni] + 0.05 * (ms / base_ms(T, n, fold));
        }
    }
    // a batched window's ms: what windows of T rows over n slots took lately (decayed, from their second on), else the windows of one
    // conversation (5 Dec, T 1 .. 16: their fold too) and 0.6 ms a slot (without the fold: 1.2 + 0.2 ms a row less), times what the
    // measured windows of n slots took against that (decayed)
    static double base_ms(int T, int n, bool fold) {
        static const double base[TMAX + 1] = {0, 8.4, 10.5, 13.1, 16.0, 18.6, 21.0, 23.5, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0, 44.0, 47.0, 50.0};
        T = std::max(1, std::min(T, TMAX)), n = std::max(1, std::min(n, TMAX));
        return base[T] + 0.6 * (n - 1) - (fold ? 0.0 : 1.2 + 0.2 * T);
    }
    double batch_ms(int T, int n, bool fold) const override {
        fold = fold && mtp;
        T = std::max(1, std::min(T, TMAX)), n = std::max(1, std::min(n, TMAX));
        const double m = wms[fold][(size_t) T][(size_t) n];
        return wcnt[fold][(size_t) T][(size_t) n] > 2 && m > 0 ? m : base_ms(T, n, fold) * wscale[fold][(size_t) n];
    }
    bool vfold = false;   // the last batch_verify ran the fold
    bool vcu = false;     // the last batch_verify wants the draft layer after it without the fold: batch_commit catches up
    std::vector<int> vnx;   // (vcu) the last batch_verify's greedy token a row
    double vms = 0;       // the last batch_verify's window: its ms, rows and slots
    int vT = 0, vn = 0;
    std::vector<std::vector<double>> wms[2] = {std::vector<std::vector<double>>(TMAX + 1, std::vector<double>(TMAX + 1, 0.0)),
                                               std::vector<std::vector<double>>(TMAX + 1, std::vector<double>(TMAX + 1, 0.0))};
    std::vector<std::vector<int>> wcnt[2] = {std::vector<std::vector<int>>(TMAX + 1, std::vector<int>(TMAX + 1, 0)),
                                             std::vector<std::vector<int>>(TMAX + 1, std::vector<int>(TMAX + 1, 0))};
    std::vector<double> wscale[2] = {std::vector<double>(TMAX + 1, 1.0), std::vector<double>(TMAX + 1, 1.0)};
    int batch_room(int p) const override { return es[p] < 0 ? 0 : cap(es[p]) - (int) en.slot_hist(es[p]).size(); }
    void batch_end(int p) override {
        if (es.empty() || es[p] < 0) return;
        const int k = es[p];
        owner[k] = -1, es[p] = -1;   // the slot keeps its conversation for a request that goes on with it (batch_adopt)
    }
    const float* logits(int r) override {
        en.need_logits();
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) (lrow + r) * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    // the h of a pair that is read again with another token, to m_h's row q (27 Dec): the layer's last window left the h rows it read in
    // m_h (row r of its own rows; r >= q) and wrote its own residual over w_res, so w_res's row wr, taken until then, was the layer's
    // output after the token the sampler did not take. Q4E_FIX_DRAFTS=w: from w_res as before. Drafts only: the replies stay
    void fix_row(int q, int r, int wr) {
        static const bool old = [] { const char* e = std::getenv("Q4E_FIX_DRAFTS"); return e && std::string(e) == "w"; }();
        if (old || r < 0) en.copy_rows(&Card::m_h, q, &Card::w_res, wr, 1);
        else if (r != q) en.copy_rows(&Card::m_h, q, &Card::m_h, r, 1);
    }
    int draft(int last, int k, int* out) override {
        mout_gone();
        if (!mtp || k <= 0) return 0;
        drafted = true;
        auto t0 = std::chrono::steady_clock::now();
        catch_up(last);
        drate.none();
        // the fold drafted after row a's greedy token; a sampled reply that goes on with another one needs the pair read again with it
        // (21 Dec: until then such a round checked drafts that followed the wrong token: about every fifth one at temperature 0.7)
        static const bool fix = [] { const char* e = std::getenv("Q4E_FIX_DRAFTS"); return !(e && std::string(e) == "0"); }();
        if (fix && ftok >= 0 && d0 >= 0 && last != ftok) {
            fix_row(0, mrow, mrow);
            en.mtp_window(&last, 1, (int) en.hist.size(), md.data());
            d0 = md[0], p0 = en.mprob[0], mrow = 0;
        }
        ftok = -1;
        auto t1 = std::chrono::steady_clock::now();
        struct Add {
            double& a;
            std::chrono::steady_clock::time_point t;
            ~Add() { a += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
        } add{prof.dr, t1};
        if (prof_on) prof.cu += ms(t0, t1);
        if (!d2r.hot && (d0 < 0 || (by_rate ? !drate.start(p0) : p0 < min_p))) return 0;
        const int pos = (int) en.hist.size();   // last's position
        {
            std::vector<int> bd;
            if (k > 1 && d2_try(0, last, d0, p0, k, bd)) {
                std::copy(bd.begin(), bd.end(), out);
                drate.none();
                return (int) bd.size();
            }
            if (d0 < 0 || (by_rate ? !drate.start(p0) : p0 < min_p)) return 0;
        }
        k = std::min(k, mtp_cap);
        out[0] = d0;
        int row = mrow;
        for (int j = 1; j < k; ++j) {
            if (by_rate && !drate.more()) return j;
            en.copy_rows(&Card::m_h, 0, &Card::m_out, row, 1);
            en.mtp_window(&out[j - 1], 1, pos + j, md.data());
            row = 0;
            if (by_rate ? !drate.take(en.mprob[0]) : en.mprob[0] < min_p) return j;   // the gate: the chain stops at the first unlikely draft
            out[j] = md[0];
        }
        return k;
    }
    bool plans_drafts() const override { return by_rate; }
    std::string info() const override { return std::string("mtp=") + (mtp ? "nextn" : "off") + (by_rate ? " drafts=rate" : "") + (vit ? " vis=1" : ""); }
    long conversation_cache_mib() const override { return (long) (Engine::park_cap() >> 20); }

  private:
    // the MTP layer reads its pending pairs, `last` the token of the last one (it must sit at the conversation's end)
    void catch_up(int last) {
        if (!pend.on) return;
        pend.on = false;
        const int rows = (int) pend.toks.size() + 1;
        if (pend.pos + rows - 1 != (int) en.hist.size()) {
            d0 = -1;
            return;
        }
        std::vector<int> mt = pend.toks;
        mt.push_back(last);
        en.mtp_window(mt.data(), rows, pend.pos, md.data());
        d0 = md[rows - 1];
        p0 = en.mprob[rows - 1];
        mrow = rows - 1;
        ftok = -1;
    }
    Engine& en;
    const bool mtp;
    std::vector<int> nx, md, vwin, vnext;   // vnext: the last verify's greedy token a row
    bool nofold = false;   // the last verify left the MTP layer out (the blocks lead)
    int ftok = -1;   // d0 came from the fold: the token it follows (-1: the conversation's own)
    std::vector<float> lg;
    int vpos = 0, lrow = 0, d0 = -1, mrow = 0;
    float p0 = 0.f;
    bool drafted = false;   // draft() was called for the coming verify
    bool folded = false;    // the last verify window had the MTP layer folded in (its drafts in fmd)
    std::vector<int> fmd = std::vector<int>(TMAX);
    const bool on_cu = [] { const char* e = std::getenv("Q4E_ON"); return e && std::string(e).find("cu") != std::string::npos; }();
    static double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    const bool prof_on = [] { const char* e = std::getenv("Q4E_SERVE_PROF"); return e && std::string(e) == "1"; }();
    struct {
        int rounds = 0;
        double dr = 0, cu = 0, ver = 0, com = 0, out = 0;
        bool have_end = false;
        std::chrono::steady_clock::time_point end;
    } prof;
    const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.6f; }();
    // Q4E_DRAFT_RATE=1 (q4e_draft_rate.hpp): one chat's chain by tokens a ms, up to --spec drafts
    DraftRate drate;
    const bool by_rate = DraftRate::on();
    std::chrono::steady_clock::time_point t_ver, t_com;   // the round's verify began, the last commit ended
    bool have_com = false;
    struct {
        bool on = false;
        int pos = 0;
        std::vector<int> toks;
    } pend;
};

// the drafter's vocabulary when none is named: Q4E_DRAFT_VOCAB, else the repository's engine/data/draft_vocab_sl.bin beside this
// build (engine-q4e/build/q4e), else draft_vocab.bin in the working folder
static std::string default_draft_vocab() {
    if (const char* e = std::getenv("Q4E_DRAFT_VOCAB")) return e;
    const std::string self = q4e_exe_path();
    if (!self.empty()) {
        // Strip the executable name, then go up two folders to the repo's engine/data.
        // Both '/' and '\\' are separators on Windows; std::fopen accepts either.
        const size_t slash = self.find_last_of("/\\");
        std::string p = (slash == std::string::npos ? self : self.substr(0, slash))
                        + "/../../engine/data/draft_vocab_sl.bin";
        if (FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            return p;
        }
    }
    return "draft_vocab.bin";
}

int serve_main(int argc, char** argv) {
    const ServeArgs a = parse_serve_args(argc, argv);
    Engine::set_cache_mib(a.cache_mib);   // --conversation-cache-mib sets the park pool's budget (Q4E_PARK_MIB still wins)
    const auto t0 = std::chrono::steady_clock::now();
    MAXPOS = ctx_round(std::getenv("Q4E_CTX") ? std::atol(std::getenv("Q4E_CTX")) : (long) a.max_ctx);   // the K/V for --max-context
    const std::vector<int> slot_ctxs = slot_ctx_env(16384);
    if (a.batch > 1) KV_SLOTS = std::min(a.batch, TMAX), KV_SLOT_CTXS = slot_ctxs;
    VISION = a.vision;
    Engine en(a.model);
    // (12 Dec) the cards' least free memory after each step of the start, in one line (where the memory goes, e.g. for UD-Q5_K_XL)
    std::string mem;
    auto memstep = [&](const char* what) {
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        char b[64];
        std::snprintf(b, sizeof b, "%s%s %.2f", mem.empty() ? "" : ", ", what, fr / 1e9);
        mem += b;
    };
    memstep("weights and K/V");
    const bool mtp = a.spec > 0;
    if (mtp) en.load_drafter(a.draft_vocab.empty() ? default_draft_vocab() : a.draft_vocab);
    if (mtp) memstep("drafter");
    if (const char* d = std::getenv("Q4E_DFLASH2"); mtp && d && *d) {
        en.load_d2(d);
        memstep("DFlash 2");
    }
    if (!en.use_graph) throw std::runtime_error("q4e serve: the window graphs are needed (no Q4E_GRAPH=0 / Q4E_PROF=1)");
    en.capture();
    memstep("token graph");
    en.capture_win();
    memstep("window graphs");
    if (mtp) en.capture_mtp();
    en.capture_d2();
    if (mtp) memstep("MTP graphs");
    en.pf = pf::make_reader(en, mtp, a.batch > 1);
    memstep("reader");
    std::fprintf(stderr, "q4e: GB free on the cards after: %s\n", mem.c_str());
    if (a.batch > 1) {   // as many slots as the cards hold (Q4E_SLOT_CTX positions, default 16384 each; Q4E_SLOT_KEEP_MIB kept free, 150),
                         // at most the ones the K/V's allocation left room for (the last ones go first)
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        const size_t keep = (size_t) (std::getenv("Q4E_SLOT_KEEP_MIB") ? std::atoi(std::getenv("Q4E_SLOT_KEEP_MIB")) : 150) << 20;
        const int most = std::min({a.batch, KV_SLOTS, TMAX});
        int n = 1;
        size_t used = 0;
        while (n < most) {
            const size_t b = en.slot_bytes(n, std::min(slot_ctx_of(slot_ctxs, n), MAXPOS) / 256 * 256);
            if (fr < keep + used + b) break;
            used += b, ++n;
        }
        if (n < a.batch)
            std::fprintf(stderr, "q4e serve: --batch %d: %d slots fit (%.2f GB the extra ones, %.2f GB free)\n", a.batch, n, used / 1e9, fr / 1e9);
        if (n > 1) {
            en.setup_slots(n, slot_ctxs);
            en.capture_multi();
        }
    }
    if (en.k[0].slots.empty()) en.setup_slots(1, slot_ctxs);   // slot 0 alone (its conversations parked and brought back)
    if (Engine::park_cap()) {   // the parked conversations' pools now (page-locking them takes a while; pageable with Q4E_PAGEABLE_CCACHE=1)
        if (pageable_ccache())
            std::fprintf(stderr, "q4e: Q4E_PAGEABLE_CCACHE=1: parked conversations in pageable host memory\n");
        en.park_ready();
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            if (const int node = card_node(); node >= 0 && node < 256 && node_bytes(node).all > 0)
                std::fprintf(stderr, "q4e: card %d: %.1f GB of host memory (K/V, raw keys, parked conversations), %.0f %% of it on its own node (%d)\n", kc.c, node_bytes(node).all / 1e9,
                             100 * node_bytes(node).own / node_bytes(node).all, node);
        }
    }
    {   // (13 Dec, issue #56) what the cards really have left once everything is in: the slots' graphs and the parked pool come after
        // the lines above (on two P100 they took ~150-200 MB a card), and a request needs a little at first use
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        std::fprintf(stderr, "q4e serve: %.0f MB free on the cards when serving%s\n", fr / 1e6,
                     fr < (64u << 20) ? " - few: raise Q4E_KV_KEEP_TIER_MIB (two tiers) or Q4E_KV_KEEP_MIB, or lower Q4E_PARK_MIB" : "");
    }
    std::fprintf(stderr, "q4e serve: loaded in %.1f s, spec %d, lookup %d, max context %d\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), a.spec, a.lookup, MAXPOS);
    ServeArgs b = a;
    b.spec = std::min(a.spec, TS - 1);
    // lookup drafts at most Q4E_SERVE_LOOKUP (default the args' --lookup): the serving loop starts a reply at 4 drafts a window and
    // doubles them while they are all taken (5 Dec, Strata's server: edits py / md 242.6 / 250.5 at 15 against 227.0 / 230.6 at 4;
    // fresh text stays at 4: 137.1, at a fixed 15 it was 129.5)
    const char* lv = std::getenv("Q4E_SERVE_LOOKUP");
    b.lookup = std::min(a.lookup, lv ? std::min(std::atoi(lv), TMAX - 1) : TMAX - 1);
    Served s(en, mtp);
    s.mtp_cap = std::max(1, b.spec);
    if (const char* m = std::getenv("Q4E_VIT"); a.vision && m && *m) {   // the picture encoder's file (mmproj); without it, or when it cannot be used: no VIS
        try {
            s.start_pictures(m);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "q4e: no pictures on the cards: %s\n", ex.what());
        }
    }
    return serve(s, b);
}
}  // namespace q4e

int main(int argc, char** argv) {
    using namespace q4e;
    // (13 Dec, issue #56) every kernel's code on the cards before the K/V takes what is left: with CUDA's lazy loading (the
    // default since 12.2) the read's kernels came in during the first prompt read and took ~35 MB a card the load had already given
    // away. CUDA_MODULE_LOADING set in the environment wins
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    pf::p2p_check();   // (13 Dec) peer access tried in a child process first, before this one touches CUDA
    if (wants_serve(argc, argv)) {
        int code = 1;
        try {
            code = serve_main(argc, argv);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fprintf(stderr, "q4e serve: %s\n", e.what());
        }
        std::fflush(stdout);
        std::_Exit(code);   // the stdin reader thread may still wait
    }
    std::string model, prompts, dump;
    int greedy = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--prompts") prompts = next();
        else if (a == "--dump") dump = next();
        else if (a == "--greedy") greedy = std::stoi(next());
        else throw std::runtime_error("unknown option " + a);
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        if (const char* cv = std::getenv("Q4E_CTX")) MAXPOS = ctx_round(std::atol(cv));
        Engine en(model);
        const char* mv = std::getenv("Q4E_MTP");
        int KM = mv ? std::min(std::atoi(mv), TS - 1) : 0;   // (a line of Q4E_SWEEP may lower it)
#ifdef Q4E_TITAN
        if (KM + 1 > titan_snap_t()) throw std::runtime_error("q4e titan: Q4E_MTP " + std::to_string(KM) + " needs Q4E_SNAP_T > " + std::to_string(KM));
#endif
        if (KM > 0) {
            en.load_drafter(default_draft_vocab());
        }
        if (en.use_graph) {
            en.capture();
            en.capture_win();
            if (KM > 0) en.capture_mtp();
            en.pf = pf::make_reader(en, KM > 0);
        }
        std::fprintf(stderr, "q4e: loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        auto P = read_prompts(prompts);
        if (const char* mv = std::getenv("Q4E_MULTI")) {
            // Q4E_MULTI=n: prompts 0 .. n - 1 decoded together, each with its own drafts (Q4E_LOOKUP: prompt lookup, Q4E_MTP: the MTP
            // layer's chain; its first draft from the fold) in one window; each answer must be the one of that prompt alone
            const int n = std::atoi(mv);
            if (n < 2 || n > (int) P.size() || en.pf || !en.use_graph) throw std::runtime_error("q4e: Q4E_MULTI needs n prompts, Q4E_PF=0 and graphs");
            en.setup_slots(n, slot_ctx_env(16384));
            en.capture_multi();
            const char* lv = std::getenv("Q4E_LOOKUP");
            const int K = lv ? std::min(std::atoi(lv), TMAX - 1) : 0;
            const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.6f; }();
            struct Lane {
                std::vector<int> ctx, out, d;
                int cur = 0, d0 = -1, mrow = -1;
                float p0 = 0.f;
            };
            std::vector<Lane> ln((size_t) n);
            std::vector<int> nx(TMAX), mt(TMAX), md(TMAX);
            const int W = TMAX;
            for (int c = n - 1; c >= 0; --c) {   // each prompt through slot 0's windows (the MTP layer's pairs too), then moved to its slot
                en.reset();
                Lane& l = ln[(size_t) c];
                for (size_t i = 0; i < P[c].size(); i += W) {
                    const int T = (int) std::min<size_t>(W, P[c].size() - i);
                    en.window(P[c].data() + i, T, (int) i, nx.data(), nullptr);
                    l.cur = nx[T - 1];
                    if (KM > 0) {
                        for (int j = 0; j < T; ++j) mt[j] = i + 1 + j < P[c].size() ? P[c][i + 1 + j] : l.cur;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                        en.mtp_window(mt.data(), T, (int) i + 1, md.data());
                        if (i + T == P[c].size()) l.d0 = md[T - 1], l.p0 = en.mprob[T - 1];
                    }
                }
                if (c > 0) en.copy_slot(0, c, (int) P[c].size());
                l.ctx = P[c];
                l.ctx.push_back(l.cur);
                l.out.push_back(l.cur);
            }
            if (const char* mb = std::getenv("Q4E_MBENCH")) {
                // Q4E_MBENCH=5;3,2;2,2,1: ms a multi window of these layouts (rows a slot; slot s's rows the last tokens of prompt s, at its
                // end; Q4E_MTP > 0: with the fold), Q4E_BENCH_R (50) windows each after 5 (the slots' states drift: timing only)
                const int R = std::getenv("Q4E_BENCH_R") ? std::atoi(std::getenv("Q4E_BENCH_R")) : 50;
                const std::string spec = mb;
                for (size_t a = 0; a < spec.size();) {
                    size_t b = spec.find(';', a);
                    if (b == std::string::npos) b = spec.size();
                    std::vector<int> ml;
                    for (size_t c = a; c < b;) {
                        size_t d = spec.find(',', c);
                        if (d == std::string::npos || d > b) d = b;
                        ml.push_back(std::atoi(spec.substr(c, d - c).c_str()));
                        c = d + 1;
                    }
                    a = b + 1;
                    if ((int) ml.size() > n) continue;
                    std::vector<int> tk, md2(TMAX), keep0(ml.size(), 0);
                    std::vector<size_t> h0;
                    for (size_t s = 0; s < ml.size(); ++s) {
                        h0.push_back(en.slot_hist((int) s).size());
                        for (int j = 0; j < ml[s]; ++j) tk.push_back(P[s][P[s].size() - (size_t) ml[s] + (size_t) j]);
                    }
                    double t = 0;
                    for (int r = 0; r < R + 5; ++r) {
                        const auto w0 = std::chrono::steady_clock::now();
                        en.window_lay(ml, tk.data(), nx.data(), true, KM > 0 ? md.data() : nullptr);
                        en.commit_lay(ml, keep0.data());
                        en.sync();
                        if (r >= 5) t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                        for (size_t s = 0; s < ml.size(); ++s) en.slot_hist((int) s).resize(h0[s]);
                    }
                    std::string name;
                    for (int r : ml) name += (name.empty() ? "" : ",") + std::to_string(r);
                    std::fprintf(stderr, "q4e: mbench [%s]%s: %.3f ms a window\n", name.c_str(), KM > 0 ? " fold" : "", t / R);
                }
                return 0;
            }
            std::vector<int> lay((size_t) n), toks(TMAX), keep((size_t) n), cl, ct, cp, cd(TMAX);
            int windows = 0, rows = 0, drafted = 0, accepted = 0, chains = 0;
            en.t_win = en.t_mtp = en.t_cap = 0, en.n_win = en.n_mtp = en.n_cap = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (;;) {
                bool any = false;
                for (Lane& l : ln) any |= (int) l.out.size() < greedy;
                if (!any) break;
                // each lane's drafts: lookups, else the MTP layer's chain from its fold draft (all lanes' chain steps in one MTP window)
                std::vector<int> chain((size_t) n, 0);
                for (int s = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    l.d.clear();
                    if ((int) l.out.size() >= greedy) continue;
                    if (K > 0) l.d = lookup(l.ctx, K);
                    if ((int) l.d.size() < 3 && KM > 0 && l.d0 >= 0 && l.p0 >= min_p) l.d.assign(1, l.d0), chain[(size_t) s] = l.mrow >= 0;
                }
                for (int j = 1; j < KM; ++j) {
                    cl.assign((size_t) n, 0), ct.clear(), cp.assign((size_t) n, 0);
                    int q = 0;
                    for (int s = 0; s < n; ++s) {
                        if (!chain[(size_t) s]) continue;
                        Lane& l = ln[(size_t) s];
                        cl[(size_t) s] = 1, ct.push_back(l.d.back()), cp[(size_t) s] = (int) en.slot_hist(s).size() + j;
                        en.copy_rows(&Card::m_h, q++, &Card::m_out, l.mrow, 1);
                    }
                    if (!q) break;
                    en.mtp_lay(cl, ct.data(), cp.data(), cd.data());
                    ++chains;
                    q = 0;
                    for (int s = 0; s < n; ++s) {
                        if (!chain[(size_t) s]) continue;
                        Lane& l = ln[(size_t) s];
                        l.mrow = q;
                        if (en.mprob[(size_t) q] < min_p) chain[(size_t) s] = 0;
                        else l.d.push_back(cd[(size_t) q]);
                        ++q;
                    }
                }
                // the window: at most TS rows (drafts cut from the lane with the most)
                for (;;) {
                    int T = 0, most = -1;
                    for (int s = 0; s < n; ++s) {
                        const Lane& l = ln[(size_t) s];
                        if ((int) l.out.size() >= greedy) continue;
                        T += 1 + (int) l.d.size();
                        if (most < 0 || l.d.size() > ln[(size_t) most].d.size()) most = s;
                    }
                    if (T <= TS) break;
                    ln[(size_t) most].d.pop_back();
                }
                int T = 0;
                for (int s = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    lay[(size_t) s] = (int) l.out.size() >= greedy ? 0 : 1 + (int) l.d.size();
                    if (!lay[(size_t) s]) continue;
                    toks[(size_t) T++] = l.cur;
                    for (int t : l.d) toks[(size_t) T++] = t;
                }
                en.window_lay(lay, toks.data(), nx.data(), true, KM > 0 ? md.data() : nullptr);
                ++windows, rows += T;
                for (int s = 0, o = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    if (!lay[(size_t) s]) continue;
                    int a = 0;
                    while (a < (int) l.d.size() && nx[(size_t) (o + a)] == l.d[(size_t) a]) ++a;
                    keep[(size_t) s] = a;
                    drafted += (int) l.d.size(), accepted += a;
                    for (int j = 0; j < a; ++j) l.out.push_back(l.d[(size_t) j]), l.ctx.push_back(l.d[(size_t) j]);
                    l.cur = nx[(size_t) (o + a)];
                    l.out.push_back(l.cur), l.ctx.push_back(l.cur);
                    if (KM > 0) l.d0 = md[(size_t) (o + a)], l.p0 = en.mprob[(size_t) (o + a)], l.mrow = o + a;
                    o += lay[(size_t) s];
                }
                en.commit_lay(lay, keep.data());
            }
            en.sync();
            const double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (int c = 0; c < n; ++c) {
                Lane& l = ln[(size_t) c];
                l.out.resize((size_t) greedy);
                FILE* f = std::fopen((dump + "." + std::to_string(c) + ".tok").c_str(), "w");
                for (int t : l.out) std::fprintf(f, "%d\n", t);
                std::fclose(f);
            }
            // without the captures of the layouts' graphs (made at a layout's first use)
            const double tn = ts - en.t_cap, wn = en.t_win - en.t_cap;
            std::fprintf(stderr, "q4e: %d conversations together: %d tokens each in %.2f s (%.1f tok/s each, %.1f together); %d windows of %.2f rows "
                                 "(%.2f ms), drafts %d of %d, %d chain steps (%.2f ms); %d layouts captured (%.1f ms each), not counted\n",
                         n, greedy, tn, greedy / tn, n * greedy / tn, windows, (double) rows / std::max(windows, 1),
                         windows ? 1e3 * wn / windows : 0.0, accepted, drafted, chains, en.n_mtp ? 1e3 * en.t_mtp / en.n_mtp : 0.0, en.n_cap,
                         en.n_cap ? 1e3 * en.t_cap / en.n_cap : 0.0);
            return 0;
        }
        if (const char* bv = std::getenv("Q4E_BENCH")) {   // Q4E_BENCH=1,2,4: ms a window of T tokens (draft windows, after the first prompt)
            en.reset();
            std::vector<int> nx(TMAX);
            // Q4E_BENCH_PF=1: the prompt but its last token in chunks first, as the server reads it (6 Dec: windows of 16 took ~9 min
            // for 137k)
            size_t i0 = 0;
            if (std::getenv("Q4E_BENCH_PF") && en.pf && P[0].size() > 1) {
                en.pf->read(P[0].data(), (int) P[0].size() - 1, 0);
                i0 = P[0].size() - 1;
            }
            for (size_t i = i0; i < P[0].size(); i += TMAX) {
                const int T = (int) std::min<size_t>(TMAX, P[0].size() - i);
                en.window(P[0].data() + i, T, (int) i, nx.data(), nullptr);
            }
            const int pos = std::getenv("Q4E_BENCH_POS") ? std::atoi(std::getenv("Q4E_BENCH_POS")) : (int) P[0].size();   // the windows' place
            std::string list = bv;
            for (size_t a = 0; a < list.size();) {
                size_t b = list.find(',', a);
                if (b == std::string::npos) b = list.size();
                const int T = std::atoi(list.substr(a, b - a).c_str());
                a = b + 1;
                if (T < 1 || T > TMAX) continue;
                std::vector<int> toks(P[0].end() - std::min<size_t>(T, P[0].size()), P[0].end());
                toks.resize(T, toks.empty() ? 0 : toks.back());
                const int R = std::getenv("Q4E_BENCH_R") ? std::atoi(std::getenv("Q4E_BENCH_R")) : 100;
                for (int r = 0; r < R + 5; ++r) {
                    if (r == 5) {   // the warm-up's (and before the first T the prompt's) windows out of the profile too
                        en.t_win = 0, en.n_win = 0;
                        if (g_prof.on) g_prof.sum.clear(), g_prof.tokens = 0;
                    }
                    en.window(toks.data(), T, pos, nx.data(), nullptr, T > 1);
                    en.commit(0, T, pos);
                    en.sync();
                }
                std::fprintf(stderr, "q4e: bench T %d: %.3f ms a window, %.3f ms a token\n", T, 1e3 * en.t_win / en.n_win, 1e3 * en.t_win / en.n_win / T);
                if (g_prof.on) {   // Q4E_PROF=1: where a window of T goes (no graphs: the parts in turn; "tokens" are windows here)
                    prof_print();
                    g_prof.sum.clear(), g_prof.tokens = 0;
                }
                if (en.k[0].xt && T <= 3) {   // the last 8000 exchanges: each card's wait for the other's first word (cycles -> us at the SM clock)
                    std::vector<long long> a((size_t) 8192 * 3), b(a.size());
                    CK(cudaSetDevice(en.k[0].dev));
                    CK(cudaMemcpy(a.data(), en.k[0].xt, a.size() * 8, cudaMemcpyDeviceToHost));
                    CK(cudaSetDevice(en.k[1].dev));
                    CK(cudaMemcpy(b.data(), en.k[1].xt, b.size() * 8, cudaMemcpyDeviceToHost));
                    int clk = 0;
                    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, en.k[0].dev));   // kHz
                    const double us = 1e3 / clk;
                    double put = 0, w0 = 0, w1 = 0, wmin = 0, wdiff = 0, tot = 0;
                    int cnt = 0;
                    for (int x = 0; x < 8192; ++x) {
                        if (!a[x * 3 + 2] || !b[x * 3 + 2]) continue;
                        put += (a[x * 3] + b[x * 3]) * 0.5 * us;
                        w0 += a[x * 3 + 1] * us, w1 += b[x * 3 + 1] * us;
                        wmin += std::min(a[x * 3 + 1], b[x * 3 + 1]) * us;
                        wdiff += std::abs(a[x * 3 + 1] - b[x * 3 + 1]) * us;
                        tot += (a[x * 3 + 2] + b[x * 3 + 2]) * 0.5 * us;
                        ++cnt;
                    }
                    if (cnt)
                        std::fprintf(stderr, "q4e: exchanges (%d, at %d MHz): put %.2f us, wait card 0 %.2f / card 1 %.2f us, the lesser wait %.2f "
                                             "(transport), the difference %.2f (skew), kernel %.2f us\n", cnt, clk / 1000, put / cnt, w0 / cnt, w1 / cnt,
                                     wmin / cnt, wdiff / cnt, tot / cnt);
                    for (auto& kc : en.k) {
                        CK(cudaSetDevice(kc.dev));
                        CK(cudaMemset(kc.xt, 0, (size_t) 8192 * 3 * 8));
                    }
                }
            }
            return 0;
        }
        FILE* fsel = std::getenv("Q4E_SELDUMP") ? std::fopen(std::getenv("Q4E_SELDUMP"), "wb") : nullptr;
        auto seldump = [&](int T) {
            if (!fsel) return;
            en.sync();
            std::vector<int> v((size_t) NL * TMAX * TOPK);
            CK(cudaSetDevice(0));
            CK(cudaMemcpy(v.data(), en.k[0].w_seldump, v.size() * sizeof(int), cudaMemcpyDeviceToHost));
            std::fwrite(&T, 4, 1, fsel);
            for (int l = 0; l < NL; ++l) std::fwrite(v.data() + (size_t) l * TMAX * TOPK, 4, (size_t) T * TOPK, fsel);
            std::fflush(fsel);
        };
        // Q4E_PF_SWEEP=G3,G3,... (a measurement): all prompts once a value of Q4E_PF_G3 in one load; the dumps: PREFIX_v0.N, PREFIX_v1.N ...
        std::vector<int> sweep;
        const size_t np0 = P.size();
#ifdef Q4E_G3
        if (const char* e = std::getenv("Q4E_PF_SWEEP")) {
            std::stringstream ss(e);
            for (std::string s; std::getline(ss, s, ',');) sweep.push_back(std::atoi(s.c_str()));
            for (size_t v = 1; v < sweep.size(); ++v)
                for (size_t i = 0; i < np0; ++i) P.push_back(std::vector<int>(P[i]));
        }
#endif
        const std::string dump0 = dump;
        // Q4E_SWEEP=FILE or - (28 Dec 2026, 404 Engine: the experiment harness): many settings in one load. A line a setting, read when the one before is done:
        //   NAME [+SWITCH] [-SWITCH] [T=1,2,3] [R=30] [N=9] [G=512] [KEY=VALUE] ...        # a remark
        // Its switches are added to Q4E_ON / Q4E_OFF, its KEY=VALUEs to the environment (until the next line; settings read while running, and Q4E_MTP up to
        // the load's), and the graphs are made anew if the switches changed. Then R windows of each size T: the median ms, alone and with the MTP layer
        // behind them, the ms of a commit after them, and a hash of all their logits and drafts against the first line's (every line starts from the same
        // prompt's state and does the same windows, so the bits must be the same); then the first N prompts, G tokens each, against the first line's
        // tokens. Dumps: PREFIX_NAME.N. The settings a line does not name stay as Q4E_SWEEP_DEF (a line without a name) has them
        std::ifstream swfile;
        std::istream* swf = nullptr;
        if (const char* e = std::getenv("Q4E_SWEEP")) {
            if (std::string(e) != "-") {
                swfile.open(e);
                if (!swfile) throw std::runtime_error(std::string("q4e: no sweep file ") + e);
            }
            swf = std::string(e) == "-" ? &std::cin : &swfile;
        }
        const std::vector<std::vector<int>> Psw = P;
        std::vector<std::vector<int>> sw_ref(np0);
        std::map<int, std::pair<uint64_t, uint64_t>> sw_hash;
        std::map<int, std::vector<float>> sw_prob;
        std::string sw_name, sw_graphs = Engine::sw_on() + "|" + Engine::sw_off();
        const std::string sw_on0 = Engine::sw_on(), sw_off0 = Engine::sw_off();
        std::vector<std::pair<std::string, std::string>> sw_env;   // the last line's settings: name, the value before ("\1": none)
        const int KM0 = KM, greedy0 = greedy;
        size_t sw_first = 0;
        auto fnv = [](uint64_t h, const void* v, size_t words) {
            const uint32_t* w = (const uint32_t*) v;
            for (size_t i = 0; i < words; ++i) h = (h ^ w[i]) * 1099511628211ull;
            return h;
        };
        auto sw_bench = [&](const std::string& list, int R) {
            en.reset();
            const std::vector<int>& p0 = Psw[0];
            std::vector<int> nx(TMAX), md(TMAX);
            std::vector<float> host((size_t) VOCAB / 2 * TMAX);
            size_t i0 = 0;
            if (en.pf && p0.size() > 1) en.pf->read(p0.data(), (int) p0.size() - 1, 0), i0 = p0.size() - 1;
            // the draft layer's rows too, up to the one behind the prompt's last token (without it that row held zeros in the first line, the last prompt's in the others)
            const bool fl = KM0 > 0 && en.fold_ok;
            for (size_t i = i0; i < p0.size(); i += TMAX)
                en.window(p0.data() + i, (int) std::min<size_t>(TMAX, p0.size() - i), (int) i, nx.data(), nullptr, false, fl ? md.data() : nullptr);
            const int pos = (int) p0.size();
            en.save_ckpt();   // every size starts from the prompt's states (each window moves them a token on), whatever sizes a line has
            std::stringstream ss(list);
            for (std::string t; std::getline(ss, t, ',');) {
                const int T = std::atoi(t.c_str());
                if (T < 1 || T > TMAX) continue;
                std::vector<int> toks(p0.end() - std::min<size_t>(T, p0.size()), p0.end());
                toks.resize(T, toks.back());
                uint64_t h[2] = {14695981039346656037ull, 14695981039346656037ull};
                double med[2] = {0, 0}, mc = 0;
                for (int fold = 0; fold < (KM > 0 && en.fold_ok ? 2 : 1); ++fold) {
                    std::vector<double> ms, cm;
                    en.load_ckpt();
                    for (int r = 0; r < R + 3; ++r) {
                        const auto a = std::chrono::steady_clock::now();
                        en.window(toks.data(), T, pos, nx.data(), nullptr, T > 1, fold ? md.data() : nullptr);
                        const auto b = std::chrono::steady_clock::now();
                        if (r + 1 == R + 3) en.need_logits(false), h[0] = fnv(h[0], nx.data(), T);   // (the winners too: with qhead they do not come from these logits)
                        if (r + 1 == R + 3)   // the last window's logits, before the commit
                            for (auto& kc : en.k) {
                                CK(cudaSetDevice(kc.dev));
                                CK(cudaMemcpy(host.data(), kc.w_logits, (size_t) T * (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
                                h[0] = fnv(h[0], host.data(), (size_t) T * (VOCAB / 2));
                                if (fold && kc.c == 0) h[1] = fnv(h[1], md.data(), T);
                            }
                        const auto c = std::chrono::steady_clock::now();
                        en.commit(0, T, pos);
                        en.sync();
                        if (r >= 3) {
                            ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
                            cm.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c).count());
                        }
                    }
                    std::sort(ms.begin(), ms.end()), std::sort(cm.begin(), cm.end());
                    med[fold] = ms[ms.size() / 2], mc = cm[cm.size() / 2];
                }
                float dp = 0.f;   // the drafts' probabilities may differ in their last bits (Q4E_ON=dhead)
                if (KM > 0 && en.fold_ok) {
                    std::vector<float>& ref = sw_prob[T];
                    if (ref.empty()) ref.assign(en.mprob.begin(), en.mprob.begin() + T);
                    for (int t = 0; t < T; ++t) dp = std::max(dp, std::fabs(en.mprob[(size_t) t] - ref[(size_t) t]));
                }
                if (!(dp < 0.002f)) ++h[1];
                const auto it = sw_hash.find(T);
                const bool first = it == sw_hash.end();
                if (first) sw_hash[T] = {h[0], h[1]};
                std::fprintf(stderr, "sweep\t%s\tT\t%d\t%.3f\t%.3f\t%.3f\t%016llx\t%016llx\t%s\n", sw_name.c_str(), T, med[0], med[1], mc, (unsigned long long) h[0],
                             (unsigned long long) h[1], first ? "first" : it->second == std::make_pair(h[0], h[1]) ? "same" : "DIFFERENT");
            }
        };
        auto sw_more = [&]() -> bool {   // the next setting: true when there are prompts to run with it
            for (std::string line; std::getline(*swf, line);) {
                line = line.substr(0, line.find('#'));
                std::stringstream ss((std::getenv("Q4E_SWEEP_DEF") ? std::string(std::getenv("Q4E_SWEEP_DEF")) + " " : std::string()) + line);
                std::string name, on = sw_on0, offl = sw_off0, tl;
                int R = 30, N0 = (int) np0;
                greedy = greedy0;
                for (auto& e : sw_env) e.second == "\1" ? unsetenv(e.first.c_str()) : setenv(e.first.c_str(), e.second.c_str(), 1);
                sw_env.clear();
                std::stringstream ln(line);
                if (!(ln >> name)) continue;
                for (std::string w; ss >> w;) {
                    const size_t q = w.find('=');
                    if (w[0] == '+') on += (on.empty() ? "" : ",") + w.substr(1);
                    else if (w[0] == '-') offl += (offl.empty() ? "" : ",") + w.substr(1);
                    else if (q == std::string::npos) continue;   // (the name)
                    else if (w.compare(0, q, "T") == 0) tl = w.substr(q + 1);
                    else if (w.compare(0, q, "R") == 0) R = std::max(1, std::atoi(w.c_str() + q + 1));
                    else if (w.compare(0, q, "N") == 0) N0 = std::min((int) np0, std::max(0, std::atoi(w.c_str() + q + 1)));
                    else if (w.compare(0, q, "G") == 0) greedy = std::atoi(w.c_str() + q + 1);
                    else {
                        const std::string key = w.substr(0, q);
                        const char* was = std::getenv(key.c_str());
                        sw_env.push_back({key, was ? was : "\1"});
                        setenv(key.c_str(), w.c_str() + q + 1, 1);
                    }
                }
                std::reverse(sw_env.begin(), sw_env.end());   // (a setting named twice goes back to its first value last)
                sw_name = name;
                Engine::sw_on() = on, Engine::sw_off() = offl;
                const char* m2 = std::getenv("Q4E_MTP");
                KM = std::min(KM0, m2 ? std::atoi(m2) : 0);
                std::string graphs = on + "|" + offl;   // (settings are read while the graphs are made, too)
                for (auto& e : sw_env) graphs += "|" + e.first + "=" + std::getenv(e.first.c_str());
                if (graphs != sw_graphs && en.use_graph) {
                    const auto a = std::chrono::steady_clock::now();
                    en.recapture(KM0 > 0);
                    std::fprintf(stderr, "q4e: graphs made anew in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
                    sw_graphs = graphs;
                }
                char ts[32];
                const std::time_t tt = std::time(nullptr);
                std::strftime(ts, sizeof ts, "%H:%M:%S", std::localtime(&tt));
                std::fprintf(stderr, "sweep\t%s\tSTART\t%s\ton %s\toff %s\t%s\n", name.c_str(), ts, on.c_str(), offl.c_str(), line.c_str());
                if (!tl.empty()) sw_bench(tl, R);
                std::fflush(stderr);
                if (N0 > 0 && greedy > 0) {
                    sw_first = P.size();
                    P.insert(P.end(), Psw.begin(), Psw.begin() + N0);
                    dump = dump0 + "_" + name;
                    return true;
                }
                std::fprintf(stderr, "sweep\t%s\tEND\n", name.c_str());
            }
            return false;
        };
        if (swf) P.clear();
        for (size_t n = 0; n < P.size() || (swf && sw_more()); ++n) {
            en.reset();
#ifdef Q4E_G3
            if (!sweep.empty()) {
                pf::g_g3 = sweep[n / np0];
                dump = dump0 + "_v" + std::to_string(n / np0);
            }
#endif
            const std::string dn = dump + "." + std::to_string(swf ? n - sw_first : n % np0);
            std::vector<float> lg;
            auto t1 = std::chrono::steady_clock::now();
            int nxt = 0;
            const char* wv = std::getenv("Q4E_WIN");
            const int W = wv ? std::atoi(wv) : TMAX;
            std::vector<int> drafts;   // the MTP layer's drafts for the first window after the prompt
            float dprob = 1.f;         // drafts[0]'s probability
            // Q4E_TREESTAT=1 (8 Dec, a measurement for tree drafts; nothing else changes): each MTP draft's runner-up in the draft
            // vocabulary and, where the model's token at its depth is known, whether the draft or else the runner-up was it.
            // [g][j]: g 1 for a draft the gate (Q4E_DRAFT_MIN_P) left out, j its depth
            const bool tstat = std::getenv("Q4E_TREESTAT") != nullptr;
            int alt0 = -1, ts_mis = 0;
            long ts_n[2][TMAX] = {}, ts_t1[2][TMAX] = {}, ts_t2[2][TMAX] = {};
            auto top2 = [&](int row, int best) {   // the runner-up of the drafter's logits row over both cards' halves
                float b0 = -INFINITY, b1 = -INFINITY;
                int i0 = -1, i1 = -1;
                std::vector<float> v;
                for (auto& kc : en.k) {
                    CK(cudaSetDevice(kc.dev));
                    CK(cudaDeviceSynchronize());
                    v.resize(kc.nd);
                    CK(cudaMemcpy(v.data(), kc.m_logits + (size_t) row * kc.nd, (size_t) kc.nd * 4, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < kc.nd; ++j) {
                        if (v[j] > b0) b1 = b0, i1 = i0, b0 = v[j], i0 = kc.dids[j];
                        else if (v[j] > b1) b1 = v[j], i1 = kc.dids[j];
                    }
                }
                ts_mis += i0 != best;
                return i1;
            };
            auto tsee = [&](int g, int j, int c1, int c2, int truth) {
                ++ts_n[g][j];
                if (c1 == truth) ++ts_t1[g][j];
                else if (c2 == truth) ++ts_t2[g][j];
            };
            const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.6f; }();
            // Q4E_DRAFT_CUM=c (27 Dec, 404 Engine; 0: off): the chain goes on while the probability that ALL its drafts hold is c or
            // more, instead of each draft's own Q4E_DRAFT_MIN_P: a row more pays while that probability x the ms a token > the row's ms.
            // Q4E_DRAFT_LOG=file: a line a round: accepted, drafts, their probabilities (the last one may be the gate's)
            const float cum_p = [] { const char* e = std::getenv("Q4E_DRAFT_CUM"); return e ? (float) std::atof(e) : 0.f; }();
            FILE* dlog = [] { const char* e = std::getenv("Q4E_DRAFT_LOG"); return e && *e ? std::fopen(e, "a") : nullptr; }();
            if (dlog) std::fprintf(dlog, "prompt %zu\n", n);
            // Q4E_DRAFT_RATE=1: the chain's length by tokens a ms (q4e_draft_rate.hpp), as the server's one-chat path has it
            DraftRate drate;
            const bool by_rate = DraftRate::on();
            // Q4E_DRAFT_LOG_ALL=1: every position of the answer gets a chain (nothing drafted is kept: slow; for bench/ratesim.py)
            const bool log_all = dlog && std::getenv("Q4E_DRAFT_LOG_ALL") && std::atoi(std::getenv("Q4E_DRAFT_LOG_ALL")) != 0;
            const bool chunked = W > 0 && en.pf && (int) P[n].size() - 1 >= en.pf_min;
            en.dyn_reset();
            en.dyn_words(P[n].data(), (int) P[n].size());
            if (W > 0 && (en.use_graph || g_prof.on)) {
                std::vector<int> nx(TMAX), mt(TMAX), md(TMAX);
                if (chunked) en.pf->read(P[n].data(), (int) P[n].size() - 1, 0);   // all but the last token in chunks
                for (size_t i = chunked ? P[n].size() - 1 : 0; i < P[n].size(); i += W) {
                    const int T = (int) std::min<size_t>(W, P[n].size() - i);
                    en.window(P[n].data() + i, T, (int) i, nx.data(), i + T == P[n].size() ? &lg : nullptr);
                    nxt = nx[T - 1];
                    if (KM > 0) {   // pairs (token at p0 + 1 + j, h of p0 + j), the next token last
                        for (int j = 0; j < T; ++j) mt[j] = i + 1 + j < P[n].size() ? P[n][i + 1 + j] : nxt;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                        en.mtp_window(mt.data(), T, (int) i + 1, md.data());
                        if (i + T == P[n].size()) drafts.assign(1, md[T - 1]), dprob = en.mprob[T - 1];
                        if (tstat && i + T == P[n].size()) alt0 = top2(T - 1, md[T - 1]);
                    }
                }
            } else {
                for (size_t i = 0; i < P[n].size(); ++i) nxt = en.step(P[n][i], (int) i, i + 1 == P[n].size() ? &lg : nullptr);
            }
            const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            {
                FILE* f = std::fopen(dn.c_str(), "wb");
                std::fwrite(lg.data(), 4, lg.size(), f);
                std::fclose(f);
            }
            std::vector<int> out;
            int pos = (int) P[n].size();
            auto t2 = std::chrono::steady_clock::now();
            const char* lv = std::getenv("Q4E_LOOKUP");
            const int K = lv ? std::min(std::atoi(lv), TMAX - 1) : 0;
            int windows = 0, drafted = 0, accepted = 0;
            if (K > 0 || KM > 0) {   // drafts (prompt lookup, the MTP layer), checked in one window; the answer is the same as without them
                std::vector<int> ctx = P[n];
                ctx.push_back(nxt);
                out.push_back(nxt);
                std::vector<int> toks(TMAX), nx(TMAX), mt(TMAX), md(TMAX);
                int mrow = (int) (P[n].size() - 1) % std::max(W, 1);   // the last catch-up's row of m_out (the MTP residual of nxt's position)
                {
                    const int last = (int) P[n].size() % std::max(W, 1);
                    mrow = chunked ? 0 : (last ? last : std::max(W, 1)) - 1;
                }
                double ph[4] = {0, 0, 0, 0};   // the chain, the main window, the commit, the catch-up (host seconds, synced)
                auto now = [] { return std::chrono::steady_clock::now(); };
                auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
                while ((int) out.size() < greedy) {
                    auto q0 = now();
                    std::vector<int> d = K > 0 ? lookup(ctx, K) : std::vector<int>{};
                    std::vector<int> alts;   // (Q4E_TREESTAT) d's runner-ups
                    int gdepth = -1, gdr = -1, galt = -1;   // (Q4E_TREESTAT) the chain's draft the gate left out: its depth, it, its runner-up
                    const int c01 = drafts.empty() ? -1 : drafts[0], c02 = alt0;
                    std::vector<float> dp;   // (Q4E_DRAFT_LOG)
                    double cp = dprob;   // (Q4E_DRAFT_CUM) every draft so far holds
                    drate.none();
                    if ((int) d.size() < 3 && KM > 0 && !drafts.empty() && (by_rate ? drate.start(dprob) : dprob >= (cum_p > 0.f ? cum_p : min_p))) {
                        // the MTP layer's chain: drafts[0] came from the last catch-up; each next one from the layer's own residual,
                        // until a draft's probability is below Q4E_DRAFT_MIN_P (default 0.6: 5 Dec, MTP 2 / 3 / 4 best at 0.6, served +1.2 %)
                        d.assign(1, drafts[0]);
                        dp.assign(1, dprob);
                        alts.assign(1, alt0);
                        for (int j = 1; j < KM; ++j) {
                            if (by_rate && !drate.more()) break;
                            en.copy_rows(&Card::m_h, 0, &Card::m_out, mrow, 1);
                            en.mtp_window(&d.back(), 1, pos + j, md.data());
                            mrow = 0;
                            const int al = tstat ? top2(0, md[0]) : -1;
                            dp.push_back(en.mprob[0]);
                            cp *= en.mprob[0];
                            if (by_rate ? !drate.take(en.mprob[0]) : cum_p > 0.f ? cp < cum_p : en.mprob[0] < min_p) {
                                gdepth = j, gdr = md[0], galt = al;
                                break;
                            }
                            d.push_back(md[0]);
                            alts.push_back(al);
                        }
                    }
                    toks[0] = nxt;
                    for (size_t j = 0; j < d.size(); ++j) toks[1 + j] = d[j];
                    const int T = 1 + (int) d.size();
                    auto q1 = now();
                    const bool fold = KM > 0 && en.fold_ok && T <= TS;   // the MTP layer right after the window (no catch-up after)
                    en.dyn_words(toks.data(), T);
                    en.window(toks.data(), T, pos, nx.data(), nullptr, T > 1, fold ? md.data() : nullptr);
                    seldump(T);
                    auto q2 = now();
                    int a = 0;
                    while (a < (int) d.size() && nx[a] == d[a]) ++a;
                    if (log_all) {
                        std::fprintf(dlog, "%d %d", a, (int) d.size());
                        for (float x : dp) std::fprintf(dlog, " %.4f", x);
                        std::fprintf(dlog, "\n");
                        a = 0;
                    }
                    if (tstat && c01 >= 0) {   // depth 0's token is always known (row 0); a deeper one where every draft before it held
                        tsee(d.empty() ? 1 : 0, 0, c01, c02, nx[0]);
                        for (int j = 1; j < (int) d.size() && j <= a; ++j) tsee(0, j, d[j], alts[j], nx[j]);
                        if (gdepth > 0 && a == gdepth) tsee(1, gdepth, gdr, galt, nx[gdepth]);
                    }
                    en.commit(a, T, pos + a + 1);
                    en.sync();
                    auto q3 = now();
                    ph[0] += sec(q0, q1), ph[1] += sec(q1, q2), ph[2] += sec(q2, q3);
                    ++windows;
                    drafted += (int) d.size();
                    accepted += a;
                    if (dlog && !log_all) {
                        std::fprintf(dlog, "%d %d", a, (int) d.size());
                        for (float x : dp) std::fprintf(dlog, " %.3f", x);
                        std::fprintf(dlog, "\n");
                    }
                    for (int j = 0; j < a; ++j) out.push_back(d[j]), ctx.push_back(d[j]);
                    nxt = nx[a];
                    if (fold) {   // row a's draft and the MTP residual of row a, made in the window's fold
                        drafts.assign(1, md[a]);
                        dprob = en.mprob[a];
                        mrow = a;
                        if (tstat) alt0 = top2(a, md[a]);
                    } else if (KM > 0) {   // the MTP layer catches up: (token at pos + 1 + j, h of pos + j), the new token last; its last draft is next
                        for (int j = 0; j < a; ++j) mt[j] = d[j];
                        mt[a] = nxt;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, a + 1);
                        en.mtp_window(mt.data(), a + 1, pos + 1, md.data());
                        drafts.assign(1, md[a]);
                        dprob = en.mprob[a];
                        mrow = a;
                        if (tstat) alt0 = top2(a, md[a]);
                    }
                    ph[3] += sec(q3, now());
                    if (by_rate) drate.done(T, a, 1e3 * sec(q1, now()), 1e3 * sec(q0, now()), fold);
                    out.push_back(nxt);
                    ctx.push_back(nxt);
                    pos += a + 1;
                }
                if (dlog) std::fclose(dlog);
                out.resize(greedy);
                std::fprintf(stderr, "q4e: rounds %d: chain %.1f ms, windows %.1f ms, commits %.1f ms, catch-ups %.1f ms (a round)\n", windows,
                             1e3 * ph[0] / windows, 1e3 * ph[1] / windows, 1e3 * ph[2] / windows, 1e3 * ph[3] / windows);
                if (tstat) {
                    std::fprintf(stderr, "q4e: treestat: rounds %d, drafted %d, accepted %d, top 1 not the engine's draft %d\n", windows, drafted,
                                 accepted, ts_mis);
                    for (int g = 0; g < 2; ++g)
                        for (int j = 0; j < TMAX; ++j)
                            if (ts_n[g][j])
                                std::fprintf(stderr, "q4e: treestat %s depth %d: %ld known, draft right %ld, runner-up right %ld\n",
                                             g ? "gated" : "used ", j, ts_n[g][j], ts_t1[g][j], ts_t2[g][j]);
                }
            } else {
                for (int s = 0; s < greedy; ++s) {
                    out.push_back(nxt);
                    if (W > 0 && (en.use_graph || g_prof.on)) {   // a window of one token: the same sums as in any window
                        int nx;
                        en.window(&nxt, 1, pos++, &nx, nullptr);
                        seldump(1);
                        nxt = nx;
                    } else {
                        nxt = en.step(nxt, pos++, nullptr);
                    }
                }
            }
            const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
            if (K > 0 || KM > 0)
                std::fprintf(stderr, "q4e: drafts: %d windows, %d drafted, %d accepted (%.2f tokens a window); windows %.2f ms, MTP windows %.2f ms\n",
                             windows, drafted, accepted, windows ? (double) (accepted + windows) / windows : 0.0, en.n_win ? 1e3 * en.t_win / en.n_win : 0.0,
                             en.n_mtp ? 1e3 * en.t_mtp / en.n_mtp : 0.0);
            en.t_win = en.t_mtp = 0;
            en.n_win = en.n_mtp = 0;
            if (greedy) {
                FILE* f = std::fopen((dn + ".tok").c_str(), "w");
                for (int t : out) std::fprintf(f, "%d\n", t);
                std::fclose(f);
            }
            std::fprintf(stderr, "q4e: prompt %zu: %zu tokens in %.2f s, %d greedy in %.2f s (%.1f tok/s)\n", n, P[n].size(), tp, greedy, tg,
                         greedy ? greedy / tg : 0.0);
            if (swf) {
                std::vector<int>& ref = sw_ref[n - sw_first];
                const bool first = ref.empty();
                if (out.size() > ref.size() && std::equal(ref.begin(), ref.end(), out.begin())) ref = out;
                size_t same = 0;
                while (same < std::min(ref.size(), out.size()) && ref[same] == out[same]) ++same;
                const bool ok = same == std::min(ref.size(), out.size());
                std::fprintf(stderr, "sweep\t%s\tP\t%zu\t%.2f\t%d\t%d\t%d\t%d\t%s%s\n", sw_name.c_str(), n - sw_first, greedy / tg, greedy, windows, drafted, accepted,
                             first ? "first" : ok ? "same" : "DIFFERENT from token ", first || ok ? "" : std::to_string(same).c_str());
                if (n + 1 == P.size()) std::fprintf(stderr, "sweep\t%s\tEND\n", sw_name.c_str());
                std::fflush(stderr);
            }
            prof_print();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4e: %s\n", e.what());
        return 1;
    }
    return 0;
}
