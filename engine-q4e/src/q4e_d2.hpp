// q4e_d2.hpp (21 Dec 2026): the DFlash 2 drafter for Qwen4-35B-A3B beside the MTP layer (Q4E_DFLASH2=<its Q8_0 gguf>): a block pass
// drafts up to 7 tokens at once from the model's own mixed layer inputs. Every draft is checked by the model as an MTP draft is, so
// the replies do not change. After Keoian's port for the split engine (engine/src/dflash2.cu, PR #28; the model's description is
// there), itself after llama.cpp's dflash graphs and engine-inkling2's drafter. Here:
//  - the FFN's 6,144 hidden units are split between the cards (each a half of gate | up and of down's columns, one exchange of
//    partial sums a layer), the rest is on both: ~190 MB a card instead of ~280, and less to multiply;
//  - a window only copies its mixed rows (5 small copies in the graph); the drafter reads them (fc, the rings' k | v) when a block is
//    about to run or when D2PEND of them wait;
//  - the rings know their tokens: a block uses the longest tail that is the conversation's own, so moved, parked and rewound
//    conversations need no bookkeeping.
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gguf_min.hpp"

namespace q4e {

constexpr int D2N = 2048, D2T = 16;   // the model's width, the engine's largest window (q4e.cu checks both)
constexpr int D2L = 5, D2HD = 128, D2H = 16, D2KVH = 2, D2QPK = D2H / D2KVH, D2Q = D2H * D2HD, D2KVD = D2KVH * D2HD, D2FF = 6144, D2FH = D2FF / 2;
constexpr int D2TAPS = 5, D2G = 16, D2NG = D2N / D2G, D2DYN = 4 * D2NG, D2K = 16, D2RANK = 256, D2BLK = 8;
constexpr int D2WIN = 2048, D2RING = 2560, D2KC = 32, D2NP = (D2WIN + D2BLK + D2KC - 1) / D2KC, D2TS = 32, D2QKV = D2Q + 2 * D2KVD;
constexpr int D2PEND = 48, D2CH = 256;   // window rows waiting for the rings; prompt rows a step
constexpr int D2DR = D2BLK - 1;          // drafts a block

struct D2Mat {   // Q8_0 rows: values and f16 scales apart (Mat.q8 / Mat.q8d's layout)
    int8_t* q = nullptr;
    uint16_t* d = nullptr;
    int rows = 0, cols = 0;
};
struct D2Card {
    int dev = 0, c = 0;
    cudaStream_t st{};
    D2Mat fck[D2TAPS], kv_all, qkv[D2L], wo[D2L], gu[D2L], down[D2L], aproj[D2L], mproj[D2L], selh;
    float *hnorm = nullptr, *onorm = nullptr, *anorm[D2L] = {}, *fnorm[D2L] = {}, *qn[D2L] = {}, *kn_all = nullptr, *abase[D2L] = {}, *mbase[D2L] = {};
    uint16_t *kc = nullptr, *vc = nullptr;                              // the rings [D2L][D2RING][D2KVD] f16
    float *taps = nullptr, *pend = nullptr;                             // [D2TAPS][D2T][N] a window's rows, [D2TAPS][D2PEND][N] the kept ones
    float *pcx = nullptr;                                               // [D2WIN][N] a prompt's last rows' fc sums
    float *cx = nullptr, *xin = nullptr, *kvb = nullptr;                // [D2PEND][N], [D2CH][N], [D2CH][5 x 512]
    float *emb = nullptr, *x = nullptr, *xn = nullptr, *cv = nullptr, *dyn = nullptr, *qkvb = nullptr, *ao = nullptr, *o = nullptr, *op = nullptr,
          *gub = nullptr, *h = nullptr, *part = nullptr, *hid = nullptr, *gout = nullptr, *tv1 = nullptr, *tv = nullptr;
    int *ti1 = nullptr, *ti = nullptr, *ctl = nullptr;                  // ctl: {P, the oldest position the rings hold}
    float *xs = nullptr, *rs = nullptr;                                 // the exchange: where this card writes, where it reads [2][D2BLK][N]
    unsigned *xf = nullptr, *rf = nullptr, *cnt = nullptr;
};

class D2Drafter {
public:
    D2Drafter(const std::string& gguf, const int dev[2], const cudaStream_t st[2], bool p2p, int vocab);
    int tap_of(int il) const { return il >= 0 && il < (int) tapk_.size() ? tapk_[(size_t) il] : -1; }
    int mask_token() const { return mask_; }
    D2Card& card(int c) { return k_[c]; }
    // in a window's graph, after layer il's token mixer: its T mixed rows
    void enqueue_tap(int c, int k, const float* mixed, int T, cudaStream_t st);
    // the window's rows row0 .. row0 + n - 1 are the conversation's now: its last n tokens (hist: all of them)
    void keep(int row0, int n, const std::vector<int>& hist);
    // a chunked read's last positions [from, hist's end) stand in pcx on both cards
    void prompt(int from, const std::vector<int>& hist);
    int ctx(const std::vector<int>& hist);   // how many of hist's last tokens the rings hold
    // a block for the token after hist (h_emb()[0 .. N): its embedding row; [N .. 2 N): the mask token's, once): queue(c) on both
    // cards = the inputs; the caller launches the block's graph (enqueue_body, the head over hidden(), enqueue_tail) and fetch()es
    float* h_emb() { return h_emb_; }
    void flush();                          // the waiting rows into the rings
    void inputs(int P);
    void enqueue_body(int c, cudaStream_t st);
    void enqueue_layers(int c, cudaStream_t st, int layers);   // (d2_bench's checks)
    const float* hidden(int c) const { return k_[c].hid; }   // [D2DR][N]
    void enqueue_tail(int c, cudaStream_t st, const float* logits, int nv);
    void results(int c);                   // the copies to the host (then the caller waits for both streams)
    // draft e's candidates given the token before it, (score, token) best first; ids[c]: card c's draft vocabulary
    void row(int e, int prev, const std::vector<int>* const ids[2], std::vector<std::pair<float, int>>& out) const;
    int lo() const { return lo_; }
    int hi() const { return hi_; }
    size_t bytes = 0;                      // a card's memory

private:
    void ingest(int c, const float* cx, int n, int pos0);
    void sel_row(const GTensor& t, int id, float* out) const;
    GgufMin g_;
    D2Card k_[2];
    std::vector<int> tapk_, rt_;           // layer -> tap; the rings' tokens by position % D2RING
    int mask_ = 0, lo_ = 0, hi_ = 0, npend_ = 0;   // the rings and the waiting rows hold positions [lo, hi), the last npend_ waiting
    float eps_ = 1e-6f, base_ = 1e7f;
    float *h_emb_ = nullptr, *h_tv_ = nullptr, *h_gate_ = nullptr;
    int *h_ti_ = nullptr, *h_ctl_ = nullptr;
};

}  // namespace q4e
