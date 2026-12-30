// q4e_leap.hpp (28 Dec 2026, 404 Engine): q4e_leap.cuh's launches for q4e.cu. A translation unit of its own (q4e_leap.cu), so a change to these kernels does not compile the engine
// again. f16 arrays come as void*. Each returns false when it has no kernel for the window (nothing is launched then).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace q4e {
// the joint launch's arguments (k_w_joint, q4e_chain.cuh)
struct JointCall {
    float* res; const float* nw; float* sqp; float eps;
    const int8_t* diq; const void* did; int M; float *lip, *li;
    const int8_t* upq; const void* upd; float* mixed;
    const float* part; float* xout; unsigned* xin; int c; unsigned* jb;
    bool sent;   // part is in xout already (xout null: no exchange at all, part and xin are zeros; q4e_mix5.cuh only)
    unsigned *flip, *frsm;   // q4e_flow.cuh's own buffers (null: the launch with meetings)
    unsigned* mix5;          // q4e_mix5.cuh's own words, MIX5_WORDS of them, as mix5_reset leaves them (null: not that launch)
};
constexpr int MIX5_T = 5;                                                               // its largest window
constexpr size_t MIX5_WORDS = (size_t) MIX5_T * (260 * 128 + 2 * 48 * 128 + 8192) + 64 + 64;   // the parts, both halves of its words, the new residual; the new inject, the launch counters
void mix5_reset(unsigned* words);
struct DenseNext { const int8_t* q; const void* d; float* Y; int ldy, M; };
struct RouteNext { const uint16_t* W; const int8_t* q; const void* d; float* gate; int gstride; unsigned* lg; int* sel; float *wsel, *hsh; };
bool leap_dense(int T, const JointCall& j, const DenseNext& n, cudaStream_t st);
bool leap_route(int T, const JointCall& j, const RouteNext& n, cudaStream_t st);
bool leap_mix(int T, const JointCall& j, cudaStream_t st);   // nothing behind the mixer (q4e_mix5.cuh only)
// the draft layer's input matrix (q4e_eh.cuh: 2048 x 4096, both cards all of it) times x [4 T][4096], rows [4 t + stream]: y [4 T][2048]; windows of up to 8, 5 and more in two launches
bool leap_eh(int T, const int8_t* q, const void* d, const float* x, float* y, cudaStream_t st);
// the recurrence with the log (k_w_gdn_s) and its output matrix (2048 x 2048); xout: the rows also into the other card's slot (null: not)
struct GdnCall {
    const float *qkvz, *cw; float *cst, *csnap, *S; const float *dt_bias, *ssm_a, *nw; float* o; float eps; float* snap; const int* psnap; unsigned long long* xw; unsigned* xn;
    const int8_t* q; const void* d; float* Y; int ldy; float* xout; unsigned* gb;
    float* ox; unsigned* gf;   // without a meeting: o's two buffers, all XNONE at first, and the blocks' launch counters (null: o and gb with a meeting)
    float* oc; unsigned* gr;   // k_w_rec (q4e_rec.cuh; windows of 2 to 5): its o's words (leap_rec_words(), all XNONE at first) and counters: the state goes from S to snap, the log lies behind S. Null: not
};
bool leap_gdn_out(int T, const GdnCall& g, cudaStream_t st);
size_t leap_rec_words();
// the attention's parts added up (k_w_attn3c) and its output matrix (2048 x 2048); ax, gf: GdnCall's ox and gf; xout as there
struct AttCall {
    const float* part; const int *ppos, *pl, *pln; const float* qkv; float* ax; const int8_t* q; const void* d; float* Y; int ldy; float* xout; unsigned* gf;
};
bool leap_att_out(int T, const AttCall& a, cudaStream_t st);
// the experts' gate | up and down in one launch (windows of 1 .. 8), the types as q4e.cu has them (T_Q4_K, T_Q5_K, T_Q6_KX); sms: the card's
struct MoeCall {
    int gu_type, d_type; const uint8_t *G, *U, *Dw; const int* sel; const float *wsel, *x; float *h, *y; const int8_t* shq; const void* shd; const float *shh, *gs; int gstride;
    unsigned *cnt, *mb;
    float* hx; unsigned* mf;   // without a meeting: h's two buffers, all XNONE at first, and the blocks' launch counters (null: h and mb with a meeting)
    bool merge;                // an expert that several tokens have picked is read once (k_moe_m; windows of 2 to 8 tokens; needs hx)
    float* hz; unsigned* mz;   // q4e_moe_z.cuh's own words (its h as hx; 64 words, 0 at first; null: not that launch)
};
bool leap_moe(int T, const MoeCall& m, int sms, cudaStream_t st);
}  // namespace q4e
