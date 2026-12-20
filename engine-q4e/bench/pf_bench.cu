// pf_bench.cu (4 Dec 2026): q4e's prompt-reading path (src/q4e_pf.cuh, src/q4e_pf_read.cuh) against q4e's window kernels, and
// as q4e reads a prompt (all but the last token in chunks, the last in a window).
//
//   pf_bench bench --model FIRST.gguf [--layer IL] [--chunk T] [--reps R] [--tokens P.json]
//       card 0 only: GDN layer IL (default 0) and the next attention layer; every piece of the chunk path is fed the window path's
//       inputs and compared with its outputs (relative rms and max error), then timed over R repetitions at chunk size T
//   pf_bench kl --model FIRST.gguf --prompts P.json --dump PREFIX [--chunk T] [--ref]
//       both cards, the whole model: every prompt read as q4e reads it with chunks of T, the last token's logits to PREFIX.<n>
//       (as q4e --dump); --ref also reads it with q4e's windows only and prints KL(windows || chunks), the two argmaxes and
//       whether 16 greedy tokens after it agree
//   pf_bench read --model FIRST.gguf --prompts P.json [--len L] [--chunk T] [--mtp] [--greedy G] [--win]
//       both cards: the first prompt's first L tokens read as q4e reads it, timed (and by piece on card 0); then G greedy tokens
//       through the windows, timed; --mtp: the MTP layer's cache too; --win: the windows' read of the same prompt for comparison
//   pf_bench min --model FIRST.gguf --prompts P.json
//       prompts of 8 .. 512 tokens (the first prompt's start): ms to read them with the windows and with chunks (Q4E_PF_MIN)
//   pf_bench qsa [--chunk T]
//       card 0, no model: QSA's block scores of T tokens at position 30,000 (random q, pooled keys) by k_pf_idx_score against the
//       window's k_idx_score (bits), k_idx_sel's picks from both, and both timed
//
// Q4E_PF_CFG=0|1|2 picks the dense products' tile (0: 256 threads, 128 rows x 64 tokens, 8 x 4 a lane; 1: 128 threads, 128 x 64,
// 8 x 8; 2: 128 threads, 64 x 64, 8 x 4), Q4E_PF_FOLD=0|1|2 the f16 sums' fold (q4e_pf.cuh), Q4E_PF_HSCALE the experts' h scale,
// Q4E_PF_QG the QSA attention's blocks a token.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -o pf_bench bench/pf_bench.cu src/gguf_min.cpp src/q4e_serve.cpp
#define main q4e_window_main
#include "../src/q4e.cu"
#undef main

namespace q4e {
namespace pf {

// a copy ordered after everything queued on the card (the streams are non-blocking: a plain cudaMemcpy would not wait for them)
cudaError_t scopy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaMemcpy(dst, src, n, kind);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return e;
}
// Bufs::set_chunk from staging set 0, the card idle before and after
void setc(Bufs& b, int T, int pos0) {
    CK(cudaStreamSynchronize(b.st));
    b.set_chunk(T, pos0, 0);
    CK(cudaStreamSynchronize(b.st));
}

// ---------------------------------------------------------------- helpers for the comparisons
struct Err {
    double rel = 0, mx = 0, ref = 0;
};
Err compare(const float* a_dev, const float* r_dev, size_t n, int lda = 0, int ldr = 0, int rows = 1, int cols = 0) {
    if (!cols) cols = (int) n, lda = ldr = (int) n;
    std::vector<float> a((size_t) (rows - 1) * lda + cols), r((size_t) (rows - 1) * ldr + cols);
    CK(scopy(a.data(), a_dev, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(scopy(r.data(), r_dev, r.size() * 4, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0, mx = 0, mr = 0;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            const double x = a[(size_t) i * lda + j], y = r[(size_t) i * ldr + j];
            se += (x - y) * (x - y);
            sr += y * y;
            mx = std::max(mx, std::fabs(x - y));
            mr = std::max(mr, std::fabs(y));
        }
    return {std::sqrt(se / std::max(sr, 1e-30)), mx, mr};
}
__global__ void k_h2f(const __half* __restrict__ a, float* __restrict__ b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = __half2float(a[i]);
}
__global__ void k_f2h(const float* __restrict__ a, __half* __restrict__ b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = __float2half_rn(a[i]);
}
void h2f(const __half* a, float* b, size_t n, cudaStream_t st) { k_h2f<<<256, 256, 0, st>>>(a, b, n); }
void f2h(const float* a, __half* b, size_t n, cudaStream_t st) { k_f2h<<<256, 256, 0, st>>>(a, b, n); }
float amax_dev(const float* a, size_t n) {
    std::vector<float> v(n);
    CK(scopy(v.data(), a, n * 4, cudaMemcpyDeviceToHost));
    float m = 0.f;
    for (float x : v) m = std::max(m, std::fabs(x));
    return m;
}
void say(const char* what, const Err& e) { std::printf("  %-26s rel %.2e  max %.2e  (|ref| max %.3g)\n", what, e.rel, e.mx, e.ref); }

struct Timer {
    cudaEvent_t a, b;
    cudaStream_t st;
    explicit Timer(cudaStream_t s) : st(s) {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
    }
    template <class F>
    double ms(int reps, F&& f) {   // ms a repetition
        f();
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float m;
        CK(cudaEventElapsedTime(&m, a, b));
        return m / reps;
    }
};

std::vector<int> first_tokens(const std::string& path, int n) {
    const auto P = read_prompts(path);
    std::vector<int> t;
    while ((int) t.size() < n)
        for (const auto& p : P)
            for (int x : p)
                if ((int) t.size() < n) t.push_back(x);
    return t;
}

// ---------------------------------------------------------------- bench: card 0, one GDN layer and one attention layer
// one layer of card 0 as load_card (q4e.cu at qwen4-lasten 48e8b42) loads it
void load_one(const GgufMin& g, Layer& L, int il) {
    const int c = 0;
    std::vector<int> vh, kh;
    for (int j = 0; j < 8; ++j) vh.push_back(8 * c + j);
    for (int j = 0; j < 8; ++j) vh.push_back(16 + 8 * c + j);
    for (int j = 0; j < 8; ++j) kh.push_back(8 * c + j);
    L.attn = (il + 1) % 4 == 0;
    L.hca_norm = upload_f(f32_of(g.t(blk(il, "hc_attn_norm.weight"))));
    L.hcf_norm = upload_f(f32_of(g.t(blk(il, "hc_ffn_norm.weight"))));
    L.hca_di = mat_all(g.t(blk(il, "hc_attn_down_inject.weight")));
    L.hca_up = mat_all(g.t(blk(il, "hc_attn_up.weight")));
    L.hcf_di = mat_all(g.t(blk(il, "hc_ffn_down_inject.weight")));
    L.hcf_up = mat_all(g.t(blk(il, "hc_ffn_up.weight")));
    if (!L.attn) {
        const GTensor& w = g.t(blk(il, "attn_qkv_gate.weight"));
        std::vector<std::pair<int, int>> r;
        for (int h : kh) r.push_back({h * HS, HS});
        for (int h : kh) r.push_back({NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + NVH * HS + h * HS, HS});
        const GTensor& ba = g.t(blk(il, "ssm_beta_alpha.weight"));
        std::vector<std::pair<int, int>> rb;
        for (int h : vh) rb.push_back({h, 1});
        for (int h : vh) rb.push_back({NVH + h, 1});
        std::vector<uint8_t> both = take_rows(w, r), bab = take_rows(ba, rb);
        both.insert(both.end(), bab.begin(), bab.end());
        L.qkvzba = mat(w, both, N);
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
        const GTensor& so = g.t(blk(il, "ssm_out.weight"));
        std::vector<std::pair<int, int>> cr;
        for (int h : vh) cr.push_back({h * HS, HS});
        L.ssm_out = mat(so, take_cols(so, cr), 16 * HS);
        L.conv_st = dalloc((size_t) 3 * 4096);
        L.S = dalloc((size_t) 16 * HS * HS);
    } else {
        const GTensor& wq = g.t(blk(il, "attn_q.weight"));
        const GTensor& wk = g.t(blk(il, "attn_k.weight"));
        const GTensor& wv = g.t(blk(il, "attn_v.weight"));
        std::vector<uint8_t> qkv = take_rows(wq, {{c * 8 * 2 * HD, 8 * 2 * HD}}), kb = take_rows(wk, {{c * HD, HD}}), vb = take_rows(wv, {{c * HD, HD}});
        qkv.insert(qkv.end(), kb.begin(), kb.end());
        qkv.insert(qkv.end(), vb.begin(), vb.end());
        L.wqkv = mat(wq, qkv, N);
        const GTensor& wo = g.t(blk(il, "attn_output.weight"));
        L.wo = mat(wo, take_cols(wo, {{c * 8 * HD, 8 * HD}}), 8 * HD);
        L.q_norm = upload_f(f32_of(g.t(blk(il, "attn_q_norm.weight"))));
        L.k_norm = upload_f(f32_of(g.t(blk(il, "attn_k_norm.weight"))));
        L.Kc = halloc((size_t) MAXPOS * HD);
        L.Vc = halloc((size_t) MAXPOS * HD);
    }
    const GTensor& r = g.t(blk(il, "ffn_gate_inp.weight"));
    const GTensor& sgi = g.t(blk(il, "ffn_gate_inp_shexp.weight"));
    std::vector<uint8_t> rr = take_rows(r, {{0, NEXP}}), sr = take_rows(sgi, {{0, 1}});
    rr.insert(rr.end(), sr.begin(), sr.end());
    L.router = mat(r, rr, N);
    const GTensor& sg = g.t(blk(il, "ffn_gate_shexp.weight"));
    const GTensor& su = g.t(blk(il, "ffn_up_shexp.weight"));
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
    L.gu_type = (int) ge.type;
    L.gu_rb = ge.row_bytes();
    L.gu_eb = L.gu_rb * FFH;
    L.d_type = (int) de.type;
    L.d_rb = L.d_type == T_Q6_K ? Q6K_SB : row_bytes(L.d_type, FFH);
    L.d_eb = L.d_rb * N;
    std::vector<uint8_t> gb, ub, db;
    for (int e = 0; e < NEXP; ++e) {
        auto a = take_rows(ge, {{c * FFH, FFH}}, e);
        gb.insert(gb.end(), a.begin(), a.end());
        auto b2 = take_rows(ue, {{c * FFH, FFH}}, e);
        ub.insert(ub.end(), b2.begin(), b2.end());
        auto d = take_cols(de, {{c * FFH, FFH}}, e);
        db.insert(db.end(), d.begin(), d.end());
    }
    L.gate_e = upload(gb.data(), gb.size());
    L.up_e = upload(ub.data(), ub.size());
    if (L.d_type == T_Q6_K) db = pad_q6k(db);
    L.down_e = upload(db.data(), db.size());
}

int bench(const std::string& model, int il, int T, int reps, const std::string& tokpath) {
    GgufMin g(model);
    Card k;
    k.c = 0;
    k.dev = 0;
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking));
    const int ia = (il / 4) * 4 + 3;
    Layer Lg, La;
    load_one(g, Lg, il);
    load_one(g, La, ia);
    if (Lg.attn) throw std::runtime_error("bench: layer " + std::to_string(il) + " is attention; give a GDN layer");
    std::printf("q4e-pf bench: GDN layer %d (experts %d / %d), attention layer %d, chunk %d, cfg %d, fold %d\n", il, Lg.gu_type, Lg.d_type, ia, T, g_cfg,
                g_fold);
    Bufs b;
    b.alloc(T, k.st, false);
    setc(b, T, 0);
    // the chunk's embeddings (a real text's tokens)
    const std::vector<int> toks = first_tokens(tokpath, T);
    const GTensor& te = g.t("token_embd.weight");
    {
        std::vector<float> e((size_t) T * N);
        for (int t = 0; t < T; ++t) iq4nl_row(te.data + (size_t) toks[t] * te.row_bytes(), N, e.data() + (size_t) t * N);
        CK(scopy(b.emb, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
    }
    k_w_init<<<dim3(D / 256, T), 256, 0, k.st>>>(b.emb, b.res, b.sqp, b.dT);
    // the window path's buffers: whole-chunk arrays, filled 16 tokens at a time
    const int NW = cdiv(T, TMAX);
    int* dTw = dmal<int>(NW);
    int* dPw = dmal<int>(NW);
    int* dzero = dmal<int>(1);
    {
        std::vector<int> v(NW), p(NW);
        for (int w = 0; w < NW; ++w) v[w] = std::min(TMAX, T - w * TMAX), p[w] = w * TMAX;
        CK(scopy(dTw, v.data(), NW * 4, cudaMemcpyHostToDevice));
        CK(scopy(dPw, p.data(), NW * 4, cudaMemcpyHostToDevice));
    }
    const size_t TT = (size_t) NW * TMAX;
    float *r_xn = dmal<float>(TMAX * D), *r_rs = dmal<float>(TT * HC), *r_lip = dmal<float>(HC * TMAX * (LR + HC)), *r_li = dmal<float>(TT * (LR + HC));
    float *r_mixed = dmal<float>(TT * N), *r_qkvz = dmal<float>(TT * 6176), *r_cy = dmal<float>(TT * 4096), *r_go = dmal<float>(TT * 2048);
    float *r_part = dmal<float>(TT * N), *r_qkv = dmal<float>(TT * 4608), *r_att = dmal<float>(TT * 2048), *r_sc = dmal<float>((size_t) TMAX * 8 * MAXPOS);
    float *r_rlog = dmal<float>(TT * (NEXP + 1)), *r_wsel = dmal<float>(TT * 8), *r_h = dmal<float>(TT * 8 * FFH), *r_shgu = dmal<float>(TT * 2 * FFH),
          *r_shh = dmal<float>(TT * FFH), *r_mpart = dmal<float>(TT * N);
    int* r_sel = dmal<int>(TT * 8);
    float *r_S = dmal<float>((size_t) 16 * HS * HS), *r_cst = dmal<float>(3 * 4096);
    __half *r_K = dmal<__half>((size_t) MAXPOS * HD), *r_V = dmal<__half>((size_t) MAXPOS * HD);
    float* tmp = dmal<float>(TT * 8 * N);
    auto rq8 = [&](const Mat& m, const float* X, int ldx, float* Y, int ldy, int w, float scale = 1.f, int acc = 0, const float* gs = nullptr, int gstride = 0) {
        const float* Xw = X + (size_t) w * TMAX * ldx;
        float* Yw = Y + (size_t) w * TMAX * ldy;
        const float* gw = gs ? gs + (size_t) w * TMAX * gstride : nullptr;
        if (m.ncols % 512 == 0) {
            if (m.nrows >= 2048) k_bq8<4, 16><<<(m.nrows + 31) / 32, 256, 0, k.st>>>(m.q8, m.q8d, m.ncols, Xw, ldx, Yw, ldy, m.nrows, dTw + w, scale, acc, gw, gstride);
            else k_bq8<2, 16><<<(m.nrows + 15) / 16, 256, 0, k.st>>>(m.q8, m.q8d, m.ncols, Xw, ldx, Yw, ldy, m.nrows, dTw + w, scale, acc, gw, gstride);
        } else {
            k_bq8<1, 8><<<(m.nrows + 7) / 8, 256, 0, k.st>>>(m.q8, m.q8d, m.ncols, Xw, ldx, Yw, ldy, m.nrows, dTw + w, scale, acc, gw, gstride);
        }
    };
    auto ref_hc = [&](const float* norm, const Mat& di, const Mat& up) {
        for (int w = 0; w < NW; ++w) {
            const float* rw = b.res + (size_t) w * TMAX * D;
            k_w_xn<<<dim3(D / 256, TMAX), 256, 0, k.st>>>(rw, norm, b.sqp + (size_t) w * TMAX * 32, r_xn, r_rs + w * TMAX * HC, EPS, dTw + w);
            k_bq8<1, 16><<<dim3((di.nrows + 7) / 8, HC), 256, 0, k.st>>>(di.q8, di.q8d, N, r_xn, D, r_lip, LR + HC, di.nrows, dTw + w, 1.f / HC, 0, nullptr, 0, D,
                                                                          (size_t) TMAX * (LR + HC));
            k_w_lisum<<<8, 256, 0, k.st>>>(r_lip, r_li + (size_t) w * TMAX * (LR + HC), di.nrows, dTw + w);
            k_w_hc2c<<<N / 32, 256, 0, k.st>>>(rw, norm, r_rs + w * TMAX * HC, r_li + (size_t) w * TMAX * (LR + HC), up.q8, up.q8d,
                                               r_mixed + (size_t) w * TMAX * N, dTw + w);
        }
    };
    Timer tm(k.st);
    std::printf("\n[correctness: the chunk path fed the window path's inputs]\n");
    // 1. the HC mixer
    ref_hc(Lg.hca_norm, Lg.hca_di, Lg.hca_up);
    Chunk::hc(b, Lg.hca_norm, Lg.hca_di, Lg.hca_up, T);
    say("hc mixed", compare(b.mixed, r_mixed, 0, N, N, T, N));
    say("hc inject (f32)", compare(b.li + LR, r_li + LR, 0, LR + HC, LR + HC, T, HC));
    say("hc lo logits", compare(b.li, r_li, 0, LR + HC, LR + HC, T, LR));
    // 2. qkvzba from the window's mixed
    f2h(r_mixed, b.mixed_h, (size_t) T * N, k.st);
    CK(cudaMemcpyAsync(b.mixed, r_mixed, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, k.st));
    for (int w = 0; w < NW; ++w) rq8(Lg.qkvzba, r_mixed, N, r_qkvz, 6176, w);
    for (int cfg = 0; cfg < 3; ++cfg) {
        dense8(Lg.qkvzba, 6176, N, 1, b.mixed_h, N, T, b.qkvz, 6176, 0, 1.f, 0, nullptr, 0, k.st, cfg);
        char nm[64];
        std::snprintf(nm, sizeof nm, "qkvzba (cfg %d)", cfg);
        say(nm, compare(b.qkvz, r_qkvz, 0, 6176, 6176, T, 6176));
    }
    // 3. GDN from the window's qkvz: conv, recurrence, norm (fresh states on both paths)
    CK(cudaMemsetAsync(Lg.S, 0, (size_t) 16 * HS * HS * 4, k.st));
    CK(cudaMemsetAsync(Lg.conv_st, 0, 3 * 4096 * 4, k.st));
    CK(cudaMemsetAsync(r_S, 0, (size_t) 16 * HS * HS * 4, k.st));
    CK(cudaMemsetAsync(r_cst, 0, 3 * 4096 * 4, k.st));
    for (int w = 0; w < NW; ++w) {
        k_w_gdn_conv<<<32, 128, 0, k.st>>>(r_qkvz + (size_t) w * TMAX * 6176, 6176, Lg.conv_w, r_cst, r_cy + (size_t) w * TMAX * 4096, EPS, dTw + w, nullptr, dzero);
        k_w_gdn_core<<<16, 128, 0, k.st>>>(r_S, r_S, r_cy + (size_t) w * TMAX * 4096, r_qkvz + (size_t) w * TMAX * 6176, 6176, Lg.dt_bias, Lg.ssm_a, Lg.ssm_norm,
                                           r_go + (size_t) w * TMAX * 2048, 16, EPS, dTw + w, nullptr, dzero);
    }
    CK(cudaMemcpyAsync(b.qkvz, r_qkvz, (size_t) T * 6176 * 4, cudaMemcpyDeviceToDevice, k.st));
    k_pf_gdn_conv<<<dim3(32, T), 128, 0, k.st>>>(b.qkvz, 6176, Lg.conv_w, Lg.conv_st, b.cy, EPS);
    k_pf_gdn_conv_state<<<16, 256, 0, k.st>>>(b.qkvz, 6176, Lg.conv_st, T);
    say("gdn conv", compare(b.cy, r_cy, (size_t) T * 4096));
    say("gdn conv state", compare(Lg.conv_st, r_cst, 3 * 4096));
    k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, k.st>>>(b.qkvz, 6176, Lg.dt_bias, Lg.ssm_a, b.gb, T);
    for (int variant = 0; variant < 2; ++variant) {   // a warp a quarter of a head, then 4 lanes a column
        CK(cudaMemsetAsync(Lg.S, 0, (size_t) 16 * HS * HS * 4, k.st));
        if (variant) k_pf_gdn_core4<<<64, 128, 0, k.st>>>(Lg.S, r_cy, b.gb, b.go_raw, T);
        else k_pf_gdn_core<<<64, 32, 0, k.st>>>(Lg.S, r_cy, b.gb, b.go_raw, T);
        k_pf_gdn_norm<<<dim3(16, T), 128, 0, k.st>>>(b.go_raw, b.qkvz, 6176, Lg.ssm_norm, b.go, EPS);
        h2f(b.go, tmp, (size_t) T * 2048, k.st);
        say(variant ? "gdn out (f16), core4" : "gdn out (f16), core", compare(tmp, r_go, (size_t) T * 2048));
        say(variant ? "gdn state S, core4" : "gdn state S, core", compare(Lg.S, r_S, (size_t) 16 * HS * HS));
    }
    // 4. ssm_out from the window's go
    for (int w = 0; w < NW; ++w) rq8(Lg.ssm_out, r_go, 2048, r_part, N, w);
    f2h(r_go, b.go, (size_t) T * 2048, k.st);
    dense8(Lg.ssm_out, N, 2048, 1, b.go, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, k.st);
    say("ssm_out", compare(b.part, r_part, (size_t) T * N));
    // 5. attention: two chunks (pos 0, then pos T: the second reads the first's cache)
    for (int pass = 0; pass < 2; ++pass) {
        const int pos0 = pass * T;
        for (int w = 0; w < NW; ++w) {
            rq8(La.wqkv, r_mixed, N, r_qkv, 4608, w);
            int pw = pos0 + w * TMAX;
            CK(cudaMemcpyAsync(dPw + w, &pw, 4, cudaMemcpyHostToDevice, k.st));
            CK(cudaStreamSynchronize(k.st));
            k_w_attn_prep<<<dim3(9, TMAX), 256, 0, k.st>>>(r_qkv + (size_t) w * TMAX * 4608, La.q_norm, La.k_norm, r_K, r_V, dPw + w, ROPE_BASE, EPS, dTw + w);
            k_w_attn<<<dim3(8, TMAX), 256, 0, k.st>>>(r_qkv + (size_t) w * TMAX * 4608, r_K, r_V, dPw + w, MAXPOS, 1.f / 16.f, r_sc, r_att + (size_t) w * TMAX * 2048,
                                                      dTw + w);
        }
        setc(b, T, pos0);
        dense8(La.wqkv, 4608, N, 1, b.mixed_h, N, T, b.qkv, 4608, 0, 1.f, 0, nullptr, 0, k.st);
        say(pass ? "wqkv k, v (2nd chunk)" : "wqkv k, v", compare(b.qkv + 4096, r_qkv + 4096, 0, 4608, 4608, T, 512));   // q is roped in place
        // the window's wqkv rows (r_qkv is roped in place by now): the same product again into b.qkv, then the chunk's prep
        for (int w = 0; w < NW; ++w) rq8(La.wqkv, r_mixed, N, b.qkv, 4608, w);
        k_w_attn_prep<<<dim3(9, T), 256, 0, k.st>>>(b.qkv, La.q_norm, La.k_norm, La.Kc, La.Vc, b.dpos, ROPE_BASE, EPS, b.dT);
        k_pf_attn<<<cdiv(T, 4), 256, 0, k.st>>>(b.qkv, La.Kc, La.Vc, pos0, T, 1.f / 16.f, b.att);
        h2f(b.att, tmp, (size_t) T * 2048, k.st);
        say(pass ? "attention (2nd chunk)" : "attention", compare(tmp, r_att, (size_t) T * 2048));
    }
    for (int w = 0; w < NW; ++w) rq8(La.wo, r_att, 2048, r_part, N, w);
    f2h(r_att, b.att, (size_t) T * 2048, k.st);
    dense8(La.wo, N, 2048, 1, b.att, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, k.st);
    say("wo", compare(b.part, r_part, (size_t) T * N));
    // 6. MoE from the window's mixed (the FFN mixer's input: the attention mixer's output stands in for it)
    for (int w = 0; w < NW; ++w) {
        const float* mw = r_mixed + (size_t) w * TMAX * N;
        k_bf32<1><<<(NEXP + 1 + 7) / 8, 256, 0, k.st>>>((const float*) Lg.router.d, N, mw, N, r_rlog + (size_t) w * TMAX * (NEXP + 1), NEXP + 1, NEXP + 1, dTw + w);
        k_route3<<<TMAX, 32, 0, k.st>>>(r_rlog + (size_t) w * TMAX * (NEXP + 1), NEXP + 1, r_sel + w * TMAX * 8, r_wsel + w * TMAX * 8);
        float* hw = r_h + (size_t) w * TMAX * 8 * FFH;
        float* pw = r_mpart + (size_t) w * TMAX * N;
        kq_dispatch(Lg.gu_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            k_w_moe_gu<TY><<<dim3(TMAX, blocks_for(TOPK * FFH, 2)), 256, 0, k.st>>>(Lg.gate_e, Lg.up_e, Lg.gu_rb, Lg.gu_eb, r_sel + w * TMAX * 8, mw, hw, FFH, 2,
                                                                                    dTw + w);
        });
        k_w_zero<<<dim3(N / 256, TMAX), 256, 0, k.st>>>(pw, N, dTw + w);
        kq_dispatch(Lg.d_type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            k_w_moe_down<TY><<<dim3(TMAX, blocks_for(N, 2)), 256, 0, k.st>>>(Lg.down_e, Lg.d_rb, Lg.d_eb, r_sel + w * TMAX * 8, r_wsel + w * TMAX * 8, hw, pw, 2,
                                                                             dTw + w);
        });
        rq8(Lg.sh_gu, r_mixed, N, r_shgu, 2 * FFH, w);
        k_w_swiglu<<<dim3(1, TMAX), FFH, 0, k.st>>>(r_shgu + (size_t) w * TMAX * 2 * FFH, r_shh + (size_t) w * TMAX * FFH, FFH, 2 * FFH, dTw + w);
        rq8(Lg.sh_down, r_shh, FFH, r_mpart, N, w, 1.f, 1, r_rlog + NEXP, NEXP + 1);
    }
    setc(b, T, 0);
    Chunk::route(b, Lg, T);
    say("router logits", compare(b.rlog, r_rlog, (size_t) T * (NEXP + 1)));
    {
        std::vector<int> s1((size_t) T * 8), s2((size_t) T * 8);
        CK(scopy(s1.data(), b.sel, s1.size() * 4, cudaMemcpyDeviceToHost));
        CK(scopy(s2.data(), r_sel, s2.size() * 4, cudaMemcpyDeviceToHost));
        int diff = 0;
        for (size_t i = 0; i < s1.size(); ++i) diff += s1[i] != s2[i];
        std::printf("  %-26s %d of %d picks differ\n", "router top-8", diff, T * 8);
        CK(scopy(b.sel, r_sel, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice));   // the rest from the window's picks
        CK(scopy(b.wsel, r_wsel, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice));
        CK(scopy(b.rlog, r_rlog, (size_t) T * (NEXP + 1) * 4, cudaMemcpyDeviceToDevice));
    }
    Chunk::group(b, T);
    {
        int nt;
        CK(scopy(&nt, b.ntiles, 4, cudaMemcpyDeviceToHost));
        std::vector<int> cnt(NEXP);
        CK(scopy(cnt.data(), b.cnt, NEXP * 4, cudaMemcpyDeviceToHost));
        int used = 0, mx = 0;
        for (int c : cnt) used += c > 0, mx = std::max(mx, c);
        std::printf("  %-26s %d experts used, at most %d slots, %d tiles of %d\n", "grouping", used, mx, nt, g_mbt);
    }
    Chunk::experts(b, Lg, T);
    Chunk::shared(b, Lg, T);
    k_pf_moe_sum<<<dim3(N / 256, T), 256, 0, k.st>>>(b.ye, b.ysh, b.part);
    {
        h2f(b.h, tmp, (size_t) T * 8 * FFH, k.st);   // h by slot (t * 8 + k): the window's is [t][k][r] too
        say("experts h (f16)", compare(tmp, r_h, (size_t) T * 8 * FFH));
        std::printf("  %-26s %.3g\n", "experts |h| max", amax_dev(r_h, (size_t) T * 8 * FFH));
    }
    say("moe part", compare(b.part, r_mpart, (size_t) T * N));

    // ---------------- timing
    std::printf("\n[timing, chunk %d, ms a chunk and us a token]\n", T);
    auto row = [&](const char* what, double ms) { std::printf("  %-28s %8.3f ms  %7.2f us/token\n", what, ms, 1e3 * ms / T); };
    double tot_g = 0, tot_m = 0, tot_a = 0;
    row("hc: xn", tm.ms(reps, [&] { k_pf_xn<<<dim3(D / 256, T), 256, 0, k.st>>>(b.res, Lg.hca_norm, b.sqp, b.xn, b.rs, EPS); }));
    for (int cfg = 0; cfg < 3; ++cfg) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "hc: li product cfg %d", cfg);
        row(nm, tm.ms(reps, [&] { dense8(Lg.hca_di, LR, N, HC, b.xn, D, T, b.lip, LR, (size_t) T * LR, 1.f / HC, 0, nullptr, 0, k.st, cfg); }));
    }
    row("hc: inject", tm.ms(reps, [&] { k_pf_inject<<<cdiv(T, 2), 256, 0, k.st>>>(Lg.hca_di.q8, Lg.hca_di.q8d, b.res, Lg.hca_norm, b.rs, b.li, T); }));
    {   // the up product's tiles (5 Dec): 128 x 64 (production), 64 x 64, 128 x 64 by 4-row lanes, 128 x 128, 64 x 128; the same sums
        const HcUp p{Lg.hca_up.q8, Lg.hca_up.q8d, b.lo, T, LR, b.res, b.rs, Lg.hca_norm, b.mixed, b.mixed_h};
        std::vector<float> m0((size_t) T * N), m1(m0.size());
        auto chk = [&](const char* nm, auto f) {
            f();
            CK(cudaStreamSynchronize(k.st));
            CK(cudaMemcpy(m1.data(), b.mixed, m1.size() * 4, cudaMemcpyDeviceToHost));
            if (m0[0] == 0.f && m0[1] == 0.f) m0 = m1;
            char s[96];
            std::snprintf(s, sizeof s, "hc: up + mix %s%s", nm, std::memcmp(m0.data(), m1.data(), m0.size() * 4) ? " DIFFERS" : "");
            row(s, tm.ms(reps, f));
        };
#if Q4E_F32
        chk("128x32 f32", [&] { run_gemm<HcUp, 128, 16, 8, 4>(p, dim3(D / 128, cdiv(T, 32)), k.st); });
#else
        chk("128x64", [&] { run_gemm<HcUp, 256, 16, 8, 4>(p, dim3(D / 128, cdiv(T, 64)), k.st); });
        chk("64x64", [&] { run_gemm<HcUp, 128, 8, 8, 4>(p, dim3(D / 64, cdiv(T, 64)), k.st); });
        chk("128x64 r4", [&] { run_gemm<HcUp, 256, 32, 4, 8>(p, dim3(D / 128, cdiv(T, 64)), k.st); });
        chk("128x128", [&] { run_gemm<HcUp, 256, 16, 8, 8>(p, dim3(D / 128, cdiv(T, 128)), k.st); });
        chk("64x128", [&] { run_gemm<HcUp, 128, 8, 8, 8>(p, dim3(D / 64, cdiv(T, 128)), k.st); });
#endif
    }
    const double thc = tm.ms(reps, [&] { Chunk::hc(b, Lg.hca_norm, Lg.hca_di, Lg.hca_up, T); });
    row("hc mixer (whole)", thc);
    for (int cfg = 0; cfg < 3; ++cfg) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "qkvzba 6176x2048 cfg %d", cfg);
        const double ms = tm.ms(reps, [&] { dense8(Lg.qkvzba, 6176, N, 1, b.mixed_h, N, T, b.qkvz, 6176, 0, 1.f, 0, nullptr, 0, k.st, cfg); });
        std::snprintf(nm + strlen(nm), sizeof nm - strlen(nm), " (%.0f GMAC/s)", 6176.0 * N * T / ms / 1e6);
        row(nm, ms);
    }
    const double tqkvz = tm.ms(reps, [&] { dense8(Lg.qkvzba, 6176, N, 1, b.mixed_h, N, T, b.qkvz, 6176, 0, 1.f, 0, nullptr, 0, k.st); });
    const double tconv = tm.ms(reps, [&] {
        k_pf_gdn_conv<<<dim3(32, T), 128, 0, k.st>>>(b.qkvz, 6176, Lg.conv_w, Lg.conv_st, b.cy, EPS);
        k_pf_gdn_gb<<<cdiv(T * 16, 256), 256, 0, k.st>>>(b.qkvz, 6176, Lg.dt_bias, Lg.ssm_a, b.gb, T);
    });
    row("gdn conv + gb", tconv);
    const double tcore = tm.ms(reps, [&] { k_pf_gdn_core<<<64, 32, 0, k.st>>>(Lg.S, b.cy, b.gb, b.go_raw, T); });
    row("gdn recurrence (warp a quarter)", tcore);
    const double tcore4 = tm.ms(reps, [&] { k_pf_gdn_core4<<<64, 128, 0, k.st>>>(Lg.S, b.cy, b.gb, b.go_raw, T); });
    row("gdn recurrence (4 lanes a column)", tcore4);
    const double tnorm = tm.ms(reps, [&] { k_pf_gdn_norm<<<dim3(16, T), 128, 0, k.st>>>(b.go_raw, b.qkvz, 6176, Lg.ssm_norm, b.go, EPS); });
    row("gdn norm", tnorm);
    const double tso = tm.ms(reps, [&] { dense8(Lg.ssm_out, N, 2048, 1, b.go, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, k.st); });
    row("ssm_out 2048x2048", tso);
    tot_g = thc + tqkvz + tconv + std::min(tcore, tcore4) + tnorm + tso;
    row("= GDN mixer part", tot_g);
    const double twq = tm.ms(reps, [&] { dense8(La.wqkv, 4608, N, 1, b.mixed_h, N, T, b.qkv, 4608, 0, 1.f, 0, nullptr, 0, k.st); });
    row("wqkv 4608x2048", twq);
    const double tprep = tm.ms(reps, [&] { k_w_attn_prep<<<dim3(9, T), 256, 0, k.st>>>(b.qkv, La.q_norm, La.k_norm, La.Kc, La.Vc, b.dpos, ROPE_BASE, EPS, b.dT); });
    row("attn prep", tprep);
    double tatt = 0;
    for (int pos0 : {0, T, 3 * T}) {
        if (pos0 + T > MAXPOS) break;
        char nm[64];
        std::snprintf(nm, sizeof nm, "attention at %d", pos0);
        const double ms = tm.ms(reps, [&] { k_pf_attn<<<cdiv(T, 4), 256, 0, k.st>>>(b.qkv, La.Kc, La.Vc, pos0, T, 1.f / 16.f, b.att); });
        if (pos0 == 0) tatt = ms;
        const double keys = (double) T * (pos0 + (T + 1) / 2.0);   // query-key pairs a head
        std::snprintf(nm + strlen(nm), sizeof nm - strlen(nm), " (%.0f GFMA/s)", keys * 8 * 256 * 2 / ms / 1e6);
        row(nm, ms);
    }
    const double two = tm.ms(reps, [&] { dense8(La.wo, N, 2048, 1, b.att, 2048, T, b.part, N, 0, 1.f, 0, nullptr, 0, k.st); });
    row("wo 2048x2048", two);
    tot_a = thc + twq + tprep + tatt + two;
    row("= attention mixer part (pos 0)", tot_a);
    const double trt = tm.ms(reps, [&] { Chunk::route(b, Lg, T); });
    row("router + top-8", trt);
    const double tgr = tm.ms(reps, [&] { Chunk::group(b, T); });
    row("grouping", tgr);
    CK(scopy(b.sel, r_sel, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice));
    CK(scopy(b.wsel, r_wsel, (size_t) T * 8 * 4, cudaMemcpyDeviceToDevice));
    Chunk::group(b, T);
    const double tgu = tm.ms(reps, [&] { Chunk::gu(b, Lg, T); });
    const double tdn = tm.ms(reps, [&] { Chunk::down(b, Lg, T); });
    {
        char nm[64];
        std::snprintf(nm, sizeof nm, "experts gate|up (%.0f GMAC/s)", 8.0 * 2 * FFH * N * T / tgu / 1e6);
        row(nm, tgu);
        std::snprintf(nm, sizeof nm, "experts down (%.0f GMAC/s)", 8.0 * FFH * N * T / tdn / 1e6);
        row(nm, tdn);
    }
    const double tsh = tm.ms(reps, [&] { Chunk::shared(b, Lg, T); });
    row("shared expert", tsh);
    const double tsum = tm.ms(reps, [&] { k_pf_moe_sum<<<dim3(N / 256, T), 256, 0, k.st>>>(b.ye, b.ysh, b.part); });
    row("moe sum", tsum);
    tot_m = thc + trt + tgr + tgu + tdn + tsh + tsum;
    row("= MoE part", tot_m);
    const double tcomb = tm.ms(reps, [&] { k_w_combine<<<dim3(D / 256, T), 256, 0, k.st>>>(b.res, b.full, b.li, b.sqp, b.dT); });
    row("combine", tcomb);
    const double layer_g = tot_g + tot_m + 2 * tcomb, layer_a = tot_a + tot_m + 2 * tcomb;
    std::printf("\n  GDN layer %.3f ms, attention layer (pos 0) %.3f ms a chunk on one card, without the exchanges\n", layer_g, layer_a);
    const double all = 30 * layer_g + 10 * layer_a;
    std::printf("  40 layers (30 GDN + 10 attention at pos 0): %.1f ms a chunk = %.0f tok/s on each card in parallel (no exchange, no PLE, no head)\n",
                all, 1e3 * T / all);
    return 0;
}

double kl_of(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {   // KL(p || q) over the vocabulary
    auto lsm = [](const std::vector<float>& l) {
        double m = -1e30;
        for (float x : l) m = std::max(m, (double) x);
        double s = 0;
        for (float x : l) s += std::exp((double) x - m);
        std::vector<double> o(l.size());
        for (size_t i = 0; i < l.size(); ++i) o[i] = (double) l[i] - m - std::log(s);
        return o;
    };
    const auto a = lsm(p_logits), b = lsm(q_logits);
    double kl = 0;
    for (size_t i = 0; i < a.size(); ++i) kl += std::exp(a[i]) * (a[i] - b[i]);
    return kl;
}
int argmax_of(const std::vector<float>& l) { return (int) (std::max_element(l.begin(), l.end()) - l.begin()); }

// q4e's read of a prompt with chunks (all but the last token, Engine::pf) and the last token in a window: its logits, its next
void read_prompt(Engine& en, const std::vector<int>& p, std::vector<float>* lg, int* next) {
    en.reset();
    const int n = (int) p.size();
    if (n > 1) en.pf->read(p.data(), n - 1, 0);
    en.window(p.data() + n - 1, 1, n - 1, next, lg);
}
// the same with the windows only (TMAX tokens a window)
void read_windows(Engine& en, const std::vector<int>& p, std::vector<float>* lg, int* next) {
    en.reset();
    std::vector<int> nx(TMAX);
    for (size_t i = 0; i < p.size(); i += TMAX) {
        const int T = (int) std::min<size_t>(TMAX, p.size() - i);
        en.window(p.data() + i, T, (int) i, nx.data(), i + T == p.size() ? lg : nullptr);
        *next = nx[T - 1];
    }
}
// G greedy tokens through the windows after a prompt of pos tokens (the first one given)
std::vector<int> greedy(Engine& en, int first, int pos, int G) {
    std::vector<int> out{first};
    int nx = 0;
    for (int s = 1; s < G; ++s) {
        en.window(&out.back(), 1, pos++, &nx, nullptr);
        out.push_back(nx);
    }
    return out;
}

int kl(const std::string& model, const std::string& prompts, const std::string& dump, int TC, bool ref) {
    auto t0 = std::chrono::steady_clock::now();
    Engine en(model);
    en.capture_win();
    Reader r(en, TC, false);
    en.pf = &r;
    std::fprintf(stderr, "q4e-pf: loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const auto P = read_prompts(prompts);
    std::vector<double> kls;
    constexpr int G = 16;
    int same_all = 0;
    for (size_t n = 0; n < P.size(); ++n) {
        std::vector<float> lg;
        int nx = 0;
        auto t1 = std::chrono::steady_clock::now();
        read_prompt(en, P[n], &lg, &nx);
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        FILE* f = std::fopen((dump + "." + std::to_string(n)).c_str(), "wb");
        std::fwrite(lg.data(), 4, lg.size(), f);
        std::fclose(f);
        if (ref) {
            const std::vector<int> gc = greedy(en, argmax_of(lg), (int) P[n].size(), G);
            std::vector<float> lr;
            read_windows(en, P[n], &lr, &nx);
            const std::vector<int> gw = greedy(en, argmax_of(lr), (int) P[n].size(), G);
            int same = 0;
            while (same < G && gc[same] == gw[same]) ++same;
            same_all += same == G;
            const double k = kl_of(lr, lg);
            kls.push_back(k);
            std::printf("prompt %zu: %zu tokens in %.3f s; KL(windows || chunks) %.3e, argmax %d / %d, greedy %d/%d the same\n", n, P[n].size(), tp, k,
                        argmax_of(lr), argmax_of(lg), same, G);
        } else {
            std::printf("prompt %zu: %zu tokens in %.3f s, argmax %d\n", n, P[n].size(), tp, argmax_of(lg));
        }
        std::fflush(stdout);
    }
    if (!kls.empty()) {
        std::sort(kls.begin(), kls.end());
        std::printf("KL(windows || chunks): median %.3e, max %.3e; greedy continuations the same in %d of %zu\n", kls[kls.size() / 2], kls.back(), same_all,
                    kls.size());
    }
    return 0;
}

int read_bench(const std::string& model, const std::string& prompts, int len, int TC, bool mtp, int G, bool win) {
    Engine en(model);
    en.capture_win();
    Reader r(en, TC, mtp);
    en.pf = &r;
    std::vector<int> toks = read_prompts(prompts)[0];
    if ((int) toks.size() > len) toks.resize(len);
    if ((int) toks.size() > MAXPOS - G - 8) toks.resize(MAXPOS - G - 8);
    const int n = (int) toks.size();
    std::vector<float> lg;
    int nx = 0;
    read_prompt(en, std::vector<int>(toks.begin(), toks.begin() + std::min(n, TC + 1)), &lg, &nx);   // warm-up (one chunk)
    {   // the host's rows of the whole prompt touched once (the token and PLE tables are mmapped: page cache as warm as the windows')
        std::vector<float> e(N);
        en.reset();
        for (int t : toks) {
            iq4nl_row(en.tok_data + (size_t) t * en.tok_embd->row_bytes(), N, e.data());
            en.ple_rows(t, e.data());
            en.hist.push_back(t);
        }
        en.reset();
    }
    auto t1 = std::chrono::steady_clock::now();
    read_prompt(en, toks, &lg, &nx);
    const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("read: %d tokens in chunks of %d%s: %.3f s = %.1f tok/s (argmax %d)\n", n, TC, mtp ? " with the MTP layer's cache" : "", tp, n / tp, nx);
    std::fflush(stdout);
    if (G > 0) {
        t1 = std::chrono::steady_clock::now();
        const std::vector<int> out = greedy(en, nx, n, G);
        const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("then %d greedy tokens (windows of 1) in %.3f s = %.1f tok/s; first ones:", G, tg, (G - 1) / tg);
        for (int i = 0; i < std::min(G, 12); ++i) std::printf(" %d", out[i]);
        std::printf("\n");
        if (win) {
            int nw = 0;
            t1 = std::chrono::steady_clock::now();
            read_windows(en, toks, nullptr, &nw);
            const double tw = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            t1 = std::chrono::steady_clock::now();
            const std::vector<int> ow = greedy(en, nw, n, G);
            const double tg2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            int same = 0;
            while (same < G && out[same] == ow[same]) ++same;
            std::printf("windows: read %.3f s = %.1f tok/s, then %d greedy in %.3f s = %.1f tok/s; the greedy tokens the same for %d of %d\n", tw, n / tw, G,
                        tg2, (G - 1) / tg2, same, G);
        }
        std::fflush(stdout);
    }
    r.timing = true;
    r.prof.clear();
    t1 = std::chrono::steady_clock::now();
    read_prompt(en, toks, nullptr, &nx);
    const double tq = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    double tot = 0;
    for (auto& p : r.prof) tot += p.second;
    std::printf("timed again (events on card 0): %.3f s; card 0's pieces, ms (us a token):\n", tq);
    for (auto& p : r.prof) std::printf("  %-16s %9.1f ms  %7.2f us/token  %5.1f %%\n", p.first.c_str(), p.second, 1e3 * p.second / n, 100 * p.second / tot);
    return 0;
}

// QSA's scores for a chunk against the window's: the same bits, the same picks, and the time
// QSA's selection over many blocks (k_sel_*) against k_idx_sel on made-up scores (5 Dec: a deep read went wrong): 16 tokens at
// depths from 64k to 768k, scores random, coarse (many alike) and all zero; both lists must be the same
int sel_bench() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int T = 16, scs = 786432 / 4;
    float* sc = dmal<float>((size_t) T * scs);
    int *p1 = dmal<int>((size_t) T * QSA_PL), *p2 = dmal<int>((size_t) T * QSA_PL), *n1 = dmal<int>(T), *n2 = dmal<int>(T), *di = dmal<int>(2);
    SelBuf sb;
    sb.h = dmal<int>((size_t) T * SEL_BINS);
    sb.cnt = dmal<int>((size_t) T * 4);
    sb.gt = dmal<int>((size_t) T * QSA_TOP);
    sb.cand = dmal<int2>((size_t) T * SEL_CAP);
    const int gms = scs / SEL_G;
    sb.gm = dmal<float>((size_t) T * gms);
    std::vector<float> g((size_t) T * gms);
    CK(cudaMemset(sb.h, 0, (size_t) T * SEL_BINS * 4));
    CK(cudaMemset(sb.cnt, 0, (size_t) T * 16));
    std::vector<float> s((size_t) T * scs);
    uint32_t x = 777;
    auto rnd = [&] { x = x * 1664525u + 1013904223u; return (x >> 8) / 16777216.f; };
    int bad = 0;
    for (int r0 : {65536, 100000, 262144, 524288, 600001, 786400 - 16})
        for (int kind = 0; kind < 3; ++kind) {
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < scs; ++j)
                    s[(size_t) t * scs + j] = kind == 0 ? rnd() * 3.f : kind == 1 ? (float) (int) (rnd() * 6.f) * 0.25f : 0.f;
            CK(scopy(sc, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
            const int hv[2] = {T, r0};
            CK(scopy(di, hv, 8, cudaMemcpyHostToDevice));
            CK(cudaMemset(p1, 0xFF, (size_t) T * QSA_PL * 4));
            CK(cudaMemset(p2, 0xFF, (size_t) T * QSA_PL * 4));
            k_idx_sel<<<T, 1024, 0, st>>>(sc, scs, di + 1, p1, n1, di);
            k_sel_hist<<<dim3(SEL_NB, T), 256, 0, st>>>(sc, scs, di + 1, di, sb);
            k_sel_cand<<<dim3(SEL_NB, T), 256, 0, st>>>(sc, scs, di + 1, di, sb);
            k_sel_fin<<<T, 1024, 0, st>>>(sc, scs, di + 1, p2, n2, di, sb);
            k_idx_sel<<<T, 1024, 0, st>>>(sc, scs, di + 1, p2, n2, di, 0, true);
            CK(cudaStreamSynchronize(st));
            std::vector<int> a((size_t) T * QSA_PL), b(a.size()), na(T), nb(T);
            CK(scopy(a.data(), p1, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(scopy(b.data(), p2, b.size() * 4, cudaMemcpyDeviceToHost));
            CK(scopy(na.data(), n1, T * 4, cudaMemcpyDeviceToHost));
            CK(scopy(nb.data(), n2, T * 4, cudaMemcpyDeviceToHost));
            int diff = 0, maxp = 0;
            for (int t = 0; t < T; ++t) {
                diff += na[t] != nb[t];
                for (int i = 0; i < na[t]; ++i) diff += a[(size_t) t * QSA_PL + i] != b[(size_t) t * QSA_PL + i], maxp = std::max(maxp, b[(size_t) t * QSA_PL + i]);
            }
            // k_sel_bound from the group maxima (made here from the scores as k_pf_idx_score makes them)
            for (int t = 0; t < T; ++t) {
                const int nv = (r0 + t + 1) >> 2;
                for (int gi = 0; gi < gms; ++gi) {
                    float m = -1.f;
                    for (int k = 0; k < SEL_G; ++k) {
                        const int j = sel_member(gi, k);
                        if (j < nv) m = std::max(m, s[(size_t) t * scs + j]);
                    }
                    g[(size_t) t * gms + gi] = m;
                }
            }
            CK(scopy(sb.gm, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(p2, 0xFF, (size_t) T * QSA_PL * 4));
            k_sel_bound<<<T, 1024, 0, st>>>(sc, scs, sb.gm, gms, di + 1, di, sb);
            k_sel_fin<<<T, 1024, 0, st>>>(sc, scs, di + 1, p2, n2, di, sb);
            k_idx_sel<<<T, 1024, 0, st>>>(sc, scs, di + 1, p2, n2, di, 0, true);
            CK(cudaStreamSynchronize(st));
            CK(scopy(b.data(), p2, b.size() * 4, cudaMemcpyDeviceToHost));
            CK(scopy(nb.data(), n2, T * 4, cudaMemcpyDeviceToHost));
            int dbnd = 0;
            for (int t = 0; t < T; ++t) {
                dbnd += na[t] != nb[t];
                for (int i = 0; i < na[t]; ++i) dbnd += a[(size_t) t * QSA_PL + i] != b[(size_t) t * QSA_PL + i];
            }
            bad += diff != 0;
            bad += dbnd != 0;
            std::printf("sel: position %d, scores %s: %s, from the bound %s (largest position %d)\n", r0,
                        kind == 0 ? "random" : kind == 1 ? "coarse" : "zero", diff ? "DIFFERENT" : "the same", dbnd ? "DIFFERENT" : "the same", maxp);
        }
    std::printf("sel: %d of 36 checks differ\n", bad);
    return bad ? 1 : 0;
}

int qsa_bench(int T) {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int r0 = std::getenv("Q4E_QSA_R0") ? std::atoi(std::getenv("Q4E_QSA_R0")) : 30000, scs = MAXPOS / 4, nb = (r0 + T) / 4 + 1;
    if (r0 + T > MAXPOS) throw std::runtime_error("qsa: MAXPOS too small");
    std::vector<float> q((size_t) T * IDX_H * IDX_D);
    std::vector<__half> k((size_t) nb * IDX_D);
    uint32_t x = 12345;
    auto rnd = [&] { x = x * 1664525u + 1013904223u; return ((x >> 8) & 0xFFFF) / 32768.f - 1.f; };
    for (auto& v : q) v = rnd();
    for (auto& v : k) v = __float2half_rn(rnd());   // pooled keys are f16
    float *dq = dmal<float>(q.size()), *s1 = dmal<float>((size_t) T * scs), *s2 = dmal<float>((size_t) T * scs);
    __half* dk = dmal<__half>(k.size());
    int *p1 = dmal<int>((size_t) T * QSA_PL), *p2 = dmal<int>((size_t) T * QSA_PL), *n1 = dmal<int>(T), *n2 = dmal<int>(T), *di = dmal<int>(2);
    CK(scopy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(scopy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice));
    const int hv[2] = {T, r0};
    CK(scopy(di, hv, 8, cudaMemcpyHostToDevice));
    auto win = [&] { k_idx_score<<<dim3(MAXPOS / 256, T), 256, 0, st>>>(dq, dk, di + 1, s1, scs, di); };
    auto chk = [&] { k_pf_idx_score<4><<<dim3(cdiv((r0 + T) / 4, 64), cdiv(T, 64)), 256, 0, st>>>(dq, dk, r0, T, s2, scs); };
    auto ch8 = [&] { k_pf_idx_score<8><<<dim3(cdiv((r0 + T) / 4, 128), cdiv(T, 64)), 256, 0, st>>>(dq, dk, r0, T, s2, scs); };
    win();
    chk();
    k_idx_sel<<<T, 1024, 0, st>>>(s1, scs, di + 1, p1, n1, di);
    k_idx_sel<<<T, 1024, 0, st>>>(s2, scs, di + 1, p2, n2, di);
    std::vector<float> a((size_t) T * scs), b(a.size());
    CK(scopy(a.data(), s1, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(scopy(b.data(), s2, b.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff = 0, all = 0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < (r0 + t + 1) / 4; ++j, ++all) diff += std::memcmp(&a[(size_t) t * scs + j], &b[(size_t) t * scs + j], 4) != 0;
    std::vector<int> pa((size_t) T * QSA_PL), pb(pa.size());
    CK(scopy(pa.data(), p1, pa.size() * 4, cudaMemcpyDeviceToHost));
    CK(scopy(pb.data(), p2, pb.size() * 4, cudaMemcpyDeviceToHost));
    std::printf("qsa: %d tokens at %d: scores differ in %zu of %zu bits; picks differ: %s\n", T, r0, diff, all, pa == pb ? "no" : "YES");
    Timer tm(st);
    {   // the wide tiles: the same scores?
        CK(cudaMemsetAsync(s2, 0, (size_t) T * scs * 4, st));
        ch8();
        std::vector<float> c8(a.size());
        CK(scopy(c8.data(), s2, c8.size() * 4, cudaMemcpyDeviceToHost));
        size_t d8 = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < (r0 + t + 1) / 4; ++j) d8 += std::memcmp(&a[(size_t) t * scs + j], &c8[(size_t) t * scs + j], 4) != 0;
        std::printf("qsa: k_pf_idx_score<8> scores differ in %zu of %zu bits\n", d8, all);
    }
    const double t8 = tm.ms(5, ch8);
    const double tw = tm.ms(5, win), tc = tm.ms(5, chk), ts = tm.ms(5, [&] { k_idx_sel<<<T, 1024, 0, st>>>(s2, scs, di + 1, p2, n2, di); });
    std::printf("qsa: k_pf_idx_score<8> %.3f ms\n", t8);
    std::printf("qsa: k_idx_score %.3f ms, k_pf_idx_score %.3f ms, k_idx_sel %.3f ms (%.2f / %.2f / %.2f us a token)\n", tw, tc, ts, 1e3 * tw / T,
                1e3 * tc / T, 1e3 * ts / T);
    return 0;
}

// the windows against the chunks on short prompts: where chunks start to pay (Q4E_PF_MIN)
int min_bench(const std::string& model, const std::string& prompts) {
    Engine en(model);
    en.capture_win();
    Reader r(en, 512, false);
    en.pf = &r;
    const std::vector<int> all = read_prompts(prompts)[0];
    int nx = 0;
    for (int len : {2, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512}) {
        if (len > (int) all.size()) break;
        const std::vector<int> p(all.begin(), all.begin() + len);
        double tw = 1e9, tc = 1e9;
        for (int rep = 0; rep < 4; ++rep) {
            auto t1 = std::chrono::steady_clock::now();
            read_windows(en, p, nullptr, &nx);
            en.sync();
            tw = std::min(tw, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
            t1 = std::chrono::steady_clock::now();
            read_prompt(en, p, nullptr, &nx);
            en.sync();
            tc = std::min(tc, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        }
        std::printf("%4d tokens: windows %7.1f ms, chunks (+ the last in a window) %7.1f ms\n", len, 1e3 * tw, 1e3 * tc);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace pf
}  // namespace q4e

int main(int argc, char** argv) {
    using namespace q4e;
    using namespace q4e::pf;
    if (argc < 2) {
        std::fprintf(stderr, "usage: pf_bench bench|kl|read|min|qsa --model M ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (const char* cv = std::getenv("Q4E_CTX")) MAXPOS = ctx_round(std::atol(cv));
    std::string model, prompts = "prompts.json", dump = "pf", tokens = "prompts.json";
    int layer = 0, chunk = 512, reps = 5, len = 8192, G = 0;
    bool ref = false, mtp = false, win = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--prompts") prompts = next();
        else if (a == "--dump") dump = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--layer") layer = std::stoi(next());
        else if (a == "--chunk") chunk = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--len") len = std::stoi(next());
        else if (a == "--greedy") G = std::stoi(next());
        else if (a == "--ref") ref = true;
        else if (a == "--mtp") mtp = true;
        else if (a == "--win") win = true;
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (const char* v = std::getenv("Q4E_PF_CFG")) g_cfg = std::atoi(v);
    if (const char* v = std::getenv("Q4E_PF_FOLD")) g_fold = std::atoi(v);
    if (const char* v = std::getenv("Q4E_PF_HSCALE")) g_hscale = (float) std::atof(v);
    if (const char* v = std::getenv("Q4E_PF_MBT")) g_mbt = std::atoi(v) == 16 || std::atoi(v) == 64 ? std::atoi(v) : 32;
    if (const char* v = std::getenv("Q4E_PF_QG")) g_qg = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("Q4E_PF_QK")) g_qk = std::max(1, std::atoi(v));
    try {
        if (mode == "bench") return bench(model, layer, chunk, reps, tokens);
        if (mode == "kl") return kl(model, prompts, dump, chunk, ref);
        if (mode == "read") return read_bench(model, prompts, len, chunk, mtp, G, win);
        if (mode == "min") return min_bench(model, prompts);
        if (mode == "qsa") return qsa_bench(chunk);
        if (mode == "sel") return sel_bench();
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4e-pf: %s\n", e.what());
        return 1;
    }
}
