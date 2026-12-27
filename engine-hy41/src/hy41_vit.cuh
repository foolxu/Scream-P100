// hy41_vit.cuh (24 Dec 2026): Hy4.1 flash's picture encoder on the two cards, from the model's own files (vit.*, BF16).
//   Patches of 16 x 16 pixels through a linear map, plus positions learned for a grid of 128 x 128 and stretched to the picture's; 27 blocks of width
//   1,152: layer norms, 16 heads over all patches of the picture, a GELU feed-forward part of 4,304; then an rms norm, 2 x 2 patches to one row (to 4,608,
//   GELU, to the model's 3,072) and a newline row behind each row of the grid.
// The arithmetic is FP32: the weights are widened on the card, the products are cuBLAS's. They stay in page-locked RAM (0.93 GB, read with the first
// picture) and cross PCIe a block at a time, while the block before is computed; the rows between blocks lie in expert slots lent for the picture, as in
// engine-m5n's encoder. Each card takes half of the grid's rows, and the two exchange their K and V rows in every block
#pragma once
#include "st_model.hpp"
#include <cublas_v2.h>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace hy41 {
namespace vit {
constexpr int D = 1152, F = 4304, H = 16, HV = D / H, PS = 16, PIX = PS * PS * 3, MG = 2, MID = 4608, OUT = 3072, NB = 27, GRID = 128;
constexpr float EPSV = 1e-5f;

__device__ __forceinline__ float bf_up(uint16_t v) { return __uint_as_float((uint32_t) v << 16); }
__global__ void k_vbf(const uint16_t* __restrict__ w, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) out[i] = bf_up(w[i]);
}
// the sum over a block of 384 threads (s: 12 floats of shared memory)
__device__ __forceinline__ float vsum(float a, float* s) {
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = a;
    __syncthreads();
    a = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + ((s[8] + s[9]) + (s[10] + s[11]));
    __syncthreads();
    return a;
}
// y = (x - mean) / sqrt(var + eps) * w + b, or with b null: y = x / sqrt(mean(x^2) + eps) * w. A block a row
__global__ void __launch_bounds__(384) k_vnorm(const float* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b, float* __restrict__ y) {
    __shared__ float s[12];
    const int t = threadIdx.x;
    x += (size_t) blockIdx.x * D, y += (size_t) blockIdx.x * D;
    float v[D / 384], a = 0.f;
#pragma unroll
    for (int i = 0; i < D / 384; ++i) v[i] = x[t + 384 * i], a += v[i];
    if (b) {
        a = vsum(a, s) / D;
#pragma unroll
        for (int i = 0; i < D / 384; ++i) v[i] -= a;
    }
    a = 0.f;
#pragma unroll
    for (int i = 0; i < D / 384; ++i) a += v[i] * v[i];
    const float g = 1.f / sqrtf(vsum(a, s) / D + EPSV);
#pragma unroll
    for (int i = 0; i < D / 384; ++i) y[t + 384 * i] = v[i] * g * bf_up(w[t + 384 * i]) + (b ? bf_up(b[t + 384 * i]) : 0.f);
}
// x += the patch map's bias + the learned positions at the patch's place: torch's F.interpolate(scale_factor = (g + 0.1) / 128, bilinear) of the grid
// behind the table's first row (a class token's that is not used)
__device__ __forceinline__ float vtap(int i, int g, int& a, int& b) {
    const float s = fmaxf((float) (1.0 / ((g + 0.1) / GRID)) * (i + 0.5f) - 0.5f, 0.f);
    a = min((int) s, GRID - 1), b = min(a + 1, GRID - 1);
    return s - a;
}
__global__ void __launch_bounds__(384) k_vpos(float* __restrict__ x, const uint16_t* __restrict__ bias, const uint16_t* __restrict__ pos, int t0, int gx, int gy) {
    const int p = t0 + blockIdx.x;
    int y0, y1, x0, x1;
    const float fy = vtap(p / gx, gy, y0, y1), fx = vtap(p % gx, gx, x0, x1);
    const uint16_t *a = pos + (size_t) (1 + y0 * GRID + x0) * D, *b = pos + (size_t) (1 + y0 * GRID + x1) * D, *c = pos + (size_t) (1 + y1 * GRID + x0) * D, *d = pos + (size_t) (1 + y1 * GRID + x1) * D;
    x += (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += 384)
        x[i] += bf_up(bias[i]) + (1.f - fy) * ((1.f - fx) * bf_up(a[i]) + fx * bf_up(b[i])) + fy * ((1.f - fx) * bf_up(c[i]) + fx * bf_up(d[i]));
}
// softmax over rows of P scores, a block of 256 a row
__global__ void __launch_bounds__(256) k_vsoft(float* __restrict__ s, int P) {
    __shared__ float w[8];
    const int t = threadIdx.x;
    s += (size_t) blockIdx.x * P;
    float m = -3.4e38f;
    for (int i = t; i < P; i += 256) m = fmaxf(m, s[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) w[t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, w[i]);
    __syncthreads();
    float a = 0.f;
    for (int i = t; i < P; i += 256) {
        const float e = __expf(s[i] - m);
        s[i] = e, a += e;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((t & 31) == 0) w[t >> 5] = a;
    __syncthreads();
    a = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
    const float g = 1.f / a;
    for (int i = t; i < P; i += 256) s[i] *= g;
}
// x (rows of W) += y + b, or with y null: x += b
__global__ void k_vadd(float* __restrict__ x, const float* __restrict__ y, const uint16_t* __restrict__ b, int W, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] += (y ? y[i] : 0.f) + bf_up(b[i % W]);
}
// x = gelu(x + b), the exact form (erf)
__global__ void k_vgelu(float* __restrict__ x, const uint16_t* __restrict__ b, int W, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i] + bf_up(b[i % W]);
        x[i] = 0.5f * v * erfcf(-0.70710678118654752440f * v);
    }
}
// the 2x2 patches of cell (Y, X) as one row, channel by channel: [c][dy][dx]. x: this card's rows of patches; a block of 384 a cell
__global__ void __launch_bounds__(384) k_vmerge(const float* __restrict__ x, int gx, float* __restrict__ out) {
    const int cx = gx / MG, Y = blockIdx.x / cx, X = blockIdx.x % cx;
    float4* o = (float4*) (out + (size_t) blockIdx.x * D * 4);
    const float *a = x + ((size_t) 2 * Y * gx + 2 * X) * D, *b = a + (size_t) gx * D;
    for (int c = threadIdx.x; c < D; c += 384) o[c] = make_float4(a[c], a[D + c], b[c], b[D + c]);
}

struct Mat {
    size_t off = 0;   // in the block's bytes
    int rows = 0, cols = 0;
};
struct Vit {
    const StModel& M;
    struct Blk {
        size_t at = 0, n = 0;   // in `ram`
        Mat q, k, v, o, up, down, n1, n2, qb, kb, vb, ob, ub, db, n1b, n2b;
    };
    std::vector<Blk> blk;
    Blk head;                  // the matrices outside the blocks: q = the patch map, k = the positions, n1 = the last norm, v = 2x2 patches to MID, o = to the model's width
    std::vector<uint16_t> nl;  // the newline row
    uint8_t* ram = nullptr;
    size_t ram_n = 0, bmax = 0, wmax = 0;
    std::vector<std::pair<const StTensor*, size_t>> parts;

    explicit Vit(const StModel& m) : M(m) {
        Blk* B = nullptr;
        const auto add = [&](const std::string& name, int rows, int cols) {
            const StTensor& t = M.t("vit." + name);
            if (t.dtype != "BF16" || t.nbytes != (size_t) rows * cols * 2) throw std::runtime_error("hy41: vit." + name + "'s shape or type");
            Mat x;
            x.off = B->n, x.rows = rows, x.cols = cols;
            parts.push_back({&t, ram_n + x.off});
            B->n += (t.nbytes + 255) / 256 * 256;
            return x;
        };
        const auto close = [&] { B->at = ram_n, ram_n += B->n, bmax = std::max(bmax, B->n); };
        blk.resize(NB);
        for (int il = 0; il < NB; ++il) {
            B = &blk[(size_t) il];
            const std::string p = "layers." + std::to_string(il) + ".";
            B->n1 = add(p + "input_layernorm.weight", 1, D), B->n1b = add(p + "input_layernorm.bias", 1, D);
            B->n2 = add(p + "post_attention_layernorm.weight", 1, D), B->n2b = add(p + "post_attention_layernorm.bias", 1, D);
            B->q = add(p + "self_attn.q_proj.weight", D, D), B->k = add(p + "self_attn.k_proj.weight", D, D), B->v = add(p + "self_attn.v_proj.weight", D, D), B->o = add(p + "self_attn.o_proj.weight", D, D);
            B->qb = add(p + "self_attn.q_proj.bias", 1, D), B->kb = add(p + "self_attn.k_proj.bias", 1, D), B->vb = add(p + "self_attn.v_proj.bias", 1, D), B->ob = add(p + "self_attn.o_proj.bias", 1, D);
            B->up = add(p + "mlp.dense_h_to_4h.weight", F, D), B->ub = add(p + "mlp.dense_h_to_4h.bias", 1, F);
            B->down = add(p + "mlp.dense_4h_to_h.weight", D, F), B->db = add(p + "mlp.dense_4h_to_h.bias", 1, D);
            close();
        }
        B = &head;
        B->q = add("embeddings.patch_embedding.weight", D, PIX), B->qb = add("embeddings.patch_embedding.bias", 1, D), B->k = add("embeddings.position_embedding.weight", GRID * GRID + 1, D);
        B->n1 = add("perceive.norm.weight", 1, D), B->v = add("perceive.proj.0.weight", MID, 4 * D), B->vb = add("perceive.proj.0.bias", 1, MID);
        B->o = add("perceive.proj.2.weight", OUT, MID), B->ob = add("perceive.proj.2.bias", 1, OUT);
        close();
        wmax = std::max((size_t) F * D, std::max((size_t) MID * 4 * D, (size_t) OUT * MID));
        const StTensor& t = M.t("vit.perceive.image_newline");
        if (t.dtype != "BF16" || t.nbytes != OUT * 2) throw std::runtime_error("hy41: vit.perceive.image_newline");
        nl.assign((const uint16_t*) t.data, (const uint16_t*) t.data + OUT);
    }
    // the weights into page-locked RAM (the first picture)
    void load() {
        if (ram) return;
        const double t0 = now_s();
        CK(cudaHostAlloc((void**) &ram, ram_n, cudaHostAllocPortable));
        std::atomic<size_t> at{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 8; ++i) th.emplace_back([&] { pin_to(helper_cpus); for (size_t j; (j = at.fetch_add(1)) < parts.size();) std::memcpy(ram + parts[j].second, parts[j].first->data, parts[j].first->nbytes); });
        for (auto& x : th) x.join();
        std::fprintf(stderr, "hy41: the picture encoder in RAM: %.2f GB in %.1f s\n", ram_n / 1e9, now_s() - t0);
    }
    // one card's part of a picture of gx x gy patches: the patches t0 .. t0 + T - 1
    static int chunk_rows(int P) { return std::max(64, std::min(1024, (int) (((size_t) 64 << 20) / (size_t) P))); }   // rows of scores at a time: up to 256 MB
    size_t room(int T, int P) const {
        const size_t a = 256, fl[] = {(size_t) T * D, (size_t) T * D, (size_t) T * D, (size_t) T * D, (size_t) P * D, (size_t) P * D, (size_t) T * F, (size_t) chunk_rows(P) * P, wmax};
        size_t n = 2 * (bmax + a);
        for (size_t f : fl) n += (f * 4 + a - 1) / a * a;
        return n;
    }
    struct Dev {               // a card: the engine's stream and copy stream, and this encoder's own events and page-locked buffers
        cudaStream_t st{}, cp{};
        cublasHandle_t cb{};
        bool made = false;
        cudaEvent_t ready[2]{}, idle[2]{}, sent{}, used{};
        float *K = nullptr, *V = nullptr, *hin = nullptr, *hout = nullptr;
        size_t hin_n = 0, hout_n = 0;
    } dv[2];
    void setup(int c, cudaStream_t st, cudaStream_t cp) {   // (the card is set)
        Dev& d = dv[c];
        d.st = st, d.cp = cp;
        if (d.made) return;
        if (cublasCreate(&d.cb) != CUBLAS_STATUS_SUCCESS || cublasSetStream(d.cb, st) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("hy41: cuBLAS does not start");
        for (cudaEvent_t* e : {&d.ready[0], &d.ready[1], &d.idle[0], &d.idle[1], &d.sent, &d.used}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        d.made = true;
    }
    static void host_room(float*& p, size_t& have, size_t n) {
        if (n <= have) return;
        if (p) CK(cudaFreeHost(p));
        CK(cudaHostAlloc((void**) &p, n * 4, cudaHostAllocPortable));
        have = n;
    }
    static void gemm(cublasHandle_t cb, bool tb, int m, int n, int k, float al, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
        const float zero = 0.f;
        if (cublasSgemm(cb, tb ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &al, A, lda, B, ldb, &zero, C, ldc) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("hy41: cublasSgemm failed (a picture)");
    }
    void mul(Dev& d, const uint8_t* b, const Mat& m, float* w32, const float* X, int T, float* Y) {   // Y = X W^T, rows of tokens
        k_vbf<<<4096, 256, 0, d.st>>>((const uint16_t*) (b + m.off), (size_t) m.rows * m.cols, w32);
        gemm(d.cb, false, m.rows, T, m.cols, 1.f, w32, m.cols, X, m.cols, Y, m.rows);
    }
    // the picture's half on card c (both threads at the same time; meet(): both have come this far). pix: gy * 16 rows of gx * 16 pixels, 3 floats each
    // (normalized); out: the picture's rows, (gx / 2 + 1) (gy / 2) of OUT floats; mem: room(T, P) bytes on the card. dev: the cards' numbers
    void run(int c, const int* dev, const float* pix, int gx, int gy, float* out, uint8_t* mem, const std::function<void()>& meet) {
        constexpr int nc = 2;
        Dev& d = dv[c];
        const int P = gx * gy, my = gy / MG, y0 = my * c / nc, y1 = my * (c + 1) / nc, T = (y1 - y0) * MG * gx, t0 = y0 * MG * gx, cells = T / (MG * MG);
        size_t o = 0;
        const auto raw = [&](size_t n) { uint8_t* p = mem + o; o += (n + 255) / 256 * 256; return p; };
        const auto f = [&](size_t n) { return (float*) raw(n * 4); };
        uint8_t* wb[2] = {raw(bmax), raw(bmax)};
        float *x = f((size_t) T * D), *h = f((size_t) T * D), *q = f((size_t) T * D), *a = f((size_t) T * D), *K = d.K = f((size_t) P * D), *V = d.V = f((size_t) P * D), *g = f((size_t) T * F);
        const int SR = chunk_rows(P);
        float *S = f((size_t) SR * P), *w32 = f(wmax);
        CK(cudaEventRecord(d.used, d.st));
        const auto fetch = [&](const Blk& B, int b) {   // a block's weights into buffer b, once its last user is through
            CK(cudaStreamWaitEvent(d.cp, d.idle[b], 0));
            CK(cudaMemcpyAsync(wb[b], ram + B.at, B.n, cudaMemcpyHostToDevice, d.cp));
            CK(cudaEventRecord(d.ready[b], d.cp));
        };
        const auto use = [&](int b) { CK(cudaStreamWaitEvent(d.st, d.ready[b], 0)); };
        const auto through = [&](int b) { CK(cudaEventRecord(d.idle[b], d.st)); };
        const auto vec = [](const uint8_t* b, const Mat& m) { return (const uint16_t*) (b + m.off); };
        // the patches: [channel][y][x]
        fetch(head, 0), fetch(blk[0], 1);
        host_room(d.hin, d.hin_n, (size_t) T * PIX);
        for (int t = 0; t < T; ++t) {
            const int py = (t0 + t) / gx, px = (t0 + t) % gx;
            float* r = d.hin + (size_t) t * PIX;
            for (int y = 0; y < PS; ++y) {
                const float* s = pix + ((size_t) (py * PS + y) * gx * PS + (size_t) px * PS) * 3;
                for (int xx = 0; xx < PS; ++xx)
                    for (int ch = 0; ch < 3; ++ch) r[ch * PS * PS + y * PS + xx] = s[3 * xx + ch];
            }
        }
        CK(cudaMemcpyAsync(g, d.hin, (size_t) T * PIX * 4, cudaMemcpyHostToDevice, d.st));   // (g is larger than the patches: 4,304 a row against 768)
        use(0);
        mul(d, wb[0], head.q, w32, g, T, x);
        k_vpos<<<T, 384, 0, d.st>>>(x, vec(wb[0], head.qb), vec(wb[0], head.k), t0, gx, gy);
        through(0);
        const float sc = 1.f / std::sqrt((float) HV);
        const size_t nx = (size_t) T * D;
        for (int il = 0; il < NB; ++il) {
            const Blk& B = blk[(size_t) il];
            const int b = (il + 1) & 1;
            const uint8_t* w = wb[b];
            fetch(il + 1 < NB ? blk[(size_t) il + 1] : head, 1 - b);
            use(b);
            k_vnorm<<<T, 384, 0, d.st>>>(x, vec(w, B.n1), vec(w, B.n1b), h);
            float *k = K + (size_t) t0 * D, *v = V + (size_t) t0 * D;
            mul(d, w, B.q, w32, h, T, q), mul(d, w, B.k, w32, h, T, k), mul(d, w, B.v, w32, h, T, v);
            k_vadd<<<4096, 256, 0, d.st>>>(q, nullptr, vec(w, B.qb), D, nx);
            k_vadd<<<4096, 256, 0, d.st>>>(k, nullptr, vec(w, B.kb), D, nx);
            k_vadd<<<4096, 256, 0, d.st>>>(v, nullptr, vec(w, B.vb), D, nx);
            {   // my K and V rows to the other card, once it is through with the ones of the block before
                Dev& e = dv[1 - c];
                meet();
                CK(cudaStreamWaitEvent(d.st, e.used, 0));
                CK(cudaMemcpyPeerAsync(e.K + (size_t) t0 * D, dev[1 - c], k, dev[c], nx * 4, d.st));
                CK(cudaMemcpyPeerAsync(e.V + (size_t) t0 * D, dev[1 - c], v, dev[c], nx * 4, d.st));
                CK(cudaEventRecord(d.sent, d.st));
                meet();   // (both events have been waited for by the time either is recorded again: a meeting lies between)
                CK(cudaStreamWaitEvent(d.st, e.sent, 0));
            }
            for (int i0 = 0; i0 < T; i0 += SR) {
                const int n = std::min(SR, T - i0);
                for (int hd = 0; hd < H; ++hd) {
                    const size_t ho = (size_t) hd * HV;
                    gemm(d.cb, false, P, n, HV, sc, K + ho, D, q + (size_t) i0 * D + ho, D, S, P);
                    k_vsoft<<<n, 256, 0, d.st>>>(S, P);
                    gemm(d.cb, true, HV, n, P, 1.f, V + ho, D, S, P, a + (size_t) i0 * D + ho, D);
                }
            }
            CK(cudaEventRecord(d.used, d.st));
            mul(d, w, B.o, w32, a, T, h);
            k_vadd<<<4096, 256, 0, d.st>>>(x, h, vec(w, B.ob), D, nx);
            k_vnorm<<<T, 384, 0, d.st>>>(x, vec(w, B.n2), vec(w, B.n2b), h);
            mul(d, w, B.up, w32, h, T, g);
            k_vgelu<<<4096, 256, 0, d.st>>>(g, vec(w, B.ub), F, (size_t) T * F);
            mul(d, w, B.down, w32, g, T, h);
            k_vadd<<<4096, 256, 0, d.st>>>(x, h, vec(w, B.db), D, nx);
            through(b);
        }
        const int b = (NB + 1) & 1;
        use(b);
        k_vnorm<<<T, 384, 0, d.st>>>(x, vec(wb[b], head.n1), nullptr, h);
        k_vmerge<<<cells, 384, 0, d.st>>>(h, gx, a);   // cells * 4,608 floats = T * 1,152
        mul(d, wb[b], head.v, w32, a, cells, h);
        k_vgelu<<<4096, 256, 0, d.st>>>(h, vec(wb[b], head.vb), MID, (size_t) cells * MID);
        mul(d, wb[b], head.o, w32, h, cells, a);
        k_vadd<<<4096, 256, 0, d.st>>>(a, nullptr, vec(wb[b], head.ob), OUT, (size_t) cells * OUT);
        host_room(d.hout, d.hout_n, (size_t) cells * OUT);
        CK(cudaMemcpyAsync(d.hout, a, (size_t) cells * OUT * 4, cudaMemcpyDeviceToHost, d.st));
        CK(cudaStreamSynchronize(d.st)), CK(cudaStreamSynchronize(d.cp));
        const int cx = gx / MG;
        for (int y = y0; y < y1; ++y) {
            float* r = out + (size_t) y * (cx + 1) * OUT;
            std::memcpy(r, d.hout + (size_t) (y - y0) * cx * OUT, (size_t) cx * OUT * 4);
            for (int i = 0; i < OUT; ++i) { const uint32_t u = (uint32_t) nl[(size_t) i] << 16; std::memcpy(r + (size_t) cx * OUT + i, &u, 4); }
        }
    }
    static const char* bad_grid(int gx, int gy) {
        return gx < MG || gy < 2 * MG || gx % MG || gy % MG || (long) gx * gy > GRID * GRID ? "a grid of patches this encoder does not take" : nullptr;
    }
};
}   // namespace vit
}   // namespace hy41
