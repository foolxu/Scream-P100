// m5n_vit.cuh (24 Dec 2026): Mistral 5 Nano's picture encoder (the mmproj GGUF, projector "pixtral") on the two cards. Until now llama.cpp's mtmd ran
// it on the CPU: ~60 ms a row, 24 s for a 644x504 picture.
//   30 blocks of width 2,048: RMS norms, 16 heads with rotary positions in 2D, a gated SiLU feed-forward part of 6,144; then 2x2 patches merged to
//   one row, a two-layer GELU projector to the model's 3,072, an [IMG_BREAK] row after each row of the grid but the last
// The graph is mtmd's (tools/mtmd/models/pixtral.cpp of llama.cpp, MIT), the arithmetic f32: Q8_0 weights widened exactly (d * q), cuBLAS sgemm. mtmd's
// CPU path rounds the activations to 8 bits for its Q8_0 products, which moves a row by 2 % (median); against mtmd with the same weights stored as F32
// these rows are 0.08 % off, as far as mtmd's own two attention paths (K and V in FP16 or in F32) are from each other.
// The weights stay in RAM (page-locked, 1.8 GB, read from the file with the first picture) and cross PCIe a block at a time; the rows between
// blocks lie in expert slots borrowed for the picture. Each card takes half of the grid's rows; they exchange the K and V rows in every block
#pragma once
#include "gguf_min.hpp"
#include "m5n_ram.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace m5n {
namespace vit {
constexpr int D = 2048, F = 6144, H = 16, HD_ = D / H, PS = 14, PIX = PS * PS * 3, MG = 2, OUT = 3072;

// n weights from Q8_0 blocks as the file has them (a f16 scale, 32 int8): d * q, exact
__global__ void k_vq8(const uint8_t* __restrict__ b, size_t n, float* __restrict__ out) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint8_t* p = b + (i >> 5) * 34;
        out[i] = h16f((const uint16_t*) p) * (float) (int8_t) p[2 + (i & 31)];
    }
}
// y = x / sqrt(mean(x^2) + eps) * w, a block of 256 a row
__global__ void __launch_bounds__(256) k_vnorm(const float* __restrict__ x, const float* __restrict__ w, float eps, float* __restrict__ y) {
    __shared__ float s[8];
    const int t = threadIdx.x;
    x += (size_t) blockIdx.x * D, y += (size_t) blockIdx.x * D;
    float v[D / 256], a = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) v[i] = x[t + 256 * i], a += v[i] * v[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((t & 31) == 0) s[t >> 5] = a;
    __syncthreads();
    a = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    const float g = 1.f / sqrtf(a / D + eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) y[t + 256 * i] = v[i] * g * w[t + 256 * i];
}
// rotary positions: pairs 0 .. 31 of a head turn with the patch's row, 32 .. 63 with its column; cs[position][pair]. A block of 512 a row (two values a thread, twice)
__global__ void __launch_bounds__(512) k_vrope(float* __restrict__ x, const float2* __restrict__ cs, int t0, int gx) {
    const int p = t0 + (int) blockIdx.x, py = p / gx, px = p % gx;
    float2* r = (float2*) (x + (size_t) blockIdx.x * D);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = threadIdx.x + 512 * k, j = i & 63;
        const float2 c = cs[(j < 32 ? py : px) * 64 + j], v = r[i];
        r[i] = make_float2(v.x * c.x - v.y * c.y, v.x * c.y + v.y * c.x);
    }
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
__global__ void k_vadd(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] += y[i];
}
// g = silu(g) * u
__global__ void k_vswiglu(float* __restrict__ g, const float* __restrict__ u, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = g[i];
        g[i] = v / (1.f + expf(-v)) * u[i];
    }
}
// ggml's GELU (the tanh form)
__global__ void k_vgelu(float* __restrict__ x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + tanhf(0.79788456080286535588f * v * (1.f + 0.044715f * v * v)));
    }
}
// the 2x2 patches of cell (Y, X) as one row, channel by channel: [c][dy][dx]. x: this card's rows of patches; a block of 256 a cell
__global__ void __launch_bounds__(256) k_vmerge(const float* __restrict__ x, int gx, float* __restrict__ out) {
    const int cx = gx / MG, Y = blockIdx.x / cx, X = blockIdx.x % cx;
    float4* o = (float4*) (out + (size_t) blockIdx.x * D * 4);
    const float *a = x + ((size_t) 2 * Y * gx + 2 * X) * D, *b = a + (size_t) gx * D;
    for (int c = threadIdx.x; c < D; c += 256) o[c] = make_float4(a[c], a[D + c], b[c], b[D + c]);
}

struct Mat {
    size_t off = 0, bytes = 0;   // in the block's bytes
    int rows = 0, cols = 0;
    bool q8 = false;
};
struct Vit {
    q4e::GgufMin g;
    int nl = 0;
    float eps = 1e-5f, base = 1e4f;
    struct Blk {
        size_t at = 0, n = 0;   // in `ram`
        Mat q, k, v, o, gate, up, down, ln1, ln2;
    };
    std::vector<Blk> blk;
    Blk head;                  // the matrices outside the blocks: q = patch embedding, ln1 = its norm, ln2 = the projector's norm, k = the merger, v / o = the projector
    std::vector<float> brk;    // the [IMG_BREAK] row
    uint8_t* ram = nullptr;
    size_t ram_n = 0, bmax = 0, wmax = 0;
    std::vector<std::pair<const q4e::GTensor*, size_t>> parts;

    explicit Vit(const std::string& path) : g(path) {
        if (!g.has("clip.projector_type") || g.s("clip.projector_type") != "pixtral") throw std::runtime_error("m5n: " + path + " is not this model's picture encoder");
        nl = (int) g.i("clip.vision.block_count");
        eps = (float) g.f("clip.vision.attention.layer_norm_epsilon");
        if (g.has("clip.rope.freq_base")) base = (float) g.f("clip.rope.freq_base");
        if (g.i("clip.vision.embedding_length") != D || g.i("clip.vision.feed_forward_length") != F || g.i("clip.vision.attention.head_count") != H ||
            g.i("clip.vision.patch_size") != PS || g.i("clip.vision.spatial_merge_size") != MG)
            throw std::runtime_error("m5n: this picture encoder's shapes are not Mistral 5 Nano's");
        Blk* B = nullptr;
        const auto add = [&](const std::string& name, int rows, int cols) {
            const q4e::GTensor& t = g.t(name);
            if (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] != (int64_t) rows * cols || (t.type != q4e::G_F32 && t.type != q4e::G_Q8_0))
                throw std::runtime_error("m5n: " + name + "'s shape or type");
            Mat m;
            m.off = B->n, m.bytes = t.nbytes, m.rows = rows, m.cols = cols, m.q8 = t.type == q4e::G_Q8_0;
            parts.push_back({&t, ram_n + m.off});
            B->n += (m.bytes + 255) / 256 * 256;
            wmax = std::max(wmax, (size_t) rows * cols);
            return m;
        };
        const auto close = [&] { B->at = ram_n, ram_n += B->n, bmax = std::max(bmax, B->n); };
        blk.resize((size_t) nl);
        for (int il = 0; il < nl; ++il) {
            B = &blk[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            B->ln1 = add(p + "ln1.weight", 1, D), B->q = add(p + "attn_q.weight", D, D), B->k = add(p + "attn_k.weight", D, D), B->v = add(p + "attn_v.weight", D, D);
            B->o = add(p + "attn_out.weight", D, D), B->ln2 = add(p + "ln2.weight", 1, D), B->gate = add(p + "ffn_gate.weight", F, D);
            B->up = add(p + "ffn_up.weight", F, D), B->down = add(p + "ffn_down.weight", D, F);
            close();
        }
        B = &head;
        B->q = add("v.patch_embd.weight", D, PIX), B->ln1 = add("v.pre_ln.weight", 1, D), B->ln2 = add("mm.input_norm.weight", 1, D);
        B->k = add("mm.patch_merger.weight", D, 4 * D), B->v = add("mm.1.weight", OUT, D), B->o = add("mm.2.weight", OUT, OUT);
        close();
        const q4e::GTensor& t = g.t("v.token_embd.img_break");
        if (t.type != q4e::G_F32 || t.ne[0] != OUT) throw std::runtime_error("m5n: v.token_embd.img_break");
        brk.assign((const float*) t.data, (const float*) t.data + OUT);
    }
    // the weights into page-locked RAM (the first picture)
    void load() {
        if (ram) return;
        const double t0 = now_s();
        ram = ram_locked(ram_n, [&](uint8_t* p) {
            on_threads(parts.size(), 8, [&](size_t j) { std::memcpy(p + parts[j].second, parts[j].first->data, parts[j].first->nbytes); });
        });
        if (!ram) throw std::runtime_error("no page-locked RAM for the picture encoder's weights");
        std::fprintf(stderr, "m5n: the picture encoder in RAM: %.2f GB in %.1f s\n", ram_n / 1e9, now_s() - t0);
    }
    // one card's part of a picture of gx x gy patches: the patches t0 .. t0 + T - 1
    static int chunk_rows(int P) { return std::max(64, std::min(1024, (int) (((size_t) 64 << 20) / (size_t) P))); }   // rows of scores at a time: up to 256 MB
    size_t need(int T, int P) const {
        const size_t a = 256, fl[] = {(size_t) T * D, (size_t) T * D, (size_t) T * D, (size_t) P * D, (size_t) P * D, (size_t) T * D, (size_t) T * F, (size_t) T * F,
                                      (size_t) chunk_rows(P) * P, wmax, (size_t) PMAX * 128};
        size_t n = 2 * (bmax + a);
        for (size_t f : fl) n += (f * 4 + a - 1) / a * a;
        return n;
    }
    // a card: the engine's stream (its cuBLAS handle is on it) and copy stream, and this encoder's own events and page-locked buffers
    struct Dev {
        cudaStream_t st{}, cp{};
        cublasHandle_t cb{};
        bool made = false;
        cudaEvent_t ready[2]{}, idle[2]{}, sent{}, used{};
        float *K = nullptr, *V = nullptr, *hin = nullptr, *hout = nullptr;
        size_t hin_n = 0, hout_n = 0;
        float2* cs = nullptr;   // page-locked [position][64 pairs]
    } dv[2];
    static constexpr int PMAX = 128;   // rows or columns of patches (1,540 pixels are 110)
    void setup(int c) {
        Dev& d = dv[c];
        if (d.made) return;
        for (cudaEvent_t* e : {&d.ready[0], &d.ready[1], &d.idle[0], &d.idle[1], &d.sent, &d.used}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        CK(cudaHostAlloc((void**) &d.cs, (size_t) PMAX * 64 * 8, cudaHostAllocPortable));
        for (int p = 0; p < PMAX; ++p)
            for (int j = 0; j < 64; ++j) {
                const double a = p * std::pow((double) base, -(j < 32 ? 4.0 * j : 4.0 * (j - 32) + 2.0) / HD_);
                d.cs[(size_t) p * 64 + (size_t) j] = make_float2((float) std::cos(a), (float) std::sin(a));
            }
        d.made = true;
    }
    static void host_room(float*& p, size_t& have, size_t n) {
        if (n <= have) return;
        if (p) CK(cudaFreeHost(p));
        CK(cudaHostAlloc((void**) &p, n * 4, cudaHostAllocPortable));
        have = n;
    }
    void mul(Dev& d, const uint8_t* b, const Mat& m, float* w32, const float* X, int T, float* Y) {
        const float one = 1.f, zero = 0.f;
        const float* W = (const float*) (b + m.off);
        if (m.q8) {
            k_vq8<<<4096, 256, 0, d.st>>>(b + m.off, (size_t) m.rows * m.cols, w32);
            W = w32;
        }
        if (cublasSgemm(d.cb, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, T, m.cols, &one, W, m.cols, X, m.cols, &zero, Y, m.rows) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("m5n: cublasSgemm failed (a picture)");
    }
    // the picture's half on card c of nc (both threads at the same time; meet(): both have come this far). pix: gy * 14 rows of gx * 14 pixels, 3 floats
    // each (normalized); out: the picture's rows, (gx / 2) (gy / 2) + gy / 2 - 1 of OUT floats; mem: need(T, P) bytes on the card
    void run(int c, int nc, const float* pix, int gx, int gy, float* out, uint8_t* mem, const std::function<void()>& meet) {
        CK(cudaSetDevice(c));
        setup(c);
        Dev& d = dv[c];
        const int P = gx * gy, my = gy / MG, y0 = my * c / nc, y1 = my * (c + 1) / nc, T = (y1 - y0) * MG * gx, t0 = y0 * MG * gx, cells = T / (MG * MG);
        size_t o = 0;
        const auto raw = [&](size_t n) { uint8_t* p = mem + o; o += (n + 255) / 256 * 256; return p; };
        const auto f = [&](size_t n) { return (float*) raw(n * 4); };
        uint8_t* wb[2] = {raw(bmax), raw(bmax)};
        float *x = f((size_t) T * D), *h = f((size_t) T * D), *q = f((size_t) T * D), *K = d.K = f((size_t) P * D), *V = d.V = f((size_t) P * D), *a = f((size_t) T * D),
              *g1 = f((size_t) T * F), *u = f((size_t) T * F);
        const int SR = chunk_rows(P);
        float *S = f((size_t) SR * P), *w32 = f(wmax);
        float2* cs = (float2*) f((size_t) PMAX * 128);
        CK(cudaMemcpyAsync(cs, d.cs, (size_t) PMAX * 64 * 8, cudaMemcpyHostToDevice, d.st));
        if (nc > 1) CK(cudaEventRecord(d.used, d.st));
        const auto fetch = [&](const Blk& B, int b) {   // a block's weights into buffer b, once its last user is through
            CK(cudaStreamWaitEvent(d.cp, d.idle[b], 0));
            CK(cudaMemcpyAsync(wb[b], ram + B.at, B.n, cudaMemcpyHostToDevice, d.cp));
            CK(cudaEventRecord(d.ready[b], d.cp));
        };
        const auto use = [&](int b) { CK(cudaStreamWaitEvent(d.st, d.ready[b], 0)); };
        const auto through = [&](int b) { CK(cudaEventRecord(d.idle[b], d.st)); };
        const auto vec = [](const uint8_t* b, const Mat& m) { return (const float*) (b + m.off); };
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
        CK(cudaMemcpyAsync(g1, d.hin, (size_t) T * PIX * 4, cudaMemcpyHostToDevice, d.st));   // (g1 is larger than the patches: 6,144 a row against 588)
        use(0);
        mul(d, wb[0], head.q, w32, g1, T, h);
        k_vnorm<<<T, 256, 0, d.st>>>(h, vec(wb[0], head.ln1), eps, x);
        through(0);
        const float sc = 1.f / std::sqrt((float) HD_), one = 1.f, zero = 0.f;
        for (int il = 0; il < nl; ++il) {
            const Blk& B = blk[(size_t) il];
            const int b = (il + 1) & 1;
            const uint8_t* w = wb[b];
            fetch(il + 1 < nl ? blk[(size_t) il + 1] : head, 1 - b);
            use(b);
            k_vnorm<<<T, 256, 0, d.st>>>(x, vec(w, B.ln1), eps, h);
            float *k = K + (size_t) t0 * D, *v = V + (size_t) t0 * D;
            mul(d, w, B.q, w32, h, T, q), mul(d, w, B.k, w32, h, T, k), mul(d, w, B.v, w32, h, T, v);
            k_vrope<<<T, 512, 0, d.st>>>(q, cs, t0, gx);
            k_vrope<<<T, 512, 0, d.st>>>(k, cs, t0, gx);
            if (nc > 1) {   // my K and V rows to the other card, once it is through with the ones of the block before
                Dev& e = dv[1 - c];
                meet();
                CK(cudaStreamWaitEvent(d.st, e.used, 0));
                const size_t n = (size_t) T * D * 4;
                CK(cudaMemcpyPeerAsync(e.K + (size_t) t0 * D, 1 - c, k, c, n, d.st));   // (without P2P the driver goes through the host, setup_x8)
                CK(cudaMemcpyPeerAsync(e.V + (size_t) t0 * D, 1 - c, v, c, n, d.st));
                CK(cudaEventRecord(d.sent, d.st));
                meet();   // (both events have been waited for by the time either is recorded again: a meeting lies between)
                CK(cudaStreamWaitEvent(d.st, e.sent, 0));
            }
            for (int i0 = 0; i0 < T; i0 += SR) {
                const int n = std::min(SR, T - i0);
                for (int hd = 0; hd < H; ++hd) {
                    const size_t ho = (size_t) hd * HD_;
                    if (cublasSgemm(d.cb, CUBLAS_OP_T, CUBLAS_OP_N, P, n, HD_, &sc, K + ho, D, q + (size_t) i0 * D + ho, D, &zero, S, P) != CUBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("m5n: cublasSgemm failed (a picture's scores)");
                    k_vsoft<<<n, 256, 0, d.st>>>(S, P);
                    if (cublasSgemm(d.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD_, n, P, &one, V + ho, D, S, P, &zero, a + (size_t) i0 * D + ho, D) != CUBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("m5n: cublasSgemm failed (a picture's sums)");
                }
            }
            if (nc > 1) CK(cudaEventRecord(d.used, d.st));
            mul(d, w, B.o, w32, a, T, h);
            k_vadd<<<4096, 256, 0, d.st>>>(x, h, (size_t) T * D);
            k_vnorm<<<T, 256, 0, d.st>>>(x, vec(w, B.ln2), eps, h);
            mul(d, w, B.gate, w32, h, T, g1), mul(d, w, B.up, w32, h, T, u);
            k_vswiglu<<<4096, 256, 0, d.st>>>(g1, u, (size_t) T * F);
            mul(d, w, B.down, w32, g1, T, h);
            k_vadd<<<4096, 256, 0, d.st>>>(x, h, (size_t) T * D);
            through(b);
        }
        const int b = (nl + 1) & 1;
        use(b);
        k_vnorm<<<T, 256, 0, d.st>>>(x, vec(wb[b], head.ln2), eps, h);
        k_vmerge<<<cells, 256, 0, d.st>>>(h, gx, g1);   // cells * 8,192 floats = T * 2,048
        mul(d, wb[b], head.k, w32, g1, cells, h);
        mul(d, wb[b], head.v, w32, h, cells, u);
        k_vgelu<<<4096, 256, 0, d.st>>>(u, (size_t) cells * OUT);
        mul(d, wb[b], head.o, w32, u, cells, a);
        host_room(d.hout, d.hout_n, (size_t) cells * OUT);
        CK(cudaMemcpyAsync(d.hout, a, (size_t) cells * OUT * 4, cudaMemcpyDeviceToHost, d.st));
        CK(cudaStreamSynchronize(d.st));
        const int cx = gx / MG;
        for (int y = y0; y < y1; ++y) {
            float* r = out + (size_t) y * (cx + 1) * OUT;
            std::memcpy(r, d.hout + (size_t) (y - y0) * cx * OUT, (size_t) cx * OUT * 4);
            if (y + 1 < my) std::memcpy(r + (size_t) cx * OUT, brk.data(), OUT * 4);
        }
    }
    static const char* bad_grid(int gx, int gy) {
        return gx < MG || gy < 2 * MG || gx > PMAX || gy > PMAX || gx % MG || gy % MG ? "a grid of patches this encoder does not take" : nullptr;
    }
    static int rows_of(int gx, int gy) { return gx / MG * (gy / MG) + gy / MG - 1; }
};
}   // namespace vit
}   // namespace m5n
