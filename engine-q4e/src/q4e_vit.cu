// q4e_vit.cu (31 Dec 2026): q4e_vit.hpp's encoder. 27 blocks of width 1,152: layer norms, 16 heads of 72 with rotary positions in 2D (every patch sees every
// patch), a GELU feed-forward part of 4,304; learned positions of a 48 x 48 grid stretched to the picture's; then 2 x 2 patches merged to one row by two
// matrices. The graph is that of llama.cpp's mtmd (tools/mtmd/models/qwen3vl.cpp, MIT), the arithmetic f32 throughout, the F16 weights widened exactly.
// The weights stay in page-locked RAM (0.9 GB) and cross PCIe a block at a time, so the picture needs only memory that is idle between two prompts:
// ~250 MB a card for 1,024 tokens.
#include "q4e_vit.hpp"
#include "gguf_min.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace q4e {
namespace {
#define VK(x)                                                                                                                       \
    do {                                                                                                                            \
        cudaError_t e_ = (x);                                                                                                       \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("q4e pictures: ") + cudaGetErrorString(e_) + " at " #x);        \
    } while (0)
// D: the width, F: the feed-forward part's, H heads of HD, patches of PS x PS pixels, positions learned on GRID x GRID, MG: the merger's width, OUT: the
// model's; at most PMAX patches a side (1,024 rows can be a strip of 2 x 2,048)
constexpr int D = 1152, F = 4304, H = 16, HD = D / H, PS = 16, PIX = PS * PS * 3, GRID = 48, MG = 4 * D, OUT = 2048, PMAX = 2048;

inline int cdiv(int a, int b) { return (a + b - 1) / b; }
// patch g of the picture (2 x 2 patches at a time, as the merger takes them): its row and column in the grid
__host__ __device__ inline void where(int g, int gx, int& py, int& px) {
    const int b = g >> 2, w = gx >> 1;
    py = 2 * (b / w) + ((g >> 1) & 1), px = 2 * (b % w) + (g & 1);
}
__device__ __forceinline__ float2 h2(uint32_t u) { return __half22float2(*reinterpret_cast<const __half2*>(&u)); }
// a staged row's place in the plane of a step's unit: turned by the unit, so that eight neighbouring lanes always meet eight different banks
__device__ __forceinline__ int swz(int row, int unit) { return (row & ~7) + ((row + unit) & 7); }
// ggml's GELU (the tanh form)
__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.f + tanhf(0.79788456080286535588f * v * (1.f + 0.044715f * v * v))); }
// a float as an int of the same order (for atomicMax) and back
__device__ __forceinline__ int f2o(float f) {
    const int b = __float_as_int(f);
    return b ^ ((b >> 31) & 0x7FFFFFFF);
}
__device__ __forceinline__ float o2f(int o) { return __int_as_float(o ^ ((o >> 31) & 0x7FFFFFFF)); }

// ---- a product: Y[t][r] = X[t] . W[r] and what follows it. A block is 128 rows x 64 patches, 32 columns a step; a lane has 8 rows x 4 patches
enum { SET, GELU, ADD, QKV, SCORE };
struct Mm {
    const void* W;    // rows of K values ldw apart, f16 or f32
    int ldw;
    const float* b;   // a value a row to add
    const float* X;
    int ldx, M, K, T;
    float *Y, *Yk, *Yv;   // QKV: rows 0 .. D - 1 to Y, then Yk, then Yv
    int ldy;
    float scale;          // SCORE: grid z is the head: W and X move on by HD, Y by T rows; mx: the greatest score of a head's row
    int* mx;
};
template <class TW, int E>
__global__ void __launch_bounds__(256, 2) k_vit_mm(const Mm p) {
    constexpr int BM = 128, BT = 64, KS = 32, U = KS / 4, RL = 8, TL = 4, WC = sizeof(TW) == 2 ? 8 : 4, WU = KS / WC, WPT = BM * WU / 256;
    __shared__ float4 sw[U][BM], sx[U][BT];
    const int tid = threadIdx.x, ni = tid & 15, ti = tid >> 4, r0 = blockIdx.x * BM, t0 = blockIdx.y * BT, z = blockIdx.z;
    const TW* W = (const TW*) p.W + (E == SCORE ? z * HD : 0);
    const float* X = p.X + (E == SCORE ? z * HD : 0);
    uint4 wv[WPT];
    float4 xv[2];
    const auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + 256 * j, r = r0 + u / WU, k = k0 + u % WU * WC;
            wv[j] = r < p.M && k < p.K ? __ldg((const uint4*) (W + (size_t) r * p.ldw + k)) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + 256 * j, t = t0 + (u >> 3), k = k0 + 4 * (u & 7);
            xv[j] = t < p.T && k < p.K ? __ldg((const float4*) (X + (size_t) t * p.ldx + k)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    float s[TL][RL] = {};
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int u = tid + 256 * j, r = u / WU, c = u % WU;
            const uint4 v = wv[j];
            if constexpr (sizeof(TW) == 2) {
                const float2 a = h2(v.x), b = h2(v.y), e = h2(v.z), f = h2(v.w);
                sw[2 * c][swz(r, 2 * c)] = make_float4(a.x, a.y, b.x, b.y);
                sw[2 * c + 1][swz(r, 2 * c + 1)] = make_float4(e.x, e.y, f.x, f.y);
            } else
                sw[c][swz(r, c)] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + 256 * j;
            sx[u & 7][swz(u >> 3, u & 7)] = xv[j];
        }
        if (k0 + KS < p.K) fetch(k0 + KS);   // the next step's values while this one's are multiplied
        __syncthreads();
        const int ue = min(U, (p.K - k0 + 3) >> 2);
        for (int c = 0; c < ue; ++c) {
            float4 x[TL];
#pragma unroll
            for (int i = 0; i < TL; ++i) x[i] = sx[c][swz(ti + 16 * i, c)];
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const float4 w = sw[c][swz(ni + 16 * r, c)];
#pragma unroll
                for (int i = 0; i < TL; ++i) {
                    float a = s[i][r];
                    a = fmaf(w.x, x[i].x, a);
                    a = fmaf(w.y, x[i].y, a);
                    a = fmaf(w.z, x[i].z, a);
                    s[i][r] = fmaf(w.w, x[i].w, a);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = t0 + ti + 16 * i;
        if (t >= p.T) continue;   // (the 16 lanes of a patch leave together)
        if constexpr (E == SCORE) {
            float* y = p.Y + ((size_t) z * p.T + t) * p.ldy;
            float m = -3.4e38f;
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const int row = r0 + ni + 16 * r;
                if (row >= p.M) continue;
                const float v = s[i][r] * p.scale;
                y[row] = v, m = fmaxf(m, v);
            }
            atomicMax(p.mx + (size_t) z * p.T + t, f2o(m));
        } else {
            float* y = E == QKV ? (r0 < D ? p.Y : r0 < 2 * D ? p.Yk - D : p.Yv - 2 * D) : p.Y;
            y += (size_t) t * p.ldy;
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const int row = r0 + ni + 16 * r;
                if (row >= p.M) continue;
                const float v = s[i][r] + p.b[row];
                if constexpr (E == GELU) y[row] = gelu(v);
                else if constexpr (E == ADD) y[row] += v;
                else y[row] = v;
            }
        }
    }
}

// ---- softmax over a head's row of P scores and the sum of the values: Y[t][72 z + d]. A block is a head (y) x 128 patches (x), 32 scores a step; a lane
// has 8 of the 72 columns x 4 patches
__global__ void __launch_bounds__(288, 2) k_vit_att(const float* __restrict__ S, const int* __restrict__ mx, const float* __restrict__ V, int P, int T, float* __restrict__ Y) {
    constexpr int NT = 288, BT = 128, KS = 32, U = KS / 4, TL = 4;
    __shared__ float4 se[U][BT], sv[KS][18];
    __shared__ float zs[U][BT];
    const int tid = threadIdx.x, di = tid % 9, ti = tid / 9, t0 = blockIdx.x * BT, z = blockIdx.y;
    S += (size_t) z * T * P, mx += (size_t) z * T, V += z * HD;
    float4 ev[4], vv[2];
    float m[4], zp[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + ((tid + NT * j) >> 3);
        m[j] = tid + NT * j < U * BT && t < T ? o2f(mx[t]) : 0.f;
    }
    const auto fetch = [&](int p0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + NT * j, t = t0 + (u >> 3), q = p0 + 4 * (u & 7);
            if (u < U * BT && t < T && q < P) ev[j] = __ldg((const float4*) (S + (size_t) t * P + q));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + NT * j, q = p0 + u / 18;
            vv[j] = q < P ? __ldg((const float4*) (V + (size_t) q * D + 4 * (u % 18))) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    float4 a[TL][2];
#pragma unroll
    for (int i = 0; i < TL; ++i) a[i][0] = a[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
    fetch(0);
    for (int p0 = 0; p0 < P; p0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + NT * j, r = u >> 3, c = u & 7;
            if (u >= U * BT) continue;
            float4 e = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < T && p0 + 4 * c < P) {
                e = make_float4(expf(ev[j].x - m[j]), expf(ev[j].y - m[j]), expf(ev[j].z - m[j]), expf(ev[j].w - m[j]));
                zp[j] += (e.x + e.y) + (e.z + e.w);
            }
            se[c][swz(r, c)] = e;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) sv[(tid + NT * j) / 18][(tid + NT * j) % 18] = vv[j];
        if (p0 + KS < P) fetch(p0 + KS);
        __syncthreads();
        const int ue = min(U, (P - p0 + 3) >> 2);
        for (int c = 0; c < ue; ++c) {
            float4 e[TL];
#pragma unroll
            for (int i = 0; i < TL; ++i) e[i] = se[c][swz(ti + 32 * i, c)];
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float4 v = sv[4 * c + q][di + 9 * j];
#pragma unroll
                    for (int i = 0; i < TL; ++i) {
                        const float w = q == 0 ? e[i].x : q == 1 ? e[i].y : q == 2 ? e[i].z : e[i].w;
                        a[i][j].x = fmaf(w, v.x, a[i][j].x);
                        a[i][j].y = fmaf(w, v.y, a[i][j].y);
                        a[i][j].z = fmaf(w, v.z, a[i][j].z);
                        a[i][j].w = fmaf(w, v.w, a[i][j].w);
                    }
                }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (tid + NT * j < U * BT) zs[(tid + NT * j) & 7][(tid + NT * j) >> 3] = zp[j];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int r = ti + 32 * i;
        if (t0 + r >= T) continue;
        float g = 0.f;
#pragma unroll
        for (int c = 0; c < U; ++c) g += zs[c][r];
        g = 1.f / g;
#pragma unroll
        for (int j = 0; j < 2; ++j)
            *(float4*) (Y + (size_t) (t0 + r) * D + z * HD + 4 * (di + 9 * j)) = make_float4(a[i][j].x * g, a[i][j].y * g, a[i][j].z * g, a[i][j].w * g);
    }
}

// ---- a row a block: the small steps
__device__ __forceinline__ float sum288(float* s, float a) {   // over a block's 288 lanes (s: 9 floats shared)
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = a;
    __syncthreads();
    a = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + s[8];
    __syncthreads();
    return a;
}
__global__ void __launch_bounds__(288) k_vit_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float eps, float* __restrict__ y) {
    __shared__ float s[9];
    const size_t o = (size_t) blockIdx.x * D + 4 * threadIdx.x;
    float4 v = *(const float4*) (x + o);
    const float4 g = *(const float4*) (w + 4 * threadIdx.x), c = *(const float4*) (b + 4 * threadIdx.x);
    const float m = sum288(s, (v.x + v.y) + (v.z + v.w)) / D;
    v.x -= m, v.y -= m, v.z -= m, v.w -= m;
    const float r = 1.f / sqrtf(sum288(s, (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w)) / D + eps);
    *(float4*) (y + o) = make_float4(v.x * r * g.x + c.x, v.y * r * g.y + c.y, v.z * r * g.z + c.z, v.w * r * g.w + c.w);
}
// rotary positions: pairs i and i + 36 of a head's 72 turn with the patch's row (i < 18) or column; cs[position][18]
__global__ void __launch_bounds__(288) k_vit_rope(float* __restrict__ q, float* __restrict__ k, const float2* __restrict__ cs, int gx, int g0) {
    int py, px;
    where(g0 + blockIdx.x, gx, py, px);
    q += (size_t) blockIdx.x * D, k += (size_t) blockIdx.x * D;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = threadIdx.x + 288 * j, i = n % (HD / 2), o = n / (HD / 2) * HD + i;
        const float2 c = cs[(i < HD / 4 ? py : px) * (HD / 4) + i % (HD / 4)];
        const float q0 = q[o], q1 = q[o + HD / 2], k0 = k[o], k1 = k[o + HD / 2];
        q[o] = q0 * c.x - q1 * c.y, q[o + HD / 2] = q0 * c.y + q1 * c.x;
        k[o] = k0 * c.x - k1 * c.y, k[o + HD / 2] = k0 * c.y + k1 * c.x;
    }
}
// a patch's pixels as the encoder reads them: [channel][y][x], (v / 255 - mean) / std with 0.5 for both
__global__ void __launch_bounds__(256) k_vit_patch(const uint8_t* __restrict__ rgb, int gx, int g0, float* __restrict__ x) {
    int py, px;
    where(g0 + blockIdx.x, gx, py, px);
    const uint8_t* s = rgb + ((size_t) (py * PS + (threadIdx.x >> 4)) * gx * PS + px * PS + (threadIdx.x & 15)) * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) x[(size_t) blockIdx.x * PIX + 256 * c + threadIdx.x] = ((float) s[c] / 255.f - 0.5f) / 0.5f;
}
// x += the learned positions, stretched from GRID x GRID to the picture's grid (bilinear, corners on corners)
__global__ void __launch_bounds__(288) k_vit_pos(const float* __restrict__ tab, int gx, int gy, int g0, float* __restrict__ x) {
    int py, px;
    where(g0 + blockIdx.x, gx, py, px);
    const float y = (float) py / ((float) (gy - 1) / (GRID - 1)), z = (float) px / ((float) (gx - 1) / (GRID - 1));
    const int y0 = min((int) floorf(y), GRID - 1), z0 = min((int) floorf(z), GRID - 1), y1 = min(y0 + 1, GRID - 1), z1 = min(z0 + 1, GRID - 1);
    const float fy = fmaxf(0.f, fminf(y - y0, 1.f)), fz = fmaxf(0.f, fminf(z - z0, 1.f));
    x += (size_t) blockIdx.x * D;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + 288 * j;
        const float a = tab[(size_t) (y0 * GRID + z0) * D + i], b = tab[(size_t) (y0 * GRID + z1) * D + i], c = tab[(size_t) (y1 * GRID + z0) * D + i],
                    d = tab[(size_t) (y1 * GRID + z1) * D + i];
        x[i] += a * (1 - fz) * (1 - fy) + b * fz * (1 - fy) + c * (1 - fz) * fy + d * fz * fy;
    }
}

// ---- the weights: pieces that cross PCIe one after the other: [patches, positions], the blocks, the merger's two matrices
struct Piece {
    size_t at = 0, n = 0;   // in the page-locked RAM
    size_t ln1w = 0, ln1b = 0, qkv = 0, qkvb = 0, o = 0, ob = 0, ln2w = 0, ln2b = 0, up = 0, upb = 0, down = 0, downb = 0;   // offsets in the piece
};
}   // namespace

struct Vit::Impl {
    GgufMin g;
    int nl = 0;
    float eps = 1e-6f;
    std::vector<Piece> pc;   // 0: ln1w = the patches' matrix (f32), ln1b = its bias, qkv = the positions; 1 .. nl: the blocks; nl + 1: ln1w / ln1b the last norm,
                             // qkv / qkvb the merger's first matrix; nl + 2: o / ob its second
    std::vector<std::pair<const GTensor*, size_t>> parts;
    uint8_t* ram = nullptr;
    size_t ram_n = 0;
    static constexpr size_t PMAXB = (size_t) (MG * MG * 2 + 3 * MG * 4 + 1024);   // the largest piece: the merger's first matrix with the norm
    struct Ev {
        cudaEvent_t ready[2]{}, idle[2]{}, sent{}, used{};
        bool made = false;
    } ev[2];
    float2 cs[PMAX * (HD / 4)];

    explicit Impl(const std::string& path) : g(path) {
        const auto want = [&](const char* k, int64_t v) {
            if (!g.has(k) || g.i(k) != v) throw std::runtime_error("q4e pictures: " + path + ": " + k + " is not " + std::to_string(v));
        };
        if (!g.has("clip.projector_type") || g.s("clip.projector_type") != "qwen3vl_merger") throw std::runtime_error("q4e pictures: " + path + " is not this model's picture encoder");
        want("clip.vision.embedding_length", D), want("clip.vision.feed_forward_length", F), want("clip.vision.attention.head_count", H), want("clip.vision.patch_size", PS);
        want("clip.vision.spatial_merge_size", 2), want("clip.vision.projection_dim", OUT);
        nl = (int) g.i("clip.vision.block_count");
        eps = (float) g.f("clip.vision.attention.layer_norm_epsilon");
        if (g.has("clip.vision.is_deepstack_layers"))
            for (const int64_t x : g.ia("clip.vision.is_deepstack_layers"))
                if (x) throw std::runtime_error("q4e pictures: " + path + " has deepstack layers");
        pc.resize((size_t) nl + 3);
        Piece* B = nullptr;
        const auto room = [&](size_t n) { const size_t o = B->n; B->n += (n + 255) / 256 * 256; return o; };
        const auto add = [&](const std::string& name, uint32_t type, int64_t n) {
            const GTensor& t = g.t(name);
            if (t.type != type || t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] != n) throw std::runtime_error("q4e pictures: " + name + "'s shape or type");
            const size_t o = room(t.nbytes);
            parts.push_back({&t, ram_n + o});
            return o;
        };
        const auto open = [&](int i) { B = &pc[(size_t) i], B->at = ram_n; };
        const auto close = [&] { ram_n += B->n; };
        open(0);
        B->ln1w = room((size_t) D * PIX * 4);   // both matrices of the patches (a still picture is two equal frames): their sum, made by load()
        B->ln1b = add("v.patch_embd.bias", G_F32, D), B->qkv = add("v.position_embd.weight", G_F32, (int64_t) D * GRID * GRID);
        for (const char* n : {"v.patch_embd.weight", "v.patch_embd.weight.1"})
            if (g.t(n).type != G_F16 || g.t(n).nbytes != (size_t) D * PIX * 2) throw std::runtime_error(std::string("q4e pictures: ") + n + "'s shape or type");
        close();
        for (int il = 0; il < nl; ++il) {
            open(il + 1);
            const std::string p = "v.blk." + std::to_string(il) + ".";
            B->ln1w = add(p + "ln1.weight", G_F32, D), B->ln1b = add(p + "ln1.bias", G_F32, D);
            B->qkv = add(p + "attn_qkv.weight", G_F16, (int64_t) 3 * D * D), B->qkvb = add(p + "attn_qkv.bias", G_F32, 3 * D);
            B->o = add(p + "attn_out.weight", G_F16, (int64_t) D * D), B->ob = add(p + "attn_out.bias", G_F32, D);
            B->ln2w = add(p + "ln2.weight", G_F32, D), B->ln2b = add(p + "ln2.bias", G_F32, D);
            B->up = add(p + "ffn_up.weight", G_F16, (int64_t) F * D), B->upb = add(p + "ffn_up.bias", G_F32, F);
            B->down = add(p + "ffn_down.weight", G_F16, (int64_t) F * D), B->downb = add(p + "ffn_down.bias", G_F32, D);
            close();
        }
        open(nl + 1);
        B->ln1w = add("v.post_ln.weight", G_F32, D), B->ln1b = add("v.post_ln.bias", G_F32, D);
        B->qkv = add("mm.0.weight", G_F16, (int64_t) MG * MG), B->qkvb = add("mm.0.bias", G_F32, MG);
        close();
        open(nl + 2);
        B->o = add("mm.2.weight", G_F16, (int64_t) OUT * MG), B->ob = add("mm.2.bias", G_F32, OUT);
        close();
        for (const Piece& q : pc)
            if (q.n > PMAXB) throw std::runtime_error("q4e pictures: a piece of the weights is larger than expected");
        for (int p = 0; p < PMAX; ++p)
            for (int j = 0; j < HD / 4; ++j) {
                const double a = p * std::pow(10000.0, -2.0 * j / (HD / 2));
                cs[p * (HD / 4) + j] = make_float2((float) std::cos(a), (float) std::sin(a));
            }
    }
    ~Impl() {
        if (ram) cudaFreeHost(ram);
    }
    void load() {
        if (ram) return;
        uint8_t* r = nullptr;
        VK(cudaHostAlloc((void**) &r, ram_n, cudaHostAllocPortable));
        std::vector<std::thread> th;
        const size_t n = parts.size(), nt = 8;
        for (size_t i = 0; i < nt; ++i)
            th.emplace_back([&, i] {
                for (size_t j = i; j < n; j += nt) std::memcpy(r + parts[j].second, parts[j].first->data, parts[j].first->nbytes);
            });
        for (std::thread& t : th) t.join();
        const __half *a = (const __half*) g.t("v.patch_embd.weight").data, *b = (const __half*) g.t("v.patch_embd.weight.1").data;
        float* w = (float*) (r + pc[0].at + pc[0].ln1w);
        for (size_t i = 0; i < (size_t) D * PIX; ++i) w[i] = __half2float(a[i]) + __half2float(b[i]);
        ram = r;
    }
};

Vit::Vit(const std::string& mmproj) : p(new Impl(mmproj)) {}
Vit::~Vit() = default;
void Vit::load() { p->load(); }
bool Vit::loaded() const { return p->ram != nullptr; }
size_t Vit::ram_bytes() const { return p->ram_n; }
int Vit::width() { return OUT; }
const char* Vit::bad_grid(int gx, int gy) { return gx < 2 || gy < 2 || gx > PMAX || gy > PMAX || gx % 2 || gy % 2 ? "a grid of patches this encoder does not take" : nullptr; }

namespace {
size_t up256(size_t n) { return (n + 255) / 256 * 256; }
int half_rows(int gy, int nc, int c) { return gy / 2 * c / nc; }   // card c starts at this row of 2 x 2 patches
int cards_for(int gy, int nc) { return gy / 2 < nc ? 1 : nc; }     // (a strip of one such row stays on one card)
// the buffers of a card's part (T of P patches) without the scores
size_t fixed_bytes(size_t T, size_t P, size_t pieces) {
    return pieces + up256(PMAX * (HD / 4) * 8) + 3 * up256(T * D * 4) + 2 * up256(P * D * 4) + up256(T * F * 4);
}
size_t score_bytes(size_t n, size_t P) { return up256((size_t) H * n * P * 4) + up256((size_t) H * n * 4); }
}   // namespace
size_t Vit::need(int gx, int gy, int cards) {
    cards = cards_for(gy, cards);
    const size_t P = (size_t) gx * gy, T = cards == 1 ? P : (size_t) (gy / 2 - half_rows(gy, 2, 1)) * 2 * gx;
    return fixed_bytes(T, P, 2 * Impl::PMAXB) + score_bytes(std::min<size_t>(T, 128), P);
}

void Vit::run(const Card* k, int nc, const uint8_t* rgb, int gx, int gy, float* out) {
    if (const char* why = bad_grid(gx, gy)) throw std::runtime_error(std::string("q4e pictures: ") + why);
    if (nc != 1 && nc != 2) throw std::runtime_error("q4e pictures: one or two cards");
    nc = cards_for(gy, nc);
    load();
    const Impl& I = *p;
    const int P = gx * gy;
    struct Part {
        int T, g0, sr;   // patches g0 .. g0 + T - 1 are this card's; sr: its patches' scores at a time
        char* wb[2];
        float2* cs;
        float *x, *h, *q, *K, *V, *f, *S;
        int* mx;
    } c[2];
    for (int i = 0; i < nc; ++i) {
        VK(cudaSetDevice(k[i].dev));
        Impl::Ev& e = p->ev[i];
        if (!e.made) {
            for (cudaEvent_t* v : {&e.ready[0], &e.ready[1], &e.idle[0], &e.idle[1], &e.sent, &e.used}) VK(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
            e.made = true;
        }
        Part& a = c[i];
        a.g0 = half_rows(gy, nc, i) * 2 * gx, a.T = half_rows(gy, nc, i + 1) * 2 * gx - a.g0;
        char* m = k[i].mem;
        const auto get = [&](size_t n) { char* r = m; m += up256(n); return r; };
        const size_t fixed = fixed_bytes((size_t) a.T, (size_t) P, 2 * Impl::PMAXB);
        a.sr = std::min(a.T, 128);
        if (fixed + score_bytes((size_t) a.sr, (size_t) P) > k[i].bytes) throw std::runtime_error("q4e pictures: the picture needs more memory than the card can lend");
        // the scores in up to 128 MB
        for (int n; (n = std::min(a.T, a.sr + 128)) > a.sr && score_bytes((size_t) n, (size_t) P) <= std::min(k[i].bytes - fixed, (size_t) 128 << 20);) a.sr = n;
        a.wb[0] = get(Impl::PMAXB), a.wb[1] = get(Impl::PMAXB);
        a.cs = (float2*) get(PMAX * (HD / 4) * 8);
        a.x = (float*) get((size_t) a.T * D * 4), a.h = (float*) get((size_t) a.T * D * 4), a.q = (float*) get((size_t) a.T * D * 4);
        a.K = (float*) get((size_t) P * D * 4), a.V = (float*) get((size_t) P * D * 4), a.f = (float*) get((size_t) a.T * F * 4);
        a.S = (float*) get((size_t) H * a.sr * P * 4), a.mx = (int*) get((size_t) H * a.sr * 4);
    }
    // piece j into buffer b of card i once the buffer's last user is through; wait / through: the work's side of it
    const auto fetch = [&](int i, int j, int b) {
        VK(cudaStreamWaitEvent(k[i].cp, p->ev[i].idle[b], 0));
        VK(cudaMemcpyAsync(c[i].wb[b], I.ram + I.pc[(size_t) j].at, I.pc[(size_t) j].n, cudaMemcpyHostToDevice, k[i].cp));
        VK(cudaEventRecord(p->ev[i].ready[b], k[i].cp));
    };
    const auto wait = [&](int i, int b) { VK(cudaStreamWaitEvent(k[i].st, p->ev[i].ready[b], 0)); };
    const auto through = [&](int i, int b) { VK(cudaEventRecord(p->ev[i].idle[b], k[i].st)); };
    const auto grid = [](int M, int T, int z = 1) { return dim3((unsigned) cdiv(M, 128), (unsigned) cdiv(T, 64), (unsigned) z); };
    const auto mm = [&](const char* w, size_t W, size_t b, int M, int K, const float* X, int T, float* Y, int ldy) {
        Mm a{};
        a.W = w + W, a.ldw = K, a.b = (const float*) (w + b), a.X = X, a.ldx = K, a.M = M, a.K = K, a.T = T, a.Y = Y, a.ldy = ldy;
        return a;
    };
    const auto fl = [](const char* w, size_t o) { return (const float*) (w + o); };
    for (int i = 0; i < nc; ++i) {
        VK(cudaSetDevice(k[i].dev));
        const cudaStream_t st = k[i].st;
        Part& a = c[i];
        if (nc > 1) VK(cudaEventRecord(p->ev[i].used, st));   // (nobody reads this card's keys and values yet)
        through(i, 0), through(i, 1);
        fetch(i, 0, 0), fetch(i, 1, 1);
        VK(cudaMemcpyAsync(a.cs, I.cs, sizeof I.cs, cudaMemcpyHostToDevice, st));
        VK(cudaMemcpyAsync(a.f, rgb, (size_t) P * PIX, cudaMemcpyHostToDevice, st));   // (pageable: copied out of rgb before the call returns)
        const Piece& B = I.pc[0];
        const char* w = a.wb[0];
        wait(i, 0);
        k_vit_patch<<<(unsigned) a.T, 256, 0, st>>>((const uint8_t*) a.f, gx, a.g0, a.h);
        k_vit_mm<float, SET><<<grid(D, a.T), 256, 0, st>>>(mm(w, B.ln1w, B.ln1b, D, PIX, a.h, a.T, a.x, D));
        k_vit_pos<<<(unsigned) a.T, 288, 0, st>>>(fl(w, B.qkv), gx, gy, a.g0, a.x);
        through(i, 0);
        VK(cudaGetLastError());
    }
    for (int il = 0; il < I.nl; ++il) {
        const Piece& B = I.pc[(size_t) il + 1];
        const int b = (il + 1) & 1;
        for (int i = 0; i < nc; ++i) {
            VK(cudaSetDevice(k[i].dev));
            const cudaStream_t st = k[i].st;
            Part& a = c[i];
            const char* w = a.wb[b];
            fetch(i, il + 2, 1 - b);
            wait(i, b);
            float *K = a.K + (size_t) a.g0 * D, *V = a.V + (size_t) a.g0 * D;
            k_vit_norm<<<(unsigned) a.T, 288, 0, st>>>(a.x, fl(w, B.ln1w), fl(w, B.ln1b), I.eps, a.h);
            Mm m = mm(w, B.qkv, B.qkvb, 3 * D, D, a.h, a.T, a.q, D);
            m.Yk = K, m.Yv = V;
            k_vit_mm<__half, QKV><<<grid(3 * D, a.T), 256, 0, st>>>(m);
            k_vit_rope<<<(unsigned) a.T, 288, 0, st>>>(a.q, K, a.cs, gx, a.g0);
            VK(cudaGetLastError());
            if (nc > 1) {   // my patches' keys and values to the other card, once it is through with those of the block before
                const Part& o = c[1 - i];
                const size_t n = (size_t) a.T * D * 4, at = (size_t) a.g0 * D;
                VK(cudaStreamWaitEvent(st, p->ev[1 - i].used, 0));
                VK(cudaMemcpyPeerAsync(o.K + at, k[1 - i].dev, K, k[i].dev, n, st));   // (cards without P2P: the driver goes through the host)
                VK(cudaMemcpyPeerAsync(o.V + at, k[1 - i].dev, V, k[i].dev, n, st));
                VK(cudaEventRecord(p->ev[i].sent, st));
            }
        }
        for (int i = 0; i < nc; ++i) {
            VK(cudaSetDevice(k[i].dev));
            const cudaStream_t st = k[i].st;
            Part& a = c[i];
            const char* w = a.wb[b];
            if (nc > 1) VK(cudaStreamWaitEvent(st, p->ev[1 - i].sent, 0));
            for (int t = 0; t < a.T; t += a.sr) {
                const int n = std::min(a.sr, a.T - t);
                Mm m{};
                m.W = a.K, m.ldw = D, m.X = a.q + (size_t) t * D, m.ldx = D, m.M = P, m.K = HD, m.T = n, m.Y = a.S, m.ldy = P, m.scale = 1.f / std::sqrt((float) HD), m.mx = a.mx;
                VK(cudaMemsetAsync(a.mx, 0x80, (size_t) H * n * 4, st));   // (as an ordered int: -3.4e38)
                k_vit_mm<float, SCORE><<<grid(P, n, H), 256, 0, st>>>(m);
                k_vit_att<<<dim3((unsigned) cdiv(n, 128), H), 288, 0, st>>>(a.S, a.mx, a.V, P, n, a.h + (size_t) t * D);
            }
            if (nc > 1) VK(cudaEventRecord(p->ev[i].used, st));
            k_vit_mm<__half, ADD><<<grid(D, a.T), 256, 0, st>>>(mm(w, B.o, B.ob, D, D, a.h, a.T, a.x, D));
            k_vit_norm<<<(unsigned) a.T, 288, 0, st>>>(a.x, fl(w, B.ln2w), fl(w, B.ln2b), I.eps, a.h);
            k_vit_mm<__half, GELU><<<grid(F, a.T), 256, 0, st>>>(mm(w, B.up, B.upb, F, D, a.h, a.T, a.f, F));
            k_vit_mm<__half, ADD><<<grid(D, a.T), 256, 0, st>>>(mm(w, B.down, B.downb, D, F, a.f, a.T, a.x, D));
            through(i, b);
            VK(cudaGetLastError());
        }
    }
    const int b = (I.nl + 1) & 1;
    for (int i = 0; i < nc; ++i) {
        VK(cudaSetDevice(k[i].dev));
        const cudaStream_t st = k[i].st;
        Part& a = c[i];
        const Piece &B = I.pc[(size_t) I.nl + 1], &C = I.pc[(size_t) I.nl + 2];
        const int n = a.T / 4;
        fetch(i, I.nl + 2, 1 - b);
        wait(i, b);
        k_vit_norm<<<(unsigned) a.T, 288, 0, st>>>(a.x, fl(a.wb[b], B.ln1w), fl(a.wb[b], B.ln1b), I.eps, a.h);
        k_vit_mm<__half, GELU><<<grid(MG, n), 256, 0, st>>>(mm(a.wb[b], B.qkv, B.qkvb, MG, MG, a.h, n, a.f, MG));   // (four patches' rows on end are the merger's one)
        through(i, b);
        wait(i, 1 - b);
        k_vit_mm<__half, SET><<<grid(OUT, n), 256, 0, st>>>(mm(a.wb[1 - b], C.o, C.ob, OUT, MG, a.f, n, a.h, OUT));
        through(i, 1 - b);
        VK(cudaGetLastError());
    }
    for (int i = 0; i < nc; ++i) {
        VK(cudaSetDevice(k[i].dev));
        VK(cudaMemcpyAsync(out + (size_t) c[i].g0 / 4 * OUT, c[i].h, (size_t) c[i].T / 4 * OUT * 4, cudaMemcpyDeviceToHost, k[i].st));
        VK(cudaStreamSynchronize(k[i].st));
        VK(cudaStreamSynchronize(k[i].cp));
    }
}
}   // namespace q4e
