// q4e_turbo.cuh (27 Dec 2026, 404 Engine): decode kernels made anew for the P100. NOT the old kernels' bits where it says so.
#pragma once
#include "q4e_win.cuh"
namespace q4e {
// k_w_gdn with two threads a state column (rows 0..63 and 64..127, neighbouring lanes): all rows in registers, chains half as long, one barrier for the
// q / k norms instead of five, the norms applied to the sums instead of to every element. The sums are added in another order: not k_w_gdn's bits.
template <int TT>
__global__ void __launch_bounds__(256) k_w_gdn2(const float* __restrict__ qkvz, int ldq, const float* __restrict__ cw, float* __restrict__ cst, float* __restrict__ csnap,
                                                float* __restrict__ S_, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, const float* __restrict__ nw,
                                                float* __restrict__ o, int nvh, float eps, float* __restrict__ snap, const int* __restrict__ psnap) {
    const bool sn = psnap[0];
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b = lane & 1, j = (warp << 4) | (lane >> 1), kh = h % (nvh / 2);
    const bool own_qk = h < nvh / 2;
    const int ch[3] = {kh * 128 + j, 1024 + kh * 128 + j, 2048 + h * 128 + j};
    __shared__ __align__(16) float ks[136], qs[136], wa[2][8], wo[8];   // ks / qs: rows 64.. 4 floats on (the two halves' 16-byte reads in different banks)
    float* Sh = S_ + (size_t) h * 128 * 128 + (size_t) b * 64 * 128 + j;
    float S[64], st[3][3], cwv[3][4], in[TT][4], be[TT], al[TT];
#pragma unroll
    for (int i = 0; i < 64; ++i) S[i] = Sh[i * 128];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
#pragma unroll
        for (int e = 0; e < 3; ++e) st[u][e] = cst[3 * ch[u] + e];
        const float4 c = *(const float4*) (cw + 4 * ch[u]);
        cwv[u][0] = c.x, cwv[u][1] = c.y, cwv[u][2] = c.z, cwv[u][3] = c.w;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* q = qkvz + (size_t) t * ldq;
#pragma unroll
        for (int u = 0; u < 3; ++u) in[t][u] = q[ch[u]];
        in[t][3] = q[4096 + h * 128 + j], be[t] = q[6144 + h], al[t] = q[6144 + nvh + h];
    }
    const float dtb = dt_bias[h], sa = ssm_a[h], nwj = nw[j];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float cv[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float v = in[t][u];
            cv[u] = silu(cwv[u][0] * st[u][0] + cwv[u][1] * st[u][1] + cwv[u][2] * st[u][2] + cwv[u][3] * v);
            st[u][0] = st[u][1], st[u][1] = st[u][2], st[u][2] = v;
            if (sn && b == 0 && t < TT - 1 && (u == 2 || own_qk)) {
                float* sp = csnap + (size_t) t * 3 * 4096 + 3 * ch[u];
                sp[0] = st[u][0], sp[1] = st[u][1], sp[2] = st[u][2];
            }
        }
        // lanes b = 0 add q's squares, b = 1 k's: one run of shuffles for both
        float a = b ? cv[1] * cv[1] : cv[0] * cv[0];
#pragma unroll
        for (int d = 16; d > 1; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
        if (lane < 2) wa[b][warp] = a;
        if (b) ks[j + 4 * (j >> 6)] = cv[1];
        else qs[j + 4 * (j >> 6)] = cv[0];
        __syncthreads();
        const float4 a0 = *(const float4*) &wa[0][0], a1 = *(const float4*) &wa[0][4], b0 = *(const float4*) &wa[1][0], b1 = *(const float4*) &wa[1][4];
        const float rq = rsqrtf(((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w)) + eps), rk = rsqrtf(((b0.x + b0.y) + (b0.z + b0.w)) + ((b1.x + b1.y) + (b1.z + b1.w)) + eps);
        const float x = al[t] + dtb, sp = x > 20.f ? x : log1pf(__expf(x)), g = __expf(sp * sa);
        const float4 *kp = (const float4*) (ks + 68 * b), *qp = (const float4*) (qs + 68 * b);
        float kv[64], s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;   // 4 chains a thread
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float4 k4 = kp[i >> 2];
            kv[i] = k4.x, kv[i + 1] = k4.y, kv[i + 2] = k4.z, kv[i + 3] = k4.w;
            S[i] *= g, S[i + 1] *= g, S[i + 2] *= g, S[i + 3] *= g;
            s0 += S[i] * k4.x, s1 += S[i + 1] * k4.y, s2 += S[i + 2] * k4.z, s3 += S[i + 3] * k4.w;
        }
        float sk = (s0 + s1) + (s2 + s3);
        sk += __shfl_xor_sync(0xffffffffu, sk, 1);
        const float dlt = (cv[2] - rk * sk) * sigm(be[t]) * rk;
        s0 = s1 = s2 = s3 = 0.f;
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float4 q4 = qp[i >> 2];
            S[i] += kv[i] * dlt, S[i + 1] += kv[i + 1] * dlt, S[i + 2] += kv[i + 2] * dlt, S[i + 3] += kv[i + 3] * dlt;
            s0 += S[i] * q4.x, s1 += S[i + 1] * q4.y, s2 += S[i + 2] * q4.z, s3 += S[i + 3] * q4.w;
        }
        float sq = (s0 + s1) + (s2 + s3);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float ov = rq * sq * 0.08838834764831845f;
        float ss = ov * ov;
#pragma unroll
        for (int d = 16; d > 1; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        if (lane == 0) wo[warp] = ss;
        __syncthreads();
        const float4 w0 = *(const float4*) &wo[0], w1 = *(const float4*) &wo[4];
        ss = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
        if (b == 0) o[t * 2048 + h * 128 + j] = ov * rsqrtf(ss / 128.f + eps) * nwj * sigm(in[t][3]);
        if (sn && t < TT - 1) {
            float* sp = snap + (size_t) t * nvh * 128 * 128 + (size_t) h * 128 * 128 + (size_t) b * 64 * 128 + j;
#pragma unroll
            for (int i = 0; i < 64; ++i) sp[i * 128] = S[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) Sh[i * 128] = S[i];
    if (b == 0)
#pragma unroll
        for (int u = 0; u < 3; ++u)
            if (u == 2 || own_qk)
#pragma unroll
                for (int e = 0; e < 3; ++e) cst[3 * ch[u] + e] = st[u][e];
}
template <int T, class C>
inline void turbo_gdn_cands(cudaStream_t st, C& cand, const float* qk, int ldq, const float* cw, float* cst, float* csnap, float* S, const float* dt, const float* sa, const float* nw,
                            float* o, int nvh, float eps, float* snap, const int* on) {
    cand("gdn2", [=] { k_w_gdn2<T><<<16, 256, 0, st>>>(qk, ldq, cw, cst, csnap, S, dt, sa, nw, o, nvh, eps, snap, on); });
}
// k_router_sh's work and its bits (windows of up to 3 tokens: router logits, top 8 and weights, the shared expert's gate | up and swiglu) with less code
// for a P100 to fetch: a kernel's straight code costs ~0.3 us a KB when it runs once (bench/mb_icache.cu), and k_router_sh<3> is 31 KB.
//   constant strides: every staging load and store is one register and an immediate (before: a multiply-add chain each);
//   PICK: the eight picks in one loop: the warp's maximum moves the value alone, its place comes from the lanes that hold it (equal values:
//   the lowest index, as before);
//   UJ: the shared rows' four chunks as a loop of UJ at a time, the weights still loaded together and moved down (4: straight code)
template <int TT, bool B16, bool PICK, int UJ>
__global__ void __launch_bounds__(256) k_router_t(const void* __restrict__ W, const float* __restrict__ X, float* Y, unsigned* cnt, int* __restrict__ sel,
                                                   float* __restrict__ wsel, const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ hsh) {
    constexpr int KK = 2048, KP = KK + KK / 8, NC = KK / 512, M = 257, RB = (M + 7) / 8, FH = 256;
    extern __shared__ float xsd[];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {   // x of every token, 4 floats of padding after 32: chunk halves h of 1024 columns, thread e's 4 floats
        const float4* g = (const float4*) X + tid;
        float4* sx = (float4*) (xsd + 4 * tid + 4 * (tid >> 3));
        float4 v[TT][2];
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t][0] = g[t * 512], v[t][1] = g[t * 512 + 256];
#pragma unroll
        for (int t = 0; t < TT; ++t) sx[t * (KP / 4)] = v[t][0], sx[t * (KP / 4) + (1024 + 128) / 4] = v[t][1];
    }
    if ((int) blockIdx.x >= RB) {
        const int i = (blockIdx.x - RB) * 8 + warp;
        int4 w[2][NC];
        float sc[2][NC];
        const int4* wq = (const int4*) (q + (size_t) i * KK) + lane;
        const __half* dq = d + (size_t) i * (KK >> 5) + (lane >> 1);
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int j = 0; j < NC; ++j) w[g][j] = __ldg(wq + g * (FH * KK / 16) + 32 * j), sc[g][j] = __half2float(dq[g * FH * (KK >> 5) + 16 * j]);
        __syncthreads();
        float a[2][TT];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[g][t] = 0.f;
        const float* xb = xsd + 16 * lane + 4 * (lane >> 1);
#pragma unroll 1
        for (int jj = 0; jj < NC; jj += UJ, xb += 576 * UJ) {
#pragma unroll
            for (int j = 0; j < UJ; ++j) {
                float wf[2][16];
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t u[4] = {(uint32_t) w[g][j].x, (uint32_t) w[g][j].y, (uint32_t) w[g][j].z, (uint32_t) w[g][j].w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 f = s8x4(u[k]);
                        wf[g][4 * k] = f.x, wf[g][4 * k + 1] = f.y, wf[g][4 * k + 2] = f.z, wf[g][4 * k + 3] = f.w;
                    }
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float xv[16];
#pragma unroll
                    for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + 576 * j + t * KP + v);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        float s = 0.f;
#pragma unroll
                        for (int v = 0; v < 16; ++v) s += wf[g][v] * xv[v];
                        a[g][t] += sc[g][j] * s;
                    }
                }
            }
            if (UJ < NC)   // the chunks to come move down
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int j = 0; j + UJ < NC; ++j) w[g][j] = w[g][j + UJ], sc[g][j] = sc[g][j + UJ];
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float sg = warp_sum(a[0][t]), su = warp_sum(a[1][t]);
            if (lane == 0) {
                const float gv = 0.f + 1.f * 1.f * sg, uv = 0.f + 1.f * 1.f * su;
                hsh[t * FH + i] = silu(gv) * uv;
            }
        }
        return;
    }
    const int r = blockIdx.x * 8 + warp;
    float4 wv[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (r < M) wv[c][u] = B16 ? bf4(__ldg((const uint2*) W + (size_t) r * (KK / 4) + lane + 128 * c + 32 * u)) : __ldg((const float4*) W + (size_t) r * (KK / 4) + lane + 128 * c + 32 * u);
    __syncthreads();
    if (r < M) {
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        const float* xb = xsd + 4 * lane + 4 * (lane >> 3);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float4 x0[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xb + t * KP + 576 * c + 144 * u);
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < 4; ++u) s += wv[c][u].x * x0[u].x + wv[c][u].y * x0[u].y + wv[c][u].z * x0[u].z + wv[c][u].w * x0[u].w;
                a[t] += s;
            }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(a[t]);
            if (lane == 0) Y[t * M + r] = s;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt, 1u) == (unsigned) RB - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp < TT) {   // (TT <= 8) k_route3's picks
        const int t = warp;
        const float* lg = Y + t * M + lane;
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __ldcg(lg + 32 * j);
            mx = fmaxf(mx, v[j]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        float ws = 0.f, pv = 0.f;
        int pi = 0;
        if (PICK) {
#pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                const float lm = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
                float m = lm;
#pragma unroll
                for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                int id = 1024;   // this lane's lowest place of the maximum
#pragma unroll
                for (int j = 7; j >= 0; --j)
                    if (v[j] == m) id = lane + 32 * j;
                const unsigned hit = __ballot_sync(0xffffffffu, lm == m);
                if (hit & (hit - 1)) {   // several lanes hold it: the lowest index
#pragma unroll 1
                    for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
                } else {
                    id = __shfl_sync(0xffffffffu, id, __ffs(hit) - 1);
                }
                ws += m;
                if (lane == k) pv = m, pi = id;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (id == lane + 32 * j) v[j] = -1.f;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float bv = -1.f;
                int bi = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
                }
                ws += bv;
                if (lane == k) pv = bv, pi = bi;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (bi == lane + 32 * j) v[j] = -1.f;
            }
        }
        if (lane < 8) sel[t * 8 + lane] = pi, wsel[t * 8 + lane] = pv / ws;
    }
    if (tid == 0) *cnt = 0;
}
// k_hcB<TT, 16>'s work and its bits (the second half of a hyper-connection mixer: lo = silu(li), up . lo, the four streams' gated sum) in a third of its code:
//   constant strides; the four streams' products as a loop of UJ streams at a time, the weights loaded together and moved down;
//   a column's 8 lanes sum the four streams in one butterfly (4 shuffles a token instead of 12) that leaves stream s in lane s, which makes that stream's gate and
//   term alone (TT gates a lane instead of 4 TT); the terms are added in k_hcB's order, passed from lane to lane
template <int TT, int UJ>
__global__ void __launch_bounds__(128) k_hcB_t(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q, const __half* __restrict__ d,
                                                float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8, PS = TMAX * (LR + HC), LH = LR + HC;
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int tid = threadIdx.x, lane = tid & 31, part = lane & 7, s = part & 3, i = blockIdx.x * 16 + (tid >> 3);
    // everything from memory in flight first: the partials, this lane's stream of the residual, the weights
    const float* lb = lip + tid;
    float l4[TT][2][4];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int p = 0; p < 4; ++p) l4[t][h][p] = lb[t * LH + h * 128 + p * PS];
    float rr[TT], wc = 0.f;
    if (part < 4) {
        const int r = s * N + i;
        wc = w[r];
#pragma unroll
        for (int t = 0; t < TT; ++t) rr[t] = res[t * D + r];
    }
    int4 wv[HC][2];
    float sc[HC];
    const int4* qb = (const int4*) (q + (size_t) i * LR + 32 * part);
    const __half* db = d + (size_t) i * (LR >> 5) + part;
#pragma unroll
    for (int g = 0; g < HC; ++g) wv[g][0] = __ldg(qb + g * (N * LR / 16)), wv[g][1] = __ldg(qb + g * (N * LR / 16) + 1), sc[g] = __half2float(db[g * N * (LR >> 5)]);
    float* ls = lo + tid + 4 * (tid >> 5);
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int h = 0; h < 2; ++h) ls[t * LP + h * 144] = silu(((l4[t][h][0] + l4[t][h][1]) + l4[t][h][2]) + l4[t][h][3]);
    if (tid < TT * HC) {
        const int t = tid / HC, g = tid % HC;
        float a = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * g + b];
        rsq[tid] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0) {
            const float* o = lip + t * LH + LR + g;
            li[t * LH + LR + g] = ((o[0] + o[PS]) + o[2 * PS]) + o[3 * PS];
        }
    }
    __syncthreads();
    float p[HC][TT];
    const float* lv = lo + 36 * part;
#pragma unroll 1
    for (int gg = 0; gg < HC; gg += UJ) {
        float pn[UJ][TT];
#pragma unroll
        for (int g = 0; g < UJ; ++g) {
            float wf[32];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t x[4] = {(uint32_t) wv[g][u].x, (uint32_t) wv[g][u].y, (uint32_t) wv[g][u].z, (uint32_t) wv[g][u].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4(x[k]);
                    wf[16 * u + 4 * k] = f.x, wf[16 * u + 4 * k + 1] = f.y, wf[16 * u + 4 * k + 2] = f.z, wf[16 * u + 4 * k + 3] = f.w;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float a = 0.f;
#pragma unroll
                for (int l = 0; l < 32; l += 4) {
                    const float4 x4 = *(const float4*) (lv + t * LP + l);
                    a += wf[l] * x4.x;
                    a += wf[l + 1] * x4.y;
                    a += wf[l + 2] * x4.z;
                    a += wf[l + 3] * x4.w;
                }
                pn[g][t] = sc[g] * a;
            }
        }
        if (UJ < HC) {   // the streams to come move down, the sums made move in behind
#pragma unroll
            for (int g = 0; g + UJ < HC; ++g) {
                wv[g][0] = wv[g + UJ][0], wv[g][1] = wv[g + UJ][1], sc[g] = sc[g + UJ];
#pragma unroll
                for (int t = 0; t < TT; ++t) p[g][t] = p[g + UJ][t];
            }
        }
#pragma unroll
        for (int g = 0; g < UJ; ++g)
#pragma unroll
            for (int t = 0; t < TT; ++t) p[HC - UJ + g][t] = pn[g][t];
    }
    const bool b0 = part & 1, b1 = part & 2;
    float m[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {   // stream s = part & 3 of the sums over the 8 parts, added pair by pair as k_hcB adds them
        float a = b0 ? p[1][t] : p[0][t], c = b0 ? p[3][t] : p[2][t];
        a += __shfl_xor_sync(0xffffffffu, b0 ? p[0][t] : p[1][t], 1);
        c += __shfl_xor_sync(0xffffffffu, b0 ? p[2][t] : p[3][t], 1);
        float v = b1 ? c : a;
        v += __shfl_xor_sync(0xffffffffu, b1 ? a : c, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        m[t] = v;
    }
    // lane s adds stream s's term to what lane s - 1 has (k_hcB: m = fma(res rsq w, gate, m), s = 0 .. 3)
    float tm[TT], gt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) tm[t] = rr[t] * rsq[t * HC + s] * wc, gt[t] = sigm(m[t]), m[t] = fmaf(tm[t], gt[t], 0.f);
#pragma unroll
    for (int g = 1; g < HC; ++g)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float y = fmaf(tm[t], gt[t], __shfl_up_sync(0xffffffffu, m[t], 1));
            if (s == g) m[t] = y;
        }
    if (part == 3)
#pragma unroll
        for (int t = 0; t < TT; ++t) mixed[t * N + i] = m[t] * (1.f / HC);
}
}  // namespace q4e
