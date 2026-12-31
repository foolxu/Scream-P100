// Times on the cards (tests, -DHY41_STAMPS): STAMP(id, x) puts the card's clock (%globaltimer, ns) into a list on the card; bench/stamps.py lays a layer's launches out
#pragma once
#ifdef HY41_STAMPS
struct Stamp { unsigned long long t; int id, x; };
constexpr int STAMPS = 1 << 19;
__device__ Stamp st_log[STAMPS];
__device__ unsigned st_n;
__device__ __forceinline__ unsigned long long card_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __noinline__ void stamp(int id, int x) {
    const unsigned long long t = card_ns();
    const unsigned k = atomicAdd(&st_n, 1u);
    if (k < STAMPS) st_log[k].t = t, st_log[k].id = id, st_log[k].x = x;
}
#define STAMP(id, x) stamp(id, x)
__global__ void k_watch(unsigned* ticket, const volatile unsigned* stop, unsigned seq) {   // one thread that sees each ticket come
    unsigned v = atomicOr(ticket, 0u);
    for (const long long t0 = clock64(); clock64() - t0 < 400000000LL;) {
        const unsigned w = atomicOr(ticket, 0u);
        if (w != v) stamp(21, (int) w), v = w;
        for (int i = 0; i < 20; ++i) __syncthreads();
        static_assert(sizeof(int) == 4, "");
        if ((clock() & 0x3f00) == 0 && *stop == seq) break;
    }
}
#else
#define STAMP(id, x) ((void) 0)
#endif
#define STAMP0(id) do { if (blockIdx.x + blockIdx.y + blockIdx.z + threadIdx.x == 0) STAMP(id, 0); } while (0)
