// mb_gb.cu (29 Dec 2026): what a meeting of all of a kernel's blocks costs inside it (writes made visible, an atomic count, a spin on it) against the end of
// one launch and the start of the next
#include "bench_race.cuh"
#include <unistd.h>
static double ms(const std::function<void()>& f, int reps = 12) {
    static cudaEvent_t a, b; if (!a) { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    std::vector<float> t;
    for (int k = 0; k < 15; ++k) { usleep(1000); f(); CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); t.push_back(1000 * m / reps); }
    std::sort(t.begin(), t.end()); return t[7];
}
__device__ __forceinline__ void meet(unsigned* ctr, unsigned upto) {   // upto: the count when every block has come this time
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(ctr, 1u);
        while ((int) (*(volatile unsigned*) ctr - upto) < 0) {}
    }
    __syncthreads();
}
// k meetings; at each a thread writes a word and reads one that another block wrote before it
__global__ void k_meet(unsigned* ctr, unsigned base, int k, unsigned* buf, unsigned* err) {
    const unsigned nb = gridDim.x, n = nb * blockDim.x, me = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 1; i <= k; ++i) {
        buf[(size_t) (i - 1) * n + me] = base + i * 1000003u + me;
        meet(ctr, base + i * nb);
        const unsigned o = (me + 7u * blockDim.x + 5u) % n;
        if (buf[(size_t) (i - 1) * n + o] != base + i * 1000003u + o) atomicAdd(err, 1u);
    }
}
__global__ void k_nothing(unsigned* buf) { if (threadIdx.x > 4096) buf[0] = 1; }
int main() {
    unsigned *ctr, *buf, *err; CK(cudaMalloc(&ctr, 256)); CK(cudaMemset(ctr, 0, 256)); err = ctr + 32; CK(cudaMalloc(&buf, (size_t) 32 * 112 * 1024 * 4));
    unsigned base = 0;
    printf("an empty launch: 1 block %.1f us, 56 x 640 %.1f us\n", ms([&] { k_nothing<<<1, 32>>>(buf); }), ms([&] { k_nothing<<<56, 640>>>(buf); }));
    for (int nb : {56, 112}) for (int bt : {256, 640}) {
        double t[4]; int i = 0;
        for (int k : {0, 1, 9, 17}) t[i++] = ms([&] { k_meet<<<nb, bt>>>(ctr, base, k, buf, err); base += (unsigned) (k * nb); });
        unsigned e; CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
        printf("%3d x %3d: none %.1f, one %.1f, 9 %.1f, 17 %.1f us: %.2f us a meeting; wrong words %u\n", nb, bt, t[0], t[1], t[2], t[3], (t[3] - t[1]) / 16, e);
    }
}
