// numa_ring.hpp (numa_ring_patch.py, 29 Nov 2026): FNX_NUMA_RING, the NUMA node of the page-locked exchange buffers each card
// owns (the decode ring's in and ag, the attention ring's in, the prompt path's hop slots, all-gather, attention blocks, flags).
// Our server has a card on each socket (GPU0 on node 0, GPU1 on node 1). The pages landed on the node of whatever CPU the
// allocating thread ran on (29 Nov: every buffer of both cards on node 1); Inkling 2's p41 measured the same thing on the same
// machine, 3-4 % on reading. 0 (the default): as before; 1: each card's buffers on its own node; 2: on the next card's (the one
// that writes its receive slots). The allocation runs on the node's CPUs with MPOL_PREFERRED (a full node falls back to the other),
// both put back after it; a machine with one node gets the pages it got before. On our server 1 gave nothing measurable for
// UD-Q4_K_XL (29-30 Nov: a read that rose with it rose as much without it, from the page cache), so it stays off
#pragma once

#ifndef _WIN32
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "card_check.hpp"

namespace fnx {

inline int ring_numa_mode() {
    static const int m = [] {
        const char* e = std::getenv("FNX_NUMA_RING");
        return e ? std::atoi(e) : 0;
    }();
    return m;
}

// the node the exchange buffers allocated next on this thread go to; -1: wherever they land
inline int& ring_numa_node() {
    thread_local int n = -1;
    return n;
}

// the NUMA node of a card's PCI slot, -1 when sysfs names none
inline int dev_numa_node(int dev) {
#ifdef _WIN32
    (void) dev;
    return -1;
#else
    char bus[32];
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    int n = -1;
    try {
        std::ifstream f("/sys/bus/pci/devices/" + sysfs_bdf(bus) + "/numa_node");
        if (!(f >> n)) n = -1;
    } catch (const std::exception&) {
        n = -1;
    }
    return n;
#endif
}

// before a card's buffers: the card on device dev, the next card of its ring on next_dev
inline void ring_numa_for(int dev, int next_dev) {
    const int m = ring_numa_mode();
    ring_numa_node() = m == 1 ? dev_numa_node(dev) : m == 2 ? dev_numa_node(next_dev) : -1;
}

// a node's CPUs from /sys/devices/system/node/node<n>/cpulist ("0-3,8-11"); false when it cannot be read
#ifndef _WIN32
inline bool node_cpus(int node, cpu_set_t& set) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string s;
    if (!(f >> s)) return false;
    CPU_ZERO(&set);
    int count = 0;
    for (size_t i = 0; i < s.size();) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        int a = -1, b = -1;
        if (std::sscanf(part.c_str(), "%d-%d", &a, &b) == 2 || (std::sscanf(part.c_str(), "%d", &a) == 1 && (b = a, true)))
            for (int c = a; c >= 0 && c <= b && c < CPU_SETSIZE; ++c) CPU_SET(c, &set), ++count;
        i = j + 1;
    }
    return count > 0;
}
#endif

// for one exchange buffer's allocation and zeroing: this thread on ring_numa_node()'s CPUs with MPOL_PREFERRED to it; nothing
// when it is -1
struct RingNumaScope {
#ifdef _WIN32
    RingNumaScope() = default;
#else
    bool pol = false, aff = false;
    cpu_set_t old;
    RingNumaScope() {
        const int n = ring_numa_node();
        if (n < 0 || n >= 64) return;
        cpu_set_t want;
        if (node_cpus(n, want) && sched_getaffinity(0, sizeof old, &old) == 0) aff = sched_setaffinity(0, sizeof want, &want) == 0;
        const unsigned long mask = 1ul << n;
        pol = syscall(SYS_set_mempolicy, 1 /* MPOL_PREFERRED */, &mask, 8 * sizeof mask) == 0;
    }
    ~RingNumaScope() {
        if (pol) syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0);
        if (aff) sched_setaffinity(0, sizeof old, &old);
    }
#endif
    RingNumaScope(const RingNumaScope&) = delete;
    RingNumaScope& operator=(const RingNumaScope&) = delete;
};

// the NUMA node of the page at p (-1: unknown)
inline int page_numa_node(const void* p) {
#ifdef _WIN32
    (void) p;
    return -1;
#else
    int node = -1;
    if (!p || syscall(SYS_get_mempolicy, &node, nullptr, 0, p, 3 /* MPOL_F_NODE | MPOL_F_ADDR */) != 0) return -1;
    return node;
#endif
}

}  // namespace fnx
