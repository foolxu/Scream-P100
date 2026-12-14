// Probe-only shim: lets MSVC/nvcc parse q4e.cu past the "no sys/mman.h" wall so the
// real code-level errors (e.g. __builtin_FUNCTION) can be counted. NOT a real port.
#pragma once
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif
void* mmap(void* addr, size_t length, int prot, int flags, int fd, long long offset);
int   munmap(void* addr, size_t length);
#ifdef __cplusplus
}
#endif

#ifndef PROT_READ
#define PROT_READ  0x1
#endif
#ifndef PROT_WRITE
#define PROT_WRITE 0x2
#endif
#ifndef MAP_SHARED
#define MAP_SHARED 0x01
#endif
#ifndef MAP_PRIVATE
#define MAP_PRIVATE 0x02
#endif
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS 0x20
#endif
#ifndef MAP_FAILED
#define MAP_FAILED ((void*)-1)
#endif
