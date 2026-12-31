// win_compat.hpp: Windows shims for q4e's host side (12 Dec 2026).
//
// q4e's CUDA kernels and its stdin/stdout engine protocol are portable as-is. Only the host layer uses a handful of
// POSIX calls, all confined to two files (q4e.cu and gguf_min.cpp):
//   - mmap/munmap   : file-backed GGUF shards, and anonymous page-locked host memory before cudaHostRegister
//   - open/fstat    : opening the GGUF shards and reading their size (a 36 GB shard needs a 64-bit st_size)
//   - syscall(mbind): NUMA placement of host memory; on Windows card_node() reads /sys and returns -1, so the
//                     engine already falls back to plain cudaHostAlloc. The stub only has to compile.
//
// Include this header instead of <sys/mman.h>, <sys/syscall.h> and <unistd.h> under _WIN32. On POSIX it is a no-op.
#pragma once

#if !defined(_WIN32)

// POSIX: the real headers are used. This shim only adds a portable exe-path helper.
#include <unistd.h>
#include <string>
namespace q4e_win {
inline std::string exe_path() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) buf[n] = 0;
    return n > 0 ? std::string(buf) : std::string();
}
}
#define q4e_exe_path q4e_win::exe_path

#else

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_DEPRECATE
#define _CRT_NONSTDC_NO_DEPRECATE
#endif

#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>

#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <stdio.h>
#include <mutex>
#include <unordered_set>

// MSVC spells the POSIX file calls with a leading underscore. Map the names the q4e sources use.
// _stat64 / _fstat64 matter: GGUF shards are tens of GB, the 32-bit _stat would overflow st_size.
#ifdef open
#undef open
#endif
#define open _open
#ifdef close
#undef close
#endif
#define close _close
#ifdef O_RDONLY
#undef O_RDONLY
#endif
#define O_RDONLY _O_RDONLY
#ifdef stat
#undef stat
#endif
#define stat _stat64
#ifdef fstat
#undef fstat
#endif
#define fstat _fstat64

// mmap flag values are private to this shim; the engine only compares them with == and bitwise &.
#ifdef PROT_READ
#undef PROT_READ
#endif
#define PROT_READ 0x1
#ifdef PROT_WRITE
#undef PROT_WRITE
#endif
#define PROT_WRITE 0x2
#ifdef MAP_SHARED
#undef MAP_SHARED
#endif
#define MAP_SHARED 0x01
#ifdef MAP_PRIVATE
#undef MAP_PRIVATE
#endif
#define MAP_PRIVATE 0x02
#ifdef MAP_ANONYMOUS
#undef MAP_ANONYMOUS
#endif
#define MAP_ANONYMOUS 0x20
#ifdef MAP_NORESERVE
#undef MAP_NORESERVE
#endif
#define MAP_NORESERVE 0x40   // pageable park pool (ccache_alloc); ignored by mmap_impl
#ifdef MAP_FAILED
#undef MAP_FAILED
#endif
#define MAP_FAILED ((void*)-1)

#ifndef SYS_mbind
#define SYS_mbind 0
#endif
// 30 Dec 2026: node_count() (q4e.cu, Q4E_NUMA=1) passes SYS_move_pages to syscall();
// syscall_impl is a no-op stub on Windows and the call returns 0 -> node_count returns early.
// The macro only has to exist so the translation unit compiles.
#ifndef SYS_move_pages
#define SYS_move_pages 1
#endif

// 31 Dec 2026: Q4E_TABLES_RAM=0 (q4e.cu) uses sysconf(_SC_PAGESIZE) and madvise(MADV_RANDOM /
// MADV_WILLNEED) for the file-backed PLE table's page cache. Windows has neither; the real
// page size comes from GetSystemInfo, and madvise is an optional hint, so -1 (ignored) is safe.
#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 8
#endif
#ifndef MADV_NORMAL
#define MADV_NORMAL 0
#endif
#ifndef MADV_RANDOM
#define MADV_RANDOM 1
#endif
#ifndef MADV_SEQUENTIAL
#define MADV_SEQUENTIAL 2
#endif
#ifndef MADV_WILLNEED
#define MADV_WILLNEED 3
#endif
#ifndef MADV_DONTNEED
#define MADV_DONTNEED 4
#endif

namespace q4e_win {

inline std::mutex& map_mutex() {
    static std::mutex m;
    return m;
}
inline std::unordered_set<void*>& file_maps() {
    static std::unordered_set<void*> s;
    return s;
}

inline void* mmap_impl(void* addr, size_t length, int prot, int flags, int fd, long long offset) {
    (void)addr;
    if (flags & MAP_ANONYMOUS) {
        // The engine calls cudaHostRegister on this memory right after; VirtualAlloc pages are registerable.
        void* p = VirtualAlloc(nullptr, length, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        return p ? p : MAP_FAILED;
    }
    intptr_t raw = _get_osfhandle(fd);
    if (raw == -1) return MAP_FAILED;
    HANDLE fh = (HANDLE)raw;
    DWORD pg = (prot & PROT_WRITE) ? PAGE_READWRITE : PAGE_READONLY;
    HANDLE mh = CreateFileMappingW(fh, nullptr, pg, 0, 0, nullptr);
    if (!mh) return MAP_FAILED;
    DWORD acc = (prot & PROT_WRITE) ? FILE_MAP_ALL_ACCESS : FILE_MAP_READ;
    void* p = MapViewOfFile(mh, acc, (DWORD)(offset >> 32), (DWORD)(offset & 0xffffffffULL), length);
    CloseHandle(mh);  // the view stays valid until UnmapViewOfFile
    if (!p) return MAP_FAILED;
    {
        std::lock_guard<std::mutex> lk(map_mutex());
        file_maps().insert(p);
    }
    return p;
}

inline int munmap_impl(void* addr, size_t length) {
    (void)length;
    bool is_file = false;
    {
        std::lock_guard<std::mutex> lk(map_mutex());
        is_file = file_maps().erase(addr) != 0;
    }
    if (is_file) return UnmapViewOfFile(addr) ? 0 : -1;
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}

// Only reached on a machine where card_node() found a NUMA node via /sys, which Windows never has.
inline long syscall_impl(long n, ...) {
    (void)n;
    return 0;
}

// Page size for sysconf(_SC_PAGESIZE); only q4e.cu's Q4E_TABLES_RAM=0 path asks for it.
inline long sysconf_impl(int name) {
    if (name == _SC_PAGESIZE) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return (long) si.dwPageSize;
    }
    return -1;
}
// madvise is only a page-cache hint (MADV_RANDOM / MADV_WILLNEED); Windows has no equivalent,
// and q4e.cu ignores the return value apart from the log line, so -1 keeps the honest message.
inline int madvise_impl(void* addr, size_t len, int advice) {
    (void)addr; (void)len; (void)advice;
    return -1;
}

// Absolute path of the running executable. POSIX uses readlink("/proc/self/exe"); Windows uses GetModuleFileNameA.
inline std::string exe_path() {
    char buf[4096];
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof buf);
    return n > 0 ? std::string(buf, n) : std::string();
}

// POSIX setenv(name, value, overwrite). _putenv_s has no overwrite argument, so honour it here.
inline int setenv_impl(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value);
}
// 30 Dec 2026: Q4E_SWEEP's sw_more() clears an env var with unsetenv() when a sweep line resets it.
// _putenv_s with a null value removes the variable from the environment.
inline int unsetenv_impl(const char* name) { return _putenv_s(name, nullptr); }

// 17 Dec 2026: Q4E_READ_POWER's ReadPower (q4e_pf_read.cuh) uses a few POSIX calls.
// It is off by default on Windows (Q4E_READ_POWER unset => no thread, no work), but the
// translation unit still has to compile. getuid() has no Windows equivalent; the mark file
// (/dev/shm/q4e-read-power-<uid>) is only ever touched when the feature is enabled, so a
// constant id is enough to satisfy the compiler without activating anything.
inline int getuid_impl() { return 0; }
// MSVC spells popen/pclose with a leading underscore (stdio.h, no POSIX names here).
inline FILE* popen_impl(const char* cmd, const char* mode) { return _popen(cmd, mode); }
inline int pclose_impl(FILE* f) { return _pclose(f); }

// 26 Dec 2026: repack_iq3xxs() in q4e.cu (UD-Q2_K_XL's IQ3_XXS gate/up rows) uses
// __builtin_popcount on the host side. MSVC has no such builtin; a portable SWAR popcount
// keeps the translation unit compiling without depending on a POPCNT-capable CPU.
inline int popcount_impl(unsigned int x) {
    x -= (x >> 1) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)(((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u >> 24);
}

}  // namespace q4e_win

#define setenv q4e_win::setenv_impl
#ifdef unsetenv
#undef unsetenv
#endif
#define unsetenv q4e_win::unsetenv_impl
#define mmap q4e_win::mmap_impl
#define munmap q4e_win::munmap_impl
#define syscall q4e_win::syscall_impl
#define sysconf q4e_win::sysconf_impl
#ifdef madvise
#undef madvise
#endif
#define madvise q4e_win::madvise_impl
#define q4e_exe_path q4e_win::exe_path
#ifdef getuid
#undef getuid
#endif
#define getuid q4e_win::getuid_impl
#ifdef popen
#undef popen
#endif
#define popen q4e_win::popen_impl
#ifdef pclose
#undef pclose
#endif
#define pclose q4e_win::pclose_impl
#ifdef __builtin_popcount
#undef __builtin_popcount
#endif
#define __builtin_popcount q4e_win::popcount_impl

#endif  // _WIN32
