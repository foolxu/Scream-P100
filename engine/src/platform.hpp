#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>
#include <sys/stat.h>

#include <cerrno>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <unordered_map>

#define fileno _fileno

constexpr int O_RDONLY = 0;
constexpr int O_DIRECT = 0;
constexpr int PROT_READ = 1;
constexpr int PROT_WRITE = 2;
constexpr int MAP_SHARED = 1;
constexpr int MAP_PRIVATE = 2;
constexpr int MAP_ANONYMOUS = 4;
constexpr int POSIX_FADV_DONTNEED = 0;
constexpr int MADV_WILLNEED = 3;
constexpr int MADV_DONTNEED = 4;
constexpr int MADV_NOHUGEPAGE = 15;
constexpr int MADV_RANDOM = 1;
constexpr int MAP_FAILED_VALUE = -1;
#define MAP_FAILED reinterpret_cast<void*>(static_cast<intptr_t>(MAP_FAILED_VALUE))

namespace fnx_platform {
using offset_t = long long;
using ssize_type = SSIZE_T;
inline std::mutex handles_mutex;
inline std::unordered_map<int, HANDLE> handles;
inline std::unordered_map<void*, bool> mappings;
inline int next_handle = 0x40000000;

inline HANDLE get_handle(int fd) {
    std::lock_guard<std::mutex> lock(handles_mutex);
    const auto it = handles.find(fd);
    return it == handles.end() ? INVALID_HANDLE_VALUE : it->second;
}

inline int open_file(const char* path, int) {
    const std::wstring wide = std::filesystem::u8path(path).wstring();
    HANDLE handle = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = GetLastError() == ERROR_FILE_NOT_FOUND || GetLastError() == ERROR_PATH_NOT_FOUND ? ENOENT : EIO;
        return -1;
    }
    std::lock_guard<std::mutex> lock(handles_mutex);
    const int fd = next_handle++;
    handles.emplace(fd, handle);
    return fd;
}

inline int file_stat(int fd, struct stat* out) {
    HANDLE handle = get_handle(fd);
    if (handle == INVALID_HANDLE_VALUE) handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    LARGE_INTEGER size{};
    if (handle == INVALID_HANDLE_VALUE || !GetFileSizeEx(handle, &size)) {
        errno = EBADF;
        return -1;
    }
    out->st_size = size.QuadPart;
    return 0;
}

inline offset_t file_size(int fd) {
    HANDLE handle = get_handle(fd);
    LARGE_INTEGER size{};
    return handle != INVALID_HANDLE_VALUE && GetFileSizeEx(handle, &size) ? size.QuadPart : -1;
}

inline void aligned_free(void* p) { _aligned_free(p); }
inline int set_env(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name)) return 0;
    return _putenv_s(name, value);
}
}  // namespace fnx_platform

inline int close(int fd) {
    HANDLE handle = INVALID_HANDLE_VALUE;
    {
        std::lock_guard<std::mutex> lock(fnx_platform::handles_mutex);
        const auto it = fnx_platform::handles.find(fd);
        if (it == fnx_platform::handles.end()) {
            errno = EBADF;
            return -1;
        }
        handle = it->second;
        fnx_platform::handles.erase(it);
    }
    return CloseHandle(handle) ? 0 : -1;
}

inline fnx_platform::ssize_type pread(int fd, void* buffer, size_t count, fnx_platform::offset_t offset) {
    const HANDLE handle = fnx_platform::get_handle(fd);
    if (handle == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    const DWORD amount = static_cast<DWORD>((std::min)(count, static_cast<size_t>((std::numeric_limits<DWORD>::max)())));
    OVERLAPPED overlapped{};
    overlapped.Offset = static_cast<DWORD>(offset);
    overlapped.OffsetHigh = static_cast<DWORD>(static_cast<unsigned long long>(offset) >> 32);
    overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!overlapped.hEvent) {
        errno = EIO;
        return -1;
    }
    DWORD read = 0;
    BOOL ok = ReadFile(handle, buffer, amount, &read, &overlapped);
    if (!ok && GetLastError() == ERROR_IO_PENDING)
        ok = GetOverlappedResult(handle, &overlapped, &read, TRUE);
    CloseHandle(overlapped.hEvent);
    if (!ok) {
        errno = EIO;
        return -1;
    }
    return static_cast<fnx_platform::ssize_type>(read);
}

inline void* mmap(void*, size_t length, int protection, int flags, int fd, fnx_platform::offset_t offset) {
    if (flags & MAP_ANONYMOUS) {
        void* p = VirtualAlloc(nullptr, length, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p) {
            std::lock_guard<std::mutex> lock(fnx_platform::handles_mutex);
            fnx_platform::mappings.emplace(p, true);
        }
        return p ? p : MAP_FAILED;
    }
    const HANDLE file = fnx_platform::get_handle(fd);
    if (file == INVALID_HANDLE_VALUE || length == 0) return MAP_FAILED;
    const DWORD protect = (protection & PROT_WRITE) ? ((flags & MAP_PRIVATE) ? PAGE_WRITECOPY : PAGE_READWRITE) : PAGE_READONLY;
    HANDLE mapping = CreateFileMappingW(file, nullptr, protect, static_cast<DWORD>(static_cast<unsigned long long>(offset + length) >> 32),
                                        static_cast<DWORD>(offset + length), nullptr);
    if (!mapping) return MAP_FAILED;
    const DWORD access = (protection & PROT_WRITE) ? ((flags & MAP_PRIVATE) ? FILE_MAP_COPY : FILE_MAP_WRITE) : FILE_MAP_READ;
    void* p = MapViewOfFile(mapping, access, static_cast<DWORD>(static_cast<unsigned long long>(offset) >> 32),
                            static_cast<DWORD>(offset), length);
    CloseHandle(mapping);
    if (p) {
        std::lock_guard<std::mutex> lock(fnx_platform::handles_mutex);
        fnx_platform::mappings.emplace(p, false);
    }
    return p ? p : MAP_FAILED;
}

inline int munmap(void* address, size_t) {
    bool anonymous = false;
    {
        std::lock_guard<std::mutex> lock(fnx_platform::handles_mutex);
        const auto it = fnx_platform::mappings.find(address);
        if (it == fnx_platform::mappings.end()) return -1;
        anonymous = it->second;
        fnx_platform::mappings.erase(it);
    }
    return anonymous ? (VirtualFree(address, 0, MEM_RELEASE) ? 0 : -1) : (UnmapViewOfFile(address) ? 0 : -1);
}

inline int mincore(void*, size_t length, unsigned char* resident) {
    const size_t pages = (length + 4095) / 4096;
    std::fill(resident, resident + pages, 0);
    return 0;
}

inline int madvise(void* address, size_t length, int advice) {
    if (!address || !length) return 0;
    HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    if (advice == MADV_DONTNEED) {
        using DiscardFn = DWORD(WINAPI*)(PVOID, SIZE_T);
        const auto discard = reinterpret_cast<DiscardFn>(GetProcAddress(kernel, "DiscardVirtualMemory"));
        if (discard) discard(address, length);
    } else if (advice == MADV_WILLNEED) {
        struct MemoryRange {
            PVOID VirtualAddress;
            SIZE_T NumberOfBytes;
        } range{address, length};
        using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, MemoryRange*, ULONG);
        const auto prefetch = reinterpret_cast<PrefetchFn>(GetProcAddress(kernel, "PrefetchVirtualMemory"));
        if (prefetch) prefetch(GetCurrentProcess(), 1, &range, 0);
    }
    return 0;
}
inline int posix_fadvise(int, fnx_platform::offset_t, fnx_platform::offset_t, int) { return 0; }
inline int malloc_trim(size_t) { return 0; }
inline int posix_memalign(void** out, size_t alignment, size_t size) {
    *out = _aligned_malloc(size, alignment);
    return *out ? 0 : ENOMEM;
}

#else

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <malloc.h>

namespace fnx_platform {
using offset_t = off_t;
using ssize_type = ssize_t;
inline void aligned_free(void* p) { std::free(p); }
inline int open_file(const char* path, int flags) { return ::open(path, flags); }
inline int file_stat(int fd, struct stat* out) { return ::fstat(fd, out); }
inline offset_t file_size(int fd) { return ::lseek(fd, 0, SEEK_END); }
inline int set_env(const char* name, const char* value, int overwrite) { return ::setenv(name, value, overwrite); }
}

#endif

#if defined(_MSC_VER)
#define FNX_SOURCE_FILE __FILE__
#define FNX_SOURCE_LINE __LINE__
#else
#define FNX_SOURCE_FILE __builtin_FILE()
#define FNX_SOURCE_LINE __builtin_LINE()
#endif
