// Probe-only shim: the handful of unistd symbols q4e.cu uses, for the MSVC compile probe.
#pragma once
#include <cstddef>

#ifndef _Q4E_SHIM_PID_T
#define _Q4E_SHIM_PID_T
typedef int pid_t;
#endif
#ifndef _Q4E_SHIM_SSIZE_T
#define _Q4E_SHIM_SSIZE_T
typedef long long ssize_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif
int  fork(void);
int  pipe(int fds[2]);
int  close(int fd);
long read(int fd, void* buf, size_t n);
long write(int fd, const void* buf, size_t n);
long readlink(const char* path, char* buf, size_t n);
#ifdef __cplusplus
}
#endif
