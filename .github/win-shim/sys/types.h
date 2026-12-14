// Probe-only shim: POSIX scalar types MSVC's headers don't define under these names.
#pragma once
#include <cstddef>
#ifndef _Q4E_SHIM_PID_T
#define _Q4E_SHIM_PID_T
typedef int pid_t;
#endif
#ifndef _Q4E_SHIM_OFF_T
#define _Q4E_SHIM_OFF_T
typedef long long off_t;
#endif
#ifndef _Q4E_SHIM_SSIZE_T
#define _Q4E_SHIM_SSIZE_T
typedef long long ssize_t;
#endif
#ifndef _Q4E_SHIM_MODE_T
#define _Q4E_SHIM_MODE_T
typedef unsigned short mode_t;
#endif
