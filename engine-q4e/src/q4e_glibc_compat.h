// glibc 2.41 + CUDA 12.8 build compatibility (used only when build.sh's toolchain probe needs it).
//
// CUDA 12.8's crt/math_functions.h declares cospi()/sinpi()/cospif()/sinpif() without the noexcept specification
// glibc 2.41 gives its C23 declarations. g++ defines _GNU_SOURCE by default, which makes glibc expose those C23
// declarations, so compiling any CUDA translation unit fails with an "exception specification is incompatible" error.
// build.sh retries the CUDA compiles with
//     -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L
// to keep glibc's C23 math declarations out of the CUDA compile.
//
// Turning _GNU_SOURCE off also hides glibc's declarations of the two GNU pthread functions that libstdc++'s
// <mutex>/<condition_variable> use, so declare them here when glibc does not expose them. build.sh force-includes
// this header into the CUDA translation units only (host files never need the workaround). Once a CUDA toolkit
// guards its cospi()/sinpi() declarations against glibc's C23 ones, the probe passes with default flags and neither
// this header nor the -U_GNU_SOURCE flags are used.
//
// The declarations are limited to glibc 2.30+ with 64-bit time_t. 32-bit time64 builds (__USE_TIME64_REDIRECTS)
// need glibc's __pthread_*64 redirects, which are hidden with the rest of the GNU declarations; excluding them
// makes the probe fail clearly instead of declaring the wrong ABI. Guards are nested because an undefined
// function-like macro in the same #if would itself be a preprocessing error on a non-glibc libc.
#pragma once
#include <pthread.h>
#include <time.h>

#if defined(__GLIBC__)
#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 30) && !defined(__USE_GNU) && !defined(__USE_TIME64_REDIRECTS)
#ifdef __cplusplus
extern "C" {
#endif
extern int pthread_cond_clockwait(pthread_cond_t *__restrict __cond, pthread_mutex_t *__restrict __mutex,
                                  clockid_t __clock_id, const struct timespec *__restrict __abstime);
extern int pthread_mutex_clocklock(pthread_mutex_t *__restrict __mutex, clockid_t __clock_id,
                                   const struct timespec *__restrict __abstime);
#ifdef __cplusplus
}
#endif
#endif
#endif
#endif
