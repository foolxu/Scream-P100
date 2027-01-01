// glibc + CUDA build compatibility (used only when a build.sh toolchain probe needs it).
//
// CUDA 12.8's crt/math_functions.h declares cospi()/sinpi()/cospif()/sinpif() without the noexcept specification
// glibc 2.41 gives its C23 declarations. g++ defines _GNU_SOURCE by default, which makes glibc expose those C23
// declarations, so compiling any CUDA translation unit fails with an "exception specification is incompatible" error.
// The engine build scripts retry the CUDA compiles with
//     -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L
// to keep glibc's C23 math declarations out of the CUDA compile.
//
// Turning _GNU_SOURCE off also hides glibc's declarations of the GNU pthread functions that libstdc++'s
// <mutex>/<condition_variable> use, and the GNU CPU-affinity macros and functions some engines pin their threads
// with, so declare them here when glibc does not expose them. The build scripts force-include this header into
// the CUDA compile (engines that compile a host .cpp in the same nvcc command get it there too; host files built
// separately keep the normal GNU declarations). Once a CUDA toolkit guards its cospi()/sinpi() declarations
// against glibc's C23 ones, the probe passes with default flags and neither this header nor the -U_GNU_SOURCE
// flags are used.
//
// The declarations are limited to glibc 2.30+ with 64-bit time_t. 32-bit time64 builds (__USE_TIME64_REDIRECTS)
// need glibc's __pthread_*64 redirects, which are hidden with the rest of the GNU declarations; excluding them
// makes the probe fail clearly instead of declaring the wrong ABI. Guards are nested because an undefined
// function-like macro in the same #if would itself be a preprocessing error on a non-glibc libc.
#pragma once
#include <pthread.h>
#include <sched.h>
#include <time.h>

#if defined(__GLIBC__)
#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 30) && !defined(__USE_GNU) && !defined(__USE_TIME64_REDIRECTS)
// sched.h defines cpu_set_t and the __CPU_*_S helpers regardless of __USE_GNU; only the public CPU_* names are
// GNU extensions. Mirror glibc's definitions so the engines' CPU_ZERO/CPU_SET/CPU_ISSET uses keep working.
#ifndef CPU_SETSIZE
#define CPU_SETSIZE __CPU_SETSIZE
#define CPU_SET(cpu, cpusetp) __CPU_SET_S(cpu, sizeof(cpu_set_t), cpusetp)
#define CPU_CLR(cpu, cpusetp) __CPU_CLR_S(cpu, sizeof(cpu_set_t), cpusetp)
#define CPU_ISSET(cpu, cpusetp) __CPU_ISSET_S(cpu, sizeof(cpu_set_t), cpusetp)
#define CPU_ZERO(cpusetp) __CPU_ZERO_S(sizeof(cpu_set_t), cpusetp)
#define CPU_COUNT(cpusetp) __CPU_COUNT_S(sizeof(cpu_set_t), cpusetp)
#define CPU_SET_S(cpu, setsize, cpusetp) __CPU_SET_S(cpu, setsize, cpusetp)
#define CPU_CLR_S(cpu, setsize, cpusetp) __CPU_CLR_S(cpu, setsize, cpusetp)
#define CPU_ISSET_S(cpu, setsize, cpusetp) __CPU_ISSET_S(cpu, setsize, cpusetp)
#define CPU_ZERO_S(setsize, cpusetp) __CPU_ZERO_S(setsize, cpusetp)
#define CPU_COUNT_S(setsize, cpusetp) __CPU_COUNT_S(setsize, cpusetp)
#define CPU_EQUAL(cpusetp1, cpusetp2) __CPU_EQUAL_S(sizeof(cpu_set_t), cpusetp1, cpusetp2)
#define CPU_EQUAL_S(setsize, cpusetp1, cpusetp2) __CPU_EQUAL_S(setsize, cpusetp1, cpusetp2)
#define CPU_AND(destset, srcset1, srcset2) __CPU_OP_S(sizeof(cpu_set_t), destset, srcset1, srcset2, &)
#define CPU_OR(destset, srcset1, srcset2) __CPU_OP_S(sizeof(cpu_set_t), destset, srcset1, srcset2, |)
#define CPU_XOR(destset, srcset1, srcset2) __CPU_OP_S(sizeof(cpu_set_t), destset, srcset1, srcset2, ^)
#define CPU_AND_S(setsize, destset, srcset1, srcset2) __CPU_OP_S(setsize, destset, srcset1, srcset2, &)
#define CPU_OR_S(setsize, destset, srcset1, srcset2) __CPU_OP_S(setsize, destset, srcset1, srcset2, |)
#define CPU_XOR_S(setsize, destset, srcset1, srcset2) __CPU_OP_S(setsize, destset, srcset1, srcset2, ^)
#define CPU_ALLOC_SIZE(count) __CPU_ALLOC_SIZE(count)
#define CPU_ALLOC(count) __CPU_ALLOC(count)
#define CPU_FREE(cpuset) __CPU_FREE(cpuset)
#endif
#ifdef __cplusplus
extern "C" {
#endif
extern int pthread_cond_clockwait(pthread_cond_t *__restrict __cond, pthread_mutex_t *__restrict __mutex,
                                  clockid_t __clock_id, const struct timespec *__restrict __abstime);
extern int pthread_mutex_clocklock(pthread_mutex_t *__restrict __mutex, clockid_t __clock_id,
                                   const struct timespec *__restrict __abstime) __THROW;
extern int pthread_setaffinity_np(pthread_t __th, size_t __cpusetsize, const cpu_set_t *__cpuset) __THROW;
extern int pthread_getaffinity_np(pthread_t __th, size_t __cpusetsize, cpu_set_t *__cpuset) __THROW;
extern int sched_setaffinity(__pid_t __pid, size_t __cpusetsize, const cpu_set_t *__cpuset) __THROW;
extern int sched_getaffinity(__pid_t __pid, size_t __cpusetsize, cpu_set_t *__cpuset) __THROW;
#ifdef __cplusplus
}
#endif
#endif
#endif
#endif
