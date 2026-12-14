// Probe-only shim: syscall() + SYS_mbind for the MSVC compile probe.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif
long syscall(long number, ...);
#ifdef __cplusplus
}
#endif

#ifndef SYS_mbind
#define SYS_mbind 237
#endif
