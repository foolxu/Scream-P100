// Probe-only shim, force-included via -include before q4e.cu.
// Purpose: let the MSVC/nvcc frontend walk the ENTIRE translation unit so the real
// code-level porting gaps can be counted. NOT a port: no implementations here.
#pragma once

#ifdef _MSC_VER

#ifndef SIGKILL
#define SIGKILL 9
#endif

#ifdef __cplusplus
extern "C" {
#endif

// <signal.h> on Windows lacks kill(); q4e uses kill(child, SIGKILL) to reap a hung P2P probe.
int kill(int pid, int sig);

// unistd.h: q4e.cu:1489  `for (;;) pause();`  — the deliberate hang inside the P2P probe child.
int pause(void);

// stdlib.h/POSIX: q4e.cu:5187  setenv("CUDA_MODULE_LOADING","EAGER",0)
int setenv(const char* name, const char* value, int overwrite);

#ifdef __cplusplus
}
#endif

#endif // _MSC_VER
