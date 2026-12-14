// Probe-only shim, force-included via -include before q4e.cu.
// Adds the POSIX bits that <signal.h> on Windows lacks (kill / SIGKILL) without
// shadowing the real system <signal.h>. NOT a real port.
#pragma once

#ifdef _MSC_VER
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifdef __cplusplus
extern "C" {
#endif
int kill(int pid, int sig);
#ifdef __cplusplus
}
#endif
#endif
