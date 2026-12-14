// Probe-only shim: waitpid + W* status macros for the MSVC compile probe.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif
int waitpid(int pid, int* status, int options);
#ifdef __cplusplus
}
#endif

#ifndef WNOHANG
#define WNOHANG 1
#endif
#ifndef WIFEXITED
#define WIFEXITED(s)   (((s) & 0x7f) == 0)
#endif
#ifndef WEXITSTATUS
#define WEXITSTATUS(s) (((s) & 0xff00) >> 8)
#endif
#ifndef WIFSIGNALED
#define WIFSIGNALED(s) ((((s) & 0x7f) != 0) && (((s) & 0x7f) != 0x7f))
#endif
#ifndef WTERMSIG
#define WTERMSIG(s)    ((s) & 0x7f)
#endif
