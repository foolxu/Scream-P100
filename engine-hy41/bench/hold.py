#!/usr/bin/env python3
"""hold.py GB_A_CARD: two memory files that outlive the engine, for tests (HY41_HELD=/proc/PID/fd/ .. see the line it prints): the next start finds the experts in RAM. End it to free the RAM."""
import os, signal, sys
n = int(float(sys.argv[1]) * 1e9) // 4096 * 4096
fd = [os.memfd_create(f'hy41-held-{i}') for i in range(2)]
os.dup2(fd[0], 100), os.dup2(fd[1], 101)
for i in (100, 101): os.ftruncate(i, n)
print(f'HY41_HELD=/proc/{os.getpid()}/fd/10', flush=True)
signal.pause()
