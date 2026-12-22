#!/usr/bin/env python3
"""cpu_clock_while_busy.py: the CPUs at their full clock while the NVIDIA cards work, the governor's floor while they rest.

Why: an engine's host threads mostly wait on the cards between kernel launches, so intel_pstate's powersave governor keeps
their cores near its floor. On our Xeon Bronze 3106 (1.7 GHz top, no turbo, floor min_perf_pct 47 = 0.8 GHz) Mistral 5 Nano
wrote 59 tok/s that way and 67 tok/s at the full clock (+14 %, the same tokens). Every STEP seconds this reads the cards'
utilization (nvidia-smi); BUSY % or more on any card sets intel_pstate's min_perf_pct to 100, IDLE seconds without that puts
the floor back. On SIGTERM the floor comes back too. Needs root (it writes /sys).

  sudo python3 cpu_clock_while_busy.py [--floor 47] [--busy 5] [--idle 60] [--step 2]

As a service (/etc/systemd/system/cpu-clock-while-busy.service):
  [Service]
  ExecStart=/usr/bin/python3 -I /usr/local/lib/cpu_clock_while_busy.py
  ExecStopPost=/bin/sh -c 'echo 47 > /sys/devices/system/cpu/intel_pstate/min_perf_pct'
  Restart=always
  [Install]
  WantedBy=multi-user.target
"""
import argparse
import signal
import subprocess
import sys
import time

P = "/sys/devices/system/cpu/intel_pstate/min_perf_pct"
ap = argparse.ArgumentParser()
ap.add_argument("--floor", type=int, default=0, help="min_perf_pct while the cards rest (default: the value at start)")
ap.add_argument("--busy", type=int, default=5, help="a card's utilization (%%) that counts as work")
ap.add_argument("--idle", type=float, default=60, help="seconds without work before the floor comes back")
ap.add_argument("--step", type=float, default=2, help="seconds between readings")
A = ap.parse_args()


def wr(v):
    with open(P, "w") as f:
        f.write(str(v))


floor = A.floor
if floor <= 0:
    with open(P) as f:
        floor = int(f.read().strip())
    if floor >= 100:   # (a crash left it at 100)
        floor = 47


def stop(*_):
    try:
        wr(floor)
        print(f"ended: min_perf_pct {floor}", flush=True)
    finally:
        sys.exit(0)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
state, last_busy = None, None
print(f"started: min_perf_pct 100 from {A.busy} % on a card, {floor} after {A.idle:.0f} s without", flush=True)
while True:
    util = 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        util = max([int(x) for x in out.split() if x.strip().isdigit()] or [0])
    except Exception as ex:   # (no reading: as idle)
        print(f"nvidia-smi: {ex}", flush=True)
    now = time.monotonic()
    if util >= A.busy:
        last_busy = now
    want = 100 if last_busy is not None and now - last_busy < A.idle else floor
    if want != state:
        try:
            wr(want)
            print(f"min_perf_pct {want} (the cards at {util} %)", flush=True)
            state = want
        except OSError as ex:
            print(f"cannot write {P}: {ex}", flush=True)
    time.sleep(A.step)
