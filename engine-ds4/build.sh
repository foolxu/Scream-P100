#!/bin/bash
# build.sh [OUT] : build engine-ds4 (DeepSeek V4 Flash on two P100) with nvcc. MODEL=v41: for DeepSeek V4.1 Flash. ARCH=sm_75 for tests on another card.
# Guarded like m5n's: no build under 12 GiB free RAM, and nvcc stops when MemAvailable falls under 6 GiB.
set -u
D=$(cd "$(dirname "$0")" && pwd)
[ "${MODEL:-v4}" = v41 ] && { M=-DDS41; B=ds41; } || { M=; B=ds4; }
CPUS="ds4_cpu ds4_cpub"
OUT=${1:-$D/$B}
ARCH=${ARCH:-sm_60}
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 12 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
CXX=${CXX:-g++-13}
# the CPU's experts need AVX-512 code; whether the machine has it is checked when the engine starts
CPUFLAGS=${CPUFLAGS:--mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -mf16c -mbmi2 -mtune=cascadelake}
O=
for c in $CPUS; do nice -n 10 "$CXX" -O3 -std=c++17 $M $CPUFLAGS -c "$D/src/$c.cpp" -o "$OUT.$c.o" || exit 1; O="$O $OUT.$c.o"; done
(nice -n 10 "${NVCC:-nvcc}" -O3 -std=c++17 $M -arch="$ARCH" -ccbin "$CXX" -diag-suppress 177 -lineinfo -o "$OUT.new" "$D/src/ds4.cu" "$D/src/gguf_min.cpp" "$D/src/q4e_serve.cpp" $O -lcublas > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 6 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 1
done
wait $P
grep -iE "error|warning" "$OUT.log" | head -40
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT"
