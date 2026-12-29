#!/bin/bash
# build.sh [--p5000] [OUT] : build engine-ds4 (DeepSeek V4 Flash on two P100, or on two Quadro P5000 with --p5000) with nvcc.
# MODEL=v41: for DeepSeek V4.1 Flash. NCARD=2 (default), 3 (V4.1), or 4. ARCH=sm_75 for tests on another card.
# --p5000: sm_61 with -DDS4_P5000=1 (f32 prompt/expert paths), default output build-p5000/ds4 or build-p5000/ds41.
# The CPU's experts are AVX-512 VNNI code. On a machine without it they are left out and the cards compute everything; VNNI=1 / VNNI=0 builds for another machine.
# Guarded like m5n's: no build under 12 GiB free RAM, and nvcc stops when MemAvailable falls under 6 GiB.
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
[ "${MODEL:-v4}" = v41 ] && { M=-DDS41; B=ds41; } || { M=; B=ds4; }
NCARD=${NCARD:-2}
NC=-DNCARD=$NCARD
CPUS="ds4_cpu ds4_cpub"
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/$B}; M="$M -DDS4_P5000=1"; else OUT=${1:-$D/$B}; fi
ARCH=${ARCH:-sm_60}
if [ "$P5000" = 1 ]; then
  case "$ARCH" in sm_60|sm_61) ARCH=sm_61 ;; *) echo "build: ARCH=$ARCH: --p5000 builds sm_61"; exit 1 ;; esac
fi
mkdir -p "$(dirname "$OUT")"
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 12 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
CXX=${CXX:-g++-13}
if [ -z "${CPUFLAGS+x}" ]; then
  if [ -z "${VNNI:-}" ]; then
    VNNI=1
    for f in avx512f avx512bw avx512dq avx512vl avx512_vnni fma f16c bmi2; do grep -qw "$f" /proc/cpuinfo || VNNI=0; done
    [ "$VNNI" = 1 ] || echo "build: this processor has no AVX-512 VNNI, the cards will compute every expert (VNNI=1: a build for a processor that has it)"
  fi
  [ "$VNNI" = 1 ] && CPUFLAGS="-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -mf16c -mbmi2 -mtune=cascadelake" || CPUFLAGS=
fi
O=
for c in $CPUS; do nice -n 10 "$CXX" -O3 -std=c++17 $M $NC $CPUFLAGS -c "$D/src/$c.cpp" -o "$OUT.$c.o" || exit 1; O="$O $OUT.$c.o"; done
(nice -n 10 "${NVCC:-nvcc}" -O3 -std=c++17 $M $NC -arch="$ARCH" -DDS4_ARCH="${ARCH#sm_}" -ccbin "$CXX" -diag-suppress 177 -lineinfo -o "$OUT.new" "$D/src/ds4.cu" "$D/src/gguf_min.cpp" "$D/src/q4e_serve.cpp" $O -lcublas > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 6 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 1
done
wait $P
grep -iE "error|warning" "$OUT.log" | head -40
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT"
