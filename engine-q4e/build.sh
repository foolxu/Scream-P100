#!/usr/bin/env bash
# engine-q4e/build.sh [--p5000]: q4e, our own engine for Qwen4-35B-A3B on two Tesla P100s. Two CUDA files (src/q4e.cu with its
# headers, src/q4e_d2.cu) and two plain C++ files; no CMake, no third-party code.
#
#   bash engine-q4e/build.sh                          # nvcc from PATH, host compiler according to the toolkit
#   CUDA=/usr/local/cuda-12.4 bash engine-q4e/build.sh
#   BENCH=1 bash engine-q4e/build.sh                  # also the chunked-read bench (build/pf_bench)
#   bash engine-q4e/build.sh --p5000                  # two Quadro P5000 (sm_61), build-p5000/q4e
#   F16=1 bash engine-q4e/build.sh --p5000            # comparison build: the P100's f16 prompt path on sm_61, build-f16/
#   ARCH=sm_52 CUBLAS=1 bash engine-q4e/build.sh      # f32 builds only: the read's dense products through cuBLAS when
#                                                     # Q4E_PF_CUBLAS=1 is set (not the same bits; docs/Q4E.md, M40 section)
#
# --p5000: the same sources for two Quadro P5000 (sm_61, docs/Q4E.md#two-quadro-p5000-16-gb) into build-p5000/. GP104's FP16
# arithmetic runs at 1/64 of f32, so the prompt path's tiles and products are f32 there (k_gemm32); the decode windows were f32
# already. The P100 build (default, sm_60) is unchanged. CUDA 12.x: CUDA 12.0 cannot build q4e's host code with the profiles'
# compiler, and scripts/toolchain.sh picks g++-12 / 13 / 14 by the toolkit's version.
#
# The P100 build (sm_60) runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the
# read's product k_gemm3 (the same instructions, other register numbers; read back and compared). +2.5 % reading at 125 W, a few minutes
# more the first time (the plans are kept in ~/.cache/sassfix). Q4E_SASSFIX=0, or no python3: plain nvcc.
#
# Output: engine-q4e/build/q4e (--p5000: engine-q4e/build-p5000/q4e). src/q4e.cu is one large translation unit (every window size
# has its own kernels and graphs): it compiles in 6-10 minutes on one core and takes ~3 GB of RAM. Never build beside a loaded
# engine on a machine that is short of RAM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
say() { echo "q4e build: $*"; }
die() { echo "q4e build: $*" >&2; exit 1; }
P5000=0
case "${1:-}" in
  --p5000) P5000=1 ;;
  "") ;;
  *) die "unknown option '$1' (the only one is --p5000)" ;;
esac
ARCH=${ARCH:-sm_60}
if [ "$P5000" = 1 ]; then
  [ "$ARCH" = sm_60 ] || [ "$ARCH" = sm_61 ] || die "ARCH=$ARCH: sm_60 or sm_61"
  ARCH=sm_61
fi
QARCH=60
[ "$ARCH" = sm_61 ] && QARCH=61
F16=${F16:-0}
if [ "$F16" = 1 ] && [ "$P5000" != 1 ]; then die "F16=1 is the P5000 comparison build: add --p5000"; fi
. "$ROOT/scripts/toolchain.sh"
pick_toolchain
say "nvcc $CUDA_VER ($NVCC), host compiler $("$HOSTCXX" -dumpfullversion 2>/dev/null || echo '?') ($HOSTCXX), $ARCH"

if [ "$P5000" = 1 ]; then
  if [ "$F16" = 1 ]; then B=${B:-$HERE/build-f16}; else B=${B:-$HERE/build-p5000}; fi
else B=${B:-$HERE/build}; fi
mkdir -p "$B"
# ARCH=sm_61: Titan Xp and other GP102 cards (Q4E_TITAN: docs/Q4E.md, "Titan Xp"); Q4E_NVFLAGS: more nvcc flags.
# --p5000 is the P5000 path instead (Q4E_F32): sm_61 without Q4E_TITAN.
# ARCH=sm_52: Tesla M40 (Maxwell, no f16 arithmetic): the same f32 prompt path as the Titan build, src/q4e_sm52.cuh's __hfma2
TITAN=()
if [ "$ARCH" = sm_61 ] && [ "$P5000" = 0 ]; then TITAN=(-DQ4E_TITAN); fi
if [ "$ARCH" = sm_52 ]; then TITAN=(-DQ4E_TITAN -Wno-deprecated-gpu-targets); fi
# ARCH=sm_35: Quadro K6000 (Kepler): the same f32 prompt path as sm_52 (Q4E_TITAN);
# CUDA 11.8 emulates no f16 arithmetic on sm_35, so src/q4e_sm52.cuh supplies all four ops.
if [ "$ARCH" = sm_35 ]; then TITAN=(-DQ4E_TITAN -Wno-deprecated-gpu-targets); fi
NV=("$NVCC" -O3 -std=c++17 -arch=$ARCH -DQ4E_ARCH=$QARCH -ccbin "$HOSTCXX" -diag-suppress 177 "${TITAN[@]}" ${Q4E_NVFLAGS:-})
# CUBLAS=1 (off unless set): src/q4e_pf_read.cuh's Q4E_PF_CUBLAS path, linked with cuBLAS; the Q4E_TITAN f32 builds only
LIBS=()
if [ "${CUBLAS:-0}" = 1 ]; then
  [ ${#TITAN[@]} -gt 0 ] || die "CUBLAS=1 is for the f32 prompt path only (ARCH=sm_52, sm_35, or sm_61 without --p5000)"
  NV+=(-DQ4E_PF_CUBLAS)
  LIBS=(-lcublas)
  say "CUBLAS=1: the read's dense products through cuBLAS when Q4E_PF_CUBLAS=1 is set at run time"
fi
if [ "$F16" = 1 ]; then NV+=(-DQ4E_F16=1); say "the P100's f16 prompt path (comparison only)"; fi
# the host files beside the long CUDA compile
"${NV[@]}" -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
NOD2=()   # the DFlash 2 drafter (Q4E_DFLASH2) multiplies in f16: the P100 build only
[ "$ARCH" = sm_60 ] || NOD2=(-DQ4E_NO_D2)
"${NV[@]}" "${NOD2[@]}" -c -o "$B/q4e_d2.o" "$HERE/src/q4e_d2.cu" &
P3=$!
FIX="$ROOT/engine-mg/tools/sassfix.py"
if [ "$ARCH" = sm_60 ] && [ "${Q4E_SASSFIX:-1}" != 0 ] && [ -f "$FIX" ] && command -v python3 > /dev/null; then
  say "compiling src/q4e.cu, then its registers (12-20 minutes the first time)"
  K="$B/keep"; rm -rf "${K:?}"; mkdir -p "$K"
  # nvcc's own steps with one more behind ptxas
  (cd "$K" && "${NV[@]}" --keep --keep-dir "$K" --dryrun -c -o "$B/q4e.o" "$HERE/src/q4e.cu" 2>&1 | sed -n 's/^#\$ //p' > steps.sh)
  awk -v fix="$FIX" -v names="${Q4E_SASSFIX_KERNELS:-k_gemm3}" '
    /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
    { print $0 " || exit 1" }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print "python3 \"" fix "\" \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
  ' "$K/steps.sh" > "$K/steps2.sh"
  grep -q sassfix "$K/steps2.sh" || die "no ptxas step found for sassfix (Q4E_SASSFIX=0 builds without it)"
  (cd "$K" && PATH="$(dirname "$NVCC"):$PATH" SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" nice -n 5 bash steps2.sh > "$B/q4e.log" 2>&1) ||
    { tail -5 "$B/q4e.log" >&2; die "src/q4e.cu did not compile ($B/q4e.log; Q4E_SASSFIX=0 builds without the register step)"; }
  say "$(grep '^sassfix' "$B/q4e.log" | awk '{a += $(NF-2); b += $NF; n++} END {print "sassfix: " n " kernels, bank conflicts " a " -> " b}')"
  rm -rf "${K:?}"
else
  say "compiling src/q4e.cu (6-10 minutes)"
  nice -n 5 "${NV[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
fi
wait "$P1" || die "src/gguf_min.cpp did not compile"
wait "$P2" || die "src/q4e_serve.cpp did not compile"
wait "$P3" || die "src/q4e_d2.cu did not compile"
"${NV[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "${LIBS[@]}"
say "done: $B/q4e"

if [ "${BENCH:-0}" = 1 ]; then
  say "compiling bench/pf_bench.cu (the chunked read against the windows; MAXPOS 40960 for its 36k read)"
  nice -n 5 "${NV[@]}" -DQ4E_MAXPOS=40960 -o "$B/pf_bench" "$HERE/bench/pf_bench.cu" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "${LIBS[@]}"
  say "done: $B/pf_bench"
fi
