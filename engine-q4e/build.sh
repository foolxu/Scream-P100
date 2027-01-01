#!/usr/bin/env bash
# engine-q4e/build.sh [--p5000]: q4e, our own engine for Qwen4-35B-A3B on two Tesla P100s. CUDA files (src/q4e.cu with its headers, and
# smaller ones) and plain C++ files; no CMake, no third-party code in the engine. Beside it build/q4e_vis, the small program that decodes
# pictures for the engine's encoder (with third_party/stb/stb_image.h, public domain).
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
NV=("$NVCC" -O3 -std=c++17 -arch=$ARCH -DQ4E_ARCH=$QARCH -ccbin "$HOSTCXX" -diag-suppress 177 "${TITAN[@]}")
# explicit P5000 guard for code added for the Quadro P5000 only (sm_61 without Q4E_TITAN is not enough: ARCH=sm_61 alone is Titan Xp)
[ "$P5000" = 1 ] && NV+=(-DQ4E_P5000=1)
# CUBLAS=1 (off unless set): src/q4e_pf_read.cuh's Q4E_PF_CUBLAS path, linked with cuBLAS; the Q4E_TITAN f32 builds only
LIBS=()
if [ "${CUBLAS:-0}" = 1 ]; then
  [ ${#TITAN[@]} -gt 0 ] || die "CUBLAS=1 is for the f32 prompt path only (ARCH=sm_52, sm_35, or sm_61 without --p5000)"
  NV+=(-DQ4E_PF_CUBLAS)
  LIBS=(-lcublas)
  say "CUBLAS=1: the read's dense products through cuBLAS when Q4E_PF_CUBLAS=1 is set at run time"
fi
if [ "$F16" = 1 ]; then NV+=(-DQ4E_F16=1); say "the P100's f16 prompt path (comparison only)"; fi
# The CUDA translation units get a toolchain probe first (Q4E_NVFLAGS are optional extra CUDA-side flags):
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     declarations libstdc++'s <mutex>/<condition_variable> use, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
# Host files (gguf_min.cpp, q4e_serve.cpp) always keep the plain NV flags; they need normal GNU declarations.
NV_PROBE=("${NV[@]}" ${Q4E_NVFLAGS:-})
probe_src="$B/.q4e_toolchain_probe.cu"
probe_obj="$B/.q4e_toolchain_probe.o"
probe_log="$B/.q4e_toolchain_probe.log"
probe_cleanup() { rm -f -- "$probe_src" "$probe_obj"; }
trap probe_cleanup EXIT
cat > "$probe_src" <<'EOF'
// build.sh toolchain probe: CUDA headers must coexist with glibc's C23 math declarations, libstdc++'s pthread
// clock functions and the CPU-affinity declarations q4e_park.hpp pins its threads with (the two sides of the
// glibc/CUDA flag split). Keep the includes representative of q4e.cu/q4e_d2.cu so the probe catches the same
// hidden GNU declarations as the real CUDA translation units.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <pthread.h>
#include <sched.h>
__global__ void q4e_probe_kernel(float* p) { p[0] = 1.f; }
int main() {
    std::atomic<int> a{0};
    (void)a.load();
    std::thread t([]{});
    t.join();
    std::timed_mutex tm;
    std::recursive_timed_mutex rtm;
    (void)tm.try_lock_for(std::chrono::milliseconds(1));
    (void)rtm.try_lock_for(std::chrono::milliseconds(1));
    std::mutex m;
    std::condition_variable cv;
    std::unique_lock<std::mutex> l(m);
    cv.wait_for(l, std::chrono::milliseconds(1));
    cv.wait_until(l, std::chrono::steady_clock::now());
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(0, &s);
    (void)CPU_ISSET(0, &s);
    (void)CPU_COUNT(&s);
    (void)CPU_SETSIZE;
    (void)pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    (void)pthread_getaffinity_np(pthread_self(), sizeof s, &s);
    (void)sched_setaffinity(0, sizeof s, &s);
    (void)sched_getaffinity(0, sizeof s, &s);
    return 0;
}
EOF
: > "$probe_log"
if "${NV_PROBE[@]}" -c -o "$probe_obj" "$probe_src" >> "$probe_log" 2>&1; then
  NVC=("${NV_PROBE[@]}")
  say "CUDA toolchain probe: default CUDA flags${Q4E_NVFLAGS:+ + Q4E_NVFLAGS} work"
else
  printf '\n--- retrying with the glibc/CUDA compatibility flags ---\n' >> "$probe_log"
  NVC=("${NV_PROBE[@]}" -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -include "$ROOT/scripts/glibc_cuda_compat.h")
  if "${NVC[@]}" -c -o "$probe_obj" "$probe_src" >> "$probe_log" 2>&1; then
    say "CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h${Q4E_NVFLAGS:+ + Q4E_NVFLAGS} (glibc C23 math vs CUDA headers)"
  else
    cat "$probe_log" >&2
    die "CUDA toolchain probe failed with default flags and with the glibc compatibility flags (log: $probe_log)"
  fi
fi
rm -f -- "$probe_src" "$probe_obj" "$probe_log"
trap - EXIT
# the host files beside the long CUDA compile
"${NV[@]}" -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
NOD2=()   # the DFlash 2 drafter (Q4E_DFLASH2) multiplies in f16: the P100 build only
[ "$ARCH" = sm_60 ] || NOD2=(-DQ4E_NO_D2)
"${NVC[@]}" "${NOD2[@]}" -c -o "$B/q4e_d2.o" "$HERE/src/q4e_d2.cu" &
P3=$!
"${NVC[@]}" ${LEAP_FLAGS:-} -c -o "$B/q4e_leap.o" "$HERE/src/q4e_leap.cu" &
P4=$!
"${NVC[@]}" -c -o "$B/q4e_long.o" "$HERE/src/q4e_long.cu" &
P5=$!
"${NVC[@]}" -c -o "$B/q4e_head.o" "$HERE/src/q4e_head.cu" &
P6=$!
"${NVC[@]}" -c -o "$B/q4e_vit.o" "$HERE/src/q4e_vit.cu" &
P7=$!
"$HOSTCXX" -O3 -std=c++17 -pthread -I "$HERE/third_party" -o "$B/q4e_vis" "$HERE/src/q4e_vis.cpp" &
P8=$!
FIX="$ROOT/engine-mg/tools/sassfix.py"
if [ "$ARCH" = sm_60 ] && [ "${Q4E_SASSFIX:-1}" != 0 ] && [ -f "$FIX" ] && command -v python3 > /dev/null; then
  say "compiling src/q4e.cu, then its registers (12-20 minutes the first time)"
  K="$B/keep"; rm -rf "${K:?}"; mkdir -p "$K"
  # nvcc's own steps with one more behind ptxas
  (cd "$K" && "${NVC[@]}" --keep --keep-dir "$K" --dryrun -c -o "$B/q4e.o" "$HERE/src/q4e.cu" 2>&1 | sed -n 's/^#\$ //p' > steps.sh)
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
  nice -n 5 "${NVC[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
fi
wait "$P1" || die "src/gguf_min.cpp did not compile"
wait "$P2" || die "src/q4e_serve.cpp did not compile"
wait "$P3" || die "src/q4e_d2.cu did not compile"
wait "$P4" || die "src/q4e_leap.cu did not compile"
wait "$P5" || die "src/q4e_long.cu did not compile"
wait "$P6" || die "src/q4e_head.cu did not compile"
wait "$P7" || die "src/q4e_vit.cu did not compile"
wait "$P8" || die "src/q4e_vis.cpp did not compile"
"${NVC[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "$B/q4e_leap.o" "$B/q4e_long.o" "$B/q4e_head.o" "$B/q4e_vit.o" "${LIBS[@]}"
say "done: $B/q4e, $B/q4e_vis"

if [ "${BENCH:-0}" = 1 ]; then
  say "compiling bench/pf_bench.cu (the chunked read against the windows; MAXPOS 40960 for its 36k read)"
  nice -n 5 "${NVC[@]}" -DQ4E_MAXPOS=40960 -o "$B/pf_bench" "$HERE/bench/pf_bench.cu" "$B/gguf_min.o" "$B/q4e_serve.o" "$B/q4e_d2.o" "$B/q4e_leap.o" "$B/q4e_long.o" "$B/q4e_head.o" "$B/q4e_vit.o" "${LIBS[@]}"
  say "done: $B/pf_bench"
fi
