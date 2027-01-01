#!/bin/bash
# build.sh [--p5000] [OUT]: build engine-hy41 (Hy4.1 flash on two P100, or on two Quadro P5000 with --p5000) with nvcc.
# ARCH=sm_75 for tests on another card. No build under 12 GiB free RAM.
# --p5000: sm_61 with -DHY41_P5000=1 (f32 prompt/expert paths), default output build-p5000/hy41, no sassfix.
# The sm_60 build runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the reading path's FP16
# products (the same instructions, other register numbers; read back and compared), so the results keep every bit. Some minutes more the first
# time (the plans are kept in ~/.cache/sassfix). HY41_SASSFIX=0, or no python3: plain nvcc.
# MAIN=bench/mb_pf.cu builds that file alone (a benchmark).
set -u
D=$(cd "$(dirname "$0")" && pwd)
P5000=0
if [ "${1:-}" = "--p5000" ]; then P5000=1; shift; fi
if [ "$P5000" = 1 ]; then OUT=${1:-$D/build-p5000/hy41}; else OUT=${1:-$D/hy41}; fi
MAIN=${MAIN:-src/hy41.cu}
ARCH=${ARCH:-sm_60}
P5000_DEF=
if [ "$P5000" = 1 ]; then
  case "$ARCH" in sm_60|sm_61) ARCH=sm_61 ;; *) echo "build: ARCH=$ARCH: --p5000 builds sm_61"; exit 1 ;; esac
  P5000_DEF=-DHY41_P5000=1
fi
mkdir -p "$(dirname "$OUT")"
[ "$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)" -lt "${MIN_GIB:-12}" ] && { echo "build: too little free RAM"; exit 1; }
CXX=${CXX:-g++-13}; PY=${PY:-python3}
FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
if [ "$ARCH" != sm_60 ] || [ "${HY41_SASSFIX:-1}" = 0 ] || [ ! -f "$FIX" ] || ! command -v "$PY" > /dev/null; then FIX=; fi
W=$(mktemp -d "${TMPDIR:-/tmp}/hy41build.XXXXXX"); trap 'rm -rf "$W"' EXIT
NV=(nvcc -O3 -std=c++17 -arch="$ARCH" $P5000_DEF -ccbin "$CXX" -diag-suppress 177 -lineinfo ${NVFLAGS:-})
# The CUDA translation unit gets a toolchain probe first (NVFLAGS are optional extra CUDA-side flags):
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     and CPU-affinity declarations the CUDA source and CPU experts use, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
# Host files (gguf_min.cpp, q4e_serve.cpp, hy41_cpu*.cpp) always keep the plain compiler flags; they need normal GNU declarations.
NV_PROBE=("${NV[@]}")
probe_src="$W/.hy41_toolchain_probe.cu"
probe_obj="$W/.hy41_toolchain_probe.o"
probe_log="$W/.hy41_toolchain_probe.log"
cat > "$probe_src" <<'EOF'
// build.sh toolchain probe: CUDA headers must coexist with glibc's C23 math declarations, libstdc++'s pthread clock
// functions and the CPU-affinity declarations hy41 uses (the two sides of the glibc/CUDA flag split).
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
__global__ void hy41_probe_kernel(float* p) { p[0] = 1.f; }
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
  echo "build: CUDA toolchain probe: default CUDA flags${NVFLAGS:+ + NVFLAGS} work"
else
  printf '\n--- retrying with the glibc/CUDA compatibility flags ---\n' >> "$probe_log"
  NVC=("${NV_PROBE[@]}" -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -include "$D/../scripts/glibc_cuda_compat.h")
  if "${NVC[@]}" -c -o "$probe_obj" "$probe_src" >> "$probe_log" 2>&1; then
    echo "build: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h${NVFLAGS:+ + NVFLAGS} (glibc C23 math vs CUDA headers)"
  else
    cat "$probe_log" >&2
    echo "build: CUDA toolchain probe failed with default flags and with the glibc compatibility flags" >&2
    exit 1
  fi
fi
rm -f -- "$probe_src" "$probe_obj" "$probe_log"
O=
if [ "$MAIN" = src/hy41.cu ]; then
  if [ "$P5000" = 1 ]; then
    AVX2=1   # the P5000 build is for processors without AVX-512
  elif [ -z "${AVX2:-}" ]; then
    # the processor's experts: AVX-512 code, or AVX2 on a machine without it (AVX2=1 / AVX2=0: a build for another machine). The engine checks at the start
    AVX2=0; for f in avx512f avx512bw avx512dq avx512vl; do grep -qw "$f" /proc/cpuinfo || AVX2=1; done
  fi
  [ "$AVX2" = 1 ] && CF="-mavx2 -mfma -mf16c -mbmi2" || CF="-mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mbmi2 -mprefer-vector-width=256"
  "$CXX" -O3 -std=c++17 -Wall ${CPUFLAGS:-$CF} -c "$D/src/hy41_cpu.cpp" -o "$W/cpu.o" & P1=$!
  "$CXX" -O2 -std=c++17 -c "$D/src/gguf_min.cpp" -o "$W/gguf.o" & P2=$!
  "$CXX" -O2 -std=c++17 -c "$D/src/q4e_serve.cpp" -o "$W/serve.o" & P3=$!
  O="$W/cpu.o $W/gguf.o $W/serve.o"
fi
if [ -z "$FIX" ]; then
  "${NVC[@]}" -c -o "$W/main.o" "$D/$MAIN" || exit 1
else   # nvcc's own steps with one more behind ptxas
  mkdir -p "$W/k"; cd "$W/k"
  "${NVC[@]}" --keep --keep-dir "$W/k" --dryrun -c -o "$W/main.o" "$D/$MAIN" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
  awk -v py="$PY" -v fix="$FIX" -v names="${HY41_SASSFIX_KERNELS:-k_gm,k_ex,k_gm8,k_ex8,k_band_s,k_band_v}" '
    /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); match($0, /"[^"]+\.ptx"/); print "if ! have_cubin " substr($0, RSTART, RLENGTH) " \"" c "\"; then"; inp = 1 } }
    { print $0 " || exit 1" }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print py " \"" fix "\" \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1"; print "keep_cubin \"" c "\""; print "fi" } }
  ' "$W/steps.sh" > "$W/steps2.sh"
  # the machine code of the last builds, by their PTX: a change of host code alone needs no ptxas and no sassfix
  { cat <<'K'
CC=${SASSFIX_CACHE:-$HOME/.cache/sassfix}/cubin; mkdir -p "$CC"
have_cubin() { CK=$CC/$( { cat "$1" "$FIXPY"; echo "$FIXNAMES"; } | md5sum | cut -c1-32); [ -s "$CK" ] && cp "$CK" "$2" && touch "$CK" && echo "cubin: as before"; }
keep_cubin() { cp "$1" "$CK.$$" && mv "$CK.$$" "$CK"; ls -t "$CC" | tail -n +9 | while read -r f; do rm -f "$CC/$f"; done; }
K
    cat "$W/steps2.sh"; } > "$W/steps3.sh" && mv "$W/steps3.sh" "$W/steps2.sh"
  export FIXPY="$FIX" FIXNAMES="${HY41_SASSFIX_KERNELS:-k_gm,k_ex,k_gm8,k_ex8,k_band_s,k_band_v}"
  grep -q "$FIX" "$W/steps2.sh" || { echo "error: no ptxas step found for sassfix (HY41_SASSFIX=0 builds without it)"; exit 1; }
  SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash "$W/steps2.sh" > "$W/log" 2>&1 || { grep -iE "error|refused|FAILED" "$W/log" | head -30; tail -3 "$W/log"; exit 1; }
  grep -iE "warning|refused|left as|cubin: as" "$W/log" | head -20
  grep "^sassfix.*HFMA2" "$W/log" | awk '{a += $(NF-2); b += $NF; n++} END {if (n) print "sassfix: " n " kernels, bank conflicts " a " -> " b}'
fi
if [ -n "$O" ]; then wait $P1 && wait $P2 && wait $P3 || exit 1; fi
if [ -n "$O" ] || grep -q "<cublas" "$D/$MAIN"; then O="$O -lcublas"; fi
nvcc -arch="$ARCH" -ccbin "$CXX" -o "$OUT.new" "$W/main.o" $O -lpthread && mv "$OUT.new" "$OUT" && echo "build: $OUT"
