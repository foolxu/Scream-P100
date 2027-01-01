#!/bin/bash
# engine-inkling2/build.sh [--p5000]: builds the Inkling 2 Mini engine (build/ink2_v1, one CUDA program for two Tesla P100,
# sm_60; with --p5000 the same sources for Quadro P5000, sm_61), its
# one-card build (build/ink2_1c from src/ with -DINK2_NC=1 since 26 Nov, src-1c/ is the older one-card source: one card, the
# experts that do not fit in VRAM in RAM; run.sh INK2_CARDS=1), the
# two test builds for several conversations at once (build/ink2_tpb from src-tpb/: production's layout with conversation slots
# and batches; build/ink2_pp from src-pp/: a pipeline, half of the layers on each card; run.sh INK2_MULTI=tpb|pp) and,
# from llama.cpp at commit 690b87d on the CPU (no CUDA in that build): llama-tokenize and gguf-py for the server's tokenizer,
# libmtmd for build/ink2_vis, the picture encoder (the vision projector runs on the CPU; the cards are full of the engine),
# and build/ink2_tok, the same tokenizer as a process that stays up (llama-tokenize takes 0.9 s to start for every request).
# Needs CUDA 12.x (nvcc, cuBLAS), a host compiler nvcc accepts (CUDA 12.0-12.3: g++ <= 12; 12.4-12.7: g++ <= 13; 12.8+: <= 14),
# cmake, curl. HOST_CXX overrides the compiler; otherwise the newest g++ the toolkit accepts is picked. About 1 minute for each
# engine and 3-5 for the llama.cpp part. A build from before pictures (no libmtmd yet) gets only the missing part.
set -euo pipefail
cd "$(dirname "$0")"
H=$(pwd)
MODE=${1:-}
case "$MODE" in
  "") ;;
  --p5000) ;;
  *) echo "build.sh: unknown option '$MODE' (the only one is --p5000)" >&2; exit 1 ;;
esac
ARCH=sm_60
P5000_DEF=()
if [ "$MODE" = --p5000 ]; then
  ARCH=sm_61
  P5000_DEF=(-DINK2_P5000=1)
  B=$H/build-p5000
else
  B=$H/build
fi
mkdir -p "$B"

# --- toolchain: CUDA 12.x (CUDA 13 dropped Pascal), a host compiler it accepts
if [ -n "${CUDA:-}" ]; then
  NVCC=${NVCC:-$CUDA/bin/nvcc}
  export PATH=$CUDA/bin:$PATH
else
  NVCC=${NVCC:-$(command -v nvcc || true)}
fi
[ -n "$NVCC" ] && [ -x "$NVCC" ] || { echo "build.sh: no nvcc (install CUDA 12.x, or set CUDA=<toolkit root>)" >&2; exit 1; }
CUDA_VER=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
case "$CUDA_VER" in
  12.*) ;;
  *) echo "build.sh: CUDA $CUDA_VER: a 12.x toolkit is needed (CUDA 13 dropped Pascal)" >&2; exit 1 ;;
esac
gcc_max=12
cuda_minor=${CUDA_VER#12.}
[ "$cuda_minor" -ge 4 ] && gcc_max=13
[ "$cuda_minor" -ge 8 ] && gcc_max=14
try_cxx() {   # try_cxx NAME: sets HOST_CXX when NAME exists and is not newer than the toolkit accepts
  local c m
  c=$(command -v "$1" 2>/dev/null || true)
  [ -n "$c" ] || return 1
  m=$("$c" -dumpversion 2>/dev/null | cut -d. -f1)
  [ -n "$m" ] && [ "$m" -le "$gcc_max" ] || return 1
  HOST_CXX=$c
}
if [ -n "${HOST_CXX:-}" ]; then
  want=$HOST_CXX
  if ! try_cxx "$want"; then
    echo "build.sh: $want is not a host compiler CUDA $CUDA_VER accepts (gcc $gcc_max at most): set HOST_CXX=g++-$gcc_max" >&2
    exit 1
  fi
else
  for c in g++-$gcc_max g++-$((gcc_max - 1)) g++-$((gcc_max - 2)) g++; do
    try_cxx "$c" && break
  done
  [ -n "${HOST_CXX:-}" ] || { echo "build.sh: no host C++ compiler CUDA $CUDA_VER accepts (gcc $gcc_max at most)" >&2; exit 1; }
fi
NV=("$NVCC" -O2 -std=c++17 -arch=$ARCH "${P5000_DEF[@]}" -ccbin "$HOST_CXX")
# The CUDA translation units get a toolchain probe first:
#   - glibc 2.41 declares C23 cospi/sinpi/cospif/sinpif, whose noexcept specification conflicts with CUDA 12.8's
#     declarations; -U_GNU_SOURCE keeps glibc's declarations out of the CUDA compile, but also hides the GNU pthread
#     and CPU-affinity declarations this engine uses, hence the shared compatibility header;
#   - the default flags are tried first so that, once a CUDA toolkit guards its declarations against glibc's C23
#     ones, the workaround stops being applied automatically (no glibc/CUDA version table here).
# gguf_min.cpp compiles in the same nvcc commands, so the fallback flags and the compatibility header apply to it too.
NV_PROBE=("${NV[@]}")
probe_src="$B/.ink2_toolchain_probe.cu"
probe_obj="$B/.ink2_toolchain_probe.o"
probe_log="$B/.ink2_toolchain_probe.log"
probe_cleanup() { rm -f -- "$probe_src" "$probe_obj"; }
trap probe_cleanup EXIT
cat > "$probe_src" <<'EOF'
// build.sh toolchain probe: CUDA headers must coexist with glibc's C23 math declarations, libstdc++'s pthread clock
// functions and the CPU-affinity declarations inkling2 pins its threads with (the two sides of the glibc/CUDA flag split).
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
__global__ void ink2_probe_kernel(float* p) { p[0] = 1.f; }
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
  echo "build: CUDA toolchain probe: default CUDA flags work"
else
  printf '\n--- retrying with the glibc/CUDA compatibility flags ---\n' >> "$probe_log"
  NVC=("${NV_PROBE[@]}" -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -include "$H/../scripts/glibc_cuda_compat.h")
  if "${NVC[@]}" -c -o "$probe_obj" "$probe_src" >> "$probe_log" 2>&1; then
    echo "build: CUDA toolchain probe: using -U_GNU_SOURCE + scripts/glibc_cuda_compat.h (glibc C23 math vs CUDA headers)"
  else
    cat "$probe_log" >&2
    echo "build: CUDA toolchain probe failed with default flags and with the glibc compatibility flags (log: $probe_log)" >&2
    exit 1
  fi
fi
rm -f -- "$probe_src" "$probe_obj" "$probe_log"
trap - EXIT
echo "== ink2_v1 (nvcc $ARCH, host compiler $HOST_CXX)"
(cd src && "${NVC[@]}" -o "$B/ink2_v1" ink2_v1.cu gguf_min.cpp -lcublas)
echo "== ink2_1c (one card, nvcc $ARCH, host compiler $HOST_CXX)"
(cd src && "${NVC[@]}" -DINK2_NC=1 -DINK2_RING=2048 -o "$B/ink2_1c" ink2_v1.cu gguf_min.cpp -lcublas)
echo "== ink2_tpb (several conversations at once: slots and batches, nvcc $ARCH, host compiler $HOST_CXX)"
(cd src-tpb && "${NVC[@]}" -I../src -o "$B/ink2_tpb" ink2_tpb.cu ../src/gguf_min.cpp -lcublas -lpthread)
echo "== ink2_pp (several conversations at once: a pipeline over the two cards, nvcc $ARCH, host compiler $HOST_CXX)"
(cd src-pp && "${NVC[@]}" -DINK2_RING=2048 -I../src -o "$B/ink2_pp" ink2_pp.cu ../src/gguf_min.cpp   -lcublas -lpthread)
LC=690b87d; LB=$B/llama.cpp
if [ ! -f "$LB/CMakeLists.txt" ] && [ "$MODE" = --p5000 ] && [ -d "$H/build/llama.cpp" ]; then
  ln -s "$H/build/llama.cpp" "$LB"   # CPU-only tokenizer/vision tools are shared with the default build
fi
if [ ! -f "$LB/CMakeLists.txt" ]; then
  echo "== llama.cpp $LC: sources"
  rm -rf "$LB"; mkdir -p "$LB"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/$LC.tar.gz" | tar xz -C "$LB" --strip-components=1
fi
if [ ! -x "$LB/build/bin/llama-tokenize" ] || [ ! -e "$LB/build/bin/libmtmd.so" ]; then
  echo "== llama.cpp $LC: llama-tokenize and libmtmd (CPU)"
  cmake -S "$LB" -B "$LB/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > "$B/llama.cpp.cmake.log"
  cmake --build "$LB/build" --target llama-tokenize mtmd -j "$(nproc)" > "$B/llama.cpp.build.log"
fi
echo "== ink2_vis (pictures, $HOST_CXX)"
"$HOST_CXX" -O2 -std=c++17 -I"$LB/include" -I"$LB/ggml/include" -I"$LB/tools/mtmd" -o "$B/ink2_vis" src/ink2_vis.cpp \
  -L"$LB/build/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$LB/build/bin"
echo "== ink2_tok (the tokenizer that stays up, $HOST_CXX)"
"$HOST_CXX" -O2 -std=c++17 -I"$LB/include" -I"$LB/ggml/include" -o "$B/ink2_tok" src/ink2_tok.cpp \
  -L"$LB/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LB/build/bin"
echo "done: $B/ink2_v1, $B/ink2_1c, $B/ink2_tpb, $B/ink2_pp, $B/ink2_vis, $B/ink2_tok, $LB/build/bin/llama-tokenize"
