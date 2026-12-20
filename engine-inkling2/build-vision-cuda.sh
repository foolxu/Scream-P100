#!/bin/bash
# Build only the CUDA projector helper from the llama.cpp source prepared by build.sh.
set -euo pipefail
cd "$(dirname "$0")"
H=$(pwd)
LB="$H/build/llama.cpp"
OUT="$H/build/llama-vision-cuda"
# CUDA 12.0-12.3 accept gcc <= 12, 12.4-12.7 <= 13: pick the newest g++ the toolkit accepts (or honour HOST_CXX)
[ -n "${CUDA:-}" ] && export PATH=$CUDA/bin:$PATH
if [ -z "${HOST_CXX:-}" ]; then
  NVCC=${NVCC:-$(command -v nvcc || true)}
  CUDA_VER=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
  case "$CUDA_VER" in
    12.[0-3]*) gcc_max=12 ;;
    12.[4-7]*) gcc_max=13 ;;
    *) gcc_max=14 ;;
  esac
  for c in g++-$gcc_max g++-$((gcc_max - 1)) g++-$((gcc_max - 2)) g++; do
    if command -v "$c" >/dev/null 2>&1 && [ "$("$c" -dumpversion | cut -d. -f1)" -le "$gcc_max" ]; then
      HOST_CXX=$(command -v "$c"); break
    fi
  done
fi
[ -n "${HOST_CXX:-}" ] || { echo "no host C++ compiler the CUDA toolkit accepts; set HOST_CXX" >&2; exit 1; }

[ -f "$LB/CMakeLists.txt" ] || { echo "Run build.sh first to prepare the pinned llama.cpp source." >&2; exit 2; }
cmake -S "$LB" -B "$OUT" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$HOST_CXX" -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
  -DCMAKE_CUDA_ARCHITECTURES="${INK2_VISION_CUDA_ARCHITECTURES:-60;61}" \
  -DGGML_NATIVE="${INK2_VISION_NATIVE_CPU:-OFF}" \
  -DGGML_CUDA=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF
cmake --build "$OUT" --target mtmd -j "${INK2_VISION_BUILD_JOBS:-1}"
"$HOST_CXX" -O2 -std=c++17 -I"$LB/include" -I"$LB/ggml/include" -I"$LB/tools/mtmd" \
  -o "$H/build/ink2_vis_cuda" "$H/src/ink2_vis.cpp" \
  -L"$OUT/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$OUT/bin"
