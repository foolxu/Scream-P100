#!/bin/bash
# build.sh [OUT]: build engine-hy41 (Hy4.1 flash on two P100) with nvcc. ARCH=sm_75 for tests on another card. No build under 12 GiB free RAM.
# The sm_60 build runs engine-mg/tools/sassfix.py between ptxas and fatbinary: it takes the register bank conflicts out of the reading path's FP16
# products (the same instructions, other register numbers; read back and compared), so the results keep every bit. Some minutes more the first
# time (the plans are kept in ~/.cache/sassfix). HY41_SASSFIX=0, or no python3: plain nvcc.
# MAIN=bench/mb_pf.cu builds that file alone (a benchmark).
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$D/hy41}; MAIN=${MAIN:-src/hy41.cu}
ARCH=${ARCH:-sm_60}
[ "$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)" -lt "${MIN_GIB:-12}" ] && { echo "build: too little free RAM"; exit 1; }
CXX=${CXX:-g++-13}; PY=${PY:-python3}
FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
if [ "$ARCH" != sm_60 ] || [ "${HY41_SASSFIX:-1}" = 0 ] || [ ! -f "$FIX" ] || ! command -v "$PY" > /dev/null; then FIX=; fi
W=$(mktemp -d "${TMPDIR:-/tmp}/hy41build.XXXXXX"); trap 'rm -rf "$W"' EXIT
F="-O3 -std=c++17 -arch=$ARCH -ccbin $CXX -diag-suppress 177 -lineinfo ${NVFLAGS:-}"
O=
if [ "$MAIN" = src/hy41.cu ]; then
  # the processor's experts need AVX-512 code; whether the machine has it is checked when the engine starts
  "$CXX" -O3 -std=c++17 -Wall ${CPUFLAGS:--mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mbmi2 -mprefer-vector-width=256} -c "$D/src/hy41_cpu.cpp" -o "$W/cpu.o" & P1=$!
  "$CXX" -O2 -std=c++17 -c "$D/src/gguf_min.cpp" -o "$W/gguf.o" & P2=$!
  "$CXX" -O2 -std=c++17 -c "$D/src/q4e_serve.cpp" -o "$W/serve.o" & P3=$!
  O="$W/cpu.o $W/gguf.o $W/serve.o"
fi
if [ -z "$FIX" ]; then
  nvcc $F -c -o "$W/main.o" "$D/$MAIN" || exit 1
else   # nvcc's own steps with one more behind ptxas
  mkdir -p "$W/k"; cd "$W/k"
  nvcc $F --keep --keep-dir "$W/k" --dryrun -c -o "$W/main.o" "$D/$MAIN" 2>&1 | sed -n 's/^#\$ //p' > "$W/steps.sh"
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
[ -n "$O" ] && O="$O -lcublas"
nvcc -arch="$ARCH" -ccbin "$CXX" -o "$OUT.new" "$W/main.o" $O -lpthread && mv "$OUT.new" "$OUT" && echo "build: $OUT"
