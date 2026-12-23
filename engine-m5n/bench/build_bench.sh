#!/bin/bash
# build_bench.sh SRC.cu OUT [KERNELS]: a kernel bench built as the engine is: sassfix.py behind ptxas for KERNELS (none: plain nvcc)
set -eu
S=$(readlink -f "$1"); O=$(readlink -m "$2"); N=${3:-}; D=$(cd "$(dirname "$0")/.." && pwd); FIX=${SASSFIX:-$D/../engine-mg/tools/sassfix.py}
W=$(mktemp -d "${TMPDIR:-/tmp}/bb.XXXXXX"); trap 'rm -rf "$W"' EXIT
F="-O3 -std=c++17 -arch=sm_60 -ccbin ${CXX:-g++-13} -diag-suppress 177 -Xptxas -v"
cd "$W"
if [ -z "$N" ]; then nvcc $F -c -o m.o "$S" 2> v.txt; else
  nvcc $F --keep --keep-dir "$W" --dryrun -c -o "$W/m.o" "$S" 2>&1 | sed -n 's/^#\$ //p' > steps.sh
  awk -v fix="$FIX" -v names="$N" '
    /^[A-Za-z_][A-Za-z_0-9]*=/ { p = index($0, "="); v = substr($0, p + 1); gsub(/"/, "\\\"", v); print "export " substr($0, 1, p) "\"" v "\""; next }
    { print $0 " || exit 1" }
    /(^|[ \/"])ptxas / { if (match($0, /-o "[^"]+\.cubin"/)) { c = substr($0, RSTART + 4, RLENGTH - 5); print "python3 \"" fix "\" \"" c "\" \"" c ".fix\" " names " && mv \"" c ".fix\" \"" c "\" || exit 1" } }
  ' steps.sh > steps2.sh
  SASSFIX_QUIET=1 SASSFIX_CACHE="${SASSFIX_CACHE:-$HOME/.cache/sassfix}" bash steps2.sh 2> v.txt || { tail -5 v.txt; exit 1; }
fi
nvcc -arch=sm_60 -ccbin "${CXX:-g++-13}" -o "$O" m.o -lcublas
awk '/Compiling entry function|Function properties/ { n = $0 } /Used [0-9]+ registers/ { match(n, /k_[a-zA-Z0-9_]+/); print substr(n, RSTART, 46) ": " $0 }' v.txt | sed 's/ptxas info *://' | grep -E "${SHOW:-.}" || true
