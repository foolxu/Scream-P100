#!/bin/bash
# build_mock.sh [OUT]: q4e-mock (the serving side, src/q4e_serve.cpp, over the toy engine src/q4e_mock.cpp) with the system's
# C++17 compiler; no CUDA, no GPU. Default OUT: engine-q4e/build/q4e-mock. Beside it q4e_vis, the pictures' preparation, as build.sh
# builds it (test_strata_pictures.py takes both)
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-$D/build/q4e-mock}
mkdir -p "$(dirname "$OUT")"
nice -n 10 ${CXX:-g++} -O2 -std=c++17 -Wall -Wextra -pthread -o "$OUT" "$D/src/q4e_serve.cpp" "$D/src/q4e_mock.cpp"
nice -n 10 ${CXX:-g++} -O3 -std=c++17 -pthread -I "$D/third_party" -o "$(dirname "$OUT")/q4e_vis" "$D/src/q4e_vis.cpp"
echo "$OUT"
