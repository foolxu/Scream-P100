#!/bin/bash
# test_m5n.sh (18 Dec 2026): engine-m5n on the prompts llama.cpp's reference already ran (test/<name>/ref), then the comparison.
# Needs both cards free (no other program on them). LAYERS=1: also every block's streams (short prompts only). GEN=N: then N tokens greedy.
# OUTDIR=name: results in test/<name>/<OUTDIR> (default m5n); M5N_CHUNK=1024 etc. pass through to the engine (the prompt in chunks).
#   test_m5n.sh MODEL.gguf [names...]
set -u
D=$(cd "$(dirname "$0")/.." && pwd)
MODEL=$1; shift
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls "$D/test"))
for n in "${names[@]}"; do
  ref="$D/test/$n/ref"; out="$D/test/$n/${OUTDIR:-m5n}"; mkdir -p "$out"
  [ -f "$ref/tokens.bin" ] || { echo "$n: no reference"; continue; }
  nv=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$nv" -eq 0 ] || { echo "$n: the cards are busy ($nv programs), stop"; exit 1; }
  t0=$(date +%s)
  env ${LAYERS:+M5N_DUMP_LAYERS=1} "$D/m5n" --model "$MODEL" --tokens "$ref/tokens.bin" --dump "$out" --gen ${GEN:-0} --last ${LAST:-0} \
      --ctx ${CTX:-8192} > "$out/log.txt" 2>&1
  echo "== $n: rc=$? $(( $(date +%s) - t0 )) s"
  grep -E "m5n:|tokens:" "$out/log.txt" | tail -6
  "${PY:-python3}" "$D/tools/compare.py" "$ref" "$out" 40 2>&1 | tail -45
  if [ "${GEN:-0}" -gt 0 ]; then
    echo "-- written:"; "${PY:-python3}" "$D/tools/detok.py" "$MODEL" "$out/out_tokens.bin"
  fi
done
