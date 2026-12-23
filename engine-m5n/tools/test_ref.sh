#!/bin/bash
# test_ref.sh (18 Dec 2026): llama.cpp's reference dumps for engine-m5n's prompts (CPU, no cards needed), into test/<name>/.
#   test_ref.sh MODEL.gguf [names...]   (default: all prompts in tools/prompts/*.txt)
set -u
D=$(cd "$(dirname "$0")/.." && pwd)
MODEL=$1; shift
REF=${REF:-$D/ref/ref_dump}   # built from ref/ref_dump.cpp against a llama.cpp that knows NemoChonk (README)
mkdir -p "$D/test"
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls "$D/tools/prompts" | sed 's/\.txt$//'))
for n in "${names[@]}"; do
  out="$D/test/$n/ref"; mkdir -p "$out"
  t0=$(date +%s)
  nice -n 5 "$REF" "$MODEL" "$out" --prompt "$(cat "$D/tools/prompts/$n.txt")" --names "${NAMES:-l_out-,result_norm}" --threads ${THREADS:-14} --last ${LAST:-0} > "$out/log.txt" 2>&1
  echo "$n: rc=$? $(( $(date +%s) - t0 )) s, $(grep -E 'tokens|next token' "$out/log.txt" | tr '\n' ' ')"
done
