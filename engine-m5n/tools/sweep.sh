#!/bin/bash
# sweep.sh (19 Dec 2026): the model loaded once, the prompt test/NAME/ref/tokens.bin (and GEN tokens) once a kernel configuration
# (M5N_SWEEP, see m5n.cu), then each run's logits and written tokens against run 0's with cmp (phase 2 kernels keep the bits).
# Needs both cards free (no other program on them).
#   sweep.sh MODEL.gguf NAME "old;dec=1;dec=0;up=4,dn=4"      (GEN=64 LAST=0 CTX=8192 by default)
set -u
D=$(cd "$(dirname "$0")/.." && pwd)
MODEL=$1; n=$2; SW=$3
ref="$D/test/$n/ref"; out="$D/test/$n/sw"
mkdir -p "$out"; rm -f "$out"/logits*.bin "$out"/out_tokens*.bin
nv=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$nv" -eq 0 ] || { echo "the cards are busy ($nv programs), stop"; exit 1; }
t0=$(date +%s)
M5N_SWEEP="$SW" "${BIN:-$D/m5n}" --model "$MODEL" --tokens "$ref/tokens.bin" --dump "$out" --gen ${GEN:-64} --last ${LAST:-0} \
    --ctx ${CTX:-8192} > "$out/log.txt" 2>&1
echo "== $n: rc=$? $(( $(date +%s) - t0 )) s"
grep -E "m5n: (run|prompt|[0-9]+ tokens written|exchange|the router|card)" "$out/log.txt"
for f in "$out"/logits.r*.bin; do
  [ -e "$f" ] || continue
  r=${f##*/logits.}; r=${r%.bin}
  if cmp -s "$out/logits.bin" "$f"; then l="the same logits"; else l="OTHER LOGITS"; fi
  if cmp -s "$out/out_tokens.bin" "$out/out_tokens.$r.bin"; then t="the same tokens"; else t="OTHER TOKENS"; fi
  echo "$r against run 0: $l, $t"
done
if [ -f "$D/test/$n/m5n/logits.bin" ] && [ "$(stat -c %s "$D/test/$n/m5n/logits.bin")" = "$(stat -c %s "$out/logits.bin")" ]; then
  cmp -s "$D/test/$n/m5n/logits.bin" "$out/logits.bin" && echo "run 0 against test/$n/m5n (an earlier run): the same logits" \
    || echo "run 0 against test/$n/m5n (an earlier run): OTHER LOGITS"
fi
