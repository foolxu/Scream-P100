#!/bin/bash
# run_server.sh: start ds4_server.py the way an OpenAI-style launcher (or llama-server's command line) starts a model:
#   run_server.sh --model V4-00001-of-N.gguf --alias A --host H --port P [-c 64k|128k|256k|512k|1m]
# The model's file says which engine it needs: ds4 (V4 Flash) or ds41 (V4.1 Flash, built with MODEL=v41; DS4_ENGRAM: its Engram file)
# PY: a Python with jinja2. DS4_CHUNK: a prompt's chunks (16384). DS4_MTP: the draft head's file (tools/mtp_to_gguf.cpp; V4.1: tools/dspark_to_gguf.cpp),
# DS4_SPEC: its drafts a window (1; V4.1: 2); DS4_LOOKUP: drafts a window from the conversation itself (3; 0: none). DS4_HEAT: how often the cards missed each expert, learned
# while the server runs, for the experts' places in RAM at the next start (empty: none); serve/heat.bin is where it starts from
D=$(cd "$(dirname "$0")/.." && pwd)
B=ds4 S= P=
for x in "$@"; do [ "$P" = --model ] && head -c 4096 "$x" | grep -aq deepseek41 && B=ds41 S=41; P=$x; done
H=${DS4_HEAT-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/ds4/heat$S.bin}
[ -n "$H" ] && [ ! -f "$H" ] && mkdir -p "$(dirname "$H")" && [ -f "$D/serve/heat$S.bin" ] && cp "$D/serve/heat$S.bin" "$H"
export DS4_HEAT=$H
exec "${PY:-python3}" "$D/serve/ds4_server.py" "$@" --engine "${DS4_BIN:-$D/$B}" --tok "${DS4_TOK:-$D/serve/ds4_tok}"
