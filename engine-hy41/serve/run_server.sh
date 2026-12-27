#!/bin/bash
# run_server.sh: start hy41_server.py the way an OpenAI-style launcher starts a model:
#   run_server.sh --model WEIGHTS_DIR --port P [--alias A] [--host H] [-c 64k|128k|256k|512k]
# HY41_ENGRAM: the GGUF file with the Engram table (none: the one .gguf file in WEIGHTS_DIR). PY: a Python with jinja2 and tokenizers.
# HY41_READ_POWER=150 (opt-in): the cards' power limit while a long prompt is read; without it no limit is ever touched.
D=$(cd "$(dirname "$0")/.." && pwd)
exec "${PY:-python3}" "$D/serve/hy41_server.py" "$@" --engine "${HY41_BIN:-$D/hy41}"
