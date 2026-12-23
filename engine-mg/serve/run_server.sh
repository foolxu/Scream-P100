#!/bin/bash
# run_server.sh: start mg_server.py the way an OpenAI-style launcher (or llama-server's command line) starts a model:
#   run_server.sh --model GLIMMER.gguf --alias A --host H --port P [-c CTX]
# The server starts the engine (engine-mg/mg --serve) and the tokenizer (engine-m5n's serve/m5n_tok, llama.cpp's tokenizer) itself.
# PY: a Python with gguf-py and jinja2.
D=$(cd "$(dirname "$0")/.." && pwd)
# reading in chunks of 1024. The cards' power limits stay as you set them: MG_READ_POWER=185:1024 (opt-in) raises them to
# 185 W while a read of 1024+ tokens runs (needs password-less `sudo -n nvidia-smi -pl`; reading a dense 30B is compute-bound)
export MG_CHUNK="${MG_CHUNK:-1024}"
export MG_READ_POWER="${MG_READ_POWER-}"
exec "${PY:-python3}" "$D/serve/mg_server.py" "$@" --engine "${MG_BIN:-$D/mg}" --tok "${MG_TOK:-$D/../engine-m5n/serve/m5n_tok}"
