#!/bin/bash
# run_server.sh: start m5n_server.py the way an OpenAI-style launcher (or llama-server's command line) starts a model:
#   run_server.sh --model NANO.gguf --alias A --host H --port P [-c CTX]
# The server starts the engine (build/m5n --serve) and the tokenizer (serve/m5n_tok) itself. PY: a Python with gguf-py and jinja2.
D=$(cd "$(dirname "$0")/.." && pwd)
# the prompt in chunks of 2048 (KL as one token at a time), 185 W while a read of 2048+ tokens runs (needs password-less
# `sudo -n nvidia-smi -pl`; M5N_READ_POWER= turns it off); M5N_CHUNK=0: one token at a time
export M5N_CHUNK="${M5N_CHUNK:-2048}"
export M5N_READ_POWER="${M5N_READ_POWER-185:2048}"
# the server writes one token at a time: no MTP head (~265 MB more VRAM for the expert cache)
export M5N_MTP="${M5N_MTP:-0}"
exec "${PY:-python3}" "$D/serve/m5n_server.py" "$@" --engine "${M5N_BIN:-$D/m5n}" --tok "${M5N_TOK:-$D/serve/m5n_tok}"
