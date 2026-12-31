#!/bin/bash
# run_server.sh: start m5n_server.py the way an OpenAI-style launcher (or llama-server's command line) starts a model:
#   run_server.sh --model NANO.gguf --alias A --host H --port P [-c 128k|256k|512k|1m]
# -c: the most context a conversation may take, 128k by default; it takes memory only as the conversation grows (README.md, "Context sizes")
# The server starts the engine (build/m5n --serve) and the tokenizer (serve/m5n_tok) itself. PY: a Python with gguf-py and jinja2.
D=$(cd "$(dirname "$0")/.." && pwd)
# the prompt in chunks of 4096 (KL as one token at a time; their buffers are borrowed from the expert cache while reading); M5N_CHUNK=0: one token at a time. The cards' power limits stay as
# you set them: M5N_READ_POWER=185:2048 (opt-in) raises them to 185 W while a read of 2048+ tokens runs (needs password-less
# `sudo -n nvidia-smi -pl`)
export M5N_CHUNK="${M5N_CHUNK:-4096}"
export M5N_READ_POWER="${M5N_READ_POWER-}"
# the MTP head's drafts, offered only when it is sure enough: the same answers, new code ~25 % faster (0: without it, 1.7 GB less RAM)
export M5N_MTP="${M5N_MTP:-1}"
# ... picked from the 65,536 most common tokens: a draft costs half as much (0: from the whole vocabulary; your own list: tools/mtp_tokens.py)
export M5N_MTP_TOKENS="${M5N_MTP_TOKENS-$D/serve/mtp_tokens.bin}"
# ... and as many as pay: what windows of 1 to 4 tokens cost on two P100 at the start, in ms (31 Dec 2026; the server measures the ones it uses, on any card)
export M5N_WCOST="${M5N_WCOST-7.9,8.9,10.9,13.1}"
# a reply at a temperature shares its noise with its drafts (after 404 Engine), so more of them stand; the same probabilities, a seed gives other words than without it (0: off)
export Q4E_COUPLE="${Q4E_COUPLE:-1}"
# drafts from the conversation itself, checked in windows: the same answers, faster where a reply repeats the conversation (0: none)
export M5N_LOOKUP="${M5N_LOOKUP:-3}"
# the experts a window misses in VRAM are computed by the processor beside each card while the bus brings others: the same bits, no waiting (README.md, "How it works"). auto: five threads a card
# where every card has eight cores of its own and they know AVX-512; a number: that many; 0: they all go over PCIe, as before 31 Dec 2026
export M5N_CPU="${M5N_CPU:-auto}"
# prompts are read in FP16 with short sums, 1.5x faster than FP32 with no loss we can measure; M5N_PF_HALF=0: in FP32 (README.md, "Reading in FP16 or FP32")
# auto: FP16 if the engine was built for sm_60, FP32 if not (a GP102 or GP104 runs FP16 at 1/64 of its FP32 rate)
export M5N_PF_HALF="${M5N_PF_HALF:-auto}"
exec "${PY:-python3}" "$D/serve/m5n_server.py" "$@" --engine "${M5N_BIN:-$D/m5n}" --tok "${M5N_TOK:-$D/serve/m5n_tok}"
