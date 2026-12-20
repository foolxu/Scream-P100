# engine-m5n — Mistral 5 Nano on two Tesla P100

Our own engine for Mistral AI's **Mistral 5 Nano** preview (`NemoChonk-Nano-95B-A7B-Preview`: 95.2B parameters, 6.7B active,
512 experts a MoE layer in MXFP4, gated-delta-product and MQA layers, three hyper-connection streams, a multi-token-prediction
head), written from scratch for two Tesla P100 16 GB (sm_60). Not a Strata fork; the model's math follows llama.cpp's
`src/models/nemochonk.cpp`, written from its description.

## Status (19 Dec 2026, two P100 at 125 W)

| | |
|---|---|
| Output | the same as llama.cpp within float error: prompt logits mean KL 0.0001–0.0016 against llama.cpp `b8cf501a3` (CPU), the same top-1 on 152/152 (code), 40/41 (short prose) and 62/64 positions (a 4,198-token document, past the indexer's 2,048 keys) |
| Writing | **57–65 tok/s** one token at a time (code); after a 4,198-token prompt 47–53, after a 33,577-token one 39–43; ~50 through the server |
| Reading | prompts in chunks of 2,048: a 4,198-token prompt at **665 tok/s**, a 33,577-token one at **~600 tok/s**; a conversation's next turn reads only its new tokens |
| Context | 128k tested (K/V: 10 KB a position on each card) |
| Pictures | with the model's mmproj, encoded on the CPU by llama.cpp's mtmd (`serve/m5n_vis`): a 644×504 picture is 431 rows in ~24 s on 14 cores, then read like text; a later turn with the same picture reuses it (tested: the 1969 front page read right, its headline quoted) |
| Not yet | MTP drafts in the server (the head works and is exact, but its drafts do not pay off yet: see below), several conversations at once |

## How it works

- **Every layer on both cards.** GDP heads 12 / 12, MQA query heads 8 / 8 (the single K/V head and the indexer on both), every
  FFN's hidden width halved (dense, shared expert, experts), `latent_up` split by its input, the output vocabulary halved.
  Partial sums meet in 8-byte words (a count and the float) written card to card over P2P (probed at start; mapped host memory
  otherwise): both cards add card 0's + card 1's, so both hold the same bits.
- **Experts that do not fit.** 48 GB of experts: each card keeps its half of every expert in page-locked RAM on its own NUMA node
  and 40–46 % of them in VRAM slots under one LRU (both cards take the same decisions from the same picks). The router reads the
  block's input before the mixer (the model's shortcut), so a missing half is on its way while the mixer runs; the router, the
  latent down projection and the routed experts run on a second stream beside the mixer, the resident halves at once.
- **Attention at depth.** The scores of all 8 query heads of a key in one warp over many blocks, the V sum only over the indexer's
  2,048 positions in order, and the indexer's top-2,048 by a multi-block radix select past 8k: the same bits as one block a
  head, and writing after 33k tokens twice as fast (21 -> 43 tok/s).
- **MXFP4 without a table.** A nibble goes straight to f32 bits (magnitude into exponent/mantissa, the sign to bit 31) against x
  scaled by 2^100, so every product is exact and every sum is the table version's times a power of two: the same bits, no
  conversion instruction. All sums are f32 in a fixed order (a warp a row, then one shuffle tree).
- **Prompts in chunks.** Dense matrices through cuBLAS SGEMM (BF16 widened to f32), the experts as an MXFP4 GEMM layer by layer
  (32 sums a thread) with the halves not in VRAM copied over PCIe, GDP's recurrence and attention token by token in the
  one-token path's arithmetic (2 query heads a block share each K/V row; the indexer reads each key row once for 8 queries). The same KL against llama.cpp as reading one token at a time; the last chunk leaves its experts in the VRAM slots.
- **Verify windows.** Up to 4 tokens through the trunk at once with the one-token path's bits (tested: the same tokens and
  logits). The MTP head (`blk.40`) drafts for them exactly (the written tokens never change), but on these two cards a window
  costs ~2.3 tokens' time and the drafts are accepted 58 % of the time on code and far less on prose, so it is off by default.
- **Serving.** `m5n --serve` speaks the line protocol of our `engine-q4e` (`src/q4e_serve.cpp`, copied unchanged): one
  conversation, prefix reuse through snapshots of the recurrent states. `serve/m5n_server.py` is an OpenAI-compatible server in
  front of it: the GGUF's own Jinja chat template, llama.cpp's tokenizer as a resident process (`serve/m5n_tok.cpp`),
  `[THINK]` as `reasoning_content`, `[TOOL_CALLS]name[ARGS]{...}` as tool calls, and llama-server's `/health`, `/props`,
  `/slots`, `/tokenize`, `/apply-template`.
- **Pictures** (`--mmproj`). `data:` URL pictures in the messages go to `serve/m5n_vis`, llama.cpp's mtmd with the model's
  Pixtral-style encoder on the CPU (the cards hold the model): a picture becomes its encoder rows (each row of patches, then an
  `[IMG_BREAK]` row) and `[IMG_END]`. The server puts a run of `[IMG]` tokens in its place and sends the rows with q4e's GENI
  request; the engine reads a picture cell's row as that position's input vector. Each picture is encoded once (cached by its
  hash, and `img_keys` let a later turn's prefix match it). `--vis-max-tokens` (1024) scales big pictures down, since the CPU
  encode takes about 60 ms a row.

## Requirements

- Two Tesla P100 16 GB, CUDA 12 (nvcc + cuBLAS), g++-13 (or `CXX=...`), about **52 GB of free RAM** for the pinned experts
  (2 × 24.8 GB with the MTP head's) besides the model file's page cache. Our machine has 99 GiB.
- The model: ggml-org's `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (59.9 GB; MXFP4 experts, BF16 dense) from
  `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` on Hugging Face, under the Mistral 5 Ecosystem Open-Weight License. For
  pictures also `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.83 GB, the same repository).
- For the server and the checks: a llama.cpp that knows NemoChonk (`b8cf501a3` or newer) built as a library, and Python 3 with
  llama.cpp's `gguf-py`, `jinja2` and `numpy`.

## Build

```bash
bash engine-m5n/build.sh                       # -> engine-m5n/m5n (~1 minute; waits while free RAM is low)
L=/path/to/llama.cpp
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/serve/m5n_tok engine-m5n/serve/m5n_tok.cpp \
    -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -I$L/tools/mtmd -o engine-m5n/serve/m5n_vis engine-m5n/serve/m5n_vis.cpp \
    -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin   # pictures (a CPU build of llama.cpp is enough)
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include -o engine-m5n/ref/ref_dump engine-m5n/ref/ref_dump.cpp \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
```

## Run

```bash
# an OpenAI-compatible server on :8080 (loads in ~2 minutes)
PY=python3 bash engine-m5n/serve/run_server.sh --model /data/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --alias mistral5-nano --host 127.0.0.1 --port 8080 -c 131072 \
    --mmproj /data/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf      # (optional: pictures)
python3 engine-m5n/serve/test_picture.py 8080 picture.jpg               # a picture, then the next turn
# the test program: token ids (int32) in, greedy tokens out
engine-m5n/m5n --model NANO.gguf --tokens prompt.bin --gen 64 [--dump DIR] [--ctx 8192]
```

## Checking a change

```bash
bash engine-m5n/tools/test_ref.sh NANO.gguf                 # llama.cpp's reference for tools/prompts/*.txt (CPU)
GEN=64 bash engine-m5n/tools/test_m5n.sh NANO.gguf c_code   # KL, top-1 and the text against the reference
GEN=64 bash engine-m5n/tools/sweep.sh NANO.gguf c_code "old;dec=1"   # one load, several kernel settings, cmp of their logits
```

A change meant to keep the bits shows "the same logits" in `sweep.sh`; one that changes the order of a sum is checked by KL
and top-1 on all four prompts (`d_long` with `LAST=64`).

## Switches

| Variable | Default | What it does |
|---|---|---|
| `M5N_CHUNK` | 0 (test program), 2048 (`run_server.sh`) | prompts in chunks of this many tokens; 0: one token at a time |
| `M5N_READ_POWER` | off (test program), `185:2048` (`run_server.sh`) | the cards' power limit while a long prompt is read (`sudo -n nvidia-smi -pl`) |
| `M5N_PF_GEMM` | 2 | the chunk's experts as a GEMM (2: 32 sums a thread; 1: the first version, the same bits); 0: the one-token path's bits |
| `M5N_OVL` | 1 | a MoE block's router, latent down and routed experts on a second stream beside the mixer (they need only the block's input) |
| `M5N_ATTN2`, `M5N_TOPK2`, `M5N_GDP2`, `M5N_ATTNT`, `M5N_IDX2` | 1, 1, 1, 2, 1 | the faster attention and indexer top-k when writing, the chunk's GDP steps, attention (2 query heads a block) and indexer scores; 0 (or 1 for `M5N_ATTNT`): the first kernels. All of them keep the bits |
| `M5N_MV3`, `M5N_ROUTER2` | 1, 1 | writing: matrix x vector with x through L1 (+2.9 %), the router's top-10 merged by one warp (the same picks); 0: the first kernels |
| `M5N_VIS_THREADS`, `M5N_VIS_MAX_TOKENS` | 14, 1024 | the server's picture encoder: CPU threads, a picture's most rows |
| `M5N_XCHG=host` | P2P | the exchange through mapped host memory |
| `M5N_SNAPS`, `M5N_SNAP_EVERY` | 12, 4096 | snapshots of the recurrent states for prefix reuse |
| `M5N_MTP=0` | head loaded (`run_server.sh`: 0) | skip the MTP head (saves ~265 MB VRAM for expert slots, and 1.7 GB RAM) |
| `M5N_EFFORT`, `M5N_TEMP`, `M5N_TOP_P` | high, 0.7, 0.95 | the server's defaults when a request sets none |
| `M5N_WIN`, `M5N_DRAFTS`, `M5N_MTP_K`, `M5N_SWEEP`, `M5N_OLD` | – | the test program: verify windows, known drafts, MTP drafts, several runs, phase 1 kernels |

## Files

`src/m5n.cu` (loader, both cards, the token / chunk / window paths, serving), `src/m5n_kern.cuh` (one-token kernels),
`src/m5n_pf.cuh` (chunk kernels), `src/m5n_win.cuh` (window and MTP kernels), `src/m5n_power.hpp` (read power, from
`engine-q4e`), `src/gguf_min.*` and `src/q4e_serve.*` (from `engine-q4e`), `serve/` (server, tokenizer, picture encoder `m5n_vis.cpp`, tests), `tools/`
(reference, comparison, sweeps), `bench/mb_gemm.cu` (cuBLAS FP32 / FP16 on a chunk's biggest GEMM).
