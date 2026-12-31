# engine-ds4: DeepSeek V4 Flash and V4.1 Flash on two Tesla P100

Our own CUDA engine for two DeepSeek models on two 16 GB P100s, with the experts in RAM and a CPU that helps:
- **V4 Flash**: 284B, 43 layers of 256 experts, 6 a token, as Unsloth's `UD-Q2_K_XL` GGUF (97 GB);
- **V4.1 Flash** (the 1214 release): 552B, 40 layers of 384 experts, 6 a token, as ISTA DASLab's `IQ1_M` GGUF (121 GB), and beside it the Engram
  table, 197B more (111 GB), which stays on the disk. [Its own part of this page](#deepseek-v41-flash).

Written from scratch with what engine-q4e (Qwen4) and engine-m5n (Mistral 5 Nano) taught us. Our server talks to the engine over
[Strata](https://github.com/Niko1221/Strata)'s line protocol.

> ⚠️ **Test build.** We measured it on one machine; one more has run V4.1 Flash since, [without a P100](#other-machines). Reports are welcome in the
> [issues](https://github.com/Megla123/Scream-P100/issues): your cards, CPU and RAM, the engine's first lines and its tok/s.

![DeepSeek V4 Flash 284B on two Tesla P100: 50 tok/s writing, 974 reading 16k tokens, 97 GB of weights, the CPU as a third processor](../docs/ds4-1225.jpg)

## Speed of V4 Flash (23 Dec 2026)
Two P100 16 GB at 175 W (PCIe x16, card to card), i9-10900X, 147 GB of RAM in unequal DIMMs, one conversation, greedy.

| Reading | s | tok/s | first version | | Writing, 200-300 tokens | tok/s | with the model's draft head |
|---|---:|---:|---:|---|---|---:|---:|
| 30,855 tokens | 32.9 | **937** | 543 | | code | 39.4 | **51.0** |
| 16,384 | 16.8 | **974** | | | an essay | 41.1 | **50.4** |
| 8,192 | 8.6 | **953** | 619 | | reasoning | 38.9 | **49.1** |
| 3,648 | 4.7 | **782** | 602 | | after 30,855 tokens | 37.2 | **46.0** |
| 2,000 | 3.0 | 665 | | | | | |
| 1,000 | 2.5 | 405 | 346 | | | | |
| 300 | 1.6 | 185 | 197 | | | | |
| 16 to 33 (server) | 0.4 to 0.6 | | | | | | |

"First version" was published the same morning. Through the server a 19,806-token prompt was read at 913 tok/s.
Short prompts are bound by the experts they miss, not by arithmetic: a new subject brings in 1,800 to 3,000 of them. Loading takes ~150 s.

**Right?** Logits against llama.cpp's CPU path on the same file:

| | Tokens | mean KL | the same top-1 | the text's mean -log p, llama.cpp / ours |
|---|---:|---:|---:|---|
| token by token | 456 | 0.019 | 427 | 2.281 / 2.279 |
| one chunk, shared with the CPU | 456 | 0.020 | 426 | 2.281 / 2.289 |
| one chunk, a third of the experts' work on the CPU | 3,973 | 0.016 | 3,721 | 1.867 / 1.872 |
| the same without the CPU | 3,973 | 0.015 | 3,744 | 1.867 / 1.869 |

llama.cpp's CPU path rounds activations to 8 bits itself, so part of this is its own. The noise of a mean -log p is 0.004 for the long text and 0.011 for the short one.

## DeepSeek V4.1 Flash
![DeepSeek V4.1 Flash 552B on two Tesla P100: 42 tok/s writing, 1,278 reading 16k new tokens, a 111 GB table on the SSD](../docs/ds41-1225.jpg)

Nearly twice the parameters of V4 Flash, and it reads long prompts faster: its experts take 1.8 bits a weight instead of 2.6, and its last layers skip
most of a prompt. The same two cards at 175 W, the same PC, one conversation, greedy; the model and the Engram table on a SATA SSD.

| Reading | a new text | | the same text again | | | Writing 200-300 tokens | tok/s | with DSpark, its drafter |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 30,855 tokens | 27.4 s | **1,125** | 26.4 s | 1,169 | | code | 34.3 | **43.5** |
| 16,384 | 12.8 s | **1,278** | 12.7 s | 1,294 | | an essay | 36.0 | **37.3** |
| 8,192 | 9.7 s | 847 | 7.6 s | 1,079 | | reasoning | 35.7 | **43.9** |
| 3,648 | 6.3 s | 583 | 5.0 s | 725 | | after 30,855 tokens | 35.2 | 35.4 |
| 2,000 | 4.9 s | 409 | 3.9 s | 518 | | | | |
| 1,000 | 4.0 s | 252 | 3.2 s | 314 | | | | |
| 300 | 2.5 s | 119 | 2.0 s | 154 | | | | |

"A new text": no expert in VRAM and none of the Engram table's rows in the page cache. "Again": the experts of the text before are there, and the rows.
Reading and the writing without DSpark were timed with no drafter loaded; with it new texts were read within 3 % of this. Runs differ: 30,855 tokens
took between 22.5 s (1,374 tok/s) and 27.4 s on the same day, 16,384 between 12.7 and 15.7 s. Through the server a 19,781-token prompt was read at 992 tok/s (963 with the drafter).

**Right?** Against llama.cpp's CPU path (commit 00756de) on the same files:

| | Tokens | mean KL | the same top-1 |
|---|---:|---:|---:|
| windows of 3 tokens | 456 | 0.014 | 95.2 % |
| one chunk, shared with the CPU | 3,973 | 0.0052 | 97.2 % |
| the same without the CPU | 3,973 | 0.0055 | 97.0 % |

**What is different in V4.1, and how the engine does it**
- **IQ1 and IQ2 experts.** Eight mixes of IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S. The cards and the CPU (AVX-512 VNNI) compute them from the codes: grid indexes
  become two bits a value once, at the start, and nothing is stored larger than in the file.
- **Engram.** Two layers read 24 rows a token from a table of 768 million short ones, picked by a hash of the last tokens. The table stays on the disk; 96 readers
  fetch a chunk's rows ahead of the layer that needs them. A fast SSD helps with new texts.
- **Shared compressed rows.** Most layers read the rows and the picks of an earlier one, so a long context takes little memory. The layers behind
  the last source compute only the tokens that still count: of a chunk in the middle of a prompt, none.
- **The CPU** takes 40 % of a long chunk's experts here (V4: 36 %).
- **DSpark**, the model's own drafter: three more layers that read what goes into layers 37 to 39 and draft up to two tokens in one pass (~4 ms). 88 to
  92 % of its drafts stand on code and reasoning, 70 to 74 % on the essay. Its experts are used very unevenly: 176 of the 384 make 96 % of the picks
  over 18 prompts (`tools/dspark_keep.txt`), so only those are kept, 1 GB a card, all in VRAM. A drafter that lacks an expert now and then only guesses
  worse: the model checks every draft before it is written.
- **Drafts and exactness** (with `DS4_CPU_THREADS=0`): windows of one and of two tokens give the same logits to the bit, windows of three round
  differently: KL 0.0001 to 0.0005 between them, another best token at 4 of 710 positions, where the two best were less than 0.25 apart. With two
  drafts a window the code and the reasoning were the same as without drafts, 300 of 300 tokens, while the essay and a continued text took another turn at
  such a near tie; with one draft the essay was the same too. `DS4_SPEC=1 DS4_LOOKUP=0` keeps to windows of two.
- **A reply is not repeatable to the bit** while the CPU computes experts: who takes a missing one, a card or the CPU, depends on who is free first, and their
  roundings differ. Of 24 greedy tokens the test's repeats kept 14 to 24. With `DS4_CPU_THREADS=0` all repeats were identical, at a lower speed.

**What it needs:** about 115 GB of page-locked RAM for the experts, so **128 GB is the minimum** (measured with 147 GB; [with 128 GB](#other-machines) it runs when little else does), 232 GB of
disk (244 with the drafter's files), and the CPU as above. Loading takes about 5 minutes from a SATA SSD.

**Quadro P5000 (sm_61).** `bash build.sh --p5000` builds the P5000 engine (sm_61, `-DDS4_P5000=1`) in `build-p5000/ds4`;
`MODEL=v41 bash build.sh --p5000` builds V4.1 in `build-p5000/ds41`. The default sm_60 build, its output names and its
P100 bits are unchanged. New code is behind `#if DS4_P5000` (default 0); there is no runtime DP4A switch and no activation
quantization: the hot prompt/expert `tile_run`/`tile8` paths widen weights and activations once per step into f32 shared
tiles and sum with `fmaf`, and the remaining f16-pair arithmetic uses f32 `p5_*` helpers with the P100's f16 storage
layouts. On synthetic tiny models (6 layers V4 / 9 layers V4.1, 16 experts, 4,096 vocabulary, 16 tokens) the P5000 and
sm_60 builds choose the same top-1 at 16/16 positions: logits KL mean 1.8e-6 / 9.1e-7, worst 3.7e-6 / 2.3e-6;
`result_norm` relative error mean 1.2e-3 / 7.3e-4; reading 16 tokens takes 0.13 s against 0.27 s (V4) and 0.27 s against
0.65 s (V4.1).

**Real V4 Flash (`UD-Q2_K_XL`, 43 layers, 256 experts, 129,280 vocabulary).** On this host (two P5000, 16-core
Threadripper, 200 GiB memlock) the P5000 build loaded 93.2 GB page-locked in 13.2 s (the whole load took ~33 s) and ran
the same 13- and 512-token prompts against the sm_60 build:

| Test | P5000 (sm_61) | sm_60 | |
|---|---:|---:|---|
| 13 tokens, `chunk=32` | 0.87 s, 14.9 tok/s | 6.49 s, 2.0 tok/s | next token 795 both |
| 512 tokens, `chunk=512` | 2.75 s, 186.3 tok/s | 72.94 s, 7.0 tok/s | next token 305 both |
| 16 greedy tokens (`gen=16 win=4`) | 21.56 tok/s | 9.27 tok/s | same 16 ids |
| the same with MTP drafter (`mtp=1`) | 23.34 tok/s | 8.68 tok/s | same 16 ids |

The 512-token chunk is ~26x faster on the P5000. Logits at the 13 prompt positions: KL mean 3.55e-3, worst 1.35e-2;
same top-1 at 12 of 13 positions (the one difference is a near tie); layer outputs differ at 2-4e-3 relative in the
early layers and up to ~1e-1 in later ones, the expected f32-vs-f16 rounding difference (`attn_norm-0` is bit-identical).
The real V4.1 files are not present in `models/ds41` yet, so V4.1 has only the synthetic-model check above. The 200 GiB
memlock holds one model at a time (ds4's ~115 GB or hy41's 77 GB), not both together. The P100 (sm_60) build is unchanged.

```bash
MODEL=v41 ARCH=sm_60 bash build.sh        # the engine: ./ds41 (one program a model)
# the tokenizer as below, but with llama.cpp from 23 Dec 2026 or later (00756de)
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "*IQ1_M-0000*" "*Engram*" "dspark-*-MXFP4.gguf" --local-dir /data/ds41

# the drafter, 8.5 GB, becomes 3.3 GB (under 2 minutes on ten cores; L: llama.cpp, as below)
g++ -O2 -std=c++17 -I$L/ggml/include tools/dspark_to_gguf.cpp src/gguf_min.cpp -o dspark_to_gguf -L$L/build/bin -lggml-base -lpthread -Wl,-rpath,$L/build/bin
./dspark_to_gguf /data/ds41/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf /data/ds41/dspark.gguf tools/dspark_keep.txt

DS4_ENGRAM=/data/ds41/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf DS4_MTP=/data/ds41/dspark.gguf serve/run_server.sh --port 8080 -c 64k \
    --model /data/ds41/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf
```
The server sees from the file which model it is, and speaks its template and its tool calls. Only `IQ1_M` has been run.

| Tried for the drafter | writing code / an essay / reasoning |
|---|---|
| without it | 34.3 / 36.0 / 35.7 |
| all 384 experts in VRAM (2.2 GB a card), one draft a window | 38.3 / 35.8 / 39.4 |
| the same, two drafts | 41.9-43.3 / 36.2-37.3 / 42.1-43.1 |
| **the 176 most used experts in VRAM, two drafts** | **43.5 / 37.3 / 43.9** |
| 64 slots, the experts in RAM like the model's | 38.8 / 36.7 with one draft, then the machine ran out of memory: 4.4 GB more to page-lock |

## How it works
- **Half of everything on each card.** Every layer runs on both: 32 of the 64 heads, half of every expert's hidden units, half of the output
  vocabulary. Partial sums meet twice a layer, card 0's + card 1's on both, so both hold the same bits (`--check`).
- **FP16 pairs** (m5n's trick): the experts' and a chunk's dense products run two at a time, FP32 sums, a flush every 256 columns.
- **Experts** (89 GB) lie as two halves in page-locked RAM; ~2,780 slots a card (25 %) hold the ones in use (LRU). One guess a layer, by the
  layer's own router on the streams before the attention, is copied ahead: its first guess is right in 99.7 % of the cases, its sixth in 59 %.
- **A missing expert** goes over PCIe (0.36 ms, both halves at once) or is computed by the CPU (~0.24 ms), whichever is done first.
- **RAM by its speed.** With unequal DIMMs only part of the RAM lies on all channels: here 55 GB read at 58 GB/s, 33 GB at 31, 20 GB at 16. The
  engine takes more 2 MiB pages than it needs, times each, keeps the fastest and puts the most missed experts there (`DS4_HEAT`, learned
  while it runs). For ~40 s at the start this uses all free RAM but 10 GB; `DS4_RAM_PROBE=0` turns it off.
- **Prompts in chunks** of 16,384. The chunk's buffers are the memory of the last expert slots, only as many as its length needs. From 768
  tokens on all experts travel ahead of the compute, but those the CPU takes; shorter chunks copy what was picked.
- **The cards split a chunk's tokens too**: each prepares its half of them (streams, queries, compressors, indexer, shared expert) and sends the
  other what it needs. A chunk runs in slices of 1,024 on two streams a card, so that one's waits are filled by the other's work.
- **The CPU is a third processor.** From 4,100 tokens on it computes 36 % of the experts' work, the experts with the most picks, as blocks of 32
  hidden units x 512 columns x 12 tokens with AVX-512 VNNI: 2.45 T products/s on ten cores. Between 768 and 4,096 tokens the copies are the limit,
  not the products: there it takes the experts with the fewest picks, whose copies are then not needed.
- **Drafts**: the model's own MTP head (from the original release, below) or the conversation itself, checked in windows of up to 4 tokens. 85 to
  95 % of the head's first drafts stand, but a window of two tokens takes ~40 % longer than one (the second brings its own experts), so one draft a window is about best.
- **Going back** in a conversation: the compressed rows only grow, the short rings come from a copy in host memory, one a chunk (`DS4_CHUNK=8192`:
  3 to 4 % slower reading, twice as many places to go back to).
- **Another conversation in between**: the one the cards hold is parked in RAM (its compressed rows, V4.1: 3.1 KB a token, and up to six copies of the short
  rings) and comes back with its next turn, byte for byte (`DS4_PARK_MIB`). With `DS4_PARK_DIR` it goes to a file when RAM lets go of it and when
  the engine ends, and the next start finds it there (`ds4_park_disk.cuh`).

## Opt-in 3 or 4 cards (`NCARD`)
Two cards (`NCARD=2`) remain the default and keep the exact same exchange, split, and reduction order. Pass `NCARD=3` (DeepSeek V4.1 Flash) or `NCARD=4` (V4 / V4.1; compiled only so far, not yet run on four cards) to `build.sh` to compile a multi-card build:

```bash
MODEL=v41 NCARD=3 bash engine-ds4/build.sh engine-ds4/ds41_3c
DS4_BIN=$PWD/engine-ds4/ds41_3c CUDA_VISIBLE_DEVICES=0,1,2 bash engine-ds4/serve/run_server.sh --model ... -c 65536
```

With `NCARD != 2`, the engine uses driver-staged exchanges between cards (direct inbox words stay `NCARD=2` only) and pads uneven head/output groups cleanly.

## What it needs
- **Two Tesla P100 16 GB**, both free, on PCIe 3.0 x16 for these speeds. Card to card (P2P) is tried first, host memory is the fallback.
- **128 GB of RAM.** 93 GB of it is page-locked for the experts, so 96 GB is not enough. The engine
  checks this first and stops with a message.
- **Look at `CmaFree` in `/proc/meminfo` if RAM is short.** That memory counts as free, but it cannot be page-locked. On Ubuntu's kernel `7.3.0-1003-nvidia` it was about 18 GB, held for Kexec
  HandOver. The kernel parameter `kho=off`, and no memory set aside for `kdump`, gave 22.5 GB back on a machine with 128 GB (sbendhiba, [#101](https://github.com/Megla123/Scream-P100/issues/101)).
- Linux, CUDA 12.x (the last with Pascal), g++-13 (or `CXX=g++-14`), cmake, Python 3 with `jinja2`, 101 GB of disk.
- **A CPU with AVX-512 and VNNI** for the CPU's share. Without them the engine leaves everything to the cards: the same quality, but slower
  (an early build wrote 19 tok/s that way on two P100). `build.sh` looks at the processor it runs on and leaves the CPU's code out if it cannot run there; to build for another
  machine, `VNNI=1` or `VNNI=0` says which it is.

### Other machines
We have run the real models on one machine with two P100 only. Two reports from others, both with V4.1 Flash:

- **RTX 4070 12 GB + RTX 3060 12 GB** (dexmac221, [#93](https://github.com/Megla123/Scream-P100/issues/93)): `MODEL=v41 ARCH=sm_86 bash build.sh`, no source changes. A Xeon E5-2673 v3 (AVX2, no AVX-512, so the
  cards compute every expert), 128 GB of DDR3, PCIe 3.0 x16 without P2P. With `DS4_RAM_PROBE=0 DS4_LOAD_THREADS=1 DS4_ENGRAM_READERS=8`, 64k of context and chunks of 4,096 it
  page-locked 115 GB and kept 10.9 % of the experts in VRAM: **28.1 tok/s** writing (median of five replies of 250 tokens), 26.9 after a prompt of 3,829 tokens. That prompt was read
  at **423 tok/s** with DSpark loaded. On 12 GB cards the drafter did not pay: it takes slots from the experts (8.6 % left), and writing fell to 25.9. The logits were not compared with
  llama.cpp's there. With the windows' sums exchanged through page-locked RAM (`DS4_XWORDS`, the default since) writing gained 11 %: 27.8 -> 30.8 tok/s in one run.
- **2x Tesla P100 16 GB with two older Xeons** (sbendhiba, [#101](https://github.com/Megla123/Scream-P100/issues/101)): 2x E5-2690 v4 (AVX2, no AVX-512, so the cards compute every expert), 128 GB of DDR4, P2P at
  9.7 GB/s. With DSpark and 64k of context 16 % of the experts fit in VRAM. At 125 W a card it wrote code at **37.6 tok/s**, an essay at 32.3 and reasoning at 37.9 (250 tokens each) and read a new prompt of 16,384 tokens at **969 tok/s**.
  At 175 W: 36.1, 32.4 and 38.1 in writing, 1,073 on the same prompt and 1,162 on one of 30,855 tokens. 115 GB page-locked in 128 GB of RAM needed `kho=off` (above).

Until 25 Dec the CPU's files were always compiled for AVX-512: on the E5-2673 v3 the program ended with SIGILL before its first line.

## Try it
```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100/engine-ds4
ARCH=sm_60 bash build.sh                                   # the engine: ./ds4 (nvcc on the PATH; build it on the machine that runs it)

# the tokenizer, with llama.cpp as a library (tested with commit 18e1bd7, 20 Dec 2026; no CUDA needed)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && L=~/llama.cpp
cmake -S $L -B $L/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON && cmake --build $L/build -j --target llama
g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include serve/ds4_tok.cpp -o serve/ds4_tok \
    -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin

# the model (97 GB), and its draft head from the original release (3.6 GB, nothing is rounded): a quarter faster writing
hf download unsloth/DeepSeek-V4-Flash-GGUF --include "UD-Q2_K_XL/*" --local-dir /data/ds4
hf download deepseek-ai/DeepSeek-V4-Flash model-00046-of-00046.safetensors --local-dir /data/ds4
g++ -O2 -std=c++17 -o mtp_to_gguf tools/mtp_to_gguf.cpp
./mtp_to_gguf /data/ds4/model-00046-of-00046.safetensors /data/ds4/mtp.gguf

# an OpenAI-compatible server on 127.0.0.1:8080, ready after about 150 s
DS4_MTP=/data/ds4/mtp.gguf serve/run_server.sh --port 8080 -c 64k \
    --model /data/ds4/UD-Q2_K_XL/DeepSeek-V4-Flash-UD-Q2_K_XL-00001-of-00003.gguf
```
`python3 serve/test_http.py http://127.0.0.1:8080` then checks it. The server has no password: `--host` opens it to a network, so do that only
on one you trust.

### A longer context
`-c` sets it when the server starts: `-c 64k` is the default, and `128k`, `256k`, `512k` and `1m` (what the models were made for) are accepted for both
models. The context takes VRAM from the expert slots, no more RAM:

| `-c` | V4: rows a card, experts in VRAM | V4.1 with DSpark: rows a card, experts in VRAM | |
|---|---:|---:|---|
| **`64k`** | 0.4 GiB, 25 % | 0.2 GiB, 16 % | **run on two P100** |
| `128k` | 0.8 GiB, 24 % | 0.4 GiB, 16 % | 🧪 calculated |
| `256k` | 1.7 GiB, 22 % | 0.8 GiB, 15 % | 🧪 calculated |
| `512k` | 3.4 GiB, 18 % | 1.6 GiB, 13 % (chunks of 8,192) | 🧪 calculated |
| `1m` | 6.7 GiB, 10 % | 3.1 GiB, 10 % (chunks of 8,192) | 🧪 calculated |

**Beyond 64k nothing has been run on the real models yet**, and the longest prompt read so far had 40,000 tokens; the other rows follow from the sizes
in the code. Checked was the code itself, on small models with random weights that begin far into a text behind made-up rows (`--runs "... at=P"`): up to
position 131,072 the indexer's quick selection gave the same logits as a full one, to the bit, and chunks and single windows agreed as closely as near the
start of a text, for V4 up to 524,288 and for V4.1 up to 262,144.

Expect slower writing the fewer experts fit, and slower reading far into a text, where the indexer has more to search. If a prompt's chunks no longer fit
beside the experts, the engine halves them by itself and says so at the start. If you try a long context, please
[tell us](https://github.com/Megla123/Scream-P100/issues) what the start line and the speeds were.

## Switches
| Variable | Default | |
|---|---|---|
| `DS4_MTP` / `DS4_SPEC` | none / 1, V4.1: 2 | the draft head's or the drafter's file; its drafts a window (server) |
| `DS4_ENGRAM` / `DS4_ENGRAM_READERS` | none / 96 | V4.1: the Engram table's file; threads that read it for a chunk (at least one) |
| `DS4_EG_AHEAD` | 1 | V4.1: a window's Engram rows are read by a thread while the cards work, each layer waits for its own only; 0: before the window |
| `DS4_LOOKUP` | 3 | drafts from the conversation itself (server; 0: none) |
| `DS4_CHUNK` / `DS4_CHUNK_MIN` | 16384 / 32 | a prompt's chunks; shorter reads go in windows of 4 |
| `DS4_PARK_MIB` / `DS4_PARK_FREE` / `DS4_PARK_MIN` | 4096 / 6144 / 512 | RAM for conversations that another one interrupted (0: none, on disk neither); RAM that this leaves free, in MiB; the shortest prompt worth keeping |
| `DS4_PARK_DIR` / `DS4_PARK_DISK_GIB` / `DS4_PARK_DISK_MIN` | none / 32 / 2048 | a folder for conversations that RAM lets go of and, when the engine ends, for all of them: the next start finds them there. The most they take; the shortest one written. The files are not encrypted |
| `DS4_HEAT` / `DS4_HEAT_KEEP` | `~/.cache/ds4/heat.bin` (server) / 0 | how often each expert was missed; 1: only read |
| `DS4_RAM_PROBE` / `DS4_RAM_KEEP_GB` | 1 / 10 | the experts in RAM by its speed; what the probing leaves free |
| `DS4_RAM_LEAVE_GB` | 6 | the engine does not start when less than this would stay free beside its experts |
| `DS4_CPU_THREADS` / `DS4_CPU_MS` | cores - 1 / 2.2 / threads | the CPU's experts (0: none); ms each, for the split |
| `DS4_CPU_BITS` | 16 | 8: 0 to 6 % faster writing, a CPU expert's error 1.7 % instead of 0.01 % |
| `DS4_PF_SHARE` / `DS4_PF_THREADS` | 0.36 / the cores | the CPU's part of a long chunk's experts (0: none), and its threads; a slower CPU wants less |
| `DS4_PF_STAT` | 0 | 1: after each long read, how busy the CPU was. Over 95 %: lower the share, under 80 %: raise it |
| `DS4_PF_TA` / `DS4_PF_LANES` / `DS4_PF_SPLIT` | 1024 / 2 / 1024 | a chunk's slices; streams a card; from this length on the cards split the tokens |
| `DS4_PF_FETCH` | 16 | blocks of the kernel that fetches the CPU's sums past the copy engine (0: a normal copy) |
| `DS4_PF_CPU` / `DS4_PF_SPEC` | 1.3 / 768 | a pick's cost on the CPU in a chunk shorter than `DS4_PF_SPEC` (0: no CPU there) |
| `DS4_GUESS` / `DS4_FILL` | 1 / 0 | copies ahead a layer; copies behind for experts the CPU computed |
| `DS4_SLOTS` / `DS4_VRAM_KEEP_MIB` | what fits / 150 | expert slots a card; VRAM left free |
| `DS4_Q5` | 1, `sm_60` builds: 0 | matrices that are Q5_K in the file stay at 6 bits a weight instead of Q8_0's 8.5; the memory goes to expert slots |
| `DS4_P2P`, `DS4_OUT4`, `DS4_FUSE` | 1 | 0: through host memory; the output in 8 bits; separate join kernels |
| `DS4_READ_POWER` / `_BASE` / `_CMD` | off / 125 / `sudo -n nvidia-smi -pl` | `W[:MIN]`: raise the cards' power limit to `W` while a prompt read of `MIN`+ tokens (default 4096) runs, back 2 s after (shared marker with the other engines) |
| `DS4_XWORDS` | 1 | how two cards exchange a window's sums: words that the kernels themselves store and wait for, card to card or, without P2P, through page-locked RAM; 0: copies by the driver |
| `DS4_EFFORT`, `DS4_TEMP`, `DS4_TOP_P` | high, 0.6, 0.95 | the server's defaults (ours, not DeepSeek's recommendation) |

## What was tried, and what it brought
Every idea was measured alone, on the real model where not said otherwise.

| Kept | |
|---|---|
| The model's draft head, one draft a window | writing +22 to 30 % |
| Short chunks shared with the CPU | 26 to 56 tokens: 0.70-0.89 -> 0.46-0.57 s; 300: 2.26 -> 1.75; 600: 2.83 -> 2.36 |
| Chunk buffers in lent expert slots | 2,261 -> 2,688 slots, writing +5 % |
| The experts' RAM by its speed | writing +3 to 5 % with miss counts from the same texts, +1 to 2 % with counts from other texts, nothing without counts; ~25 s more loading |
| Reading: the blocks of the FP16 products as 128 threads for 64 rows, not 256 for 256 | dense 13.0 -> 14.4 TFLOPS, experts 10.6-10.9 -> 12.4-13.3 |
| Reading: the CPU's share of the experts, two streams a card, both with the row above | 8,192 tokens: 610 -> 761 tok/s |
| Reading: each card prepares half of the tokens; the last layer only for the last ones | 761 -> 850 |
| Reading: attention with FP16 queries, its softmax inside the sum of the values | 850 -> 912 |
| Reading: the CPU's experts in groups whose sums fit its L2; streams meet at events, not at a barrier | 912 -> 947 |
| Reading: threads that wait for a card sleep instead of spinning | the CPU 2.0 -> 2.45 T products/s, 16,384 tokens +1 to 3 % |
| Reading: 768 to 4,096 tokens with the least picked experts on the CPU | 1,000: 317 -> 422; 2,000: 554 -> 674; 3,648: 644 -> 794 |
| Chunks of 16,384 instead of 8,192 (and 8,192 instead of 4,096) | reading 30,855 tokens +3.4 % (+6.6 %) |
| Only as many lent slots as a chunk needs | short prompts 6 % faster, writing after them +1 to 2 % |
| Join, the streams' 24 mixes and their reading in one kernel | 24.8 -> 14.9 us a sublayer |
| The output matrix in its own Q4_K | 479 -> 296 us a token, 499 -> 399 for two; 116 MB a card for slots |
| 150 MiB of VRAM left free instead of 300 | +40 slots, writing +0.8 % |
| A dense product's x in shared memory | 2 to 4 tokens: 58 / 117 / 170 -> 45 / 52 / 58 us |
| An exchange inside one 64 KiB page | below |
| A chunk's exchange in slices while the next layer starts | reading +1 % |

| Not kept | |
|---|---|
| Row-pair FP16 products for reading (HFMA2 with `.H0_H0`) | +4 %, 1.5 times the error |
| Norm to values of the attention in one kernel | 41 instead of 45 us, no faster writing |
| One kernel for all dense products (a smaller instruction cache footprint) | nothing; the footprint was not the limit |
| Two copies ahead, or none | the PCIe time of the second eats what it saves; none is slower |
| Other rules for what leaves the slots (frequency, long-term popularity) | LRU is as good or better; knowing the future would give 91 instead of 82 % |
| Two drafts a window | -6 to +2 % against one |
| 16 rows side by side for the CPU, magnitudes and signs apart | 3 times faster from the cache, but 1.5 times the bytes: slower from RAM |
| Grid lookups without gathers on the CPU | slower |
| An expert's quarters split between the CPU and the cards | 0 to 2 %, more trouble than it is worth |
| Larger groups, passes and attention tiles in chunks | 0 to -1 % |
| More than 36 % of a chunk's experts on the CPU | it falls behind: at 42 % the cards wait 2.1 s of 18 |
| Its threads pinned to cores, 18 or 20 threads, prefetching, table lookups for unpacking | 0 to 1 %, or slower |
| An even split of cards, link and CPU by a cost model (1,000 to 4,096 tokens) | 10 to 20 % slower than giving the CPU the least picked experts |

Not tried: DeepSeek's DSpark drafter for V4 Flash (~7 GB, which would have to come out of the slots).

**Peer writes: keep a kernel's to one 64 KiB page.** A kernel that writes into the other card's memory across two 64 KiB pages took 86 to 126 us
instead of 12 to 13. The exchange packs two 24-bit floats a word so that 4 tokens fit one page.

**Page-lock RAM in blocks.** Locking or freeing tens of GB in one call keeps the driver to itself for seconds; a thermal watchdog that asks
`nvidia-smi` meanwhile takes that for a fault. The engine works in 256 MB blocks with pauses, on every way out.

## Not there yet
- One conversation at a time: the others wait in RAM, or are read again.
- No pictures. Only `UD-Q2_K_XL` (V4) and `IQ1_M` (V4.1) have been run, V4 on two P100 only.
- Right after a long prompt writing starts ~10 % slower: its buffers took the place of 1,300 experts, which come back as they are used.

## Tests
- `ref/ref_dump.cpp` (llama.cpp's logits) and `tools/cmp.cpp`: the table above. `tools/make_tiny.cpp`: a small synthetic model with every tensor type.
- `serve/test_engine.py`: replies, going on, going back, a conversation interrupted by others, right and wrong drafts, sampling, STOP. `serve/test_parts.py`: templates, tokens, tool calls.
- `serve/test_http.py`: the server on the real model: arithmetic, a reply in another language, code that runs, a second turn, thinking, a tool call and its result,
  streaming, a client that leaves, a fact in 19,806 tokens (read at 913 tok/s). All passed on 23 Dec 2026 with the draft head on, and with V4.1 Flash and its drafter.
- `bench/mb_*.cu`, `bench/cpu_*.cpp`: the parts one by one, each with its build line or `-Isrc`.
