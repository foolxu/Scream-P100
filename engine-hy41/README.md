# engine-hy41: Tencent Hy4.1 flash on two Tesla P100

Our own CUDA engine for Tencent's **Hy4.1 flash** on two 16 GB P100s: 220B parameters, a 155.5B MoE (42 layers, 512 experts each, 16 a token) and a 63.5B
[Engram](#how-it-works) table. It runs the **official INT4 weights as they are**, not a further quantization. The experts (71 GiB) wait in RAM, a quarter
of them in VRAM, and the processors compute what is missing. Contexts of up to 512k, thinking,
tool calls and pictures.

Written from scratch with what engine-m5n (Mistral 5 Nano) and engine-ds4 (DeepSeek V4) taught us. Our server talks to the engine over
[Strata](https://github.com/Niko1221/Strata)'s line protocol. New on GitHub since 24 December 2026; it replaces our November test build
for the older Hy4 flash.

> ⚠️ **Test build, measured by us on one machine only.** One report came from [another](#another-machine). More are welcome in the
> [issues](https://github.com/Megla123/Scream-P100/issues): your cards, CPU and RAM, the engine's first lines and its tok/s.

![New on GitHub: Hy4.1 flash 220B on two Tesla P100: 48 tok/s writing code, 75 on a file edit, 779 reading 16k tokens, 512k of context, a 1600 x 900 picture in 1.2 s](../docs/hy41-1231.jpg)

## Speed (31 Dec 2026)
Two P100 16 GB at **125 W** a card (PCIe 3.0 x16, card to card), two Xeon Bronze 3106 (8 slow cores each, 1.7 GHz, AVX-512 without VNNI), 99 GB of RAM in
unequal DIMMs, one conversation, greedy.

| ✍️ Writing, up to 400 tokens a reply | code | maths | prose | a web page | a file back with one name changed |
|---|---:|---:|---:|---:|---:|
| through the server as it starts (with the model's DFly drafter) | **48.0 tok/s** | **63.1** | **44.2** | **61.5** | **75.0** |
| the build of 25 December, in the same night | 47.6 | 58.6 | 42.9 | 58.6 | 68.1 |

Medians of three rounds (old) and four or more (new), the new build with a [learned guess](#a-better-guess-optional). A window of one, two or four tokens takes 21-24, 29-32 and 43-51 ms in these replies (25 December: 25-29, 32-36, 50-57). At the
model card's temperature of 0.9, one round: 41, 56, 43, 59 and 71. After a document of 31,895 tokens two replies came at 41 and 46 tok/s (41 and 45).

| 📖 Reading one prompt (24 December, and as fast now) | time | tok/s | with the opt-in `HY41_READ_POWER=150` |
|---|---:|---:|---:|
| 700 tokens | 1.8 s | 392 | |
| 2,000 | 3.5 s | 579 | |
| 4,000 | 5.4 s | 743 | |
| 8,192 | 10.6 s | 771 | |
| 16,384 | 21.0 s | **779** | **848** |
| 30,855 | 40.8 s | 755 | |
| 61,200 | 82.1 s | 745 | 818 |

A text it has never seen reads as fast (25 Dec): 2,000 new tokens in 3.4 to 3.5 s, 8,192 in 10.7, 16,384 in 20.8 to 21.5, 49,152 in 65.5. Their Engram rows come from a SATA SSD
(33,000 to 35,000 random reads a second) while the cards compute. Only layer 1's are needed at once, so that quarter of the table waits in RAM (`HY41_KEEP`), read in the 20 s after
loading, or more slowly beside a reply. A prompt before that waits for the disk: 16,384 new tokens then take 26 s.

| Deep in a conversation | 100,194 tokens | 200,190 tokens ¹ | 480,473 tokens ¹ |
|---|---:|---:|---:|
| hidden codes found | 12 of 12 | 12 of 12 | 24 of 24 |
| reading | 709 tok/s | 713 | 569 for the last 280,197 |
| writing the list of codes / prose after it | 58 / 46 | 42 | 44 / 29 |

¹ One test at `-c 512k` with `HY41_READ_POWER=150`, with the build before the last reading speed-up.

**Right?** Logits against a plain [NumPy implementation](ref/hy41_ref.py) of the model, in FP32 from the same official files (200 tokens, 188 to 192 of them with the same
best token; where not, the two best were close):

| | mean KL |
|---|---:|
| windows of one token | 0.0085 |
| windows of four | 0.0079 |
| one chunk, the reading path | 0.0116 |

That was the build of 24 December; the one of 31 December is at 0.0087 to 0.0123 in windows and 0.0118 as one chunk. These move a little from run to run (0.008 to 0.014 in ours): an expert on a card computes in FP16, the same one on a processor in 8 bits, and which ones are where
depends on what was read before.

The official recipe rounds every input of the experts and of three attention matrices to 8 bits. This engine keeps FP16 on the cards and
takes 8 bits with a scale every 128 columns only for the experts the processors compute. The weights are the official ones: only those some thousand times
smaller than their row's largest are rounded, where the BF16 and FP8 matrices are kept in 12 or 16 bits.

## Try it
```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100/engine-hy41
bash build.sh                              # the engine: ./hy41 (nvcc on the PATH, g++-13)
pip install jinja2 tokenizers huggingface_hub numpy pillow   # (numpy and pillow: for pictures)

# the official INT4 weights without the four files of the Engram table (89 GB instead of 215 GB)
hf download tencent/Hy4.1-flash-INT4 --local-dir /data/hy41 \
    model.safetensors.index.json config.json tokenizer.json tokenizer_config.json chat_template.jinja LICENSE \
    model-{00002..00039}-of-00132.safetensors model-{00041..00071}-of-00132.safetensors \
    model-{00073..00101}-of-00132.safetensors model-{00103..00132}-of-00132.safetensors
# the same table in 4.5 bits (36 GB instead of 127): the second file of Xylolabs's GGUF
hf download Xylolabs/Hy4.1-flash-GGUF Hy4.1-flash-Q4_K_M-00002-of-00002.gguf --local-dir /data/hy41

# an OpenAI-compatible server on 127.0.0.1:8080, ready after about three minutes (from a SATA SSD)
serve/run_server.sh --port 8080 -c 64k --model /data/hy41
```
The server speaks the model's own template: thinking (`reasoning_effort`: `none` turns it off), tool calls, pictures (`image_url` parts with `data:` URLs), streaming, the
usual sampling fields. It has no password: `--host` opens it to a network, so do that only on one you trust.

## Quadro P5000 (sm_61)

`bash build.sh --p5000` builds the P5000 engine (sm_61, `-DHY41_P5000=1`) in `build-p5000/hy41`; the default sm_60 build,
its output name and its P100 bits are unchanged. `--p5000` skips the sm_60 sassfix step (the shared `sassfix.py` default
and its sm_60 behavior are unchanged). New code is behind `#if HY41_P5000` (default 0); there is no runtime DP4A switch
and no activation quantization. The prompt/expert kernels (`k_gm`, `k_ex`, `k_gm8`, `k_ex8`, `k_band_s`/`k_band_v`,
`k_att_v`/`k_att_s`, `k_mh`, `k_mp`, `word_dot`/`strip_dot` and the drafter) widen FP16 weights and activations to f32
shared tiles once per step and sum with `fmaf`; decode `mv1_rows` was already f32. Kernel benches on the P5000 validate
the new paths: `mb_pf` dense ~3.2-3.7 TFLOPS and experts ~3.5-5.6 TFLOPS with relative error ~1.5e-4-4e-4; `mb_av`
~3.7-5.5 TFLOPS, relative error ~2.1e-4; `mb_band` scores/weights/out relative error 2.8e-7/2.1e-4/2.0e-4 (P100 build
1.7e-3/2.3e-4/1.1e-3); `mb_mv` k_mh gate T=8 dropped from ~772 us to 242-247 us on the P5000 and matches the f32 k_mv1
within bench tolerance; `mb_p12` all shapes 0 wrong. Both P5000 and sm_60 builds compile. The P5000 build compiles the
CPU experts for AVX2/FMA/F16C (the same int4/int8 products, f32 accumulation and expert layout), so it starts on processors
without AVX-512. (Until 31 Dec 2026 they had a source file of their own, `src/hy41_cpu_avx2.cpp`; now both come from
`src/hy41_cpu.cpp`. The joined launches of that day are for the P100 only, and the numbers below are from before it.) This host's page-lock limit is 200 GiB (`ulimit -Sl`/`-Hl`),
enough for the 77 GB expert buffer.

**Real Hy4.1 model.** The official 128 INT4 shards in `models/hy41` plus the 35.6 GB Engram GGUF
(`Hy4.1-flash-Q4_K_M-00002-of-00002.gguf`) loaded on the P5000 build: 42 layers, 4.94 GiB each on the cards, 5728
expert halves of 20992 in VRAM a card, 77 GB of experts in RAM (load ~8.6 min from this HDD). Because this host's CPU
has no AVX-512, the sm_60 reference was a temporary local binary built with the AVX2 CPU object (not a committed build
or default change); both ran the same three-run recipe sequentially:

| Test | P5000 (sm_61) | sm_60+AVX2 | |
|---|---:|---:|---|
| 14 tokens, `chunk=32` | 0.521 s, 26.8 tok/s | 5.887 s, 2.4 tok/s | |
| the same as windows of 1 | 81.5 ms/window | 468.1 ms/window | |
| 512 tokens, `chunk=512` | 1.793 s, 285.5 tok/s | 62.135 s, 8.2 tok/s | |
| the same as windows of 1 | 4.39 ms/window | 122.25 ms/window | |
| 16 greedy tokens (`win=4 gen=16 --draft`) | 31.58 tok/s | 4.44 tok/s | identical 16 ids |

The P5000 512-token chunk is ~35x faster and the drafted generation ~7x faster; both builds gave the same `ids:` line
(`15434 259 4153 ...`), the same draft acceptance (4/4, 3/4, 1/2, 1/1, 1/1, 1/1) and the same "best 6 of 13" next-token
count in windows of 4. Dumped against the sm_60 reference over the 14-token prompt: `attn_out` relative error 2.3e-3
(layer 1) to 7.5e-2 (layer 39), mean 2.5e-2; `l_out` 2.9e-3 (layer 0) to 6.4e-2 (layer 41), mean 2.9e-2; logits KL
mean 3.56e-3, worst 2.23e-2, same top-1 at 13 of 14 positions (the difference at position 3 is a near tie, 0.07 logit
gap in the reference). The P100 (sm_60) build is unchanged.

## What it needs
- **Two Tesla P100 16 GB**, both free, on PCIe 3.0 x16 for these speeds. Card to card (P2P) is tried first, host memory is the fallback.
- **96 GB of RAM.** 77 GB of it is page-locked for the experts, and 8.9 GB for a quarter of the Engram table (below) if 4 GB stay free then. The picture encoder takes
  0.93 GB more.
- **A CPU with AVX-512** (F, BW, DQ, VL; no VNNI needed) **or AVX2** (with FMA, F16C and BMI2). `build.sh` picks the code for the machine it runs on; both give the same bits. The engine
  does not start on a processor that lacks what it was built for. One processor or two: with two, each card's half of the experts
  (38 GB) belongs in the memory of that card's own processor. The engine clears its own files out of the page cache for it, and those of other
  models beside its folder (they stay there after such a model ran), and says when others are in the way.
- Linux, CUDA 12.x (the last with Pascal), g++-13 (or `CXX=g++-14`), Python 3 with `jinja2` and `tokenizers` (`numpy` and `pillow` for pictures), 125 GB of disk. An SSD: a new text reads
  64 short rows a token from the Engram table.

### Another machine
**RTX 4070 12 GB + RTX 3060 12 GB** (dexmac221): `ARCH=sm_86 bash build.sh`. A Xeon E5-2673 v3 (12 cores, AVX2 but no AVX-512), 128 GB of DDR3, PCIe 3.0 x16 without P2P. With 16k of
context, chunks of 4,096 and no drafts it wrote at **31.8 tok/s** (median of twelve replies of 250 tokens) and at 29.2 after a prompt of 3,733 tokens, which it read at **517 tok/s**.
3,536 expert halves fit in VRAM there (17 %), and the processor needs 37 us for one from RAM.

### A longer context
`-c` sets the limit when the server starts (`64k` is the default). The limit itself costs nothing: the rows take their VRAM from the expert slots only as the
conversation grows.

| Tokens in the conversation | Rows a card | |
|---|---:|---|
| `64k` | 0.9 GiB | run |
| `128k` | 1.8 GiB | run |
| `256k` | 3.6 GiB | run (as a part of the 512k test) |
| `512k` | 7.1 GiB | run: 24 of 24 hidden codes found in 480,473 tokens |
| `1m` | 14.3 GiB | does not fit two 16 GB cards yet |

## Switches
| Variable | Default | |
|---|---|---|
| `HY41_ENGRAM` | the one `.gguf` file beside the weights | the Engram table |
| `HY41_SPEC` / `HY41_LOOKUP` | 7 / 7 | drafts a window at most from the model's drafter; from the conversation itself (0: none) |
| `HY41_READ_POWER` | off | `150`: the cards' power limit is 150 W while a prompt of 4,096 or more tokens is read, and what it was before right after. Needs password-less `sudo nvidia-smi -pl`, which sets every card in the machine: with a third one, name yours, `HY41_READ_POWER_CMD="sudo -n nvidia-smi -i 0,1 -pl"` |
| `HY41_KEEP` / `HY41_SPARE_MIB` | 1 / 4096 | layer 1's quarter of the Engram table goes into RAM after loading, 8.9 GB, if this much stays free (0: no) |
| `HY41_PARK_MIB` | 4096 | RAM for conversations that another one interrupted (14.6 KB a token; 0: none) |
| `HY41_CHUNK` / `HY41_CHUNK_MIN` | 16384 / 48 | a prompt's chunks; shorter reads go in windows of up to 8 |
| `HY41_STAGE` / `HY41_LEAD` | 24 / 256 | while reading: 16-packs of experts on their way at most; up to 2,048 tokens one leaves before the picks are known for every so many tokens (0: none) |
| `HY41_BAND` | 2048 | from this many tokens a chunk on, the window layers work with keys and values per head (0: never) |
| `HY41_CPU_THREADS` / `HY41_NODES` | 6 a card (8 from ten cores on) / as the cards are | threads that compute experts; the processors' nodes of card 0 and 1, as `0,1` |
| `HY41_CPU_HELPERS` | 1 | the two cores that are left help with experts while nobody else needs them (0: no) |
| `HY41_PCIE_US` / `HY41_LATE_FROM` | 160 / 3 | what a missing expert's copy costs, the split between PCIe and the processors; only windows of at least so many tokens get such copies |
| `HY41_ADMIT` | 200 | per cent: an expert enters VRAM only when it was worth this much of the coldest one there |
| `HY41_WARM` / `HY41_GUESS` | 1 / 0 | the experts a layer will probably pick are read into the processors' caches while its attention runs; so many of them go to the card ahead |
| `HY41_GUESS_W` | none | a file of matrices that guess better than the router does ([how to make it](#a-better-guess-optional)) |
| `HY41_CHAIN` / `HY41_TURN` | 1 / 1 | 0: the attention, or what lies between two layers, in the older launches, one after the other |
| `HY41_RAM_KEEP_GB` / `HY41_KEEP_MIB` | 4 / 300 | the engine does not start when less RAM would stay free; VRAM left free |
| `HY41_P2P` / `HY41_P12` | 1 / 1 | 0: the exchange through host memory; 0: the BF16 matrices as FP16 instead of 12 bits |
| `HY41_EFFORT`, `HY41_TEMP`, `HY41_TOP_P` | high, 0.9, 1.0 | the server's defaults, the model card's |
| `HY41_SASSFIX` (build) | 1 | 0: plain nvcc |
| `AVX2` (build) | as the machine is | 1: the processors' experts in AVX2, 0: in AVX-512; for a build that runs on another machine |

The engine never touches a power limit unless `HY41_READ_POWER` is set.

### A better guess (optional)
Without a file each layer's own router guesses its picks ahead. A matrix learned for this does it better: in the first three layers it finds 87, 94 and 77 % of the 16 picks of a text it
has not seen, the router 36, 54 and 55 %. The guess only says what the processors read ahead, so no reply changes. The file has 129 MB, too much for this repository; making your own takes
about ten minutes with the server stopped (needs `numpy`, and 2.2 GB of VRAM a card for the sums). Give it text like what you will ask for; ours were 170,000 tokens of code, prose and chats.
```bash
python3 - text1.txt text2.txt <<'E'
import sys, numpy as np
from tokenizers import Tokenizer
T = Tokenizer.from_file('/data/hy41/tokenizer.json')
with open('learn.txt', 'w') as q:
    for i, name in enumerate(sys.argv[1:]):
        ids = T.encode(open(name, encoding='utf-8').read()).ids[:60000]
        np.array([len(ids), *ids], np.int32).tofile(f'learn{i}.bin')
        q.write(f'--tokens learn{i}.bin --chunk 8192\n')
    q.write('learn sums.bin\n')
E
HY41_LEARN=1 HY41_KEEP=0 ./hy41 --model /data/hy41 --engram /data/hy41/*.gguf --chunk 8192 --ctx 65536 --repl learn.txt
python3 bench/learn.py sums.bin /data/hy41 guess.w
HY41_GUESS_W=$PWD/guess.w serve/run_server.sh --port 8080 -c 64k --model /data/hy41
```

## How it works
- **Half of everything on each card.** Every layer runs on both: half of the heads, half of every expert's hidden units, half of the output vocabulary. Partial
  sums meet twice a layer by stores straight into the other card's memory.
- **The official weights as they are.** Experts: int4 with a BF16 scale every 128 columns, only their order in memory is ours, the same for the cards and the
  processors. FP8 (E4M3) for the gate, query and output matrices of the attention. The other matrices are BF16; on the cards they take 12 bits a weight:
  the sign, all 7 bits of mantissa and 4 of exponent under a power of two a row, so only weights 16,000 times smaller than their row's largest are rounded.
- **Experts.** A card and its processor own a half of each of the 20,992. 5,552 halves fit in VRAM (26 %), and on ordinary text they serve about 80 % of the
  picks. A new one must be worth twice the coldest one there.
- **The processors compute the missing ones** with AVX-512: 36 us a half from the caches, 53 to 60 from RAM, against 160 over PCIe. All of it in 256-bit registers: a single
  512-bit instruction holds a core of these Xeons at 0.8 GHz instead of 1.3 for 0.7 ms, and compilers and `memcpy` slip them in. A thread computes into memory of its own, and who
  has nothing left to do repeats what is overdue: a thread that Linux takes away for 2 to 60 ms holds up nobody.
- **An almost free guess.** While the attention runs, the layer's router is applied to the streams as they were before it (+13 us a layer): over all layers 71 % of its 16 picks are right. Up to 9
  of the missing ones are read into the processors' caches meanwhile.
- **Few launches a layer.** Windows of up to four tokens take the attention in three launches and one beside them, and what lies between two layers' experts in one more on either side:
  the blocks stay on the card, take the next step's weights into their registers and only then wait for its input. The idea is that of Junk GPU Lab's
  [404 Engine](https://github.com/junkgpulab/404-engine) (Michel Willemse, MIT; [paper](https://zenodo.org/records/25764960), CC-BY 4.0); the kernels are ours
  (`src/hy41_chain.cuh`, `src/hy41_turn.cuh`).
- **Hybrid attention.** 30 layers see the last 512 positions. The other 12 look for the best 512 groups of 4 in the whole conversation, with an index that is
  searched on the cards; only their rows grow with it, 14.6 KB a token on each card.
- **Engram.** At four layers 64 short rows a token, picked by hashes of the last two and three tokens, are mixed in from a table of 660 million. It stays on the SSD, but
  layer 1's quarter (8.3 GiB) goes into page-locked RAM after loading: a chunk needs those rows when it has hardly begun. The other layers' come while the cards compute, the next
  chunk's ahead of it.
- **Pictures** go through the model's own encoder (27 blocks, FP32) on both cards: each takes half of a picture's rows, the weights wait in page-locked RAM
  and cross PCIe a block at a time, and the buffers are lent expert slots. A 1600 x 900 picture is 1,428 tokens and takes 1.2 s, the largest (2,048 x 2,048, 4,160 tokens) 7.6 s;
  the server's `--image-max-tokens` makes them smaller. The last 24 pictures are kept, so a later turn encodes nothing again. The encoder's rows are within 2e-6 of a plain
  [NumPy version](ref/hy41_vit_ref.py). A prompt of 109 tokens, 66 of them a picture, is at a mean KL of 0.03 to 0.05 from the NumPy model where it is text and 0.11 to 0.15 in the picture:
  as far as the engine's own three ways to read it (one token, four, one chunk) are from each other.
- **Prompts in chunks** of 16,384 tokens, layer by layer, on both cards, in slices of 1,024 on two streams a card. All products run in FP16 pairs, the one fast 16-bit
  path a P100 has: BF16 and FP8 weights are turned into FP16 with a power of two a row. The buffers (2.3 GB) are lent expert slots and go back after the read.
- **Copies while reading.** While a layer's attention runs, its missing experts are already on their way over PCIe, the most used first. In a chunk of up to 2,048
  tokens only some leave that early: once the picks are known, the processors compute the experts with the fewest, and the others follow, the most picked first.
- **Window layers in a long chunk** see nearly the same 512 positions token after token. So every position's keys and values are made once a head, and 128
  tokens x 640 positions of a head are two plain matrix products with the softmax between them.
- **Drafts** come from DFly 2.1, the model's own drafter (in the same files), or from the conversation itself, up to 7 a window; how many depends on how sure the drafter was
  and on what windows of each length take, which the engine times as it writes. The model checks each one, so they change the speed, not the reply.
- **Other conversations wait in RAM** and go on where they stopped. One reply is written at a time.

## What was tried, and what it brought
| Kept | |
|---|---|
| Chunks of 16,384 tokens instead of 8,192 | reading +13 % |
| Tiles of 128 tokens x 64 rows with 8 x 8 sums a thread, for the experts and the dense products | +3 %, and +3 % for larger passes through the experts |
| Two streams a card, so that one's kernels fill the other's gaps | +5.5 % |
| Register numbers without bank conflicts ([sassfix.py](../engine-mg/tools/sassfix.py) of engine-mg) | the products 4 to 5 % faster |
| The window layers' keys and values per head | reading +5 % |
| Room for all of a layer's copies at once in shorter chunks, and their order (above) | 2,000 tokens 4.5 -> 3.5 s, 4,000 6.6 -> 5.4 s |
| The engine's own files out of the page cache before it takes the experts' RAM: after a download they had pushed a third of card 1's experts to the other processor | code 42 -> 47 tok/s in such a start |
| Layer 1's quarter of the Engram table in page-locked RAM. In the page cache, where it was at first, half of it was gone after 120,000 new tokens: each row of 54 bytes brings a page of 4 KiB | a new text of 16,384 tokens: 630 -> 761-789 tok/s (718-734 in the page cache), as fast as a known one |
| The threads that fetch rows and copy conversations, away from the one core that feeds card 0 | 2,000 new tokens 4.0-4.2 -> 3.6 s; a conversation of 32,000 tokens set aside in 0.22 s instead of 0.72 |
| Other models' files out of the page cache too, before it takes the experts' RAM | started after another model: 227 -> 188 s |
| The cost of a draft window as a common pace and a shape, not a time for each length: after one slow half minute the long windows stayed "too dear" and were never timed again | after such a start a web page 51 -> 57-59 tok/s, a file edit 54-63 -> 67-69 |
| FP16 pairs in windows of two to eight tokens | four tokens: 75.0 -> 67.4 ms |
| A layer's small steps in one launch | a token -4 to 5 % |
| BF16 matrices in 12 bits, with kernels of their own | a token 30.3 -> 27.8 ms, four tokens 64.3 -> 59.0 ms, and room for more experts |
| Guessed experts read into the processors' caches | a token -3.8 %; with learned matrices, 31 December: -5.5 %, two tokens -2.3 to -3.2 % |
| The attention in three launches and one beside them, the steps between two layers' experts in one each (31 December) | a token 26.7 -> 25.4 ms, two 36.0 -> 35.4, four the same |
| Every expert computed into the thread's own memory, overdue ones repeated by who is free, no 512-bit register anywhere (31 December) | the waits of 2 to 60 ms are gone |
| The engine's first thread on card 0's processor before CUDA starts: the driver takes its own page-locked memory from wherever that thread happens to run (31 December) | 3 to 5 % where it had landed on the other one |
| Late copies over PCIe only in windows of three tokens or more (31 December) | four tokens -5 %; at one and two they cost 2.6 % |
| The real cost of windows of five to eight tokens, which read the dense matrices twice (31 December) | a file edit 66-68 -> 74-76 tok/s in the rounds that had strayed into them |
| 8-bit inputs with a scale every 128 columns for the processors | an expert's half 45 -> 36 us, the same KL |
| 150 W while reading (opt-in) | reading +7 to 9 % |

| Not kept | |
|---|---|
| Chunks of 32,768; three or four streams a card | 0 to -1 % |
| The processors' share in long chunks | nothing: they are too slow here |
| Other rules for what leaves the VRAM, simulated on real traces | 0 to 1 % |
| Copies ahead over PCIe by the guess, also by a learned one, now that the processors read ahead | one, two and four tokens: +0.8, +3.5 and -0.3 % of the time |
| A second guess, before the experts of the layer before | +1.6 to +4.3 % of the time |
| Other rules for the number of drafts, replayed on recorded drafts ([bench/policy.py](bench/policy.py)) | 54.1 against 54.4 tok/s (without drafts 45.5, with perfect knowledge 66.0) |
| Table lookups or a hand-written loop for the processors | no faster than the compiler's |
| The experts' sums finished before the exchange instead of after it | half of the traffic, the same speed: the cards wait for power, not for the link |
| One expert's work split between the two processors | 1 to 2 % for 6 GB of RAM |

**1,000 tok/s is out of reach at 125 W.** Reading stands at the cards' power limit nearly all the time, so what is left is more watts (the switch above) or less
arithmetic.

## Not there yet
- Pictures, but no video.
- 1M of context: the rows would have to be split between the cards.
- One reply at a time.

## Tests
- `ref/hy41_ref.py` is the model in plain NumPy, FP32, from the official files. `hy41 --model ... --engram ... --tokens T.bin --ref DIR` compares every layer and the
  logits with what it wrote (`--win 4`: in windows of four; `--chunk 16384`: as one chunk). `ref/hy41_vit_ref.py` is the picture encoder; `--pictures ROWS.sve` gives a prompt its rows.
- `serve/test_parts.py WEIGHTS_DIR`: templates, thinking and tool calls, without the cards.
- `bench/`: the parts one by one (`MAIN=bench/mb_pf.cu bash build.sh mb_pf` builds one), among them the kernels against sums in FP64 and the processors' loop. `mb_att.cu` and `mb_turn.cu`
  compare the joined launches with the single ones, bit by bit where the numbers are the same ones. `policy.py` replays drafts that the server wrote down (`HY41_DRAFT_TRACE=FILE`) under other
  rules, without the cards. `hold.py` keeps the experts in RAM between two starts of a test. `cpu_exp.cpp` with `DIGEST=1` prints a number to compare two builds of the processors' part by: AVX-512
  and AVX2 give the same one.
