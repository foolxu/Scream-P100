# engine-m5n — Mistral 5 Nano on two Tesla P100

Our own engine for Mistral AI's **Mistral 5 Nano** preview (`NemoChonk-Nano-95B-A7B-Preview`: 95.2B parameters, 6.7B active,
512 experts a MoE layer in MXFP4, gated-delta-product and MQA layers, three hyper-connection streams, a multi-token-prediction
head), written from scratch for two Tesla P100 16 GB (sm_60). Not a Strata fork; the model's math follows llama.cpp's
`src/models/nemochonk.cpp`, written from its description.

## Speed (22 Dec 2026, two P100 at 125 W)

| | FP16, the default | `M5N_PF_HALF=0` ([FP32](#reading-in-fp16-the-default-or-fp32-a-switch)) |
|---|---:|---:|
| 📖 Reading 4,198 tokens | **1,100 tok/s** | **810 tok/s** |
| 📖 Reading 33,577 tokens | **1,490 tok/s** | **990 tok/s** |
| 📖 A 223,936-token document (server) | **168 s · 1,335 tok/s** | **250 s · 897 tok/s** |
| 📖 A 459,080-token document (server) | **6.6 min · 1,164 tok/s** | **9.4 min · 813 tok/s** |
| ✍️ Writing code, short prompt | **101 tok/s** | the same |
| ✏️ Rewriting a Python file with docstrings added (server, the whole reply, drafts from the conversation) | **108 tok/s** | **101 tok/s** (it words the reply differently) |
| ✍️ Writing after 33,577 / 223,936 / 459,080 tokens | 74 / 65 / 54 tok/s | the same |

All reads start from empty expert slots, in chunks of 4,096 tokens, layer by layer in groups of up to 6 chunks. Nothing here raises a
power limit: the reading got faster by doing less work ([how](#how-it-works)). Writing is one token
at a time, with ggml-org's current upload (Q8_0 dense weights) and the host CPU at its full clock ([why it matters](#host-cpu-clock)).

## Status

| | |
|---|---|
| Output | the same as llama.cpp within float error. With the current upload (Q8_0 dense weights, see [the model](#requirements)) prompt logits mean KL 0.0003–0.0022 against llama.cpp on the same file with either [read](#reading-in-fp16-the-default-or-fp32-a-switch) (FP16 or FP32), the same top-1 on 151/152 (code), 40/41 (short prose) and 62/64 positions (a 4,198-token document); llama.cpp itself moves that much between the two uploads (its CPU path rounds the activations to 8 bits against Q8_0 weights, `m5n` keeps them in f32), and against llama.cpp on the BF16 upload `m5n` on the Q8_0 one is the closer of the two (top-1 20/20, 39/41, 152/152 against llama.cpp's own 18/20, 38/41, 151/152). With revision `5b23cec` (BF16): KL 0.0001–0.0016, top-1 152/152, 40/41, 62/64 |
| Writing | one token at a time; ggml-org's current upload keeps its dense weights in Q8_0 and `m5n` reads them as stored (revision `5b23cec` with BF16 dense weights writes about a fifth slower). Sampled replies (temperature 0.7) are as fast as greedy ones: the pick comes from the cards' top-k, the same tokens |
| Reading | in chunks of 4,096 tokens (2,048 before 22 Dec afternoon), layer by layer, in FP16 with short sums unless `M5N_PF_HALF=0` (FP32); a conversation's next turn reads only its new tokens |
| Context | **128k, 256k or 512k** with `-c` (see [Context sizes](#context-sizes)); the model is trained for 1M (1,048,576). Each position takes ~13 KB on each card (K/V and the indexer's keys, the same on both), taken from the expert slots: with the Q8_0 upload 128k leaves 48 % of the experts in VRAM, 256k 43 %, 512k 31 %. In both long documents above the model found two facts hidden at 5 % and 60 % of the text. 1M would need the K/V split across the cards |
| Pictures | with the model's mmproj, encoded on the CPU by llama.cpp's mtmd (`serve/m5n_vis`): a 644×504 picture is 431 rows in ~24 s on 14 cores, then read like text; a later turn with the same picture reuses it (tested: the 1969 front page read right, its headline quoted) |
| Not yet | drafts that always pay (see [verify windows](#how-it-works)); several conversations at once |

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
- **The indexer on long prompts.** Each new token's indexer scores every earlier position (4 heads of 128), so long reads grow
  with the square of the length. A thread takes a key (its 128 values in registers) and does a warp's arithmetic alone in the
  same order: each lane's four products, then `warp_sum`'s xor tree, the lanes taken in bit-reversed order on a stack of five
  partial sums. No shuffles, the same bits, 3.5x faster. The top-2,048 comes from one pass instead of five: a sample of 2,048
  scores gives a lower bound, the keys above it (and the first 2,048 equal to it) are collected in position order, and the old
  radix select runs on those few thousand (all keys when the sample misleads): the same lists, 5-6x faster. Each card lists
  half of a chunk's tokens and copies them to the other. A 459,080-token document: 27.6 -> 12.9 min.
- **Writing deep in the context.** A written token's attention scored every position (writing -inf for those the indexer left
  out), and its softmax went over all of them three times in 8 blocks: ~2.9 ms a layer at 460k. Now the indexer's flags become a
  list of its 2,048 positions (`k_flag_cnt`, `k_flag_list`), only those keys are scored (`k_attn_scl`), each head's weights and
  sum are taken over the list (`k_attn_el`: thread t still adds the positions p % 256 == t in ascending order, the others added
  zeros), and the V rows go through shared memory in tiles once for all 8 heads (`k_attn_vx`, each head's chain in list order).
  The same bits (all 64 written tokens' logits compared after a 131,072-token prompt); a layer at 460k 3.6 -> 0.44 ms.
- **Q8_0 dense weights as stored** (21 Dec evening). Writing one token reads every dense matrix once: on a card ~2.4B weights a
  token, more than half of a token's time in BF16. The current upload has them in Q8_0 (blocks of 32 int8 and an f16 scale), and
  `m5n` keeps them so on the cards (int8 rows and the scales in two arrays: 2.34 instead of 4.24 GiB a card, so 54 instead of
  46 % of the experts fit in VRAM at an 8k context). A weight is built from its byte in one exact `fmaf`: byte u = q + 128 in bits
  8..15 of 2^23 gives b = 2^23 + 256u, and fmaf(b, d / 256, -(2^15 + 128) d) is q·d before its single rounding (both constants are
  exact, and q·d is a float), the value llama.cpp dequantizes. A lane takes 16 columns a chunk (one 16-byte load), 4 rows a warp
  share each x load; the kernels (`k_mv3q`, `k_mvTq` for windows, `k_q8_f32` for chunked reading) are checked bit for bit against
  a host emulation of their order (`bench/mb_q8.cu`, every dense shape). The dense mat-vecs 1.5x faster, writing code 70–72 ->
  90 tok/s on the same file, the activations kept in f32 (llama.cpp's CPU path rounds them to 8 bits).
- **x in shared memory for the dense products** (`k_mvTs`, 22 Dec). The Q8_0 mat-vecs read their input vector through the L1
  cache once a row. Now a block copies it into its shared memory first and all its rows read it there; which layout is fastest
  depends on the matrix, so each shape takes its own from a table measured with `bench/mb_mvs.cu` (`M5N_MVS=5`). A token's dense
  products 6.5 -> 5.8 ms a card, a window's 10.1 -> 7.0 (2 tokens), 13.0 -> 8.2 (3) and 16.3 -> 9.0 ms (4): the same bits.
- **MXFP4 without a table.** A nibble goes straight to f32 bits (magnitude into exponent/mantissa, the sign to bit 31) against x
  scaled by 2^100, so every product is exact and every sum is the table version's times a power of two: the same bits, no
  conversion instruction. All sums are f32 in a fixed order (a warp a row, then one shuffle tree). Pascal shifts at half its
  arithmetic rate and a nibble needed two shifts; since 22 Dec one shift and two bit selects move all signs of a word next to where
  their magnitudes need them, about one shift a nibble (`nib8_f32`): ten experts' UP 42.8 -> 36.9 us and DOWN 42.6 -> 33.8, the
  same bits (`bench/mb_up.cu`).
- **The experts in VRAM do not wait for the host** (`M5N_MIRROR`, 22 Dec). The host decides the expert cache, so a MoE block used
  to stop after its router: the picks went to the host, the host looked them up and launched the experts. Now the host keeps every
  expert's VRAM slot in a table the card can read. The router's last kernel looks up its own ten picks and the ones in VRAM run at
  once, inside the same CUDA graph; the host only copies and launches the missing ones, and updates the table before the next
  block. The host stays the only one that decides, so both cards agree, and the bits are the same.
- **Prompts in chunks.** Dense matrices through cuBLAS SGEMM (BF16 or Q8_0 widened to f32 exactly), the experts as an MXFP4 GEMM layer by layer
  (32 sums a thread) with the halves not in VRAM copied over PCIe, GDP's recurrence and attention token by token in the
  one-token path's arithmetic (2 query heads a block share each K/V row; the indexer reads each key row once for 8 queries). The same KL against llama.cpp as reading one token at a time; the last chunk leaves its experts in the VRAM slots.
- **The exchange under the GEMM** (`M5N_XS`, 21 Dec). The cards meet two or three times a block of a chunk: each copies its
  partial sums (2,048 x 3,072 floats, 25 MB) to the other over P2P, and that copy held the compute stream 4.5 s of a 48 s read
  of 33,577 tokens. Now the last GEMM before an exchange runs in two halves of 1,024 tokens, the first half copied while the
  second computes (in MoE blocks the shared expert's down GEMM goes last: latent_up first, then += shared down, one float
  addition either way). cuBLAS takes the same kernel for 1,024 tokens as for 2,048, so the logits stay the same (checked at
  4k and 33k); smaller slices change them and are not used. Cold, 125 W: 4,198 tokens 670 -> 723 tok/s, 33,577 700 -> 718.
- **GDP's recurrence in shorter chains** (`k_gdp_core_T3`, 22 Dec). A chunk's gated-delta-product steps run token after token, so
  their speed is the length of one step. The same f32 sums now run in four chains side by side, about 2x faster. The last bits move
  as with any other order of a sum (KL against llama.cpp as before); `M5N_GDP2=1` gives the earlier bits.
- **Prompts layer by layer** (`M5N_LM`, 20 Dec). A chunk of 2,048 tokens or more picks nearly every expert of a layer, so reading
  chunk after chunk copied ~70 % of all expert halves over PCIe again for every chunk. Now a group of up to 6 chunks (4 before 22 Dec) goes
  through block l chunk by chunk before block l + 1: a block's missing halves are copied once a group, into the VRAM slots,
  and the group's other chunks find them there. Each chunk keeps its HC streams and next reads (5 rows of 3,072 floats a token)
  between blocks in slots borrowed from the end of the expert pool for the group, given back empty afterwards. As soon as the
  first chunk has run block l, block l + 1's picks for it are known (the router reads the block's input before the mixer), so
  those halves are copied on their own stream while the group's other chunks still run block l (`M5N_LM_PF`). Snapshots for
  prefix reuse that fall inside a group are written block by block as their chunk passes. The same kernels on the same rows
  in the same order: the same bits as chunk by chunk (checked with `cmp` on the logits and written tokens at 4k and 33k, and
  through the server: the same answers). The last two groups share what is left evenly (`M5N_LM_EVEN`): a prompt's last 800
  tokens used to be a group of their own and spent more than half of their 1.8 s waiting for experts.
- **The exchange behind the next chunk** (`M5N_LM_PIPE`, 22 Dec). In each block a chunk has two or three points where a card needs
  the other card's sums, and both cards used to stop there until the copy had crossed (1.9 s of a 32 s fast read). In groups of 4 chunks
  or more a block's work is now cut into four stages at those points, and the stages of neighbouring chunks alternate: while one
  chunk's sums cross, the next chunk's mixer or experts run. The same kernels on the same rows, every recurrent state in its order:
  the same bits. Cold, 33,577 tokens: 744 -> 774 tok/s, with the FP16 read of that day 1,109 -> 1,160. Groups of 3 lose more than they hide.
- **Less work a token when reading** (22 Dec, afternoon). At 125 W a P100 reading a prompt sits at its power limit, so filling its
  idle gaps gains nothing (we tried: the experts beside the mixer, the same time) and only fewer operations help:
  - *The experts' zeros* (`M5N_PF_ZERO`, `k_moe_dn0`, `k_moe_dnh0`). relu² leaves 86 % of an expert's hidden units exactly 0. The DOWN
    product now skips a hidden unit when all four picks of a warp have it at 0 (70 % of them), and adding 0·w never changed a sum: the
    same bits, 1.6x faster (FP16 1.35x).
  - *Attention as tiled products* (`M5N_ATTNT=5`, `k_attn5_*`). Every token attends over its own list of 2,048 positions, so the
    scores were taken key by key with a shuffle tree each. Now a tile is one token's 8 heads by 256 keys: 16 dimensions at a time are
    widened into shared memory and every lane keeps 8 x 4 sums in registers. 36 -> 9.3 ms a chunk of 2,048, in FP32, twice as fast as the
    FP16 kernel was, so the FP16 read uses it too.
  - *The indexer the same way* (`M5N_IDX2=3`, `k_idx_score_T5`): 8 queries x 4 heads by 256 keys a tile, 1.6x faster at 230k.
  - *GDP's rows without bank conflicts* (`k_gdp_core_T3`): a row's 128 values lie in shared memory so that a warp's 16-byte reads touch every
    bank once, 1.5x; its short convolution computes a chunk's tokens side by side (`k_gdp_conv_P`), 3.8x. Both the same bits.
  - *The last block* only computes the rows whose logits are wanted (`M5N_LM_TAIL`), the same bits.
  - *Chunks of 4,096*: an expert's picks fill its tiles of 32 to 82 % instead of 70 %, and a group's missing experts serve twice the tokens.

  Attention, indexer and chunk size sum the same f32 products in another order, so other last bits, as between any two chunk sizes. Over seven
  real texts (57,337 positions) the text's own next token is predicted exactly as well as before: +0.000003 ± 0.00003 nats, the same top token
  at 99.9 %. `M5N_ATTNT=2 M5N_IDX2=2 M5N_CHUNK=2048` gives the earlier bits. Cold, 33,577 tokens: 768 -> 980 tok/s, the FP16 read of that day 1,156 -> 1,440.
- **The read's buffers belong to the experts while the model writes** (`M5N_PF_POOL`, 22 Dec, afternoon). A chunk of 4,096 tokens needs 1.4 GiB of
  buffers a card, which used to lie there unused during writing. Now a read borrows the last expert slots for them, as many as its chunks need (a
  short next turn takes a few), and gives them back at its end. Writing has 510 more expert halves a card in VRAM than this morning, although
  the chunks doubled: code 94 -> 96 tok/s (1,024 tokens, both builds in turn on the same prompt), the same bits, reading as fast as before.
- **FP16 with short sums** (`M5N_HG`, `k_hgc`, 22 Dec, late evening). What the FP16 read loses, it loses in the sums: cuBLAS's Hgemm adds the products of thousands
  of columns in one FP16 chain, and every addition rounds at the size of the whole sum (0.8-1.4 % error on a chunk's big products). Our kernel restarts the chain every
  128 columns and adds the parts up at the end: **0.12 %**, 7-11x less, for 10 % more time than Hgemm (22.0 against 20.0 ms for 9,264 x 3,072 by 4,096 tokens; Sgemm: 35.4).
  A tile is 128 tokens by 128 rows, the Q8_0 weights are decoded in the tile (`bench/mb_hgc.cu`). Adding the parts up in FP32 instead
  (`M5N_HG=3`) is no closer to the FP32 read, and no single matrix stands out: with all of them in FP32 except the half sums the cards exchange, the top token still is the same at 99.5 %.
  - *The experts skip single zeros* (`M5N_DNR`, `k_moe_dnr`). `HFMA2` needs its two products paired. The pair used to be two neighbouring hidden units, and both had to be 0 for all
    four picks of a warp to be skipped (29 %). Paired by two output rows instead, every single unit counts (54 %): 3.6 -> 3.1 ms, and the sums are cut every 512 columns, so the error drops too.
  - *UP in tiles of 64 picks* (`M5N_UP64`): a decoded weight serves twice the picks, the same bits.
  - *The router's and the latents' products split between the cards* (`M5N_RSPLIT`), half the tokens each.
  - *In both reads, the same bits:* a group's first picks are computed once instead of twice (`M5N_RT_KEEP`), neighbouring expert halves cross PCIe in one copy (`M5N_RUN_COPY`), and
    the indexer's lists are taken for 112 queries at a time so that every SM has work (`M5N_NQ`).

  Cold, 33,577 tokens at 125 W: 1,440 -> **1,490 tok/s**, with half the deviation from FP32.
- **An expert's zeros when writing** (22 Dec, evening). relu² leaves only ~14 % of an expert's hidden units above 0, and a unit that is 0 adds nothing to its
  DOWN product. By rows, as the GGUF has them, a P100 still had to read every weight. Now the DOWN halves lie by columns in RAM and in VRAM (`M5N_DNCOL`,
  `k_exp_dnc`; the same bytes, turned at load): a warp's ballot finds the units above 0 and only their columns are read and multiplied, each
  lane's sums in the order they always had. 33.6 -> 17.1 µs for a token's 10 experts, **the same bits** (`bench/mb_dnc.cu`; still 28.5 against 34.3 µs with 30 % of the units above 0).
- **A missing expert's DOWN straight from RAM** (`M5N_DN_DIRECT`, 22 Dec, evening). About 10 of a token's 280 experts are not in VRAM. The layer used to wait
  until both of an expert's products had crossed PCIe (1.7 MB). Now only UP is waited for; DOWN reads its few nonzero columns directly from the page-locked
  RAM, and the whole of it goes to its slot afterwards, while the next layers run. The same bits. Both changes together: code
  94.9 -> 98.3 (columns) -> 100.9 tok/s (direct), 1,024 tokens at 125 W, ten runs in turn on the same prompt, the tokens the same every time.
- **Verify windows.** Up to 4 tokens through the trunk at once with the one-token path's bits (tested: the same tokens and
  logits). Since 22 Dec a window of 2, 3 or 4 tokens costs 1.5, 1.95 and 2.2 single tokens' time (4 tokens: 3 before): the dense
  products above, the experts with one or two of the window's tokens a tile and x in registers (`k_exp_up_W`, `k_exp_down_W`), the
  window captured as CUDA graphs, and its experts on the second stream, the resident ones while the missing ones are still being
  copied. With every draft accepted, code writes 141 tok/s in windows of 4 and 111 in windows of 2.
- **Drafts from the conversation** (`M5N_LOOKUP`, 3 in `run_server.sh`). When the last tokens already occurred in the conversation, what followed them
  there is offered as a draft and checked in a window: the reply is the same as without. The engine measures while it writes what a
  window of 1 to 4 tokens costs and how often drafts stand after a match of a given length, and offers only as many as give the
  most tokens a second, often none. Through the server at 125 W: a Python file rewritten with docstrings (the whole reply,
  reasoning and file, 3,404 tokens) 86 -> 107 tok/s, a question about quoting a document 85 -> 90, a story 95.5 -> 99, new code 91 -> 91.5, the
  same text with and without drafts to the last character in all four (afternoon build, prompts read in FP16; the evening's build writes the same replies at 108, 95, 100 and 93).
  With the prompt read in FP32 the model words these replies differently and reasons longer: 98, 101, 98 and 96, each the same text as the build before, which wrote them at 96, 95, 93 and 90. Sampled replies (temperature 0.7) copy less exactly and gain less: 81 -> 83 and 74 -> 82, the same
  tokens for the same seed.
- **The model's MTP head** (`M5N_MTP=1` in the server) drafts in the same windows, also exactly. Its first draft
  stands 60-90 % of the time on code and repetitive English and 33 % on prose in another language, but the head itself costs 1.5 ms
  and more a window: over four texts writing went from +7 % to -30 %, and in the server it never beat the drafts above. Off by default.
- **Sampled picks from the cards** (21 Dec). A sampled token's draw needs only the 64 highest logits (top-k / top-p / min-p over
  them, as Strata's sampler), but every token copied the whole 262,144-logit row to the host and searched it there. Now each card
  sorts its half's highest logits (`k_top_keys`: 64-bit keys, value bits made ordered and the lower id first, a bitonic sort
  of 2,048 a block, level after level) and the host merges the two lists. The ids a request moves (logit_bias, penalties) get
  their own raw values; with 64 + that many from the cards, every token outside the list ranks below at least 64 unmoved ones,
  so the draw is the same token as from the whole row (seeded replies checked word for word). Sampled writing (temperature
  0.7) 6–14 % faster, now as fast as greedy (`Q4E_PICK_TOP=0`: the whole row as before).
- **Serving.** `m5n --serve` speaks the line protocol of our `engine-q4e` (`src/q4e_serve.cpp`, from `engine-q4e`; since 21 Dec with the picker's card path above): one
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

## Reading in FP16 (the default) or FP32 (a switch)

A P100 computes FP16 at twice its FP32 rate. Since 22 Dec (late evening) prompts are read that way by default: the dense products and the routed experts of a chunk in FP16
with short sums ([how](#how-it-works)), everything where a rounding could flip a decision in FP32 (the router, the attention, the indexer, GDP's recurrence). Writing is the
same either way. The FP32 read is one variable away, 1.5x slower, and gives the bits it always gave:

```bash
M5N_PF_HALF=0 PY=python3 bash engine-m5n/serve/run_server.sh --model ...     # read in FP32
```

**What FP16 costs: nothing we can measure.** Seven real texts of 8,192 tokens, each read both ways. At every position we compared how well the read predicts the text's own
next token (its negative log likelihood, NLL; lower is better; `M5N_NLL=1` and `tools/nll.py` repeat it on your texts):

| Text | Positions | Change against FP32 | Same top token | the earlier FP16 read |
|---|---:|---:|---:|---:|
| English (3 texts) | 24,573 | +0.0003 ± 0.0002 | 99.2 % | +0.0004 ± 0.0004, 98.2 % |
| A smaller language (3 texts) | 24,573 | -0.0005 ± 0.0003 | 99.2 % | +0.0007 ± 0.0004, 98.4 % |
| C++ code (1 text) | 8,191 | +0.0005 ± 0.0005 | 99.3 % | +0.0011 ± 0.0009, 98.7 % |
| **All** | 57,337 | **0.0000 ± 0.0002** | 99.2 % | +0.0006 ± 0.0003, 98.3 % |

± is one standard error of the mean. That is the average; it is not the same to the bit. A single position moves by 0.015 nats, half of what it did with cuBLAS's long FP16
sums, and FP32 itself moves by 0.0004-0.004 when only the order of some of its sums changes.

**Hidden passwords.** 240 sentences of one pattern ("the password of the Perth office is \"falcon tulip\"") spread over a real document, then all 240 asked for in another order;
a password counts when the model puts every token of it first:

| Document | FP32 | FP16 |
|---|---:|---:|
| 103,779 tokens | 236 of 240 | 236 of 240 |
| 105,158 tokens | 236 of 240 | 236 of 240 |
| 231,417 tokens | 235 of 240 | 234 of 240 |
| 234,906 tokens | 232 of 240 | 233 of 240 |
| **All** | **939 of 960** | **939 of 960** |

Neither finds them all: asked for 240 passwords at once, this model confuses a few, and mostly the same ones both ways. The probability of the right password moves by -0.001 ± 0.004, +0.003 ± 0.007 and +0.000 ± 0.007 nats on the last three.
Near ties do flip: one password only FP32 found, another only FP16.

**And one question at a time**, through the server with room to finish the reasoning: two documents of ~225,000 tokens with 40 and 80 hidden words. **All 120 found, as in FP32.**
That is the test the earlier FP16 read failed: it read "falcon" as "fallon"; this one reads it right. The 80 asked again in other words: 80 of 80 both ways. The room matters: with replies cut at 500 tokens,
3 of the 80 ended while the model was still listing every password it had seen (none in FP32); the same three are right with 2,500.

**When to read in FP32:** when a reply has to be the same to the bit as an earlier one, or when you compare with llama.cpp. Single words of a long greedy reply can differ
between the two, because somewhere two tokens are nearly tied.

The first FP16 read of 21-22 Dec (cuBLAS Hgemm, `M5N_HG=0 M5N_DNR=0`) deviated twice as much and was an opt-in switch. With it a judge compared 33 pairs of whole answers without
knowing which was which: 23 equal, FP32 better in 7, FP16 in 3, within chance (sign test p = 0.34). We have not repeated that comparison with the present read. Its other
numbers are in [docs/HISTORY.md](../docs/HISTORY.md#older-news).

## Requirements

- Two Tesla P100 16 GB, CUDA 12 (nvcc + cuBLAS), g++-13 (or `CXX=...`), about **52 GB of free RAM** for the pinned experts
  (2 × 24.8 GB with the MTP head's) besides the model file's page cache. Our machine has 99 GiB.
- The model: ggml-org's `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` on
  Hugging Face, under the Mistral 5 Ecosystem Open-Weight License. For pictures also
  `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.83 GB, the same repository). Which upload:
  - **The current upload** (revision `f3fb9c7`, since 19 Dec, 53.4 GB) keeps the dense weights in **Q8_0** and has the MTP head
    in its own `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.5 GB). The experts are the same bytes as before. **We
    recommend it since 21 Dec evening:** `m5n` reads its Q8_0 weights as stored, which halves the dense bytes a token (writing
    code 90 tok/s instead of 70–72, see [How it works](#how-it-works)). Its logits are within KL 0.00001 (median) of the same
    file with the weights rounded to BF16, and the written tokens the same. Put the `mtp-` file beside the model to have the MTP
    head (the server runs without it anyway).

    ```bash
    hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
        mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --local-dir /data
    ```

  - **Revision `5b23cec`** (18 Dec, 59.9 GB: BF16 dense weights, the MTP head inside) still works, with the BF16 kernels as
    before (70–72 tok/s writing); the numbers before 21 Dec evening were measured on it (add
    `--revision 5b23cecc099385045e5a93341377e3996b42a536` to the line above, without the `mtp-` file).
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

### Other cards

We build and test on the P100 (sm_60) only. Two reports from other machines:

- **Two Titan Xp 12 GB** (sm_61; dexmac221, [#81](https://github.com/Megla123/Scream-P100/issues/81)): `main` at `90f961a` with
  `-arch=sm_61` in `build.sh` and nothing else changed. At `-c 65536` with `M5N_EMB_RAM=0`, 180 W a card, PCIe 3.0 x16 with P2P and
  64 GB of RAM (47 GB in use): **70.8 tok/s** writing (median of six 400-token replies, wall clock), 66.8 after a 2,350-token
  prompt, **903 tok/s** reading a 14,190-token prompt in FP32, 24 of 24 on a small coding test. About 30 % of the experts fit on
  each card. Not compared with llama.cpp's logits.
  **Set `M5N_PF_HALF=0` on these cards:** since 22 Dec `run_server.sh` reads prompts in FP16, which a GP102 or GP104 runs at 1/64 of its
  FP32 rate.
- **Two P100 without P2P** (Dell R740; propane865, [#78](https://github.com/Megla123/Scream-P100/pull/78)): the engine finds that a test store between
  the cards does not arrive and exchanges through mapped host memory. A 4,198-token prompt read in chunks at 773 tok/s, and
  its 128 greedy tokens were the same as with the prompt read one token at a time (83 tok/s).

## Run

```bash
# an OpenAI-compatible server on :8080 (loads in ~2 minutes); -c 128k, 256k or 512k (see "Context sizes" below)
PY=python3 bash engine-m5n/serve/run_server.sh --model /data/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --alias mistral5-nano --host 127.0.0.1 --port 8080 -c 128k \
    --mmproj /data/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf      # (optional: pictures)
python3 engine-m5n/serve/test_picture.py 8080 picture.jpg               # a picture, then the next turn
# the test program: token ids (int32) in, greedy tokens out
engine-m5n/m5n --model NANO.gguf --tokens prompt.bin --gen 64 [--dump DIR] [--ctx 8192]
```

### Context sizes

`-c` takes `128k` (the default), `256k` or `512k` (or a count of positions from 8,192 to 524,288). Every position takes ~13 KB
on each card (K/V and the indexer's keys, the same on both cards) from the expert slots, so a longer context leaves fewer
experts in VRAM and writes a little slower. Measured at 125 W, the current upload (Q8_0 dense weights; BF16 in brackets):

| `-c` | Experts in VRAM | Writing, short prompt | Long prompts |
|---|---|---|---|
| `128k` | 48 % (36) | ~101 tok/s at an 8k context (70–71) | 33,577 tokens read at 1,490 tok/s (test program; 990 in FP32), then 74 tok/s writing (44) |
| `256k` | 43 % (31) | (54, the first answer after loading) | through the server a 223,936-token document in 168 s (1,335 tok/s; 250 s in FP32), then 65 tok/s writing (52) |
| `512k` | 31 % (19) | (43, the first answer after loading) | through the server a 459,080-token document in 6.6 min (1,164 tok/s; 9.4 min in FP32), then 54 tok/s writing (42.5) |

Both server documents had two facts hidden at 5 % and 60 % of the text; the model found both. Before 21 Dec the indexer made long
reads much slower (552 s and 27.6 min for the two documents); see [How it works](#how-it-works). The model is trained for 1M (1,048,576), which would need the K/V
split across the cards.

## Checking a change

```bash
bash engine-m5n/tools/test_ref.sh NANO.gguf                 # llama.cpp's reference for tools/prompts/*.txt (CPU)
GEN=64 bash engine-m5n/tools/test_m5n.sh NANO.gguf c_code   # KL, top-1 and the text against the reference
GEN=64 bash engine-m5n/tools/sweep.sh NANO.gguf c_code "old;dec=1"   # one load, several kernel settings, cmp of their logits
```

A change meant to keep the bits shows "the same logits" in `sweep.sh`; one that changes the order of a sum is checked by KL
and top-1 on all four prompts (`d_long` with `LAST=64`).

Reading speed from a cold cache is compared in one process, every run from empty expert slots (separate processes vary by
±10 %: the CPU clock comes up only seconds after the cards start). Layer by layer the test program writes the logits of a
group's last chunk only, so give `LAST`:

```bash
M5N_SWEEP_COLD=1 GEN=4 LAST=4 M5N_CHUNK=2048 bash engine-m5n/tools/sweep.sh NANO.gguf d_long "x;lm=1;lm=4;lm=4,lp=0"
```

## Switches

| Variable | Default | What it does |
|---|---|---|
| `M5N_CHUNK` | 0 (test program), 4096 (`run_server.sh`) | prompts in chunks of this many tokens; 0: one token at a time |
| `M5N_XS` | 2 | reading: the GEMM before each exchange in this many token slices of 1,024 or more, each copied while the next computes (1: one GEMM, then the copy); the same logits |
| `M5N_PF_HALF` | 1 (`run_server.sh`), 0 (test program) | [the prompt read](#reading-in-fp16-the-default-or-fp32-a-switch): 1: a chunk's dense products and experts in FP16 with short sums; 0: FP32. Parts of the FP16 read: `M5N_PF_MOEH` (2; 1: the first half2 expert kernel, 0: FP32), `M5N_PF_ATTNH`, `M5N_PF_IDXH` (1; 0: FP32; only without the tiled attention and indexer) |
| `M5N_HG`, `M5N_DNR`, `M5N_UP64`, `M5N_RSPLIT` | 2, 1, 1, 1 | the FP16 read: the dense products (2: `k_hgc`, FP16 sums of 128 columns; 3: added up in FP32; 0: cuBLAS Hgemm, one chain); the experts' DOWN by row pairs (0: column pairs); their UP in tiles of 64 picks (0: 32, the same bits); the router's and latents' products split between the cards (2: the FP32 read too, other last bits: cuBLAS takes another kernel for 2,048 tokens or fewer, `bench/mb_pol.cu`; 0: neither) |
| `M5N_RT_KEEP`, `M5N_RUN_COPY`, `M5N_NQ` | 1, 1, 112 | both reads, the same bits: a group's first picks computed once; neighbouring expert halves in one copy; the indexer's queries a step |
| `M5N_LM`, `M5N_LM_PF`, `M5N_LM_EVEN` | 6, 1, 1 | up to this many chunks a group read layer by layer (1: chunk by chunk, the same bits; 9 reads another 1 % faster, but a stopped read ends only at a group's end); the next block's experts copied while the group's other chunks run (0: off); the last two groups share the rest evenly (0: off) |
| `M5N_LM_PIPE` | 4 | groups of this many chunks or more read in four alternating stages a block, one chunk's exchange behind the next chunk's work (0: off); the same bits |
| `M5N_POOL` | 1 | card 1's work on one thread bound to its NUMA node once (0: a new thread a token, as before; writing 1–9 % slower, the same logits) |
| `M5N_GRAPHS`, `M5N_EMB_RAM` | 1, 1 | the one-token path as CUDA graphs a card between the host's expert decisions and the attentions (+1.9 %; 0: launched one by one); the token table (1.6 GB) copied out of the model file's mapping at load, so a new token's row is no page fault between two tokens (0.69 -> 0.13 ms of idle cards a token; writing 69.5 with jitter -> 70.7 steady) |
| `M5N_READ_POWER` | off (the engine and `run_server.sh` leave the power limits as you set them) | opt-in, e.g. `185:2048`: the cards' power limit while a long prompt is read (`sudo -n nvidia-smi -pl`) |
| `M5N_PF_GEMM` | 2 | the chunk's experts as a GEMM (2: 32 sums a thread; 1: the first version, the same bits); 0: the one-token path's bits |
| `M5N_OVL`, `M5N_MIRROR` | 1, 1 | a MoE block's router, latent down and routed experts on a second stream beside the mixer (they need only the block's input); the picks in VRAM launched inside the graph from the host's slot table (0: the host launches all). The same bits |
| `M5N_ATTN2`, `M5N_TOPK2`, `M5N_GDP2`, `M5N_ATTNT` | 1, 1, 2, 2 | the faster attention and indexer top-k when writing, the chunk's GDP steps (2: four chains, other last bits; 1: one chain, the bits of the first kernel) and attention (2 query heads a block); 0 (or 1 for `M5N_ATTNT`): the first kernels. All but `M5N_GDP2=2` keep the bits |
| `M5N_ATTNL`, `M5N_DIDX` | 2, 1 | writing past 2,048 positions: the attention over the indexer's list only (2: `k_attn_el` + `k_attn_vx`; 1: `k_attn_vl`, one kernel; 0: `k_attn_sc` + `k_attn_v` over every position), the indexer's scores with `k_idx_score_T3` (0: `k_idx_score`). The same bits; `bench/mb_dec.cu` checks and times them on one card |
| `M5N_PF_POOL` | 1 (0 with the MTP head) | a read's buffers lie in expert slots borrowed for the read; 0: beside them, always |
| `M5N_DNCOL`, `M5N_DN_DIRECT` | 1, 1 | the experts' DOWN by columns (0: by rows; the kernels kept from before, such as `M5N_WEXP=0`, need the rows and say so); writing: a missing expert's DOWN read from RAM where its hidden units are above 0 (0: after its copy). The same bits |
| `M5N_PF_ZERO`, `M5N_ATTNT` | 1, 5 | reading: the experts' DOWN without relu²'s zeros (the same bits); the attention as tiled products (`k_attn5_*`; 2: `k_attn_T4`, the bits before 22 Dec afternoon) |
| `M5N_GCONV`, `M5N_LM_TAIL` | 1, 1 | reading: GDP's convolution with a chunk's tokens side by side; the last block only for the rows whose logits are wanted. The same bits |
| `M5N_IDX2`, `M5N_TKL`, `M5N_IDXSPLIT` | 3, 2, 8192 | reading: the indexer's scores as tiled products (3, `k_idx_score_T5`; 2: a thread a key, `k_idx_score_T3`, the earlier bits; 1: a warp a key, 0: the first kernel), its top-2,048 from a sample's candidates (`k_topk_list_T2`; 1: four radix passes over all scores), each card listing half of a chunk's tokens from this position on (0: both cards all). The same bits; `bench/mb_idx.cu` checks and times them on one card |
| `M5N_MVS`, `M5N_RTS`, `M5N_DEC` | 5, 1, 2 | writing and windows: the dense products (5: the fastest `k_mvTs` for each shape; 0: `k_mv3q`) and the router's with x in shared memory; the experts' nibbles with about one shift each (1: two). The same bits; `bench/mb_mvs.cu`, `bench/mb_rt.cu`, `bench/mb_up.cu` check and time them on one card |
| `M5N_MV3`, `M5N_ROUTER2` | 1, 1 | writing: matrix x vector with x through L1 (+2.9 %), the router's top-10 merged by one warp (the same picks); 0: the first kernels |
| `Q4E_PICK_TOP` | 1 | a sampled pick from the cards' top-k (`k_top_keys`) instead of the whole logits row on the host: the same token |
| `M5N_LOOKUP`, `M5N_LOOKUP_POLICY` | 0 (3 in `run_server.sh`), 1 | the server: up to this many drafts from the conversation a window (0: none), taken only where the measured cost says they pay (policy 0: always); the same answers |
| `M5N_WEXP`, `M5N_WGRAPH`, `M5N_WOVL` | 1, 1, 1 | windows: the experts through `k_exp_up_W` / `k_exp_down_W`, the window as CUDA graphs, its router and experts on the second stream. The same bits |
| `M5N_MVTQ_R` | 4 | rows a warp of the windows' Q8_0 mat-vecs with `M5N_MVS=0`, from 1024 rows (2: the first setting) |
| `M5N_Q8`, `M5N_MVQG`, `M5N_MVQ_MID` | 1, 1, 1024 | the Q8_0 upload: dense weights kept Q8_0 on the cards (0: rounded to BF16 at load, the BF16 kernels; 70–72 instead of 90 tok/s); two chunks a lane loaded ahead (2; the same bits, no faster); 4 rows a warp from this many rows, else 2 (from `bench/mb_q8.cu`) |
| `M5N_VIS_THREADS`, `M5N_VIS_MAX_TOKENS` | 14, 1024 | the server's picture encoder: CPU threads, a picture's most rows |
| `M5N_XCHG=host` | P2P | the exchange through mapped host memory, the chunk reader's bigger copies staged through host memory by the driver (33,577 tokens at 764 instead of 775 tok/s): chosen by itself where a test store or copy between the cards does not arrive (an IOMMU in the way, [#78](https://github.com/Megla123/Scream-P100/pull/78)); `fail`: the same, as if the test had failed. The same bits |
| `M5N_SNAPS`, `M5N_SNAP_EVERY` | 12, 4096 | snapshots of the recurrent states for prefix reuse |
| `M5N_MTP`, `M5N_MTP_ROWS` | head loaded (`run_server.sh`: 0), 1024 | 0: skip the MTP head (saves 1.7 GB RAM and some VRAM); the head's own short memory in positions |
| `M5N_EFFORT`, `M5N_TEMP`, `M5N_TOP_P` | high, 0.7, 0.95 | the server's defaults when a request sets none |
| `M5N_WIN`, `M5N_DRAFTS`, `M5N_MTP_K`, `M5N_SWEEP`, `M5N_OLD` | – | the test program: verify windows, known drafts, MTP drafts, several runs, phase 1 kernels |
| `M5N_PICK_TRACE=FILE` | – | the test program: card 0 writes each MoE layer's picks (for `tools/sim_cache*.py`) |

Tried and left off (each keeps the bits; measured on 20 Dec, kept for later machines):

| Variable | What it does | Why it is off |
|---|---|---|
| `M5N_PREFETCH=1` | the next MoE block's router on this block's streams, its predicted halves copied in a block ahead | demand misses halved (87.6 → 94.1 % hits), writing the same: the copies do not bound it. Again on 20 Dec evening at full CPU clock: 96.5 % hits, 68.6 against 69.9 tok/s (the extra router work costs more than the misses it saves) |
| `M5N_DEVCACHE=1` | the expert cache decided on the card (`k_cache_pick`, `k_cache_copy` reading the page-locked RAM through the mapping), no host between the router and the experts | 60.7 against 66.3 tok/s: the pick kernel (17 µs a layer) and two more launches lengthen the expert path each MoE block waits for |
| `M5N_DN128=1` | the chunk's DOWN experts with 128-row tiles (twice the blocks) | 648 tok/s either way |
| `M5N_BAL=1`, `M5N_PF_RES=1` | equal chunks; the chunk's resident experts first | slower (the last chunk warms the cache; the copies overlap less) |
| `M5N_MVU=8/12/16`, `M5N_MVB=64/128` | writing: the short matrix x vector products unrolled deeper, or in smaller blocks | within the noise (±1 %) |

Cold reads, 125 W, from empty expert slots each run (`M5N_SWEEP_COLD=1`, one process, so the CPU clock is up in every run):

| Prompt | chunk by chunk | groups of 8, no prefetch | groups of 8 with `M5N_LM_PF` | groups of 4 |
|---|---|---|---|---|
| 4,198 tokens, chunks of 2,048 | 551 tok/s | 666 | 717 | (the whole prompt is one group) |
| 4,198 tokens, chunks of 1,024 | 421 | 612 | 634 | |
| 33,577 tokens, chunks of 2,048 | 532 | | 647 | 642 |

On the traces of `M5N_PICK_TRACE`, ARC beats the engine's LRU by 0.1–0.6 points of hit rate and LRU-2 loses; only Belady's
optimum (the future known) would reach 94–96 %.

## Host CPU clock

The host thread of each card waits on its card between kernel launches and at each MoE block's router, so a powersave
governor keeps its core near the floor. On our Xeon Bronze 3106 (1.7 GHz, no turbo) intel_pstate's floor (`min_perf_pct`
47 = 0.8 GHz) gave 58.95 tok/s and the full clock 67.36 (1,024 tokens of code, the same tokens). `tools/cpu_clock_while_busy.py`
raises `min_perf_pct` to 100 while a card works and puts the floor back after 60 s of rest (a systemd unit is in its header);
`performance` as the governor does the same all the time.

## Files

`src/m5n.cu` (loader, both cards, the token / chunk / window paths, serving), `src/m5n_kern.cuh` (one-token kernels),
`src/m5n_pf.cuh` (chunk kernels), `src/m5n_win.cuh` (window and MTP kernels), `src/m5n_power.hpp` (read power, from
`engine-q4e`), `src/gguf_min.*` and `src/q4e_serve.*` (from `engine-q4e`), `serve/` (server, tokenizer, picture encoder `m5n_vis.cpp`, tests; `test_lm.py`: a long document twice, the second going back to a snapshot), `tools/`
(reference, comparison, sweeps; `nll.py`: how well two ways to read predict real texts, the table in [Reading in FP16 or FP32](#reading-in-fp16-the-default-or-fp32-a-switch); `trace_gaps.py` and `trace_tokens.py` read `nvprof --print-gpu-trace --csv` files: a chunk
read's idle gaps, the last tokens' timeline; `trace_timeline.py` and `trace_idle.py` the same for writing: each card's busy
and idle time a token, each kernel's time alone on the card, and the idle gaps by the kernels around them; `sim_cache*.py`
replay a pick trace through cache policies;
`cpu_clock_while_busy.py`), `bench/mb_gemm.cu` (cuBLAS FP32 / FP16 on a chunk's biggest GEMM), `bench/mb_idx.cu` and
`bench/mb_dec.cu` (the indexer and writing's attention at depth), `bench/mb_q8.cu` (the Q8_0 dense kernels: bits against a host
emulation for every dense shape, and their time against BF16), `bench/mb_mvs.cu`, `bench/mb_rt.cu` and `bench/mb_up.cu` (writing's
dense, router and expert kernels: the same bits, their time), `bench/mb_moeh.cu`, `bench/mb_attn.cu` and `bench/mb_gdp.cu` (a chunk's
experts and attention in half2, GDP's steps: error and time), `bench/mb_dnc.cu` (writing since 22 Dec evening: an expert's DOWN by columns), `bench/mb_dn0.cu`, `bench/mb_attn_t5.cu` and `bench/mb_idx_t5.cu` (reading since
22 Dec afternoon: the experts without their zeros, attention and indexer as tiled products), `bench/mb_hgc.cu` and `bench/mb_dnr.cu` (the FP16 read since 22 Dec, late evening:
dense products with short sums, experts by row pairs), `bench/mb_pol.cu` (when cuBLAS changes its kernel with the number of tokens).
