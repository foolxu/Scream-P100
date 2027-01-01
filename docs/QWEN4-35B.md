# Qwen4-35B-A3B on two Tesla P100

> ⚠️ **Measured on one machine only.** The model came out on 4 Dec 2026 and this port was written
> the same day. One other machine has run it since, with UD-IQ4_XS and pictures ("Pictures" below); more reports are welcome.

> 🆕 **Since 8 Dec 2026 Qwen4-35B-A3B runs on q4e by default**, our own engine: it writes, edits and reads faster than the
> build below and serves one chat at a time or four at once, every answer the same as alone ([Q4E.md](Q4E.md)). `setup.sh
> --model qwen4_35b` sets up q4e; this page is about `strata-split-2`'s build for it, which stays (`--engine split`) and
> writes a little faster right after a long read.

Alibaba's **Qwen4-35B-A3B** is a 35B MoE with about 3B active parameters, 256 experts, 8 of them a token, 40 layers and an
MTP draft layer. It has a native context of 1,048,576 tokens. Its architecture is Flash-Next's (`qwen4exp`: hyper-connections,
gated DeltaNet with full attention every fourth layer, the QSA indexer, the n-gram lookup table), only smaller. So it runs on
the same split engine, `strata-split-2`, built for its sizes:

- both cards work on every layer at once, each on half of every expert;
- their sums meet in pinned host memory;
- **here every expert fits on the cards**, so nothing streams over PCIe for a short context.

We run Unsloth's **UD-Q4_K_XL** (36.2 GB: 24.7 GB of weights and the 11.5 GB lookup table). It is the largest
quantization whose experts all fit on the two cards: 20.4 GiB, about 10.2 GiB a card. With UD-Q5_K_XL about 13 % of the
experts would wait in RAM, and with Q8_0 about 35 %.

## Numbers

Our server is two Tesla P100 16 GB, each on its own PCIe 3.0 x16 link, at **125 W a card**. Each number is a single run of
the test set of our Flash-Next builds, through the OpenAI API with the profile `setup.sh` writes (768k):

- 12 fresh answers;
- code edits in a Python and a Markdown file;
- a 36,406-token read.

| Test | **Qwen4-35B-A3B, ours (5 Dec)** | 4 Dec | llama.cpp `72a780e`, same cards (layer split) |
|---|---|---|---|
| Fresh writing (12 prompts) | **145.2** tok/s | 121.2 | 42.3 |
| Edits, Python / Markdown | **272.0 / 284.5** | 230 / 241 | — |
| Reading 36,406 tokens | **1,681** | 1,594 | 554 (15,917 tokens) |
| Writing right after that read | **137.4** | 116 | 35.8 |

5 Dec: Keoian's Q5_K prompt tiles (#30) and `FNX_FOLD_ALL` (#29), and the hc and expert row kernels of a contributor's patch
set (`FNX_ROWS_W`); the code edits' answers are byte for byte those of 4 Dec. On 4 Dec's engine, at 185 W a card, the read
took 1,767 tok/s.

**Qwen's MTP update of 7 Dec** (Unsloth's revision `400b9113`, which `setup.sh` downloads since that day; only the draft
layer's bytes changed, so the answers are the same; a first shard of the release before it is updated in place, 594 MB):
fresh writing **151.5**, edits 272.0 / 281.2, the 36k read 1,718 and the answer after it 133.0 (7 Dec, 125 W, one run,
under `numactl --interleave=all`). [docs/Q4E.md](Q4E.md#the-mtp-update-of-7-dec) has the details.

The other profile we measured (64k, nothing borrowed from the experts) wrote fresh answers at 122.4 and edits at
231 / 242. For scale, on the same test set Inkling 2 Mini (`ink2`, 256k) does 81.4 / 170.6 / 167.6 and reads 37.6k tokens of
its own tokenizer at 796.

**Deep in one conversation** (the profile's settings, 125 W). Each step adds to the same conversation, reads the new part
and writes 200 tokens:

| Conversation | Read (new part), 5 Dec | Writing at that depth, 5 Dec | 4 Dec: read / writing |
|---|---|---|---|
| 30,282 tokens | 1,736 tok/s | 125.6 tok/s | 1,633 / 107.7 |
| 137,446 | 1,632 | 123.6 | 1,543 / 103.4 |
| 266,044 | 1,437 | 101.1 | 1,367 / 90.5 |
| 529,364 | 1,200 | 95.4 | 1,136 / 84.2 |
| 748,048 | 956 | 82.1 | 888 / 72.7 |

The cards hold all of the experts at the start. As a conversation grows, its K/V pages take expert slots (`FNX_ARENA=1`),
and the experts they push out are copied in from RAM when a token picks them. That is part of why writing slows with depth.

## Correctness

The profile has no lossy switches (`FNX_ROUTE_PRIOR=0`). We checked it against llama.cpp `72a780e` on 16 prompts. Both ran
the same GGUF at temperature 0, and we compared the first token's distribution:

| | Median KL (llama.cpp's top 50) | Mean KL | Same first token |
|---|---|---|---|
| Generic attention kernels, 32k | 0.0011 | 0.032 | 15 / 16 |
| P100 attention kernels, 64k (the profile's) | 0.0013 | 0.033 | 16 / 16 |
| 1M context | 0.0026 | — | — |

- The two prompts with the largest KL have a flat first-token distribution (llama.cpp's top token at p 0.17).
- The greedy answers are mostly word for word the same.
- Our sums are in a different order from llama.cpp's, so the bits are not the same.
- A few small tensors are converted when the model loads. Each comes close to its original values but is not equal to it:
  - the output head, from Q6_K to Q8_0;
  - the token embedding, from IQ4_NL to Q8_0;
  - the draft layer's dense tensors, from Q5_K to Q8_0.

## Set up and run

You need Linux, two Tesla P100 16 GB, **64 GB of RAM** (the engine holds about 40 GiB once loaded) and CUDA 12. Plan for
about 40 GB of disk.

```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100
MODEL=q35 bash build.sh                                       # Qwen4-35B-A3B's engine, into build-q35/ (the sizes are compiled in)
bash setup.sh /data/qwen4-35b-split --model qwen4_35b --engine split  # Strata v0.2.9, the model (36 GB), tokenizer, run config
bash run.sh /data/qwen4-35b-split                             # OpenAI-compatible API on http://127.0.0.1:8080/v1, in about a minute
```

- `build.sh` without `MODEL` still builds the Flash-Next engine into `build/`. The two builds sit side by side.
- `setup.sh --model qwen4_35b --engine split` downloads the two shards from `unsloth/Qwen4-35B-A3B-GGUF` (pinned revision
  `85a51187`) and checks them against SHA-256. It also:
  - makes the tokenizer folder from the GGUF;
  - teaches Strata's server Qwen4's chat template (`engine-q35/serve_qwen4.py`, below);
  - writes `profile.json` from `profile/qwen4-35b-q4_k_xl-768k.template.json`.
- There is no MTP preparation: the draft layer is in the GGUF (`blk.40`, `--mtp nextn`).
- It downloads the projector (`mmproj-F16.gguf`, 0.9 GB) and builds Strata's picture encoder, unless `--no-pictures`
  (see "Pictures").
- There is one profile so far, so `--ram`, `--coder`, `--fast`, `--cpu-experts`, `--pictures-gpu` and `--route-prior` are
  refused.

### Pictures

Unsloth's `mmproj-F16.gguf` (same pinned revision as the model) and Strata's `strata-vision`, on the CPU, up to 1,024
tokens a picture. The engine needed no change. The encoder needed one: the pinned llama.cpp does not know the model's
pre-tokenizer `qwen4`, so `engine-q35/serve_qwen4.py` makes the encoder load the vocabulary as `qwen35` (it only uses
it to mark where the picture goes). A `profile.json` written before this has no pictures: delete it and run `setup.sh`
again.

Pictures are danieldiaspt's work ([#26](https://github.com/Megla123/Scream-P100/pull/26)). Their test, 4 Dec 2026, on
2 x P100 with 30 GB of RAM and a Xeon E5-2690 v4, with **UD-IQ4_XS, not UD-Q4_K_XL**, at 256k (`FNX_ARENA=0`,
`FNX_EXPERT_RAM_GIB=off`):

- Correct: text transcription, a bar chart, shapes and colours, two pictures in one request, a follow-up question, a
  picture before and after a long text (47k tokens in all), a tool call made from a screenshot.
- Time to the whole short answer: about 3 s for a small picture, 12 s for a 1920 x 1080 one.
- VRAM use is the same as without pictures.
- One slip: in one answer it called a white background black; asked directly, it says white. llama.cpp (a newer
  P100 build, same model and projector) did not add that sentence.
- Not tested there: UD-Q4_K_XL and 768k with pictures (below), a full `setup.sh` run.

Our test of the same day with **UD-Q4_K_XL at 768k**, the profile `setup.sh` writes (2 x P100 at 125 W a card, two Xeon
Bronze 3106, 99 GiB of RAM):

- `setup.sh` on a fresh data folder, first with `--no-pictures`, then again after deleting `profile.json`: the encoder
  builds in about 6 minutes (`JOBS=12`), and `--check` then has nothing left to do. The projector was on the disk already,
  so its download did not run.
- 12 of 12 requests answered correctly: a receipt's number, date and total; shapes with their colours and text (the white
  background came out white); a bar chart, also with thinking on; two pictures in one request; a follow-up question; a
  1920 x 1080 screenshot and a tool call made from it; a dense 1600 x 900 infographic; a picture between the two halves of
  a 60k-token prompt.
- Time to the whole short answer: 9 to 11 s for a small picture (350 to 450 prompt tokens), about 36 s for 1920 x 1080 and
  for 1600 x 900 (about 1,050 prompt tokens). Nearly all of it is the encoder on these slower processors. A question about
  a picture the server has already encoded takes about a second.
- Each card holds 15,901 MiB before and after the pictures. The encoder takes 1.3 GB of RAM.
- Text speed with pictures in the profile, measured after those requests: 121.2 tok/s fresh, 230.0 / 241.8 on edits, 1,582
  reading 36k tokens. The same build without pictures: 120.7, 230.1 / 240.3 and 1,592.

Not tested on either machine: photographs, handwriting.

### Reasoning effort

Qwen4's template knows four levels: `off`, `low`, `high` (its default) and `xhigh`. `engine-q35/serve_qwen4.py` maps a
client's `reasoning_effort` onto them:

| Client | Template |
|---|---|
| `none`, `off`, `minimal` | `off` (an empty think block) |
| `low` | `low` |
| `medium`, `high` | `high` |
| `xhigh`, `max` | `xhigh` |

The patch also drops transformers' `{% generation %}` tags, which plain Jinja does not know. The rendered text stays the
same. Everything in the patch sits behind the config's `"family": "qwen4"`, so the same Strata checkout still serves
Flash-Next as before.

### Tool calls and think ends

Four parser rules for Qwen4, behind the same `"family": "qwen4"`. The first three were seen with Qwen4-35B-A3B through OpenCode:

- A declared tool written in another case is that tool, under the declared name. OpenCode declares `bash`, and the model
  sometimes writes `<function=Bash>`, which v0.2.9 sent back as text and the turn ended. The fold applies only when it
  names exactly one declared tool. With `bash` and `Bash` both declared, `BASH` is not guessed, and an exact name always
  wins.
- A `</think>` right after closing inline code or a code fence ends the thinking. v0.2.9 took it for a quoted tag, so the
  answer and its tool call stayed in the reasoning and nothing ran (Strata #8084). This is Strata main's rule with
  Niko1221/Strata#8249 and a fix for a code span that ends in a space.
- A reply that ends on the first characters of a closing tag (`\n</` after its calls) does not show them as text.
- (31 Dec 2026) A tool call the model writes inside its thinking is the reply's call when the reply ends right behind it. Qwen4's
  template puts a call right behind the text, with no line break, and v0.2.9 delivered a call from the thinking only when it
  started its line. The client got an empty reply with `finish_reason: stop`, and the agent stood still (Strata #10174,
  QwenLM/Qwen4 #26). With an answer or more thinking behind it the call stays a quote, and nothing runs. A call that names a
  declared tool may now be 1 MiB long there (32,768 characters before, too little for a whole file).

The fourth rule on 407 replies of the real model (Q4_K_XL, sampled, 125 W a card), each put through both parsers. The calls inside
the thinking were provoked: `</think>` was forbidden and `<tool_call>` made likelier.

| Replies | v0.2.9 with the first three rules | With the fourth |
|---|---|---|
| 31 that end on a call inside the thinking | 1 delivered | 31 delivered |
| 17 with such a call, cut at `max_tokens` or cancelled | 0 | 0 |
| 359 others, 320 of them with a call | | the same, to the character |

An earlier turn's thinking that a client sends back as `reasoning` (vLLM's and OpenRouter's name) is read like
`reasoning_content`. v0.2.9 dropped it, so the model did not see its own earlier thoughts.

### Loops

(31 Dec 2026) An agent on Qwen4 sometimes runs the same tool call again and again and gets the same result every time. Each step is a
correct request of its own, so nothing in v0.2.9 sees it. Every copy in the context makes the next one likelier, so the model
seldom leaves by itself (QwenLM/Qwen4 #16 and #34, other engines too). The server now has a guard, `engine-q35/serve_extra/loops.py`:

| What repeats | When it counts | What happens |
|---|---|---|
| the same calls with the same results | 3 steps in a row | the model gets a note after the result: what repeats, and to do something else |
| the same, but the results differ in numbers, times or ids | 4, 8, 16 ... steps in a row | a note; nothing is left out, as the numbers may be a job's progress |
| a long call (a script) with a word changed, the same results | 4 steps in a row | the same note |
| a cycle of 2-5 steps, the same calls and results | 2 rounds (4 when numbers in the results differ) | the same note |
| the same results again after the note | 1 or 2 more | the model sees only the first copy and the note; the repeats are left out of its prompt |
| the same block of the thinking | 3 times over 2,000 characters | the thinking is closed and the model answers |
| the same block of the answer, or of a call's arguments | 8 times over 16,000 or 40,000 characters | the reply ends with `finish_reason: length` |

- The guard is on for `"family": "qwen4"`. `"loop_guard": false` in the config turns it off.
- A conversation without a loop gets the same prompt as before, and its reply is not touched.
- The client's own history stays as it is. Only the prompt changes, and only as a function of the messages, so the next request has the
  same prompt again. Leaving the repeats out changes the prompt once per loop, and the engine reads it again that one time.
- The server says so on stderr each time: `loop guard: bash: 4 times the same result (same): the model gets a note, the repeats are left out`.
- An agent that waits for a job by asking for its status gets the note too: it says to wait longer before the next look.

Measured with the real model (Q4_K_XL, 125 W a card, the model card's sampling) on loops from real agent work, 9,500-35,000 tokens
long. The table counts the replies that ran the looped call once more, half of them with thinking:

| The loop so far | Without the guard | A note alone (a system message) | The guard as it is |
|---|---|---|---|
| a script or a search, 3 times | 15 of 16 | 2 of 16 | 1 of 24 |
| the same script, 21 times | 8 of 8 | 8 of 8 | 0 of 12 |
| three loops of 5 or 6 times | | | 0 of 36 |

- An agent set in front of the first loop, thinking off, went on for 8 or 9 steps, three times each way. Without the guard every step
  was the same script again. With it the agent repeated it once and did something else in all the other steps.
- An agent told to wait for a build that never ends, thinking off, asked for its status up to 8 times in a row and never waited in
  between. With the guard it asked at most 3 times in a row and put `sleep 30`, `60`, `120` between the looks (two runs each way).
- A thinking that could not end (`</think>` forbidden) went round in circles after about 2,800 tokens. The guard closed it, and the
  answer was right. An answer that wrote one line without end was stopped after 3,876 tokens.
- In six replies to three hard questions and in three greedy agent steps, all without a loop, the guard did nothing.
- A search over about 4,000 steps of real agent work with Qwen4 found one conversation with a loop and no false alarm.

The guard breaks a loop, it does not keep the model from starting one.

Strata's own `"reasoning_loop_recovery"` stays off. It looks for passages of 12 words that come back anywhere in the last 2,000
words, and a long normal thinking about code has those.

### Two parts for q4e only

(31 Dec 2026) They sit behind config keys of their own, and [q4e](Q4E.md) has to be rebuilt for them:

- `"auto_pin": true`: the server marks the system prompt with its tools, from 1,024 tokens on, as the shared prefix of every request without
  pictures that names none itself (`pin=N`; [what q4e does with it](Q4E.md#a-prompt-that-goes-back-31-dec-2026)).
- `"engine": true` and `"prep"` in the `vision` part: q4e encodes the pictures on the cards, and `strata-vision` is started only for one that the
  cards cannot take ([more](Q4E.md#pictures)).

**To get the parser rules and the loop guard on an installed q4e**, pull and run the patch again on the Strata folder, then restart the server.
No rebuild:

```bash
git pull
python3 engine-q35/serve_qwen4.py "$STRATA"
```

The tests are in `engine-q35/serve_tests/`. Copy them into the taught checkout's `serve/` and run them there:

```bash
cp engine-q35/serve_tests/test_*.py "$STRATA/serve/"
(cd "$STRATA" && .venv/bin/python -m unittest serve.test_tool_name_case serve.test_parser_think_end_quotes \
  serve.test_closing_tag_stub serve.test_parser_other_families serve.test_call_in_thinking serve.test_loop_guard)
```

## A DFlash 2 drafter beside the MTP layer (`FNX_DFLASH2`, off by default)

`FNX_DFLASH2=<gguf>` in the profile's `env` loads the DFlash2 drafter trained for this model
([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) from its Q8_0 GGUF (0.43 GB; for
example `dflash2-Qwen4-35B-A3B-Q8_0.gguf` of `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`). One block pass writes up to 7 drafts
from the model's own layer inputs. The model checks every draft as it checks the MTP layer's, so **the answers do not
change**: six greedy test answers were the same text, byte for byte, with it and without, in each of three rounds.

Measured on 2 x P100 at 150 W a card (two Xeon E5-2696 v3) with the 768k profile above, with `FNX_DFLASH2` and
`FNX_ARENA_RESERVE_MIB=320` against the profile as it is; three rounds, interleaved, a fresh load each, tok/s:

| six questions through the server, greedy | Python | Rust | a story | Python with thinking | a 9k document's summary | a 16k document's | average |
|---|---:|---:|---:|---:|---:|---:|---:|
| the profile as it is | 136.5 | 126.1 | 110.4 | 133.0 | 120.8 | 128.9 | 125.9 |
| **with the drafter** | **161.6** | **141.6** | 108.0 | **151.9** | 121.2 | 128.6 | **135.5** |

| bench.py | fresh (12 prompts) | edits, Python / Markdown | reading 38,844 tokens | writing right after it |
|---|---:|---|---:|---:|
| the profile as it is | 120.3 | 220 / 239 | 1,703 | 115.1 |
| with the drafter | 121.7 | 222 / 237 | 1,696 | 113.4 |

Code is written 12 to 18 % faster. A story is 2 % slower and the short answer after a long read 1.5 %: an answer's first
blocks are tried before the rules below send it back to the chain. The edits and the read stay where they were.

- **It costs** 336 MiB of each card: the drafter is whole on both (282 MiB of Q8_0 matrices, rings of 2,560 positions,
  buffers). With `FNX_ARENA_RESERVE_MIB=320` (512 without the setting) the profile still loads its 786,432 positions; the
  K/V pool reaches 812,544 instead of 838,272, and its own pages before it borrows expert slots are 778 instead of 912.
- **What it reads.** The mixed input of the token mixer of layers 20, 24, 28, 32, 36 (counted from 0; the file's
  `dflash.target_layers`): what each of these layers' first hyper-connection read hands its mixer, in the windows and on the
  prompt path. SGLang, where the drafter is served, captures the same rows (sgl-project/sglang#55182). llama.cpp's master
  gives a drafter the mean of the four streams instead (`hc_stream_mean`), and ggml-org/llama.cpp#33695 changes that for
  this drafter. Here the mean (`FNX_DFLASH2_TAP=0`, for the record) had the first draft stand 63 % of the time and 7 drafts
  give 2.8 tokens a round; the mixed input 71 % and 3.65.
- **When a block runs** (`engine/src/session.cpp`; every round still starts with the MTP layer's first draft):
  - the MTP layer's share for its first draft is at least 0.95 (`FNX_DFLASH2_P1`): only where the next tokens can be told
    do a block's drafts pay for its 3 ms and their rows;
  - the answer's recent blocks kept at least 2 drafts on average (`FNX_DFLASH2_KEEP`; the first two blocks are free, every
    8th such round tries one again): prose goes back to the chain;
  - less than half of the answer's recent tokens came from lookup runs (`FNX_DFLASH2_COPY`): an edit's copy is the lookup's.

  The block's first draft is the surer of its own and the MTP layer's; a further draft is kept while its share among its 16
  candidates is at least 0.6 and the product of the shares at least 0.55 (`FNX_DFLASH2_QMIN`, `FNX_DFLASH2_PMIN`).
  `FNX_DFLASH2_MODE=2` runs a block every round, `0` none.
- **How the rules were chosen.** `FNX_DFLASH2_LOG=<file>` writes, for every position of an answer, the MTP chain's and the
  block's drafts with their shares (none used: slow). `engine-q35/d2_policy.py` replays drafting rules over such a log with
  the cost of a window, a block and an MTP call (`D2_COST` for another machine's). It gave the chain's measured speeds
  within 1 % and the block's before they were measured.
- **Checks.** `FNX_DFLASH2_DUMP=<dir>` dumps a block's inputs and every stage; `engine-q35/d2_ref.py` computes the block in
  numpy after llama.cpp's graphs (`dflash.cpp`, `dflash2.cpp`): all 80 stages agree. `FNX_DFLASH2_STATS=1` prints each
  answer's rounds by source (chain, block, lookup), `FNX_DFLASH2_PROF=1` a block's stages.
- A block is 3.0 ms as one graph a card. Its products run on the engine's Q8_0 kernels with the input rows as q8_1
  (`FNX_DFLASH2_Q8=0`: a float kernel, 3.7 ms). Half precision would not be faster on a P100: cuBLAS over f16 weights at 8
  rows takes 0.153 ms for a layer's gate | up and 0.125 for its down, the Q8_0 kernel with its quantization 0.144 and 0.116.
- Not done: `setup.sh` neither downloads the drafter nor writes the two settings; the Flash-Next build has no drafter.
## The Q8_0 file

Q8_0 (60 GB with its lookup table) does not fit: with the profile below 2,268 of its 10,240 experts wait in RAM. `FNX_CPU_EXPERTS=1` computes a
window's missing experts on the CPU instead of copying them in, and three additions make that path cheaper here:

- the Q8_0 gate|up rows on the CPU in AVX2 (`gu_chunk_q8`), as Q4_K and Q5_K already were;
- `FNX_CPU_TAKE1=3` with `FNX_CPU_POST_RR=1`: the hand-off runs in every layer of every window once an expert is in RAM,
  whether the layer misses one or not. The router's last block now posts the CPU's list (no post kernel, no fork and join
  on a third stream), and the CPU's rows are taken by extra blocks of the down rows' launch (no wait and scatter launches);
- `FNX_KEEP_PAGE_CACHE=1`: the files stay in the page cache after a load. Without it a load drops them and the next one
  reads 37 GB from the disk again (ours is an HDD).

`profile/qwen4-35b-q8_0-256k.template.json` is the profile these were measured with (6 GiB of the experts in RAM by
`engine/data/expert-routes-qwen4-35b.bin`, tallies of our own requests; 262,144 positions; the lookup table and the token embedding, 22.3 GB, locked in RAM).
`setup.sh` does not write it yet, and its picture settings are the 4-bit template's,
untested with this file.

2 x P100 at 150 W a card (two Xeon E5-2696 v3, 16 threads a card), that profile on main (675afa93, built with the
page-cache switch alone) and with the three, three rounds, interleaved, tok/s:

| | six questions through the server | fresh (12 prompts) | edits, Python / Markdown | reading 38,844 tokens | writing right after it |
|---|---:|---:|---|---:|---:|
| main | 112.1 | 106.6 | 219 / 240 | 1,741 | 94.4 |
| with the three | **120.8** | **116.4** | 223 / 243 | 1,739 | 112.1 |

The same values: the yardstick on the CPU path is byte-identical with `FNX_CPU_TAKE1=3 FNX_CPU_POST_RR=1` and without them,
for this file and for UD-Q4_K_XL with 2 GiB of its experts in RAM and `FNX_ROWS_W=1` (whose down kernels step aside for a
launch that carries the CPU's rows).

### UD-Q4_K_XL once a long conversation has taken expert slots

For UD-Q4_K_XL the CPU path needed a decoder for the Q6_K half blocks its down experts are repacked into (`ref_q6_kh`,
`simd_q6_kh`: the Q6_K decoder's values). Without it the path switched itself off for that file, and an expert whose slot
the K/V pool had taken was copied in when picked. The 768k profile with `--vram-elastic`, expert slots lent as a long
conversation takes them (POST /v1/vram; eight greedy prompts of 300 tokens at each step, then `bench.py` at the last one),
2 x P100 at 150 W, three rounds, interleaved, tok/s:

| experts off the cards | main (675afa93) | with `FNX_CPU_EXPERTS=1 FNX_CPU_POST_RR=1 FNX_CPU_TAKE1=1` |
|---:|---:|---:|
| 0 | 156.5 | 158.0 |
| 1,427 | 136.0 | 138.8 |
| 2,768 | 108.7 | **127.5** |
| 2,768, `bench.py` fresh | 109.9 | **118.6** |
| 2,768, edits Python / Markdown | 172 / 209 | **236 / 264** |

With `FNX_ROWS_W=1` this file's take is `FNX_CPU_TAKE1=1`, not 3 (123.2 at 2,768): a launch that carries the CPU's rows
keeps the old down kernel. The 768k template does not set the three: whether the path pays depends on the box's CPUs.

## A long conversation's memory from every expert pool, and lending that changes no value

UD-Q4_K_XL's experts sit in three pools by size: layers 0-15 (0.91 MiB a card's half), 16-23 (0.97) and 24-39 (1.10). As a
conversation grows its K/V pages borrow expert slots (`FNX_ARENA`), but only from the largest pool, so a long conversation
pushes out experts of layers 24-39 that are still used while colder ones elsewhere stay. And a lent expert, copied in for a
window or computed on the CPU, added its sums in another order than a resident one: the answers changed with what was lent
(a long conversation's pages, or the slots the picture encoder takes with `--vram-elastic`).

- `FNX_ARENA_ALL=1`: all three pools are in the card's arena, each coldest first, and the K/V pool borrows the coldest slot
  a byte of any pool next (a plan made at load). The borrowed pages are no longer one run, so the K/V pool's top is a count
  and a step's page is looked up; with `--vram-elastic` the encoder's pages go back to the driver a run at a time (a run a
  pool). Not with `FNX_PF_LEND` or more than one lane.
- `FNX_ROWS_P2_G1=1`: the experts copied in for a window (phase 2) run on the lanes `FNX_ROWS_G1` gives phases 0 and 1, so a
  copied-in expert's rows add their parts in a resident one's order.
- `FNX_CPU_EXACT` now covers Qwen4's down rows (Q5_K, and the Q6_K half blocks the loader repacks), and takes its gate|up
  lanes from `FNX_ROWS_G1` (4 in the Qwen4 profile, where it assumed `FNX_ROW_G`'s 2). Written by a second machine's session
  (two P100, one on PCIe x4, a 4-core i7); its tests: `split_cpu_exact_test`, and `split_cpu_exact_gpu_test` against the
  card's row kernels with `FNX_ROWS_G1=4` and `FNX_ROWS_W=1` (1,843,200 values, 0 differ).
- `FNX_ARENA_PRELEND_FILE=<file>` (a test): the number in the file is how many borrowed pages are held unused, as a long
  conversation's would be, read before every window.

The templates leave both off: set `FNX_ARENA_ALL=1 FNX_ROWS_P2_G1=1` in a profile's `env` to use them.

**The same values.** The yardstick (5 texts, 4,995 positions through decode windows) with the two switches is byte-identical
with nothing lent and with 3,000 borrowed pages held; without them, 3,000 pages held change it. With 4,000 MiB given to the
driver and taken back before every window (`FNX_VRAM_CHURN=4000`, 320 times, 1.86 GiB a card each time) it stays
byte-identical. Six greedy answers through the server are the same with nothing given up, with the encoder's 1,623 MiB held
and with 3,000 pages held (without the switches: three of six change with the pages held). In our own build, with the CPU path
exact, a real 690,970-token conversation got the same answer with one pool lending and with all three (without the exact
paths the two answers parted after 49 characters).

**Speed.** The template's profile with `--vram-elastic`, 2 x P100 at 150 W, eight greedy prompts of 300 tokens at each step
with memory given up as the encoder or a long conversation would take it; three rounds, interleaved, tok/s:

| memory given up | as main does | `FNX_ARENA_ALL=1 FNX_ROWS_P2_G1=1` |
|---|---:|---:|
| nothing | 157.5 | 157.6 |
| the encoder's 1,623 MiB | 135.6 | 137.3 |
| 1,300 borrowed pages (a conversation about 400k tokens long) | 134.4 | 137.8 |
| 2,600 (about 650k) | 97.4 | **124.6** |
| 3,200 (about 760k) | 66.7 | **117.7** |

With every pool lending the K/V pool reaches 1,621,440 positions with the template's 4,096-row prompt chunks, so
`--max-context 1048576` needs no smaller chunks (1,048,576 needed 1,024-row chunks before, a short read 19 % slower): the
template with it reaches 1,647,168 positions, and one run of bench.py gave fresh 143.9 tok/s, edits 262 / 282, a
38,844-token read 1,821 and the answer after it 135.8. In our build a 938,595-token conversation was read at 1,094.5 tok/s
that way (907 with the 1,024-row chunks).

Copying the lent experts in beat computing them on the CPU exactly on our two Xeons (with 3,200 pages held: copies 131.3,
the exact CPU path 117.4, the plain fp32 CPU path 140.6 in our build with the drafter). On the 4-core machine the CPU path
costs more still. With `FNX_CPU_EXPERTS=1` and without `FNX_CPU_EXACT` the answers still change with what is lent.

## What changed in the engine

| Change | Where |
|---|---|
| **The sizes as a build option.** `SCREAM_MODEL=q35` (`MODEL=q35 bash build.sh`) compiles Qwen4-35B-A3B's sizes: N 2048, D 8192, 40 layers, 256 experts top-8, FF 512, 32 value heads, 16 query heads, PLE 16 × 128. It also sets the split tables for 16 query heads and the hyper-connection slices from D (320 columns; Flash-Next's 384 would read past the weights). | `model.hpp`, `card_split.hpp`, `hc.cuh`, `CMakeLists.txt`, `build.sh` |
| **Merged tensors read as their parts.** The newer GGUF converter merges `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject`. The loader adds row views under the old names, so the rest of the engine sees Flash-Next's layout. | `gguf.cpp` |
| **Q6_K experts, repacked for Pascal.** Layers 16-39 keep their down experts in Q6_K. One 210-byte group of 128 rows does not fit the P100's 48 KB of shared memory, so the loader repacks each super-block into two half blocks (`T_Q6_KH`, 106 bytes each, the same values). The expert kernels read them in decode and prompt paths. | `tensor_convert.hpp`, `p100_iq_gemm.cuh`, `p100_moe_rows.cuh`, `p100_moe.cu`, `kernels.cu` |
| **Down experts split by whole super-blocks.** Half of a down row is 256 values, one K-quant super-block. | `model.cpp` |
| **Q5_K prompt rows on the 64-row tiles** (`FNX_Q5K_V64`, 2 by default). Sixteen of the 40 layers keep their experts in Q5_K. Its 12 staging words a row do not fit the 128-row tiles at 256 lanes (53 KiB), so the prompt path ran them on 128 lanes; the 64-row tiles hold them at 256 (32 KiB). The same values: the yardstick with 500 tokens of each text through the prompt path is byte-identical. A 38,844-token read on 2 x P100 at 150 W, three interleaved rounds: 1,704 → 1,815 tok/s, the rest level. `1`: the down rows only, `0`: as before. | `p100_moe.cu` |
| **hc and expert row kernels for the decode windows** (5 Dec, from a contributor's patch set). hc: with 64 shares on 56 blocks, a column's idle lanes take the block's second share at once, so every share's weights are in flight before the barrier (Qwen4's build only). Expert rows (`FNX_ROWS_W=1` with `FNX_ROWS_G1=4`, set in the profile): gate\|up and down rows in kernels that add in the order of the launches they replace. The code edits' answers byte for byte as before; fresh writing 122.2 → 145.2, edits 229.8 / 241.3 → 272.0 / 284.5, the answer after a 36k read 115.8 → 137.4. | `hc.cuh`, `p100_moe_rows.cuh` |
| **The draft layer from the GGUF.** The draft layer is `blk.40`. Its `eh_proj` splits into the embedding and hidden halves, and `hc_head` is the mixer (`--mtp nextn`). | `model.cpp` |
| **P100 attention kernels for 8 query heads a KV head.** Flash-Next has 12. Reading went from 1,240 to 1,596 tok/s against the generic kernels. | `p100_attn.cuh` |
| **`FNX_ROWS_G1`**: the decode expert kernels give a row 4 lanes when it is short (gate and up: 512 values) and 1 lane when it is one super-block (down). Fresh writing went from 118.3 to 122.4. | `p100_moe_rows.cuh` |
| **An expert-use profile** (`engine/data/expert-routes-q35.bin`, `FNX_EXPERT_PROFILE`): which experts the cache keeps on the cards when a long context takes slots, counted on our test set with `FNX_ROUTE_COUNT`. | `engine/data/` |
| Switches for debugging: `FNX_DD_SYNC` (unrecorded windows with a sync before each dump point) and `FNX_WARM_PF=0` (no prompt-path warm-up, for compute-sanitizer). | `engine.cu`, `engine_common.cu` |

Flash-Next's build does not change. Every Qwen4 path is behind `FNX_Q35` or a tensor type Flash-Next's files do not have.

On the sm_61 build (`--p5000`) the model's expert types Q4_K, Q5_K, Q6_KH half blocks and IQ4_XS run on the P5000 f32
kernels (`p5000_pf_gemm.cuh` for the prompt path, `p5000_rows.cuh` for decode); any other type stays on the P100's f16
kernels (`FNX_P5000_LOG=1` names each fallback once). Their f32 sums round differently from the f16 path and are not
bit-exact to it. See [GUIDE.md](GUIDE.md#two-quadro-p5000-16-gb).

### Profile settings that matter

| Switch | Value | Why |
|---|---|---|
| `FNX_ARENA` | 1 | K/V pages borrow expert slots as the context grows, so 786,432 positions fit (827,520 at most with `FNX_PF_ROWS` 4096, 984,000 with 2048, which reads about 10 % slower) |
| `FNX_EXPERT_RAM_GIB` | 0 | every expert starts on the cards (2 GiB in RAM only: writing −10 %) |
| `FNX_PF_LEND`, `FNX_PF_STAGE_ALL` | 0, 0 | lending the prompt path's buffers from expert slots dropped writing after a read to 27 tok/s here, where no expert waits in RAM |
| `FNX_PF_PASS` | 4 | reading 1,597 → 1,627 (3: 1,563) |
| `FNX_ROWS_G1`, `FNX_ROWS_BT`, `FNX_HC1` | 4, 128, 5 | fresh writing 117.5 → 122.4 together |
| `FNX_FOLD_ALL` | 1 | `FNX_FOLD` 2 (the router's blocks write the window's f16 rows) also when every expert is on the cards: a launch a layer less. The same values (the yardstick's file byte for byte). On 2 x P100 at 150 W, three interleaved rounds: fresh writing 120.0 → 121.3, the short answer after a 38,844-token read 114.9 → 116.2, edits and the read level |
| `--spec 4 --lookup 15` | | the MTP drafter and prompt lookup as in Flash-Next's profiles. With lookup 3, fresh writing was 2 % faster but edits were 18 % slower. |

Tried and dropped on 4 Dec:

- the sub-chunk GDN prompt path at 16 columns (`FNX_PF_GDN_CHUNK=1`): 1,504 tok/s instead of 1,599;
- f16 hyper-connection sums;
- 28 hyper-connection blocks;
- `FNX_PF_JOBV=7`;
- `FNX_PF_ROWS=8192`, which does not fit;
- other draft vocabularies;
- a stop table for drafts;
- other draft cost constants.

## Not done yet

- **More on pictures.** No photographs or handwriting yet. The encoder on a card (`--pictures-gpu`) is still refused, and
  on the CPU a 1920 x 1080 picture takes 12 to 36 s.
- **Faster kernels.** In a decode window the expert and hyper-connection kernels run at 120-170 GB/s, well below the
  P100's bandwidth. They wait on latency, not on bytes. Writing at 130+ and reading at 2,000+ need work there.
- **Other quantizations.** A larger one would put experts in RAM, as Flash-Next's do.
- **Several conversations at once, and other machines.**
