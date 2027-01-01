<div align="center">

# 😱 Scream P100

**Big MoE and dense models on two retired Tesla P100s. Loud fans, fast tokens.**

[![Scream P100: nine models on seven engines, on two Tesla P100 16 GB. New on GitHub: Tencent's Hy4.1 flash 220B at 48 tok/s writing code and 779 reading on hy41, a test build. Qwen4-35B-A3B at 250 and 2,067 on q4e with the writing kernels of Junk GPU Lab's 404 Engine, four chats at once at 274 in all; Mistral 5 Nano 95B at 170 and 1,700 with up to 1M of context on m5n; DeepSeek V4 Flash 284B at 50 and 974 and V4.1 Flash 552B at 42 and 1,278 on ds4, a test build; Muse Glimmer 1.5 30B at 100 and 433 with 1M of context on mg; Inkling 2 Mini at 99 and 1,031 on ink2; Qwen3.8-Flash-Next 125B at 67 and 1,012 and Edge0-145B at 55 and 691 on strata-split-2. Also on two Tesla M40, Tesla P40, Quadro P5000, Quadro K6000 or Radeon MI25, and on four P100](docs/scream-p100-1231b.jpg)](#-engines-and-models-at-a-glance)

🆕 **New on GitHub since 24 December 2026: [🐧 Hy4.1 flash](#-hy41-flash-an-engine-of-its-own-test-build)**, Tencent's 220B model in its official INT4,<br>on an engine of its own (test build): **48 tok/s** writing code, **779** reading, 512k of context, thinking, tools and pictures, in 96 GB of RAM.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![GPU: 2× Tesla P100](https://img.shields.io/badge/GPU-2%C3%97%20Tesla%20P100%2016%20GB-76b900?logo=nvidia&logoColor=white)
![PCIe 3.0 x16 per card](https://img.shields.io/badge/PCIe-3.0%20x16%20per%20card-76b900)
![CUDA 12 · sm_60, sm_61, sm_52](https://img.shields.io/badge/CUDA-12.x%20%C2%B7%20sm__60%20%C2%B7%20sm__61%20%C2%B7%20sm__52-76b900)
![Context up to 1M](https://img.shields.io/badge/context-up%20to%201%2C048%2C576%20tokens-orange)
![API: OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-support%20the%20work-ff5e5b?logo=kofi&logoColor=white)](https://ko-fi.com/megla123)

[🐧 **Hy4.1 flash** 🆕](#-hy41-flash-an-engine-of-its-own-test-build) · [⚡ **Qwen4-35B-A3B**](#-q4e-one-chat-or-several) · [🌀 **Mistral 5 Nano**](#-mistral-5-nano-an-engine-of-its-own) · [🐋 **DeepSeek V4 and V4.1 Flash**](#-deepseek-v4-flash-and-v41-flash-test-build) · [🔆 **Muse Glimmer 1.5**](#-muse-glimmer-15-an-engine-of-its-own) · [🦑 **Inkling 2 Mini**](#-inkling-2-mini-an-engine-of-its-own) · [🧠 **Flash-Next and Edge0**](#-models)

[🏁 **All engines at a glance**](#-engines-and-models-at-a-glance) · [Quick start](#-quick-start) · [Speed](#-speed) · [Models](#-models) · [Other cards](#-other-cards-p40-p5000-m40) · [How it works](#-how-it-works) · [Requirements](#-requirements) · [News](#-news) · [Full guide](docs/GUIDE.md)

</div>

## ✨ What Scream P100 gives you

- 🧠 **Nine big models on two retired Tesla P100 16 GB (2016), on seven engines built for them.**
  - 🌱 It all started with **[Strata](https://github.com/Niko1221/Strata)**: `strata-split-2` is our P100 port of its split engine, for **Qwen3.8-Flash-Next 125B** and
    **Edge0-145B**. [What we use from Strata](#-it-started-with-strata)
  - Six more are our own engines, written later for other models:
    - 🐧 `hy41` for Tencent's **Hy4.1 flash**, 220B, in its official INT4 (🆕 **new on GitHub**, test build);
    - ⚡ `q4e` for Alibaba's **Qwen4-35B-A3B**, for one chat or four at once, since 30 Dec with the writing kernels of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine) 🙏;
    - 🌀 `m5n` for Mistral AI's **Mistral 5 Nano**, 95B, with up to 1M of context;
    - 🐋 `ds4` for **DeepSeek V4 Flash**, 284B, and **V4.1 Flash**, 552B (test build);
    - 🔆 `mg` for Meta's **Muse Glimmer 1.5**, a dense 30B with 1M of context on the cards;
    - 🦑 `ink2` for Thinking Machines' **Inkling 2 Mini**, 26B, on two cards or one.
- ⚡ **Fast on old cards:** Qwen4-35B-A3B writes **250 tok/s**, new code at **312**, edits code at **357 / 360** and reads a 36k prompt at
  **2,067 tok/s** at 125 W a card (2,406 with the opt-in `Q4E_READ_POWER=185`): 5.9× llama.cpp's writing on the same two cards.
  Inkling 2 Mini writes 99.3 tok/s (7.6×) and reads 1,031. Mistral 5 Nano, a 95B MoE with about half of its experts in RAM, writes
  code at **170** and reads a 33.6k prompt at **1,700**. Muse Glimmer 1.5, a dense 30B, writes **100**, code up to 146, and reads 433.
  DeepSeek V4 Flash, a 284B MoE with 97 GB of weights, writes **50** and reads 16k tokens at **974**; V4.1 Flash, 552B in 121 GB and
  a 111 GB table on the SSD, writes **42** and reads 16k at **1,278** (test builds).
  And the new one, Hy4.1 flash, a 220B model in Tencent's official INT4, writes code at **48** and reads 16k at **779** at 125 W (test build).
  Both cards work on every layer at once, and drafts (the model's MTP layer, DFlash 2, prompt lookup) let them check several
  tokens a step.
- 🔒 **Your power settings stay yours:** no engine changes the cards' power limits unless you ask it to. Raising them while a
  long prompt is read is a switch you turn on (`Q4E_READ_POWER`, `M5N_READ_POWER`, `MG_READ_POWER`, `HY41_READ_POWER`), never a default.
- 🎯 **Exact by default:** every speedup was checked against the build before it, the same tokens and first-token logits
  (KL 0). Four defaults of 22-30 Dec are not the same to the bit, and say so. None has a loss we can measure, and a switch brings the
  one before back: Mistral 5 Nano reads prompts in FP16 (`M5N_PF_HALF=0`: FP32), Muse Glimmer 1.5 reads and writes with kernels that add in another
  order (`MG_PF3=0 MG_FA=1` for reading, `MG_NW=0` for writing), Qwen4-35B-A3B reads with an f16 product that rounds differently (`Q4E_PF_G3=0`). The few lossy options are off unless you set them.
  The `ds4` test builds are measured against llama.cpp instead: their own replies can change with rounding ([how much](engine-ds4/README.md#deepseek-v41-flash)).
  So can `hy41`'s, which is measured against a NumPy reference of the official weights ([how much](engine-hy41/README.md#speed-31-dec-2026)).
- 👥 **Ready to serve:**
  - an OpenAI-compatible API, tool calls and pictures (all but the two DeepSeek models);
  - long contexts: 786,432 tokens for Qwen4-35B-A3B in 64 GB of RAM, 1,048,576 for Muse Glimmer 1.5 (all of it on the cards) and Mistral 5 Nano;
  - up to four chats at once on q4e, each answer bit for bit the one it gets alone;
  - `build.sh` / `setup.sh` / `run.sh` that set it all up. No NVLink: plain PCIe.
- 🧪 **Other cards:** two Tesla M40 24 GB, Tesla P40 24 GB, Quadro P5000 16 GB or Kepler Quadro K6000 12 GB run builds of
  their own, and a community port runs the split engine on two Radeon MI25. [Other cards](#-other-cards-p40-p5000-m40)
- 🧰 **Tools for your machine:** `tune/check.py` finds what limits it, `tune/tune.py` measures the exact switches on it, and
  `bench/bench.py` compares it with ours.

> *Why "Scream"?* Under full load, the fans cooling two P100s in a 2U server scream. The tokens come out fast anyway.

## 🏁 Engines and models at a glance

Every number is from one machine, two Tesla P100 16 GB, each on its own PCIe 3.0 x16 link, except the 🧪 rows for other
cards ([Other cards](#-other-cards-p40-p5000-m40)) and the two DeepSeek models', from another machine with two P100 ¹⁰. The figures are tok/s at temperature 0, one request at a time, with drafting on.
Each row ran the same kinds of test:

- fresh answers;
- code edits in a Python and a Markdown file;
- one long prompt read at once, 36-39k tokens (Hy4.1: 16k; Mistral 5 Nano: 33.6k; Muse Glimmer 1.5: 3.6k; the P40: 12k).

| Engine | Model | ✍️ Writing | ✏️ Edits (Py / Md) | 📖 Reading | Context | RAM | Answers |
|---|---|---:|---:|---:|---|---|---|
| 🆕 **`hy41`**, our newest engine,<br>**new on GitHub**, 🧪 test build<br>`engine-hy41/` | [**Hy4.1 flash**](engine-hy41/README.md) · official INT4 (76 GB) + Engram (36 GB, on the SSD)<br>Tencent, **220B**, a 155B MoE | **48** ³ | 75 ³ | **779** ³<br>745 on a 61k prompt<br>848 with `HY41_READ_POWER=150` | **512k** | 96 GB | KL 0.008-0.014 against a NumPy reference |
| **`q4e`**, our own engine,<br>**one chat or four at once**<br>`bash engine-q4e/build.sh` | [**Qwen4-35B-A3B**](docs/Q4E.md) · UD-Q4_K_XL<br>Alibaba, 35B MoE, 3B active<br>4 chats at once: **274 tok/s** in all ¹<br>🙏 writes with the kernels of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine) | **250** ¹<br>**312** new code | **357 / 360** ¹ | **2,067** ¹<br>2,406 with `Q4E_READ_POWER=185` | 768k | 64 GB | KL 0.001 against llama.cpp |
| **`strata-split-2` · q35**<br>`MODEL=q35 bash build.sh` | [Qwen4-35B-A3B](docs/QWEN4-35B.md) · UD-Q4_K_XL<br>the split engine's build for it ⁴ | 151.5 | 272 / 281 | 1,718 | 768k | 64 GB | no lossy switch |
| **`ink2`**, our own engine<br>`engine-inkling2/` | [**Inkling 2 Mini**](docs/INKLING2.md) · NVFP4<br>Thinking Machines, 26.4B looped MoE | 81.4 ²<br>**99.3** on its own prompts | 170.6 / 167.6 | 796 ²<br>**1,031** on a 4k prompt | 256k / 512k | small: the model is in VRAM | exact |
| **`mg`**, our own engine<br>`engine-mg/` | [**Muse Glimmer 1.5**](engine-mg/README.md) · Q4_K (INT4)<br>Meta, 30B **dense** | **100** ⁹<br>59 without drafts | 196 ⁹ | **433** ⁹<br>401 on a 32.7k prompt<br>486 / 455 with `MG_READ_POWER=185` | **1M** | small: the model is in VRAM | KL 0.0009-0.003 against llama.cpp |
| **`m5n`**, our own engine<br>`engine-m5n/` | [**Mistral 5 Nano**](engine-m5n/README.md) · MXFP4 (preview)<br>Mistral AI, 95.2B MoE, 6.7B active | **170** ⁶ | 215 ⁶ | **1,700** ⁶<br>1,160 on a 4.2k prompt<br>990 / 810 with `M5N_PF_HALF=0` (FP32) | **up to 1M** | ~52 GB free, 61 at 1M | KL 0.0003-0.0022 against llama.cpp, read in FP16 or FP32 (Q8_0 upload; 0.0001-0.0016 on BF16) |
| **`strata-split-2`**, our P100 port<br>of **Strata's** split engine<br>`bash build.sh` | [**Qwen3.8-Flash-Next 125B**](#-models) · IQ3_S<br>ISTA-DASLab GSQ-RCO | 66.5 | 110.7 / 115.8 | 1,012 | 512k | 96 GB, or 64 GB at 256k | exact |
| | Qwen3.8-Flash-Next 125B · UD-Q4_K_XL<br>Unsloth | 55.5 | 67.6 / 71.5 | 958 | 512k | 96 GB, or 64 GB | exact |
| | ⚠️ Qwen3.8-Flash-Next 125B · **fast** UD-Q4_K_XL<br>the Coder's experts, for code and English | 73.9 | 125.1 / 126.4 | 1,007 | 512k | 96 GB, or 32 GB | lossy |
| | **Edge0-145B** · NVFP4<br>Edge0, Flash-Next with latent experts | 55.0 | 96.6 / 98.9 | 691 | 512k | 96 GB | exact |
| 🧪 **`ds4`**, our own engine, test build<br>`engine-ds4/` | [**DeepSeek V4 Flash**](engine-ds4/README.md) · UD-Q2_K_XL (97 GB)<br>DeepSeek, **284B** MoE | **50** ¹⁰<br>40 without drafts | | **974** ¹⁰<br>937 on a 30.9k prompt<br>782 on 3.6k | 64k ¹⁰<br>🧪 `-c` up to 1M, not run yet | **128 GB** | KL 0.016-0.020 against llama.cpp |
| 🧪 **`ds4`**, the same engine, test build<br>`engine-ds4/` | [**DeepSeek V4.1 Flash**](engine-ds4/README.md#deepseek-v41-flash) · IQ1_M (121 GB) + Engram (111 GB, on the SSD)<br>DeepSeek, **552B** MoE | **42** ¹⁰<br>35 without drafts | | **1,278** ¹⁰<br>1,125 on a 30.9k prompt<br>583 on 3.6k | 64k ¹⁰<br>🧪 `-c` up to 1M, not run yet | **128 GB** (147 measured) | KL 0.005-0.014 against llama.cpp |
| 🧪 **`q4e`**, `ARCH=sm_52` | Qwen4-35B-A3B · UD-Q4_K_XL on **2× Tesla M40 24 GB** | 89.7 | 173 / 178 | 787 | 512k | 30 GB | rounding ⁷ |
| 🧪 **`q4e`**, `ARCH=sm_61`<br>a contributor's run (spamferkel) | Qwen4-35B-A3B · UD-Q4_K_XL on **2× Tesla P40 24 GB** | 117.9 | | 1,076 ⁸ | 384k | ~50 GiB | rounding ⁷ |
| 🧪 **`q4e`**, `--p5000`<br>a contributor's run (mdh-technics) | Qwen4-35B-A3B · UD-Q4_K_XL on **2× Quadro P5000 16 GB** | 81 | | 696 | 768k | 64 GB | rounding ⁷ |
| 🧪 **`q4e`**, `ARCH=sm_35`<br>a contributor's run (technomonkey58) | Qwen4-35B-A3B · **UD-Q3_K_XL** on **2× Quadro K6000 12 GB** | 55.8 | 76.2 / 78.9 | 134.6 | 40k | | rounding ⁷ |
| 🧪 `strata-split-2`, branch [`m40-2x`](#two-tesla-m40-24-gb) | Flash-Next · IQ3_XXS on **2× Tesla M40 24 GB** | 45.7 | 62.9 / 66.7 | 420 | 256k | 32 GB | |
| 🧪 **`strata-split-2`**, `--p5000`<br>a contributor's run (mdh-technics) | Flash-Next · IQ3_S on **2× Quadro P5000 16 GB** | 46.9 | 58.9 / 60.9 | 487 | 512k | 96 GB | rounding ⁵ |

Power: a P100's own default is 250 W, and we run ours lower. The Qwen4-35B-A3B, Muse Glimmer 1.5, Mistral 5 Nano and Hy4.1 rows are from 125 W a
card (the `..._READ_POWER=185` and `=150` figures: so many watts while a long prompt is read), the Flash-Next, Edge0 and Inkling rows from 185 W, the rows for
other cards from those cards' own settings.
On the same two P100s, llama.cpp writes Qwen4-35B-A3B at 42 tok/s and reads at 554. It does Inkling 2 Mini at 13 and 143.
Our setup before the split engine (Strata 0.2.9's layer split with our P100 kernels) wrote Flash-Next IQ3_S at 47-55 tok/s and read it at 620-650.

¹ q4e through Strata v0.2.9's server with the configs `setup.sh` writes. Writing since 30 Dec 2026 with the kernels of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine)
(before: 153 fresh, 175 new code, 300 / 312 on edits): 250 fresh and 312 for new programs, 213 right after a 38.8k read, sampled
replies (temperature 0.7) 209-291 (before 122-153), four chats at once 274 tok/s in all for fresh answers and 333 for code edits (before 220 and 285),
each answer bit for bit the one it gets alone; every greedy test reply is the one the kernels before gave. On 23 Dec 2026
one chat at a time (`profile-one.json`) read the 36k prompt at **2,067 tok/s** with the cards at 125 W, the four-chat config
(`profile.json`) at 1,917. The **2,406** with `Q4E_READ_POWER=185` (the engine raises the cards' limit while it reads a long prompt;
opt-in, it needs sudo for `nvidia-smi`) is our own profile's, three slots at 768k in chunks of 4,096, which reads at 2,060 at 125 W.
Its first tokens match llama.cpp's to a median KL of 0.0010.
([q4e](#-q4e-one-chat-or-several), [docs/Q4E.md](docs/Q4E.md))<br>
² Inkling 2 Mini's own numbers: 99.3 tok/s writing with the DFlash 2 drafter on its 56-prompt set (`run.sh`'s default,
97.2 with DSpark) and 1,031 tok/s reading a 4k prompt. It also runs on one P100 at 49 tok/s, and 4-6 chats at once write
136-166 tok/s in all. ([docs/INKLING2.md](docs/INKLING2.md))<br>
³ On its own prompts at 125 W, not the shared tests above: writing code through its server, with the model's DFly drafter and the optional [learned guess](engine-hy41/README.md#a-better-guess-optional) (maths 63, a web page 61.5, a file edit 75, prose 44), and a 16,384-token prompt read at once
(761-789 when it has never seen the text). With the opt-in `HY41_READ_POWER=150` it reads the same prompt at 848. 480,473 tokens is the longest conversation tried: 24 of 24 codes hidden in it were found. ([Hy4.1 flash](#-hy41-flash-an-engine-of-its-own-test-build))<br>
⁴ `strata-split-2`'s build for Qwen4-35B-A3B at 125 W a card (7 Dec 2026, with the MTP update, one run); it writes 133 right
after the long read (q4e 213). With its own batching four fresh answers at once wrote 197 tok/s and four edits 227 (6 Dec).
Its first tokens match llama.cpp's to a median KL of 0.0013. `setup.sh --model qwen4_35b --engine split` sets it up
([docs/QWEN4-35B.md](docs/QWEN4-35B.md)).<br>
⁵ Measured by mdh-technics on two Quadro P5000 16 GB, 96 GB of RAM. The sm_61 build's expert rows and prompt GEMMs are f32
where the P100's are f16, so its sums and rounding are not bit-exact to the P100 build or to the f16 path (`FNX_P5000_PF=0
FNX_P5000_ROWS=0`; the dense prompt GEMMs stay f32 on sm_61). On four prompts run against the same engine with the f16
expert kernels forced on (`FNX_P5000_ROWS=0 FNX_P5000_PF=0`), two completions matched byte for byte and two differed only in
the reasoning's wording with the same final answer; the first 16 tokens matched on all 12 prompts of a wider set. The two
switches are separate: `FNX_P5000_PF` is the prompt path, `FNX_P5000_ROWS` the decode path. Details in
[docs/GUIDE.md](docs/GUIDE.md#two-quadro-p5000-16-gb).<br>
⁶ On its own prompts at 125 W, not the shared tests above: new code through its server, with the model's MTP head drafting and the host CPU at its full clock, on
the current upload (31 Dec, with the processors computing the experts the cards miss, `M5N_CPU`, which wants AVX-512; 153 the day before; every greedy reply the same; prose 136-149; a powersave governor costs more: [why](engine-m5n/README.md#host-cpu-clock)), and a
33,577-token prompt read layer by layer from a cold expert cache in FP16 with short sums (a 4,198-token one 1,160). `M5N_PF_HALF=0` reads in
FP32 (990 and 810). The edit: a Python file rewritten with docstrings, drafts from the conversation. ([Mistral 5 Nano](#-mistral-5-nano-an-engine-of-its-own))<br>
⁷ These builds read the prompt with f32 products where the P100 rounds f16 ones, so their answers are the P100's at rounding
level, not bit for bit ([docs/Q4E.md](docs/Q4E.md#two-tesla-m40-24-gb-sm_52)).<br>
⁸ A cold 12k prompt, the contributor's own measure on their four-slot 384k config ([docs/Q4E.md](docs/Q4E.md#tesla-p40-sm_61-24-gb-cards)).<br>
⁹ On its own prompts at 125 W, not the shared tests above: writing with Meta's DFlash 2 drafter, the average of 16 prompts that had no part in its tuning (code up to
146; 59 one token at a time, the same replies), since 30 Dec 2026 with kernels that learned from Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine)
(84 before), and a 3,635-token prompt read in chunks of 1024 (401 at 32.7k). With the opt-in
`MG_READ_POWER=185`, through the server: 4,043 tokens at 486, 30,543 at 455. The edit: a Python file rewritten with a function renamed and an argument added (162 before). The model is dense, so every token runs all 30B weights and reading is compute-bound. ([Muse Glimmer 1.5](#-muse-glimmer-15-an-engine-of-its-own))<br>
¹⁰ Measured on 23 Dec 2026 on another machine: two P100 16 GB at 175 W, an i9-10900X with AVX-512 VNNI, 147 GB of RAM. Its own prompts, greedy:
code, an essay and reasoning, 300 tokens each, with the model's own draft head (V4: 39-41 without) or drafter (V4.1: 34-36 without); a 16,384-token prompt read at once. The CPU
computes a third of a long prompt's experts. 64k is the longest context both were started with; the longest prompt read was 40,000 tokens. `-c 128k` to `-c 1m` are accepted but not yet run on the real models ([what they take](engine-ds4/README.md#a-longer-context)). V4.1's reading: a new text, nothing of it in VRAM or the page cache. ([DeepSeek V4 Flash](#-deepseek-v4-flash-and-v41-flash-test-build))

### 🌱 It started with Strata

Scream P100 began with **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and its contributors. Our two P100s ran Strata first, and our first engine here,
`strata-split-2`, is a P100 port of Strata's split engine, which is itself built from **[sFNX](https://github.com/johnfink8/sfnx)** by John Fink. That is where
both cards working on every layer at once comes from, and every engine here still works that way.

Later we wrote engines of our own, from scratch, for models that needed something different. Strata is still part of the project:
its server runs `strata-split-2` and `q4e`, its picture encoder reads their pictures (q4e's where the cards cannot), and most of our newer engines speak its line protocol.
**Thank you to Niko1221, John Fink and everyone who works on Strata and sFNX.** Without them there would be no Scream P100.

| Engine | Where it comes from | What it uses from Strata |
|---|---|---|
| **`strata-split-2`** (`engine/`) | **Strata's engine, ported to the P100 by us.** Strata's all-cards split engine (from sFNX) with our P100 kernels and changes. One source, two builds: Flash-Next's (`bash build.sh`) and Qwen4-35B-A3B's (`MODEL=q35 bash build.sh`). What is ours and what is Strata's, file by file: [docs/PROVENANCE.md](docs/PROVENANCE.md). | **The engine itself**, its server (v0.2.9), tools and picture encoder |
| **`q4e`** (`engine-q4e/`) | **Our own engine**, written from scratch for Qwen4-35B-A3B, for one conversation or several at once, with its own CUDA kernels and GGUF reader. Its writing kernels are since 30 Dec 2026 those of **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) (MIT), themselves made from q4e. Qwen4-35B-A3B's default engine since 8 Dec 2026. | **Its server** (v0.2.9), which gives q4e its API, tool calls and streaming; its line protocol, and its picture encoder where the cards cannot encode |
| **`ink2`** (`engine-inkling2/`) | **Our own engine**, written from scratch for Inkling 2's looped MoE: its own CUDA engine and kernels, GGUF reader, DSpark drafter path and server. It uses llama.cpp only as a library, for the tokenizer and the picture encoder (mtmd, on the CPU). | The idea of its split engine: both cards on every layer |
| **`m5n`** (`engine-m5n/`) | **Our own engine**, written from scratch for Mistral 5 Nano (NemoChonk-Nano-95B-A7B): every layer on both cards, the MXFP4 experts in page-locked RAM with a VRAM cache, its own kernels, prompt read in chunks, verify windows and the MTP head, served by its own OpenAI-compatible server. Its writing kernels learned from Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine). The model's math follows llama.cpp's `src/models/nemochonk.cpp`, written from its description. | Its line protocol, between our server and the engine |
| **`mg`** (`engine-mg/`) | **Our own engine**, written from scratch for Meta's Muse Glimmer 1.5, a dense 30B. Every layer runs on both cards, with f16 mat-vec kernels for windows of 1 to 8 tokens (since 30 Dec after ideas of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine)), Meta's DFlash 2 drafter on the cards, an f16 GEMM that grew out of q4e's and a FlashAttention-style kernel for reading, and a K/V ring on the sliding-window layers, so the full 1M context fits on the cards. It has its own OpenAI-compatible server that reads only what a turn adds. The model's math follows llama.cpp's `src/models/muse-glimmer.cpp`. | Its line protocol, and the speed graphs of its monitor page |
| **`ds4`** (`engine-ds4/`, test build) | **Our own engine**, written from scratch for DeepSeek V4 Flash and V4.1 Flash: every layer on both cards, half of every expert on each, the 89 GB of experts in page-locked RAM with a quarter of them cached in VRAM, FP16 kernels, the CPU as a third processor (AVX-512 VNNI), the model's own draft head, served by its own OpenAI-compatible server. The models' math follows llama.cpp's `src/models/deepseek4.cpp` and `deepseek41.cpp`. | Its line protocol, between our server and the engine |
| **`hy41`** (`engine-hy41/`, test build) | **Our own engine**, written from scratch for Tencent's Hy4.1 flash: every layer on both cards, half of every expert on each, the official INT4 experts in page-locked RAM with a quarter of them cached in VRAM, both processors computing the missing ones (AVX-512), the hybrid sparse attention, the Engram table on the SSD and the model's DFly drafter, served by its own OpenAI-compatible server. Its launches while writing are joined since 31 Dec 2026, after ideas of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine). The model's math is checked against a plain NumPy implementation. | Its line protocol, between our server and the engine |

**Which one?**

- **Qwen4-35B-A3B** is the fastest. All of its experts fit on the cards, it has the longest context, and it needs only 64 GB of RAM.
  It writes 250 tok/s, new code at 312 (with the kernels of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine)).
  It runs on **q4e**, our own engine, in two configs that `setup.sh` writes:
  - **one chat at a time** (`profile-one.json`): reads fastest, 2,067 tok/s on a 36k prompt at 125 W (2,406 with the opt-in `Q4E_READ_POWER=185` ¹);
  - **four chats at once** (`profile.json`): a chat app and a coding agent together, each with its own drafts, every answer
    the one it gets alone.
  - Both read pictures, a screenshot in 0.9 s. `strata-split-2`'s build for it is still here (`--engine split`).
  - q4e also builds for two Tesla M40, Tesla P40, Quadro P5000 or Quadro K6000 ([Other cards](#-other-cards-p40-p5000-m40)).
- **Flash-Next 125B** and **Edge0-145B** run on `strata-split-2`. Their experts stream from RAM over PCIe; Flash-Next also runs in 64 or 32 GB of RAM, and it reads pictures.
- **Inkling 2 Mini** runs on our own engine.
  - The whole model sits in VRAM.
  - It reads pictures.
  - A chat's next turn starts in under a second.
  - It runs on one card, or with several chats at once.
- **Muse Glimmer 1.5** runs on `mg`, our own engine.
  - Meta's dense 30B sits in VRAM, and the full **1M-token context** fits on the cards.
  - It writes 100 tok/s (code up to 146) and reads 433 (486 with the opt-in 185 W while reading).
  - A chat's next turn reads only what is new.
- **Mistral 5 Nano** (preview) runs on `m5n`, our own engine.
  - A 95B MoE: its experts wait in RAM, and a cache in VRAM holds the ones in use.
  - It writes code at 170 tok/s and reads a 33.6k prompt at 1,700 (990 in FP32, a switch), at 125 W.
  - What the cards miss in VRAM the processors compute, bit for bit as the cards would.
  - An agent's short next turn is answered at once: the first token comes 69 ms after 17 new tokens, 171 ms after 100.
  - Up to 1M of context, and it reads pictures (1.9 s for a big one).
- **DeepSeek V4 Flash** and **V4.1 Flash** (🧪 test builds) run on `ds4`, our own engine. Both need **128 GB of RAM** and a CPU with AVX-512 VNNI for the full speed; without it the cards compute everything.
  - V4 Flash, a 284B MoE, writes 50 tok/s and reads long prompts at 940-974. It does not read pictures.
  - V4.1 Flash, a 552B MoE in 1.8 bits a weight and the largest model here, writes 42 tok/s and reads long prompts at 1,125-1,294. It wants 244 GB of SSD, and no pictures either.
- 🆕 **Hy4.1 flash** (🧪 test build) runs on `hy41`, our newest engine: Tencent's official INT4 as it is, no second quantization.
  - A 220B model: a 155B MoE whose experts wait in RAM, and a 63.5B Engram table on the SSD.
  - It writes code at 48 tok/s, edits a file at 75 and reads long prompts at 745-789 (848 with the opt-in 150 W while reading), at 125 W.
  - Up to 512k of context, thinking, tools and pictures. **96 GB of RAM** and a CPU with AVX-512.

## 🚀 Quick start

You need Linux, two Tesla P100 16 GB and CUDA 12 ([requirements](#-requirements)). Each `/data/...` below is any folder.

⚡ **Qwen4-35B-A3B** on q4e needs 64 GB of RAM and about 40 GB free ([guide](docs/Q4E.md)):

```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100
bash engine-q4e/build.sh                         # q4e, our own engine for it, 6-10 minutes
bash setup.sh /data/qwen4-35b --model qwen4_35b  # Strata v0.2.9's server, the model (36 GB), tokenizer, two run configs
bash run.sh /data/qwen4-35b                      # four chats at once; OpenAI-compatible API on http://127.0.0.1:8080/v1 after ~2 min
bash run.sh /data/qwen4-35b --config /data/qwen4-35b/profile-one.json   # or one chat at a time, reads faster
```

On `strata-split-2` instead: `MODEL=q35 bash build.sh`, then `setup.sh ... --model qwen4_35b --engine split` ([its guide](docs/QWEN4-35B.md)).

🦑 **Inkling 2 Mini** runs on its own engine ([guide](docs/INKLING2.md)):

```bash
bash engine-inkling2/build.sh && bash engine-inkling2/setup.sh /data/inkling2
bash engine-inkling2/run.sh /data/inkling2 256k   # or 512k
```

🆕 🐧 **Hy4.1 flash** (test build) runs on its own engine and server; 96 GB of RAM, a CPU with AVX-512 or AVX2, 125 GB of disk. The two downloads are in its
[guide](engine-hy41/README.md#try-it), then:

```bash
cd engine-hy41 && bash build.sh && serve/run_server.sh --port 8080 -c 64k --model /data/hy41      # up to 512k
```

🌀 **Mistral 5 Nano** (preview) runs on its own engine and server ([guide](engine-m5n/README.md)); about 52 GB of free RAM:

```bash
bash engine-m5n/build.sh            # then m5n_tok as in the guide
bash engine-m5n/serve/run_server.sh --model /data/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --port 8080 -c 131072
```

🔆 **Muse Glimmer 1.5** runs on its own engine and server ([guide](engine-mg/README.md)); the model sits in VRAM, 18 GB of files:

```bash
bash engine-mg/build.sh
engine-mg/serve/run_server.sh --model /data/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --drafter /data/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --alias muse-glimmer-1.5 --port 8080 -c 262144      # up to 1048576
```

🐋 **DeepSeek V4 Flash** (test build) runs on its own engine and server; 128 GB of RAM, about 101 GB of disk ([V4.1 Flash](engine-ds4/README.md#deepseek-v41-flash): 244 GB). The steps, with the model's download and
its draft head, are in its [guide](engine-ds4/README.md#try-it).

🧠 **Qwen3.8-Flash-Next 125B** (IQ3_S) needs 96 GB of RAM and about 95 GB free. The other files and modes are under
[Models](#-models):

```bash
bash build.sh                    # the engine, about 20 minutes
bash setup.sh /data/flash-next   # Strata v0.2.9, the model (85 GB), tokenizer, MTP layer, pictures, run config
bash run.sh /data/flash-next     # OpenAI-compatible API on http://127.0.0.1:8080/v1 after about 5 minutes
```

Then measure your machine against ours, on a freshly started engine, once (the expert cache learns, so a second run is
faster):

```bash
python3 bench/bench.py --strata-dir /data/flash-next/strata-v0.2.9 --wait
```

- `setup.sh` can be run again after an interruption (downloads resume), and `--check` only reports what is still to do.
  Set `HF_TOKEN` if Hugging Face asks for one.
- ⚠️ **Never build while the engine is loaded.** It pins most of the RAM, and a build beside it once hung our server.
- **Updating:** stop the server, `git pull`, run `bash build.sh` again, and check the [guide](docs/GUIDE.md) for
  profile changes. `setup.sh` keeps an existing `profile.json`, and an older engine ignores new switches silently.

Building by hand, preparing the files and every option are in the [full guide](docs/GUIDE.md#install).

## 📊 Speed

The [engines table](#-engines-and-models-at-a-glance) has every model at a glance. This section has Flash-Next's and
Edge0's modes on `strata-split-2` in detail, then Inkling 2 Mini against llama.cpp; q4e's numbers are under
[q4e](#-q4e-one-chat-or-several), [Muse Glimmer 1.5's](#-muse-glimmer-15-an-engine-of-its-own) and
[Mistral 5 Nano's](#-mistral-5-nano-an-engine-of-its-own) in their own sections, the other cards' under [Other cards](#-other-cards-p40-p5000-m40).

> **Every number here is from one machine: two Tesla P100 16 GB, each on its own PCIe 3.0 x16 link (11.9 GB/s from
> RAM to each card), one card on each CPU** (see "Our machine" below). Most experts live in RAM and stream over these
> links, so with x8 slots or PCIe Gen2 expect clearly slower reading and somewhat slower writing
> ([Other machines](docs/GUIDE.md#other-machines)).

`bench/bench.py` on our server, tok/s, each a single run on a freshly loaded engine, exact routing (`FNX_ROUTE_PRIOR=0`),
built from this repository's 17 Nov sources (`e56c3f60`, before the 18 Nov switch):

| Model | Context | RAM (most used) | ✍️ Fresh writing | ✏️ Edits (Python / Markdown) | 📖 Cold read, 38,862 tokens |
|---|---:|---:|---:|---:|---:|
| **Flash-Next IQ3_S** (ISTA-DASLab GSQ-RCO) | 512k | 96 GB | **66.5** | **110.7 / 115.8** | **1,012** |
| Flash-Next IQ3_S, 64 GB mode ¹ | 256k | 64 GB (55.6 GiB) | 63.8 | 93.6 / 99.2 | 807 |
| Flash-Next UD-Q4_K_XL (Unsloth) ² | 512k | 96 GB | 52.3 | 60.2 / 63.6 | 963 |
| Flash-Next UD-Q4_K_XL, **30 Nov** settings ³ | 512k | 96 GB | 55.5 | **67.6 / 71.5** | 958 |
| Flash-Next UD-Q4_K_XL, **64 GB mode** ⁶ | 512k | 64 GB (55.5 GiB) | 37.6 | 38.9 / 42.8 | 429 |
| Flash-Next UD-Q4_K_XL, **Coder** experts ⁷ | 512k | 96 GB | 59.3 | 100.6 / 91.8 | 802 |
| Flash-Next UD-Q4_K_XL, **Coder** experts, **32 GB mode** ⁷ | 512k | 32 GB (22.5 GiB) | 50.1 | 73.6 / 63.4 | 987 |
| Edge0-145B NVFP4 | 512k | 96 GB | 55.0 | 96.6 / 98.9 | 691 |
| ⚠️ Fast UD-Q4_K_XL, **lossy** ⁴ | 512k | 96 GB | 73.9 | 125.1 / 126.4 | 1,007 |
| ⚠️ Fast UD-Q4_K_XL, lossy, **32 GB mode** ⁵ | 512k | 32 GB (22.5 GiB) | 67.1 | 118.5 / 120.2 | 754 |

¹ We have no 64 GB machine: this ran in a 58 GiB memory cgroup on our 96 GB server. In brackets for the low-RAM modes:
the most RAM the engine used in these tests (page-locked and its own memory, not the page cache, which Linux gives back).<br>
² With 18 Nov's switch and settings, our own test chain on 18-19 Nov (not `bench.py`), the same window as the fast
profile; its long read is 36,424 tokens on a freshly loaded engine with the lookup table in the page cache, as it
mostly is in use (a 29,700-token read in our production on the night of 18 Nov: 974 tok/s). `bench.py` on 16 Nov, before the switch:
50.9, 62.5 / 63.7 and 795, its read the first after a load with the page cache emptied, so it waits for the disk.<br>
³ With 30 Nov's settings (`FNX_CLOCK_K=3`, every expert on the cards dynamic, `FNX_QSA_STAGE=1`): our own test chain on
30 Nov at 185 W a card, interleaved with the settings before them (54.7, 61.5 / 64.6, 963), the means of two runs each; the
same first-token logits (KL 0). Writing after a 510k read 37.9 tok/s against 34.2. See
[Faster writing for UD-Q4_K_XL](docs/GUIDE.md#faster-writing-for-ud-q4_k_xl-30-nov).<br>
⁴ Our own test chain on 18-19 Nov, not `bench.py`, in the same window as the exact UD-Q4_K_XL row ².
Answers are worded differently from the exact profile, see [Fast UD-Q4_K_XL](docs/GUIDE.md#fast-ud-q4_k_xl).<br>
⁵ Our own test chain on 19 Nov in a 28 GiB memory cgroup on our 96 GB server (we have no 32 GB machine), the model files
on an SSD, with the low-RAM engine of 19 Nov's evening (the 64 GB mode's; its first build that afternoon: 68.2, 121.3 /
121.7, 770); the same profile with every expert pinned: 69.9, 125.4 / 123.8, 909. See
[32 GB of RAM](docs/GUIDE.md#32-gb-of-ram).<br>
⁶ The exact UD-Q4_K_XL on the low-RAM engine, our own test chain on 19 Nov in a 58 GiB memory cgroup on our 96 GB server,
the model files on our SAS array (about 0.5 GB/s for these reads): the same first-token logits as with 96 GB (KL 0).
The edits' first runs read their prompts from the disk; the second and third ran at 43.0-43.1 / 46.5-46.8. Each new
prompt of more than 144 tokens reads about 13.5 GB from the disk (6,000 characters: 23.6 s, with 96 GB 4.0 s), so the
SSD sets the reading speed. At 510k tokens it read at 368 and wrote at 23.5 tok/s. See
[UD-Q4_K_XL on 64 GB](docs/GUIDE.md#ud-q4_k_xl-on-64-gb).<br>
⁷ The Coder's experts (a different, smaller model than the full one, see [Coder](docs/GUIDE.md#coder)) with exact
routing (λ 0), our own test chain on 21 Nov, both in the same window. The 32 GB mode ran in a 28 GiB memory cgroup on
our 96 GB server, the model files on our SAS array: the same first-token logits as with 96 GB in 150 of 150 requests
(KL 0) and every answer the same to the character. It pins 19.6 GiB of RAM, at most 22.5 GiB with the engine's own
memory. Writing code with reasoning: 73.6 / 54.0 tok/s, edits through an `edit` tool 69.2 / 42.4. A new 6,000-character
prompt right after the long read took 8.9 s (96 GB: 3.1 s): it reads from the disk. See
[32 GB of RAM](docs/GUIDE.md#32-gb-of-ram).

### 🦑 Inkling 2 Mini (`ink2`) on the same two cards

Thinking Machines' Inkling 2 Mini on `ink2`, an engine of its own (`engine-inkling2/`),
**everything exact**, temperature 0, the same machine, the figures of its [guide](docs/INKLING2.md#speed) (writing: the build of 26 Nov at 185 W a card; edits 22 Nov; reading 4k 26 Nov, 14k / 40k 23 Nov). llama.cpp is `690b87d` with a layer split
across the same two cards, its greedy outputs match ours:

| | llama.cpp (same cards) | **ink2** |
|---|---:|---:|
| ✍️ Fresh writing, no drafts | 13.0 tok/s | **72.2 tok/s** |
| ✍️ Fresh writing, DSpark drafts + prompt lookup | not available | **97.2 tok/s** |
| ✍️ Fresh writing, DFlash 2 drafts + prompt lookup (`run.sh`'s default since 27 Nov) | not available | **99.3 tok/s** |
| ✏️ Code edits (a file repeated with a change / Koda's 26 edit tasks) | not measured | **100.7 / 97.4 tok/s** |
| 📖 Reading a 4k / 14k / 40k-token prompt | 143 / 119 / not measured | **1,031 / 917 / 798 tok/s** |
| 💬 A chat's next turn (a 16k-token chat, first byte) | not measured | **0.76 s** (~20 s without checkpoints) |
| Context | 32k measured | **256k or 512k** (needle found at 239k / 496k) |
| VRAM a card | 14.0-14.5 GB | 8.9 GB writing only, 15.2 GiB with the drafter at 256k or 512k |

Reading is 7.2-7.7x and writing 5.6x (7.6x with drafts) llama.cpp's speed on the same cards, because the whole model sits in VRAM
and both cards work on every layer at once. On the test set of our Flash-Next builds it writes fresh answers at 81.4 tok/s
(Flash-Next UD-Q4_K_XL: 55.5 exact, 73.9 with the lossy fast profile) and reads a 37.6k prompt at about 796 tok/s (958 / 1,007). One machine only:
[how it was measured, the quality checks and the traps](docs/INKLING2.md#speed).

<details>
<summary><b>Our machine</b></summary>

| | |
|---|---|
| Server | HPE ProLiant DL380 Gen10, 2 × Xeon Bronze 3106 (8 cores, 1.7 GHz) |
| RAM | 104 GB DDR4 (Linux sees 99 GiB); 96 GB when the Flash-Next numbers were measured |
| GPUs | 2 × Tesla P100-PCIE-16GB, each in a PCIe Gen3 x16 slot (11.9 GB/s), power limit 125 W (default 250 W; 185 W for the numbers that say so) |
| Software | Ubuntu 26.04, NVIDIA 580, CUDA 12.4, Strata v0.2.9's server |

</details>

Every number, including deep contexts, conversation reads and pictures, is in the [full guide](docs/GUIDE.md#our-numbers).

## 🧩 Models

[![Qwen3.8-Flash-Next 125B on two Tesla P100, on strata-split-2: 67 tok/s writing with IQ3_S, 111 to 116 on code edits, 1,012 reading a 39k prompt, 512k of context in 96 GB of RAM, modes for 64 and 32 GB; UD-Q4_K_XL at 56 and 958, Edge0-145B at 55 and 691, the lossy fast Q4 at 74](docs/flashnext-1225.jpg)](docs/GUIDE.md)

The rows of `strata-split-2` come first (the picture above), then the models that run on engines of their own.

| Model | RAM | Context | Answers | Set up with | Download | Notes |
|---|---|---|---|---|---:|---|
| [ISTA-DASLab GSQ-RCO **IQ3_S**](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 96 GB, or **64 GB** with `--ram 64` | 512k (256k with 64 GB) | exact | `setup.sh /data/flash-next` | 85 GB | The fastest. |
| [Unsloth **UD-Q4_K_XL**](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 96 GB | 512k | exact | `setup.sh /data/flash-next-q4 --model q4_k_xl` | 112 GB | The larger quantization. Fewer experts fit on the cards, so edits wait for PCIe, and 96 GB of RAM is tight. |
| **UD-Q4_K_XL, 64 GB** | **64 GB** + the model on an SSD (uses up to 55.5 GiB) | 512k | exact | `build.sh --32g`, then `setup.sh /data/flash-next-q4-64 --models /data/flash-next-q4/models --model q4_k_xl --ram 64` | none | The exact UD-Q4_K_XL on a 64 GB machine, on the low-RAM engine of the 32 GB mode: no expert pinned in RAM, the ones the cards do not hold come from a 50 GiB RAM tier and the model files. The same answers as with 96 GB, writing at about 70 % of its speed; each new prompt reads about 13.5 GB from the SSD, so the SSD sets the reading speed. [Details](docs/GUIDE.md#ud-q4_k_xl-on-64-gb). |
| [Edge0 **Edge0-145B NVFP4**](https://huggingface.co/Edge0/Edge0-145B-NVFP4) | 96 GB | 512k | exact | `setup.sh /data/edge0 --model edge0` | 87 GB ³ | Flash-Next with its experts in a latent space (Edge0 Community Model License). Weaker in languages other than English in our tests. |
| **Coder** expert mask | as its file | as its file | ⚠️ lossy | `setup.sh /data/flash-next-coder --models /data/flash-next/models --coder` | none | Flash-Next only: the experts ISTA-DASLab's Coder keeps. At λ 0.15, code edits ran 11 % (IQ3_S) to 43 % (UD-Q4_K_XL) faster, but it is worse outside code and ignored instructions in another language. |
| **Coder UD-Q4_K_XL, 32 GB** | **32 GB** + the model on an SSD (uses up to 22.5 GiB) | 512k | the Coder's, exact | `build.sh --32g`, then `setup.sh /data/flash-next-q4-coder-32 --models /data/flash-next-q4/models --model q4_k_xl --coder --ram 32` | none | The Coder mask on UD-Q4_K_XL without the fast profile's lossy switches, on the low-RAM engine: the Coder's answers of 96 GB bit for bit (KL 0). Pins 19.6 GiB, at most 22.5 GiB with the engine's own memory. Writing 50.1 tok/s, code edits 70-75, a 36k read 987; 45 of 45 functions, 26 of 26 edits, 16 of 16 English questions. As the Coder, worse outside code. [Details](docs/GUIDE.md#32-gb-of-ram). |
| ⚠️ **Fast UD-Q4_K_XL** | 96 GB | 512k | ⚠️ lossy | `setup.sh /data/flash-next-q4-fast --models /data/flash-next-q4/models --model q4_k_xl --fast` | none | The UD-Q4_K_XL file with the Coder mask, `FNX_ROUTE_PRIOR=1.0` and `FNX_ONEHOP=2`: 1.4x fresh writing, 2x code edits. **Answers are worded differently** from the exact profile; in our 87 code, edit and English tasks it did about as well (four loads: 0, 0, 2 and 0 failed tasks, the exact profile 1), but it may ignore instructions in other languages and is not repeatable at temperature 0. For code and English. [Details and warning](docs/GUIDE.md#fast-ud-q4_k_xl). |
| ⚠️ **Fast UD-Q4_K_XL, 32 GB** | **32 GB** + the model on an SSD (uses up to 22.5 GiB) | 512k | ⚠️ lossy | `build.sh --32g`, then `setup.sh /data/flash-next-q4-32 --models /data/flash-next-q4/models --model q4_k_xl --fast --ram 32` | none | The fast profile on a 32 GB machine, with an engine of its own (`build-32g/`; the other profiles' engine is not touched): no expert pinned in RAM, the ones the cards do not hold come from the model files through a 17 GiB RAM tier. About as fast as with 96 GB when writing, reads 17 % slower; 45 of 45 functions, 16 of 16 English questions. Pins 19.6 GiB. 1.4x the Coder profile's fresh writing on 32 GB, 1.7-1.9x its code edits. [Details](docs/GUIDE.md#32-gb-of-ram). |
| [Unsloth **Qwen4-35B-A3B UD-Q4_K_XL**](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | **64 GB** | 768k | KL 0.001 against llama.cpp | `bash engine-q4e/build.sh`, then `setup.sh /data/qwen4-35b --model qwen4_35b` | 36 GB | A different model (35B, 3B active, 256 experts) with Flash-Next's architecture, on q4e, our own engine. Every expert fits on the cards: 250 tok/s writing, 312 for new code, 357-360 on edits, 2,067 reading a 36k prompt (2,406 with the opt-in `Q4E_READ_POWER=185`), one chat at a time or four at once (274 in all). Also UD-Q3_K_XL, UD-Q5_K_XL and an abliterated UD-Q4_K_XL (`--quant`). UD-Q2_K_XL (IQ3_XXS experts) loads with 64k of context on 2x12 GB cards (not a `--quant` choice: `--native` at its shard; docs/Q4E.md). Pictures, with the encoder on the CPU. [Details](docs/Q4E.md); on `strata-split-2`: [docs/QWEN4-35B.md](docs/QWEN4-35B.md). |
| [Meta **Muse Glimmer 1.5 30B** Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | small: the model is in VRAM | **1M** | KL 0.0009-0.003 against llama.cpp | `bash engine-mg/build.sh`, then `engine-mg/serve/run_server.sh --model ... --drafter ... -c 262144` (up to 1048576) | 16 GB | A dense 30B (INT4 weights stored losslessly as Q4_K) on `mg`, our own engine: 100 tok/s writing with Meta's DFlash 2 drafter (59 without), 433 reading (486 with the opt-in 185 W while reading), the full 1M context on the cards. Its own server keeps the conversation and reads only what a turn adds; tool calls. Pictures with the model's mmproj, encoded on the CPU. [Guide](engine-mg/README.md). |
| [ggml-org **Mistral 5 Nano 95B** MXFP4](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) (preview) | ~52 GB free, 61 at 1M | up to 1M | KL 0.0003-0.0022 against llama.cpp | `bash engine-m5n/build.sh`, then `engine-m5n/serve/run_server.sh --model ... -c 131072` | 53 GB, 55 with pictures | A 95.2B MoE (6.7B active, 512 experts a layer) on `m5n`, our own engine: 170 tok/s writing code, 1,700 reading a 33.6k prompt in FP16, the default (990 in FP32, `M5N_PF_HALF=0`), a 465,811-token document in 6.3 min, and 102 tok/s writing after it. Tool calls, pictures. [Guide](engine-m5n/README.md). |
| 🧪 [Unsloth **DeepSeek V4 Flash** UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF) (test build) | **128 GB** | 64k tried, [up to 1M settable](engine-ds4/README.md#a-longer-context) | KL 0.016-0.020 against llama.cpp | [its guide](engine-ds4/README.md#try-it) | 97 GB, 101 with the draft head | A 284B MoE (43 layers of 256 experts) on `ds4`, our own engine: 50 tok/s writing with the model's draft head, 974 reading 16k tokens. Tools and thinking, no pictures, one conversation at a time. |
| 🧪 [ISTA DASLab **DeepSeek V4.1 Flash 1214** GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (test build) | **128 GB** | 64k tried, [up to 1M settable](engine-ds4/README.md#a-longer-context) | KL 0.005-0.014 against llama.cpp | [its guide](engine-ds4/README.md#deepseek-v41-flash) | 244 GB with the Engram table and the drafter | A 552B MoE (40 layers of 384 experts) and a 197B table of rows picked by the last tokens, read from the SSD, on `ds4`: 42 tok/s writing with DSpark, its drafter, 1,278 reading 16k tokens. Tools and thinking, no pictures, one conversation at a time. |
| 🆕 🧪 [Tencent **Hy4.1 flash** INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4) (test build) | **96 GB** | up to 512k | KL 0.008-0.014 against a NumPy reference | [its guide](engine-hy41/README.md#try-it) | 125 GB with the Engram table | A 220B model (a 155B MoE, 42 layers of 512 experts, and a 63.5B table of rows picked by the last tokens, read from the SSD) on `hy41`, our own engine: 48 tok/s writing code with its DFly drafter, 779 reading 16k tokens (848 with the opt-in 150 W). The official quantization, not a further one. Tools, thinking and pictures, one reply at a time. |
| [Xylolabs **Inkling 2 Mini** NVFP4](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) | small: the model is in VRAM | 256k / 512k | exact | `bash engine-inkling2/build.sh`, then `engine-inkling2/setup.sh /data/inkling2` | 20 GB | A 26.4B looped MoE on `ink2`, our own engine: 99.3 tok/s writing with the DFlash 2 drafter, 1,031 reading a 4k prompt. Also on one P100 (49 tok/s) or with several chats at once. Pictures. [Guide](docs/INKLING2.md). |

³ 28.8 GB of it is the IQ3_S's second shard: point `--models` at the IQ3_S folder to share it.

On `strata-split-2`, one data folder holds one profile, so give each model its own folder (`--models` shares the downloads). Files whose
expert types have no P100 kernels here (Q6_K, Q3_K, Q2_K, ...) run slower than Strata itself, or not at all. On other
cards, use [Strata](https://github.com/Niko1221/Strata).

## 👥 q4e: one chat or several

[![Qwen4-35B-A3B on two Tesla P100, on q4e with the writing kernels of Junk GPU Lab's 404 Engine: 250 tok/s writing (llama.cpp 42 on the same cards), 312 for new code, 357 and 360 on code edits, 274 in all for four chats at once, 2,067 reading a 36k prompt at 125 W a card (2,406 with the opt-in 185 W while reading), 768k of context in 64 GB of RAM](docs/q4e-1230.jpg)](docs/Q4E.md#the-writing-kernels-of-404-engine-30-dec-2026)

> 🙏 **Thank you, Junk GPU Lab.** Since 30 December q4e writes with the kernels of their **[404 Engine](https://github.com/junkgpulab/404-engine)** ([paper](https://zenodo.org/records/25764960)),
> a changed copy of q4e on which one chat wrote code twice as fast as on the q4e it came from. Here those kernels run with everything q4e does: 768k of context,
> several chats at once, pictures and parked conversations ([what they do, what is whose, all numbers](docs/Q4E.md#the-writing-kernels-of-404-engine-30-dec-2026)).

> ⚠️ **Measured on one machine only** (two Tesla P100 16 GB). Reports are welcome.

`q4e` (`engine-q4e/`) is our own engine for Qwen4-35B-A3B, written from scratch, and since 8 Dec 2026 the one `setup.sh`
sets up for it. Strata's server runs it, so the API is the same. `setup.sh` writes two configs:

- **`profile-one.json`, one chat at a time:** no extra slots; their memory goes to the read, which takes a prompt in chunks of
  4,096 tokens instead of 2,048 and reads 8 % faster.
- **`profile.json`, four chats at once** (a chat app and a coding agent together, a few users, a few agents): up to four write
  together on the two cards, each with its own drafts, and every answer is bit for bit the one that conversation gets alone.

Through Strata's server with the 768k configs, 125 W a card, tok/s. q4e's writing: 30 Dec 2026; its 36k read: 23 Dec; its reads at 137k and
more: 8 Dec. q4e before: 8-23 Dec. `strata-split-2`: 5-7 Dec ([docs/Q4E.md](docs/Q4E.md#the-writing-kernels-of-404-engine-30-dec-2026)):

| | **q4e, one chat** | **q4e, four-chat config** | q4e before 30 Dec | `strata-split-2` |
|---|---:|---:|---:|---:|
| One chat: fresh writing | **250** | **251** | 153 | 151.5 |
| One chat: new code | **312** | | 175 | |
| One chat: code edits (Py / Md) | **356 / 360** | **357 / 360** | 300 / 312 | 272 / 281 |
| One chat: a 36k read | **2,067** | 1,917 | the same | 1,718 |
| One chat: writing right after it (38.8k) | **213** | **209** | 128 | 133.0 |
| One chat at 122k / 249k: writing | **201-220 / 198-211** | | 116 (137k) | 123.6 (137k) |
| One chat at 137k / 529k / 748k: reading | **1,822 / 1,415 / 1,198** | 1,702 / 1,261 / 1,023 | the same | 1,632 / 1,200 / 956 |
| 2 / 4 chats at once: fresh | | **243 / 274** | 170 / 220 | 168 / 197 (`--batch 4`) |
| 2 / 4 chats at once: code edits | | **326 / 333** | 249 / 285 | 244 / 227 (`--batch 4`) |
| The same answers as alone | | all | all | fresh none of 6, edits 4 of 6 |

**Since 31 Dec** a prompt that differs from the last one only near its end is no longer read again whole, and the instructions that several
conversations share are read once: an assistant's next step at 41,000-43,000 tokens begins after **0.31-0.34 s** instead of 17-18, a new
conversation behind 22,500 tokens of instructions after **0.19 s** instead of 9-10 ([docs/Q4E.md](docs/Q4E.md#a-prompt-that-goes-back-31-dec-2026)).

**Since 30 Dec** agents that take turns wait less, too: a conversation that goes on is parked in 3-5 ms and one of 41k tokens is back in 67 (143 before). Three agents
with conversations of 55-76k tokens, ~1,000 new tokens read and 600 written a step: **3.9 s a step** instead of 6.9
([docs/Q4E.md](docs/Q4E.md#shared-pieces-30-dec-2026)).

**Since 23 Dec** the read's products go through a faster kernel: at 125 W a card the 36k read runs at **2,067 tok/s** with one chat, 1,917 with
the four-chat config (17 Dec: 1,857 and 1,761), and at **2,060** in our own profile, three slots at 768k
(1,904 before), 2,406 with the opt-in `Q4E_READ_POWER=185` (2,252 before); 137k tokens take 67 s at 125 W ([docs/Q4E.md](docs/Q4E.md#a-faster-product-for-reading-23-dec-2026)).

**Since 22 Dec** the reader takes less memory: with `Q4E_PF_CHUNK=4096` beside three slots the 36k read went from 1,787 to **1,884 tok/s** at 125 W
([docs/Q4E.md](docs/Q4E.md#sampled-replies-and-a-smaller-reader-22-dec-2026)).

**Since 16-17 Dec** the read's sparse attention has a faster kernel in both configs (`Q4E_PF_QSA2=1`), and
`Q4E_READ_POWER=185` (opt-in) raises the cards' power limit while a long prompt is read. On 17 Dec the 36k read ran at
1,857 / 1,761 tok/s (one chat / four-chat config) with the cards at 125 W, and at **2,239 / 2,076** with 185 W while reading;
every answer the same bit for bit ([docs/Q4E.md](docs/Q4E.md#a-higher-power-limit-while-reading-16-dec-2026)).

- **One window for every conversation.** Each step on the cards holds up to 16 rows: each conversation's next token and its
  drafts. The parts of the model that do not depend on the conversation take all the rows at once; the attention, the GDN
  recurrence and the sparse attention's indexer find each row's conversation in a small table and do for it exactly what a
  window of that conversation alone does. A window of four conversations costs what one conversation's window of as many
  rows costs.
- **Each conversation drafts for itself:** the model's MTP layer runs over every row right after the window, and prompt
  lookup reads each conversation's own text. A planner prices every draft against what a row more costs and keeps the
  drafts that pay (with four fresh answers it drops the MTP layer: rows cost more than its drafts bring). Since 10 Dec 2026
  sampled conversations (temperature above 0: chat apps, agents) draft too, each draft standing while the request's own pick
  is that draft, so a seeded reply is the same with drafts or without.
- **Long conversations side by side (10 Dec 2026):** the extra slots can differ in size (`Q4E_SLOT_CTX=32768,8192` in the
  four-chat config), a conversation that moves goes to the smallest slot with room to grow, a prompt for an extra slot is
  read in slot 0's fast chunks while slot 0's own conversation waits parked for a moment, and a conversation that fills its
  slot goes on in slot 0 (or the two change places) instead of its reply ending there.
- **Conversations come back fast:** each one is parked in host memory before its slot is reused, and every prompt as read, so
  a chat's next turn or a prompt sent again reads only what is new (a 1,443-token prompt sent again: 33 ms).
- **Every speedup keeps the bits.** The 7-8 Dec ones (the read's mixers split between the cards, empty expert groups
  skipped, QSA's scores with the next keys in flight, its selection from a bitmap, the router's weights read as the BF16 they
  are, wider blocks for the windows' dense products, the attention's next tile in flight, ...) give the same tokens and logits
  as without them, and are on by default; [docs/Q4E.md](docs/Q4E.md#settings) lists them.
- **Two-socket boards:** `run.sh` starts the server under `numactl --interleave=all` when the machine has more than one NUMA
  node ([why](docs/Q4E.md#two-socket-boards)).
- **Pictures:** since 31 Dec the two cards encode them: a 640 × 480 picture in 0.21 s, a screenshot of 1280 × 800 in 0.9 (5.1 and 24 s on our
  CPUs). They take no VRAM from the context, and a picture does not wait for another chat's reply ([details](docs/Q4E.md#pictures)).
- **Limits:** in the four-chat config one conversation can be 768k long, the others 32,768, 8,192 and 8,192 tokens on 16 GB
  cards (two conversations longer than 32k take turns; a short prompt that comes while a longer one is writing can be read
  by the windows, which can change its first tokens a little). The kernels of 30 Dec are for one conversation on two P100 with UD-Q4_K_XL:
  several at once use them in part, and `setup.sh` leaves other cards and weights as they were.

```bash
bash engine-q4e/build.sh
bash setup.sh /data/qwen4-35b --model qwen4_35b
bash run.sh /data/qwen4-35b                                             # four chats at once
bash run.sh /data/qwen4-35b --config /data/qwen4-35b/profile-one.json   # one chat at a time
```

It also builds for two Tesla M40, Tesla P40, Quadro P5000 or Quadro K6000: [Other cards](#-other-cards-p40-p5000-m40).

Everything about it: [docs/Q4E.md](docs/Q4E.md).

## 🧪 Other cards: P40, P5000, M40

We build and measure on the Tesla P100 (sm_60). These builds run the same engines on other cards. Each is a build of its own
(`ARCH=...` or a flag), measured on one machine, ours or a contributor's:

| Cards | Engine · model | ✍️ Writing | ✏️ Edits | 📖 Reading | Measured by |
|---|---|---:|---:|---:|---|
| 2× **Tesla M40 24 GB** (sm_52) | `q4e` · Qwen4-35B-A3B UD-Q4_K_XL, 512k | 89.7 | 173 / 178 | 787 | us, 17 Dec |
| 2× Tesla M40 24 GB | `strata-split-2` (branch `m40-2x`) · Flash-Next IQ3_XXS, 256k | 45.7 | 62.9 / 66.7 | 420 | us, 20 Nov |
| 2× **Tesla P40 24 GB** (sm_61) | `q4e` (the Titan Xp build) · Qwen4-35B-A3B UD-Q4_K_XL, 384k | 117.9 | | 1,076 (12k) | spamferkel |
| 2× **Tesla P40 24 GB** (sm_61) | `strata-split-2 --p5000` · Qwen4-35B-A3B UD-Q4_K_XL, 131k, **ECC off** (with it 81.5, 102.7 / 105.7 and 1,399) | 93.4 | 107.3 / 109.8 | 1,459 (39k) | spamferkel, 25 Dec |
| 2× **Titan Xp 12 GB** (sm_61) | `q4e` · Qwen4-35B-A3B Q4_K_M (ggml-org), 64k, with 404 Engine's kernels ([how](docs/Q4E.md#titan-xp-sm_61-12-gb-cards)) | 153.0 | | 679 (17.7k) | dexmac221, 30 Dec |
| 2× **Titan Xp 12 GB** (sm_61) | `m5n` · Mistral 5 Nano MXFP4, 64k, read in FP32 ([how](engine-m5n/README.md#other-cards)) | 87.5 | 139 | 1,137 (14k) | dexmac221, 31 Dec (the reading before) |
| 2× **Tesla P40 24 GB** (sm_61) | `m5n` · Mistral 5 Nano MXFP4, 128k, read in FP32 ([how](engine-m5n/README.md#other-cards)) | 76.1 | | 1,200 (14k) | spamferkel, 31 Dec |
| 2× **Quadro P5000 16 GB** (sm_61) | `q4e --p5000` · Qwen4-35B-A3B UD-Q4_K_XL, 768k | 81 | | 696 | mdh-technics |
| 2× **Quadro K6000 12 GB** (sm_35, Kepler) | `q4e`, `ARCH=sm_35` with CUDA 11.8 · Qwen4-35B-A3B UD-Q3_K_XL, 40k | 55.8 | 76.2 / 78.9 | 134.6 | technomonkey58 |
| 2× Quadro P5000 16 GB | `strata-split-2 --p5000` · Flash-Next IQ3_S, 512k | 46.9 | 58.9 / 60.9 | 487 | mdh-technics |
| 2× Quadro P5000 16 GB | `ink2 --p5000` · Inkling 2 Mini | 53.9 | 81.7 | 490 (53k) | mdh-technics |
| **RTX 4070 12 GB + RTX 3060 12 GB** (sm_86) | `ds4` · DeepSeek V4.1 Flash IQ1_M, 64k, a CPU without AVX-512 ([how](engine-ds4/README.md#other-machines)) | 28.1 | | 423 (3.8k) | dexmac221 |
| 2× Quadro P5000 16 GB | `engine-mg --p5000` · Muse Glimmer 1.5 30B Q4_K | 23-26 | | 112-130 (3.6k) | mdh-technics |
| 2× Quadro P5000 16 GB | `engine-m5n --p5000` · Mistral 5 Nano MXFP4, 8k | 57.2 | | 588 (4.2k) | mdh-technics |
| RTX 4070 12 GB + RTX 3060 12 GB | `hy41` · Hy4.1 flash INT4, 16k, a CPU with AVX2 only ([how](engine-hy41/README.md#another-machine)) | 31.8 | | 517 (3.7k) | dexmac221 |

None of the Tesla, Titan and Quadro builds gives the P100's bits: Kepler and Maxwell have no f16 arithmetic and the Pascal GP104 / GP102 cards run it at
1/64 of f32, so these builds compute the prompt's products (and the P5000's expert rows) in f32 where the P100 rounds f16
ones. Their answers are the P100's at rounding level. CUDA 12.x is required for all of them (13 dropped Maxwell and Pascal),
except the K6000's: CUDA 12 dropped Kepler, so it builds with 11.8. The RTX pair runs the P100's own FP16 code, built with CUDA 12.9; on 400 tokens
of prose its logits are at a mean KL of 0.004 from llama.cpp's.

### Two Tesla M40 24 GB

> ⚠️ **Measured on one machine only**, our second server, which is sold: we cannot test fixes on it any more.

- **`q4e`** (`ARCH=sm_52 bash engine-q4e/build.sh`): Qwen4-35B-A3B UD-Q4_K_XL at 512k with three conversations at once in
  30 GB of RAM, 17 Dec 2026: **89.7 tok/s** fresh writing, **173 / 178** edits, **787 tok/s** reading a 36.4k prompt. The
  config we ran is `profile/qwen4-35b-q4e-m40-512k.template.json`
  ([docs/Q4E.md](docs/Q4E.md#two-tesla-m40-24-gb-sm_52)).
- **The split engine** on branch [`m40-2x`](https://github.com/Megla123/Scream-P100/tree/m40-2x)
  ([docs/M40.md](https://github.com/Megla123/Scream-P100/blob/m40-2x/docs/M40.md)), with f32 expert kernels of its own, on
  **32 GB of RAM**: ISTA-DASLab's GSQ-RCO IQ3_XXS, 256k context, pictures. At 220 W and 1114 MHz: **45.7 tok/s** fresh
  writing, **62.9 / 66.7** edits (Python / Markdown), **420 tok/s** reading a 38,862-token prompt. Strata's layer-split
  engine did 35.2 tok/s writing and 275 tok/s reading on the same machine. Build with `bash build.sh --m40`, set up with
  `setup.sh DATA --model iq3_xxs`.

### Two Tesla P40 24 GB

`ARCH=sm_61 bash engine-q4e/build.sh`, the Titan Xp build, runs q4e on two **Tesla P40 24 GB**: GP102, the Titan Xp's die
with twice the memory. spamferkel's profile keeps every expert at full size, 384k of context with four conversations in
~50 GiB of RAM: **117.9 tok/s** one chat, **151.3** with four at once, a cold 12k prompt read at 1,076
(`profile/qwen4-35b-q4e-p40-384k.template.json`, [docs/Q4E.md](docs/Q4E.md#tesla-p40-sm_61-24-gb-cards)). They also ran
`strata-split-2`'s `--p5000` build on two P40s, where its f32 expert rows took Flash-Next IQ3_S from 19 to 41 tok/s
([#57](https://github.com/Megla123/Scream-P100/pull/57)).

### Two Quadro P5000 16 GB

> ⚠️ **A contributor's runs**: measured by mdh-technics on two Quadro P5000 16 GB (Pascal GP104, sm_61), 96 GB of RAM.
> mdh-technics keeps the P5000s for compatibility testing.

The same `strata-split-2` sources also build for two **Quadro P5000 16 GB**: the P100's 16 GB and its integer dot products
(DP4A is native on sm_61), but 20 SMs in place of 56, 288 GB/s in place of 732, and **FP16 arithmetic at 1/64 of FP32**.
`--p5000` selects sm_61 into `build-p5000/`; `setup.sh --p5000` writes the IQ3_S profile with `--lookup 3` and
`FNX_READ_WINDOWS=32`, since on these cards a verify window over four rows costs more per token than it pays. The prompt
path's experts and decode's expert rows have f32 kernels of their own (`engine/src/p5000_pf_gemm.cuh`,
`engine/src/p5000_rows.cuh`; separate switches `FNX_P5000_PF` and `FNX_P5000_ROWS`) that handle IQ2_XXS, IQ2_S, IQ3_XXS,
IQ3_S, IQ4_NL, IQ4_XS, Q4_0, Q2_0, Q4_K, Q5_K and Q6_KH half blocks, with other types staying on the P100's f16 kernels
(`FNX_P5000_LOG=1` names each fallback once); the P100's sm_60 kernels and their bits are untouched.

```bash
CUDA=/path/to/cuda-12.4 bash build.sh --p5000
bash setup.sh DATA --p5000 --gpu 0,1
bash run.sh DATA
```

On mdh-technics's P5000 server (180 W a card, 1733 MHz, the desktop using ~0.4 GiB of card 1): **46.9 tok/s** fresh
writing, **58.9 / 60.9** on the Python / Markdown edits, **487 tok/s** reading 38,862 tokens and **44.4** writing after
it, all at exact routing (`FNX_ROUTE_PRIOR=0`). Against the same engine with the f16 expert kernels forced on
(`FNX_P5000_ROWS=0 FNX_P5000_PF=0`) the same prompts: two of four completions matched byte for byte, and the other two
differed only in the reasoning's wording with the same final answer (the first 16 tokens matched on all 12 prompts of a
wider set); the f32 paths are not bit-exact to that f16 path (the dense prompt GEMMs stay f32 on sm_61 either way). The
cards' 288 GB/s and 20 SMs put
the long read at about 2.1x the P100's time, and edits and fresh writing at about 1.9x and 1.4x. CUDA 12.x is required
(13 dropped sm_61), and the build does not mix with P100 (sm_60) or M40 (sm_52). Full measurements, switches and load
times: [docs/GUIDE.md](docs/GUIDE.md#two-quadro-p5000-16-gb).

The **q4e** engine also builds for the same two cards (`bash engine-q4e/build.sh --p5000`): 81 tok/s fresh and 696 tok/s
reading 38,862 tokens, with its f32 prompt path at the P100's answers at rounding level
([docs/Q4E.md](docs/Q4E.md#two-quadro-p5000-16-gb)).

Inkling 2 Mini's engine builds for them too (`bash engine-inkling2/build.sh --p5000`): the whole model in VRAM, 53.9 tok/s
writing and 490 reading a 53k prompt on two cards ([docs/INKLING2-P5000.md](docs/INKLING2-P5000.md)).

Muse Glimmer 1.5's and Mistral 5 Nano's engines also have P5000 builds: `bash engine-mg/build.sh --p5000`
(`build-p5000/mg`, f32 decode tiles, f32 prompt GEMM `k_gemm32`, f32 reading attention; `MG_PF_F16=1` / `MG_FA=1` /
`MG_DOT=2` select the P100's f16 kernels for comparison) and `bash engine-m5n/build.sh --p5000` (`build-p5000/m5n`; its
kernels are f32 throughout, so only the target changes). mdh-technics ran both with the full model on two P5000s on 22 Dec 2026:
the two rows in the table above ([engine-mg/README.md](engine-mg/README.md#quadro-p5000-16-gb-sm_61),
[engine-m5n/README.md](engine-m5n/README.md#quadro-p5000-16-gb-sm_61)). `engine-ds4` and `engine-hy41` build with `--p5000` too
([docs/GUIDE.md](docs/GUIDE.md#two-quadro-p5000-16-gb)).

### Two Quadro K6000 12 GB (Kepler)

> ⚠️ **A contributor's runs**: measured by technomonkey58 on two Quadro K6000 12 GB (Kepler GK110, sm_35), 128 GB of RAM.
> We have no Kepler card: we check that the build compiles, not how it runs.

CUDA 12 does not build for Kepler, so `ARCH=sm_35` builds q4e with CUDA 11.8 and g++ up to 11 (`toolchain.sh` takes 11.8 only
for this build), on the R470 driver. It is the Titan Xp / M40 build (the prompt's products in f32) with f32 stand-ins for the
half2 operations Kepler lacks. The model is UD-Q3_K_XL, and on 12 GB cards four profile values change: `--max-context 40960`,
`Q4E_GRAPH_T=1`, `Q4E_PF_CHUNK=1024` and `Q4E_FOLD=0`.

```bash
CUDA=/usr/local/cuda-11.8 ARCH=sm_35 bash engine-q4e/build.sh
bash setup.sh DATA --model qwen4_35b --quant q3_k_xl --no-pictures
```

**55.8 tok/s** fresh writing, **76.2 / 78.9** on the edits and **134.6 tok/s** reading a 38,844-token prompt, with ~10.5 GB of
the 30.9 GB model in RAM. llama.cpp wrote 15.6 tok/s on the same cards. The setup, driver notes and all numbers are in
[docs/KEPLER.md](docs/KEPLER.md) ([#75](https://github.com/Megla123/Scream-P100/pull/75)).

## 🦑 Inkling 2 Mini: an engine of its own

[![Inkling 2 Mini on two Tesla P100, on ink2: 99 tok/s writing with DFlash 2 (llama.cpp 13 on the same cards), about 100 on code edits, 1,031 reading a 4k prompt, a chat's next turn in 0.76 s; one P100 49, four chats at once 136 in all, six 164](docs/inkling2-1225.jpg)](docs/INKLING2.md#speed)

> ⚠️ **Measured on one machine only** (on `main` since 29 Nov 2026, before that on branch `inkling2`)
> ([docs/INKLING2.md](docs/INKLING2.md)). Written on 21-22 Nov 2026; mdh-technics has run it on two Quadro P5000. Reports
> are welcome.

Thinking Machines' **Inkling 2 Mini** (26.4B looped MoE: layers 6-17 run three times, 128 experts, NVFP4) on the same two
P100 16 GB with an **engine of its own**, `ink2` (`engine-inkling2/`): both cards on every layer at once, and here the whole
model fits in VRAM (8.9 GB a card), so nothing streams over PCIe. Xylolabs's NVFP4-Q8_0 GGUF with Unsloth's DSpark drafter
(the model's MTP). On our machine, everything exact: **72.2 tok/s** writing without drafts, **97.2** with DSpark's drafts (26 Nov) and **99.3** with
the DFlash 2 drafter, `run.sh`'s default since 27 Nov,
**~100 tok/s** on Koda's edit tasks, **~1,030 tok/s** reading a 4k prompt (917 at 14k, 796 at 37.6k, at either context). Two
context options: **256k** (the KV cache in f16; a needle found at 239k) or **512k** (the long part of the KV cache in int8,
the first 32k tokens bit for bit as 256k, the same speed; a needle found at 496k). llama.cpp did 13.0 tok/s writing and 143
reading on the same cards; its greedy outputs match ours. On the test set of our Flash-Next builds it writes fresh answers
at 81.4 tok/s (Flash-Next UD-Q4_K_XL: 55.5 exact, 73.9 with the lossy fast profile) and reads a 37.6k prompt at 796 (958 / 1,007). Tool calls and
**pictures** work (the vision projector runs on the CPU, ~20 s a picture); greedy only for now. **A conversation keeps its
place:** checkpoints and parked conversations in RAM, so a chat's next turn, a shortened history or a conversation that
another one pushed off the cards reads only what is new (a 38k conversation back from RAM in 0.8 s instead of 51.5), and
such a short read costs less since 23 Nov (64 / 128 / 256 new tokens in 251 / 336 / 484 ms instead of 322 / 409 / 562).

**One P100** (23 Nov, `ink2_1c`, `INK2_CARDS=1 bash engine-inkling2/run.sh DATA`; **since 26 Nov 49.4 tok/s fresh writing and
78.9 on the edit with the same bits**, [details](docs/INKLING2.md#one-p100-27--faster-writing-the-same-bits-26-nov-evening)): the same engine on one card. The most used
experts (by a plan from routing traces) fill the VRAM left after everything else, the others wait in RAM, and an on-card
LRU cache that the card fills itself after each layer's routing holds the RAM experts in use; the reading path copies them
in groups while it computes. Exact: **40.2 tok/s** fresh writing, 41.1 on an edit, 378 reading a 34.7k prompt, 45 of 45
functions like two cards, within **8 GB of RAM** (6.9 GiB used). `INK2_LOSSY=1` requantizes the last 4 layers' Q8 experts
to NVFP4: **48.0 tok/s** within **6 GB** (5.3 GiB used), 43 of 45 functions. No drafter on one card (it did not pay).
[Details](docs/INKLING2.md#one-p100-ink2_1c-23-nov).

**Quadro P5000 16 GB** (mdh-technics's runs: 6 Dec one card, 9 Dec two, `bash engine-inkling2/build.sh --p5000`, then
`bash engine-inkling2/run.sh DATA`): the same engine on a Pascal card with the same 16 GB but 288 GB/s and 20 SMs instead of
732 GB/s and 56, and no fast f16 (sm_61). One card (`INK2_CARDS=1`): exact **30.6 tok/s** fresh writing, 38.2 on the edit,
**246 tok/s** reading a 53.2k prompt, 22.6 writing after it, with 8.8 GiB of experts in VRAM and 5.9 GiB in RAM;
`INK2_LOSSY=1` makes that 34.0 / 45.1 / 253 / 24.9 within 4.0 GiB of RAM experts. Two cards (default): the whole model in
VRAM, 7.36 GiB of experts a card, **53.9 / 81.7 / 490 / 43.0** at the same context. [Details](docs/INKLING2-P5000.md).

**Several chats at once** (24 Nov, two test builds, `INK2_MULTI=tpb|pp bash engine-inkling2/run.sh DATA`): agents no longer
wait for each other's answers. Each conversation gets a slot of its own on the cards (its KV cache and states), and its
output is the same alone and beside the others, token for token and logit for logit.

- **`ink2_tpb`** keeps production's layout (both cards on every layer) and batches the writing of up to 4 conversations
  through one pass over the experts: **121 / 134 / 136 tok/s** in all with 2 / 3 / 4 agents instead of ~85 one after
  another, while a single chat stays bit for bit `ink2_v1` (86 tok/s).
- **`ink2_pp`** is a pipeline: half of the layers on each card, so the two cards work on different conversations at once:
  **148 tok/s** with 4, **162-166** with 6.

No pictures or parked conversations in these builds yet. [Details](docs/INKLING2.md#several-conversations-at-once-ink2_tpb-ink2_pp-24-nov).

```bash
git clone https://github.com/Megla123/Scream-P100.git && cd Scream-P100
bash engine-inkling2/build.sh && bash engine-inkling2/setup.sh /data/inkling2
bash engine-inkling2/run.sh /data/inkling2 256k   # or 512k
```

## 🔆 Muse Glimmer 1.5: an engine of its own

[![Muse Glimmer 1.5 on two Tesla P100, on mg, whose writing learned from Junk GPU Lab's 404 Engine: 100 tok/s writing on average (59 without drafts, code up to 146), 196 on a file edit, 433 reading at 125 W a card (486 with the opt-in 185 W while reading), 1M of context on the cards](docs/glimmer-1230.jpg)](engine-mg/README.md)

> ⚠️ **Measured on one machine only.** Written on 20 Dec 2026, two days after the model came out. Reports are welcome.

Meta's **Muse Glimmer 1.5** runs on `mg` (`engine-mg/`), an engine we wrote from scratch for two P100.

- **The model:** a dense 30B with 52 layers. 39 of them use a 2048-token sliding window and 13 are global. It has a sigmoid
  attention gate and a 1M context. Its INT4 weights are stored losslessly as Q4_K.
- **The layout:** every layer runs on both cards. Each card holds one GQA group, half of the FFN and half of the vocabulary, and
  the partials meet card to card. The whole model sits in VRAM (7.2 GiB a card).
- **The context:** the 39 window layers keep a ring of rows, and only the 13 global layers keep every position. The full
  **1,048,576-token context** therefore fits on the cards (15.7 GB a card with the drafter, f16 K/V).
- **Writing:** at 125 W (the cards' own limit here) it writes **100 tok/s** on average over 16 prompts, code up to 146, and 196 on a file edit. Meta's DFlash 2
  drafter runs on the cards too, and the model checks up to 7 drafts in one window. A reply has the same tokens with drafts and without
  them (59 tok/s). The number of drafts follows the reply, and where the model rejects most of them they pause.
- **Thanks to Junk GPU Lab** 🙏: since 30 Dec 2026 the writing kernels follow ideas of their [404 Engine](https://github.com/junkgpulab/404-engine)
  ([paper](https://zenodo.org/records/25764960)), written anew for this model. The same 16 prompts went from 84 to 100 tok/s
  ([how](engine-mg/README.md#writing-after-404-engines-ideas-30-dec-2026)).
- **Reading:** a 3,635-token prompt at **433 tok/s**, a 32.7k one at 401. With the opt-in `MG_READ_POWER=185:1024`, which raises the
  limit to 185 W only while it reads, the server reads 4,043 tokens at **486**, 30,543 at 455 and a 98k document at 405.
- **Why reading stops there:** a dense 30B costs ~25 GFLOP a card a token. Even at 100 % of the P100's f16 peak, reading would stop at
  about 740 tok/s.
- **Accuracy:** its output matches llama.cpp to a KL of 0.0009-0.003, and reading in chunks writes the same tokens as reading
  one token at a time.
- **Serving:** its OpenAI-compatible server (`engine-mg/serve/`) keeps the conversation, so a chat's next turn reads only what
  is new, also after a long reasoned answer: 0.3-1.3 s on a 16.9k-token chat instead of 43 s. Other chats wait in RAM and come back in
  0.03 s.
- **Tools:** tool calls (Glimmer's `atem` format) come back typed by the tool's schema.
- **Pictures:** with the model's mmproj, by Neon-Pumpkin (#85). The CPU encodes them, on our 14 threads in 37 s for a 672×448
  picture and 99 s for a 1600×900 one. A second question about the same picture was answered in 2.4 s. On a spare third CUDA card
  Neon-Pumpkin measured about 4 s ([how](engine-mg/README.md#serving-serve)).

[Guide](engine-mg/README.md).

```bash
bash engine-mg/build.sh
engine-mg/serve/run_server.sh --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --alias muse-glimmer-1.5 --port 8080 -c 262144
```

## 🌀 Mistral 5 Nano: an engine of its own

[![Mistral 5 Nano (NemoChonk) on two Tesla P100, on m5n: 170 tok/s writing code, 215 on a file edit, 1,700 reading a 33.6k prompt (990 in FP32), up to 1M of context that takes memory only as it fills, 125 tok/s writing after a 224k-token document, a big picture encoded in 1.9 s, all at 125 W a card](docs/nano-1231.jpg)](engine-m5n/README.md)

Mistral AI's Mistral 5 Nano preview (95.2B parameters, 6.7B active, MXFP4 experts) runs on `m5n` (`engine-m5n/`), written
from scratch for two P100: every layer on both cards, the 48 GB of experts in page-locked RAM with 54 % of them cached in
VRAM. Its context goes up to 1M, the model's own limit, and takes memory only as the conversation grows: past 128k the conversation's K/V rows live in RAM, so 48 % of the experts are still in VRAM at 512k and 43 % at 1M. Its output matches llama.cpp within float error (prompt logits KL 0.0003-0.0022 on the current upload).
It answers one conversation at a time; the others wait in RAM and are back in well under a second. Pictures are encoded on the cards, 1.9 s for a big one.

| At 125 W in both columns, its own prompts, cold expert cache | FP16 (default) | `M5N_PF_HALF=0` (FP32) |
|---|---:|---:|
| 📖 Reading 4,198 tokens | **1,160 tok/s** | 810 tok/s |
| 📖 Reading 33,577 tokens | **1,700 tok/s** (1,540 before) | 990 tok/s |
| ⚡ The first token after 17 / 100 / 300 new tokens of a running conversation | **69 / 171 / 382 ms** (164 / 319 / 464 before) | |
| 📖 A 223,996-token document (31 Dec) | **152 s** (157 on 28 Dec) | 250 s |
| 📖 A 465,811-token document | **6.3 min** (6.8 before) | |
| 📖 A 733,780-token document (24 Dec) | **12 min** | |
| ✍️ Writing after 224,000 / 465,800 tokens (31 Dec) | **125 / 102 tok/s** (107 / 100 on 28 Dec) | the same |
| ✍️ Writing new code (server, drafts from the model's MTP head; 31 Dec) | **170 tok/s** (153 on 30 Dec, 138 on 28 Dec) | the same |
| ✏️ A Python file edited (server, drafts from the conversation and the head; 31 Dec) | **215 tok/s** (180 on 30 Dec, 164 on 28 Dec) | |

**Prompts are read in FP16, with no loss we can measure and no extra power.** A P100 runs FP16 at twice its FP32 rate. Most of what FP16 usually loses, it loses in long sums, so our
kernels restart every sum after 128 columns (0.12 % error instead of 0.8-1.4 % in cuBLAS), and the router, the attention and the indexer stay in FP32. Over seven real texts the loss is the same (0.0000 ± 0.0002 nats against FP32), and of 960
passwords hidden in four long documents it finds 939, FP32 939
([the tables](engine-m5n/README.md#reading-in-fp16-the-default-or-fp32-a-switch)). For replies that have to be the same to the bit, `M5N_PF_HALF=0` reads in FP32.

Writing needs the host CPU at its full clock ([why](engine-m5n/README.md#host-cpu-clock)). A prompt's chunks go through each layer in
groups, so a layer's missing experts cross PCIe once a group ([how](engine-m5n/README.md#how-it-works)). Drafts copied from the
conversation are checked in windows with the same answers, and since 28 Dec the model's own MTP head drafts there too, only when it is sure enough. Since 30 Dec
writing is another 11 % faster, with kernels that learned from **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) 🙏, and since 31 Dec 14 % more: the experts that are not in VRAM are computed by the two
processors, from the RAM they lie in and with the cards' own bits, instead of waiting for PCIe ([how](engine-m5n/README.md#how-it-works)). Pictures need the model's mmproj; a later turn reuses the encoded picture. [Guide](engine-m5n/README.md).

## 🐋 DeepSeek V4 Flash and V4.1 Flash: test build

[![DeepSeek V4 Flash 284B on two Tesla P100, on ds4, a test build: 50 tok/s writing (40 without drafts), 974 reading 16k tokens, 97 GB of weights with a quarter of the experts in VRAM and the CPU as a third processor](docs/ds4-1225.jpg)](engine-ds4/README.md)

> ⚠️ **Test build**, measured on one machine (two P100, an i9-10900X, 147 GB of RAM). V4.1 Flash has also run on an RTX 4070 and an RTX 3060
> ([the report](engine-ds4/README.md#other-machines)). More are welcome in the [issues](https://github.com/Megla123/Scream-P100/issues): your cards, CPU and RAM, the engine's first lines and its tok/s.

DeepSeek's **V4 Flash** (284B, Unsloth's UD-Q2_K_XL, 97 GB) on two P100 16 GB, on `ds4` (`engine-ds4/`), an engine written from scratch: every
layer on both cards, half of every expert on each, the experts in page-locked RAM with a quarter of them cached in VRAM.

| Its own prompts, greedy, 175 W a card | tok/s |
|---|---:|
| 📖 Reading 1,000 / 3,648 / 8,192 tokens | 405 / 782 / 953 |
| 📖 Reading 16,384 / 30,855 tokens | **974** / 937 |
| ✍️ Writing code / an essay / reasoning, with the model's draft head | **51 / 50 / 49** |
| ✍️ The same without drafts | 39 / 41 / 39 |

While a long prompt is read, the CPU is a third processor: it computes about a third of the experts' work with AVX-512 VNNI. The logits stay close to
llama.cpp's CPU path on the same file (mean KL 0.016 over 3,973 tokens, a mean -log p of 1.872 against 1.867). It serves an OpenAI-compatible API with
thinking and tool calls, one conversation at a time. [Guide, switches, and what was tried](engine-ds4/README.md).

**V4.1 Flash** (the 1214 release: 552B in ISTA DASLab's IQ1_M, 121 GB, and the 197B Engram table, 111 GB, read from the SSD) runs on the same engine, with
DSpark, its own drafter:

[![DeepSeek V4.1 Flash 552B on two Tesla P100, on ds4, a test build: 42 tok/s writing (35 without drafts), 1,278 reading 16k new tokens, a 111 GB table on the SSD, 128 GB of RAM](docs/ds41-1225.jpg)](engine-ds4/README.md#deepseek-v41-flash)

| Greedy, 175 W a card | tok/s |
|---|---:|
| 📖 Reading a new text of 1,000 / 3,648 / 8,192 tokens | 252 / 583 / 847 |
| 📖 Reading a new text of 16,384 / 30,855 tokens | **1,278** / 1,125 |
| ✍️ Writing code / an essay / reasoning, with DSpark | **44 / 37 / 44** |
| ✍️ The same without drafts | 34 / 36 / 36 |

Mean KL against llama.cpp's CPU path 0.0052 over 3,973 tokens. [What is different, what it needs, how to start it](engine-ds4/README.md#deepseek-v41-flash).

## 🐧 Hy4.1 flash: an engine of its own (test build)

[![New on GitHub: Hy4.1 flash 220B on two Tesla P100, on hy41, a test build: 48 tok/s writing code, 75 on a file edit, 779 reading 16k tokens at 125 W a card (848 with the opt-in 150 W while reading), 512k of context, a 1600 x 900 picture in 1.2 s](docs/hy41-1231.jpg)](engine-hy41/README.md)

🆕 **New on GitHub since 24 December 2026.**

> ⚠️ **Test build, measured on one machine only** (two P100, two Xeon Bronze 3106, 99 GB of RAM). One report came from [another machine](engine-hy41/README.md#another-machine). More are welcome in the
> [issues](https://github.com/Megla123/Scream-P100/issues): your cards, CPU and RAM, the engine's first lines and its tok/s.

Tencent's **Hy4.1 flash** (December 2026: 220B parameters, a 155B MoE and a 63.5B Engram table) on two P100 16 GB, on `hy41` (`engine-hy41/`), written from
scratch. It runs the **official INT4 weights as they are**: the 76 GB of experts in page-locked RAM, a quarter of them in VRAM, both processors computing
what is missing, and the Engram table on the SSD.

| Its own prompts, greedy, 125 W a card | tok/s |
|---|---:|
| 📖 Reading 2,000 / 4,000 / 8,192 tokens | 579 / 743 / 771 |
| 📖 Reading 16,384 / 61,200 tokens | **779** / 745 |
| 📖 16,384 tokens of a text it has never seen, most of their Engram rows from the SSD | 761-789 |
| 📖 The same with `HY41_READ_POWER=150` (opt-in) | **848** / 818 |
| ✍️ Writing code / maths / prose, with the model's DFly drafter | **48 / 63 / 44** |
| ✍️ A web page / a file given back with one name changed | 61.5 / **75** |
| ✍️ Prose after 480,679 tokens | 29 |

**It sees pictures**, with the model's own encoder on both cards: a 1600 × 900 picture is 1,428 tokens and takes **1.2 s** to encode, the largest (2,048 × 2,048) 7.6 s.
The context goes up to 512k and takes VRAM only as the conversation grows: in a 480,473-token text it found 24 of 24 hidden codes. The logits stay close to a
NumPy implementation of the model on the same files (mean KL 0.008 to 0.014). It serves an OpenAI-compatible API with thinking, tool calls and pictures, one reply at a time.
It replaces our November test build for the older Hy4 flash (27-28 tok/s writing, 337-442 reading). [Guide, switches, and what was tried](engine-hy41/README.md).

## 🔧 How it works

This is `strata-split-2`, the P100 port of Strata's split engine. Our own engines split every layer over both cards too; what they do differently is in their guides
([q4e](docs/Q4E.md), [ink2](docs/INKLING2.md), [mg](engine-mg/README.md), [m5n](engine-m5n/README.md), [ds4](engine-ds4/README.md), [hy41](engine-hy41/README.md)).

```mermaid
flowchart LR
    APP["Your app<br/>(OpenAI API)"] --> SRV["Strata v0.2.9 server<br/>tokenizer · chat template"]
    SRV --> ENG["strata-split-2<br/>one engine process"]
    ENG --> G0["P100 #0<br/>its half of every layer"]
    ENG --> G1["P100 #1<br/>the other half"]
    RAM[("RAM<br/>experts not on the cards<br/>+ the 26.8 GiB lookup table")] -- "PCIe copy engine" --> G0
    RAM -- "PCIe copy engine" --> G1
    G0 <-. "sums via pinned host memory" .-> G1
```

- **Split, not pipelined:** each card holds half of every layer, so both read their weights at the same time.
- **P100 kernels:** the P100 has no `dp4a`, no tensor cores and no `__nanosleep`, and its FP16 is fast only as paired
  `HFMA2`. This port adds FP16 expert kernels for writing and for reading prompts, P100 attention, and a `dp4a` emulation
  (`engine/p100_compat.h`).
- **Experts on demand:** about 60 % of IQ3_S's experts live only in RAM. A copy-engine thread brings the missing ones
  in, with guesses for the next layer, and each expert's blocks wait only for that expert's copy.
- **Drafting:** the MTP layer drafts up to 4 tokens and prompt lookup up to 15, and the full model checks the drafts in
  one pass, which is why edits are so fast.

The build-by-build story, with the gain of each step, is in [docs/HISTORY.md](docs/HISTORY.md).

## 📋 Requirements

- **Linux x86-64.**
- **Two Tesla P100 16 GB (PCIe)**, ideally each in a **Gen3 x16** slot. The default builds are for exactly two cards of
  compute capability 6.0 and refuse other cards. Two **Tesla M40 24 GB**, **Tesla P40 24 GB**, **Quadro P5000 16 GB** or **Quadro K6000 12 GB** run
  builds of their own ([Other cards](#-other-cards-p40-p5000-m40)); other cards (GTX 10x0, ...) are not supported. DeepSeek V4.1 Flash has run on
  an RTX 4070 with an RTX 3060, once and not by us.
- **Above 4G Decoding** on in the BIOS, so each card gets its 16 GiB BAR1. The engine refuses a card without one.
- **64 GB of RAM** for Qwen4-35B-A3B; about 52 GB free for Mistral 5 Nano; Inkling 2 Mini and Muse Glimmer 1.5 sit in VRAM; **96 GB** and a CPU with AVX-512 or AVX2 for Hy4.1 flash; **128 GB** for DeepSeek V4 Flash and V4.1 Flash. For Flash-Next, **96 GB of RAM**, or 64 GB with the IQ3_S 64 GB mode or the exact UD-Q4_K_XL's 64 GB mode (model files on an SSD), or
  32 GB with UD-Q4_K_XL's 32 GB mode, the Coder's experts exact or the fast profile (lossy), model files on an SSD.
- **CUDA 12.x** (CUDA 13 dropped sm_60) with a host compiler it accepts (CUDA 12.4: gcc 13 at most), CMake 3.22+,
  git and Python 3.10+. The driver must support both CUDA 12 and Pascal (the 580 branch is NVIDIA's last for Pascal).
- **Disk:** about 40 GB for Qwen4-35B-A3B, 18 GB for Muse Glimmer 1.5 with its drafter (20 GB with its picture encoder), 55 GB for Mistral 5 Nano with its picture encoder, 21 GB for Inkling 2 Mini, 125 GB for Hy4.1 flash, 101 GB for DeepSeek V4 Flash, 244 GB for V4.1 Flash, 95 GB for IQ3_S, 112 GB of files for UD-Q4_K_XL, and 87 GB for Edge0-145B (less
  when it shares the IQ3_S shard).
- On Intel boards with VT-d, set **`iommu=pt`**: with translation on, our copies to the cards ran at 7.6-8 GB/s instead
  of about 12.

On `strata-split-2`: one request at a time (`--batch 1`), no `logprobs`, and the first answers after a load are slower while
the expert cache settles (q4e takes up to four at once). What has and has not been tested is in [Known limitations](docs/GUIDE.md#known-limitations).

## 📚 Documentation

| | |
|---|---|
| [docs/GUIDE.md](docs/GUIDE.md) | **The full guide:** every measurement, each model in depth, install and run by hand, benchmarking, exact and lossy settings, other machines, known limitations |
| [docs/SWITCHES.md](docs/SWITCHES.md) | Every `FNX_*` engine switch and what each profile sets |
| [docs/HISTORY.md](docs/HISTORY.md) | How the port came about, build by build, plus what was tried and dropped |
| [tune/README.md](tune/README.md) | `check.py` and `tune.py`: diagnose and tune your own machine |
| [docs/POC-4X.md](docs/POC-4X.md) | ⚠️ **Four P100, opt-in** (`build.sh --4x`): a proof of concept for Flash-Next, run on three machines by their owners; we have two cards and have not run it |
| [Branch `m40-2x`](https://github.com/Megla123/Scream-P100/blob/m40-2x/docs/M40.md) | ⚠️ **Test build** for two Tesla M40 24 GB (sm_52), measured on one machine only: IQ3_XXS, 256k, 32 GB of RAM (`build.sh --m40`) |
| [engine-hy41/README.md](engine-hy41/README.md) | 🆕 **New on GitHub**, ⚠️ test build: Tencent's **Hy4.1 flash** (220B, the official INT4) on `hy41`, our own engine, measured on one machine only: 48 tok/s writing code, 779 reading 16k tokens at 125 W, up to 512k of context, pictures, 96 GB of RAM, its own OpenAI-compatible server, every speed-up with its gain and what did not help |
| [docs/Q4E.md](docs/Q4E.md) | **q4e**, our own engine and Qwen4-35B-A3B's default, for **one conversation at a time or four at once** (`engine-q4e/`), measured on one machine only: one chat writes 250 tok/s, new code at 312 (with the kernels of Junk GPU Lab's 404 Engine), edits code at 357 / 360 and reads 36k tokens at 2,067 tok/s (2,406 with the opt-in 185 W while reading); four chats share each window, each with its own drafts, the same answers as alone, 274 tok/s in all for four fresh answers, 333 for four code edits; 768k context, 64 GB of RAM |
| [docs/QWEN4-35B.md](docs/QWEN4-35B.md) | Alibaba's Qwen4-35B-A3B on `strata-split-2`, the split engine built for its sizes (`MODEL=q35`, `setup.sh --engine split`), measured on one machine only: UD-Q4_K_XL with every expert on the cards, 151.5 tok/s writing, 1,718 tok/s reading, 768k context, 64 GB of RAM |
| [docs/INKLING2.md](docs/INKLING2.md) | Thinking Machines' Inkling 2 Mini on the same two P100, an engine of its own (`ink2`), measured on one machine only: the whole model in VRAM, exact, ~99 tok/s writing, ~1,030 tok/s reading, 256k or 512k context, pictures, a chat's next turn in under a second (`engine-inkling2/`); also on **one P100** (`ink2_1c`): 49 tok/s writing exactly (since 26 Nov), 48 lossy within 6 GB; **several chats at once** (test builds `ink2_tpb` / `ink2_pp`): 136 tok/s in all with 4 agents, 162-166 with 6 |
| [engine-mg/README.md](engine-mg/README.md) | Meta's **Muse Glimmer 1.5** (dense 30B) on `mg`, our own engine, measured on one machine only: 100 tok/s writing with Meta's DFlash 2 drafter (59 without; its kernels learned from Junk GPU Lab's 404 Engine), 433 tok/s reading (486 with the opt-in 185 W while reading), the full 1M context on the cards, an OpenAI-compatible server that reads only what a turn adds, tool calls, pictures |
| [engine-m5n/README.md](engine-m5n/README.md) | Mistral AI's **Mistral 5 Nano** (preview) on `m5n`, our own engine, measured on one machine only: 170 tok/s writing code, 1,700 tok/s reading a 33.6k prompt from a cold expert cache (1,160 at 4.2k; 990 / 810 in FP32, a switch), up to 1M of context that takes memory only as it fills, the experts in page-locked RAM with a VRAM cache and the processors computing the ones it misses, its own OpenAI-compatible server with pictures |
| [engine-ds4/README.md](engine-ds4/README.md) | ⚠️ **Test build**: DeepSeek's **V4 Flash** (284B) and **V4.1 Flash** (552B) on `ds4`, our own engine: 50 and 42 tok/s writing, 974 and 1,278 reading 16k tokens, 128 GB of RAM, its own OpenAI-compatible server, every speed-up with its gain and what did not help |
| [docs/KEPLER.md](docs/KEPLER.md) | q4e on two Quadro K6000 12 GB (Kepler, CUDA 11.8), a contributor's runs: 55.8 tok/s writing, 134.6 reading |
| [docs/INKLING2-P5000.md](docs/INKLING2-P5000.md) | Inkling 2 Mini on one and two Quadro P5000 16 GB, a contributor's runs |
| [NOTICE.md](NOTICE.md) · [docs/PROVENANCE.md](docs/PROVENANCE.md) · [docs/upstream-v0.2.10.diff](docs/upstream-v0.2.10.diff) | What is ours and what is Strata's, file by file and line by line |

Our scripts and docs refer to sections as *(README, "Section")*. Those sections are now in [docs/GUIDE.md](docs/GUIDE.md).

## 📰 News

What changed lately, in short; every entry in full, back to 13 Nov 2026, is in [docs/HISTORY.md](docs/HISTORY.md#older-news).

| Date | What |
|---|---|
| 31 Dec 2026 | ⚡ **Qwen4-35B-A3B stops reading the same prompt again, and looks at pictures with the cards.** The engine can go back in a conversation only to a place where it saved the model's recurrent states, and a prompt had one such place, at its very end. A program that changed the last few tokens (the time, an opened reply) had everything read again. Now there are many, and instructions that conversations share are read once: an assistant's next step at 41k tokens begins after **0.3 s** instead of 17, a new chat behind 22k tokens of instructions after **0.2** instead of 9. The two P100 now encode **pictures**, too: a 1280 × 800 screenshot in **0.9 s** instead of 24 on our CPUs, a 640 × 480 picture in **0.2** instead of 5. Pull, rebuild and run `setup.sh` again; a config from before needs [a few lines](docs/Q4E.md#pictures) ([more](docs/Q4E.md#a-prompt-that-goes-back-31-dec-2026)) |
| 31 Dec 2026 | 🐧 **Hy4.1 flash writes up to 10 % faster**, at the same 125 W: a file edited 68 -> **75 tok/s**, a maths task 59 -> **63**, a web page 58.6 -> **61.5**, prose 43 -> **44**; code stays at **48**. A layer takes fewer launches, after an idea of **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) 🙏. The processors read the experts a layer will probably pick into their caches while its attention runs, and a thread that Linux takes away no longer holds a whole window up. Reading is as fast as before, and the logits are as close to the NumPy reference as they were. The speeds are with a [learned guess](engine-hy41/README.md#a-better-guess-optional), an optional file that you make yourself in about ten minutes. Pull and rebuild ([more](engine-hy41/README.md#how-it-works)) |
| 31 Dec 2026 | 🌀 **Mistral 5 Nano writes another 14 % faster**, at the same 125 W: new code 153 -> **170 tok/s**, a file edited 180 -> **215**, prose 119-133 -> **136-149**, after a 224k-token document 107 -> **125**. About half of its experts do not fit in VRAM, and the cards used to wait while the missing ones came over PCIe. Now the two **processors** compute them from the RAM they lie in, with the cards' own bits (AVX-512, eight cores a card; without them everything stays as it was). A window's attention takes one launch for all its tokens, and launches are joined. We also found out why the same processor was three times as slow after some starts: Linux clears the "accessed" marks of locked pages, too. Every greedy reply is the same to the last character. Pull and rebuild ([more](engine-m5n/README.md#how-it-works)) |
| 31 Dec 2026 | 🤝 **Two contributions are merged.** **q4e with 64 GB of RAM or less**: the kernel used to move part of the token table into swap while the model loaded, without a word. `setup.sh` now has it page-locked there: on two P100 with 48 GB the first long prompt goes from 817 to **1,266 tok/s** and a story from 187 to **218** (willtejeda, #134; a config from before needs [one line](docs/Q4E.md#parked-conversations)). And the builds of Mistral, Glimmer, Hy4.1, DeepSeek and Inkling get around the clash between CUDA and **glibc 2.41** (Debian 13), as q4e's already did (guylain-lavoie, #136; [more](docs/HISTORY.md#older-news)) |
| 30 Dec 2026 | 🤝 **Seven contributions are merged.** **Qwen4-35B-A3B**: q4e runs again on boards whose cards cannot reach each other (spamferkel, #129; if yours is one, pull and rebuild), two **Titan Xp** write 13 to 16 % faster with the 404 Engine's kernels (dexmac221, #130), a token table that stays on the SSD no longer holds new text up, 39-89 -> **169-293 tok/s** on a machine with 48 GB of RAM (willtejeda, #133), a machine with one card on x4 reads prompts 25 % faster with `Q4E_PF_XHALF=2`, which is off by default because the bits change (willtejeda, #132), and the UD-Q4_K_XL that Unsloth serves now keeps its token step on the cards (sbendhiba, #127). **DeepSeek**: `ds4` can keep conversations on disk, so after a restart 69,586 tokens are back in **3 s instead of 90** (dexmac221, #126). **Muse Glimmer**: with `MG_DATES=1` a conversation keeps the date it began with, so midnight no longer makes the server read all of it again (Keoian, #125; [more](docs/HISTORY.md#older-news)) |
| 30 Dec 2026 | 🔆 **Muse Glimmer 1.5 writes 18 % faster**, at the same 125 W: 16 prompts 84 -> **100 tok/s** on average, new code 118 -> **139**, a file edited 162 -> **196**, 59 without drafts (52 before). Its writing kernels are new, after ideas of **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) 🙏: the next weights are asked for before the present ones are multiplied, a layer takes 8 launches instead of 11, and a sampled reply shares its noise with its drafts; half the bytes between the cards are ours. The last bits are other ones, the distance to llama.cpp is the same, and reading has not changed at all. Pull and rebuild ([more](engine-mg/README.md#writing-after-404-engines-ideas-30-dec-2026)) |
| 30 Dec 2026 | 🌀 **Mistral 5 Nano writes 11 % faster**, at the same 125 W: new code 138 -> **153 tok/s**, a file edited 164 -> **180**. Its writing kernels learned from **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) 🙏: the next weights are asked for before the present ones are multiplied, launches are joined, a layer's code fits the card's 128 KB, and a sampled reply shares its noise with its drafts. Greedy replies are the same to the last character. Pull and rebuild ([more](engine-m5n/README.md#how-it-works)) |
| 30 Dec 2026 | ⚡ **Qwen4-35B-A3B writes 250 tok/s, new code 312, at the same 125 W** (153 and 175 before), with the writing kernels of **Junk GPU Lab**'s [404 Engine](https://github.com/junkgpulab/404-engine) 🙏 ([their paper](https://zenodo.org/records/25764960)). They rewrote the writing half of q4e for one chat of up to 64k tokens; here their kernels run with everything else q4e does: 768k of context, several chats at once (four: 220 -> **274**), pictures and parked conversations. Code edits 300 / 312 -> **357 / 360**, writing right after a 38.8k read 128 -> **213**, three agents with 55-76k tokens each 6.9 -> **3.9 s a step**. Every greedy test reply is the one from before. For two P100 with UD-Q4_K_XL; pull, rebuild and write the configs again ([more](docs/Q4E.md#the-writing-kernels-of-404-engine-30-dec-2026)) |
| 28 Dec 2026 | 🌀 **Mistral 5 Nano writes 20 % faster and reads a 34k prompt 10 % faster**, at the same 125 W. The model's MTP head now drafts when it is sure enough: new code 110 -> **138 tok/s**, a file edited 156 -> **164**, 16 sampled replies +20 % on average, every one the same to the last character. A 33.6k prompt is read at **1,700 tok/s** (1,540), a 224k document in **157 s** (163): the experts' second half multiplies only the hidden units that are on, and the cards wait less for each other. As exact as before: over seven texts no loss against FP32 that we can measure, and of 960 hidden passwords 939 found (FP32: 939). Pull and rebuild ([more](engine-m5n/README.md#how-it-works)) |
| 27 Dec 2026 | ⚡ **Mistral 5 Nano answers an agent's short next turns much sooner**, at the same 125 W and with the same bits: after 17 new tokens the first one comes in **69 ms** (164 before), after 100 in **171** (319), after 300 in **382** (464). A prompt that leaves the conversation somewhere in the middle reads hardly any known text again, and only new text is tokenized. Long prompts are read as fast as before ([more](engine-m5n/README.md#how-it-works)) |
| 26 Dec 2026 | 🔧 **Please rebuild `q4e`, `m5n`, `mg` and `hy41` if you built them for the P100 before today.** The tool that renames registers after ptxas could reuse one before a late instruction had read it (SentientSun, #103). We never saw a wrong answer from it, and the repaired q4e and m5n give the same bits on our cards, but nothing guaranteed that ([more](engine-mg/README.md#register-banks-toolssassfixpy)). Also repaired: q4e with two or more conversations and a Q8_0 draft head, as in UD-Q4_K_M, ended at its first request (canusorn, #105) |
| 26 Dec 2026 | 🤝 **Seven contributions are merged.** **DeepSeek V4.1 Flash** on an RTX 4070 and an RTX 3060 goes from 28 to **35 tok/s**, and a conversation that another one interrupts waits in RAM: 80k tokens are back in under a second (dexmac221, #96, #97, #99, #102; [more](engine-ds4/README.md#other-machines)). Flash-Next's engine writes faster on the **P40** (spamferkel, #91), q4e no longer reads a long prompt twice when another conversation takes its place (mdepa91, #95), and Muse Glimmer 1.5's server survives a picture encoder that hangs (Neon-Pumpkin, #104) |
| 25 Dec 2026 | 🤝 **Two contributions are merged.** Muse Glimmer 1.5's server has a **monitor page** for the browser: what the model is doing, its speeds, the context in use and the disks (Neon-Pumpkin, #89; [more](engine-mg/README.md#serving-serve)). And q4e loads the smaller **UD-Q2_K_XL** of Qwen4-35B-A3B, which fits 64k of context on two **12 GB** P100s, where UD-Q3_K_XL fits 32k. Its quality has not been measured yet (ajoakim, #90; [more](docs/Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl)) |
| 25 Dec 2026 | 🐋 **The DeepSeek engine builds and runs on processors without AVX-512 VNNI**: there the cards compute every expert. Before, the program ended with SIGILL at its start, which dexmac221 found on a machine with an RTX 4070 and an RTX 3060, where V4.1 Flash, 552B, writes at **28 tok/s** ([more](engine-ds4/README.md#other-machines)) |
| 25 Dec 2026 | 🐧 **Hy4.1 flash reads a text it has never seen as fast as a known one**: 16,384 tokens at **761-789 tok/s** at the same 125 W (689 the day before). The quarter of the Engram table that a prompt needs first now waits in page-locked RAM; the rest comes from the SSD while the cards compute. After another model it starts in 188 s instead of 227, a conversation of 32,000 tokens is set aside in 0.2 s instead of 0.7, and a slow half minute no longer leaves the writing slower until the next start ([more](engine-hy41/README.md#what-was-tried-and-what-it-brought)) |
| 24 Dec 2026 (late night) | 🖼️ **Hy4.1 flash sees pictures**: the model's own encoder runs on both cards, a 1600 × 900 picture takes **1.2 s** and is read like text; two pictures in a chat are compared, and a later turn reuses them. Text speeds are the same ([more](engine-hy41/README.md#how-it-works)). This page has new pictures for every engine |
| 24 Dec 2026 (night) | 🆕 🐧 **Hy4.1 flash is new on GitHub**, on `hy41`, an engine of its own written in a day, as a **test build**: Tencent's new 220B model in its official INT4 on two P100 16 GB and 96 GB of RAM. It writes code at **47 tok/s** with the model's DFly drafter and reads 16,384 tokens at **779** at 125 W (848 with the opt-in 150 W while reading). 512k of context: 24 of 24 codes found in 480,473 tokens ([more](engine-hy41/README.md)). It replaces the Hy4 flash test build of November, whose branch is gone |
| 24 Dec 2026 (morning) | 🌀 **Mistral 5 Nano keeps several conversations and sees pictures in two seconds.** A conversation that another one interrupts waits in RAM (8 GB by default) and goes on where it stopped: 224k tokens are back in **0.6 s** instead of a 165 s read, every reply the same to the last character. Pictures are encoded on the cards instead of the CPU: a 1,034-row picture in **1.9 s** (90 s before), without taking VRAM from the experts for longer than that ([more](engine-m5n/README.md#how-it-works)) |
| 24 Dec 2026 | 🌀 **Mistral 5 Nano writes much faster in long conversations, and takes up to 1M of context.** After 224k tokens 82 -> **91 tok/s**, after 466k 70 -> **85**, after 734k 52 -> **79**, at 125 W and every text the same to the last character. Past 128k the conversation's K/V rows move to RAM and leave the VRAM to the experts; the two cards share the search over the conversation. A 1,037,421-token document is read in 19.6 min and both facts hidden in it are found ([more](engine-m5n/README.md#context-sizes)) |
| 23 Dec 2026 | 🖼️ **Muse Glimmer 1.5 reads pictures** (Neon-Pumpkin, #85): `--mmproj` with the model's own picture encoder, on the CPU or on a spare third CUDA card. On our two P100s the titles and numbers of a dense 1600×900 infographic came back right; the CPU takes 99 s for it, a second question about it 2.4 s. Text replies are unchanged ([more](engine-mg/README.md#serving-serve)) |
| 23 Dec 2026 | 🌀 **Mistral 5 Nano** takes up to **768k** of context, and a long limit no longer slows a short chat: the context takes its memory from the expert cache only as the conversation grows. 14 short tasks at `-c 768k` write at **105 tok/s** (96 before at `-c 256k`) with the same tokens at 125 W; a 733,780-token document is read in 12 min and both facts hidden in it are found ([more](engine-m5n/README.md#context-sizes)) |
| 23 Dec 2026 | 🌀 **Mistral 5 Nano** writes code at **104 tok/s** (101 before), rewrites a file at **115** (108) and reads 33,577 tokens at **1,540** (1,490), all at 125 W and with the same bits: every test reply is the same to the last character. A conversation's next turn of 1,046 tokens is read 29 % faster (649 -> 836 tok/s), because a read now leaves the most used experts of every layer in VRAM. Draft windows cost 12-16 % less ([more](engine-m5n/README.md#how-it-works)) |
| 23 Dec 2026 | 🐋 **DeepSeek V4.1 Flash** on `ds4`, as a **test build**: a 552B MoE in 121 GB and a 111 GB table on the SSD, on two P100 16 GB. It reads 16,384 new tokens at **1,278 tok/s** and writes **42** with DSpark, its own drafter (35 without); mean KL 0.0052 against llama.cpp ([more](engine-ds4/README.md#deepseek-v41-flash)) |
| 23 Dec 2026 | 🚀 **q4e** reads prompts **7-10 % faster** at the same 125 W: 36k tokens at **2,060 tok/s** through the server (1,904 before), 2,406 with the opt-in 185 W while reading (2,252), 137k in 67 s. The kernel is the one engine-mg made out of q4e's own; the quality against the exact read is the same or better ([more](docs/Q4E.md#a-faster-product-for-reading-23-dec-2026)) |
| 23 Dec 2026 | 🐋 **DeepSeek V4 Flash** on `ds4`, an engine of its own, as a **test build**: a 284B MoE with 97 GB of weights on two P100 16 GB and 128 GB of RAM. It writes **50 tok/s** with the model's draft head and reads 16,384 tokens at **974 tok/s**, with the CPU computing a third of the experts' work ([more](#-deepseek-v4-flash-and-v41-flash-test-build)) |
| 22 Dec 2026 | 🌀 **Mistral 5 Nano** reads a 33,577-token prompt at **1,490 tok/s** and writes code at **101** at 125 W (718 and 90 a day before). Prompts are read in FP16 with short sums, now the default: no loss we can measure, 939 of 960 hidden passwords found (FP32: 939 too). FP32 (990 tok/s) is a switch, `M5N_PF_HALF=0`. A 459,080-token document takes 6.6 min instead of 12.9 ([the tables](engine-m5n/README.md#reading-in-fp16-the-default-or-fp32-a-switch), [how](engine-m5n/README.md#how-it-works)) |
| 22 Dec 2026 | 🔆 **Muse Glimmer 1.5** writes **88 tok/s** on average (48 before; code up to 130) with Meta's DFlash 2 drafter on the cards, word for word the replies it gives without drafts; where the model rejects most drafts, they pause. It reads 24 % faster than two days before: 3,635 tokens at **433 tok/s** at 125 W (349 before), 32,715 at 401 (325), and a 4k prompt at 486 with the opt-in 185 W. The evening's 5 % of that comes from a new f16 product; its answers differ from the build before only at rounding level. The next question after a long reasoned answer reads 0.3-1.3 s instead of the whole chat again (43 s) ([more](engine-mg/README.md)) |
| 22 Dec 2026 | 🚀 **q4e** writes sampled replies **14-16 % faster** with the same tokens (temperature 0.7: 122 -> 141 tok/s at 125 W): a sampled pick's candidates come from the cards, with a request's `logit_bias` added there, and the MTP layer drafts after the token the sampler took, not the greedy one. That is with the default chunks of 2048. The prompt reader takes less memory too: 4096-token chunks now fit beside three slots (`Q4E_PF_CHUNK=4096`: the 36k read 1,787 -> 1,884 tok/s, sampled writing 11-15 % faster than before instead of 14-16) ([more](docs/Q4E.md#sampled-replies-and-a-smaller-reader-22-dec-2026)) |
| 22 Dec 2026 | 🤝 **Four P100, opt-in**: Leachman-p100 brought the four-card proof of concept (KaneQuah, itsskin, Kenzu) from its branch onto `main` as `build.sh --4x`, for Flash-Next. Builds without `--4x` are unchanged. On 146 greedy requests four cards scored as two did (44 against 43 of 45 functions, 26 of 26 edits); the answers are not the two-card engine's word for word, since four cards round their sums in other places ([#79](https://github.com/Megla123/Scream-P100/pull/79), [more](docs/POC-4X.md)) |
| 21 Dec 2026 | 🤝 **q4e on Kepler**: technomonkey58's port runs Qwen4-35B-A3B UD-Q3_K_XL on two **Quadro K6000 12 GB** (sm_35, CUDA 11.8) at 55.8 tok/s writing and 76-79 on code edits; llama.cpp wrote 15.6 on the same cards. Its fault in the window base graph was our bug, on any card: with UD-Q3_K_XL the T-agnostic expert kernel read x with misaligned 16-byte loads. Fixed, the same bits as the exact-T kernels; the P100 builds never run that graph ([#75](https://github.com/Megla123/Scream-P100/pull/75), [docs/KEPLER.md](docs/KEPLER.md)) |
| 21 Dec 2026 | 🌀 **Mistral 5 Nano** writes **90 tok/s** (70-72 before) on ggml-org's current upload, whose Q8_0 dense weights are read as stored, and up to 2x faster deep in the context. Long prompts read 1.6-2.1x faster, sampled replies write as fast as greedy ones: all with the same tokens ([more](engine-m5n/README.md#how-it-works)) |
| 20 Dec 2026 | 🌀 **Mistral 5 Nano** takes a **128k, 256k or 512k** context, reads pictures, reads prompts layer by layer (717 tok/s on 4,198 tokens) and writes 70-71 tok/s ([more](engine-m5n/README.md#context-sizes)) |
| 20 Dec 2026 | 🔆 **Muse Glimmer 1.5** on `mg`, an engine of its own, two days after the model came out: Meta's dense 30B at 48 tok/s writing and 345 reading, the full 1M context on the cards, a server that reads only what a turn adds ([more](#-muse-glimmer-15-an-engine-of-its-own)) |
| 19 Dec 2026 | 🌀 **Mistral 5 Nano** on `m5n`, an engine of its own: 57-61 tok/s writing, 530 reading; later that night, with the same bits, 57-65 writing (2x at a 33k depth) and 665 reading with a warm expert cache ([more](#-mistral-5-nano-an-engine-of-its-own)) |
| 19 Dec 2026 | 🧪 **q4e on two Tesla M40 24 GB** (`ARCH=sm_52`): Qwen4-35B-A3B at 89.7 tok/s writing, 787 reading ([more](#two-tesla-m40-24-gb)) |
| 19 Dec 2026 | 🤝 **Quadro P5000 builds** of `strata-split-2`, q4e and `ink2` (mdh-technics, #57); `FNX_ROWS_K2560`, a faster decode kernel for Flash-Next's UD-Q4_K_XL, the same sums (Leachman-p100, #69); `--rope-scaling none` (ggppdk, #67) |
| 18 Dec 2026 | 🤝 **q4e on two Tesla P40 24 GB** with a 384k profile, 117.9 tok/s (spamferkel, #61) ([more](#two-tesla-p40-24-gb)); more GGUFs load (ggppdk, #65) |
| 17 Dec 2026 | q4e: agents lose fewer parked conversations (swap instead of throwing one out): two agents with a small pool read 60 % fewer prompt tokens again |
| 16 Dec 2026 | ⚡ q4e reads a 36k prompt at **2,239 tok/s** (was 1,857): a new sparse-attention kernel, and 185 W while reading (opt-in) |
| 12 Dec 2026 | q4e takes **UD-Q3_K_XL**, **UD-Q5_K_XL** (262k on 16 GB cards) and an abliterated UD-Q4_K_XL (`setup.sh --quant`) |
| 11 Dec 2026 | q4e no longer reads a whole prompt again after a thinking cut: a 14.8k prompt answered in 10.8 s instead of 19.2 |
| 10 Dec 2026 | q4e: two agents at once, slots of different sizes, sampled conversations draft too |
| 8 Dec 2026 | ⚡ **q4e becomes Qwen4-35B-A3B's engine**: one chat at a time or four at once, 155.7 tok/s writing, 220 with four |
| 7 Dec 2026 | Qwen's MTP update for Qwen4-35B-A3B; q4e passes `strata-split-2` for one conversation |
| 6 Dec 2026 | q4e serves several conversations at once, each answer bit for bit the one it gets alone |
| 5 Dec 2026 | Qwen4-35B-A3B on `strata-split-2` writes 20 % faster (Keoian's PRs #29, #30) |
| 4 Dec 2026 | ⚡ **Qwen4-35B-A3B on the day it came out**; pictures for it (danieldiaspt, #26) |
| 3 Dec 2026 | 🤝 a community port of the split engine to two Radeon Instinct MI25 ([Scream-GFX900](https://github.com/bicktwister/Scream-GFX900)) |
| 29 Nov 2026 | 🦑 Inkling 2 Mini's engine `ink2` moves to `main` |
| 13-27 Nov 2026 | Flash-Next's UD-Q4_K_XL, 64 GB and 32 GB modes, the M40 test build, Inkling 2 Mini's engine and its DFlash 2 drafter |

## ☕ Support

Scream P100 is built and measured in spare time on one home server with two second-hand Tesla P100s.
If it saved you a GPU, or just some tokens per second, you can support the work on
**[Ko-fi](https://ko-fi.com/megla123)**. Nothing here requires it, and all of it stays MIT.

## 🙏 Credits

Scream P100 started with **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors, and with **[sFNX](https://github.com/johnfink8/sfnx)** by John Fink, the
split-every-layer engine Strata's own is built from. `strata-split-2` is a port of Strata's engine, and Strata's server, tools,
picture encoder and line protocol are still in use here ([what each engine uses](#-it-started-with-strata)). Thank you both.

The project also uses **ggml / llama.cpp** block formats and llama.cpp's
model descriptions, model files by **ISTA-DASLab**, **Unsloth**, **Edge0**, **Xylolabs** and **ggml-org**, and the models
of **Tencent**, **Qwen**, **Mistral AI**, **DeepSeek**, **Meta** and **Thinking Machines**. Ideas came from KaneQuah/Kmic-68's llama.cpp
fork, DeepInfer, Strata PR #4274 and Strata 0.2.12, JustVugg's Colibri engine notes, and a tester's UD-Q4_K_XL recipe.
Each is credited in the [full guide](docs/GUIDE.md#credits-and-license) and [NOTICE.md](NOTICE.md).

**Junk GPU Lab** wrote **[404 Engine](https://github.com/junkgpulab/404-engine)** (MIT) and its [paper](https://zenodo.org/records/25764960): q4e's writing kernels since 30 Dec 2026 are theirs, and
Mistral 5 Nano's `m5n` and Muse Glimmer 1.5's `mg` learned from them. Thank you!

Contributors, thank you: **Keoian** (drafting, kernels, the CPU expert path and Glimmer's dates), **danieldiaspt** (pictures),
**mdh-technics** (the Quadro P5000 builds), **spamferkel** (the P40 profile and tests, Mistral 5 Nano on two P40s), **technomonkey58** (q4e on Kepler), **dexmac221** (q4e and Mistral 5 Nano on two Titan Xp, DeepSeek V4.1 Flash on two RTX cards and its conversations on disk), **willtejeda** (q4e on a narrow link and with little RAM), **guylain-lavoie** (the builds on Linux with glibc 2.41), **sbendhiba** (Unsloth's newer UD-Q4_K_XL on q4e), **Leachman-p100** (`FNX_ROWS_K2560`, four P100s on `main`),
**ggppdk** (GGUF loading, `--rope-scaling none`), **plutext** (q4e on two M40s), **Neon-Pumpkin** (pictures and the monitor page for Muse Glimmer 1.5), **ajoakim** (UD-Q2_K_XL on q4e), **bicktwister** (the MI25 port,
[Scream-GFX900](https://github.com/bicktwister/Scream-GFX900)), and everyone who sent numbers from their machines.

Built on this work: **KorbenDallas501**'s [patch for PrismML's llama.cpp fork](https://github.com/KorbenDallas501/Bonsai-2.5-27B-on-a-Tesla-P100),
which runs the ternary Bonsai 2.5 27B on a single P100 at 57 tok/s (their measurement).

MIT licensed, like Strata: see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). The Coder's expert list is Apache-2.0
([third_party/](third_party/)).
