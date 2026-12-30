# What is whose

| Part | Origin | License |
|---|---|---|
| `engine/` (sources) | Strata v0.2.10's `src/split/` (github.com/Niko1221/Strata, commit `ffa80d73133ea5c548aefe57889a16e8085a938f`), modified and extended by us for the Tesla P100 | MIT: Strata's notice and ours, [LICENSE](LICENSE) |
| Strata's `src/split/` itself | a port of sFNX by John Fink (https://github.com/johnfink8/sfnx, commit `f9ba1e9`) | MIT, [third_party/sfnx/](third_party/sfnx/) |
| `engine/src/iq3s_x.cuh` | generated from ggml's `ggml-cuda/vecdotq.cuh` (llama.cpp commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`) with its dot product swapped for ours | MIT, The ggml authors, [third_party/ggml/LICENSE](third_party/ggml/LICENSE) |
| `engine/data/expert-routes.bin`, `engine/data/draft_vocab_en.bin` | sFNX's data files, as Strata v0.2.10 ships them (byte-identical) | MIT (sFNX) |
| `engine/data/draft_vocab_sl.bin` | ours: `draft_vocab_en.bin` plus 8,621 token ids chosen with Strata's `tools/draft_vocab.py --corpus` from 1,483 random articles of the Slovenian Wikipedia (the text is not included) | MIT (ours) |
| `engine/data/coder_mask.txt` | the experts ISTA-DASLab's Coder release keeps, from its allocation list (Hugging Face `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`), rewritten by our `scripts/coder_mask.py` | Apache-2.0, [third_party/ista-daslab/](third_party/ista-daslab/) |
| `engine/p100_compat.h`, `engine/src/p100_*`, the changes to the other files | ours | MIT (ours) |
| `CMakeLists.txt`, `build.sh`, `setup.sh`, `run.sh`, `scripts/`, `profile/`, `bench/`, `docs/`, `history/` | ours; `bench/bench.py` reads its texts from a Strata checkout at run time | MIT (ours) |
| `engine-32g/` | ours: the low-RAM engine's four patches and `ssd.hpp` (the 32 GB and 64 GB modes), which `build.sh --32g` applies to a copy of `engine/` | MIT (ours) |
| `engine-q4e/` | ours, written from scratch: q4e, the engine for Qwen4-35B-A3B and several conversations at once (its CUDA kernels, GGUF reader and serving side). It runs on Strata's server and speaks Strata's engine line protocol; `src/q4e_serve.*` implements that protocol, and its stdin reader follows sFNX's; the model's math follows llama.cpp's `src/models/qwen4exp.cpp`, written from its description | MIT (ours) |
| `engine-q4e/`: the writing kernels of 30 Dec 2026. Every file in `src/` and `bench/` whose first line names 404 Engine, and the changes marked "404 Engine" in `src/q4e.cu`, `src/q4e_kern.cuh`, `src/q4e_win.cuh`, `src/q4e_serve.*`, `src/q4e_mock.cpp`, `bench/mb_bq8.cu` and `build.sh` | **Junk GPU Lab's 404 Engine** (https://github.com/junkgpulab/404-engine, commits `1035490` and `373bc23`; paper: https://zenodo.org/records/25764960, CC BY 4.0), itself a changed copy of this repository's commit `462854e`; brought together with q4e's long contexts, several chats, pictures and parked conversations by us | MIT, as 404 Engine's own [LICENSE](https://github.com/junkgpulab/404-engine/blob/main/LICENSE) says: Junk GPU Lab's work, Strata's notice and ours, [LICENSE](LICENSE) |
| `engine-4x/` (a proof of concept, run on three machines by their owners) | ours: the 4-card engine's patches, `cuda_peer.hpp` (from `engine/src/hip/peer.h`, Strata's), its profiles and tools, which `build.sh --4x` applies to a copy of `engine/`; `tail_patch.py` is Kenzu's change from github.com/Kenzu/qwen3.8-flash-next-2x-p100 (branch `x99-p100`, commit `c43e4b8`); `ff64_patch.py`, `prompt_peer_patch.py` and `FNX_PEER_IOMMU_TRUST` in `cuda_peer.hpp` are KaneQuah's (pull requests #2 and #3 on this repository) | MIT (ours; Kenzu's change under this repository's MIT license, as their fork; KaneQuah's contributed under it) |
| `engine-ds4/` (test build) | ours, written from scratch: the engine and server for DeepSeek V4 Flash and V4.1 Flash. `src/q4e_serve.*` and `src/gguf_min.*` come from our `engine-q4e/`; the models' math follows llama.cpp's `src/models/deepseek4.cpp`, `deepseek41.cpp` and `dspark.cpp`; `src/ds4_tables.h` holds ggml's IQ2_XS and IQ3_XXS codebooks and `src/ds41_tables.h` its IQ1, IQ2_XXS and IQ2_S ones, from `ggml/src/ggml-common.h`; `serve/ds4_tok.cpp` and `ref/ref_dump.cpp` link llama.cpp as a library | MIT (ours); the codebooks MIT, The ggml authors, [third_party/ggml/LICENSE](third_party/ggml/LICENSE) |
| `engine-m5n/` | ours, written from scratch: m5n, the engine and server for Mistral 5 Nano. `src/q4e_serve.*`, `src/gguf_min.*` and `src/m5n_power.hpp` come from our `engine-q4e/`; the model's math follows llama.cpp's `src/models/nemochonk.cpp`, written from its description; `serve/m5n_tok.cpp` and `ref/ref_dump.cpp` link llama.cpp (MIT) as a library. The writing kernels of 29-30 Dec 2026 (`src/m5n_wr4.cuh`) are ours, after ideas of Junk GPU Lab's 404 Engine (below); `src/m5n_noise.hpp` is **their** `q4e_noise.hpp`, unchanged but for its first comment line | MIT (ours); `m5n_noise.hpp` MIT, Junk GPU Lab, as 404 Engine's own [LICENSE](https://github.com/junkgpulab/404-engine/blob/main/LICENSE) |
| `engine-hy41/` (test build) | ours, written from scratch: the engine and server for Tencent's Hy4.1 flash. `src/q4e_serve.*`, `src/gguf_min.*` and `src/hy41_power.hpp` come from our `engine-q4e/`; the model's math, its picture encoder's too, follows its configuration and weights and is checked with our own NumPy implementation; the 16 levels of IQ4_NL (the Engram table's type) are ggml's | MIT (ours); the IQ4_NL levels MIT, The ggml authors, [third_party/ggml/LICENSE](third_party/ggml/LICENSE) |
| `engine-mg/serve/monitor.html` | ours, except the Outfit font embedded as base64 (the Outfit Project Authors) and `spark()` with the sampler's rules from Strata's `serve/telemetry.py` / `serve/web/app.js` | OFL-1.1, [third_party/outfit/OFL.txt](third_party/outfit/OFL.txt); Strata MIT, [LICENSE](LICENSE) |

[docs/PROVENANCE.md](docs/PROVENANCE.md) says for every file in `engine/` whether it is Strata's unchanged, Strata's
modified, or new, with its SHA-256. [docs/upstream-v0.2.10.diff](docs/upstream-v0.2.10.diff) is every change against
Strata v0.2.10's `src/split/`. The paths in sFNX's `NOTICE.md` (`src/split/...`) are `engine/...` here.

Not included and not redistributed: the model files (Tencent's Hy4.1 flash under the Tencent Hy license, ISTA-DASLab's and Unsloth's GGUF, Edge0's Edge0-145B files under the Edge0
Community Model License 1.0, Qwen's checkpoint for the MTP layer), Strata's server and tools, and llama.cpp (`build.sh` fetches
the headers it needs). `setup.sh` downloads the model files from their own repositories; their licenses are theirs.

Ideas taken from others, with thanks: the 16-bit form of the byte dot product (`fnx_dp4a_xmad`) from KaneQuah/Kmic-68's
llama.cpp fork (commit `99eb48176d`); a host thread per card that copies missing experts with the copy engine
(`FNX_P100_DMA`) from DeepInfer; the inline-assembly register constraint in `fnx_dp4a_vmad` from Strata PR #4274; the
expert pool floor from Strata 0.2.12 (commit `20885f7a`); `FNX_PF_TAIL_MIB=4096` for UD-Q4_K_XL from a tester's recipe for that file;
the MTP draft layer's source normalised per stream (`FNX_MTP_NORM_STREAMS`) from the notes of the Colibri engine
(JustVugg/colibri, Apache-2.0: its `docs/qwen38.md`, `Q38_MTP_WIRING=b`), the idea only, none of its code;
**Junk GPU Lab**'s 404 Engine (https://github.com/junkgpulab/404-engine, MIT; https://zenodo.org/records/25764960) for what Mistral 5 Nano's `engine-m5n` learned from it:
the next round's weights asked for before the present multiplication, a warp over 32 rows of an expert at once, a sort instead of ten search rounds in the
router, the GDP recurrence of a window in one launch, no more than 128 KB of kernel code in a layer, a handover between the cards without a common wait, and a noise that
a sampled reply shares with its drafts (the kernels are written anew for this model; `src/m5n_noise.hpp` is their file); the thread layout of
q4e's `k_pf_qsa2` (q in registers, 8 heads x 4 dims of sums a thread, the next rows loaded while a step is used) from `k_qsa_attend_c`
in JahadTK's Project Neo (https://github.com/JahadTK/Project-Neo, `attnc.cu`, MIT), the layout only, written anew for q4e's data.
