# How the port came about

This is the story of `strata-split-2`, our P100 port of [Strata](https://github.com/Niko1221/Strata)'s split engine, and of how
this project began. The engines we wrote later, from scratch, have their own: `q4e` for Qwen4-35B-A3B and several conversations at once in [Q4E.md](Q4E.md), `ink2` for Inkling 2 Mini in
[INKLING2.md](INKLING2.md), `mg` for Muse Glimmer 1.5 in [engine-mg](../engine-mg/README.md), `m5n` for Mistral 5 Nano in
[engine-m5n](../engine-m5n/README.md), `ds4` for DeepSeek V4 Flash and V4.1 Flash in [engine-ds4](../engine-ds4/README.md) and `hy41` for
Hy4.1 flash in [engine-hy41](../engine-hy41/README.md).

Strata's all-cards split engine (from sFNX) is written for Ampere and newer NVIDIA cards and for AMD RDNA. It does not
build for sm_60: the Tesla P100 has no `dp4a`, no `__nanosleep`, no tensor cores, and its FP16 is fast only through
paired `HFMA2` instructions. Before this engine our two P100 ran Strata 0.2.9's layer-split engine with our own P100
kernels (about 47-55 tok/s fresh, 620-650 tok/s long reads), where one card waits while the other works. This engine gives
each card half of every layer, so both read their weights at once.

The port started on 5 November 2026 from Strata v0.2.10 and went into our production on 6 November. Each step below
was measured in an A/B round (`splitNN`) against the build before and, unless marked lossy, checked to give the same bits
(first-token logits KL 0, identical answers at temperature 0). Dates are 2026, times CET; the hashes are the first
digits of each binary's SHA-256.

| Date | Build | Change | Effect |
|---|---|---|---|
| 5-6 Nov | `f0f40dca` | The port: `p100_compat.h` (dp4a through `vmad`, no `nanosleep`); P100 expert kernels for prompts (`p100_moe.cu`, `p100_iq_gemm.cuh`: FP16 tiles) and for writing (`p100_moe_rows.cuh`: a row kernel); P100 attention for prompts (`p100_attn.cuh`); the lookup table locked in RAM; the arena (K/V pages borrow expert slots, up to 524,544 positions); copies of missing experts beside the row kernels; reads of up to 144 tokens through windows; checkpoints every 16,384 rows; YaRN to 512k | in production from 6 Nov 05:30 |
| 6 Nov | `a7a7f0a8` | `logit_bias` (our chat app sends a list that bans foreign scripts) | |
| 6 Nov | `93b71b1f` | next-layer prefetch (`FNX_PREFETCH`), `FNX_ROUTE_PRIOR` (lossy) | edit py 91.0 → 106.9, md 98.5 → 109.8, fresh 63.4 → 65.1 (with λ 0.15) |
| 6 Nov | `a2b6f771` | GDN recurrence kernel with a warp per part (the kernel 2.0-3.4x faster); rows per warp in the dense int8 products by window size | fresh 65.3 → 70.9 (+8.5 %), edits +4.3 % (λ 0.15) |
| 7 Nov | `a381cc7c`, `333ecfe5` | control vectors (`FNX_CVEC`); IQ2_XXS and IQ1_M kernels for ISTA's IQ2_XS file | IQ2_XS: fresh 65.4, edit py 105.5, md 108.5 |
| 9 Nov | `6f47ed0f` | each copied expert's blocks wait only for its own copy (`FNX_DMA_SPLIT=2`) | edits +2-3 % |
| 10 Nov | `e35054e3` | the prompt expert kernel tuned for small jobs (`FNX_PF_JOBV=3`) | long read 714 → 839 (+17.6 %) |
| 10 Nov | `8be80815` | `hc` reads without needless conversions, attention-selection scores in tiles, small launches folded together | long read 838 → 879, fresh +1.6 % |
| 11 Nov | `c16e3b6d` | attention selection: a lower bound first, then work on candidates only (`FNX_QSA_SEL`) | reads deep in the context (279k → 505k) +14.2 % |
| 11 Nov | `1882468e` | crash fix: the conversation cache picked a conversation or checkpoint by an index that parking the current one had just moved (a `segfault` in `load_state`, 9 times since 9 Nov) | |
| 11 Nov | `b1438fe1` | the prompt path stages every missing expert of a layer instead of reading some across PCIe; next-step loads ahead in the expert kernel; 64-row tiles for `down` (`FNX_PF_JOBV=6`, `FNX_PF_STAGE_ALL`, `FNX_PF_PREP`) | long read 835 → 906 (+8.5 %), medium reads +6-8 % |
| 12 Nov | `2ef67b0e` | the byte dot product in one of three exact forms (`vmad`, `prmt`+`xmad`, the compiler's), chosen per kernel and window size | edits +3.3 %, fresh +0.7 % |
| 12 Nov | `5ef3a6ae` | the prompt expert kernel with two weight buffers (`FNX_PF_JOBV=7`); also the code of two router and `hc` ideas that gave nothing (off) | long read +0.6 %; the first release |
| 12 Nov | `bf9c7f1f` | each card reads `hc` only for its own rows of a prompt pass and the cards trade the mixed rows (`FNX_PF_SP`) | long read 920 → 961 (+4.4 %), deep +4.8 %, medium reads from 36k +3.7-4.5 % |
| 13 Nov | **`c213636c`** | P100 kernels for UD-Q4_K_XL's expert types (Q4_K, Q5_K, Q5_1, Q8_0) and `FNX_SH_IN`; the 64 GB mode (`FNX_PLE_RAM`, `FNX_EXPERT_DYN_GIB`, written in this repository); two RAM placement ideas that gave nothing (`FNX_NUMA_EXPERTS`, `FNX_PLE_WARM`, off) | UD-Q4_K_XL: a 36k read 146 → 722-905 tok/s, fresh writing 52.6; IQ3_S unchanged; the first UD-Q4_K_XL release |
| 13 Nov | `c213636c` | UD-Q4_K_XL settings only: a 512k profile (`FNX_EXPERT_DYN_GIB=18`: the K/V pool borrows up to 7.6 GiB of expert slots a card), the 256k one with the same 18, and 2 guessed experts a row in the next-layer copies (`FNX_PREFETCH_WANT=2`, was 6) | UD-Q4_K_XL in the benchmark: fresh 41.4 → 50.3, edits 45.3 / 43.9 → 62.6 / 63.5, long read 726 → 765, the picture's first answer 48.4 → 4.2 s (512k); reads to 501k tokens at 737 tok/s |
| 13 Nov | **`40ef6d53`** | `FNX_EXPERT_MASK`: the router picks only from the experts ISTA-DASLab's Coder release keeps (256 of 512 a layer), on either file's own weights; unset, the same bits as `bf9c7f1f` (KL 0, 27 of 27) | lossy by design. IQ3_S at λ 0.15: fresh 68.8 → 75.2, edit py 117-119 → 130-131, long read 943 → 979; UD-Q4_K_XL at λ 0.15: fresh 55.3 → 60.9, edit py 77.5 → 111; **this release** (GUIDE.md, "Coder") |
| 13 Nov | `c213636c` | UD-Q4_K_XL settings only: the MTP draft layer's experts as Q4_0 from the BF16 tensors (`FNX_MTP_EXPERTS=q4_0`, `scripts/mtp_q4.py`) instead of Strata's 2-bit file, the same VRAM; the same answers token for token | fresh writing 46.99 -> 51.84 (+10.3 %) at `FNX_ROUTE_PRIOR=0`, edits equal; IQ3_S +1 % (kept on 2-bit) |
| 14 Nov | `1949d99c` | Edge0-145B (`FNX_LATENT`, `edge0_patch.py` to `edge0_patch4.py`): the latent experts, D/U and group labels mapped beside the skeleton GGUF; an NVFP4 type in the P100 kernels for writing and for prompts (64-value blocks, four UE4M3 scales, the E2M1 table; the scales divided by 16 so that FP16 sums cannot overflow, the experts' tail scales times 16); the latent branch in writing and in both prompt variants (D, the experts on row `t * 8 + group`, `z`, U into the ring's sum); D and U whole on each card. 512k did not fit (about 100 MiB of VRAM left), 256k did | Edge0 at 256k: fresh 44.9, edits 56.3 / 56.5, a 36k read 575; a layer recomputed in NumPy (FP64) from the engine's own inputs: cosine 0.99990 |
| 15 Nov | `de45a5b6` | Edge0 settings only: `FNX_EXPERT_RAM_GIB` 36 → 31.5. At 36 only 4,603 experts were on the cards (Flash-Next IQ3_S: about 10,000) and the rest of the VRAM went to K/V pages a 256k context never needs | fresh 44.9 → 50.7, edits 56 → 81-84; reading unchanged |
| 15 Nov | **`f6088fde`** | Edge0: D and U by group across the cards (`FNX_LAT_SPLIT`, `edge0_patch6.py`): 1.74 GiB a card less, two exchanges more a layer. The prompt path's FFN half runs in three passes over the cards when it is on, each pass ending at an exchange's wait: the prompt path queues the cards one after the other from one host thread, and a kernel's first launch can wait for the whole context (CUDA 12 loads modules lazily), so a wait queued before the other card's send hung the first try in the prompt warm-up | at 512k with `FNX_EXPERT_RAM_GIB=28` (9,041 experts on the cards): fresh 54.9, edits 94.5 / 98.4, a 36k read 657.8 (+14 %), 512k fits; with `FNX_LATENT` unset the same bits as `c213636c` (KL 0, 18 of 18); **this release** (GUIDE.md, "Edge0-145B") |
| 16 Nov | `6ccc87af` | UD-Q4_K_XL only, no source file changed: prompt-path jobs of 96 rows instead of 64 (a build option, `PF_JOB=96 bash build.sh`; the P100 job kernels work on two tiles of 48 rows, and a 64-row job left a third of them empty) and `FNX_PF_JOBV=6` in its profiles (7 came with the IQ3_S profile and had not been measured for Q4_K and Q5_1) | a 36k read in our chain 736.0 → 864.3 (96 rows) → 976.4 tok/s (mode 6; +32.7 %), medium reads +7-20 %, writing unchanged, the same bits (KL 0, 27 of 27). In the benchmark the cold long read 765 → 795 (it waits for the disk), the warm one 901 → 929, medium reads +5-9 %; this release's sources of then built with `PF_JOB=96` (`e56c3f60`) gave `6ccc87af`'s logits in 29 of 29 requests (GUIDE.md, "Unsloth's UD-Q4_K_XL") |
| 17 Nov | `e56c3f60`, `36409ddc` | Edge0-145B and IQ3_S, no source file changed: 96-row jobs for them too. `e56c3f60` is this release's sources of then (before 18 Nov's switch) at 96 rows, with `FNX_PF_JOBV=6` in Edge0's profile; `36409ddc` is our IQ3_S production engine's sources (`bf9c7f1f`) at 96 rows, with mode 7 kept (6 read at 1003.1 against 1005.0). `build.sh` builds 96 rows by default from here on (`PF_JOB=64` for the earlier build) | a 36k read in our chain: Edge0 668.1 → 686.1 (96 rows) → 689.3 tok/s (mode 6; +3.2 %), IQ3_S 954.8 → 1005.0 (+5.3 %); medium reads +2.5-3.4 % and +1-5 %; writing unchanged, the same bits (KL 0, 27 of 27 each). In the benchmark IQ3_S's cold long read 954 → 1,012 (the 64 GB mode 768 → 807), Edge0's 669 → 691 (GUIDE.md, "Our numbers", "Edge0-145B") |
| 18 Nov | `f28228d1` | UD-Q4_K_XL only. A switch, `FNX_MTP_NORM_STREAMS` (`mtp_norm_patch.py`; the idea from the Colibri engine's notes): the RMS norm of the MTP draft layer's source takes each of a row's four hyper-connection streams on its own instead of the four as one vector. Only the drafts change, which the model checks; unset, the engine makes the same calls as before. And settings: `FNX_EXPERT_RAM_GIB` 52.5 → 52.071 and `FNX_EXPERT_DYN_GIB` 18 → 18.430, so the K/V pool keeps 153 pages of its own instead of 305 and each card has 150 expert slots more; the pool borrows slots from 29.4k positions on, before from 58.5k. `f28228d1` is `6ccc87af`'s sources with the patch, 96 rows; `e56c3f60`'s sources with it (those in `engine/` now) were compiled on 17 Nov as `a7717235`, which has not run in a round | against `6ccc87af` with 52.5 and 18, old and new in the same test window (the 512k profile): fresh writing 51.75 → 53.45 tok/s (+3.3 %), edits equal (py) and +1.6 % (md), writing after a 36k read 43.1 → 45.9 and 45.7 → 47.5, reads of 36k to 501k tokens 1.3-3.2 % faster in one pair of loads (`n18g1`); writing at a depth of 58.5k −1.7 to −4.3 %; reading equal once the lookup table is in the page cache; the same first tokens (KL 0) in 81 of 81, 17 of 17 and 7 of 7 requests (GUIDE.md, "Unsloth's UD-Q4_K_XL") |
| 18-19 Nov | `fa2b8f86` | No source file changed in this repository: the **fast UD-Q4_K_XL** profile, lossy on purpose (`setup.sh --model q4_k_xl --fast`): the Coder mask, `FNX_ROUTE_PRIOR=1.0` and `FNX_ONEHOP=2` on the 512k profile. Measured on `engine/`'s sources (`a7717235`) plus our CPU-experts patch, which we do not publish (its switch was off in the profile we kept; on, it was slower) | against the exact profile in the same test window: fresh writing 52.3 → 73.9 tok/s, edit py 60.2 → 125.1, writing code 50.8 → 85.6, a 36k read 963 → 1,007; our 45 functions, 26 edits and 16 English questions came out as with the exact profile; answers worded differently (first-token KL about 2) and Slovenian instructions sometimes ignored (GUIDE.md, "Fast UD-Q4_K_XL") |
| 19 Nov | `4b5107bf` | The **32 GB mode** of the fast UD-Q4_K_XL (`setup.sh --model q4_k_xl --fast --ram 32`) in an engine of its own (`build.sh --32g`: `engine-32g/`'s two patches on a copy of `engine/`, whose files do not change): `FNX_SSD_EXPERTS` (no expert pinned in RAM; misses read from the model files by each card's copier and its readers, a prompt's layers two ahead into a ring) and `FNX_SSD_RAM_GIB` (a page-locked RAM tier exclusive with the cards: a plan records what it evicts, `ExpertCache::prev`, and the copier copies that expert down before the slot is written; warmed at the load, given the prompt slots' experts, read by the prompt path). `e56c3f60`'s sources with `FNX_MTP_NORM_STREAMS` (`a7717235`) plus these, after earlier builds the same day: without the tier every miss came from the files, and a first tier gave up held experts while it still had empty slots | in a 28 GiB memory cgroup without swap on our 96 GB server, against the fast profile with every expert pinned in the same session: fresh writing 69.9 → 68.2 tok/s, edits 125.4 / 123.8 → 121.3 / 121.7, a 36k read 909 → 770, writing after it 72.9 → 56.9; 45 of 45 functions, 16 of 16 English questions; at most 21.7 GiB page-locked (19 GiB of it the tier). Without the tier fresh writing ran at 16 tok/s under the same limit, with the first tier at 34-40 (GUIDE.md, "32 GB of RAM") |
| 19 Nov (evening) | `3d1c17ba` | The **exact UD-Q4_K_XL's 64 GB mode** (`setup.sh --model q4_k_xl --ram 64`) on the low-RAM engine, with three more patches in `engine-32g/`. `ssd3_patch.py` (rewritten): the RAM tier sized by need at the warm fill (each expert size its experts out of a slot and 64 more, scaled down alike under the cap; before, the shares went by the layers' bytes and the exact profile's largest size class got none, so its every miss came from the files), CLOCK bounded, the coldest warmed into the first slots unmarked (the first prompt pass after a load had evicted the hottest), a prompt pass's tier reads unmarked, and the copier no longer waiting for the other copy stream on the host (an event on the card). `ssd3f_patch.py`: the K/V pool's borrowed arena slots' experts go into the tier, and slots given back are filled from it. `ssd3g_patch.py`: the copies down in two parts, gate\|up first, each with its own event | the exact profile in a 58 GiB memory cgroup (tier 25 GiB a card): fresh writing 30.8 → 35.2 (the tier by need) → 37.6 tok/s (the copies down in two parts), edits 39.4 / 42.8 → 43.1 / 46.8; the same first-token logits as the 96 GB profile in 27 of 27 and 19 of 19 requests (KL 0); at 510k tokens 368 tok/s reading and 23.5 writing. The 32 GB mode on it: about the same speeds (fresh 67.1, edits 124.3 / 125.3, a 36k read 754, writing after it 63.6), 45 of 45 functions and 16 of 16 English questions, 2.2 GiB less page-locked RAM (GUIDE.md, "UD-Q4_K_XL on 64 GB" and "32 GB of RAM") |
| 30 Nov | `ab1fe1e2` | UD-Q4_K_XL only, three switches, all off when unset. `FNX_CLOCK_K` (`gclock_patch.py`): the expert cache's CLOCK counts a slot's uses up to K; 3 in the templates. `FNX_QSA_STAGE` (`qsa_stage_patch.py`): windows of up to 4 rows score the attention selection with the keys staged in shared memory, the same sums in the same order; 1 in the templates. `FNX_NUMA_RING` (`numa_ring_patch.py`): the cards' exchange buffers on their own CPU's memory, off (no gain). And settings: `FNX_EXPERT_DYN_GIB` 18.430 → 20.16 beside `FNX_EXPERT_RAM_GIB` 52.071 → 51.571, so every expert on the cards takes part in the cache. `ab1fe1e2` is `f28228d1`'s sources with the three patches; this repository's `engine/` with them gave the same first-token logits | against `f28228d1` with its settings, in turn K P K P at 185 W a card (round `fnkoncna`, the 512k profile): edits 61.5 → 67.6 / 64.6 → 71.5 tok/s (+9.9 / +10.6 %), writing after reads of 39k / 134k / 284k / 510k tokens +4.1 / +6.8 / +8.0 / +10.8 % (510k: 34.2 → 37.9), fresh writing 54.7 → 55.5 (in the noise), reads the same; the same first tokens (KL 0) in 23 of 23 requests; 1.2 GiB more page-locked RAM (GUIDE.md, "Faster writing for UD-Q4_K_XL") |
| 30 Nov (later) | `2ac39cf3` | UD-Q4_K_XL only, no switch new: Keoian's `FNX_DRAFT_STOP_ISO` (#13, in `engine/` since 29 Nov) on in the two templates with its tables `engine/data/stop_iso_flash_next_ud_q4_k_xl.txt`. `2ac39cf3` is `ab1fe1e2`'s sources with #13's `session.cpp` and `stop_iso.hpp` (byte for byte this repository's); `fill_profile.py` leaves the switch out for the modes not measured with it | against `ab1fe1e2` with the same settings, in turn C P C P at 125 W a card (the 512k profile): fresh writing 56.0 → 57.4 (+2.5 %), Koda's / Klepet's sampling +3.6 / +3.1 %, writing after reads of 39k / 134k / 284k / 510k tokens +3.7 / +5.5 / +6.6 / +4.3 %, edits py +1.5 % / md the same; the same first tokens (KL 0) in 45 of 45 requests and the same greedy answers (GUIDE.md, "Keoian's learned stop rule, on by default") |
| 1 Dec | `85cb5642` | UD-Q4_K_XL only, one switch, off when unset. `FNX_PF_STAGE_USED` (`fk1_patch.py`): a staged read of one chunk with fewer tokens copies in, after each layer's router, only the experts its tokens picked; 768 in the templates. `85cb5642` is `2ac39cf3`'s sources with this change in `prefill.cu` (in this repository's `prefill.cu` it adds one more of the passes Edge0's `FNX_LAT_SPLIT` uses, and stays off with `FNX_LATENT`); `fill_profile.py` leaves the switch out for the modes not measured with it | against `2ac39cf3` at 125 W a card (the 512k profile): reads of 404 / 512 / 640 new tokens 20.5 / 13.2 / 6.4 % faster, 704 +0.7 %, 768 −2.8 % (hence 768), the same tokens and first-token logits in 31 of 31 reads; writing in turn P K P K +0.5 % (the same), the same first tokens (KL 0) in 42 of 42 requests, greedy 6 of 6, sampled with a fixed seed 9 of 9 (GUIDE.md, "Short reads copy only the experts they pick") |

## Tried and dropped

Kept in the code where it was cheap, off by default (see [SWITCHES.md](SWITCHES.md)):

- `hc` on 80 blocks for 56 SMs (stuck at the grid barrier) or two blocks per SM (slower); `hc` with f16 dots (fresh −7 %).
- Overlapping copies with compute at every window size (no gain at 2 rows); FP16 weights on the fly when writing (not faster).
- The router with plans per 32 slots, ballot-numbered jobs, 2 or 4 rows per warp, priority streams, another launch order:
  the same bits, no gain in the engine (the router is not on the critical path).
- Dense products in half precision for wide windows (`FNX_DENSE_H`): +0.4 % at most.
- The `xmad` dot product everywhere (fresh −1.9 %: kernels that cross a register step lose occupancy) and in the IQ3_S
  writing kernels (no gain: those are memory-bound).
- Smaller row-kernel blocks, more lanes per row in phase 2, weights past L1, a routing memory for edits: none faster in the
  engine (edits waited for copies; the memory guessed only 27 % right).
- LRU or LFU instead of CLOCK for the expert slots (simulated: 5 % fewer copies), other pool splits, an expert profile
  learned from our own use (slower at the start), refilling the lent slots after a read.
- Huge pages for the lookup table (load 309 s), NUMA placement of RAM (both cards read either CPU's memory at 11.9 GB/s),
  the `performance` governor, C-states off, a higher power limit (+1-1.5 % long reads at 250 W).
- Strata's one-hop sum (`FNX_ONEHOP=2`): +1.4 %, but different last bits.
- For UD-Q4_K_XL: more next-layer copies (9 a row: edits −20 %), half-size staging buffers to save 2 GiB of RAM (reads
  −19-33 %), 384 MiB of VRAM reserve instead of 512 (nothing), shorter lookup drafts (nothing: the same copies per token),
  the GDN state snapshots shrunk for windows of 8 rows (the prompt path borrows that block as its scratch).
- For Edge0: D and U while writing on the P100 row kernel instead of the dense int8 product (`edge0_patch5.py`, not in this
  release): fresh writing 44.9 → 36.1. The row kernel gives each row one thread or a few, which reads D's and U's long rows
  (2,560 and 14,336 values) poorly; the dense product's loads are coalesced. The profile we read it from counted the
  experts' copies in the same phases as D and U.

## The patch scripts

`history/patches/` holds the scripts of the last steps (11-17 Nov) as they were run on our build machine. They edit the
development tree in place and name its paths, so they will not run elsewhere, and their changes are already in `engine/`.
`gen_iq3s_x.sh` there is the original of `scripts/gen_iq3s_x.sh`. The full change against Strata is
[upstream-v0.2.10.diff](upstream-v0.2.10.diff).

## Our prepared files

SHA-256 of the files our production uses, to compare with what Strata's tools give you (GUIDE.md, "Prepare the model files").
Ours were made on 21 Oct 2026 with an older Strata.

| File | SHA-256 |
|---|---|
| `mtp-rt/dense.bin` | `c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a` |
| `mtp-rt/dense.txt` | `991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd` |
| `mtp-rt/experts.bin` | `09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f` |
| `mtp-rt/experts-q4_0.bin` (13 Nov, `scripts/mtp_q4.py`) | `2775490f13a29eb36868b96b727d4b3c901e7de7d75e0952477d87851a7a2829` |
| `tokenizer/chat_template.jinja` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |
| `tokenizer/merges.txt` | `4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332` |
| `tokenizer/tokenizer.json` | `c0bd435efbc6c3b28964b47999afe16c4ad268c7c7c4e8cb3af410796a6f30bf` |
| `tokenizer/token_type.json` | `5088c8c298fc06af8382ddb3b76c888703ac2634e82263b97eedcc2ad202738b` |
| `tokenizer/vocab.json` | `4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4` |
| `engine/data/draft_vocab_sl.bin` (shipped) | `3e3fa1a67d8dbe0989ff682758eb9467ee827174ab3471086b6794b81e50620b` |

## Older news

The README's news in full, as they were written: the numbers are those of their day. The pictures that went with
some of them are in [INKLING2.md](INKLING2.md) and in the repository's history.

- **31 Dec 2026 (evening):** ⚡ **Qwen4-35B-A3B on q4e stops reading the same prompt again, and the cards encode its pictures.** Strata's server, two P100 at 125 W (185 W during long reads), against the build of 30 December.
  - **Prompts that go back.** Most of the model's layers are recurrent, so the engine can go back in a conversation only to a place where it saved their states. A prompt had one, right before its last token, and one every 65,536 tokens. A program that changed the
    last few tokens had everything read again: an assistant on our server did it with each of its steps, 41,000 tokens and 17 s. Now the states are saved before the opening of the reply and at points along the read, 4,096 tokens apart near the end and farther
    apart behind. That assistant's next step begins after 0.31-0.34 s, a chat app's next question with the time in it after 0.4-0.6 s (~4), the next question on a 27,000-token document after 1.4-1.8 s (~14).
  - **Instructions read once.** With `"auto_pin": true` the server marks a system prompt with its tools as a shared prefix (stein3's `pin=`, [#54](https://github.com/Megla123/Scream-P100/pull/54)), and the engine keeps several of them instead of one. A new conversation behind
    22,500 tokens of instructions begins after 0.19 s instead of 9-10.
  - **A full pool gives up what is cheapest to read again.** It used to throw out older forms of the conversation it was parking, the very places a prompt goes back to.
  - **Pictures on the cards** (`src/q4e_vit.cu`): 640 × 480 in 0.21 s instead of 5.1 on our 16 cores, a screenshot of 1280 × 800 in 0.84-0.90 s instead of 24, the same bits on one card as on two, and several hundred times closer to double precision than the CPU's encoder. The weights stay in RAM and the
    encoder works in the memory that a prompt's chunk uses, so the K/V cache loses nothing. A picture goes in between two windows of another chat's reply. `strata-vision` on the CPU stands by, and other cards still use it.
  - **Repaired:** since 10 December a short new prompt read in an extra slot that a longer conversation had just left went on from that conversation's recurrent states. It took the four-chat config and a very long conversation being written in slot 0.
  - The kernels that read and write text are the ones from before. Pull, rebuild, run `setup.sh` again; a config from before needs [a few lines](Q4E.md#pictures). [How it works](Q4E.md#a-prompt-that-goes-back-31-dec-2026).
- **31 Dec 2026:** 🤝 **Two contributions merged, and reports from other cards.**
  - **q4e with 64 GB of RAM or less** (willtejeda, [#134](https://github.com/Megla123/Scream-P100/pull/134)): while the weights are read, the kernel moved part of the token table into swap, and nothing said so. `setup.sh` now has the table page-locked on such machines.
    Two P100 with 48 GB: q4e had 5.9 GB in swap and now 0.5, the first 20k prompt after a start 817 -> 1,266 tok/s, a story 187 -> 218. The same bits. A config from before needs the line by hand
    ([how](Q4E.md#parked-conversations)).
  - **Newer Linux** (guylain-lavoie, [#136](https://github.com/Megla123/Scream-P100/pull/136)): with glibc 2.41 (Debian 13) CUDA 12.8 does not compile. q4e's build has had a way around that since 27 Dec; now the builds of Mistral, Glimmer, Hy4.1, DeepSeek and Inkling
    have it, too. Where the compiler works without it, nothing changes. We compiled the sources of all five with the new flags on Ubuntu 24.04; on Debian 13 the contributor ran the check and the host files, and nobody has
    reported a whole build there yet. Flash-Next's own build (`build.sh`) and the picture encoders do not have it.
  - **404 Engine's launch for the experts on P40, Titan Xp and P5000** (from spamferkel's numbers, [#131](https://github.com/Megla123/Scream-P100/issues/131)): it added in f16 for every weight of a Q6_K matrix, which these cards do at 1/64 of the f32 rate. Now it adds in f32
    there, to the same bits; the P100's code is the one from before. Not measured on a card yet ([more](Q4E.md#tesla-p40-sm_61-24-gb-cards)).
  - **Reports:** Mistral 5 Nano's build of 31 Dec on two Titan Xp (dexmac221) and on two P40 (spamferkel; both [#81](https://github.com/Megla123/Scream-P100/issues/81), [numbers](../engine-m5n/README.md#other-cards)), q4e's new switches on two P40 without peer access (spamferkel), and two forks that run
    q4e and m5n on V100 ([#135](https://github.com/Megla123/Scream-P100/issues/135), [#137](https://github.com/Megla123/Scream-P100/issues/137)).
- **30 Dec 2026 (afternoon and evening):** 🤝 **Seven contributions merged.**
  - **q4e without P2P** (spamferkel, [#129](https://github.com/Megla123/Scream-P100/pull/129)): the 4-bit head that came with 404 Engine's kernels wrote into the other card's memory, so where the cards cannot reach each other the engine ended at its first token
    ([#128](https://github.com/Megla123/Scream-P100/issues/128)). It stays off there now. With the exchange through host memory our two cards wrote the same 23 texts as card to card.
    The machine it was reported from runs it again too, at 160 to 196 tok/s.
  - **404 Engine's kernels on two Titan Xp** (dexmac221, [#130](https://github.com/Megla123/Scream-P100/pull/130)): the 56 blocks of `joint` wait for each other and GP102 has 30 SMs, so there two of them share one. Inside the engine, the same bits: a story 135.5 -> 153.7 tok/s,
    code 159.0 -> 185.2; 153 through the server ([the switches](Q4E.md#titan-xp-sm_61-12-gb-cards)).
  - **A token table that does not fit in RAM** (willtejeda, [#133](https://github.com/Megla123/Scream-P100/pull/133)): with `Q4E_TABLES_RAM=0` the rows of a window or a chunk are asked for together and without read-ahead. Two P100, 48 GB of RAM, a Q8_0 table of 21.8 GB on a
    SATA SSD: new text 39-89 -> 169-293 tok/s, a first read of 38.8k tokens ~390 -> ~1,410. The same bits.
  - **Reading over a narrow link** (willtejeda, [#132](https://github.com/Megla123/Scream-P100/pull/132)): `Q4E_PF_XHALF=2` sends the read's exchange in f16. Two P100, one of them on x4: a 30.8k prompt 1,476 -> 1,847 tok/s. Opt-in, for the bits change
    ([how near they stay](Q4E.md#cards-on-a-narrow-link-the-reads-exchange-in-f16-30-dec-2026)).
  - **The UD-Q4_K_XL that Unsloth serves now** (sbendhiba, [#127](https://github.com/Megla123/Scream-P100/pull/127)): its token table is Q8_0 instead of IQ4_NL, and q4e's token step on the cards did not know that type, so it went back to the processor, without a
    word. Now it stays on the cards, with the same bits. `setup.sh` still downloads the file of 7 Dec.
  - **DeepSeek's conversations on disk** (dexmac221, [#126](https://github.com/Megla123/Scream-P100/pull/126)): `DS4_PARK_DIR`. After a restart of the engine the next turn of a conversation of 69,586 tokens waits 2.95 s instead of 90.2 (RTX 4070 + RTX 3060). Our repair on top: when
    `DS4_PARK_MIB` had no room for two conversations, the one on disk was never read back, because the one just parked still held its memory.
  - **Glimmer over midnight** (Keoian, [#125](https://github.com/Megla123/Scream-P100/pull/125)): the template prints today's date at the top of every prompt, so the first request after midnight read the whole conversation again. With `MG_DATES=1` a
    conversation keeps the date it began with, and each new user turn carries the time it arrived, in the template's own format. On two P100 the first turn after midnight reused 7,615 of its 7,689 tokens. Off by default.
  - We ran #126 on two small random models on one GTX 1660, compared every P100 kernel of the four q4e changes with the ones before, and ran #125's dates with a clock of our own. The speeds are the contributors'.
- **31 Dec 2026:** 🐧 **Hy4.1 flash writes up to 10 % faster at the same 125 W.** Server, two P100, two Xeon Bronze 3106, context 256k, greedy, replies of up to 400 tokens, against the build of 25 December in the same night: a file edited 68.1 -> **75.0 tok/s**,
  a maths task 58.6 -> **63.1**, a web page 58.6 -> **61.5**, prose 42.9 -> **44.2**, code 47.6 -> **48.0**, two replies after a document of 31,895 tokens 41 / 45 -> **41 / 46**. Prompts are read as fast as before.
  - **Fewer launches**, after an idea of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine) 🙏: the attention of a window of up to four tokens takes three launches and one beside them, and what lies between two layers' experts one on either side. The blocks stay
    on the card, take the next step's weights into their registers and only then wait for its input. The kernels are ours (`src/hy41_chain.cuh`, `src/hy41_turn.cuh`).
  - **The processors read ahead.** While a layer's attention runs, up to 9 of the experts it will probably pick and that are not in VRAM come from the RAM into the processors' caches: 36 us for a half from there, 53 to 60 from the RAM. The layer's own router guesses them;
    a matrix learned for it guesses better, and the speeds above are with ours in use. It has 129 MB and is not in the repository; [making one](../engine-hy41/README.md#a-better-guess-optional) takes about ten minutes. Copies over PCIe by the same guess no longer pay.
  - **A thread that Linux takes away holds up nobody.** Each computes into memory of its own, and who has nothing left to do repeats what is overdue: the waits of 2 to 60 ms are gone. No 512-bit register anywhere, not even in a `memcpy`: one such instruction
    holds a core of these Xeons at 0.8 GHz instead of 1.3 for 0.7 ms.
  - **The engine's first thread starts on card 0's processor.** The driver takes its own page-locked memory from wherever that thread happens to run, and a start on the other one cost 3 to 5 %.
  - **Windows of five to eight tokens cost more than the rule for the drafts thought**, for they read the dense matrices twice: some file edits and web pages had strayed into them and stayed there.
  - **What did not help:** a second guess before the experts of the layer before, other rules for the number of drafts, table lookups or a hand-written loop for the processors.
  - The wall of this machine is the processors' RAM: in a window of four tokens the missing experts' way out of it is about half of the time. The logits are as close to the NumPy reference as before: mean KL 0.0087 to 0.0123 in windows and 0.0118 as one chunk ([guide](../engine-hy41/README.md)).
- **31 Dec 2026:** 🌀 **Mistral 5 Nano writes another 14 % faster at the same 125 W: the processors compute the experts that the cards miss.** Server, two P100, two Xeon Bronze 3106, context 512k, the same prompts as on 30 Dec: new code 153 / 156 ->
  **170 / 174 tok/s**, prose 119 / 133 -> **136 / 149**, another language 131 / 132 -> **143 / 143**, a file edited 185 / 174 -> **221 / 210**, a summary right after ~10,000 tokens 105 / 106 -> **121 / 127**; three replies after 224k and 466k tokens 107 and 100 ->
  **125 and 102**. All 360 logit vectors of our reading test and the logits of every written token (240 each behind 40, 1,000, 1,990 and 6,000 tokens, in windows of 1 to 4, over the bus and by the processors) are the ones of the build before, bit for bit; the four runs through the host's memory (`M5N_XCHG=host`, no P2P) as well. A 223,996-token document is read in 152 s (157 on 28 Dec).
    - **The experts that are not in VRAM.** One that a window missed came over PCIe, ~180 us after the router had picked it, and the cards stood still for 12 to 21 % of a window, a good part of it for them. Now five threads a card compute it from the RAM it lies in, in 52-62 us, with the card's chains
      of products, its tree of sums and its tanh. On 29 Dec the processors had done this *instead of* the bus and had won nothing: the picks came too late, and copies in the same RAM slowed them down.
    - **Why a processor was three times as slow after some starts.** When RAM is short Linux clears the "accessed" marks of all pages, also of page-locked ones, and takes the shared pages of `cudaHostAlloc` out of the page table. A core pays 1-2 us for each page it reads then,
      400 of them an expert's half. The experts now lie in private pages of our own, locked before they are written. Loading is faster as well.
    - **Fewer launches.** A MoE block's first four and last three are one each, GDP's recurrence and its output product as well, and the attention of a window is computed for all its tokens at once, in long conversations and in short ones.
    - **What did not help:** an expert's UP and DOWN in one launch (eight forms), less than 128 KB of code in every block, 2 MB pages.
    - Without AVX-512, or with fewer than eight cores a card, the missing experts go over PCIe as before (`M5N_CPU=0` does the same). [How it works](../engine-m5n/README.md#how-it-works).
- **30 Dec 2026:** 🔆 **Muse Glimmer 1.5 writes 18 % faster at the same 125 W, after ideas of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine).** Two P100, 16 prompts that had no part in the
  tuning: 84.5 -> **100.1 tok/s** on average (the slowest 54 -> 65, the fastest 116 -> 146), without drafts 52 -> **59**. Through the server new code 118 -> **139**, a file edit 162 -> **196**. Reading is the same, to the bit.
    - **From 404 Engine:** the next weights are asked for before the present ones are multiplied; fewer launches (8 a layer instead of 11), with no more code a window than an SM keeps; and the noise a sampled reply
      shares with its drafts, which is their file. The kernels are written anew, for this model is dense and has other layers.
    - **Ours:** a window's attention in one launch instead of four, half the bytes between the cards (15-bit integers under a common power of two), one f16 chain a sub-block of weights, the drafter through the same kernels.
    - **As close to llama.cpp as before:** a mean KL of 0.0017 over 106 places of three texts (0.0016 with the kernels of 22 Dec), the same most likely token at 103 of them (104). The last bits are other ones: 5 of 16 greedy
      replies are the old ones to the last letter, the rest part from them between tokens 66 and 303. With drafts and without them the tokens are the same, and a token's bits do not depend on its window.
    - A card with fewer than 56 SMs (Quadro P5000) keeps the launches of 22 Dec; `MG_NW=0` brings them back on a P100.
    - [How it works](../engine-mg/README.md#writing-after-404-engines-ideas-30-dec-2026), [what is whose](../NOTICE.md). Thank you, **Junk GPU Lab**!
- **30 Dec 2026:** 🌀 **Mistral 5 Nano writes 11 % faster at the same 125 W, with what we learned from Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine).** Server, two P100, context 512k: new code 138 / 140 ->
  **153 / 156 tok/s**, prose 111 / 127 -> 119 / 133, another language 122 / 124 -> 131 / 132, a file edited 164 / 163 -> **185 / 174**, 16 sampled replies +11 % on average. Every greedy reply and all 360 logit vectors of our test are the same
  as before; a sampled reply has other words for the same seed. Reading stays at 1,700. Half of this model's experts are in RAM and its layers are others, so no kernel of 404 Engine fits here, but their ideas do:
    - **From 404 Engine, written anew for this model:** the next round's weights asked for before this round's are multiplied, 32 rows of an expert in one warp, GDP's recurrence in one launch, a router that sorts instead of
      searching, no more kernel code a layer than an SM keeps (128 KB), a handover without a common wait. And the noise a sampled reply shares with its drafts, which is their file: 59 % of the first drafts stand instead of 54.
    - **Ours:** the expert half that leaves the VRAM is the one with the lowest share of the recent picks, not the one unused for the longest time; and a better rule for how many drafts go into a window.
    - [How it works](../engine-m5n/README.md#how-it-works), [what is whose](../NOTICE.md). Thank you, **Junk GPU Lab**!
- **30 Dec 2026:** ⚡ **q4e writes 1.6 to 1.8 times as fast, with the kernels of Junk GPU Lab's [404 Engine](https://github.com/junkgpulab/404-engine).** At 125 W, two P100, UD-Q4_K_XL. On 28 December **Junk GPU Lab**
  published a changed copy of our q4e (commit `462854e`) whose writing half is rewritten for the P100, with a [paper](https://zenodo.org/records/25764960) on how: one chat, 64k of context, code at 341-380 tok/s with 175 W a card.
  We brought their kernels back into q4e, MIT as they are, and made them run with everything else it does. Thank you!
    - **One chat:** fresh answers 153 -> **250 tok/s**, new programs 175 -> **312**, code edits 300 / 312 -> **357 / 360**, after a 38.8k read 128 -> **213**, at 122k 123-140 -> **201-220**, at 249k **198-211**. Sampled at 0.7 with the noise
      the drafts share with the model (theirs, too): 122-153 -> **209-291**. Reading is unchanged.
    - **Several at once:** four chats 220 -> **274** in all, four code edits 285 -> **333**, each answer bit for bit the one it gets alone.
    - **Agents that take turns** (three conversations of 55-76k tokens, ~1,000 new tokens read and 600 written a step): 6.9 -> **3.9 s a step**. A conversation that goes on is parked in 3-5 ms and one of 41k tokens is back in 67 ms (143 before): ours.
    - **The same answers:** 44 checksums of windows, long contexts and the reader without a difference, all greedy test replies the ones the kernels before wrote.
    - 80 HumanEval+ tasks, one chat, 64k: 365 tok/s in the middle at 125 W, 390 at 175 W; 404 Engine's own page gives 403 at 175 W on its machine.
    - What is whose, the switches and the way back: [Q4E.md](Q4E.md#the-writing-kernels-of-404-engine-30-dec-2026).
- **28 Dec 2026:** 🌀 **Mistral 5 Nano: the MTP head pays, and prompts are read up to 10 % faster.** At 125 W.
    - **Writing**, every reply the same to the last character. The head offers a draft only when its own certainty is worth the longer window (`M5N_MTP_SURE`), drafts from the 65,536 most common tokens
      (`M5N_MTP_TOKENS`, half the cost), and four waits between the windows are gone. Through the server, without the head -> now: new code 110 / 112 -> **138 / 140 tok/s**, prose 102 / 111 -> 111 / 127, a file edited
      157 / 155 -> 164 / 163; 16 sampled replies +20 % on average. After a 223,936-token document 91 -> **107**, after 465,811 85 -> **100**.
    - **Reading.** 33,577 tokens from empty expert slots 1,540 -> **1,700 tok/s**, 4,198 tokens 1,100 -> **1,160**, a 223,936-token document 163 -> **157 s**. The experts' DOWN walks along each pick's list of hidden units above 0
      (`M5N_LISTS`: a chunk 10.7 -> 7.5 ms), GDP computes 8 tokens at a time (`M5N_GDPB`), the cards wait less for each other (`M5N_PICKS_AHEAD`, `M5N_HTILE`, `M5N_OWN_FIRST`, `M5N_PF_PARTS`, `M5N_ROWSV`), and
      `engine-mg/tools/sassperm.py` renumbers the registers of whole kernels behind ptxas.
    - The first two change the last bits of the FP16 read. Over seven texts (57,337 positions) the loss against FP32 stays 0.0000 ± 0.0002 nats, and of 960 passwords hidden in four long documents it finds 939 (FP32: 939).
      `M5N_LISTS=0 M5N_GDPB=0` gives the earlier bits; the FP32 read keeps its own.
- **26 Dec 2026:** 🔧 **A repair of `tools/sassfix.py`: rebuild the engines that use it** (SentientSun, [#103](https://github.com/Megla123/Scream-P100/issues/103)). On sm_60 `HFMA2` and `HADD2` can read their sources many cycles after issue
  and say so with a barrier; the tool did not wait for it. A checker of our own found 2,432 such writes in q4e, 1,315 in m5n, 4,844 in mg and 3,776 in hy41, and none after the repair. A register that ptxas itself uses against the rule is now left
  alone, so most of the savings stay (m5n: 7,905 bank conflicts in its `HFMA2` kernels, 7,843 before). At 125 W the repaired m5n (33,584 tokens and 64 written) and q4e (13 prompts of 33 to 137,446 tokens, 48 written each) give the same bits as before.
  mg and hy41 have not run with it on the cards yet.
  - **q4e with several conversations and a Q8_0 draft head** (canusorn, [#105](https://github.com/Megla123/Scream-P100/issues/105)): the engine took such a head for no drafter when it built its graphs, and ended at the first request.
  - **`READ_POWER`:** an engine killed during a long read left the cards at the higher limit, and another engine started after it took that for the owner's wish. All four engines now share one marker file, so any of them sets the old limit again.
- **26 Dec 2026:** 🤝 **Seven contributions merged.**
  - **engine-ds4 without P2P** (dexmac221, [#96](https://github.com/Megla123/Scream-P100/pull/96), [#97](https://github.com/Megla123/Scream-P100/pull/97), [#99](https://github.com/Megla123/Scream-P100/pull/99)), measured on an RTX 4070 and an RTX 3060:
    the windows' exchange through page-locked RAM 27.8 -> 30.8 tok/s, the Engram rows read while the window runs 4 % more on text that is not in RAM, the Q5_K matrices at 6 bits a weight (`DS4_Q5`, off on sm_60) 31.8 -> 35.4. `DS4_ENGRAM_READERS=0` no longer stalls.
  - **engine-ds4 keeps several conversations** (dexmac221, [#102](https://github.com/Megla123/Scream-P100/pull/102)): a conversation of 79,771 tokens goes on after 0.92 s when others came in between, instead of about 108 s. We compiled all four for sm_60 and have not run them.
  - **P40 lanes for the 2,048-value rows** (spamferkel, [#91](https://github.com/Megla123/Scream-P100/pull/91)), sm_61 only. With ECC off the same cards write 14.7 % faster.
  - **q4e parks a prompt at its checkpoint** (mdepa91, [#95](https://github.com/Megla123/Scream-P100/pull/95)) when slot 0 loses it before its first token. On our cards a prompt of 60,030 tokens came back in 0.8 s; reading it had taken 30.9 s.
  - **A time limit for `mg_vis`** (Neon-Pumpkin, [#104](https://github.com/Megla123/Scream-P100/pull/104)): an encoder that hangs is stopped and starts again with the next picture.
- **25 Dec 2026:** 🤝 **Two contributions merged.**
  - **A monitor page for Muse Glimmer 1.5** (Neon-Pumpkin, [#89](https://github.com/Megla123/Scream-P100/pull/89)): `/` and `/monitor` of `mg_server.py` show the model's state, both speeds, the context in
    use and the disks, once a second; `--no-webui` turns it all off. The replies' `timings` now report the real draft counts. Tested by us with a stand-in engine, not with the real model.
  - **UD-Q2_K_XL of Qwen4-35B-A3B on q4e** (ajoakim, [#90](https://github.com/Megla123/Scream-P100/pull/90)): IQ3_XXS experts are repacked at load into IQ3_S's layout, exactly. On the contributor's two P100 12 GB
    64k of context fits (32k with UD-Q3_K_XL); it wrote 130-140 tok/s and read a 42k-token prompt at 1,675-1,736 (125-150 W). No KL against llama.cpp yet. UD-Q3_K_XL gives the same replies as before.
- **25 Dec 2026:** 🐋 **engine-ds4 on processors without AVX-512 VNNI.** `build.sh` compiled the CPU's experts for AVX-512 everywhere, so on an older Xeon V4.1 Flash ended with SIGILL before `main()`
  (dexmac221, [#93](https://github.com/Megla123/Scream-P100/issues/93)). Now it looks at the processor: with AVX-512 VNNI the build is the one of before, without it the CPU's code is left out and the cards compute
  every expert. A build like that used to give the CPU's share to plain test code: on a small random model it wrote 11 tok/s instead of 62. And a program built for AVX-512
  says so on a processor without it. The logits are those of the build before with `DS4_CPU_THREADS=0`, to the bit.
- **25 Dec 2026:** 🐧 **Hy4.1 flash reads a new text as fast as a known one.** A token takes 64 rows of 54 bytes from the Engram table on the SSD. The build of the day before read what fitted of
  the table into the page cache (19 of 33 GiB), but there every row brings a page of 4 KiB: after 120,000 new tokens 9.6 GiB were left. Now only layer 1's quarter (8.3 GiB) is kept, the one a chunk
  needs when it has hardly begun, in page-locked RAM. The rows of layers 11, 21 and 31 come from a SATA SSD while the cards compute. New texts at 125 W: 2,000 tokens in 3.4 to 3.5 s (4.0 to 4.2 before),
  16,384 in 20.8 to 21.5 s (**761-789 tok/s**; 22.3 to 23.8 s before), 49,152 in 65.5 s, and by the engine's own clock no chunk waited for a row.
  - The threads that fetch rows and copy conversations no longer share the one core that feeds card 0: a conversation of 32,000 tokens is set aside in 0.22 s instead of 0.72 and back in 0.08 instead of 0.15.
  - Other models' files leave the page cache before the experts' RAM is taken: started after another model it loads in 188 s instead of 227, with every expert at its own card's processor.
  - The rule that picks a draft window's length recovers from a disturbance. It had a time of its own for each length: timed during a slow half minute, the long windows looked too dear, were no longer taken
    and so never timed again (a web page at 51 instead of 59 tok/s until the next start). Now a common pace takes most of what it sees, and a length that is not taken is slowly forgotten.
  - The replies are as good as before: mean KL 0.0091 in windows of four and 0.0118 as one chunk against the NumPy reference, 190 and 188 of 200 best tokens the same ([guide](../engine-hy41/README.md)).
- **24 Dec 2026 (late night):** 🖼️ **Hy4.1 flash sees pictures** (`src/hy41_vit.cuh`, `ref/hy41_vit_ref.py`). The model's own encoder runs on both cards in FP32, its weights in RAM (0.93 GB, from the first picture on)
  and the work in lent expert slots: 66 rows in 0.10 s, 1,428 rows (1600×900) in **1.2 s**, 4,160 rows (2048×2048, the largest) in 7.6 s. The rows are within 2e-6 of a NumPy version. Through the server a
  dense 1600×900 picture was described rightly with its headline and most of its numbers, two pictures were compared, and the second question about one took 4.6 s with 1,599 of 1,627 tokens reused.
  A broken picture or a plain URL gets a clear error. Text is read and written at the speeds of the build before.
- **23 Dec 2026:** 🐋 **DeepSeek V4 Flash and V4.1 Flash on `ds4`, an engine of its own** (test builds, on another machine: two P100 at 175 W, an i9-10900X, 147 GB of RAM). V4 Flash, 284B in 97 GB: 50 tok/s writing with
  the model's draft head, 974 reading 16,384 tokens, the CPU computing a third of a long prompt's experts. V4.1 Flash, 552B in 121 GB with a 111 GB table on the SSD: 42 and 1,278
  ([guide](../engine-ds4/README.md)).
- **23 Dec 2026 (evening):** 🖼️ **Muse Glimmer 1.5 reads pictures** (Neon-Pumpkin, #85). `mg_vis` runs llama.cpp's mtmd with the model's
  mmproj, and the engine reads the rows like text (`GENI`, as `m5n` does).
  - **Our check** (two P100 at 125 W, the drafter on, the encoder on 14 CPU threads): 672×448 is 384 rows in 36.9 s, 1600×900 is 1,008 rows
    in 99.2 s. Shapes, colours, small print and the order of two pictures came back right as far as the replies went (the longest was cut at 900 tokens); a second question about a picture took 2.4 s.
  - **Text** replies are the same before and after the pictures.
  - **On a third card** (Neon-Pumpkin): 1,008 rows in about 3.7 s, with llama.cpp built with `GGML_CUDA_FORCE_CUBLAS`: the projector
    overflows in FP16 on Pascal, and llama.cpp's BF16 accumulation alone does not cure it there (median cosine 0.90 against the CPU's rows,
    0.999 with cuBLAS in F32).
  - It needs llama.cpp `b4db4ebf8` or newer.
- **24 Dec 2026 (night):** 🐧 **Hy4.1 flash on `hy41`, an engine of its own, written in a day** (test build, one machine). Tencent's official INT4 as it is: 42 layers of
  512 experts, half of every expert on each card, 27 % of the halves in VRAM, the others computed by the two processors (8-bit inputs, AVX-512) or copied over PCIe. At 125 W its server read a
  document of 31,895 tokens at 518 tok/s and wrote code at 34 at noon, 709 and 47 at night. A prompt of 16,384 tokens reads at **779** (689 the first time: the Engram rows come from the SSD), code is written at **47** (maths 58, prose 41, without drafts 35, 39 and 38). The largest steps: chunks of 16,384 tokens (+13 %), two streams a card
  (+5.5 %), tiles of 8 x 8 sums (+6 % in two steps), keys and values per head in the window layers (reading +5 %), BF16 matrices in 12 bits with their own kernels (a token -8 %), FP16 pairs in draft windows (-10 %).
  `HY41_READ_POWER=150` (opt-in) reads at 848. 512k of context: 24 of 24 codes found in 480,473 tokens, prose after them at 29 tok/s. Against a NumPy reference the mean KL is 0.008 to 0.014
  ([guide](../engine-hy41/README.md)). It replaces the Hy4 flash test build of 21 Nov.
- **24 Dec 2026 (morning):** 🌀 **Mistral 5 Nano: conversations that wait in RAM, and pictures on the cards.** At 125 W.
    - **Conversations** (`M5N_PARK_MIB`, `src/m5n_park.cuh`): a prompt of another conversation no longer throws the present one away. Its K/V rows, indexer keys and snapshots go to RAM (10 KB a token, 8 GB by
      default) and come back with its next turn: 10k tokens in 0.05 s, 26k in 0.1, 224k in 0.6 s, which were reads of 7, 17 and 165 s. Three conversations in turns, a branch and short questions in between: all 11 replies the
      same to the last character as one after the other.
    - **Pictures** (`src/m5n_vit.cuh`): the model's encoder runs on the two cards, FP32, its weights in RAM and the work in borrowed expert slots. 431 rows 26 -> **0.7 s**, 1,034 rows 88 -> **1.9 s**. The rows are closer to the F32
      encoder's than the CPU path's (0.08 % off against 2 %); on 23 questions about three pictures the answers were right 23 times, with the CPU's rows 23. `--vis-on cpu`: as before.
- **24 Dec 2026:** 🌀 **Mistral 5 Nano: writing no longer collapses in a long conversation, and 1M of context.** Three changes on the writing path, all with the same bits: past 128k the K/V rows live in
  page-locked RAM with a ring cache of 32,768 rows a block on each card (`M5N_KVRAM`: 46 % of the experts in VRAM at 734k instead of 22 %); each card searches half of the positions (`M5N_IDXS`); the attention's
  small kernels were rewritten (`M5N_ATT3`, `src/m5n_att.cuh`), which helps every conversation past 2,048 tokens.
    - Three replies in a row from the same saved conversation, 125 W, the build before and this one: 82 -> **91 tok/s** after 223,936 tokens, 70 -> **85** after 465,811, 52 -> **79** after 733,780; every text the same.
    - 14 short tasks: 105 -> **109 tok/s** (three runs of the new build, four of the old), every token the same. Five turns after 29,127 tokens: the same text, 95 -> 99 tok/s.
    - `-c 1m`: a 1,037,421-token document read in 19.6 min (883 tok/s), both hidden facts found, then 75 tok/s. It takes 8.6 GB of RAM on top of the experts' 48. Reading a long document costs about 1 % more time than with the rows on the cards.
- **23 Dec 2026 (night):** 🌀 **Mistral 5 Nano: up to 768k of context, and only a long conversation pays for it.** The K/V rows and indexer keys (10 KB a position on each card) used to be set aside at
  load for the whole `-c`. Now their addresses lie inside the expert slots, and a slot gives up its experts only when the conversation reaches the rows under it; the warm experts among them move to slots
  that held cold ones (1,089 halves in 25 ms before a 224k document), and a shorter conversation gives the slots back. The kernels do not change.
    - 14 short tasks of 512 tokens at 125 W, two runs of the old build and four of the new: 96 tok/s at `-c 256k` before, **105** at `-c 768k` now (54 % of the experts in VRAM instead of 43 %), every token the same; also
      with the rows growing 256 positions at a time. A conversation of five turns after 29,127 tokens: the same text, written 3-8 % faster.
    - A 733,780-token document read in 12 min (1,016 tok/s), both hidden facts found, then 47 tok/s. `M5N_KVGROW=0` sets the context aside at load as before.
- **23 Dec 2026 (evening):** 🌀 **Mistral 5 Nano: faster writing, drafts and next turns, the same bits.** At 125 W, against the build of the evening before: code (1,024 tokens, the builds in turn)
  96 -> **104 tok/s** (the old one wrote 101 the evening before), a Python file rewritten through the server 108 -> 115, a question about quoting a document 99 -> 109, new code 98 -> 101, a story 106 -> 109; 33,577 tokens
  read cold 1,490 -> **1,540 tok/s**, a 223,936-token document in 163 s (168). Eight whole replies (FP16 and FP32 reads), a conversation of five turns and the logits after 4,198 and 33,577 tokens are identical.
    - **Writing.** The latent down projection runs beside the router instead of behind it, and GDP's step loads its state four floats an instruction.
    - **Draft windows.** The picks in VRAM run inside the window's graph, as they do for one token, and missing experts read their DOWN half straight from RAM: 2 / 3 / 4 tokens 15.1 / 18.4 / 21.2 -> 12.7 / 15.9 / 18.7 ms.
    - **After a read** every MoE block keeps its most used experts in VRAM (`M5N_RKEEP`). Before, only the last ~11 blocks had theirs. The first 64 tokens after 33,577 are written at 70 instead of 55 tok/s (77 with the changes above), a next turn of 1,046 tokens is read at 836 instead of 649.
    - **Reading.** `k_hg3`, the FP16 product with operands that never share a register bank, and `tools/sassfix.py` (engine-mg's) behind ptxas.
    - Off by default: `M5N_GDPB=1`, GDP 8 tokens at a time, another 1.5 % at 33k with other last bits. Tried and dropped: the products before an exchange sending their rows themselves (105 -> 95 tok/s:
      8-byte packets over PCIe), and a missing expert's UP half read from RAM (105.6 -> 102). Details in [engine-m5n/README.md](../engine-m5n/README.md#how-it-works).
- **23 Dec 2026:** 🚀 **q4e reads prompts 7-10 % faster at the same 125 W.** The read's f16 products go through `k_gemm3`, the kernel
  engine-mg made out of q4e's: weights decoded with one fused multiply-add from f16 subnormals, tiles of 128 x 128 for the big
  matrices, and `tools/sassfix.py` behind ptxas for the register banks. 36,406 tokens through the server 1,904 -> **2,060 tok/s**,
  137,446 tokens in 67.4 s (73.7); with the opt-in `Q4E_READ_POWER=185` 2,252 -> **2,406 tok/s**. One chat (`profile-one.json`) reads 36k
  at 2,067 at 125 W, the four-chat config at 1,917 (17 Dec: 1,857 and 1,761). The sums' last bits change: against the exact read the KL
  divergence is smaller than before (median 0.0013, was 0.0030), and all 120 codes hidden in 103k and 112k tokens come back.
  Writing runs the same code; the test replies, some of them worded differently now, average 153 tok/s (156). `Q4E_PF_G3=0` gives the old bits.
  Tried and left out: f16 sums over 128 columns (+1 %, farther from the exact read), bigger expert tiles (+11 % alone, nothing in
  the engine), wider tiles for the f32 router (slower). Fixed: `Q4E_READ_POWER` missed a long read that began while the limit was
  going back. Details in [docs/Q4E.md](Q4E.md#a-faster-product-for-reading-23-dec-2026).
- **22 Dec 2026 (night):** 🔆 **Muse Glimmer 1.5 reads 5 % faster.** At 125 W, the builds in turn: 3,635 tokens 414-423 -> 433-440 tok/s,
  32,715 tokens 379 -> 401. Through the server with the opt-in 185 W while reading: 4,043 tokens 460 -> 486, 30,543 tokens 428 -> 455,
  98,353 tokens 376 -> 405.
  - **The product.** `k_gemm3` does the work of `k_gemm` with fewer instructions around the multiply-adds: the row length is a template
    parameter, so a step's loads take ~15 integer instructions instead of ~70; the two f16 halves of a sum meet in one `HADD2.F32`; and
    a shorter Q4_K decoder uses the masked nibbles as f16 subnormals. That decoder overflows where a block's scale is above 0.0624: two blocks of
    the model have one, their matrix is found at load and keeps the plain decoder.
  - **Attention.** `k_fa2` was up to 17 % faster alone, but gave next to nothing in the engine.
  - **Not the same bits, the same quality.** On 57,344 positions of seven texts (prose and code) the text's own next token is
    as likely as before (mean change +0.00002 nats) and the top token is the same on 99.8 %. The KL against llama.cpp is 0.00129
    (0.00128 before), seven conversations that go back read as a new prompt, and two facts hidden in 98k tokens are found.
  - **A bug the speed tests did not show.** An earlier version staged the last 1-64 tokens of a chunk in the wrong order. Texts whose length is a
    multiple of 128 never go through those tiles; only the next token of a 3,635-token prompt gave it away. The check is now eight prompts
    that leave 2 to 107 tokens over, which run all three tile sizes.
- **22 Dec 2026 (late evening):** 🌀 **Mistral 5 Nano reads at 1,490 tok/s, in FP16 by default.** At 125 W, from empty expert slots: 33,577 tokens 1,440 -> 1,490 tok/s, 4,198 tokens 1,070 -> 1,100, a
  223,936-token document 173 -> 168 s, a 459,080-token one 6.8 -> 6.6 min, with half the deviation from FP32 of this afternoon's opt-in FP16 read. FP32 is now the switch (`M5N_PF_HALF=0`), with the bits it had
  (4,198 tokens 780 -> 810 tok/s, 33,577 tokens 980 -> 990).
    - **Short sums.** cuBLAS's Hgemm adds thousands of products in one FP16 chain: 0.8-1.4 % error on a chunk's big products. Our tile kernel (`k_hgc`) starts a new sum every 128 columns and adds the
      parts at the end: 0.12 %, for 10 % more time. Per matrix nothing stood out: with all dense products in FP32 and only the half sums the cards exchange rounded, the top token is still the same at 99.5 %.
    - **Less work.** The experts' DOWN pairs two output rows instead of two hidden units, so it skips every unit relu² left at 0 (54 % of them for four picks, 29 % before): 3.6 -> 3.1 ms. UP takes 64 picks a
      tile (the same bits). The cards share the router's and the latents' products; a group's first picks are computed once; the indexer's lists 112 queries at a time. What did not help: a second
      FP16 level in the experts' UP (3.7 -> 5.3 ms), reading GDP's rows two tokens ahead, groups of 9 chunks (the same 1,487 tok/s over all runs), FP16 attention (it waits for the card's memory).
    - **Quality.** Seven real texts, 57,337 positions: 0.0000 ± 0.0002 nats against FP32, the same top token at 99.2 % (98.3 % before). Four documents with 240 hidden passwords each, all asked for in one read: FP32
      finds 939 of 960, FP16 939, mostly missing the same ones. Asked one by one, 120 of 120 words are found, "falcon" among them, which the earlier FP16 read misread. Single near ties do flip (once FP32 alone was right, once FP16), ten times more than FP32 moves when only its chunk size changes, so a
      reply that has to be the same to the bit still wants FP32.
- **22 Dec 2026 (evening):** 🌀 **Mistral 5 Nano writes 101 tok/s, the same bits.** Code, 1,024 tokens at 125 W: 94.9 -> 100.9 tok/s, the two builds in turn, every token the same.
  Through the server four whole replies (a file rewritten, a quote, a story, new code) are the same to the last character and 2-7 % faster.
    - **By columns.** relu² leaves ~14 % of an expert's hidden units above 0. Its DOWN half now lies by columns in RAM and VRAM (the same bytes, turned at load), and a written
      token reads and multiplies only the columns of those units, each sum in its old order: 33.6 -> 17.1 µs for a token's 10 experts, +3.6 % writing. Prompts read as fast as before, with the
      same bits. What did not help: several columns at a time, a list of the units in shared memory (31 µs), fewer registers a lane (-1.5 µs, kept).
    - **Straight from RAM.** ~10 of a token's 280 experts are missing in VRAM. The layer waits for their UP only; DOWN reads its few columns over PCIe from the page-locked RAM and
      the whole half is copied to its slot behind the next layers: another +2.6 %.
    - **Why FP32 stays the default read.** 120 words hidden in two 225,000-token documents: FP32 found 120, the opt-in fast reading 119 ("fallon" for "falcon", twice).
- **22 Dec 2026 (afternoon):** 🌀 **Mistral 5 Nano reads 28 % faster at the same power.** At 125 W, from empty expert slots, FP32 and in brackets the
  opt-in fast reading: 4,198 tokens 718 -> 780 tok/s (966 -> 1,070), 33,577 tokens 768 -> 980 (1,156 -> 1,440), a 223,936-token document
  323 -> 250 s (208 -> 173), a 459,080-token one 12.1 -> 9.4 min (7.8 -> 6.8), the same answers to the two hidden facts. Writing code 95 tok/s.
    - **The power limit decides.** While it reads, a P100 at 125 W runs below its clock, so work moved into idle gaps lengthens
      everything else: the experts on a stream beside the mixer gave the right bits and not one tok/s, and were dropped. What is left is to do less.
    - **relu²'s zeros.** Counted on a 33k read: 14 % of an expert's hidden units are on, 30 % where any of four picks counts, 24 % in the dense
      feed-forward blocks, 52 % in the shared expert. The experts' DOWN product skips a unit that is 0 for the four picks of a warp: the same bits, 13.7 -> 8.7 ms a
      layer's chunk (FP16 8.1 -> 6.0); 782 -> 812 tok/s at 33k.
    - **Attention as tiled products**: a token's 8 heads by 256 keys of its list, 16 dimensions a step through shared memory, 32 sums a lane.
      36.2 -> 9.3 ms a chunk (the FP16 kernel: 18.0), so both modes use it; 812 -> 900 tok/s. The lists of neighbouring tokens overlap too
      little to share a tile (two tokens touch 1.4-1.7 x 2,048 keys).
    - **The indexer** the same way, 112 -> 68 ms a chunk at 230k; GDP's rows laid out without bank conflicts (4.1 -> 2.7 ms) and its
      convolution with the tokens side by side (1.26 -> 0.33 ms), both the same bits; 900 -> 922.
    - **Chunks of 4,096**: tiles of 32 picks 82 % full instead of 70 %, and a group's experts are copied once for up to 24,576 tokens; 922 -> 980. Chunks of 6,144 and
      groups of 8 gave no more.
    - **The read's buffers** (1.4 GiB a card for such chunks) are borrowed from the expert slots for the read and given back (`M5N_PF_POOL`), so writing has
      510 more halves of experts a card in VRAM than this morning: code 94 -> 96 tok/s over 1,024 tokens (the builds in turn),
      the same bits.
    - **Quality**, seven real texts, 57,337 positions, the NLL of the text's own next token: FP32 with the new kernels against the old ones
      +0.000003 ± 0.00003, the same top token at 99.9 %; fast reading against FP32 +0.0006 ± 0.0003 (English +0.0004 ± 0.0004, the smaller language +0.0007 ± 0.0004,
      code +0.0011 ± 0.0009).
- **22 Dec 2026 (night):** 🌀 **Mistral 5 Nano: fast reading as a switch, faster writing, faster FP32 reading.** At 125 W, from
  empty expert slots, the current upload:
    - **`M5N_PF_HALF=1`, lossy, off by default.** A P100 runs FP16 at twice its FP32 rate, but only through paired `HFMA2`
      instructions. A chunk's dense GEMMs go through cuBLAS HGEMM (weights and inputs rounded to FP16 with a scale a matrix), the
      routed experts through a half2 kernel of our own (`k_moe_half2`, 1.68x the FP32 one), attention and the indexer's scores in
      half2 too. The router, the indexer's query and GDP's recurrence stay in FP32. 4,198 tokens at 966 tok/s and 33,577 at
      1,156 (FP32: 718 and 768); a 223,936-token document in 208 s (323), a 459,080-token one in 7.8 min (12.1),
      the same answers to the two hidden facts.
    - **Its loss, by text.** Seven real texts of 8,192 tokens (three English, three in a smaller language, one of C++ code),
      each read both ways, the NLL of the text's own next token at every position: +0.0002 ± 0.0004 (English), +0.0004 ± 0.0004
      (the smaller language), +0.0005 ± 0.0008 (code), +0.0003 ± 0.0003 over all 57,337. The top token is the same at 98.4 %. A blind
      judge of 33 pairs of differing answers: 23 equal, FP32 better in 7, fast reading in 3 (within chance, p = 0.34).
    - **FP32 reading** 713 -> 768 tok/s at 33,577 tokens: groups of 6 chunks instead of 4, the last two groups sharing what
      is left (a lone last chunk used to wait for its experts more than it computed), one chunk's exchange between the cards
      hidden behind the next chunk's work (`M5N_LM_PIPE`: 744 -> 774 tok/s, the same bits), and GDP's recurrence in four shorter
      chains (`k_gdp_core_T3`, 2x: the same sums in another order, so other last bits; `M5N_GDP2=1` gives the earlier ones).
    - **Writing** 90 -> 94 tok/s with the same logits: dense products with x in shared memory (`k_mvTs`, the fastest of its
      layouts for each shape), MXFP4 nibbles with one shift instead of two (`nib8_f32`: 10 experts UP 42.8 -> 36.9 us, DOWN
      42.6 -> 33.8), and the picks already in VRAM launched inside the CUDA graph from a slot table in mapped memory, without
      waiting for the host (`M5N_MIRROR`).
    - **Verify windows** with every draft accepted: 4 tokens at once 122 -> 141 tok/s on code, 2 tokens 107 -> 111 (experts for one
      or two of the window's tokens a tile, the window as CUDA graphs, its experts beside the mixer with the resident ones first).
      The server now drafts from the conversation by default (`M5N_LOOKUP=3`) and takes a draft only where the measured cost of a
      window says it pays: adding docstrings to a Python file 88 -> 114 tok/s, quoting 78 -> 94.5, prose and new code unchanged,
      summaries 1 % slower (corrected the same afternoon: those runs covered only the start of the replies; whole replies 86 -> 107, 85 -> 90,
      the same text with and without drafts). The MTP head stays off: its first draft stands 60-90 % of the time on code, but the
      head costs 1.5 ms and more a window.
    - Tried and dropped: an FP16 route from nibble to float (other bits), groups of 9 chunks (+1 %, but a stopped read ends only at a
      group's end).
    - **Faster where the cards cannot reach each other** (the bug and its first fix: propane865, #78). On such a machine the chunk
      reader's bigger partial sums, copied card to card, never arrived and long prompts came out as garbage. #78 sent them through
      host buffers. With tonight's pipeline there are more such copies, so peer access itself now goes off when the start-up test
      fails and the driver stages every one of them through host memory; a second test at start checks such a copy. The same bits as
      with P2P, and with P2P switched off on our board 33,577 tokens read at 764 tok/s (775 with P2P; #78's buffers 648 of 717).
- **22 Dec 2026 (afternoon):** 🔆 **Muse Glimmer 1.5 writes 88 tok/s, and drafts no longer slow free prose down.**
  - **The problem.** In code most drafts stand; in free prose, poetry and languages the drafter knows less well, only one in four or five
    does. There a round (the drafter's block and a wider window) cost as much as it saved: the slowest texts wrote 48-50 tok/s, one
    token at a time gives 52.
  - **Pauses.** When the last ~32 rounds of a reply were 4 % slower than one token at a time, the drafts stop for 48 tokens (then 96, 192,
    256) and are tried again. The first version stopped after 12 rounds and also hit prose that drafts do help (62.5 -> 61.9 tok/s).
  - **Blocks of 4 or 8.** The first three guesses of a block of 4 stand as often as those of a block of 8 (1.23 against 1.24, on 5,004
    positions), and the block takes 4.0 ms instead of 5.9.
  - **How often drafts stand.** The table from the drafter's confidence to the chance of a draft came from 674 positions and was too
    optimistic; it now comes from 7,719, corrected by what stood in the running reply. Without that correction two code replies lost 4-6 %.
  - **Idle drafter.** The model's features go into the drafter's context up to 8 tokens at once instead of after every token, so a paused
    reply runs at the full 52 tok/s.
  - **On the cards** at 125 W, the morning's build against this one: 81.4 -> 84.5 tok/s on 16 new prompts nothing was tuned on (15 of them
    faster, the slowest 48.9 -> 54.3, one reasoning prompt 5 % slower). On the prompts used for tuning 86.0 -> 88.6 (20) and
    71.0 -> 75.4 (12, mostly prose); at 185 W 92.0 -> 94.1 and 74.9 -> 79.3, one code reply 6 % slower. All 48 replies are the same.
  - **How it was tuned.** `tools/df2/plan_sim.py` walks a rule through logged replies without the cards (a reply does not depend on its
    drafts). The table comes from the 20 prompts' replies, the other settings were picked on those and the 12 more, and the 16 new prompts
    were written after everything was fixed.
- **22 Dec 2026:** 🔆 **Muse Glimmer 1.5 writes 85 tok/s with drafts and reads 18 % faster.**
  - **Drafts.** Meta's DFlash 2 drafter (5 layers of the model's width) runs on both cards, 1.0 GiB each. The model checks up to 7
    drafts in one window, and the number offered follows the drafter's own confidence and the measured time of each window size.
    On 20 prompts at 125 W: 52 -> 85 tok/s, code up to 137, 2.9 tokens a round. All 20 replies are the same with and without drafts.
  - **Windows.** The new product `k_lr` gives each lane whole rows, so a warp shares one broadcast of x, and 8 tokens cost twice as much
    as one. It needs the Q4_K rows interleaved in groups of 32. A window's attention reads each K / V row once for all its tokens.
    A token's bits depend on neither the window nor the tile.
  - **Exchange.** A `float2` store to the other card was split into 4-byte stores by the compiler: 8 rows took 465 us, 51 us as one
    64-bit store.
  - **Reading, the same bits** (the logits and the hidden states of three texts, `cmp`). Interleaved rows +6 %; a chunk in two halves, one
    crossing while the other computes, +5 %; the rest from the last layer (only K and V where no logits are needed), smaller tiles
    for a chunk's rest and register banks. 3,635 tokens at 125 W 349 -> 413 tok/s, 32,715 tokens 325 -> 379; at 185 W 399 -> 489
    and 372 -> 441.
  - **Register banks.** The P100 reads register r from bank r % 4, and ptxas lets a third of the f16 multiply-adds collide.
    `tools/sassfix.py` renumbers running sums after ptxas, proves each plan and compares the code afterwards: +4 % at 185 W. An early version
    gave results that changed from run to run, because memory and conversion instructions read their registers late.
    Short tests passed; none of 20 long replies did.
  - **Chats.** The template drops the last answer's reasoning from the next prompt, so the window layers' rings had to go back further
    than they reach and the whole chat was read again. Snapshots at the end of each prompt fix that: 43.6 -> 1.3 s and
    43.9 -> 0.26 s at 16.9k tokens. Other chats wait in RAM (8 GiB by default).
  - **Fixed.** A chat that went back twice within 1,024 tokens (say, a new answer, stopped, and then an earlier message edited) could go on
    from rows of the window layers' rings that had been overwritten. The engine now counts what the rings hold from the last row
    written; `tools/test_back.py` compares such replies with a whole new read.
  - **Tried and left off.** f16 sums over a whole row: +5.5 % reading, but 8 times the product's error. cuBLAS HGEMM: 0.5-3 % slower,
    because the product was f16 already. Two more GEMM tile designs: not faster.

- **22 Dec 2026 (morning):** 🚀 **q4e writes sampled replies 14-16 % faster, the same tokens.** A sampled token brought its whole
  row of 248,320 logits to the host to find the 64 best, ~0.8 ms a token; now the cards sort their blocks, a request's `logit_bias`
  added there, and the host merges short lists. The MTP layer drafts after the token the sampler took (it followed the greedy one).
  Temperature 0.7 with top-p 0.95: 121.9 -> 141.5 tok/s at 125 W (chunks of 2048; 139.2 with 4096); greedy as before. The prompt reader's buffers share one pool a
  card, so `Q4E_PF_CHUNK=4096` fits beside three slots: a 36k read 1,787 -> 1,884 tok/s, sampled writing 11-15 % faster than before, greedy 0-2 % slower than with
  chunks of 2048. All 15 seeded texts, the short prompts, a 36k and a 137k read are the same bit for bit. DFlash 2 is ported and off:
  it does not pay here ([docs/Q4E.md](Q4E.md#sampled-replies-and-a-smaller-reader-22-dec-2026)).
- **22 Dec 2026:** 🤝 **Four P100s on `main`, opt-in** (Leachman-p100, #79): the four-card proof of concept for Flash-Next
  (`build.sh --4x`; KaneQuah, itsskin and Kenzu's work on branch `poc-4x-p100`) applies to today's engine. `engine/` and
  `CMakeLists.txt` are untouched and `build.sh` makes the same cmake calls without `--4x`. We have two cards: both splits
  (`FF4X=64` and `32`) build here, the runs are the owners'. On 146 greedy requests four cards score as two do; the answers part
  after a median of 37 tokens, because each card's partial sum is rounded to fp16 before the cards add them
  ([docs/POC-4X.md](POC-4X.md)).
- **21 Dec 2026 (late night):** 🤝 **q4e on Kepler** (technomonkey58, [#75](https://github.com/Megla123/Scream-P100/pull/75)):
  `ARCH=sm_35` builds q4e with CUDA 11.8 and g++ up to 11 for two Quadro K6000 12 GB: the Titan Xp build's f32 prompt path,
  f32 stand-ins for `__hadd2` / `__hmul2` / `__hsub2` below sm_37, and 11.x's `cudaGraphInstantiate`. Qwen4-35B-A3B
  UD-Q3_K_XL at 40k: 55.8 tok/s writing, 76.2 / 78.9 on the edits, 134.6 reading 38,844 tokens; llama.cpp wrote 15.6 on the
  same cards. With `Q4E_GRAPH_T=1` for the 12 GB cards, a window's T-agnostic base graph ran for the first time and faulted.
  The port runs windows above `Q4E_GRAPH_T` part by part with `s_T = T` (the exact-T kernels, the same bits). The fault was
  ours, on any card: the generic expert kernel `k_w_moe_gu` keeps x 65 floats a 64-value chunk, and `iq_qdot` read IQ3_S /
  IQ4_XS quarters there with 16-byte loads. It now reads those four floats one by one (`iq_x4`); on a GTX 1660 Super the
  generic kernel gives the same bits as `k_w_moe_gu3` for both types, in windows of 1 and 5 tokens. Built kernel by kernel
  against main for sm_60, sm_61, `--p5000` and sm_52, the port changes no arithmetic: a few kernels only take a multiply's
  operands in another order. Details in [KEPLER.md](KEPLER.md).
- **21 Dec 2026 (night):** 🌀 **Mistral 5 Nano reads 3-8 % faster, the same logits.** A read's timeline (33,577 tokens, a card)
  showed the compute stream busy 45.7 of 48 s, 4.5 s of it the P2P copies of each block's partial sums (25 MB a chunk, two or
  three times a block). The last GEMM before an exchange now runs in two halves of 1,024 tokens, the first half crossing while
  the second computes; in MoE blocks the shared expert's down GEMM goes last. cuBLAS takes the same kernel for 1,024 tokens as
  for 2,048, so the logits stay (checked at 4k and 33k and through the server); slices of 512 changed them and are not used.
  Cold at 125 W: 4,198 tokens 670 -> 723 tok/s, 33,577 700 -> 718. Tried the same night: an attention kernel with more loads
  in flight (the same bits, no faster: the kernel is bound by its instructions, not by memory).
- **21 Dec 2026 (late evening):** 🌀 **Mistral 5 Nano samples on the cards.** A sampled token's draw needs only the 64 highest
  logits, but every token copied the whole 262,144-logit row to the host and searched it there: sampled writing was 15-27 %
  slower than greedy. Now each card sorts its half's highest logits (64-bit keys: the value's bits made ordered, the lower id
  first on equal values; a bitonic sort of 2,048 a block, level after level), the ids a request's logit_bias or penalties move
  get their raw values too, and the host draws from the merged list: with 64 + that many from the cards no other token can
  reach the top 64, so the draw is the same (seeded replies checked word for word). Through the server at 125 W: code edit
  70.5 -> 79.4 tok/s, quote 67.9 -> 72.2, prose 81.4 -> 92.9, short 80.2 -> 91.7. Verify windows: each piece of the window's
  vectors is loaded once for all rows (it was loaded for every row) and the rows past 2,048 positions take the token path's
  list attention: windows of 4 with every draft accepted 89-93 -> 117-121 tok/s on code (60 -> 74 after 33,577 tokens), the
  same tokens. The server can check prompt-lookup drafts in them (`M5N_LOOKUP=3`, the same answers), but a window of 4 still
  costs about 3 tokens' time, so they pay only on quoting (+4-6 %) and stay off by default.
- **21 Dec 2026 (evening):** 🌀 **Mistral 5 Nano writes 90 tok/s on the current upload.** Writing one token reads every dense
  matrix once (on a card ~2.4B weights a token, more than half of a token's time in BF16). ggml-org's current upload has them in
  Q8_0, and `m5n` now keeps them so on the cards instead of rounding them to BF16 at load: int8 rows and f16 scales in two
  arrays (2.34 instead of 4.24 GiB a card), a weight built from its byte in one exact `fmaf` (the byte in bits 8..15 of 2^23,
  then fmaf(b, d / 256, -(2^15 + 128) d) = q·d before its single rounding), 16 columns a lane, 4 rows a warp. `bench/mb_q8.cu`
  checks every dense shape bit for bit against a host emulation of that order and times it: the dense mat-vecs 1.5x faster.
  At 125 W on the same file, Q8_0 kept against rounded to BF16: writing code 70-72 -> 90 tok/s, after 33,577 tokens 43.7 ->
  60.2, reading ~700 either way; expert slots 46 -> 54 % (8k), 31 -> 39 % (256k), 19 -> 28 % (512k). Through the server the
  needle documents read as before (223,936 tokens in 350 s, 459,080 in 12.9 min, both facts found) and written after at 65.6
  and 48 tok/s (52 and 42.5 in BF16). KL against llama.cpp on the same file 0.0003-0.0023 (llama.cpp's CPU path rounds the
  activations to 8 bits against Q8_0 weights; between the two uploads llama.cpp itself moves by as much, and `m5n` on the
  Q8_0 upload is closer to llama.cpp on the BF16 one than llama.cpp on the Q8_0 one). The current upload is the recommended
  file now; revision `5b23cec` runs the BF16 kernels as before (`M5N_Q8=0` rounds the Q8_0 weights to BF16 instead).
- **21 Dec 2026 (noon):** 🌀 **Mistral 5 Nano loads ggml-org's re-upload too** (#76, reported by t-durand). On 18-19 Dec
  ggml-org replaced `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`: 53.4 GB instead of 59.9, the dense weights in Q8_0 instead of
  BF16, `hc_*_mix` and `indexer.proj` in BF16 instead of F32, and the MTP head (`blk.40`) in its own
  `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`; the experts are the same bytes. `m5n` stopped at the missing
  `nextn_predict_layers`.
  - **What changed.** `nextn_predict_layers` may be missing; an `mtp-` file beside the model is read for the tensors the model
    lacks (gguf_min's `Q4E_EXTRA_GGUF`, as for Qwen4's MTP file). Q8_0 is decoded at load (`d * q`, exact in F32) and rounded to
    BF16 (ties to even) where the kernels take BF16, the token table included; F32 tensors (norms, the BF16 `hc_*_mix`) are
    widened exactly. The kernels are unchanged.
  - **Checked.**
    - The decode: against an independent one on three of the re-upload's tensors, every value the same, and every f16 bit pattern.
    - The 5b23cec file: production `m5n` and the changed one, the same logits and tokens bit for bit.
    - The re-upload's form, built from its own header, dense tensors and MTP file plus the identical experts:
      - the same 64 tokens written;
      - KL 0.0005 median (0.005 at most);
      - 63.7 tok/s writing;
      - the server answered right at 62-69 tok/s.
  - **Recommended:** revision `5b23cec` (BF16, what the numbers were measured on); the download line is in
    [engine-m5n/README.md](../engine-m5n/README.md#requirements).
- **21 Dec 2026 (late morning):** 🌀 **Mistral 5 Nano writes deep in the context up to 2x faster.** A written token's attention
  scored every earlier position and took its softmax over all of them three times in 8 blocks (~2.9 ms a layer at 460k), although
  only the indexer's 2,048 are used. Now the indexer's flags become a list, only the listed keys are scored, each head's weights
  and sum are taken over the list in the old order, and the V rows go through shared memory once for all heads: the same bits
  (all 64 written tokens' logits compared after a 131,072-token prompt: 33 -> 42 tok/s). At 125 W through the server: after a
  223,936-token document 33 -> 52 tok/s, after a 459,080-token one 22 -> 42.5 tok/s, the same answers word for word.

- **21 Dec 2026 (morning):** 🌀 **Mistral 5 Nano reads long prompts 1.6-2.1x faster.** Each new token's indexer scores every
  earlier position, so long reads grew with the square of the length (a 459,080-token document took 27.6 min). The scores now take
  a thread a key instead of a warp, with the warp's arithmetic done in the same order in one thread (the same bits, 3.5x); the
  top-2,048 comes from one pass over a sample's candidates instead of five passes over all scores (the same lists, 5-6x); each card
  lists half of a chunk's tokens. At 125 W through the server: 223,936 tokens in 348 s (552 before), 459,080 in 12.9 min (27.6),
  the same answers word for word; the test program reads 131,072 tokens in 194 s (263).

- **21 Dec 2026:** 🌀 **Mistral 5 Nano: pick the context.** The server takes `-c 128k` (the default), `256k` or `512k` (or a count
  of positions up to 524,288) and refuses more with a clear message; the measured numbers for each are in
  [engine-m5n/README.md](../engine-m5n/README.md#context-sizes).

- **20 Dec 2026 (late evening):** 🔆 **Muse Glimmer 1.5 writes 48 tok/s, 🌀 Mistral 5 Nano 70-71.**
  - **Nano up to 512k.** The model is trained for 1M; 128k was our choice, since each position takes ~13 KB on each card from
    the expert slots. 256k leaves 31 % of the experts in VRAM, 512k 19 %. Through the server at 125 W a 223,936-token document
    read in 552 s and a 459,080-token one in 27.6 min, both with two hidden facts found; writing at those depths 33 and 22 tok/s.
  - **Glimmer.** A writing token's attention ran its 16 query heads in one block a split. Up to ~14k positions there are only
    a few splits, so it took ~38 µs a layer, 2 ms a token. The heads now run in 4 groups of blocks (`MG_AHG`). Every query's
    operations and their order stay the same, so the bits do too. Writing at 125 W: 46.5 -> 48.05 tok/s short, 45.3 -> 46.5
    at a 3.6k depth. Card 1 also runs on one thread for the whole run now (+0.6 %).
  - **Nano.** CUDA graphs are on by default (+1.9 %, the same logits). The 1.6 GB token table is copied out of the model
    file's mapping at load: a new token's row had been a page fault between two tokens (the cards waited 0.69 ms a token,
    now 0.13). Writing at 125 W went from 69.5 (jittery) to 70.7 tok/s (steady), and a 16,951-token document now reads at
    673 tok/s through the server.
  - **Measured again and left off.** Nano's expert prefetch: 96.5 % hits, but 68.6 against 69.9 tok/s. Nano's short
    mat-vecs with other rows a warp, unroll or block size: within ±1 %. Glimmer's smaller q|k|v|g and o tiles: slower.
- **20 Dec 2026 (evening):** 🌀 **Mistral 5 Nano reads prompts layer by layer.**
  - **Why.** A chunk of 2,048 tokens picks nearly every expert of a layer. Reading chunk after chunk, ~70 % of all expert
    halves crossed PCIe again for every chunk.
  - **What changed.** A group of up to 4 chunks now goes through each layer before the next (`M5N_LM`). A layer's missing
    experts are copied once a group. The next layer's experts for the first chunk are copied while the other chunks still run
    the layer (`M5N_LM_PF`). Chunk states live in expert slots borrowed for the group. Snapshots inside a group are written
    layer by layer.
  - **Speed.** Cold reads at 125 W: a 4,198-token prompt **551 -> 717 tok/s**, a 33,577-token one **532 -> 642 tok/s**,
    through the server a 16,951-token document 533 -> 632.
  - **Checks.** The same logits and written tokens (`cmp`), and the same server answers.
  - **A correction.** The 665 / ~600 tok/s given until now were measured with the prompt's experts still in VRAM from an
    earlier run of the same prompt. From a cold cache it was 551 / 532.
  - **Writing.** Card 1's work now runs on one thread bound to its NUMA node, not a new thread a token: 1-9 % faster, the same
    logits.

- **20 Dec 2026:** 🔆 **Muse Glimmer 1.5 on `mg`, an engine of its own** (`engine-mg/`), two days after Meta released the model.
  - **Correct from the first run.** The engine follows llama.cpp's `muse-glimmer` graph: KL 0.0009 / 0.003 on two short prompts
    and 0.0013 on the last 64 of 3,635 tokens, past the 2048-token window.
  - **Writing, 12.8 -> 47 tok/s at 125 W, in three rounds:**
    1. A mat-vec with x padded in shared memory, joined matrices and the RMS norm inside the exchange. Unpacking the Q4_K scales
       from the bytes of a register uint4 had put that uint4 on the stack (~20 %).
    2. A dot that turns a nibble into 128 + q with one byte_perm, and tiles tuned in the engine itself rather than in the
       microbenchmark: 33.9 -> 42.5 tok/s, the same tokens.
    3. f16 products: a nibble pair masked out of a qs word is already a half2 of subnormals: 42.7 -> 47 tok/s. KL and the
       written tokens stay those of the f32 dots.
  - **Reading, 10.5 -> 345 tok/s at 125 W (399 with the opt-in `MG_READ_POWER=185`):**
    - q4e's f16 GEMM, with a 128 x 128 tile;
    - the exchange on copy engines, overlapped with the product in four parts;
    - a FlashAttention-style f16 kernel: 228 -> 285 tok/s at 32.7k.
  - **The GEMM is at cuBLAS HGEMM's speed** on this card (`tools/gemmbench.cu`), so reading is at the hardware's limit for a dense
    30B.
  - **Context and serving:** a K/V ring on the 39 window layers fits the full 1M context on the cards. Its OpenAI-compatible server
    reads only what a turn adds.
  - **Tried and left off:**
    - CUDA graphs: the same bits, no gain;
    - a shared-memory swizzle: slower;
    - paired f16 folds: +1.5 %, not the same bits;
    - sending the partials from the producing kernel: slower.
- **20 Dec 2026:** 🌀 **Mistral 5 Nano reads pictures** with the model's mmproj (1.83 GB, Q8_0): `serve/m5n_vis` runs llama.cpp's
  mtmd on the CPU (the cards hold the model), a 644×504 picture is 431 rows in ~24 s on 14 cores, and the engine reads them
  through q4e's GENI request; a later turn reuses the picture. Writing is **66-70 tok/s** on code with the host CPU at its full
  clock: on a powersave governor the host threads' cores sat at 0.8 GHz (58.95 against 67.36 tok/s, the same tokens), so
  `tools/cpu_clock_while_busy.py` raises the clock while the cards work. A matrix x vector kernel with x through L1 gave +2.9 %.
  Tried with the same bits and left off: expert prefetch (half the misses, no faster), the expert cache decided on the card
  (slower), CUDA graphs (+1.4 % on code only).
- **19 Dec 2026:** 🌀 **Mistral 5 Nano on `m5n`, an engine of its own** (`engine-m5n/`). Mistral AI's 95.2B MoE preview
  (6.7B active, MXFP4 experts) on the two P100, written from scratch: every layer on both cards, 48 GB of experts in page-locked
  RAM with 40-46 % of them cached in VRAM, prompts read in chunks, its own OpenAI-compatible server. On its own prompts at
  125 W: **57-61 tok/s** writing, a 4,198-token prompt read at **530 tok/s**; prompt logits within KL 0.0001-0.0016 of
  llama.cpp's. Verify windows and the MTP head are exact but off by default (they do not pay on these cards yet).
  [Guide](../engine-m5n/README.md).
- **19 Dec 2026:** 🧪 **q4e on two Tesla M40 24 GB** (`ARCH=sm_52`): Maxwell reads the prompt in f32 (the Titan build's path)
  with `__hfma2` from `src/q4e_sm52.cuh`. Qwen4-35B-A3B UD-Q4_K_XL at 512k with three conversations at once in 30 GB of RAM:
  **89.7 tok/s** fresh writing, **173 / 178** on code edits, **787 tok/s** reading a 36.4k prompt. Two fixes came with it: parking
  on Maxwell (its registered host memory has another address on the card) and `Q4E_TABLES_PIN=1` (PLE's table page-locked, so
  a small server does not swap it out). [docs/Q4E.md](Q4E.md#two-tesla-m40-24-gb-sm_52)
- **19 Dec 2026:** 🤝 **The Quadro P5000 builds are merged** (mdh-technics, [#57](https://github.com/Megla123/Scream-P100/pull/57)):
  `build.sh --p5000`, `engine-q4e/build.sh --p5000`, `engine-inkling2/build.sh --p5000` and `setup.sh --p5000`, with f32
  kernels where GP104's FP16 (1/64 of FP32) would be the wrong tool. The P100 and Titan Xp / P40 builds compute what they did:
  we compared them kernel by kernel before merging. Also merged: **`FNX_ROWS_K2560`** (Leachman-p100,
  [#69](https://github.com/Megla123/Scream-P100/pull/69)), an opt-in decode kernel for Flash-Next's 2560-value expert rows with
  the same sums (+3 % fresh writing on two P100, +8-11 % with four cards), and **`--rope-scaling none`** (ggppdk,
  [#67](https://github.com/Megla123/Scream-P100/pull/67)), which keeps a GGUF's native RoPE frequencies past the trained length.
- **18 Dec 2026:** 🤝 **q4e on two Tesla P40 24 GB** (spamferkel, [#61](https://github.com/Megla123/Scream-P100/pull/61)): the
  Titan Xp build (`ARCH=sm_61`) with a 384k, four-slot profile (`profile/qwen4-35b-q4e-p40-384k.template.json`):
  **117.9 tok/s** one chat, **151.3** with four at once, a cold 12k prompt read at 1,076.
  [docs/Q4E.md](Q4E.md#tesla-p40-sm_61-24-gb-cards). Also merged: GGUFs whose named tensors come in other types get
  converted at load (ggppdk, [#65](https://github.com/Megla123/Scream-P100/pull/65)); docs/Q4E.md now says which read switches
  are off unless set.
- **17 Dec 2026:** 🤝 **Agents lose less of their conversations on q4e.** When parking would throw out another conversation, the
  parked one a prompt goes on from now changes places with slot 0's (`Q4E_PARK_SWAP`), and a prompt parked as read or a dead
  branch (a turn cut at the thinking budget and sent again) throws out only older forms of itself. Two agents with a 1,200 MiB
  parking pool: **362,964 → 145,585** prompt tokens read again and 259 → 148 s for their 16 calls, the same replies.
  [Details](Q4E.md#swapped-not-thrown-out-17-dec-2026)
- **16 Dec 2026:** ⚡ **Faster long prompt reads on q4e.** A new kernel for the read's sparse attention (`Q4E_PF_QSA2=1`, the same
  bits, now in both configs) and an opt-in higher power limit while a long prompt is read (`Q4E_READ_POWER=185`: the engine raises
  the cards' limit for reads of 8,192 tokens or more and puts it back 2 s after; it needs sudo without a password for `nvidia-smi`).
  A 36k read in the four-chat config **1,761 → 2,076** tok/s (+18 %), one chat **1,857 → 2,239** (+21 %), every answer the same bit
  for bit. [How, and the numbers](Q4E.md#a-higher-power-limit-while-reading-16-dec-2026).
- **12 Dec 2026, evening:** ⚡ **UD-Q5_K_XL to 262k on two 16 GB cards, more K/V on the cards for every Qwen4 weight.** q4e now
  stores Q6_K experts without their 14-byte pad (the same bits): UD-Q5_K_XL leaves 1.66 GB a card instead of 1.28, so
  `--quant q5_k_xl` sets up one chat of **262,144** positions (was 24,576), and UD-Q4_K_XL's four-chat config keeps 35,200
  positions on the cards instead of 21,792 (writing right after a 36k read 121.6 → 127.7). UD-Q5_K_XL's Q6_K token table now
  feeds the MTP fold too: its fresh writing **156.5** (was 146.4), code edits **305 / 321**. UD-Q3_K_XL's four-chat config
  reads in chunks of 4096: a 36k read **1,820** tok/s (1,727). [Numbers](Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- **12 Dec 2026:** ⚡ **UD-Q3_K_XL on q4e.** `setup.sh --model qwen4_35b --quant q3_k_xl`. New IQ3_S / IQ4_XS expert kernels; 5.4 GB
  smaller, so 270k positions of K/V stay on the cards instead of ~46k: writing right after a 36k read **137** tok/s against
  UD-Q4_K_XL's 122, fresh writing 153 against 151, code edits ~4 % slower. [Numbers](Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- **12 Dec 2026:** ⚡ **More Qwen4-35B-A3B weights on q4e.** `setup.sh --model qwen4_35b --quant q5_k_xl` sets up Unsloth's
  UD-Q5_K_XL, `--quant abliterated` SC117's abliterated UD-Q4_K_XL (no refusals; the same speed, context and configs as
  UD-Q4_K_XL). UD-Q5_K_XL is not measurably better on two 16 GB cards: the same perplexity on English and code
  (its context and speed: the entry above). [Numbers](Q4E.md#other-weights-ud-q3_k_xl-ud-q5_k_xl-and-an-abliterated-ud-q4_k_xl).
- **11 Dec 2026:** 🔁 **q4e no longer reads a whole prompt again after a thinking cut.** Strata's server ends the thinking at
  its budget and sends the prompt again with the thinking and a wrap-up; q4e goes back to the checkpoint at the prompt's end
  and reads only the rest. A prompt that came back from the parked ones (the same prompt sent again) had no such checkpoint,
  and a conversation in slot 0 that shared the prompt without one was taken over the parked prompt: both read the whole
  prompt again. A 14.8k prompt, 1,500 tokens greedy: 19.2 s (79 tok/s after the first token) → **10.8 s (142 tok/s)**, the
  same answers; the same prompt sampled after another one: 20.4 → 12.0 s. [Details](Q4E.md#a-prompt-read-again-11-dec-2026).
- **10 Dec 2026:** 🤝 **Two agents at once on q4e.** An agent harness's two subagents (prompts of 10k-40k tokens, sampled) ran
  one after the other: the second one's prompt fit no extra slot of 8,192 positions, Strata's server gave up after ~2
  minutes and the agent got an empty stream, and a sampled conversation in a slot took no drafts. Now the extra slots can
  differ in size (the four-chat config: 32,768, 8,192, 8,192), a prompt for an extra slot is read in slot 0's chunks
  (slot 0's own conversation parked for the moment: an 8.9k prompt in 5.5 s instead of ~31 s), a conversation that fills its
  slot goes on in slot 0 instead of its reply ending, sampled conversations draft in the slots (88 → 118-141 tok/s alone in
  a slot), and Strata's server waits up to ~40 minutes for a slot, a try a second (`setup.sh` upgrades a checkout taught
  before). Two 14k prompts 15 s apart, 2,500 tokens each, at 125 W: the second's first token after 8.0 s instead of 28.1,
  both done in 53.6 s instead of 71.5; greedy answers the same, token for token. A `profile.json` written before keeps
  its slots: delete it (or set `"Q4E_SLOT_CTX": "32768,8192"` and `"Q4E_KV_KEEP_TIER_MIB": "1400"`) to get the new ones.
  [Details](Q4E.md#two-agents-at-once-10-dec-2026).

- **8 Dec 2026:** 🆕 **q4e becomes Qwen4-35B-A3B's engine, in two configs.** `setup.sh --model qwen4_35b` now sets it up on
  q4e (`bash engine-q4e/build.sh` first) and writes two configs: `profile.json`, four chats at once, and `profile-one.json`,
  one chat at a time, whose read takes chunks of 4,096 tokens in the extra slots' memory (+6 %). Ten speedups that keep every
  bit are now on by default (`Q4E_OFF=name` turns one off; [the list](Q4E.md#settings)): the router's weights read as
  the BF16 they are, blocks of 16 warps for the windows' dense products from three rows on, the read's and the windows'
  attention with the next tile in flight, and the ones of 7 Dec. At 125 W a card: fresh writing **155.7**, code edits
  **300 / 312**, a 36k read **1,889** with one chat (1,774 in the four-chat config), four chats at once **220 / 285**
  tok/s in all (fresh / edits); `strata-split-2`'s build (7 Dec): 151.5, 272 / 281, 1,718. q4e reads pictures since the
  night of 7 Dec. `strata-split-2`'s Qwen4-35B-A3B build stays (`--engine split`). An existing `profile.json` is kept: delete
  it to get the new configs; an old q4e profile runs the new engine as it is.
- **7 Dec 2026, evening:** 🆕 **Qwen's MTP update for Qwen4-35B-A3B**, for both engines: `setup.sh` takes Unsloth's revision
  `400b9113` and updates a first shard of the release before it in place (only the draft layer's 594 MB are new; the answers
  are the same). At 125 W: fresh writing `strata-split-2` 144.2 → 151.5, q4e 146.5 → 152.5. q4e also gets three more exact
  switches on by default or in the profile (the indexer's q | k as one BF16 projection with ~109 MB a card more for the K/V
  cache, a faster one-block selection `Q4E_SELR=2`, a staged attention combine): at 125 W, against `strata-split-2` in the
  same window, code edits 291 / 303 vs 272 / 281, writing at 30k 133.7 vs 125.6, at 266k-748k +17 to +27 %; still behind
  right after a long read (127 vs 133) and at 137k ([docs/Q4E.md](Q4E.md#numbers-8-dec-2026-125-w-a-card)).
- **7 Dec 2026:** ⚡ **`q4e` passes `strata-split-2` for one conversation too** (185 W a card, both in the same window): fresh
  writing 147.1 vs 146.2, code edits 307 / 321 vs 274 / 287, a 36k read at 1,999 vs 1,911 tok/s, every long read from 30k to
  748k faster, writing at 266k-748k +6 to +20 %; four chats at once 222 / 307 tok/s in all (fresh / edits). Seven new
  switches, each keeping every bit, on in the release profile ([docs/Q4E.md](Q4E.md#settings)); `run.sh` interleaves
  host memory over both sockets of two-socket boards. Still behind: writing right after a long read and at 30k-137k; no
  pictures yet.
- **6 Dec 2026:** 👥 **`q4e`, our own engine for Qwen4-35B-A3B, serves several conversations at once.** Written from scratch
  (`engine-q4e/`), served by Strata v0.2.9's server (`setup.sh --model qwen4_35b --engine q4e`).
  - Up to four conversations share each step on the cards, each with its own MTP and prompt-lookup drafts. Every answer is
    bit for bit the one it gets alone (checked with 2, 3 and 4 at once, with and without drafts, and through the server).
  - On our two P100 at 125 W a card, 768k profile: four fresh answers at once **215 tok/s** in all, four code edits **237**,
    two fresh answers **171**. `strata-split-2` with its own batching on the same test: 197, 227 and 168, and its fresh
    answers differ from the ones they get alone.
  - Conversations are parked in host memory between turns, so a chat's next turn reads only what is new.
  - `strata-split-2` stays the engine for one conversation at a time (faster right after long reads and at 30k-137k). Both
    read pictures. [Several conversations at once](../README.md#-q4e-one-chat-or-several) · [docs/Q4E.md](Q4E.md).

- **5 Dec 2026:** ⚡ **Qwen4-35B-A3B writes 20 % faster and reads 6 % faster, the same answers.** Three changes in its
  build, measured back to back on our two P100 at 125 W a card with the 768k profile, through Strata's server:
  - Keoian's Q5_K prompt tiles ([#30](https://github.com/Megla123/Scream-P100/pull/30)): a 36k read 1,590 -> 1,691 tok/s.
  - Keoian's `FNX_FOLD_ALL` ([#29](https://github.com/Megla123/Scream-P100/pull/29)), a launch a layer less, and new hc and
    expert row kernels for the decode windows (`FNX_ROWS_W`, from a contributor's patch set): fresh writing 120.9 -> 145.2
    tok/s, code edits 230.7 / 240.0 -> 272.0 / 284.5, the answer after a 36k read 114.3 -> 137.4.
  - The code edits' answers are byte for byte those of 4 Dec's engine.
  - Deep in one conversation the writing gains hold: 123.6 tok/s at 137k (103.4), 95.4 at 529k (84.2), 82.1 at 748k (72.7);
    reading 1,632 / 1,200 / 956 tok/s (1,543 / 1,136 / 888).
  - Also merged, off by default: Keoian's DFlash 2 drafter for this model ([#28](https://github.com/Megla123/Scream-P100/pull/28),
    `FNX_DFLASH2`): code +12 to +18 % on their machine. `setup.sh` does not download it yet; see
    [docs/QWEN4-35B.md](QWEN4-35B.md#a-dflash-2-drafter-beside-the-mtp-layer-fnx_dflash2-off-by-default).
  - Rebuild with `MODEL=q35 bash build.sh` and add `"FNX_FOLD_ALL": "1"` and `"FNX_ROWS_W": "1"` to the `env` of your
    `profile.json` (or delete it and run `setup.sh` again).

- **4 Dec 2026:** 🆕 **Qwen4-35B-A3B, on the day it came out.** Alibaba's new 35B MoE has Flash-Next's architecture, only
  smaller, so the split engine runs it in a build of its own (`MODEL=q35 bash build.sh`, `setup.sh --model qwen4_35b`).
  - Unsloth's UD-Q4_K_XL fits on the two cards with every expert, so nothing streams over PCIe for a short context.
  - On our two P100 at 125 W a card: **121 tok/s** fresh writing, **230 / 241** on code edits (Python / Markdown), **1,594**
    tok/s reading a 36,406-token prompt (1,767 at 185 W). llama.cpp did 42 / 554 on the same cards.
  - A 768k context. Deeper in one conversation, reading and writing slow down: at 529k tokens, a read runs at 1,136 tok/s
    and writing at 84; at 748k, 888 and 73.
  - New in the engine: Q6_K experts repacked into half blocks for Pascal's 48 KB of shared memory, the GGUF's merged
    tensors read as their parts, the draft layer from the GGUF, and P100 attention kernels for 8 query heads a KV head.
  - First tokens against llama.cpp: median KL 0.0013 on 16 prompts, the same first token in 16.
  - Measured on one machine only: [docs/QWEN4-35B.md](QWEN4-35B.md).
  - **Later the same day:** pictures, by danieldiaspt ([#26](https://github.com/Megla123/Scream-P100/pull/26)):
    Unsloth's projector, with the encoder on the CPU. They tested UD-IQ4_XS on their two P100; on ours, with UD-Q4_K_XL at
    768k, 12 of 12 picture requests came back right and text speeds did not change. A 1920 x 1080 picture takes 12 to 36 s,
    by the processor. [Details](QWEN4-35B.md#pictures).


- **3 Dec 2026:** 🤝 **A community port to AMD: the split engine on two Radeon Instinct MI25.** bicktwister's
  [Scream-GFX900](https://github.com/bicktwister/Scream-GFX900) builds `strata-split-2` for gfx900 (Vega 10) through HIP.
  Their numbers, on their machine: Flash-Next IQ3_S writes at 26-27 tok/s and reads a 3.1k-token prompt at about 368 tok/s
  (4k context, both cards on PCIe 3.0 x4, 64 GB of RAM); llama.cpp with ROCm on the same cards writes at 5.0 tok/s. It is
  their fork, not part of this repository, and we have not run it.

- **2 Dec 2026 (later):** 🦑 ⚠️ **Inkling 2 Mini can read long prompts 9-15 % faster: an opt-in, lossy.**
  `INK2_READ_EXPERTS=3,3,8` reads a prompt with 3 instead of 8 experts a token in the first two of the loop's three passes.
  The third pass, the prompt's last 2,048 tokens and every written token stay full.
  - On our two P100 at 125 W a card (512k): a 4k prompt is read at 916 tok/s instead of 840, a 30k prompt at 856 instead of
    747, a 120k prompt at 530 instead of 480. Writing is the same.
  - **Off by default.** Without the switch the build gives the same tokens as before (56 of 56 prompts) and the same logits
    after 4k, 30k and 120k prompts. With it, every prompt of up to 2,048 tokens still gives the same tokens.
  - With it, a paragraph and a function came back word for word from a 30k prompt, six of six needles were found up to 128k,
    and 107 of our tasks scored the same (93). After a long prompt the wording can differ.
    [Details](INKLING2.md#lighter-reading-an-opt-in-long-prompts-read-9-15--faster-p84-2-dec).

- **2 Dec 2026:** ⚡ **Short reads in the exact UD-Q4_K_XL are up to 20 % faster, the same bits.** A read of fewer than
  768 new tokens, such as a chat's next turn or a tool's result, now copies in only the experts its tokens pick, after
  each layer's router (`FNX_PF_STAGE_USED=768` in the two UD-Q4_K_XL templates).
  - On our two P100 at 125 W a card (512k): 404 new tokens are read in 2.41 s instead of 2.91 (+20.5 %), and 512 in
    2.46 s instead of 2.79 (+13.2 %). From 768 tokens on, copying all of a layer's experts ahead is faster, so that stays.
  - Writing is the same (+0.5 %). The first-token logits are the same in 42 of 42 requests (KL 0), and so are the greedy
    answers. [Details](GUIDE.md#short-reads-copy-only-the-experts-they-pick-2-dec).

- **30 Nov 2026:** ⚡ **The exact UD-Q4_K_XL writes up to 11 % faster, the same bits.** The expert cache on the cards now
  counts how often each expert is used (`FNX_CLOCK_K=3`) and uses every VRAM slot it has (`FNX_EXPERT_DYN_GIB=20.16`).
  Deep in a chat, a new kernel stages the indexer's keys in shared memory (`FNX_QSA_STAGE=1`).
  - Against the build before, run in turn on our two P100 at 185 W a card (512k): code edits went from 61.5 to
    **67.6 tok/s** (+9.9 %) and Markdown edits from 64.6 to **71.5** (+10.6 %). Writing after a 510k read went from 34.2
    to **37.9** (+10.8 %), after a 134k read from 45.8 to 48.9.
  - Fresh writing +1.4 % (within the noise); reading the same.
  - The first-token logits are the same in 23 of 23 requests (KL 0). The cost is 1.2 GiB more page-locked RAM.
  - Only the two UD-Q4_K_XL templates set the new switches; every other profile and mode keeps its settings. With the
    switches off, the engine does exactly what it did before.
  - Also new, off by default: `FNX_NUMA_RING` (no gain on our server). [Details](GUIDE.md#faster-writing-for-ud-q4_k_xl-30-nov).
  - **Later the same day:** Keoian's learned stop rule `FNX_DRAFT_STOP_ISO` (#13) is now on by default in the UD-Q4_K_XL
    templates. On top of the above, at 125 W a card: fresh writing +2.5 %, sampled writing +3-4 %, writing after long
    reads +4-7 %, the same first-token logits (45 of 45) and greedy answers.
    [Details](GUIDE.md#keoians-learned-stop-rule-on-by-default-30-nov-later).

- **29 Nov 2026:** 🦑 **Both engines are on `main` now.** Inkling 2 Mini's own engine `ink2` (`engine-inkling2/`, the guide in
  [docs/INKLING2.md](INKLING2.md)) moved here from branch `inkling2`, next to the Flash-Next engine (`engine/`). One clone
  has both: `git clone https://github.com/Megla123/Scream-P100.git`. Each engine keeps its own `build.sh`, `setup.sh` and
  `run.sh`, and nothing of the Flash-Next engine changed. The last states before the merge are tagged `flash-next-2026-11-29`
  and `inkling2-2026-11-29`. Branch `inkling2` stays for a few weeks, but new work goes to `main`.

- **27 Nov 2026 (evening):** 🦑 **Inkling 2 Mini has a second drafter, DFlash 2: 8 % faster writing, 15 % in English** on
  branch [`inkling2`](INKLING2.md#dflash-2-a-second-drafter-8--faster-writing-p74-27-nov).
  Inco AI's and z-lab's [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafts a block of 8 tokens in one
  pass, and every written token is still the model's own. On our 56 prompts (512k, 185 W a card) writing went from 91.7 to
  **99.3 tok/s** against DSpark; English questions from 93.0 to **106.7**, code functions from 94.8 to 106.4. Nothing got slower,
  and deep in a chat it is about as fast as DSpark. `run.sh` uses it by default; `INK2_DRAFTER=dspark` keeps DSpark. It also runs
  on **one P100** (a choice there: faster fresh writing, slower edits) and with **several chats at once** (`INK2_MULTI=tpb`, the
  default there: 94.9 tok/s alone, 137.4 with 4). Also new: a **budget for the reasoning** by effort, so a reasoning that runs
  long is closed at a sentence end and the model answers. Under the budget the output is the same bit for bit.

- **27 Nov 2026 (mid-morning):** 🦑 **Inkling 2 Mini writes up to 18 % faster deep in a chat, every token the same** on branch
  [`inkling2`](INKLING2.md#attention-at-depth-the-int8-rows-up-front-p70-p72-27-nov):
  the full layers' attention now reads its int8 K and V rows up front, in 16-byte loads that arrive while it works
  (`INK2_ATT_PV`). One visit at 240k went from 1,521 to 979 µs. At 240k tokens deep, writing went from 36.8 to **43.5 tok/s**
  without drafts and from 38.4 to **42.2** with them; at 128k it went from 47.7 to 52.8 and from 50.8 to 53.3. Short prompts and
  reading are unchanged. Longer drafts at depth were tried and left out (6-10 % slower).

- **27 Nov 2026 (morning):** 🦑 **Inkling 2 Mini's agent no longer stops without a word on a looping tool call** on branches
  [`inkling2`](INKLING2.md#loops-in-the-reasoning-the-answer-or-a-tool-call)
  and [`inkling2-m40`](https://github.com/Megla123/Scream-P100/blob/inkling2-m40/docs/INKLING2-M40.md#loops-26-nov): a call
  whose JSON repeats itself is cut where it began, and the model writes on after a system message that says so
  (`INK2_LOOP_CALL`); a reply that ends in a loop again says "[ink2_server] I stopped here" to the user. While a long prompt
  is read, `/slots` now gives llama-server's `n_prompt_tokens_total`, `_cache` and `_processed` (the last estimated from the
  reading cost by depth), so a chat app's progress line shows the real reading speed. Without a loop the replies are the same.

- **26 Nov 2026 (late evening):** 🦑 **Inkling 2 Mini's loop guard holds at 125k of context** on branches [`inkling2`](INKLING2.md#loops-in-the-reasoning-the-answer-or-a-tool-call)
  and [`inkling2-m40`](https://github.com/Megla123/Scream-P100/blob/inkling2-m40/docs/INKLING2-M40.md#loops-26-nov): a
  reasoning that goes over the same points again under new numbers is now cut (`INK2_LOOP_MASK`), and so is an answer or a
  tool call that repeats a paragraph (`INK2_LOOP_PAR`), long before the old 16,000-character limit; cycles of 2-3 tool calls
  are seen across turns too. At ~126k tokens of context, an answer that ended in 154 copies of one line now stops after the
  first; requests without a loop give the same tokens as before. The M40 branch's server gets the same guards.

- **26 Nov 2026 (evening):** 🦑 **Inkling 2 Mini on one P100 writes 27 % faster, every token the same** on branch [`inkling2`](INKLING2.md#one-p100-27--faster-writing-the-same-bits-26-nov-evening):
  `build/ink2_1c` is now built from the two-card sources, so today's exact patches are in it, and its cache of RAM experts also
  gets 0.8 GiB of slots in the reading path's buffers that writing never touches (p63, on in `run.sh`). Fresh writing 38.9 →
  **49.4 tok/s**, the edit 54.7 → **78.9**, writing after a 34.7k read 31.0 → 40.2, reading unchanged, 0.5 GiB less RAM;
  measured on both our cards side by side.

- **26 Nov 2026 (afternoon):** 🦑 **Inkling 2 Mini's server breaks a loop across turns** on branch [`inkling2`](INKLING2.md#loops-in-the-reasoning-the-answer-or-a-tool-call):
  when a coding agent's conversation ends in the same tool call with the same result 3 times (`INK2_LOOP_TURNS`), the
  model gets a system message that it is looping, and the same call written anyway is dropped. On a real 17-times loop
  rebuilt from an agent's database, the model changed its approach at 3, 4 and 10 repeats; other requests are unchanged.

- **26 Nov 2026 (midday):** 🦑 **Inkling 2 Mini reads over 1,000 tok/s and writes up to 16 % faster deep into a long
  context** on branch [`inkling2`](INKLING2.md#attention-at-depth-and-two-reading-chunks-at-once-p59-p61-pr-15-26-nov)
  (the same bits). Keoian's [#15](https://github.com/Megla123/Scream-P100/pull/15) reads two chunks of a prompt at once, so
  one chunk's exchange between the cards crosses PCIe while the other computes: on our two x16 cards at 185 W 981 → **1,031
  tok/s** at 4k, +3.7 % at 30k, and it is on by default now. A draft window's rows now read the full layers' keys and values
  once instead of once a row, and the attention's parts are joined by more blocks: writing with drafts at a depth of 64k /
  128k / 240k tokens 76.7 / 46.0 / 33.2 → **81.2 / 50.8 / 38.4 tok/s**. Short prompts write as before, every answer the same.

- **26 Nov 2026:** 🦑 **Inkling 2 Mini writes 15 % faster** on branch [`inkling2`](INKLING2.md#writing-faster-the-argmax-on-the-cards-and-less-waiting-p47-p57-26-nov)
  (p47-p57, the same bits). Each card now picks the next token itself instead of sending 0.4 MB of logits a row to the host,
  the cards swap a single token's values as 8-byte words with a sequence number (no fence, no flag), a full-attention
  layer's parts are joined in parallel, and a new conversation no longer waits for a checkpoint buffer to be page-locked.
  On 56 prompts at 512k (185 W a card): 79.9 → **91.6 tok/s** with drafts and 62.6 → **72.4** without, every answer the same;
  at a depth of 240k tokens 27.3 → 33.3 without drafts (+22 %); on the shared test set fresh writing 71.4 → 81.4 and edits
  139 → 171; reading as before. Every change has a switch whose old value runs the old code; the drafter is the same.

- **24 Nov 2026 (morning):** 🦑 **Inkling 2 Mini reads 3 % faster on every load** on branch [`inkling2`](INKLING2.md#two-cards-on-the-one-card-sources-the-exchange-by-numa-node-p38-p41-24-nov)
  (p38-p41, the same bits). On a two-socket server with a card on each, the reading exchange's page-locked buffers landed on
  whichever NUMA node the loading thread ran on, and reading 4k / 30k prompts was 947 / 828 or up to 984 / 851 tok/s by the
  load; the engine now allocates each card's buffers on that card's node (`INK2_NUMA`, it prints where they landed): 980-984 /
  851 on every load. Writing with drafts after a 30k prompt is 1.7 % faster (a draft window's attention rows side by side),
  and two cards now run on the one-card build's sources with every expert in VRAM.
- **24 Nov 2026:** 🦑 **Inkling 2 Mini: several chats at once** on branch [`inkling2`](INKLING2.md#several-conversations-at-once-ink2_tpb-ink2_pp-24-nov),
  two test builds. Until now the engine wrote for one request at a time, and a second agent waited for the first answer.
  `ink2_tpb` keeps production's layout and gives each conversation a slot of its own on both cards; the writing pieces of
  up to 4 conversations share one pass over the experts and the dense matrices, while each conversation's attention and
  convolutions run with the rows it would have alone, so no sum changes. 1 / 2 / 3 / 4 agents: 86 / 121 / 134 / 136 tok/s
  in all (~85 one after another before); a single chat is bit for bit `ink2_v1`, and a long read no longer stalls the
  writers (first token after 0.6-1.3 s, 4.5-6.8 without interleaving the read). `ink2_pp` puts half of the layers on each card and passes the
  hidden state between them, so the cards work on different conversations: 61 / 108 / 148 tok/s with 1 / 2 / 4, 162-166
  with 6. In both, every conversation's tokens and logits are the same alone and together.
- **23 Nov 2026 (late evening):** 🦑 **Inkling 2 Mini: reasoning effort low by default** on branch [`inkling2`](INKLING2.md#reasoning-effort-low-by-default-23-nov).
  A request that names no effort (Open WebUI sends none) now gets low (0.2) instead of 0.9: on our quality sets low gave
  45/45 functions in 29.6k tokens, medium (0.7) 42/45 in 52.0k with 3 empty answers. Effort none without tools answers
  without reasoning, and a tool call written without its comma before `args` is read as a call. Sampling at temperature 1.0
  over the whole vocabulary was tried and left out (7/45 functions).
- **23 Nov 2026 (evening):** 🦑 **Inkling 2 Mini on one P100** on branch [`inkling2`](INKLING2.md#one-p100-ink2_1c-23-nov): `ink2_1c`,
  the same engine for one card. The whole model does not fit (experts 15.4 GiB), so the experts used most stay in VRAM by a
  plan from routing traces and the others wait in page-locked RAM; after each layer's routing the card copies the picked RAM
  experts into an LRU cache of its own (on written text a fixed choice hit only 85 %, the cache cut the PCIe bytes by ~40 %),
  and the reading path stages them in groups. Exact: 40.2 tok/s fresh, 41.1 edit, 378 reading 34.7k, 45/45 functions,
  16/16 English, 12/15 Slovenian (as two cards) within 8 GB of RAM. `INK2_LOSSY=1` (the last 4 layers' Q8 experts
  requantized to NVFP4 at load): 48.0 / 45.6 / 396 within 6 GB, 43/45 functions. Writing is 55-65 % of two cards, reading
  about half.
- **23 Nov 2026:** 🦑 **Inkling 2 Mini reads short pieces 18-22 % faster** on branch [`inkling2`](INKLING2.md#short-pieces-read-faster-p25-p27).
  Since conversations keep their place, most requests read a few dozen to a few hundred new tokens, and such a piece had a
  fixed cost of ~270 ms. Most of it was the last 4 layers' experts, which are Q8_0 and still went through f32 copies and a
  cuBLAS call an expert: now they go straight from their int8 bytes by the NVFP4 experts' tiles (the same weights, KL of the
  last row 10⁻¹¹ to 10⁻¹³), experts get tiles of 8 and 4 tokens (the same bits), and the reading path starts at 31 tokens.
  After a 16k conversation: 64 / 128 / 256 / 512 new tokens in 251 / 336 / 484 / 762 ms (were 322 / 409 / 562 / 837), 40 in
  237 (290); a prompt from token 0 at 4k / 14k / 40k: 965 / 917 / 798 tok/s (924 / 894 / 783). Writing is the same to the
  token; functions 45/45, English 16/16, Slovenian 12/15, Koda's edits 24/26, as before.
- **22 Nov 2026 (evening):** 🦑 **Inkling 2 Mini: a chat keeps its place** on branch [`inkling2`](INKLING2.md#conversations-keep-their-place-p21-p23).
  The engine kept one snapshot at the prompt's end, so a chat app that moves a note to the newest message, a shortened
  history, an answer over 3k tokens or another conversation in between made it read the whole prompt again (~20 s at 16k).
  Now checkpoints in RAM (278 MiB each, where messages start) and parked conversations (their KV rows in RAM, up to 32 GiB)
  bring it back: the next turn of a 16k chat reads 106 tokens and answers after 0.76 s, a 38k conversation comes back from
  RAM in 0.8 s instead of 51.5, with the same logits as reading from token 0. A tokenizer that stays up (~10 ms instead of
  ~900) now takes code as written (the old call turned a written `\n` into a newline). Merged launches in writing, the same
  bits. Against the morning build on the same prompts: writing without drafts 56.4 → 62.2 tok/s, with drafts 82.1 → 83.9,
  the test set's fresh answers 67.2 → 71.2, a Python file edit 75.2 → 94.2; functions 45/45 (43/45), Koda's edits 24/26
  (24/26), English 16/16, Slovenian 12/15 (the same). A cold 37.6k read pays ~1 s for its checkpoints (761 tok/s, was 775).
- **22 Nov 2026 (noon):** 🦑 **Inkling 2 Mini reads 30-37 % faster** on branch [`inkling2`](INKLING2.md#reading-faster-p19),
  still all in f32: at a 256k context a 4k / 14k / 40k prompt now reads at ~940 / 887 / 776 tok/s (was 717 / 655 / 571), a
  37.6k one at 790 (578; Flash-Next Q4 exact: 802). The full layers' query blocks are sized by the prompt instead of the
  longest context, the 512k mode's shared scratch is used at 256k too (0.43 GiB less VRAM), the NVFP4 experts run one CUDA
  block a tile of 64 / 32 / 16 tokens from a list (gate_up 18.2 → 14.2 ms, the same bits), and the cards' sums travel in 4
  slices while the next slice is made. Quality against the build before on the same sets: English 16/16, Slovenian 12/15,
  Koda's edits 24/26 (before: 25/26 at a 256k context, 24/26 at 64k), functions 43/45 (44/45): one task flips with
  the new order of the sums.
- **22 Nov 2026:** 🦑 **Inkling 2 Mini: 512k and pictures** on branch [`inkling2`](INKLING2.md).
  `run.sh DATA 256k` or `512k`: at 512k the full layers' KV rows past 32,768 are int8 (groups of 32, an f16 scale) and
  buffers that never run at once share memory, 15.24 GiB a card; below 32k the output is the 256k mode's bit for bit, the
  speed the same (fresh 67.2, edits 127.8, a 37.6k read 581 tok/s), past it KL ~4·10⁻³ against f16 (our f16 against
  llama.cpp: 1.2·10⁻²); a needle found at 496,073 tokens. Pictures through the model's vision projector (llama.cpp's mtmd
  on the CPU, ~20 s for 1600×900), in both options. Measured on our machine only.
- **21 Nov 2026 (evening):** 🦑 **Inkling 2 Mini with an engine of its own** on branch [`inkling2`](INKLING2.md):
  Thinking Machines' 26.4B looped MoE on the same two P100, the whole model in VRAM, every sum exact. 56.6 tok/s fresh
  writing (78.8 with the DSpark drafter and prompt lookup), edits 100-127, reading 794 tok/s at 4k and 646 at 36k, context
  up to 262,144; llama.cpp `690b87d` on the same cards: 13.0 and 143. Its greedy outputs match llama.cpp's. Measured on our
  machine only.
- **21 Nov 2026 (afternoon):** the **Coder on 32 GB of RAM** without lossy speed-ups (`bash build.sh --32g`, then
  `setup.sh ... --model q4_k_xl --coder --ram 32`): the Coder's experts on UD-Q4_K_XL with exact routing (λ 0, no
  `FNX_ONEHOP`), on the 32 GB mode's low-RAM engine. Its answers are the Coder's with 96 GB, bit for bit (KL 0 in 150 of
  150 requests, every answer the same to the character). In a 28 GiB memory cgroup: fresh writing 50.1 tok/s (96 GB:
  59.3), code edits 70-75 (100-101), a 36k read 987 (802); the fast 32 GB profile in the same window: 68.9, 124.0-124.5
  and 987 (lossy). It pins 19.6 GiB of RAM, at most 22.5 GiB with the engine's own memory. There is no Q4 file of the
  Coder on Hugging Face; the mask over Unsloth's file picks the same experts ([details](GUIDE.md#32-gb-of-ram)).
  Nothing to rebuild if your `build-32g/` is from 19 Nov's evening release or later.
- **21 Nov 2026:** ⚠️ a test build for Tencent's Hy4 flash, on a branch of its own: Xylolabs's IQ3_XXS, 64k context, 27.0 tok/s fresh
  writing, 28-35 edits, 294 tok/s reading, later that day 337, or 442 with f16 sums. Replaced on 24 Dec 2026 by `engine-hy41/` for Hy4.1 flash; the
  branch is gone.
- **20 Nov 2026:** ⚠️ a **test build for two Tesla M40 24 GB** (Maxwell) on branch [`m40-2x`](https://github.com/Megla123/Scream-P100/blob/m40-2x/docs/M40.md):
  the engine we ran on our second server until we sold it. ISTA-DASLab's IQ3_XXS, 256k context, 32 GB of RAM: 45.7 tok/s
  fresh writing, 62.9 / 66.7 edits, 420 tok/s reading 38.9k tokens. Measured on that one machine only.
- **19 Nov 2026 (evening):** the **exact UD-Q4_K_XL on 64 GB of RAM**, with the full 512k context (`bash build.sh --32g`,
  then `setup.sh ... --model q4_k_xl --ram 64`): the 32 GB mode's low-RAM engine with the profile's own settings, the
  experts the cards do not hold in a RAM tier of up to 25 GiB a card and in the model files. The same answers as with
  96 GB (first-token logits identical, KL 0). In a 58 GiB memory cgroup: fresh writing 37.6 tok/s (96 GB: 53.3), edits
  43-47 (62-65), and every new prompt reads about 13.5 GB from the disk, which our 0.5 GB/s array needs about 23 s for;
  at 510k tokens it still wrote at 23.5 tok/s ([details](GUIDE.md#ud-q4_k_xl-on-64-gb)). The low-RAM engine got
  three changes for it (the tier sized by need, the K/V pool's borrowed slots' experts kept in it, the copies down in two
  parts); the 32 GB mode on it: about the same speed, 45 of 45 functions and 16 of 16 English questions again, in 2 GiB
  less RAM. Rebuild with `bash build.sh --32g`.
- **19 Nov 2026 (afternoon):** ⚠️ the fast UD-Q4_K_XL on **32 GB of RAM** (`bash build.sh --32g`, then
  `setup.sh ... --model q4_k_xl --fast --ram 32`): no expert pinned in RAM; the ones the cards do not hold are read from
  the model files into a 19 GiB RAM tier, which keeps what the cards give up. In a 28 GiB memory cgroup: fresh writing
  68.2 tok/s (69.9 with every expert pinned), code edits 121 (125), a 36k read 770 (909); 45 of 45 functions and 16 of 16
  English questions ([details](GUIDE.md#32-gb-of-ram)). It has an engine of its own (`engine-32g/`'s patches on
  `engine/`, built into `build-32g/`): the engine and profiles you run now do not change.
- **19 Nov 2026:** ⚠️ a **fast, lossy UD-Q4_K_XL profile** (`setup.sh --model q4_k_xl --fast`): the Coder mask, λ 1.0 and
  `FNX_ONEHOP=2` on the same file and engine. Fresh writing 52.3 → 73.9 tok/s, code edits 60.2 → 125.1, writing code
  50.8 → 85.6. Its answers are worded differently from the exact profile; on our own 45 functions with hidden tests,
  26 edits and 16 English questions it did about as well, in four loads. For code and English only ([why](GUIDE.md#fast-ud-q4_k_xl)).
  The task set is in `bench/coding/`. The exact profiles do not change.
- **18 Nov 2026:** UD-Q4_K_XL draft-layer norm per stream (`FNX_MTP_NORM_STREAMS`) and 150 more expert slots per card.
  Fresh writing is 3.3 % faster with the same answers, and writing at a depth of 58.5k is 1.7-4.3 % slower. To get it,
  rebuild and update `profile.json` ([how](GUIDE.md#unsloths-ud-q4_k_xl)).
- **17 Nov 2026:** 96-row prompt jobs for IQ3_S and Edge0-145B, so long reads are 5.3 % and 3.2 % faster.
- **16 Nov 2026:** UD-Q4_K_XL with 96-row jobs and kernel mode 6: a warm 36k read is 33 % faster in our test chain
  (the benchmark's cold read +4 %).
- **14-15 Nov 2026:** Edge0-145B support: its latent experts in NVFP4, with D and U split by group across the cards.
- **13 Nov 2026:** UD-Q4_K_XL kernels (Q4_K, Q5_K, Q5_1, Q8_0), the 64 GB mode and the Coder expert mask.
