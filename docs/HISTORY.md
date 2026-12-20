# How the port came about

This is the story of `strata-split-2`, our P100 port of Strata's split engine. The engines we wrote from scratch have their
own: `q4e` for Qwen4-35B-A3B and several conversations at once in [Q4E.md](Q4E.md), `ink2` for Inkling 2 Mini in
[INKLING2.md](INKLING2.md).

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
- **21 Nov 2026 (morning):** the Hy4 flash test build reads faster: 337 tok/s instead of 294 on a 14,302-token prompt, and
  **442 tok/s** with f16 sums (`HY4_PF_F16=7`, off by default; on our test sets within one question of the first build). The sparse
  attention in one pass straight from the cache, expert kernels that skip empty token columns (the same bits), and f16 sums
  for the dense matrices, the experts and the window attention ([branch `hy4-test`](https://github.com/Megla123/Scream-P100/blob/hy4-test/docs/HY4.md)).
- **21 Nov 2026:** ⚠️ a **test build for Tencent Hy4 flash** on branch [`hy4-test`](https://github.com/Megla123/Scream-P100/blob/hy4-test/docs/HY4.md):
  an engine of its own for Hy4's Engram tables, sparse attention and latent experts, on the same two P100. Xylolabs's
  IQ3_XXS, 64k context, 96 GB of RAM: 27.0 tok/s fresh writing, 28-35 edits, 294 tok/s reading. Measured on
  our machine only.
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
