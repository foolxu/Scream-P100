# Scream-P100 on Kepler: the Quadro K6000 (sm_35) port

The first Kepler port of Scream-P100. It runs the q4e engine — Qwen4-35B-A3B — on a pair of
**Quadro K6000** (GK110, compute capability 3.5, 2012-era professional cards), plus whatever
else shares that architecture: the Tesla K40 (GK110), and the K80 (GK210, sm_37), which should run the sm_35 build.
The Quadro K5000 is GK104 (`sm_30`), which CUDA 11 no longer builds for.

The port is **additive**: the sm_60/sm_61 (P100/P5000) and sm_52 (M40) paths are untouched.
Four files, +48/−8 lines.

## Hardware and software this was verified on

| | |
|---|---|
| GPUs | 2× Quadro K6000 12 GB (GK110, sm_35), P2P works (2.13 µs card-to-card round trip) |
| CPU / RAM | Xeon E5-2697 v2 (Ivy Bridge — AVX but **no AVX2**), 128 GB DDR3 ECC |
| OS / kernel | Ubuntu 20.04.6, kernel 5.4.0-216-generic (GA kernel held) |
| Driver | NVIDIA 470.256.02 (R470 — the last driver branch for Kepler) |
| Toolkit | CUDA 11.8 (the last nvcc that compiles `sm_35`) |

## Why Kepler is a different beast

- **CUDA 12+ refuses `compute_35`** (minimum `sm_50`), and R470 is the last Kepler driver —
  so the toolkit is pinned to 11.8 and the repo's CUDA-12-only toolchain check has to be
  relaxed for this path.
- **CUDA 11.8's `cuda_fp16.h` emulates none of the four half2 ops on sm_35**
  (`__hfma2`, `__hadd2`, `__hmul2`, `__hsub2`). CUDA 12.x on sm_52 emulates three of them —
  which is why the upstream M40 shim supplies only `__hfma2`. The Kepler shim supplies all four.
- **CUDA 12's 3-argument `cudaGraphInstantiate(exec, graph, flags)` does not exist in 11.8**
  (the 5-argument form is what 11.8 has; `cudaGraphInstantiateWithFlags`, added in 11.4,
  takes the same flags). One version-guarded compat macro bridges the two.
- **The base window graph carried a latent misaligned-access bug.** It was not Kepler's: it
  faults on any card, and a 12 GB Kepler profile was the first to launch that graph. More below —
  the port's only real code fix works around it.
- **compute-sanitizer does not support Kepler** ("Device not supported"). Runtime debugging
  on sm_35 goes through standalone bisection (`q4e --model … --prompts … --greedy N` with
  `Q4E_GRAPH=0` / `Q4E_GRAPH_T=n` / `Q4E_XCHG=host`), not the sanitizer.

## The changes (4 files, +48/−8)

1. **`scripts/toolchain.sh`** — accept CUDA 11.8, but only for `ARCH=sm_35`; gcc ceiling
   for 11.x set to 11 (the rig builds with g++-9).
2. **`engine-q4e/build.sh`** — `ARCH=sm_35` maps to the same `-DQ4E_TITAN` f32 prompt path
   the sm_52/M40 build uses, plus `-Wno-deprecated-gpu-targets` (nvcc 11.8 warns on sm_35).
3. **`engine-q4e/src/q4e_sm52.cuh`** — the f16 shim extended: for `__CUDA_ARCH__ < 370`
   (Kepler), all four half2 ops are supplied in f32 (two FMAs / one add / one mul / one sub,
   rounded to f16 once). Guarded to pre-370 archs: CUDA 12 cannot build sm_35 at all, and
   sm_52 builds keep the header's own emulation (redefinition would be a compile error).
4. **`engine-q4e/src/q4e.cu`** — two changes:
   - a `#if CUDART_VERSION < 12000` macro mapping `cudaGraphInstantiate(e, g, f)` onto
     `cudaGraphInstantiateWithFlags(e, g, f)` — the four call sites stay untouched;
   - **the base-graph fix** in `window()`: when a window's `T` exceeds `Q4E_GRAPH_T`, the
     base graph is no longer launched — the window's parts run directly (the path the
     no-graph config has always used) with `s_T = T`, so the specialized kernels
     (`with_T` covers s_T = 1..16 = TS = TMAX) run instead of the generic ones.

### About the base-graph bug

The base window graph is captured at `s_T=0`: its kernels are the *generic* variants that
read the window size from device memory. Upstream never launches it — the default
(`Q4E_GRAPH_T` unset → TS) builds a graph per window size, so the base graph is dead code
in every upstream configuration. With UD-Q3_K_XL those generic kernels hit a misaligned access.
A memory-constrained profile (`Q4E_GRAPH_T=1` on 2×12 GB) is the first configuration ever
to launch the graph — and it faults on the first request. The fix above routes oversized
windows to the parts-direct path; specialized graphs (T ≤ GRAPH_T) and the direct path
both run clean on sm_35 (verified: standalone `--greedy` at 50.3 tok/s).

The root cause was found in review, on a GTX 1660 Super (`sm_75`), where the same kernel stops
with "misaligned address" too. The generic expert kernel `k_w_moe_gu` stages x with one pad
float after every 64 values (`stage_padded`: chunk c at 65·c), and `dotq2` hands an IQ3_S or
IQ4_XS quarter to `iq_dot64` at `xc + 65 * q`, where `iq_qdot` read x with 16-byte `float4`
loads. UD-Q3_K_XL's gate|up experts are IQ3_S / IQ4_XS, so the base graph faulted with that
model on every card. The exact-T kernels stage x 68 floats apart in an `__align__(16)` array
(`stage68`), and the MTP layer's experts are K-quants, so neither ever hit it. Since the merge,
`iq_qdot` reads x there with four plain loads (`iq_x4`), and the generic kernel gives the same
bits as `k_w_moe_gu3` for IQ3_S and IQ4_XS. The parts-direct path above stays: it is the
engine's own no-graph fallback, and it gives the same bits on every architecture.

## Running on 2×12 GB (the profile values that fit)

The maintainer's profiles assume 2×16 GB. On 2×12 GB these four values change
(`profile-one.json` / env):

| setting | value | why |
|---|---|---|
| `--max-context` | `40960` | 786432 is the 2×16 GB value; the card-KV reservation must fit the ~2 GB free per card after weights. 40960 still covers the 36k-token bench read. |
| `Q4E_GRAPH_T` | `1` | the default builds 2×(TS+1) graphs per family — instantiation OOMs on 12 GB cards. |
| `Q4E_PF_CHUNK` | `1024` | the chunked-read buffer scales with the half-chunk `(chunk+1)/2+4` tokens: 4096 → a ~575 MB allocation that does not fit; 1024 → ~145 MB. |
| `Q4E_FOLD` | `0` | the MTP fold needs its window graph at the generation window size; `GRAPH_T=1` caps graph building. Verification falls back to `batch_commit` — slightly slower generation, everything else unchanged. |

P2P stays on (the P2P self-check passes at 2.13 µs). With q3_k_xl (30.9 GB, ~10.5 GB
host-offloaded through the engine's RAM tier — by design), the engine loads in ~25 s and
serves with ~794 MB free per card.

Note: `Q4E_KV_KEEP_TIER_MIB` does **not** shrink the card-KV layout (it is sized by
max-context × layers — identical layout at 700 and 1000). To free VRAM, lower
`--max-context` or `Q4E_PF_CHUNK`, not the keep tier.

## Results — Qwen4-35B-A3B UD-Q3_K_XL, 2× K6000

One-shot `bench/bench.py` run right after load (the expert cache adapts to traffic; this
protocol matters), P2P + MTP drafting + prompt-lookup on:

| test | K6000 pair (this port, UD-Q3_K_XL) | P100 pair (q4e, UD-Q4_K_XL) |
|---|---|---|
| fresh (generation, 12 prompts × 300) | **55.8 tok/s** | 152.7 |
| edit py (1205-token generations) | **76.2 tok/s** | 291.2 |
| edit md (1226-token generations) | **78.9 tok/s** | 303.0 |
| long read (38,844-token cold read) | **134.6 tok/s** | 1,731 |
| long write (200 tokens after the read) | **50.8 tok/s** | 127.3 |

The P100 column is `bench.py`'s reference for q4e (`--ours qwen4_35b_q4e`: UD-Q4_K_XL, 125 W a card,
7 Dec 2026, a 36,406-token long read). The K6000 pair runs the smaller UD-Q3_K_XL.

- Draft acceptance on the edit test: **~97%** (1098 of 1131 draft tokens) — MTP + lookup
  speculation working as designed.
- The 36k-token cold read completes in ~4.8 minutes — the chunked-read architecture keeps
  memory bounded where a non-chunked engine would stall.
- Numbers are conservative: the fold is off (`FOLD=0`) and the read is host-spill bound.

### Comparison against llama.cpp on the same rig

llama.cpp (PR #30727 legacy-GPU patches), Qwen4-35B-A3B UD-IQ3_S, tensor split:
**110.5 tok/s pp512 / 15.6 tok/s tg128**. The q4e port generates at **3.6×** that rate
(55.8 vs 15.6), and ~5× with speculation (79 vs 15.6). Prompt processing is comparable at
short prompts (llama 110.5 tok/s pp512 vs q4e ~82 tok/s on a ~30-token prompt — the
chunking machinery's small-prompt overhead), but q4e sustains 134.6 tok/s on a 36k-token
read, a workload the baseline never demonstrated at scale on this rig.

## Reproducing

```bash
# driver + toolkit (R470 + CUDA 11.8; blacklist nouveau first — see below)
CUDA=/usr/local/cuda-11.8 ARCH=sm_35 bash engine-q4e/build.sh   # ~20 min, one core

# model + profiles (Python >= 3.10 required; uv works root-free)
bash setup.sh <data> --model qwen4_35b --quant q3_k_xl --models <models-dir> --no-pictures
# hard-link the shared shard-2 blob to the UD-Q4_K_XL name first — all UD quants share it

# serve (apply the four profile values from above)
bash run.sh <data> --config <data>/profile-one.json
```

Two environment gotchas on this hardware, learned the hard way:

- **Blacklist nouveau before installing R470** — it owns the GPUs at boot, and the nvidia
  module then fails with ENODEV ("No such device") even though DKMS built fine.
- **Disable suspend** (`systemctl mask sleep.target suspend.target hibernate.target
  hybrid-sleep.target`). On this rig the S3 resume path is broken (nvidia-resume service
  conflicts, xHCI errors) — an idle suspend is effectively a hard reset, and it will kill
  long builds and benchmarks mid-run.

## Known limitations

- The bench `medium` test's 72k-char step grows the conversation past the 40960 context
  cap (400). It needs a larger context window than 2×12 GB comfortably fits; everything
  else in the suite passes.
- `FOLD=0` costs a little generation speed versus the fold-enabled numbers.
- The Tesla K40 (GK110, sm_35) should work identically, and the K80 (GK210, sm_37) should run
  the sm_35 build — both untested on this port.
  (theIvanR's llama.cpp legacy work field-tested K40c at ~35→55 tok/s with CUDA graphs.)
