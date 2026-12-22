#!/bin/bash
# build.sh: builds build/split/strata-split-2, the all-cards split engine for two Tesla P100 (sm_60), with the flags of
# the production binary. Linux only.
#
#   bash build.sh                                   # nvcc from PATH, host compiler g++-13 if present
#   CUDA=/usr/local/cuda-12.4 JOBS=8 bash build.sh   # a toolkit root and the parallel jobs
#   PF_JOB=64 bash build.sh                         # the default until 17 Nov 2026: prompt-path jobs of 64 rows
#   MODEL=q35 bash build.sh                         # Qwen4-35B-A3B's engine (build-q35/split/strata-split-2)
#   bash build.sh --32g                             # the low-RAM engine (32 GB and 64 GB modes), build-32g/split/strata-split-2
#   bash build.sh --p5000                           # two Quadro P5000 (sm_61), build-p5000/split/strata-split-2 (MODEL=q35: build-q35-p5000/)
#
# --32g: a fresh copy of engine/ in build-32g/engine-32g with engine-32g/'s patches applied (FNX_SSD_EXPERTS: the experts the
# cards do not hold come from the model's files through a RAM tier; the fast UD-Q4_K_XL's 32 GB mode and the exact
# UD-Q4_K_XL's 64 GB mode, docs/GUIDE.md), built into build-32g. engine/ and build/ stay as they are, so every other profile
# keeps its engine. Needs python3.
#
# --4x: PROOF OF CONCEPT: we have two cards and have not run it; three owners of four P100 have (docs/POC-4X.md). The engine for
# four Tesla P100 16 GB (docs/POC-4X.md): a fresh copy of engine/ in build-4x/engine-4x with engine-4x/'s patches applied,
# built for four cards into build-4x/split/strata-split-4 (bash build.sh --4x; B_4X: another build directory). engine/ and
# build/ stay as they are. Needs python3. Its binary may call CUDA's peer-access functions (FNX_PEER: the decode windows' sums
# pushed card to card when a start probe passes, else the host exchange; FNX_PF_PEER=1: the prompt path's too), so for it the
# check below lists them instead of refusing them.
# --p5000: the same engine built for two Quadro P5000 (sm_61, docs/GUIDE.md#two-quadro-p5000-16-gb) into build-p5000/. The kernels are the P100's
# with native DP4A where sm_61 has it; the P100 build (default) is unchanged.
#
# Environment:
#   PF_JOB    rows of one expert per prompt-path job, a compile-time constant: 96 (default: our production for all three
#             models, UD-Q4_K_XL since 16 Nov 2026, Edge0-145B and IQ3_S since 17 Nov) or 64 (our production until then:
#             the same bits, long prompts read slower). A binary built with either value runs every model.
#   CUDA      toolkit root (its bin/nvcc is used); empty: nvcc from PATH. Must be CUDA 12.x: CUDA 13 dropped sm_60.
#   HOSTCXX   host C++ compiler for nvcc and the link; default g++-13, else g++. CUDA 12.4 accepts gcc up to 13.
#   JOBS      parallel compile jobs (default 8). Each nvcc job takes 1-2 GB of RAM; never build beside a loaded engine
#             on a box whose RAM the engine fills (it pins most of it).
#   B         build directory (default ./build, with --32g ./build-32g; another one needs profile/fill_profile.py --exe)
#   GG        llama.cpp checkout (default ./third_party/llama.cpp); fetched at the pinned commit when missing.
#   FF4X      --4x only: the experts' FF slices on four cards. 64 (default): 192, 192, 128, 128 columns (ff64_patch.py, the
#             build KaneQuah checked against llama.cpp); 32: 160 each, the even split (no ff64_patch.py), other sums than 64's
#             (docs/POC-4X.md).
#
# Steps: fetch and check the pinned llama.cpp headers (only headers are used; ggml is not built), regenerate
# engine/src/iq3s_x.cuh from them and compare, configure, build, then refuse a binary that can call a CUDA peer-access
# function (the engine exchanges sums through pinned host memory only), and warn if it cannot find its CUDA libraries.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
V32=0
V4X=0
P5000=0
case "${1:-}" in
  --32g) V32=1 ;;
  --4x) V4X=1 ;;
  --p5000) P5000=1 ;;
  "") ;;
  *) echo "build.sh: unknown option $1 (--32g, --4x or --p5000)" >&2; exit 1 ;;
esac
if [ "$V32" = 1 ] && [ "$P5000" = 1 ]; then
  echo "build.sh: --32g and --p5000 are separate builds (the low-RAM engine's patches are the P100's)" >&2
  exit 1
fi
if [ "$V4X" = 1 ] && { [ "$V32" = 1 ] || [ "$P5000" = 1 ]; }; then
  echo "build.sh: --4x is a separate build (four P100, sm_60)" >&2
  exit 1
fi
MODEL=${MODEL:-fnx}
case $MODEL in fnx|q35) ;; *) echo "build.sh: MODEL=$MODEL: fnx (Qwen3.8-Flash-Next) or q35 (Qwen4-35B-A3B)" >&2; exit 1;; esac
if [ "$V4X" = 1 ] && [ "$MODEL" != fnx ]; then
  echo "build.sh: --4x builds Flash-Next only (MODEL=fnx): on four cards Qwen4-35B-A3B's down experts split 128 columns a card, half a block of the K-quants most of its files use" >&2; exit 1
fi
ARCH=60
[ "$P5000" = 1 ] && ARCH=61
if [ "$V32" = 1 ]; then B=${B:-$HERE/build-32g}; elif [ "$P5000" = 1 ] && [ "$MODEL" = q35 ]; then B=${B:-$HERE/build-q35-p5000}; elif [ "$P5000" = 1 ]; then B=${B:-$HERE/build-p5000}; elif [ "$MODEL" = q35 ]; then B=${B:-$HERE/build-q35}; else B=${B:-$HERE/build}; fi
CARDS=2
if [ "$V4X" = 1 ]; then B=${B_4X:-$HERE/build-4x}; CARDS=4; fi   # the 4-card proof of concept
JOBS=${JOBS:-8}
PF_JOB=${PF_JOB:-96}
FF4X=${FF4X:-64}
GG=${GG:-$HERE/third_party/llama.cpp}
LLAMA_REPO=${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}
LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d   # the commit Strata v0.2.9 and v0.2.10 both pin (third_party/ggml/VERSION.txt)

say() { echo "build.sh: $*"; }
die() { echo "build.sh: $*" >&2; exit 1; }

case $PF_JOB in 64|96) ;; *) die "PF_JOB=$PF_JOB: 64 or 96 (the P100 kernels' jobs fill at most two tiles of 48 rows)";; esac
case $FF4X in 32|64) ;; *) die "FF4X=$FF4X: 64 (192/192/128/128 columns) or 32 (160 each)";; esac

# --- toolchain
. "$HERE/scripts/toolchain.sh"
pick_toolchain
say "nvcc $CUDA_VER ($NVCC), host compiler $("$HOSTCXX" -dumpfullversion 2>/dev/null || echo '?') ($HOSTCXX), $(cmake --version | head -1)"

# --- the pinned llama.cpp headers
if ! git -C "$GG" rev-parse -q --verify HEAD >/dev/null 2>&1; then   # missing, or a fetch that was cut short
  say "fetching llama.cpp $LLAMA_COMMIT into $GG"
  mkdir -p "$GG"
  [ -d "$GG/.git" ] || git -C "$GG" init -q
  git -C "$GG" remote get-url origin >/dev/null 2>&1 || git -C "$GG" remote add origin "$LLAMA_REPO"
  git -C "$GG" fetch -q --depth 1 origin "$LLAMA_COMMIT"
  git -C "$GG" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
have=$(git -C "$GG" rev-parse HEAD)
[ "$have" = "$LLAMA_COMMIT" ] || die "$GG is at $have, not the pinned $LLAMA_COMMIT"
[ -z "$(git -C "$GG" status --porcelain -- ggml)" ] || die "$GG has local changes under ggml/"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
bash "$HERE/scripts/gen_iq3s_x.sh" "$GG" "$tmp" >/dev/null || die "scripts/gen_iq3s_x.sh failed on $GG"
cmp -s "$tmp" "$HERE/engine/src/iq3s_x.cuh" || die "engine/src/iq3s_x.cuh does not match what $GG's vecdotq.cuh gives"
say "llama.cpp headers at $LLAMA_COMMIT; engine/src/iq3s_x.cuh matches them"

# --- with --32g: a fresh copy of engine/ with engine-32g/'s patches (ssd_patch.py copies ssd.hpp from beside itself)
ENGINE=$HERE/engine
if [ "$V32" = 1 ]; then
  ENGINE=$B/engine-32g
  mkdir -p "$B"
  rm -rf "$ENGINE"
  cp -r "$HERE/engine" "$ENGINE"
  (cd "$ENGINE" && for p in ssd_patch ssd3_patch ssd3f_patch ssd3g_patch; do python3 "$HERE/engine-32g/$p.py" || exit 1; done) ||
    die "engine-32g/'s patches did not apply to engine/"
  say "the low-RAM engine's sources in $ENGINE"
fi
# --- with --4x: a fresh copy of engine/ with engine-4x/'s patches (peer_patch.py copies cuda_peer.hpp from beside itself)
if [ "$V4X" = 1 ]; then
  ENGINE=$B/engine-4x
  mkdir -p "$B"
  rm -rf "$ENGINE"
  cp -r "$HERE/engine" "$ENGINE"
  P4X="ncard4_patch tail_patch rows_tail_patch peer_patch prompt_peer_patch ring_grid_patch"
  if [ "$FF4X" = 64 ]; then P4X="ff64_patch $P4X"; fi   # ff64_patch.py first (KaneQuah)
  (cd "$ENGINE" && for p in $P4X; do python3 "$HERE/engine-4x/$p.py" || exit 1; done) ||
    die "engine-4x/'s patches did not apply to engine/"
  say "PROOF OF CONCEPT (docs/POC-4X.md): the 4-card engine's sources in $ENGINE (FF in units of $FF4X columns)"
fi

# --- configure and build (the production build: Release, sm_60 or --p5000 sm_61, 2 cards, prompt-path jobs of 96 rows)
cmake -S "$HERE" -B "$B" -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$ENGINE" \
  -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" -DCMAKE_CXX_COMPILER="$HOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DSTRATA_SPLIT_ARCH="$ARCH" -DSTRATA_SPLIT_CARDS="$CARDS" -DSTRATA_SPLIT_PF_JOB="$PF_JOB" -DSCREAM_MODEL="$MODEL" \
  -DSTRATA_GGML_DIR="$GG" ${CUDA:+-DCUDAToolkit_ROOT="$CUDA"}
say "building for sm_$ARCH with $JOBS jobs, prompt-path jobs of $PF_JOB rows (a full build took about 20 minutes on 2 x Xeon Bronze 3106; kernels_p2.cu alone about 17)"
nice -n 10 cmake --build "$B" --target "strata-split-$CARDS" -j "$JOBS"

# --- checks on the result
EXE=$B/split/strata-split-$CARDS
[ -x "$EXE" ] || die "no $EXE"
peers=$(nm -D --undefined-only "$EXE" | grep -i peer || true)
if [ "$V4X" = 1 ]; then   # the 4-card engine enables peer access only after its start probe passes (engine-4x/cuda_peer.hpp)
  echo "$peers" | grep -q cudaDeviceEnablePeerAccess || die "$EXE does not call cudaDeviceEnablePeerAccess: engine-4x/peer_patch.py did not take"
  say "peer-access functions the 4-card engine can call (FNX_PEER):" $(echo "$peers" | awk '{print $2}')
  peers=""
fi
if [ -n "$peers" ]; then
  echo "$peers" >&2
  die "$EXE can call a CUDA peer-access function; this engine must not"
fi
missing=$(ldd "$EXE" | grep "not found" || true)
if [ -n "$missing" ]; then
  echo "$missing" >&2
  say "WARNING: $EXE cannot find the libraries above; add the toolkit's lib64 to LD_LIBRARY_PATH when you run it"
fi
if [ "$V32" = 1 ]; then say "built $EXE (the low-RAM engine; setup.sh --ram 32, and --ram 64 with UD-Q4_K_XL, name it)"; else say "built $EXE"; fi
if [ "$V4X" = 1 ]; then say "PROOF OF CONCEPT (docs/POC-4X.md); engine-4x/fill_profile_4x.py writes its profile"; fi
sha256sum "$EXE"
