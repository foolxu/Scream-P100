#!/usr/bin/env python3
# ring_grid_patch.py: FNX_RING_GRID=n on NVIDIA (the AMD build has it). The one-hop window sum (k_ring_a2a, k_ring_a2a_push) is launched
# on a grid made for the ring, where a hop handles 1 / NCARD of a row's pairs; the one-hop sum handles all of them, so from 2 rows of
# window on each thread takes up to 4 pairs one after the other and waits for the other cards at each. n: at most n blocks of 256
# threads, never more than one thread a pair ((T * NP + 255) / 256 blocks: 5 a row, 80 at 16 rows). Unset or 0: the grid as before.
# The sums are the same bits: a pair's words and their order do not depend on the thread that adds them.
# Only in the four-card copy of the engine. Run in the engine's source folder (the one holding src/).
import sys
from pathlib import Path

P = Path("src") / "kernels.cu"
if not P.exists():
    sys.exit("ring_grid_patch.py: run it in the folder that holds src/")
t = P.read_text(encoding="utf-8")
OLD = ("#if FNX_HIP\n"
       "    // FNX_RING_GRID=n (screen): the one-hop window sum on n blocks of 256 threads instead of at most 40;")
NEW = ("#if FNX_HIP || FNX_NCARD > 2   // ring_grid_patch.py (engine-4x): on NVIDIA too\n"
       "    // FNX_RING_GRID=n (screen): the one-hop window sum on n blocks of 256 threads instead of at most 40;")
if "ring_grid_patch.py" in t:
    sys.exit("ring_grid_patch.py: applied already")
if t.count(OLD) != 1:
    sys.exit(f"ring_grid_patch.py: kernels.cu: {t.count(OLD)} matches, want 1")
P.write_text(t.replace(OLD, NEW), encoding="utf-8")
print("ring_grid_patch.py: FNX_RING_GRID on NVIDIA (unset: no change)")
