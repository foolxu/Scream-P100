#!/usr/bin/env python3
"""build-win-sassfix.py: compile src/q4e.cu on Windows with engine-mg/tools/sassfix.py between ptxas and fatbinary.

The Linux build.sh does this by expanding `nvcc --keep --dryrun` into a bash script and inserting a python3 call
after each ptxas step. Windows has cmd.exe instead of bash, so this driver expands the same dryrun steps and runs
them in order, patching every cubin ptxas produces:

    python sassfix.py <cubin> <cubin>.fix k_gemm3 && replace <cubin>

sassfix.py only renames registers in k_gemm3's straight-line HFMA2 loops (same instructions, same bits), which
takes the register bank conflicts out of P100's sm_60 read product (+2.5 % reading). Set Q4E_SASSFIX=0 in
build-win.bat to fall back to a plain `nvcc -c` compile.
"""
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent   # engine-q4e (no args: cmd.exe quotes with trailing backslashes are fragile)
B = HERE / "build"
ROOT = HERE.parent
K = B / "keep"
NVCC = os.environ.get("NVCC", "nvcc")
NVFLAGS = os.environ.get("Q4E_NVFLAGS", "-O3 -std=c++17 -arch=sm_60 -diag-suppress 177").split()
FIX = ROOT / "engine-mg" / "tools" / "sassfix.py"
SRC = HERE / "src" / "q4e.cu"
OBJ = B / "q4e.obj"
CUBIN = re.compile(r'-o\s+"?([^"\s]+\.cubin)"?', re.IGNORECASE)
VARDEF = re.compile(r'^[A-Za-z_]\w*=')

if not FIX.is_file():
    sys.exit(f"build-win-sassfix: missing {FIX}")
if K.exists():
    shutil.rmtree(K)
K.mkdir(parents=True)

# nvcc.exe's directory also holds cicc.exe, ptxas.exe and fatbinary.exe; Windows dryrun prints "%CICC_PATH%\cicc"
nvcc_path = Path(shutil.which(NVCC) or NVCC).resolve()
cicc_dir = str(nvcc_path.parent)

# dryrun from K so that all relative paths in the emitted steps are relative to K (as build.sh's `cd "$K"` does)
cmd = [NVCC] + NVFLAGS + ["--keep", "--keep-dir", str(K), "--dryrun", "-c", "-o", str(OBJ), str(SRC)]
p = subprocess.run(cmd, cwd=str(K), capture_output=True, text=True)
raw = (p.stdout or "") + "\n" + (p.stderr or "")
(K / "dryrun.txt").write_text(raw, encoding="utf-8", errors="replace")
if p.returncode != 0:
    print(raw[-6000:])
    sys.exit(p.returncode)

steps = []
for ln in raw.splitlines():
    s = ln.strip()
    if s.startswith("#$ "):
        s = s[3:]
    elif s.startswith("# $ "):
        s = s[4:]
    elif s.startswith("$ "):
        s = s[2:]
    else:
        continue
    if not s or VARDEF.match(s):
        continue   # #$ INCLUDES=..., LIBRARIES=, CUDAFE_FLAGS=, PTXAS_FLAGS= are variable definitions, not commands
    # Windows dryrun spells the cicc line with %CICC_PATH% and doubled quotes; normalize for cmd.exe
    s = s.replace("%CICC_PATH%", cicc_dir).replace('""', '"')
    steps.append(s)
if not steps:
    print("build-win-sassfix: no steps in nvcc --dryrun output (saved " + str(K / "dryrun.txt") + ")")
    print(raw[-6000:])
    sys.exit(1)

env = os.environ.copy()
env["CICC_PATH"] = cicc_dir
nfix = 0
for step in steps:
    mset = re.match(r'^set\s+([A-Za-z_]\w*)=(.*)$', step, re.IGNORECASE)
    if mset:
        env[mset.group(1)] = mset.group(2).strip('"')
        continue
    # cmd /c cannot run cicc's quoted absolute path ("C:\Program Files\...\cicc"): it treats the quotes
    # as part of the program name. Invoke that step directly with an argv list instead.
    if step.startswith('"'):
        argv = [tok.strip('"') for tok in shlex.split(step, posix=False)]
        if not argv[0].lower().endswith(".exe"):
            argv[0] += ".exe"   # CreateProcess needs the extension (nvcc dryrun prints %CICC_PATH%\cicc)
        if not os.path.isfile(argv[0]):
            cand = shutil.which(os.path.basename(argv[0]))
            if not cand:
                for root in [str(nvcc_path.parent), os.environ.get("CUDA_PATH", "")]:
                    if root and Path(root).is_dir():
                        hits = list(Path(root).rglob(os.path.basename(argv[0])))
                        if hits:
                            cand = str(hits[0]); break
            if not cand:
                sys.exit(f"build-win-sassfix: cannot locate {argv[0]}")
            print("build-win-sassfix: cicc ->", cand, flush=True)
            argv[0] = cand
        r = subprocess.run(argv, cwd=str(K), env=env)
    else:
        r = subprocess.run(step, shell=True, cwd=str(K), env=env)
    if r.returncode != 0:
        sys.exit(f"build-win-sassfix: step failed ({r.returncode}): {step}")
    if "ptxas" in step.lower():
        m = CUBIN.search(step)
        if not m:
            sys.exit(f"build-win-sassfix: no .cubin in ptxas step: {step[:300]}")
        cubin = Path(m.group(1))
        if not cubin.is_absolute():
            cubin = (K / cubin).resolve()
        if not cubin.is_file():
            sys.exit(f"build-win-sassfix: cubin not found: {cubin}")
        patched = Path(str(cubin) + ".fix")
        r = subprocess.run([sys.executable, str(FIX), str(cubin), str(patched), "k_gemm3"], env=env)
        if r.returncode != 0:
            sys.exit(r.returncode)
        os.replace(patched, cubin)
        nfix += 1
        print("build-win-sassfix: patched", cubin.name, flush=True)

if nfix == 0:
    sys.exit("build-win-sassfix: no ptxas step found (Q4E_SASSFIX=0 builds without it)")
if not OBJ.is_file():
    sys.exit(f"build-win-sassfix: {OBJ} was not produced")
print(f"build-win-sassfix: done ({nfix} cubin(s) patched)", flush=True)
