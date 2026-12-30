#!/usr/bin/env python3
"""build-win-sassfix.py: compile src/q4e.cu on Windows with engine-mg/tools/sassfix.py between ptxas and fatbinary.

The Linux build.sh expands `nvcc --keep --dryrun` into a bash script and inserts a python3 call after each ptxas
step. Windows nvcc emits cmd.exe-style dryrun steps (%CICC_PATH%, `set VAR=...`, doubled quotes), so this driver
parses those steps and replays every one of them as an argv list with subprocess.run(..., shell=False). No shell
(cmd.exe, PowerShell or Git Bash) ever interprets a command line, which removes the Windows quote/path bugs:

    python sassfix.py <cubin> <cubin>.fix k_gemm3 && replace <cubin>

sassfix.py only renames registers in k_gemm3's straight-line HFMA2 loops (same instructions, same bits), which
takes the register bank conflicts out of P100's sm_60 read product (+2.5 % reading). Set Q4E_SASSFIX=0 in
build-win.bat to fall back to a plain `nvcc -c` compile.
"""
import os
import re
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
VARDEF = re.compile(r'^([A-Za-z_]\w*)=(.*)$')
ENVVAR = re.compile(r'%([A-Za-z_]\w*)%')


def getenv(env, key):
    """Windows environment names are case-insensitive; env is a plain dict copy."""
    if key in env:
        return env[key]
    low = key.lower()
    for k, v in env.items():
        if k.lower() == low:
            return v
    return None


def expand_env(s, env):
    return ENVVAR.sub(lambda m: getenv(env, m.group(1)) or m.group(0), s)


def split_cmd(s):
    """Split a cmd.exe-style command line into argv; backslashes are literal (Windows paths)."""
    out, buf, in_q = [], [], False
    for ch in s:
        if ch == '"':
            in_q = not in_q
            continue
        if ch in " \t" and not in_q:
            if buf:
                out.append("".join(buf))
                buf = []
            continue
        buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def resolve_exe(exe, env, nvcc_dir):
    """Find the executable with CreateProcess-friendly spelling (.exe, absolute when needed)."""
    if os.path.isfile(exe):
        return exe
    rel = K / exe
    if not exe.startswith(("/", "\\")) and len(exe) > 1 and exe[1] != ":" and rel.is_file():
        return str(rel.resolve())
    name = os.path.basename(exe)
    cand = shutil.which(name, path=getenv(env, "PATH") or "")
    if not cand:
        for root in [str(nvcc_dir), getenv(env, "CUDA_PATH") or ""]:
            if root and Path(root).is_dir():
                hits = list(Path(root).rglob(name))
                if hits:
                    cand = str(hits[0])
                    break
    if not cand:
        sys.exit(f"build-win-sassfix: cannot locate {exe}")
    return cand


def cubin_out(argv):
    """Extract the .cubin output path from a ptxas argv list."""
    for i, a in enumerate(argv):
        low = a.lower()
        if low in ("-o", "--output-file") and i + 1 < len(argv):
            return argv[i + 1]
        if low.startswith("-o") and len(a) > 2 and low.endswith(".cubin"):
            return a[2:]
    return None


def run_step(argv, env):
    """Run one argv list without a shell; handle nvcc's `cl.exe ... > file` stdout redirection."""
    redir = None
    for i, a in enumerate(argv):
        if a == ">" and i + 1 < len(argv):
            redir = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
            break
        if a.startswith(">") and len(a) > 1:
            redir = a[1:]
            argv = argv[:i] + argv[i + 1:]
            break
    if redir:
        with open(redir, "wb") as f:
            return subprocess.run(argv, cwd=str(K), env=env, stdout=f)
    return subprocess.run(argv, cwd=str(K), env=env)


if not FIX.is_file():
    sys.exit(f"build-win-sassfix: missing {FIX}")
if not SRC.is_file():
    sys.exit(f"build-win-sassfix: missing {SRC}")
if K.exists():
    shutil.rmtree(K)
K.mkdir(parents=True)

# nvcc.exe's directory also holds cicc.exe, ptxas.exe and fatbinary.exe; Windows dryrun prints "%CICC_PATH%\cicc"
nvcc_path = Path(shutil.which(NVCC) or NVCC).resolve()
cicc_dir = str(nvcc_path.parent)

env = os.environ.copy()
env["CICC_PATH"] = cicc_dir

# dryrun from K so that all relative paths in the emitted steps are relative to K (as build.sh's `cd "$K"` does)
cmd = [NVCC] + NVFLAGS + ["--keep", "--keep-dir", str(K), "--dryrun", "-c", "-o", str(OBJ), str(SRC)]
p = subprocess.run(cmd, cwd=str(K), env=env, capture_output=True, text=True)
raw = (p.stdout or "") + "\n" + (p.stderr or "")
(K / "dryrun.txt").write_text(raw, encoding="utf-8", errors="replace")
if p.returncode != 0:
    print(raw[-6000:])
    sys.exit(p.returncode)

# First pass: collect #$ VAR=value definitions into env, and keep command lines for the second pass.
raw_steps = []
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
    if not s:
        continue
    m = VARDEF.match(s)
    if m:
        env[m.group(1)] = expand_env(m.group(2), env)
    else:
        raw_steps.append(s)

# Second pass: expand %VAR%, normalize doubled quotes, split into argv; never call shell=True.
steps = []
for s in raw_steps:
    mset = re.match(r'^set\s+"([A-Za-z_]\w*)=(.*)"\s*$', s, re.IGNORECASE)
    if mset:
        env[mset.group(1)] = expand_env(mset.group(2), env)
        continue
    mset = re.match(r'^set\s+([A-Za-z_]\w*)=(.*)$', s, re.IGNORECASE)
    if mset:
        env[mset.group(1)] = expand_env(mset.group(2), env)
        continue
    s = expand_env(s.replace('""', '"'), env)
    argv = split_cmd(s)
    if not argv:
        continue
    # Unwrap cmd /c "..." if nvcc ever emits one.
    if Path(argv[0]).stem.lower() == "cmd" and len(argv) > 2 and argv[1].lower() in ("/c", "/k"):
        argv = split_cmd(argv[2]) if len(argv) == 3 else argv[2:]
    if not argv:
        continue
    if not argv[0].lower().endswith(".exe"):
        argv[0] += ".exe"   # CreateProcess needs the extension (nvcc dryrun prints %CICC_PATH%\cicc)
    argv[0] = resolve_exe(argv[0], env, nvcc_path.parent)
    steps.append((s, argv))

(K / "steps.txt").write_text("\n".join(s for s, _ in steps) + "\n", encoding="utf-8", errors="replace")
if not steps:
    sys.exit("build-win-sassfix: no steps in nvcc --dryrun output (saved " + str(K / "dryrun.txt") + ")")

nfix = 0
for idx, (step, argv) in enumerate(steps, 1):
    print(f"build-win-sassfix: [{idx}/{len(steps)}] {Path(argv[0]).name}", flush=True)
    r = run_step(argv, env)
    if r.returncode != 0:
        sys.exit(f"build-win-sassfix: step failed ({r.returncode}): {step}")
    if Path(argv[0]).stem.lower() == "ptxas":
        out = cubin_out(argv)
        if not out or not out.lower().endswith(".cubin"):
            sys.exit(f"build-win-sassfix: no .cubin in ptxas step: {step[:300]}")
        cubin = Path(out)
        if not cubin.is_absolute():
            cubin = (K / cubin).resolve()
        if not cubin.is_file():
            sys.exit(f"build-win-sassfix: cubin not found: {cubin}")
        patched = Path(str(cubin) + ".fix")
        r = subprocess.run([sys.executable, str(FIX), str(cubin), str(patched), "k_gemm3"], cwd=str(K), env=env)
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
