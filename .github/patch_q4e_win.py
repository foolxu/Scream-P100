#!/usr/bin/env python3
"""Probe v6: minimum source edits so q4e.cu can build under MSVC/nvcc.
Only the 3 host-side `__builtin_FUNCTION()` default arguments change. That builtin is
GCC-only; `who` is a debug label handed to dev_malloc(), so a literal preserves
behaviour. No macros, no __FUNCSIG__ -> isolates the remaining cudafe++ crash."""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
edits = []

def patch(rel, old, new, tag):
    p = root / rel
    s = p.read_text(encoding='utf-8')
    if old not in s:
        edits.append((tag, 'MISS')); return
    p.write_text(s.replace(old, new, 1), encoding='utf-8')
    edits.append((tag, 'ok'))

patch('engine-q4e/src/q4e.cu',
      'float* dalloc(size_t n, const char* who = __builtin_FUNCTION()) {',
      'float* dalloc(size_t n, const char* who = "dalloc") {', 'dalloc')
patch('engine-q4e/src/q4e.cu',
      '__half* halloc(size_t n, const char* who = __builtin_FUNCTION()) {',
      '__half* halloc(size_t n, const char* who = "halloc") {', 'halloc')
patch('engine-q4e/src/q4e_pf_read.cuh',
      'T* dmal(size_t n, const char* who = __builtin_FUNCTION()) {',
      'T* dmal(size_t n, const char* who = "dmal") {', 'dmal')

# MSVC C2672: it refuses a constant expression that reads through `this` inside a
# generic lambda used as a template argument. Spelling the two branches out removes
# the lambda from the constant-expression path; semantics are identical.
import re as _re
_p = root / 'engine-q4e/src/q4e.cu'
_s = _p.read_text(encoding='utf-8')
_pat = _re.compile(
    r"[ \t]*auto go = \[&\]\(auto b16\) \{.*?\n[ \t]*\};\n"
    r"[ \t]*if \(L\.router_bf\) go\(std::true_type\{\}\);\n"
    r"[ \t]*else go\(std::false_type\{\}\);", _re.S)
_new = (
    "                            if (L.router_bf) {\n"
    "                                k_router_sh<T, 8, true><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router_bf, kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d, FFH, kc.w_shh);\n"
    "                            } else {\n"
    "                                k_router_sh<T, 8, false><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d, FFH, kc.w_shh);\n"
    "                            }")
_s2, n = _pat.subn(_new, _s, count=1)
_p.write_text(_s2, encoding='utf-8')
edits.append(('router_block', 'ok' if n == 1 else 'MISS'))

for tag, st in edits:
    print(f'{tag}: {st}')
sys.exit(0 if all(st == 'ok' for _, st in edits) else 1)
