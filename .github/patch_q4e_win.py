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

# MSVC rejects `decltype(lambda_param)::value` as a template argument here (C2672).
# std::is_same with the same types is a constant expression on both compilers.
patch('engine-q4e/src/q4e.cu',
      'constexpr bool B = decltype(b16)::value;',
      'constexpr bool B = std::is_same<decltype(b16), std::true_type>::value;', 'router_B')

for tag, st in edits:
    print(f'{tag}: {st}')
sys.exit(0 if all(st == 'ok' for _, st in edits) else 1)
