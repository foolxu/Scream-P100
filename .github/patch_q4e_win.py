#!/usr/bin/env python3
"""Probe v5: the minimum correct source edits so q4e.cu builds under MSVC/nvcc.
Only the 3 host-side __builtin_FUNCTION() default arguments change; nothing else.
GCC evaluates __builtin_FUNCTION() in a default arg at the CALL site (name of the
caller). MSVC's __FUNCSIG__ is illegal in a default arg, so the portable shape is a
thin macro wrapper that injects __FUNCSIG__ at each call site -> same semantics."""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
edits = []

def patch(rel, old, new, tag):
    p = root / rel
    s = p.read_text(encoding='utf-8')
    if old not in s:
        edits.append((tag, 'MISS'))
        return
    p.write_text(s.replace(old, new, 1), encoding='utf-8')
    edits.append((tag, 'ok'))

patch('engine-q4e/src/q4e.cu',
      'float* dalloc(size_t n, const char* who = __builtin_FUNCTION()) {',
      'float* dalloc_impl(size_t n, const char* who);\n'
      '#define dalloc(n) dalloc_impl((n), __FUNCSIG__)\n'
      'float* dalloc_impl(size_t n, const char* who) {',
      'dalloc')

patch('engine-q4e/src/q4e.cu',
      '__half* halloc(size_t n, const char* who = __builtin_FUNCTION()) {',
      '__half* halloc_impl(size_t n, const char* who);\n'
      '#define halloc(n) halloc_impl((n), __FUNCSIG__)\n'
      '__half* halloc_impl(size_t n, const char* who) {',
      'halloc')

# dmal<T> is a template with no call sites: drop the default arg outright.
patch('engine-q4e/src/q4e_pf_read.cuh',
      'T* dmal(size_t n, const char* who = __builtin_FUNCTION()) {',
      'T* dmal(size_t n, const char* who = "?") {',
      'dmal')

for tag, st in edits:
    print(f'{tag}: {st}')
if any(st != 'ok' for _, st in edits):
    sys.exit(1)
