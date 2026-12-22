#!/usr/bin/env python3
"""Token ids -> text with the GGUF's own vocabulary (byte-level BPE, GPT-2 byte map).

  detok.py MODEL.gguf IDS.bin|"1 2 3"
"""
import os
import sys

from gguf import GGUFReader


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


r = GGUFReader(sys.argv[1])
f = r.fields["tokenizer.ggml.tokens"]
toks = [bytes(f.parts[i]).decode("utf-8", errors="replace") for i in f.data]
types = r.fields["tokenizer.ggml.token_type"]
ttype = [int(types.parts[i][0]) for i in types.data]
src = sys.argv[2]
if os.path.exists(src):
    import numpy as np
    ids = [int(x) for x in np.fromfile(src, dtype=np.int32)]
else:
    ids = [int(x) for x in src.split()]
bd = byte_decoder()
out = bytearray()
for i in ids:
    t = toks[i]
    if ttype[i] in (3, 4):   # control / user-defined: as text
        out += t.encode()
    else:
        out += bytes(bd.get(ch, ord("?")) for ch in t)
print(out.decode("utf-8", errors="replace"))
