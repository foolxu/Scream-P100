#!/usr/bin/env python3
# prompt_ids.py (22 Dec 2026): chat prompts as token files (int32) for ds4 --runs tok=...   python3 prompt_ids.py MODEL-00001-of-N.gguf ds4_tok OUTDIR
import os, struct, sys
model, tok, out = sys.argv[1:4]
sys.argv = ["ds4_server.py", "--port", "1", "--model", model, "--engine", "none", "--tok", tok]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
import ds4_server as S
P = {"c_code": ("Write a complete C++17 implementation of an LRU cache template with unit tests, then explain its complexity in detail.", ""),
     "c_essay": ("Write a detailed essay of at least 800 words about how the Alps were formed and how glaciers shaped them.", ""),
     "c_slo": ("Napiši podroben opis poteka gradnje lesene hiše, od temeljev do strehe, v vsaj desetih odstavkih.", ""),
     "c_think": ("A tank is filled by pipe A in 6 hours and by pipe B in 4 hours, and emptied by pipe C in 12 hours. All three are opened at noon; at 13:30 pipe B breaks. When is the tank full?", "high")}
for n, (q, e) in P.items():
    ids = S.TOK.ids(S.render([{"role": "user", "content": q}], None, e), False)
    open(os.path.join(out, n + ".bin"), "wb").write(struct.pack(f"<{len(ids)}i", *ids))
    print(n, len(ids))
