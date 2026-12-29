#!/usr/bin/env python3
"""sassperm.py IN.cubin OUT.cubin KERNEL[,KERNEL...] [KERNEL,...] (28 Dec 2026): fewer register bank conflicts by renumbering registers over a whole Pascal kernel.

sassfix.py moves single f16 sums into registers that are free for their whole life; a kernel that fills its 128 registers has none (k_moe_up64: 402 -> 400
conflicts). This tool exchanges the numbers of registers in the whole kernel at once: a one-to-one renaming, so every value keeps a register of its own at
every moment, and every order, barrier, stall and reuse flag means what it meant. Only registers that no instruction uses as part of a vector or an address
take part (their numbers are free of alignment).

The second list, reuse flags: a product that reads the same register in the same operand slot as the one before need not fetch it again (.reuse). ptxas leaves the
flag out about every 7th time, where it hints the scheduler to change to another warp; there this sets the flag and takes the hint back. Only between two HFMA2
(or FFMA) that follow each other without a jump target, when the first one does not write the register: the value is the same by construction. Afterwards the file is disassembled again: every instruction must read as the old one with the new names."""
import collections
import hashlib
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sassfix as S

SINGLE = set("HFMA2 HADD2 HMUL2 FADD FADD32I FMUL FMUL32I FFMA FFMA32I FMNMX FSETP FCMP ISETP ICMP PSETP LOP LOP32I LOP3 SHR SHL MOV MOV32I IADD IADD32I IADD3 ISCADD "
             "ISCADD32I LEA BFE BFI SEL IMNMX PRMT POPC MUFU RRO SHFL NOP".split()) | set(S.FLOW)   # one 32-bit register an operand
NAME = re.compile(r"\bR(\d+)\b")


def singles(ins):
    """registers that only single-register operands name"""
    used, locked = set(), {1, 255}
    for i in ins:
        t = re.sub(r"^@!?P\w+\s+", "", i["txt"])
        op = t.split(" ")[0]
        regs = {int(x) for x in NAME.findall(t)}
        used |= regs
        if op.split(".")[0] not in SINGLE or "[R" in t or any(s in op for s in (".64", ".128", ".96", ".F64", ".E", ".X", ".HI", ".WIDE")) or ".CC" in t:
            base, _, w, r, _ = S.decode(i)
            locked |= regs | set(w) | set(r)
            for x in regs:   # (a vector's other registers, whatever its width)
                locked |= set(range(x, x + 4)) if "128" in op else set(range(x, x + 2)) if "64" in op or ".E" in op else {x}
    return sorted(used - locked)


def terms(ins):
    """the uncached source registers of each HFMA2 -> how often"""
    out, held = collections.Counter(), {}
    for i in ins:
        f = S.hf(i)
        if not f:
            held = {}
            continue
        need, new = set(), {}
        for bit, s in enumerate("abc"):
            if s in f:
                x = S.fld(i["hex"], s)
                if x != 255 and held.get(s) != x:
                    need.add(x)
                if (i["ctl"] >> (17 + bit)) & 1:
                    new[s] = x
        held = new
        if f == "dabc":
            out[tuple(sorted(need))] += 1
    return out


def plan(ins, seed):
    free, C = singles(ins), terms(ins)
    m = {x: x for t in C for x in t} | {x: x for x in free}
    by = collections.defaultdict(list)
    for t in C:
        for x in t:
            by[x].append(t)
    cost = lambda t: (len(t) - len({m[x] % 4 for x in t})) * C[t]
    c0 = tot = sum(map(cost, C))
    best, keep = tot, dict(m)
    if len(free) < 2:
        return {}, c0, c0
    rnd, n = random.Random(seed), 150000
    for k in range(n):
        T = 3. * (1 - k / n) + .02
        a, b = rnd.sample(free, 2)
        if m[a] % 4 == m[b] % 4:
            continue
        ts = set(by[a]) | set(by[b])
        o = sum(map(cost, ts))
        m[a], m[b] = m[b], m[a]
        d = sum(map(cost, ts)) - o
        if d > 0 and rnd.random() >= math.exp(-d / T):
            m[a], m[b] = m[b], m[a]
            continue
        tot += d
        if tot < best:
            best, keep = tot, dict(m)
    ren = {x: keep[x] for x in free if keep[x] != x}
    assert sorted(ren) == sorted(ren.values())   # one-to-one
    return ren, c0, best


def forms(h, regs, ren):
    """the code words that name the new registers: which of the fields d, a, b, c hold a register is seen from the text; all fits, likeliest first"""
    F = [f for f in "dabc" if S.fld(h, f) in regs]
    out = []
    for bits in range(1 << len(F)):
        fs = [f for n, f in enumerate(F) if not bits >> n & 1]
        if {S.fld(h, f) for f in fs} != regs:
            continue
        x = h
        for f in fs:
            r = S.fld(h, f)
            x = x & ~(0xFF << S.FLD[f]) | ren.get(r, r) << S.FLD[f]
        if x not in out:
            out.append(x)
    return out


def mad(i):
    """HFMA2 or FFMA on registers alone, unpredicated"""
    return S.hf(i) == "dabc" or i["txt"].startswith("FFMA") and (i["hex"] >> 48) & 0xFFE0 == 0x5980


def reuse(ins):
    """instruction -> its new control bits"""
    out = {}
    for ks in S.stretches(ins):
        for k, n in zip(ks, ks[1:]):
            if n != k + 1 or not mad(ins[k]) or not mad(ins[n]):
                continue
            c = ins[k]["ctl"]
            d = S.fld(ins[k]["hex"], "d")
            for bit, s in enumerate("abc"):
                x = S.fld(ins[k]["hex"], s)
                if x == S.fld(ins[n]["hex"], s) and x not in (d, 255) and not c >> (17 + bit) & 1:
                    c |= 1 << (17 + bit) | 1 << 4
            if c != ins[k]["ctl"]:
                out[k] = c
    return out


def main():
    src, dst = sys.argv[1:3]
    want = [w for w in sys.argv[3].split(",") if w]
    flag = [w for w in (sys.argv[4] if len(sys.argv) > 4 else "").split(",") if w]
    cache = os.environ.get("SASSFIX_CACHE")
    blob = bytearray(open(src, "rb").read())
    fs = S.functions(S.dump(src))
    todo = {}
    for name, ins in fs.items():
        if not any(w in name for w in want + flag) or sum(map(mad, ins)) < 48:
            continue
        ctl = reuse(ins) if any(w in name for w in flag) else {}
        old, ins = ins, [dict(i, ctl=ctl.get(k, i["ctl"])) for k, i in enumerate(ins)]   # (as it will be: what is read from the cache meets no bank)
        key = hashlib.sha1(b"perm1" + b"".join(i["hex"].to_bytes(8, "little") + i["ctl"].to_bytes(3, "little") for i in ins)).hexdigest()
        cf = os.path.join(cache, key + ".perm.json") if cache and any(w in name for w in want) else None
        if cf and os.path.exists(cf):
            j = json.load(open(cf))
            ren, c0, c1 = {int(a): b for a, b in j["ren"].items()}, j["c0"], j["c1"]
            assert set(ren) <= set(singles(ins)) and sorted(ren) == sorted(ren.values())
        else:
            ren, c0, c1 = min((plan(ins, s) for s in (1, 2, 3)), key=lambda p: p[2]) if any(w in name for w in want) else ({}, 0, 0)
            if cf:
                os.makedirs(cache, exist_ok=True)
                json.dump({"ren": ren, "c0": c0, "c1": c1}, open(cf, "w"))
        print(f"sassperm: {name[:70]}: bank conflicts {c0} -> {c1}, {len(ren)} registers renumbered, {len(ctl)} reuse flags more")
        at = S.place(blob, name)
        if at is None or not all(int.from_bytes(blob[at + i["at"]:at + i["at"] + 8], "little") == i["hex"] for i in ins):
            raise SystemExit("sassperm: the code is not in the file as disassembled")
        new = lambda t: NAME.sub(lambda q: f"R{ren.get(int(q.group(1)), int(q.group(1)))}", t)
        opt = {}
        for k, i in enumerate(ins):
            regs = {int(x) for x in NAME.findall(i["txt"])}
            if regs & set(ren):
                opt[k] = forms(i["hex"], regs, ren)
                if not opt[k]:
                    raise SystemExit(f"sassperm: no place for the registers of {i['txt']}")
        for k, c in ctl.items():   # three instructions' 21 control bits lie in the word before them
            o, n = at + ins[k]["at"] // 32 * 32, 21 * (ins[k]["at"] % 32 // 8 - 1)
            w = int.from_bytes(blob[o:o + 8], "little")
            assert w >> n & 0x1FFFFF == old[k]["ctl"]
            blob[o:o + 8] = (w & ~(0x1FFFFF << n) | c << n).to_bytes(8, "little")
        todo[name] = (at, ins, [new(i["txt"]) for i in ins], opt)
    for turn in range(16):   # an immediate may look like a register: the disassembler decides
        for at, ins, txt, opt in todo.values():
            for k, o in opt.items():
                blob[at + ins[k]["at"]:at + ins[k]["at"] + 8] = o[0].to_bytes(8, "little")
        open(dst, "wb").write(blob)
        gs = S.functions(S.dump(dst))
        bad = 0
        for name, (at, ins, txt, opt) in todo.items():
            assert len(gs[name]) == len(ins)
            for k, j in enumerate(gs[name]):
                if j["ctl"] != ins[k]["ctl"]:
                    raise SystemExit("sassperm: CHECK FAILED: a control word")
                if re.sub(r"\s+|\.reuse", "", j["txt"]) != re.sub(r"\s+|\.reuse", "", txt[k]):
                    bad += 1
                    if k not in opt or len(opt[k]) < 2:
                        raise SystemExit(f"sassperm: CHECK FAILED at {ins[k]['at']:#x}: {txt[k]}  /  {j['txt']}")
                    opt[k].pop(0)
        if not bad:
            return
    raise SystemExit("sassperm: CHECK FAILED: no fit")


if __name__ == "__main__":
    main()
