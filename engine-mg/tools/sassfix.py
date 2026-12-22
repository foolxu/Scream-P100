#!/usr/bin/env python3
"""sassfix.py IN.cubin OUT.cubin [KERNEL_SUBSTRING] (21 Dec 2026): register bank conflicts out of a Pascal kernel's HFMA2 loops.

The P100 (Maxwell encoding, sm_60) reads register r from bank r % 4; two source registers of an instruction in one bank cost a cycle.
ptxas ignores that in our GEMMs (a third of the HFMA2). This tool renames registers inside straight-line code only: a value that an HFMA2
writes and only HFMA2 / HADD2 of the same straight-line stretch read (a running f16 sum) may live in any register that is free for its
whole life; it gets one whose bank its reader does not use already. Nothing else changes: the same instructions, order, control codes.
Checked afterwards: the patched code is disassembled again and must be the old text with exactly the planned names (verify()).
Registers are only taken from the pool ptxas itself used for such values in the stretch, and only from the moment it first did."""
import collections
import hashlib
import json
import os
import random
import re
import subprocess
import sys

LINE = re.compile(r"^\s*/\*([0-9a-f]{4,6})\*/\s+(.*?);?\s+/\* 0x([0-9a-f]{16}) \*/\s*$")
CTRL = re.compile(r"^\s*/\* 0x([0-9a-f]{16}) \*/\s*$")
REG = re.compile(r"\bR(\d+)\b")


def dump(path):
    return subprocess.run(["cuobjdump", "-sass", path], capture_output=True, text=True, check=True).stdout


def functions(txt):
    out = {}
    for f in re.split(r"\n\s*Function : ", txt)[1:]:
        name, body = f.split("\n", 1)
        ins, ctrl, n = [], None, 0
        for ln in body.split("\n"):
            m = CTRL.match(ln)
            if m:
                ctrl, n = int(m.group(1), 16), 0
                continue
            m = LINE.match(ln)
            if m:
                ins.append({"at": int(m.group(1), 16), "txt": m.group(2).strip(), "hex": int(m.group(3), 16), "ctl": (ctrl >> (21 * n)) & 0x1FFFFF})
                n += 1
        out[name.strip()] = ins
    return out


STORE = ("ST", "STS", "STG", "STL", "SUST", "ATOM", "RED")
# fixed latency, operands read at issue
FIXED = ("HFMA2", "HADD2", "HMUL2", "FADD", "FADD32I", "FMUL", "FMUL32I", "FFMA", "FFMA32I", "FMNMX", "FSETP", "FCMP", "ISETP", "ICMP", "PSETP", "LOP", "LOP32I", "LOP3",
         "SHR", "SHL", "MOV", "MOV32I", "IADD", "IADD32I", "IADD3", "ISCADD", "ISCADD32I", "LEA", "BFE", "BFI", "SEL", "IMNMX", "XMAD", "NOP")
FLOW = ("BRA", "SSY", "PBK", "BRK", "SYNC", "EXIT", "RET", "CAL", "JCAL", "PRET", "CONT", "PCNT", "BRX", "JMP", "BAR", "KIL")


def width(op):
    return 4 if ".128" in op else 3 if ".96" in op else 2 if ".64" in op or ".U64" in op or ".S64" in op or ".F64" in op else 1


def decode(i):
    """opcode, registers written, registers read (lists), as cuobjdump writes them"""
    t = re.sub(r"^@!?P\w+\s+", "", i["txt"])
    pred = t != i["txt"]
    op, _, rest = t.partition(" ")
    base = op.split(".")[0]
    args = [a.strip() for a in rest.split(",")] if rest.strip() else []
    regs = [[int(x) for x in REG.findall(a)] for a in args]
    w, r = [], []
    wd = width(op)
    if base in FLOW or not args:
        return base, op, w, [x for a in regs for x in a], pred
    if base in STORE:   # STS.128 [R4+0x10], R8
        for k, a in enumerate(args):
            for x in regs[k]:
                if "[" in a:
                    r += [x, x + 1] if base in ("STG", "ST") or op.startswith("ST") and ".E" in op else [x]
                else:
                    r += list(range(x, x + wd))
        return base, op, w, r, pred
    first = 0
    if re.match(r"^!?P\w+$", args[0]):   # ISETP P0, PT, R1 ...
        while first < len(args) and re.match(r"^!?P\w+$", args[first]):
            first += 1
    else:
        for x in regs[0]:
            w += list(range(x, x + (wd if base in ("LDS", "LDG", "LD", "LDC", "LDL", "CS2R", "TLD4S", "SULD") else 1)))
        first = 1
    for k in range(first, len(args)):
        for x in regs[k]:
            r.append(x)
            if "[" in args[k] and base in ("LDG", "LD") and ".E" in op:
                r.append(x + 1)
    if ".MRG" in t or "MRG_H" in t:   # writes a half, keeps the other
        r += w
    if base in ("D2F", "DADD", "DMUL", "DFMA"):
        raise SystemExit("double precision in the stretch: not handled")
    return base, op, w, r, pred


def stretches(ins):
    """maximal runs without control flow, no jump target inside"""
    targets = set()
    for i in ins:
        if re.sub(r"^@!?P\w+\s+", "", i["txt"]).split(" ")[0].split(".")[0] in FLOW:
            targets |= {int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", i["txt"])}
    cur, out = [], []
    for k, i in enumerate(ins):
        base = re.sub(r"^@!?P\w+\s+", "", i["txt"]).split(" ")[0].split(".")[0]
        if base in FLOW or i["at"] in targets:
            if cur:
                out.append(cur)
            cur = [] if base in FLOW else [k]
        else:
            cur.append(k)
    if cur:
        out.append(cur)
    return out


FLD = {"d": 0, "a": 8, "b": 20, "c": 39}


def fld(h, f):
    return (h >> FLD[f]) & 0xFF


def hf(i):   # HFMA2 / HADD2, register form, unpredicated: the operand fields that are registers, or None
    t = i["txt"]
    top = i["hex"] >> 48
    if t.startswith("HFMA2") and top & 0xFFF0 == 0x5D00:
        return "dabc"
    if t.startswith("HADD2") and top & 0xFFF0 == 0x5D10:
        return "dab"
    return None


ALU = ("LOP", "LOP32I", "LOP3", "SHR", "SHL", "MOV", "MOV32I", "BFE", "PRMT", "HADD2", "HFMA2", "IADD", "IADD32I")   # one register written, bits 0..7


def writes_one(i):
    """the register an unpredicated plain ALU instruction writes (field d), or None"""
    if i["txt"].startswith("@"):
        return None
    op, _, rest = i["txt"].partition(" ")
    m = re.match(r"\s*R(\d+)\s*,", rest)
    if op.split(".")[0] not in ALU or not m or "MRG" in i["txt"] or ".CC" in i["txt"] or ".X" in op or int(m.group(1)) != i["hex"] & 0xFF:
        return None
    return int(m.group(1))


def conflicts(ins, ks, reg=None):
    """HFMA2 with two uncached sources in a bank; reg(k, f): the register of field f"""
    reg = reg or (lambda k, f: fld(ins[k]["hex"], f))
    n = c = 0
    held = {}
    for k in ks:
        i = ins[k]
        f = hf(i)
        if not f:
            held = {}
            continue
        need, new = [], {}
        for bit, s in enumerate("abc"):
            if s not in f:
                continue
            r = reg(k, s)
            if r != 255 and held.get(s) != r:
                need.append(r % 4)
            if (i["ctl"] >> (17 + bit)) & 1:
                new[s] = r
        held = new
        if f == "dabc":
            n += 1
            c += len(need) - len(set(need))
    return n, c


class Unsafe(Exception):
    """a plan that the proof does not accept"""


def prove(ins, ks, D, ren):
    """the stretch run twice on symbols, with ptxas's registers and with ours: every instruction must read the same values, and every register
    must hold the same value at the end"""
    a, b = {}, {}
    held = {}
    ga = lambda s, x: s.get(x, ("in", x)) if x != 255 else 0
    for k in ks:
        base, op, w, r, pred = D[k]
        m = {f: ren[(k, f)] for f in "dabc" if (k, f) in ren}
        f = hf(ins[k])
        if m and f:
            rb = [m.get(s, fld(ins[k]["hex"], s)) for s in f[1:]]
            ra = [fld(ins[k]["hex"], s) for s in f[1:]]
            if ".MRG" in ins[k]["txt"] or "MRG_H" in ins[k]["txt"]:
                raise Unsafe("a merge renamed")
        else:
            if set(m) - {"d"}:
                raise Unsafe("a source of an instruction that is not HFMA2 / HADD2 renamed")
            ra = rb = r
        wb = [m["d"]] if "d" in m else w
        old = pred or "MRG" in ins[k]["txt"]
        va, vb = [ga(a, x) for x in ra] + ([ga(a, x) for x in w] if old else []), [ga(b, x) for x in rb] + ([ga(b, x) for x in wb] if old else [])
        if f:   # the operand cache: a register flagged .reuse and named again in that slot of the next instruction is not read again
            now = {s: (x, ga(b, x)) for s, x in zip(f[1:], rb)}
            for s, (x, v) in now.items():
                if s in held and held[s][0] == x and held[s][1] != v:
                    raise Unsafe(f"PROOF FAILED: stale operand cache at {ins[k]['at']:#x}")
            held = {s: now[s] for bit, s in enumerate("abc") if s in now and (ins[k]["ctl"] >> (17 + bit)) & 1}
        else:
            held = {}
        if va != vb:
            raise Unsafe(f"PROOF FAILED at {ins[k]['at']:#x}: {ins[k]['txt']}")
        for n, (x, y) in enumerate(zip(w, wb)):
            if x != 255:
                a[x] = (k, n)
            if y != 255:
                b[y] = (k, n)
    for x in set(a) | set(b):
        if ga(a, x) != ga(b, x):
            raise Unsafe(f"PROOF FAILED: R{x} at the end of the stretch at {ins[ks[0]]['at']:#x}")


def fix(ins, verbose=True, alu=False, seed=1):
    ren = {}   # (index, field) -> new register
    tot = [0, 0, 0]
    for ks in stretches(ins):
        nh = sum(1 for k in ks if ins[k]["txt"].startswith("HFMA2"))
        if nh < 64:
            continue
        D = {k: decode(ins[k]) for k in ks}
        # webs: value defined by a register-form HFMA2 (field d), its reads
        cur, webs = {}, []
        fixed = collections.defaultdict(list)   # register -> times of fixed reads / writes: (k, 'r' | 'w')
        for k in ks:
            f = hf(ins[k])
            base, op, w, r, pred = D[k]
            if f:
                for s in f[1:]:
                    x = fld(ins[k]["hex"], s)
                    if x == 255:
                        continue
                    if x in cur:
                        cur[x]["use"].append((k, s))
                    else:
                        fixed[x].append((k, "r"))
            else:
                for x in r:
                    if x in cur:
                        cur[x]["ok"] = False
                        cur[x]["use"].append((k, None))
                    else:
                        fixed[x].append((k, "r"))
            for x in w:
                if x == 255:
                    continue
                if x in cur and (pred or "MRG" in ins[k]["txt"]):   # written only sometimes, or half: the old value lives on in this register
                    cur[x]["ok"] = False
                    cur[x]["use"].append((k, None))
                    fixed[x].append((k, "r"))
                    continue
                if pred and x not in cur:
                    fixed[x].append((k, "r"))
                if x in cur:
                    cur[x]["dead"] = k
                    del cur[x]
                if len(w) == 1 and writes_one(ins[k]) == x and (alu or ins[k]["txt"].startswith("HFMA2")):
                    cur[x] = {"r": x, "def": k, "use": [], "ok": True, "dead": None}
                    webs.append(cur[x])
                else:
                    fixed[x].append((k, "w"))
        for x, wb in cur.items():
            wb["ok"] = wb["ok"] and False   # may be live after the stretch
        pos = {k: n for n, k in enumerate(ks)}
        END = len(ks)
        free_webs = [wb for wb in webs if wb["ok"] and wb["use"]]
        pool = sorted({wb["r"] for wb in free_webs})
        first = {x: min(pos[wb["def"]] for wb in free_webs if wb["r"] == x) for x in pool}
        # when a pool register is taken by a value that stays where it is
        busy = {x: [] for x in pool}
        for wb in webs:
            if not (wb["ok"] and wb["use"]) and wb["r"] in busy:
                e = END if wb["dead"] is None else max([pos[u[0]] for u in wb["use"]] + [pos[wb["def"]]])
                busy[wb["r"]].append((pos[wb["def"]], e))
        for x in pool:
            ev = sorted((pos[k], t) for k, t in fixed.get(x, []))
            wdefs = sorted(pos[wb["def"]] for wb in webs if wb["r"] == x)
            for n, (p, t) in enumerate(ev):
                if t == "w":   # a fixed value: until its last fixed read before the next definition, or the end when none follows
                    nxt = min([q for q, u in ev if u == "w" and q > p] + [q for q in wdefs if q > p] + [END])
                    reads = [q for q, u in ev if u == "r" and p < q <= nxt]
                    busy[x].append((p, END if nxt == END else max(reads + [p])))
                elif not any(u == "w" and q < p for q, u in ev) and not any(q < p for q in wdefs):
                    busy[x].append((0, p))
        # everything that is not a plain ALU instruction (memory, conversions I2F / F2F, MUFU, RRO, S2R ...) may read its registers after it has
        # issued and write after others have: 22 Dec, 0 of 20 texts the same before this covered more than memory
        defs = collections.defaultdict(list)
        for k in ks:
            for x in D[k][2]:
                defs[x].append(pos[k])
        for k in ks:
            if D[k][0] not in FIXED:
                for x in D[k][2]:   # a late write nobody waits for: the register is not free before ptxas used it again
                    if x in busy and not any(pos[k] < q for q, t in [(pos[j], u) for j, u in fixed.get(x, [])] if t == "r"):
                        busy[x].append((pos[k], min([q for q in defs[x] if q > pos[k]] + [END])))
                for x in D[k][3]:
                    if x in busy:
                        busy[x].append((pos[k] - 1, min([q for q in defs[x] if q > pos[k]] + [END])))
        taken = {x: sorted(b) for x, b in busy.items()}

        def is_free(x, a, b):   # (a, b]: written at a, last read at b (another value may be last read at a, or written at b)
            return a >= first[x] and all(b <= s or a >= e for s, e in taken[x])

        n0, c0 = conflicts(ins, ks)
        # per read: the banks its instruction already uses (uncached)
        held, badbank = {}, {}
        for k in ks:
            f = hf(ins[k])
            if not f:
                held = {}
                continue
            new, need = {}, {}
            for bit, s in enumerate("abc"):
                if s in f:
                    x = fld(ins[k]["hex"], s)
                    if x != 255 and held.get(s) != x:
                        need[s] = x % 4
                    if (ins[k]["ctl"] >> (17 + bit)) & 1:
                        new[s] = x
            held = new
            for s in f[1:]:
                badbank[(k, s)] = {v for q, v in need.items() if q != s} if f == "dabc" else set()
        # from ptxas's own (valid) assignment: exchange two registers for a chain of overlapping values (Kempe chains) while the
        # number of conflicts does not grow
        for wb in free_webs:
            wb["a"], wb["b"] = pos[wb["def"]], max(pos[u[0]] for u in wb["use"])
            wb["x"] = wb["r"]
            bad = collections.Counter(v for u in wb["use"] for v in badbank[u])
            wb["cost"] = [bad[v] for v in range(4)]
            # a value the reuse cache holds (flagged reads) keeps its register: the flag names it in the next instruction
            wb["pin"] = any((ins[k]["ctl"] >> (17 + "abc".index(s))) & 1 for k, s in wb["use"])
        at_reg = {x: [wb for wb in free_webs if wb["x"] == x] for x in pool}

        def fits(wb, x):
            return wb["a"] >= first[x] and all(wb["b"] <= s or wb["a"] >= e for s, e in taken[x])

        def chain(wb, x):   # the values to move between wb's register and x, or None
            r, comp, todo = wb["x"], {id(wb): wb}, [wb]
            while todo:
                q = todo.pop()
                if q["pin"] or not fits(q, x if q["x"] == r else r):
                    return None
                for o in at_reg[x if q["x"] == r else r]:
                    if id(o) not in comp and not (o["b"] <= q["a"] or o["a"] >= q["b"]):
                        comp[id(o)] = o
                        todo.append(o)
                        if len(comp) > 400:
                            return None
            return list(comp.values())

        rnd = random.Random(seed)
        done = 0
        for sweep in range(int(os.environ.get("SASSFIX_SWEEPS", "8"))):
            hot = [wb for wb in free_webs if wb["cost"][wb["x"] % 4] and not wb["pin"]]
            if not hot:
                break
            rnd.shuffle(hot)
            moved = 0
            for wb in hot:
                if not wb["cost"][wb["x"] % 4]:
                    continue
                best = None
                regs = [x for x in pool if x != wb["x"] and x % 4 != wb["x"] % 4]
                rnd.shuffle(regs)
                for x in regs:
                    ch = chain(wb, x)
                    if ch is None:
                        continue
                    r = wb["x"]
                    d = sum(q["cost"][(x if q["x"] == r else r) % 4] - q["cost"][q["x"] % 4] for q in ch)
                    if best is None or d < best[0]:
                        best = (d, x, ch)
                    if d <= -len(ch):
                        break
                if best and (best[0] < 0 or best[0] == 0 and sweep > 1 and rnd.random() < 0.5):
                    d, x, ch = best
                    r = wb["x"]
                    for q in ch:
                        at_reg[q["x"]].remove(q)
                    for q in ch:
                        q["x"] = x if q["x"] == r else r
                        at_reg[q["x"]].append(q)
                    moved += 1
            if not moved:
                break
        for x in pool:   # no two values in a register at once
            v = sorted((q["a"], q["b"]) for q in at_reg[x])
            assert all(p[1] <= q[0] for p, q in zip(v, v[1:])), "overlap"
        for wb in free_webs:
            if wb["x"] != wb["r"]:
                ren[(wb["def"], "d")] = wb["x"]
                for k, s in wb["use"]:
                    ren[(k, s)] = wb["x"]
                done += 1
        prove(ins, ks, D, ren)
        n1, c1 = conflicts(ins, ks, lambda k, f: ren.get((k, f), fld(ins[k]["hex"], f)))
        tot[0] += n0
        tot[1] += c0
        tot[2] += c1
        if verbose:
            print(f"  stretch at {ins[ks[0]]['at']:#x}: {len(ks)} instructions, HFMA2 {n0}, conflicts {c0} -> {c1}; {done} sums moved, pool {len(pool)} (banks {sorted(collections.Counter(x % 4 for x in pool).items())})")
    return ren, tot


def newtext(i, m):   # the instruction's text with fields renamed (for the check)
    f = hf(i) or "d"
    op, rest = i["txt"].split(" ", 1)
    args = rest.split(",")
    for k, s in enumerate(f):
        if s in m:
            args[k] = re.sub(r"\bR\d+\b", f"R{m[s]}", args[k], count=1)
    return op + " " + ",".join(args)


def main():
    src, dst = sys.argv[1:3]
    want = sys.argv[3].split(",") if len(sys.argv) > 3 else [""]
    cache = os.environ.get("SASSFIX_CACHE")   # a folder: the plan of a kernel whose code did not change
    quiet = "SASSFIX_QUIET" in os.environ
    blob = bytearray(open(src, "rb").read())
    fs = functions(dump(src))
    plan, used = {}, set()
    for name, ins in fs.items():
        if not any(w in name for w in want) or sum(i["txt"].startswith("HFMA2") for i in ins) < 100:
            continue
        key = hashlib.sha1(b"9" + b"".join(i["hex"].to_bytes(8, "little") + i["ctl"].to_bytes(3, "little") for i in ins)).hexdigest()
        cf = os.path.join(cache, key + ".json") if cache else None
        if cf and os.path.exists(cf):
            j = json.load(open(cf))
            ren, tot = {(k, f): x for k, f, x in j["ren"]}, j["tot"]
        else:
            ren = None
            b = None
            for alu, seed in ((False, 1), (True, 1), (False, 2), (True, 2)):   # the sums alone, or the masked weights too: the better of the two
                if seed == 2 and ren is not None:
                    break
                try:
                    a, b = fix(ins, not quiet, alu, seed)
                except Unsafe as ex:
                    print(f"sassfix: {name[:60]}: a plan refused: {ex}")
                    continue
                if a is not None and (ren is None or b[2] < tot[2]):
                    ren, tot = a, b
            if ren is None:
                print(f"sassfix: {name[:70]}: left as it is ({b})")
                ren, tot = {}, [0, 0, 0]
            if cf:
                os.makedirs(cache, exist_ok=True)
                json.dump({"ren": [[k, f, x] for (k, f), x in ren.items()], "tot": tot}, open(cf, "w"))
        by = collections.defaultdict(dict)
        for (k, f), x in ren.items():
            by[k][f] = x
        # the code's place in the file: its bytes, control words between
        code = b"".join(i["hex"].to_bytes(8, "little") for i in ins[:3])
        at = -1
        p = 0
        while True:
            p = blob.find(code, p)
            if p < 0:
                break
            if p >= 8 and p not in used and all(int.from_bytes(blob[p - 8 + i["at"]:p + i["at"]], "little") == i["hex"] for i in ins):
                at = p - 8
                used.add(p)
                break
            p += 8
        if at < 0:
            raise SystemExit("  the code is not in the file as disassembled")
        for k, m in by.items():
            i = ins[k]
            h = i["hex"]
            for f, x in m.items():
                h = h & ~(0xFF << FLD[f]) | x << FLD[f]
            blob[at + i["at"]:at + i["at"] + 8] = h.to_bytes(8, "little")
        plan[name] = by
        print(f"sassfix: {name[:70]}: HFMA2 {tot[0]}, bank conflicts {tot[1]} -> {tot[2]}")
    open(dst, "wb").write(blob)
    gs = functions(dump(dst))   # the check
    for name, by in plan.items():
        a, b = fs[name], gs[name]
        assert len(a) == len(b)
        for k, (i, j) in enumerate(zip(a, b)):
            t = newtext(i, by[k]) if k in by else i["txt"]
            if re.sub(r"\s+", "", t) != re.sub(r"\s+", "", j["txt"]):
                raise SystemExit(f"  CHECK FAILED at {i['at']:#x}: {t}  /  {j['txt']}")
        if not quiet:
            print(f"  check: {len(by)} instructions renamed, all {len(a)} read back as planned")


if __name__ == "__main__":
    main()
