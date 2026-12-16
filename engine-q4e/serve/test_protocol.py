#!/usr/bin/env python3
"""test_protocol.py [MOCK]: Strata's engine line protocol as q4e speaks it (src/q4e_serve.cpp), against q4e-mock (no GPU).

Each test starts the mock with its own settings and talks to it on stdin/stdout as Strata's server does: the handshake,
greedy replies, max_new, drafts (prompt lookup, the draft layer) that leave the reply unchanged, sampling with a seed (the
same with and without drafts), logit_bias, the conversation reuse (RESUME) through the recurrent states' copies, STOP while
writing and while reading, a STOP that came before a request line, refused lines, QUIT and the end of stdin. With --batch
(BGEN): sampled slots that draft and answer as alone, a slot that fills and goes on in slot 0 (or changes places with
slot 0's conversation), and extra slots of different sizes taken smallest first.
Plain Python 3, no packages. MOCK defaults to engine-q4e/build/q4e-mock (serve/build_mock.sh builds it)."""
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MOCK = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "build" / "q4e-mock")
EOS = 248046
FALLBACK = list(range(1000, 1024))
TMP = Path(tempfile.mkdtemp(prefix="q4e-proto-"))


class Engine:
    def __init__(self, args=(), **env):
        e = dict(os.environ)
        e.update({k: str(v) for k, v in env.items()})
        with open(TMP / "engine.err", "a") as err:   # the engine's log; a pipe nobody reads would fill and stop it
            self.p = subprocess.Popen([MOCK, "--serve", "--native", "none.gguf", "--max-context", "4096", *args], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=e)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.info = self.line()
        self.ready = self.line()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def line(self, timeout=10.0):
        return self.q.get(timeout=timeout)

    def send(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def gen(self, ids, max_new=100, keys="", stop_after=None, stop_on_pp=False):
        """-> (tokens, done fields, resume, pp lines); stop_after=n: STOP after the n-th token"""
        self.send(f"GEN {max_new}{' ' + keys if keys else ''} {','.join(map(str, ids))}")
        toks, resume, pps = [], None, []
        while True:
            line = self.line()
            assert line is not None, "the engine ended"
            head = line.split()[0]
            if head == "T":
                toks.append(int(line.split()[1]))
                if stop_after is not None and len(toks) == stop_after:
                    self.send("STOP")
            elif head == "PP":
                pps.append(line)
                if stop_on_pp and len(pps) == 1:
                    self.send("STOP")
            elif head == "RESUME":
                resume = int(line.split()[1])
            elif head == "DONE":
                return toks, line.split()[1:], resume, pps
            elif head == "ERR":
                return None, line, resume, pps
            else:
                raise AssertionError("unexpected line " + line)

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
        return self.p.returncode


def script(path, rules):
    with open(path, "w") as f:
        for when, reply in rules:
            f.write("when " + ",".join(map(str, when)) + "\nreply " + ",".join(map(str, reply)) + "\n")
    return str(path)


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def handshake():
    e = Engine()
    assert e.info.startswith("INFO engine=q4e ") and "logit_bias=1" in e.info, e.info
    assert e.ready == "READY 4096 stop", e.ready
    assert e.close() == 0


@test
def greedy_reply_and_length():
    e = Engine()
    toks, done, resume, _ = e.gen([1, 2, 3])
    assert toks == FALLBACK + [EOS], toks
    assert done[0] == "25" and done[1] == "3" and done[4] == "stop" and resume == 0, done
    toks, done, _, _ = e.gen([7, 8, 9], max_new=5)
    assert toks == FALLBACK[:5] and done[4] == "length", (toks, done)
    e.close()


@test
def script_rules():
    s = script(TMP / "s1.txt", [([5, 6], [70, 80, 90]), ([11], [12, 13])])
    e = Engine(Q4E_MOCK_SCRIPT=s)
    assert e.gen([1, 5, 6])[0] == [70, 80, 90, EOS]
    assert e.gen([5, 6, 4, 11])[0] == [12, 13, EOS]   # the trigger that ends latest
    e.close()


def long_reply(n=300):
    # repeats (prompt lookup finds them) and new tokens
    return [2000 + (i % 37) if (i // 50) % 2 else 3000 + i for i in range(n)]


@test
def drafts_leave_the_reply_unchanged():
    s = script(TMP / "s2.txt", [([5, 6], long_reply())])
    plain = Engine(Q4E_MOCK_SCRIPT=s)
    want = plain.gen([1, 5, 6], max_new=400)[0]
    plain.close()
    assert want == long_reply() + [EOS]
    for args in (["--lookup", "15"], ["--spec", "4"], ["--lookup", "15", "--spec", "4"]):
        e = Engine(args, Q4E_MOCK_SCRIPT=s)
        toks, done, _, _ = e.gen([1, 5, 6], max_new=400)
        assert toks == want, (args, toks[:20])
        acc, off = int(done[5]), int(done[6])
        assert 0 < acc <= off, (args, done)
        if "--spec" in args:
            assert acc < off, ("every 5th MTP draft is wrong", done)
        # max_new inside a window of drafts: exactly max_new tokens
        toks, done, _, _ = e.gen([1, 5, 6, 9], max_new=37)
        assert len(toks) == 37 and done[4] == "length", (len(toks), done)
        e.close()


@test
def sampling_seed_drafts_and_bias():
    s = script(TMP / "s3.txt", [([5, 6], long_reply(120))])
    runs = {}
    for name, args in (("plain", []), ("drafts", ["--lookup", "15", "--spec", "4"])):
        e = Engine(args, Q4E_MOCK_SCRIPT=s)
        runs[name] = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=7")[0]
        again = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=7")[0]
        other = e.gen([1, 5, 6], max_new=60, keys="temperature=1.0 seed=8")[0]
        assert runs[name] == again and runs[name] != other, name
        e.close()
    # a draft is accepted where the request's own draw equals it: the same draws, the same reply
    assert runs["plain"] == runs["drafts"], (runs["plain"][:10], runs["drafts"][:10])
    greedy = long_reply(120)
    assert runs["plain"] != greedy[:60]
    e = Engine(["--lookup", "15"])
    # greedy with a bias: the reply's 1000 banned, so 1001 (8) wins over 1007 (7.5), and then again (the toy reply starts over)
    assert e.gen([1, 2, 3], max_new=3, keys="logit_bias=1000:-100")[0] == [1001, 1001, 1001]
    assert e.gen([1, 2, 3], max_new=1, keys="logit_bias=1000:-100,1001:-5.5")[0] == [1007]
    # top_k=1 is greedy whatever the temperature
    assert e.gen([1, 2, 3], max_new=5, keys="temperature=2.0 top_k=1 seed=3")[0] == FALLBACK[:5]
    e.close()


@test
def conversation_reuse():
    e = Engine(Q4E_MOCK_CKPT=256)
    p = list(range(5000, 5300))
    toks, done, resume, _ = e.gen(p)
    assert resume == 0
    # the next turn extends the whole conversation: everything the engine holds is reused (the last reply token was never read)
    nxt = p + toks + [7, 7, 7]
    _, done, resume, _ = e.gen(nxt)
    assert resume == len(p) + len(toks) - 1, (resume, len(p), len(toks))
    assert int(done[7]) == resume and int(done[1]) == len(nxt)
    # a prompt that parts from it at 280: back to the recurrent states' copy at 256
    _, _, resume, _ = e.gen(p[:280] + [1, 2, 3])
    assert resume == 256, resume
    # the same prompt again: all but its last token
    q = p[:280] + [1, 2, 3]
    _, _, resume, _ = e.gen(q)
    assert resume == 256, resume   # the engine held the reply after q too, so it went back to its copy
    e.close()


@test
def stop_while_writing():
    s = script(TMP / "s4.txt", [([5, 6], list(range(3000, 3400)))])
    e = Engine(["--spec", "4"], Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=20)
    t0 = time.time()
    toks, done, _, _ = e.gen([5, 6], max_new=1000, stop_after=5)
    assert done[4] == "cancel" and 5 <= len(toks) < 60, (len(toks), done)
    assert time.time() - t0 < 3
    assert int(done[0]) == len(toks)
    # the engine goes on with the next request
    assert e.gen([1, 2, 3])[0] == FALLBACK + [EOS]
    e.close()


@test
def stop_while_reading():
    e = Engine(Q4E_MOCK_CHUNK=64, Q4E_MOCK_CHUNK_MS=40)
    p = list(range(10000, 12000))
    t0 = time.time()
    toks, done, _, pps = e.gen(p, stop_on_pp=True)
    assert toks == [] and done[4] == "cancel" and done[0] == "0", done
    read = int(done[1])
    assert 0 < read < len(p) and time.time() - t0 < 2, (read, time.time() - t0)
    f = pps[0].split()
    assert len(f) == 5 and int(f[2]) == len(p), pps[0]
    # the part read stays: a prompt that goes on from it reads only the rest
    _, _, resume, _ = e.gen(p[:300])
    assert resume == read, (resume, read)
    e.close()


@test
def stop_before_a_request_does_not_cancel_it():
    e = Engine()
    e.send("STOP")
    toks, done, _, _ = e.gen([1, 2, 3])
    assert done[4] == "stop" and toks == FALLBACK + [EOS]
    # a STOP right behind the request's line cancels that request
    e.send("GEN 100 1,2,3\nSTOP")
    lines = []
    while not (lines and lines[-1].startswith("DONE")):
        lines.append(e.line())
    assert lines[-1].split()[5] == "cancel", lines
    e.close()


@test
def refused_lines():
    e = Engine()
    for bad in ("GEN x 1,2", "GEN 5 temperature=abc 1,2", "GEN 5 999999999", "GEN 5 1,,2", "GEN 0 1,2", "GEN 5 temperature=1 top_p=0 1",
                "GEN 5 logit_bias=3:200 1", "GEN 5 prefill=1 1,2", "GEN 5000 1,2,3", "BGEN 0 5 1,2", "GENI 5 x.sve 1,2", "VRAM 100",
                "HELLO", "GEN 5 1,2 3"):
        e.send(bad)
        line = e.line()
        assert line.startswith("ERR "), (bad, line)
    # keys q4e has nothing for are taken (said once on stderr)
    toks, done, _, _ = e.gen([1, 2, 3], max_new=4, keys="ckpt=0 keep=12 pin=7 logprobs=3 pcie_frac=0.5")
    assert toks == FALLBACK[:4], toks
    e.close()


def sve(path, pics):
    """strata-vision's records: pics = [(nx, ny, first value)], rows of the mock's width 8 (value, value + 1, ...)"""
    import struct
    with open(path, "wb") as f:
        for nx, ny, v in pics:
            f.write(struct.pack("<5i", 0x31455653, nx * ny, nx, ny, 8))
            f.write(struct.pack(f"<{nx * ny * 8}f", *[v + i for i in range(nx * ny * 8)]))
    return str(path)


@test
def pictures():
    """GENI (7 Dec): each picture's run of image-pad tokens becomes cells IMAGE_TOK | hash (Strata's ids), the engine gets the
    pictures with their rows before the read; the same pictures reuse the conversation, another key not"""
    import json
    PAD, IMG = 248056, 1 << 30
    log = TMP / "pics.log"
    f = sve(TMP / "a.sve", [(2, 2, 1.0), (2, 1, 50.0)])
    ids = [1, 2] + [PAD] * 4 + [3] + [PAD] * 2 + [4, 5]
    e = Engine(("--vision",), Q4E_MOCK_LOG=log, Q4E_MOCK_CKPT=1)

    def geni(ids, keys, path=f, max_new=3):
        e.send(f"GENI {max_new}{' ' + keys if keys else ''} {path} {','.join(map(str, ids))}")
        lines = [e.line()]
        while lines[-1].split()[0] not in ("DONE", "ERR"):
            lines.append(e.line())
        return lines

    def events(kind):
        return [json.loads(x) for x in open(log) if f'"ev":"{kind}"' in x]

    out = geni(ids, "img_keys=aa,bb")
    assert out[-1].startswith("DONE"), out
    read = events("read")[-1]["tokens"]
    cells = [t for t in read if t >= IMG]
    assert len(cells) == 6 and len(set(cells)) == 6 and read[:2] == [1, 2] and read[6] == 3 and read[9:] == [4, 5], read
    ims = events("images")
    assert ims[-1]["images"] == [[2, 4, 2, 2, 1.0], [7, 2, 2, 1, 50.0]], ims[-1:]
    # the same pictures, the conversation goes on: every cell reused, the ids the same
    out = geni(ids + [6, 7], "img_keys=aa,bb")
    assert out[0] == "RESUME 11" and out[-1].startswith("DONE"), out
    assert events("read")[-1]["tokens"][:11] == read, events("read")[-1]
    # another key for the first picture: the reuse stops at its first cell
    out = geni(ids, "img_keys=ab,bb")
    assert out[0] == "RESUME 2", out
    # no keys: the key comes from the rows (the same rows, the same ids each time)
    geni(ids, "")
    r1 = events("read")[-1]["tokens"]
    out = geni(ids, "")
    assert out[0] == "RESUME 10" and r1[2] >= IMG and r1[2] != read[2], (out, r1[:4])
    # a text request after pictures: none for the engine, the reuse ends before the first picture
    toks, done, resume, _ = e.gen([1, 2, 9, 9], max_new=2)
    assert resume == 2 and events("images")[-1]["images"] == [], (resume, events("images")[-1:])
    for bad in (f"GENI 3 {f} 1,{PAD},3",                                     # fewer pads than the picture's cells
                f"GENI 3 {f} 1,2,3",                                          # pictures without pads
                f"GENI 3 {f} 1," + ",".join([str(PAD)] * 4) + ",3," + ",".join([str(PAD)] * 2),   # ends in a picture
                f"GENI 3 img_keys=aa {f} " + ",".join(map(str, ids)),        # a key for one of two pictures
                f"GENI 3 /nonexistent.sve 1,2",
                f"BGENI 0 3 {f} " + ",".join(map(str, ids))):
        e.send(bad)
        line = e.line()
        assert line.startswith("ERR "), (bad, line)
    out = geni(ids, "img_keys=aa,bb")   # the engine goes on after the refusals
    assert out[-1].startswith("DONE"), out
    e.close()
    e = Engine()   # without --vision
    e.send(f"GENI 3 {f} " + ",".join(map(str, ids)))
    assert e.line().startswith("ERR GENI: this engine was started without --vision")
    e.close()


@test
def quit_and_end_of_input():
    e = Engine()
    assert e.close() == 0
    e = Engine()
    e.p.stdin.close()
    assert e.p.wait(timeout=5) == 0
    # the requests queued before the end of stdin are answered, as a script that pipes them in expects
    e = Engine()
    e.send("GEN 100 1,2,3\nGEN 2 4,5")
    e.p.stdin.close()
    assert e.p.wait(timeout=5) == 0
    lines = []
    while not lines or lines[-1] is not None:
        lines.append(e.line())
    assert [x.split()[5] for x in lines[:-1] if x.startswith("DONE")] == ["stop", "length"], lines


class Batch:
    """--batch: BGEN requests and every slot's tokens as its BT lines come (any slot's, in any order)"""

    def __init__(self, e):
        self.e, self.toks, self.done, self.errs = e, {}, {}, []

    def pump(self):
        line = self.e.line(timeout=30.0)
        assert line is not None, "the engine ended"
        f = line.split()
        if f[0] == "BT":
            self.toks[int(f[1])].append(int(f[2]))
        elif f[0] == "BDONE":   # produced, finish, ms, accepted, offered, rounds
            self.done[int(f[1])] = f[2:]
        elif f[0] == "ERR":
            self.errs.append(line)
        return f

    def bgen(self, slot, ids, max_new=100, keys=""):
        """-> True when the slot goes on decoding after its first token"""
        self.e.send(f"BGEN {slot} {max_new}{' ' + keys if keys else ''} {','.join(map(str, ids))}")
        self.toks[slot] = []
        while True:
            f = self.pump()
            if f[0] == "T":
                self.toks[slot].append(int(f[1]))
            elif f[0] == "BADM":
                return f[2] == "1"
            elif f[0] == "ERR":
                raise AssertionError(" ".join(f))

    def until(self, cond):
        while not cond():
            self.pump()


def events(path):
    import json
    return [json.loads(x) for x in open(path)] if Path(path).exists() else []


@test
def batch_sampled_slots_draft():
    # 10 Dec: a sampled conversation in a slot drafts too (before, only greedy ones did): its own pick a row, so the reply is
    # the one it gets alone with the same seed, with drafts or without
    s = script(TMP / "b1.txt", [([5, 6], long_reply(200)), ([7, 8], long_reply(180)[::-1])])
    e = Engine(["--lookup", "15", "--spec", "4"], Q4E_MOCK_SCRIPT=s)
    want = {0: e.gen([1, 5, 6], max_new=120, keys="temperature=1.0 seed=7")[0],
            1: e.gen([2, 7, 8], max_new=120, keys="temperature=1.0 seed=9")[0]}
    e.close()
    assert want[0] != long_reply(200)[:120]   # (sampled: not the greedy reply)
    for args, env in ((["--lookup", "15", "--spec", "4"], {}), (["--lookup", "15", "--spec", "4"], {"Q4E_BATCH_DRAFTS_SAMPLED": "0"}),
                      ([], {})):
        e = Engine(args + ["--batch", "3"], Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=1, **env)
        b = Batch(e)
        assert b.bgen(0, [1, 5, 6], 120, "temperature=1.0 seed=7")
        assert b.bgen(1, [2, 7, 8], 120, "temperature=1.0 seed=9")
        b.until(lambda: len(b.done) == 2)
        for i in (0, 1):
            assert b.toks[i] == want[i], (args, env, i, b.toks[i][:12], want[i][:12])
            accepted = int(b.done[i][3])
            if args and not env:
                assert accepted > 0, ("a sampled slot drafts", b.done[i])
            else:
                assert accepted == 0, (args, env, b.done[i])
        assert not b.errs, b.errs
        e.close()


@test
def batch_full_slot_goes_on():
    # 10 Dec: a conversation that fills its extra slot is held until engine slot 0 is free and then goes on there (before, its
    # reply ended: length); Q4E_SLOT_FULL=end keeps the old way
    a_reply, b_reply = [3000 + i for i in range(300)], [4000 + i for i in range(150)]
    s = script(TMP / "b2.txt", [([5, 6], a_reply), ([7, 8], b_reply)])
    for mode in ("hold", "end"):
        log = TMP / f"b2-{mode}.log"
        env = dict(Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=2, Q4E_MOCK_SLOT_CTX="64", Q4E_SLOT_SPARE=16, Q4E_MOCK_LOG=str(log))
        if mode == "end":
            env["Q4E_SLOT_FULL"] = "end"
        e = Engine(["--batch", "3"], **env)
        b = Batch(e)
        assert b.bgen(0, [1, 5, 6], 400)
        b.until(lambda: len(b.toks[0]) >= 100)   # slot 0's conversation is too long for a slot of 64: the next prompt goes to one
        assert b.bgen(1, [2, 7, 8], 400)
        b.until(lambda: len(b.done) == 2)
        assert b.toks[0] == a_reply + [EOS] and b.done[0][1] == "stop", b.done
        if mode == "hold":
            assert b.toks[1] == b_reply + [EOS] and b.done[1][1] == "stop", (len(b.toks[1]), b.done[1])
            assert any(ev["ev"] == "move" and ev["to"] == 0 and ev["slot"] == 1 for ev in events(log)), "slot 1 went on in engine slot 0"
        else:
            assert b.done[1][1] == "length" and len(b.toks[1]) < 64 and b.toks[1] == b_reply[:len(b.toks[1])], b.done[1]
        assert not b.errs, b.errs
        e.close()


@test
def batch_full_slot_swaps_with_slot_0():
    # the conversation in engine slot 0 fits the full slot with room to spare: the two change places, both go on
    a_reply, b_reply = [3000 + i for i in range(200)], [4000 + i for i in range(120)]
    s = script(TMP / "b3.txt", [([5, 6], a_reply), ([7, 8], b_reply)])
    log = TMP / "b3.log"
    e = Engine(["--batch", "2"], Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=5, Q4E_MOCK_SLOT_CTX="64", Q4E_SLOT_SPARE=16, Q4E_MOCK_LOG=str(log))
    b = Batch(e)
    assert b.bgen(0, [1, 5, 6], 400)
    b.until(lambda: len(b.toks[0]) >= 34)   # ~37 positions: it moves to the slot of 64 with 16 to spare, the next prompt is read in 0
    assert b.bgen(1, [2, 7, 8], 400)
    b.until(lambda: len(b.done) == 2)
    assert b.toks[0] == a_reply + [EOS] and b.toks[1] == b_reply + [EOS], (len(b.toks[0]), len(b.toks[1]), b.done)
    ev = events(log)
    assert any(x["ev"] == "move" and x["from"] == 0 and x["to"] == 1 for x in ev), "slot 0's conversation moved out for the read"
    assert any(x["ev"] == "swap" for x in ev), [x for x in ev if x["ev"] != "bwin"]
    assert not b.errs, b.errs
    e.close()


@test
def batch_slot_sizes_best_fit():
    # Q4E_SLOT_CTX-like sizes a slot (the mock's Q4E_MOCK_SLOT_CTX): a short prompt read beside slot 0's conversation goes to the
    # smallest slot that takes it with room to spare, so the large one stays free for a long conversation
    a_reply, b_reply, c_reply = [3000 + i for i in range(60)], [4000 + i for i in range(300)], [5000 + i for i in range(40)]
    s = script(TMP / "b4.txt", [([5, 6], a_reply), ([7, 8], b_reply), ([9, 9], c_reply)])
    log = TMP / "b4.log"
    e = Engine(["--batch", "3"], Q4E_MOCK_SCRIPT=s, Q4E_MOCK_TOKEN_MS=3, Q4E_MOCK_SLOT_CTX="512,96", Q4E_SLOT_SPARE=32,
               Q4E_MOCK_LOG=str(log))
    b = Batch(e)
    assert b.bgen(0, [1, 5, 6], 400)
    b.until(lambda: len(b.toks[0]) >= 10)
    assert b.bgen(1, [2, 7, 8], 400)   # slot 0's ~13 positions fit both free slots: the one of 96 takes them, 512's stays free
    moves = [x for x in events(log) if x["ev"] == "move"]
    assert moves and moves[-1]["from"] == 0 and moves[-1]["to"] == 2 and moves[-1]["slot"] == 0, moves
    b.until(lambda: 0 in b.done and len(b.toks[1]) >= 150)
    assert b.bgen(2, [3, 9, 9], 400)   # slot 0's ~153 positions: only the slot of 512 takes them with 32 to spare
    moves = [x for x in events(log) if x["ev"] == "move"]
    assert moves[-1]["from"] == 0 and moves[-1]["to"] == 1 and moves[-1]["slot"] == 1, moves
    b.until(lambda: len(b.done) == 3)
    assert b.toks[0] == a_reply + [EOS] and b.toks[1] == b_reply + [EOS] and b.toks[2] == c_reply + [EOS]
    assert not b.errs, b.errs
    e.close()


def main():
    if not Path(MOCK).exists():
        sys.exit(f"no {MOCK}: build it with serve/build_mock.sh")
    failed = 0
    for fn in TESTS:
        t0 = time.time()
        try:
            fn()
            print(f"ok    {fn.__name__} ({time.time() - t0:.1f} s)")
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(ex).__name__}: {ex}")
    print(f"{len(TESTS) - failed} of {len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
