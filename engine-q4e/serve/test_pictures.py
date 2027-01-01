#!/usr/bin/env python3
"""test_pictures.py [MOCK]: the command VIS (a picture's rows from the engine's own encoder) as q4e speaks it (src/q4e_serve.cpp), against q4e-mock
(no GPU): idle, between a reply's windows, between a read's chunks, beside the batch slots, refusals that leave the engine as it was, the rows used by a
GENI, a picture still waiting when the input ends. Plain Python 3, no packages. MOCK defaults to engine-q4e/build/q4e-mock (serve/build_mock.sh)."""
import json
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_protocol as P  # noqa: E402  (its Engine and folder; its tests run only as a program)

TMP, PAD = P.TMP, 248056
LONG = P.TMP / "long.txt"
LONG.write_text("when 5,6,7\nreply " + ",".join(str(2000 + i) for i in range(150)) + "\n")


def pixels(name, red, gx, gy):
    p = TMP / name
    p.write_bytes(struct.pack("<3i", 0x31424752, gx, gy) + bytes([red, 0, 0]) * (gx * gy * 256))
    return p


def rows(path):
    b = Path(path).read_bytes()
    h = struct.unpack("<5i", b[:20])
    return h, struct.unpack(f"<{h[1] * h[4]}f", b[20:])


def until(e, *heads):
    """the lines up to the first that starts with one of `heads`, that one included"""
    out = []
    while True:
        line = e.line()
        assert line is not None, "the engine ended"
        out.append(line)
        if line.startswith(heads):
            return out


def engine(*args, **env):
    return P.Engine(("--vision", *args), Q4E_MOCK_VIT=1, **env)


def test_idle():
    e = engine()
    assert "vis=1" in e.info.split(), e.info
    a, out = pixels("a.rgb", 200, 40, 30), TMP / "a.sve"
    e.send(f"VIS 7 {a} {out}")
    f = e.line().split()
    assert f[:5] == ["VIS", "7", "300", "20", "15"], f
    h, v = rows(out)
    assert h == (0x31455653, 300, 20, 15, 8) and v[0] == 200 and v[8 * 299 + 1] == 299, (h, v[:2])
    toks, done, _, _ = e.gen([1, 2, 3])
    assert toks == P.FALLBACK + [P.EOS] and done[4] == "stop", (toks, done)
    e.close()


def test_without_encoder():
    e = P.Engine(("--vision",))
    assert "vis=1" not in e.info.split()
    e.send("VIS 3 x y")
    assert e.line() == "ERR VIS 3: the engine was started without its picture encoder"
    assert e.gen([1, 2, 3])[0] == P.FALLBACK + [P.EOS]
    e.close()


def test_refusals():
    e = engine(Q4E_MOCK_VIT_ROWS=100)
    big = pixels("big.rgb", 1, 40, 30)
    for line, want in ((f"VIS 1 {TMP / 'none.rgb'} {TMP / 'o'}", "ERR VIS 1: "), ("VIS 2 only", "ERR VIS 2: expected"), ("VIS", "ERR VIS 0: expected"),
                       (f"VIS 4 {big} {TMP / 'o'}", "ERR VIS 4: a picture of 300 rows"), (f"VIS 5 {big} a b", "ERR VIS 5: expected")):
        e.send(line)
        got = e.line()
        assert got.startswith(want), (line, got)
    small, out = pixels("s.rgb", 9, 4, 4), TMP / "s.sve"
    e.send(f"VIS 6 {small} {out}")
    assert e.line().split()[:5] == ["VIS", "6", "4", "2", "2"]
    assert e.gen([1, 2, 3])[0] == P.FALLBACK + [P.EOS]
    e.close()


def test_beside_a_reply():
    """a picture is taken between two windows of a reply, whose tokens stay the same"""
    e = engine(Q4E_MOCK_SCRIPT=LONG, Q4E_MOCK_TOKEN_MS=10)
    a, out = pixels("r.rgb", 5, 8, 8), TMP / "r.sve"
    e.send("GEN 400 5,6,7")
    got = until(e, "T ")
    e.send(f"VIS 11 {a} {out}")
    got += until(e, "VIS ")
    at = len(got)
    got += until(e, "DONE")
    toks = [int(x.split()[1]) for x in got if x.startswith("T ")]
    assert toks == [2000 + i for i in range(150)] + [P.EOS], toks
    before = sum(x.startswith("T ") for x in got[:at])
    assert before < 20, f"the picture waited for {before} tokens"
    e.close()


def test_beside_a_read():
    """... and between two chunks of a prompt read"""
    e = engine(Q4E_MOCK_CHUNK_MS=30)
    a, out = pixels("q.rgb", 6, 8, 8), TMP / "q.sve"
    e.send("GEN 5 " + ",".join(str(100 + i % 50) for i in range(2000)))   # 32 chunks, ~1 s
    until(e, "RESUME")
    e.send(f"VIS 12 {a} {out}")
    t0 = time.time()
    got = until(e, "VIS ", "T ")
    assert got[-1].startswith("VIS 12 16 4 4"), got[-1]
    assert time.time() - t0 < 0.5
    assert until(e, "DONE")[-1].split()[1] == "5"
    e.close()


def test_beside_slots():
    """two replies in batch slots, pictures between their windows and during a third one's read; the replies as without pictures"""
    e = engine("--batch", "3", Q4E_MOCK_SCRIPT=LONG, Q4E_MOCK_TOKEN_MS=5, Q4E_MOCK_CHUNK_MS=20)
    a = pixels("b.rgb", 7, 8, 8)
    lines = []
    for s in (0, 1):
        e.send(f"BGEN {s} 400 {50 + s},5,6,7")
        lines += until(e, f"BADM {s}")
    for i in range(5):
        e.send(f"VIS {20 + i} {a} {TMP / f'b{i}.sve'}")
    e.send("BGEN 2 400 60,5,6,7")
    e.send(f"VIS 30 {a} {TMP / 'b30.sve'}")
    seen, left, toks = [], {0, 1, 2}, {0: [], 1: [], 2: []}
    end = time.time() + 20
    while left and time.time() < end:
        f = (lines.pop(0) if lines else e.line()).split()
        if f[0] == "VIS":
            seen.append(int(f[1]))
        elif f[0] == "BT":
            toks[int(f[1])].append(int(f[2]))
        elif f[0] == "BDONE":
            left.discard(int(f[1]))
        else:
            assert f[0] in ("T", "PP", "DONE", "BADM"), f
    assert not left and seen == [20, 21, 22, 23, 24, 30], (left, seen)
    for s in (0, 1, 2):
        assert toks[s][-3:] == [2148, 2149, P.EOS] and len(toks[s]) == 150, (s, len(toks[s]), toks[s][-3:])   # (the first token is a T line)
    e.close()


def test_rows_in_a_prompt():
    log = TMP / "geni.jsonl"
    e = engine(Q4E_MOCK_LOG=log)
    a, out = pixels("g.rgb", 77, 6, 4), TMP / "g.sve"
    e.send(f"VIS 1 {a} {out}")
    assert e.line().startswith("VIS 1 6 3 2")
    e.send(f"GENI 3 img_keys=ab {out} 1," + ",".join([str(PAD)] * 6) + ",2,3")
    until(e, "DONE")
    im = [json.loads(x) for x in log.read_text().splitlines()]
    im = [x["images"] for x in im if x["ev"] == "images"]
    assert im and im[0] == [[1, 6, 3, 2, 77.0]], im
    e.close()


def test_input_ends():
    """a picture that still waits when the input ends is answered first"""
    e = engine(Q4E_MOCK_VIT_MS=100)
    a = pixels("z.rgb", 1, 4, 4)
    for i in range(3):
        e.send(f"VIS {i} {a} {TMP / f'z{i}.sve'}")
    e.p.stdin.close()
    assert [e.line().split()[1] for _ in range(3)] == ["0", "1", "2"] and e.line() is None
    e.p.wait(timeout=5)


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name)
        except Exception as ex:  # noqa: BLE001
            bad += 1
            print("FAIL", name, type(ex).__name__, str(ex)[:400])
    print(f"{len(tests) - bad} of {len(tests)} passed")
    sys.exit(bool(bad))
