#!/usr/bin/env python3
"""test_strata_pictures.py --strata DIR --mock BIN --vis BIN --tokenizer DIR [--work DIR] [TEST ...]: Strata's own server (serve/server.py,
taught by engine-q35/serve_qwen4.py) with pictures encoded by the engine (the vision section's "engine": true, class EnginePictures) and
with the shared start ("auto_pin": true), over q4e-mock: no GPU, no model. q4e-mock and q4e_vis come from serve/build_mock.sh.

Run it with the Python of Strata's venv (Pillow makes the test pictures); Linux. Checked through the HTTP API and the mock's log: the
rows of a picture from the engine's command VIS, each picture in its place, one picture encoded once; what the engine cannot take goes
through the CPU reader (here a stand-in that answers with rows of its own), started for that picture and ended after it: a picture too
large for the lent memory, an engine without its encoder, an engine killed at a picture; a broken file is the client's error (400); a
config without "engine" is served as before; a picture beside a long reply of another conversation; pin= at the end of the system
prompt and its tools, the same for every conversation that starts with them.

Every server runs on 127.0.0.1 with a free port, its own state folder (XDG_STATE_HOME, HOME) and STRATA_KEEP_LEFTOVERS=1, so it never
touches another Strata install's engines; each is stopped at its test's end."""
import argparse
import base64
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--strata", required=True, help="a Strata checkout taught by engine-q35/serve_qwen4.py (serve/server.py)")
ap.add_argument("--mock", required=True, help="q4e-mock (serve/build_mock.sh)")
ap.add_argument("--vis", required=True, help="q4e_vis (serve/build_mock.sh builds it too)")
ap.add_argument("--tokenizer", required=True, help="Qwen4's tokenizer folder (vocab.json, merges.txt, chat_template.jinja ...)")
ap.add_argument("--work", default=str(Path(__file__).resolve().parent.parent / "build" / "e2e-pictures"))
ap.add_argument("only", nargs="*", help="these tests only")
A = ap.parse_args()

W = Path(A.work).resolve()
W.mkdir(parents=True, exist_ok=True)
MLOG, SLOG = W / "mock.jsonl", W / "serve.log"

# strata-vision's stand-in: its protocol, 6 rows of 8 floats, the first one 555
FAKE = W / "fake_vision.py"
FAKE.write_text(f"#!{sys.executable}\n" + """import struct, sys
print("READY 8", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    _, img, out = line.split()
    open(img, "rb").read()
    open(out, "wb").write(struct.pack("<5i", 0x31455653, 6, 6, 1, 8) + struct.pack("<8f", 555, 0, 0, 0, 0, 0, 0, 0) * 6)
    print("OK 6 6 1 1", flush=True)
""")
FAKE.chmod(0o755)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def children(pid):
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(f[1]) == pid:
                out += [int(p.name)] + children(int(p.name))
    return out


class Server:
    now = None

    def __init__(self, vision=None, config=None, **env):
        self.port = free_port()
        cfg = {"tokenizer": str(Path(A.tokenizer).resolve()), "model_name": "mock", "family": "qwen4", "port": self.port,
               "exe": str(Path(A.mock).resolve()), "cwd": str(W), "log": str(W / "engine.log"),
               "args": ["--native", str(W / "none.gguf"), "--max-context", "65536", "--spec", "4", "--lookup", "7", "--conversation-cache-mib", "0",
                        "--batch", "3", "--mtp", "nextn", "--vision"],
               "vision": {"exe": str(FAKE), "mmproj": str(W / "none.gguf"), "model": str(W / "none.gguf"), "gpu": False, "max_tokens": 1024,
                          "engine": True, "prep": str(Path(A.vis).resolve()), **(vision or {})},
               "env": {"Q4E_MOCK_LOG": str(MLOG), "Q4E_MOCK_VIT": "1", "Q4E_MOCK_MARGIN": "40", "Q4E_MOCK_SLOT_CTX": "8192",
                       **{k: str(v) for k, v in env.items()}}, **(config or {})}
        (W / "none.gguf").write_bytes(b"")
        p = W / "config.json"
        p.write_text(json.dumps(cfg))
        for f in (MLOG, SLOG):
            f.unlink(missing_ok=True)
        e = dict(os.environ, XDG_STATE_HOME=str(W / "state"), STRATA_KEEP_LEFTOVERS="1", HOME=str(W / "home"))
        (W / "home").mkdir(exist_ok=True)
        with open(SLOG, "w") as log:
            self.p = subprocess.Popen([sys.executable, "serve/server.py", "--engine", "strata", "--config", str(p), "--port", str(self.port),
                                       "--host", "127.0.0.1"], cwd=A.strata, env=e, stdout=log, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        Server.now = self
        end = time.time() + 60
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).read()
                break
            except OSError:
                if time.time() > end or self.p.poll() is not None:
                    raise AssertionError("the server did not start: " + SLOG.read_text()[-1500:]) from None
                time.sleep(0.1)

    def chat(self, content, max_tokens=8, timeout=60, before=(), **kw):
        body = {"model": "mock", "messages": [*before, {"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, **kw}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def close(self):
        Server.now = None
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)

    def log(self):
        return SLOG.read_text()


def picture(w, h, red, fmt="PNG"):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (red, 0, 0)).save(b, format=fmt)
    return {"type": "image_url", "image_url": {"url": f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()}}


def text(s):
    return {"type": "text", "text": s}


def events(kind):
    return [e for e in map(json.loads, MLOG.read_text().splitlines()) if e["ev"] == kind] if MLOG.exists() else []


def last_images():
    """the last request's pictures as the engine got them: [[place, rows, nx, ny, the first row's first number], ...]"""
    v = [e["images"] for e in events("images") if e["images"] and e["images"][0][4] >= 0]
    return v[-1] if v else None


def test_on_the_cards():
    s = Server()
    code, r = s.chat([picture(640, 480, 200), text("What is this?")])
    assert code == 200, r
    im = last_images()
    assert len(im) == 1 and im[0][1:] == [300, 20, 15, 200.0], im
    assert len(events("picture")) == 1 and "300 image tokens on the cards" in s.log(), s.log()[-800:]
    s.chat([picture(640, 480, 200), text("And now?")])   # the same picture again: not encoded again
    assert len(events("picture")) == 1
    code, r = s.chat([picture(96, 128, 10), text("first"), picture(128, 96, 20), text("second")])   # two: each in its place
    assert code == 200 and [x[1:] for x in last_images()] == [[12, 3, 4, 10.0], [12, 4, 3, 20.0]], (r, last_images())
    code, r = s.chat([picture(128, 128, 90, "WEBP"), text("webp")])   # what q4e_vis does not read: through Pillow first
    assert code == 200 and last_images()[0][1:4] == [16, 4, 4], (r, last_images())


def test_what_the_engine_cannot_take():
    s = Server(Q4E_MOCK_VIT_ROWS=100)
    code, r = s.chat([picture(640, 480, 200), text("too large for the lent memory")])
    assert code == 200 and last_images()[0][1:] == [6, 6, 1, 555.0], (r, last_images())
    assert "goes through the CPU reader (a picture of 300 rows" in s.log(), s.log()[-800:]
    code, r = s.chat([picture(64, 64, 33), text("small")])
    assert code == 200 and last_images()[0][4] == 33.0, (r, last_images())
    bad = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n not a picture").decode()}}
    code, r = s.chat([bad, text("broken")])
    assert code == 400 and "could not be read" in r, (code, r)
    left = [p for p in children(s.p.pid) if "fake_vision" in Path(f"/proc/{p}/cmdline").read_text()]
    assert not left, "the CPU reader stayed up"


def test_engine_without_encoder():
    s = Server(Q4E_MOCK_VIT=0)
    code, r = s.chat([picture(64, 64, 33), text("x")])
    assert code == 200 and last_images()[0][4] == 555.0 and "started without its picture encoder" in s.log(), (r, last_images())


def test_config_without_engine():
    s = Server(vision={"engine": False})
    code, r = s.chat([picture(64, 64, 33), text("x")])
    assert code == 200 and last_images()[0][4] == 555.0 and "on the cards" not in s.log() and not events("picture"), (r, last_images())


def test_beside_a_long_reply():
    script = W / "script.txt"   # any prompt that opens a reply gets 450 tokens
    script.write_text("when 248045\nreply " + ",".join(str(2000 + i % 500) for i in range(450)) + "\n")
    s = Server(Q4E_MOCK_SCRIPT=script, Q4E_MOCK_TOKEN_MS=20, Q4E_MOCK_VIT_MS=50)
    got = {}
    t = threading.Thread(target=lambda: got.update(long=s.chat("LONG", max_tokens=600)))
    t.start()
    time.sleep(0.6)
    t0 = time.time()
    code, r = s.chat([picture(320, 320, 50), text("beside it")])
    took = time.time() - t0
    assert code == 200 and last_images()[0][4] == 50.0, r
    t.join(60)
    assert got["long"][0] == 200 and got["long"][1]["usage"]["completion_tokens"] >= 400, got
    assert took < 4, took
    return f"{took:.2f} s beside a reply of {got['long'][1]['usage']['completion_tokens']} tokens"


def test_engine_killed_at_a_picture():
    """the CPU reads the picture, and the engine is started again for the request"""
    s = Server(Q4E_MOCK_VIT_MS=3000)
    got = {}
    t = threading.Thread(target=lambda: got.update(r=s.chat([picture(64, 64, 33), text("x")])))
    t.start()
    time.sleep(1.2)
    mock = str(Path(A.mock).resolve())
    for p in children(s.p.pid):
        if Path(f"/proc/{p}/cmdline").read_text().startswith(mock):
            os.kill(p, signal.SIGKILL)
    t.join(60)
    assert got["r"][0] == 200 and last_images()[0][4] == 555.0 and "the engine ended" in s.log(), (got, s.log()[-1000:])


def test_shared_start():
    lead = {"role": "system", "content": "You are a careful assistant. " + " ".join(f"Rule {i}: keep to rule {i}." for i in range(200))}
    tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    s = Server(config={"auto_pin": True})

    def pin(content, before=(lead,), **kw):
        n = len(events("pin"))
        code, r = s.chat(content, before=before, **kw)
        assert code == 200, r
        v = events("pin")[n:]
        assert len(v) < 2, v
        return v[0]["n"] if v else 0

    a, b = pin("What is two and two?", tools=[tool]), pin("Tell me about the sea, please.", tools=[tool])
    assert a == b > 1024, (a, b)
    c = pin("What is two and two?")   # the same instructions without the tool: a shorter start of its own
    assert 1024 < c < a, (a, c)
    turn = (lead, {"role": "user", "content": "What is two and two?"}, {"role": "assistant", "content": "Four."})
    assert pin("And three?", before=turn, tools=[tool]) == a   # a later turn marks the same start
    assert pin("What is two and two?", before=()) == 0   # no instructions
    assert pin("Hello", before=({"role": "system", "content": "Be brief."},)) == 0   # short ones: read again sooner than kept
    s.close()
    s = Server()
    assert pin("What is two and two?", tools=[tool]) == 0   # without "auto_pin"
    return f"{a} tokens with the tool, {c} without"


def main():
    tests = [(k[5:], v) for k, v in globals().items() if k.startswith("test_") and callable(v) and (not A.only or k[5:] in A.only)]
    bad = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            note = fn()
            print(f"ok    {name} ({time.time() - t0:.1f} s) {note or ''}", flush=True)
        except Exception as ex:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {name}: {type(ex).__name__}: {str(ex)[:1200]}", flush=True)
        finally:
            if Server.now:
                Server.now.close()
    print(f"{len(tests) - bad} of {len(tests)} passed (logs in {W})")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
