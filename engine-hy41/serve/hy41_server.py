#!/usr/bin/env python3
"""hy41_server.py --port N [--host H] [--alias A] --model WEIGHTS_DIR [-c CTX] --engine hy41   (24 Dec 2026)

An OpenAI-compatible HTTP server for Tencent's Hy4.1 flash on engine-hy41 (from engine-ds4's ds4_server.py), also answering what a
llama-server client asks: /health (503 while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics, /v1/models and
/v1/chat/completions with and without "stream".

- WEIGHTS_DIR is the official INT4 folder (tencent/Hy4.1-flash-INT4): its tokenizer.json and chat_template.jinja are used as they are.
  HY41_ENGRAM names the GGUF file with the Engram table; without it the one .gguf file in that folder is taken.
- The engine is `hy41 --serve --native WEIGHTS_DIR --max-context CTX`, q4e's line protocol on its stdin / stdout: token ids only.
- The reply: what comes before </think> streams as reasoning_content, the rest as content, a <tool_calls> block as tool calls.
- Effort: the model knows two, no_think and high. reasoning_effort or chat_template_kwargs (reasoning_effort, enable_thinking, thinking):
  none / off / no_think -> no thinking, anything else -> thinking; none given: HY41_EFFORT (high).
- Drafts: HY41_SPEC (up to 7) drafts a window from the model's own drafter (DFly 2.1, in the weights folder), HY41_LOOKUP (up to 7) from the
  conversation itself; the engine checks them (the reply is the same without them, only slower); 0: none.
- Pictures (image_url parts with data: URLs; needs numpy and pillow): scaled as the model's own processor does it, encoded by the engine on the cards, up to
  2,048 x 2,048 pixels or --image-max-tokens rows each. The last ones are kept, so a conversation's next turn sends them without a second encode.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: HY41_TEMP (0.9) and HY41_TOP_P (1.0), the
  model card's values.
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
"""
import argparse
import base64
import codecs
import ctypes
import hashlib
import io
import json
import os
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def ctx_arg(s):
    """-c: a count of positions, or 64k / 128k / 256k (k = 1024)"""
    t = s.strip().lower()
    n = int(t[:-1]) * 1024 if t.endswith("k") else int(t[:-1]) * 1048576 if t.endswith("m") else int(t)
    if not 1024 <= n <= 1048576:
        raise argparse.ArgumentTypeError(f"-c {s}: from 1024 to 1M positions")
    return n


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="hy4.1-flash", help="the model's name for clients (default: hy4.1-flash)")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=ctx_arg, default=65536, help="64k (default), 128k, .. or a count of positions")
ap.add_argument("--engine", required=True, help="engine-hy41's hy41")
ap.add_argument("--no-webui", action="store_true")
ap.add_argument("--image-max-tokens", type=int, default=4160, help="a picture's most rows (a larger one is scaled down); 4160 is the model's own limit")
A, _unknown = ap.parse_known_args()

import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402
import tokenizers  # noqa: E402

NO_THINK = {"none", "off", "false", "no_think", "no-think", "0"}
EFFORT_DEFAULT = os.environ.get("HY41_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("HY41_TEMP", "0.9"))
TOP_P_DEFAULT = float(os.environ.get("HY41_TOP_P", "1.0"))
LOOKUP = int(os.environ.get("HY41_LOOKUP", "7"))   # drafts a window from the conversation itself (0: none)
SPEC = int(os.environ.get("HY41_SPEC", "7"))       # drafts a window from the model's drafter (0: none)
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400.
ENGINE_SPARE = 8


with open(os.path.join(A.model, "chat_template.jinja"), encoding="utf-8") as _f:
    TEMPLATE = _f.read()
TK = tokenizers.Tokenizer.from_file(os.path.join(A.model, "tokenizer.json"))
_added = TK.get_added_tokens_decoder()
_named = {t.content.split(":")[0].rstrip(">").rstrip("\uff5c"): i for i, t in _added.items()}   # "<think" for <think:opensource>
EOS = _named["<\uff5chy_end"]
T_THINK, T_THINK_END = _named["<think"], _named["</think"]
T_PIC = _named["<\uff5chy_image\u2581pad"]   # a picture's place: the template writes one, the prompt holds as many as it has rows
T_CALLS, T_CALLS_END, T_CALL, T_CALL_END = _named["<tool_calls"], _named["</tool_calls"], _named["<tool_call"], _named["</tool_call"]
T_KEY, T_KEY_END, T_VAL, T_VAL_END = _named["<arg_key"], _named["</arg_key"], _named["<arg_value"], _named["</arg_value"]
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    if i in _added:
        return _added[i].content.encode()
    t = TK.id_to_token(i) or ""
    return t.encode() if any(ch not in BYTEDEC for ch in t) else bytes(BYTEDEC[ch] for ch in t)


def ids_of(text):
    return TK.encode(text, add_special_tokens=False).ids   # (the template writes the special tokens itself)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_env.filters["tojson"] = _tojson
_env.filters["from_json"] = json.loads
_env.globals["raise_exception"] = _raise
TMPL = _env.from_string(TEMPLATE)


PICTURE = ("image_url", "image", "input_image")


def picture_bytes(p):
    """the bytes of an image part"""
    v = p.get("image_url", p.get("image", p.get("url")))
    v = v.get("url") if isinstance(v, dict) else v
    if not isinstance(v, str) or not v.startswith("data:") or ";base64," not in v[:200]:
        raise ValueError("pictures are taken as base64 data: URLs only")
    try:
        return base64.b64decode(v.split(",", 1)[1])
    except ValueError as ex:
        raise ValueError(f"a picture's data: URL is not base64: {ex}")


def _text(c, pics=None):
    """A message's content as the template takes it: one string, or with pictures a list of parts (their bytes go to pics)."""
    if c is None or isinstance(c, str):
        return c or ""
    if not isinstance(c, list):
        return json.dumps(c, ensure_ascii=False)
    out, n = [], 0
    for p in c:
        if not isinstance(p, dict):
            out.append(str(p))
        elif p.get("type") in PICTURE:
            if pics is None:
                raise ValueError("pictures are taken in user messages only")
            pics.append(picture_bytes(p))
            out.append({"type": "image"})
            n += 1
        elif p.get("type") != "thinking":
            out.append(p.get("text") or "")
    return [p if isinstance(p, dict) else {"type": "text", "text": p} for p in out] if n else "\n".join(out)


def clean_messages(messages, pics=None):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        x = {"role": "system" if role == "developer" else role, "content": _text(m.get("content"), pics if role == "user" else None)}
        if role == "assistant":
            x["reasoning_content"] = m.get("reasoning_content") or m.get("reasoning") or ""
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = (tc or {}).get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"arguments": args}
                calls.append({"id": (tc or {}).get("id") or "", "type": "function", "function": {"name": fn.get("name") or "", "arguments": args if isinstance(args, dict) else {"arguments": args}}})
            if calls:
                x["tool_calls"] = calls
        if role == "tool":
            x["tool_call_id"] = m.get("tool_call_id") or ""   # (the template puts the results in the calls' order)
        out.append(x)
    if not out:
        raise ValueError("no messages")
    return out


def effort_of(body):
    """'no_think' or 'high', the two the model knows"""
    kw = body.get("chat_template_kwargs") or {}
    v = body.get("reasoning_effort")
    if v is None:
        v = kw.get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    for k in ("enable_thinking", "thinking"):
        if kw.get(k) is False:
            return "no_think"
        if kw.get(k) is True and v is None:
            v = "high"
    return "no_think" if str(EFFORT_DEFAULT if v is None else v).lower() in NO_THINK else "high"


def functions(tools):
    return [t.get("function", t) for t in tools or [] if isinstance(t, dict) and t.get("type", "function") == "function"]


def render(messages, tools, effort, pics=None):
    tl = [{"type": "function", "function": {"name": f.get("name"), "description": f.get("description") or "",
                                            "parameters": f.get("parameters") or {}}} for f in functions(tools)]
    return TMPL.render(messages=clean_messages(messages, pics), tools=tl or None, reasoning_effort=effort, add_generation_prompt=True)


def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()


class Engine:
    def __init__(self):
        if not os.environ.get("HY41_ENGRAM"):
            g = [f for f in sorted(os.listdir(A.model)) if f.endswith(".gguf")]
            if len(g) != 1:
                sys.exit(f"hy41_server: HY41_ENGRAM names no Engram table, and {A.model} holds {len(g)} .gguf files, not one")
            os.environ["HY41_ENGRAM"] = os.path.join(A.model, g[0])
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx), "--vision"]
        if LOOKUP > 0:
            cmd += ["--lookup", str(LOOKUP)]
        if SPEC > 0:
            cmd += ["--spec", str(SPEC)]
        print("hy41_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=_pdeath)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                STATE["ready"] = True
                print(f"hy41_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        if STATE.get("stopping"):
            return   # _stop ends the server
        print(f"hy41_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        os._exit(1)

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


# ------------------------------------------------------------------ pictures: the pixels here, the encoder in the engine (its VIS command)
class Pictures:
    KEEP = 24   # pictures kept for a conversation's next turns

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="hy41-pic-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.c = {}   # sha -> [rows, pixels file, rows file]; insertion order = age
        self.mu = threading.Lock()

    def _pixels(self, data, name):
        try:
            import numpy as np
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("pictures need numpy and pillow (pip install numpy pillow)")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as ex:
            raise ValueError(f"cannot read a picture: {ex}")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:   # what shines through is white
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > 200 * min(w, h):
            raise ValueError("a picture's sides differ more than 200 times")
        # the model's own processor: sides of whole 32s, 64 x 64 to 2048 x 2048 pixels in all, bicubic
        most = min(2048 * 2048, max(4096, 1024 * A.image_max_tokens))
        while True:
            H, W = max(32, round(h / 32) * 32), max(32, round(w / 32) * 32)
            if H * W > most:
                b = (h * w / most) ** 0.5
                H, W = max(32, int(h / b / 32) * 32), max(32, int(w / b / 32) * 32)
            elif H * W < 4096:
                b = (4096 / (h * w)) ** 0.5
                H, W = -int(-h * b // 32) * 32, -int(-w * b // 32) * 32
            H = max(H, 64)   # (each card takes a row of the grid)
            if (H // 32) * (W // 32 + 1) <= max(A.image_max_tokens, 64) or most <= 4096:
                break
            most = int(most * 0.95)
        x = np.asarray(im.resize((W, H), Image.BICUBIC), np.float32) / 127.5 - 1
        with open(name, "wb") as f:
            f.write(struct.pack("<4i", 0x31505653, W // 16, H // 16, 16))
            x.tofile(f)
        return (H // 32) * (W // 32 + 1)

    def prepare(self, data):
        """the picture's key and how many rows it has"""
        sha = hashlib.sha256(data).hexdigest()
        with self.mu:
            if sha in self.c:
                self.c[sha] = self.c.pop(sha)
            else:
                pix = os.path.join(self.dir, sha + ".svp")
                self.c[sha] = [self._pixels(data, pix), pix, None]
            return sha, self.c[sha][0]

    def rows(self, keys, datas):
        """the file for GENI, the pictures' rows in prompt order; the caller holds LOCK (the engine is free)"""
        out = os.path.join(self.dir, "prompt.sve")
        with open(out, "wb") as f:
            for sha, data in zip(keys, datas):
                self.prepare(data)   # (it may have been dropped while this request waited)
                p = self.c[sha]
                if not p[2]:
                    r = os.path.join(self.dir, sha + ".sve")
                    ENGINE.send(f"VIS {p[1]}\t{r}")
                    a = ENGINE.line(120) or "ERR no answer"
                    if not a.startswith("VIS "):
                        raise RuntimeError("engine: " + a)
                    print(f"hy41_server: a picture, {p[0]} rows in {a.split()[2]} ms", file=sys.stderr, flush=True)
                    os.unlink(p[1])
                    p[1], p[2] = None, r
                with open(p[2], "rb") as g:
                    f.write(g.read())
        with self.mu:
            for sha in [k for k in self.c if k not in keys][:max(0, len(self.c) - self.KEEP)]:
                for n in self.c.pop(sha)[1:]:
                    if n and os.path.exists(n):
                        os.unlink(n)
        return out

    def end(self):
        for n in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, n))
        os.rmdir(self.dir)


PICS = None


def prompt_ids(text, pics):
    """The prompt's token ids; a picture's place becomes as many as it has rows. Also the pictures' keys."""
    ids = ids_of(text)
    if ids.count(T_PIC) != len(pics):
        raise ValueError("the text holds the model's own mark for a picture")
    if not pics:
        return ids, []
    out, keys, at = [], [], iter(pics)
    for i in ids:
        if i == T_PIC:
            sha, n = PICS.prepare(next(at))
            keys.append(sha)
            out += [i] * n
        else:
            out.append(i)
    return out, keys


def gen_line(ids, mx, body, rows=None, keys=()):
    kv = []

    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    if rows:
        kv.append("img_keys=" + ",".join(k[:16] for k in keys))
        return f"GENI {mx} {' '.join(kv)} {rows} {','.join(map(str, ids))}"
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
class Parts:
    """The reply's tokens as ("r", reasoning), ("c", content), ("tool", call). The markers are tokens of their own, so nothing has to be
    held back but the blank lines before a tool block."""

    def __init__(self, thinking, tools):
        self.mode = "r" if thinking else "c"
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.held = ""
        self.started = False
        self.types = {f.get("name"): (f.get("parameters") or {}).get("properties") or {} for f in functions(tools)}
        self.call = None    # [name, {key: value}, key, text]: the call being written

    def _text(self, t, out):
        if not t:
            return
        if self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            t = self.held + t
            if not self.started:   # the answer's first characters: no leading blank lines
                t = t.lstrip("\n")
            body = t.rstrip("\n")
            self.held = t[len(body):]
            if body:
                self.started = True
                out.append(("c", body))
        elif self.call:
            self.call[3] += t

    def _flush(self, out):
        self._text(self.dec.decode(b"", final=True), out)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")

    def _value(self, name, key, text):
        want = (self.types.get(name) or {}).get(key)
        ty = want.get("type") if isinstance(want, dict) else None
        if ty == "string" or (isinstance(ty, list) and "string" in ty):
            return text
        try:
            return json.loads(text)
        except ValueError:
            return text

    def _marker(self, tok, out):
        c = self.call
        if tok == T_CALL:
            self.call = ["", {}, None, ""]
        elif c is None:
            return
        elif tok == T_KEY:
            if not c[0]:
                c[0] = c[3].strip()
            c[3] = ""
        elif tok == T_KEY_END:
            c[2], c[3] = c[3].strip(), ""
        elif tok == T_VAL:
            c[3] = ""
        elif tok == T_VAL_END:
            if c[2] is not None:
                c[1][c[2]] = self._value(c[0], c[2], c[3])
            c[2], c[3] = None, ""
        elif tok == T_CALL_END:
            name = c[0] or c[3].strip()
            if name:
                out.append(("tool", {"name": name, "arguments": json.dumps(c[1], ensure_ascii=False)}))
            self.call = None

    def feed(self, tok):
        out = []
        if tok == EOS:
            return out
        if tok in (T_THINK, T_THINK_END):
            self._flush(out)
            if self.mode == "r" and tok == T_THINK_END:
                self.mode = "c"
            elif self.mode == "c" and tok == T_THINK and not self.started:
                self.mode = "r"
        elif tok in (T_CALLS, T_CALLS_END, T_CALL, T_CALL_END, T_KEY, T_KEY_END, T_VAL, T_VAL_END) and (self.mode == "t" or tok in (T_CALLS, T_CALL)):
            self._flush(out)
            if self.mode != "t":
                self.mode, self.held = "t", ""
            if tok == T_CALLS_END:
                self.mode, self.call = "c", None
            else:
                self._marker(tok, out)
        else:
            self._text(self.dec.decode(token_bytes(tok)), out)
        return out

    def finish(self):
        out = []
        self._text(self.dec.decode(b"", final=True), out)
        return out


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except ConnectionError:
            self.close_connection = True

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            if not STATE["ready"]:
                return self._send(503, {"status": "loading", "loaded": False, "error": {"message": "Loading model", "code": 503}})
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": TEMP_DEFAULT}},
                                    "total_slots": 1, "model_path": A.model, "model_alias": A.alias, "chat_template": TEMPLATE,
                                    "build_info": "hy41", "modalities": {"vision": True, "audio": False}})
        if path == "/slots":
            st = STATE
            reading = st["busy"] and not st["n_decoded"]
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],
                                     "n_prompt_tokens": st["n_cache"] + st["n_done"] if reading else st["n_total"],
                                     "n_prompt_tokens_processed": st["n_done"], "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics":
            m = [("requests_processing", "gauge", 1 if STATE["busy"] else 0),
                 ("prompt_tokens_total", "counter", TOTALS["prompt_tokens"]),
                 ("prompt_seconds_total", "counter", round(TOTALS["prompt_seconds"], 6)),
                 ("prompt_tokens_cached_total", "counter", TOTALS["cached_tokens"]),
                 ("tokens_predicted_total", "counter", TOTALS["predicted"]),
                 ("tokens_predicted_seconds_total", "counter", round(TOTALS["predicted_seconds"], 6))]
            return self._send(200, "".join(f"# TYPE llamacpp:{k} {t}\nllamacpp:{k} {v}\n" for k, t, v in m), "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "hy41",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self._body()
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        try:
            if path == "/tokenize":
                return self._send(200, {"tokens": ids_of(body.get("content") or "")})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body), [])})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        return self._send(404, {"error": "not found"})

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            effort = effort_of(body)
            pics = []
            ids, keys = prompt_ids(render(body.get("messages") or [], tools, effort, pics), pics)
        except jinja2.exceptions.TemplateError as ex:
            return self._send(400, {"error": {"message": f"chat template: {ex}"}})
        except ValueError as ex:
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            return self._send(500, {"error": {"message": str(ex)}})
        t_tok = time.time() - t0
        room = A.ctx - len(ids) - 1 - ENGINE_SPARE
        if room < 1:
            return self._send(400, {"error": {"message": f"prompt of {len(ids)} tokens exceeds the context of {A.ctx}",
                                              "type": "exceed_context_size_error"}})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
        except (TypeError, ValueError):
            return self._send(400, {"error": {"message": "invalid max_tokens"}})
        mx = max(1, min(mx or A.ctx, room))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        stream = ChatStream(self, cid, created) if body.get("stream") else None

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        done = None
        try:
            if stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            limit = time.monotonic() + QUEUE_SECONDS
            while not acquired:
                if time.monotonic() > limit:
                    raise TimeoutError("timed out waiting for the engine")
                service()
                acquired = LOCK.acquire(timeout=1)
            STATE.update(busy=True, n_total=len(ids), n_cache=0, n_done=0, n_decoded=0, t_start=time.time())
            STATE["requests"] += 1
            ENGINE.send(gen_line(ids, mx, body, PICS.rows(keys, pics) if keys else None, keys))
            pp = Parts(effort != "no_think", tools)
            think, content, calls = [], [], []
            out = []
            stopped = False
            while done is None:
                line = ENGINE.line(1.0)
                if line is None:
                    try:
                        service()
                    except ClientDisconnected:
                        if not stopped:
                            ENGINE.send("STOP")
                            stopped = True
                        if not stream:
                            raise
                    continue
                if line.startswith("T "):
                    tok = int(line[2:])
                    out.append(tok)
                    STATE["n_decoded"] = len(out)
                    for kind, val in pp.feed(tok):
                        if stream and not stopped:
                            try:
                                stream.part(kind, val)
                            except ClientDisconnected:
                                ENGINE.send("STOP")
                                stopped = True
                        if kind == "tool":
                            calls.append(val)
                        else:
                            (think if kind == "r" else content).append(val)
                elif line.startswith("RESUME "):
                    STATE["n_cache"] = int(line.split()[1])
                elif line.startswith("PP "):
                    p = line.split()
                    STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                    if stream and not stopped:
                        try:
                            stream.keepalive()
                        except ClientDisconnected:
                            ENGINE.send("STOP")
                            stopped = True
                    elif not stopped and self._gone(False):
                        ENGINE.send("STOP")
                        stopped = True
                elif line.startswith("DONE "):
                    done = line.split()
                elif line.startswith("ERR "):
                    raise RuntimeError("engine: " + line[4:])
            for kind, val in pp.finish():
                if stream and not stopped:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            if stopped:
                raise ClientDisconnected
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin, reused = int(done[1]), float(done[3]), float(done[4]), done[5], int(done[8])
            finish = "length" if fin == "length" else "tool_calls" if calls else "stop"
            read = len(ids) - reused
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": int(done[7]), "draft_n_accepted": int(done[6])}
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            TOTALS["prompt_tokens"] += read
            TOTALS["prompt_seconds"] += prompt_ms / 1000
            TOTALS["cached_tokens"] += reused
            TOTALS["predicted"] += n
            TOTALS["predicted_seconds"] += decode_ms / 1000
            print(f"hy41_server: request: prompt {len(ids)} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("hy41_server: the client left", file=sys.stderr, flush=True)
            if acquired and done is None:   # the engine's reply to the STOP, so the next request starts clean
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
        except Exception as ex:
            print(f"hy41_server: failed: {ex}", file=sys.stderr, flush=True)
            if stream:
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                STATE.update(busy=False)
                LOCK.release()


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):   # a client that hangs up is no error (curl -f does it at every "loading")
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def _stop(*_):
    STATE["stopping"] = True
    try:
        if ENGINE:   # gone only when the cards and 77 GB of page-locked RAM are free: whoever stopped us may start the next model at once
            ENGINE.p.terminate()
            ENGINE.p.wait(65)
        if PICS:
            PICS.end()
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    PICS = Pictures()
    ENGINE = Engine()
    srv = Server((A.host, A.port), H)
    srv.daemon_threads = True
    print(f"hy41_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}", file=sys.stderr, flush=True)
    srv.serve_forever()
