#!/usr/bin/env python3
"""ds4_server.py --port N [--host H] [--alias A] --model V4-00001-of-N.gguf [-c CTX] --engine ds4 --tok ds4_tok   (22 Dec 2026)

An OpenAI-compatible HTTP server for DeepSeek V4 Flash and V4.1 Flash on engine-ds4 (from engine-m5n's m5n_server.py), also answering what a
llama-server client asks: /health (503 while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics, /v1/models and
/v1/chat/completions with and without "stream".

- The engine is `ds4 --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout: token ids only.
- The prompt is the GGUF's own Jinja chat template (it writes the BOS itself), rendered sandboxed. Tokens come from ds4_tok (llama.cpp's
  tokenizer, the vocabulary only, a process that stays up); text back from the GGUF's vocabulary (GPT-2 byte level).
- The reply: what comes before </think> streams as reasoning_content, the rest as content, a <DSML tool_calls> block (V4.1: <DSML calls>) as tool calls.
- Effort: reasoning_effort or chat_template_kwargs (reasoning_effort, enable_thinking, thinking): none / off -> no thinking, low .. high
  -> thinking, xhigh / max -> the template's maximum; none given: DS4_EFFORT (high).
- Drafts: DS4_MTP=mtp.gguf (the model's draft head) with DS4_SPEC=1 draft a window (V4.1: 2), DS4_LOOKUP=3 for drafts from the conversation itself; the
  engine checks them in windows of up to 4 tokens (the reply is the same without them, only slower); 0: none.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: DS4_TEMP (0.6) and DS4_TOP_P (0.95).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
"""
import argparse
import codecs
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import struct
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
ap.add_argument("--alias", default="", help="the model's name for clients (none given: deepseek-v4-flash or deepseek-v4.1-flash)")
ap.add_argument("--model", required=True)
ap.add_argument("-c", "--ctx", type=ctx_arg, default=65536, help="64k (default), 128k, .. or a count of positions")
ap.add_argument("--engine", required=True, help="engine-ds4's ds4")
ap.add_argument("--tok", required=True, help="ds4_tok (the tokenizer that stays up)")
ap.add_argument("--no-webui", action="store_true")
A, _unknown = ap.parse_known_args()

import jinja2  # noqa: E402
import jinja2.sandbox  # noqa: E402

EFFORT = {"none": "", "off": "", "false": "", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
          "maximum": "max", "true": "high", "on": "high"}
EFFORT_DEFAULT = os.environ.get("DS4_EFFORT", "high")
TEMP_DEFAULT = float(os.environ.get("DS4_TEMP", "0.6"))
LOOKUP = int(os.environ.get("DS4_LOOKUP", "3"))   # drafts a window from the conversation itself (0: none; 3: a window of 4)
TOP_P_DEFAULT = float(os.environ.get("DS4_TOP_P", "0.95"))
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600
# The engine (src/q4e_serve.cpp) refuses a GEN unless prompt + max_new + 8 fit the context: the server keeps the same
# 8 positions free, so a shortened answer is never refused, and a prompt with no room left gets a 400.
ENGINE_SPARE = 8


def gguf_tokenizer(path):
    """The tokenizer.* keys of a GGUF's header (a split model: its first file)."""
    sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    kv = {}
    with open(path, "rb") as f:
        def rd(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def val(t):
            if t == 8:
                return f.read(rd("Q")).decode("utf-8", "replace")
            if t == 9:
                a, n = rd("I"), rd("Q")
                if a in sz:
                    b = struct.calcsize("<" + sz[a])
                    return list(struct.unpack(f"<{n}{sz[a]}", f.read(b * n)))
                return [val(a) for _ in range(n)]
            return rd(sz[t])

        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        rd("I"), rd("Q")
        for _ in range(rd("Q")):
            k = f.read(rd("Q")).decode()
            v = val(rd("I"))
            if k.startswith("tokenizer."):
                kv[k] = v
    return kv


_kv = gguf_tokenizer(A.model)
TOKS = _kv["tokenizer.ggml.tokens"]
TYPES = _kv.get("tokenizer.ggml.token_type") or [1] * len(TOKS)
TEMPLATE = _kv["tokenizer.chat_template"]
EOS = _kv.get("tokenizer.ggml.eos_token_id", 1)
V41 = "\uff5c calls>" in TEMPLATE     # V4.1 writes its tool calls with other markers than V4
SPEC = int(os.environ.get("DS4_SPEC") or (2 if V41 else 1))       # drafts a window from the draft head, if DS4_MTP names its file (0: none)
A.alias = A.alias or ("deepseek-v4.1-flash" if V41 else "deepseek-v4-flash")
BOS_TEXT = TOKS[_kv.get("tokenizer.ggml.bos_token_id", 0)]
del _kv
T_THINK, T_THINK_END = TOKS.index("<think>"), TOKS.index("</think>")
SPECIAL = {i for i, t in enumerate(TYPES) if t in (3, 4)}   # control and user-defined tokens: their text as it stands
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in SPECIAL or any(ch not in BYTEDEC for ch in t) else bytes(BYTEDEC[ch] for ch in t)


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


def _text(c):
    """A message's content as the template takes it: one string."""
    if c is None or isinstance(c, str):
        return c or ""
    if not isinstance(c, list):
        return json.dumps(c, ensure_ascii=False)
    out = []
    for p in c:
        if not isinstance(p, dict):
            out.append(str(p))
        elif p.get("type") in ("image_url", "image", "input_image"):
            raise ValueError("this model takes no pictures")
        elif p.get("type") != "thinking":
            out.append(p.get("text") or "")
    return ("\n\n" if V41 else "\n").join(out)


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        x = {"role": "system" if role == "developer" else role, "content": _text(m.get("content"))}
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
    """'' (no thinking), 'low', 'high' or 'max'"""
    kw = body.get("chat_template_kwargs") or {}
    v = body.get("reasoning_effort")
    if v is None:
        v = kw.get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    for k in ("enable_thinking", "thinking"):
        if kw.get(k) is False:
            return ""
        if kw.get(k) is True and v is None:
            v = "high"
    return EFFORT.get(str(EFFORT_DEFAULT if v is None else v).lower(), "high")


def render(messages, tools, effort):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, thinking=bool(effort), reasoning_effort=effort or None,
                       bos_token=BOS_TEXT, eos_token=TOKS[EOS], add_generation_prompt=True)


# ------------------------------------------------------------------ the tokenizer (ds4_tok, kept up)
def _pdeath():
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: this server gone, the child goes
    except Exception:
        pass


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos):
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                # no PR_SET_PDEATHSIG here: it fires when the THREAD that started the child ends (a request's), and the next
                # request found the tokenizer killed under it (19 Dec). ds4_tok ends by itself when its stdin closes.
                self.p = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    raise RuntimeError("ds4_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0}\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
        if not ans or ans[0] != b"ok":
            raise RuntimeError("ds4_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return [int(x) for x in ans[1:]]


TOK = Tok()


# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx)]
        if LOOKUP > 0:   # 21 Dec: prompt-lookup drafts verified in windows of up to 4 tokens (the same tokens, faster on repeats)
            cmd += ["--lookup", str(LOOKUP)]
        if SPEC > 0 and os.environ.get("DS4_MTP"):   # 22 Dec: the model's draft head (tools/mtp_to_gguf.cpp)
            cmd += ["--spec", str(SPEC)]
        print("ds4_server: starting " + " ".join(cmd), file=sys.stderr, flush=True)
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
                print(f"ds4_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"ds4_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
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


def gen_line(ids, mx, body):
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
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
D = "\uff5cDSML\uff5c"
CALLS, CALLS_END = (f"<{D} calls>", f"</{D} calls>") if V41 else (f"<{D}tool_calls>", f"</{D}tool_calls>")
I_ = " " if V41 else ""
RE_INVOKE = re.compile(f'<{D}{I_}invoke name="(.*?)">(.*?)</{D}{I_}invoke>', re.S)   # a call cut off by the length limit is dropped
RE_PARAM = re.compile(f'<{D}{I_}parameter name="(.*?)" string="(true|false)">(.*?)</{D}{I_}parameter>', re.S)


def parse_calls(text):
    out = []
    for name, inner in RE_INVOKE.findall(text):
        args = {}
        for k, is_str, v in RE_PARAM.findall(inner):
            if is_str == "false":
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            args[k] = v
        out.append(("tool", {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}))
    return out


class Parts:
    """The reply's tokens as ("r", reasoning), ("c", content), ("tool", call). The text before a tool block's marker is held back while
    it could still be the marker's start (with the blank lines the template puts before it)."""

    def __init__(self, thinking):
        self.mode = "r" if thinking else "c"
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.buf = ""
        self.started = False

    def _content(self, out, final=False):
        i = self.buf.find(CALLS)
        if i >= 0:
            head, self.buf, self.mode = self.buf[:i].rstrip("\n"), self.buf[i + len(CALLS):], "t"
        elif final:
            head, self.buf = self.buf, ""
        else:
            keep = 0
            for k in range(min(len(CALLS) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(CALLS[:k]):
                    keep = k
                    break
            end = len(self.buf) - keep
            while end > 0 and self.buf[end - 1] == "\n":
                end -= 1
            head, self.buf = self.buf[:end], self.buf[end:]
        if not self.started:   # the answer's first characters after </think>: no leading blank lines
            head = head.lstrip("\n")
        if head:
            self.started = True
            out.append(("c", head))
        if self.mode == "t":
            self._calls(out, final)

    def _calls(self, out, final=False):
        i = self.buf.find(CALLS_END)
        if i >= 0 or final:
            out += parse_calls(self.buf if i < 0 else self.buf[:i])
            self.buf, self.mode = "" if i < 0 else self.buf[i + len(CALLS_END):], "c"
            if self.buf:
                self._content(out, final)

    def _text(self, t, out, final=False):
        if self.mode == "r":
            if t:
                out.append(("r", t))
            return
        self.buf += t
        (self._content if self.mode == "c" else self._calls)(out, final)

    def feed(self, tok):
        out = []
        if tok == EOS:
            return out
        if tok in (T_THINK, T_THINK_END):
            self._text(self.dec.decode(b"", final=True), out)
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
            if self.mode == "r" and tok == T_THINK_END:
                self.mode = "c"
            elif self.mode == "c" and tok == T_THINK and not self.started:
                self.mode = "r"
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._text(self.dec.decode(b"", final=True), out, True)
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
                                    "build_info": "ds4", "modalities": {"vision": False, "audio": False}})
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
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "ds4",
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
                return self._send(200, {"tokens": TOK.ids(body.get("content") or "", bool(body.get("add_special")))})
            if path == "/apply-template":
                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body))})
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
            ids = TOK.ids(render(body.get("messages") or [], tools, effort), False)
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
            ENGINE.send(gen_line(ids, mx, body))
            pp = Parts(bool(effort))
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
            print(f"ds4_server: request: prompt {len(ids)} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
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
            print("ds4_server: the client left", file=sys.stderr, flush=True)
            if acquired and done is None:   # the engine's reply to the STOP, so the next request starts clean
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
        except Exception as ex:
            print(f"ds4_server: failed: {ex}", file=sys.stderr, flush=True)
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


def _stop(*_):
    try:
        if ENGINE:
            ENGINE.p.terminate()
        if TOK.p:
            TOK.p.terminate()
    finally:
        os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ENGINE = Engine()
    threading.Thread(target=lambda: TOK.ids("", False), daemon=True).start()   # the tokenizer up before the first request
    srv = ThreadingHTTPServer((A.host, A.port), H)
    srv.daemon_threads = True
    print(f"ds4_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}", file=sys.stderr, flush=True)
    srv.serve_forever()
