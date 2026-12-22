#!/usr/bin/env python3
"""ink2_server.py --port N [--host H] [--alias A] --sock S --ctx C --model M.gguf --tokenizer llama-tokenize --gguf-py DIR
                 [--tok ink2_tok] [--mmproj MMPROJ.gguf --vis ink2_vis]

An OpenAI-compatible HTTP server in front of the engine (ink2_v1 --serve S), also answering the endpoints a llama-server
client expects: /health, /props, /slots, /tokenize, /apply-template, /metrics, /v1/models and /v1/chat/completions with and
without "stream". The prompt is Inkling 2's chat template as text (tools go in as the template's tool_declare and the model's
<|content_invoke_tool_json|> calls come back as tool_calls), tokens come from llama.cpp's llama-tokenize (vocabulary only), text
back from the GGUF vocabulary (GPT-2 byte level). Pictures with --mmproj and --vis: an image_url part (a data: URL, an http(s)
URL or a local path) goes through ink2_vis, llama.cpp's mtmd projector. Use --vision-device to select CPU or one NVIDIA GPU.
The projector's embedding rows replace the template's picture placeholder. Greedy by default. Set
INK2_SAMPLING=1 to enable per-request sampling. Drafts: DSpark (MTP) 3 + prompt lookup 15 unless a request says
"mtp" / "lookup". The reply's <|content_thinking|> part streams as reasoning_content, its <|content_text|> part as content.
reasoning_effort (none / minimal / low / medium / high / xhigh) or chat_template_kwargs.reasoning_effort sets the template's
"Thinking effort level"; a request with none gets INK2_EFFORT (low = 0.2 since 23 Nov, was 0.9: on our sets low gave the best
code in the fewest tokens, medium more tokens, worse code and empty answers), and effort none without tools answers without
reasoning (the prompt ends with the answer's start). A tool call written as {"name":"X"args":{..}} (the comma before "args"
left out, the model's own pick on some prompts) is read as the call. One generation at a time; the other endpoints answer meanwhile. A client that leaves stops the
generation, also in a part that streams nothing (a tool call). SIGTERM stops the engine too when INK2_ENGINE_PID is set
(run.sh does). Streaming sends SSE comments during idle waits. INK2_STREAM_TOOL_ARGUMENTS=1 also streams arguments for
recognized function calls in the standard Inkling envelope. A reasoning that falls into repeating itself word for word is cut after its first copy
and the model writes its answer; an answer or a tool call that does so for over 16,000 characters (INK2_LOOP_TEXT) ends the
reply (Loop, reply()). While a request runs, the log gets a line every minute (INK2_LOG_EVERY).
With --tok the tokenizer is build/ink2_tok, started once and kept (llama-tokenize takes 0.9 s to start for every request),
and a conversation's next request tokenizes only its new pieces (Tokens). The token offsets where the prompt's messages
start go to the engine with every request: it keeps checkpoints there, so a request that parts from the conversation in
the middle (a chat client moving a note from the last message to the new one, a shortened history) reads only from the
latest checkpoint before that place. A conversation that ends in the same tool call with the same result 3 times
(INK2_LOOP_TURNS) gets a system message that says so before the model's turn, and the same call written anyway is dropped
(turn_loop(), chat()). A reasoning whose copies differ only in numbers is cut too (INK2_LOOP_MASK), an answer or a call that
repeats a paragraph after 3 copies (INK2_LOOP_PAR), and the loop across turns also sees cycles of 2-3 steps and results that
differ only in numbers (turn_loop2). A looping tool call is cut and the model writes on after a system message
(INK2_LOOP_CALL); a reply that ends in a loop with nothing to show says so to the user. While a prompt is read, /slots says how
far (llama-server's n_prompt_tokens_cache / _processed and n_prompt_tokens_total, the read so far estimated).
Loops at tool calls, each with its own switch (loop_of(), collapse(), reply()): the loop's step is sampled at the model's own
settings (T 1.0, top-p 1, top-k 0, min-p 0) with a fixed seed instead of greedily (INK2_LOOP_RESAMPLE); repeated steps in the
prompt are collapsed into one line each run (INK2_LOOP_COLLAPSE); a loop is also seen as the same call with the same result
(numbers, hex, times and uuids masked) counted over the turn with other calls between, and as cycles of up to 5 steps
(INK2_LOOP_SIG, INK2_LOOP_CYCLE_MAX); one reasoning budget a step and no new reasoning after a forced close (INK2_THINK_ONCE); the
looping call cannot be written again (INK2_LOOP_BAN: back to its first token, banned there through the engine's "ban"); a user
message after the system one when the loop goes on (INK2_LOOP_USER); a step without tools after 6 copies (INK2_LOOP_LAST); calls
in other forms read too (INK2_LENIENT); tool errors as <|content_tool_error|> with INK2_TOOL_ERROR=1 (off by default). A tool
result's name is the nearest call's with its id. An engine without "ban" is seen at once and the looping call is dropped.
GET /watch, for a monitor on the same machine: what the last requests got and everything the engine wrote for them, token by
token, as it comes (Watch). It answers only 127.0.0.1 / ::1 and no request a proxy forwarded; anyone else gets the 404."""
import argparse
import array
import base64
import codecs
import collections
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import select
import signal
import socket
import subprocess
import tempfile
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--alias", default="inkling2-mini")
ap.add_argument("--sock", required=True)
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", required=True, help="llama.cpp's llama-tokenize")
ap.add_argument("--gguf-py", required=True, help="llama.cpp's gguf-py folder (knows NVFP4)")
ap.add_argument("--mmproj", default="", help="the vision projector GGUF; none = text only")
ap.add_argument("--tok", default="", help="ink2_tok (the tokenizer that stays up); none = llama-tokenize once a request")
ap.add_argument("--vis", default="", help="ink2_vis (build/ink2_vis, the image encoder)")
ap.add_argument("--vision-device", default=os.environ.get("INK2_VISION_DEVICE", "cpu"),
                help="cpu (default) or the CUDA GPU UUID for the image encoder")
ap.add_argument("--vision-residency", default=os.environ.get("INK2_VISION_RESIDENCY", "auto"),
                choices=("auto", "resident", "on-demand"), help="projector lifecycle (auto: resident on GPU)")
A, _ = ap.parse_known_args()
if A.vision_residency not in ("auto", "resident", "on-demand"):
    ap.error("INK2_VISION_RESIDENCY must be auto, resident or on-demand")
VISION_RESIDENT = A.vision_residency == "resident" or (A.vision_residency == "auto" and A.vision_device != "cpu")
if A.vision_device != "cpu" and not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", A.vision_device):
    ap.error("--vision-device must be cpu or a full NVIDIA GPU UUID")
if bool(A.mmproj) != bool(A.vis):
    ap.error("--mmproj and --vis must be supplied together")
if (A.vision_device != "cpu" or A.vision_residency == "resident") and not A.vis:
    ap.error("the requested vision configuration requires --mmproj and --vis")
TOKENIZE = A.tokenizer
sys.path.insert(0, A.gguf_py)
import gguf  # noqa: E402

EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
ROLE = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>",
        "developer": "<|message_system|>"}
EOS = 200006
MTP = int(os.environ.get("INK2_OA_MTP", "3"))
LOOKUP = int(os.environ.get("INK2_OA_LOOKUP", "15"))
EFFORT_DEFAULT = os.environ.get("INK2_EFFORT", "0.2")   # p37: the effort of a request that names none (was 0.9)

r = gguf.GGUFReader(A.model)
f = r.fields["tokenizer.ggml.tokens"]
TOKS = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
tf = r.fields.get("tokenizer.chat_template")
TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8") if tf else ""
del r
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}
SPECIAL = {i: t for i, t in enumerate(TOKS) if t.startswith("<|") and t.endswith("|>")}
T_THINK = next(i for i, t in SPECIAL.items() if t == "<|content_thinking|>")
T_TEXT = next(i for i, t in SPECIAL.items() if t == "<|content_text|>")
T_MODEL = next(i for i, t in SPECIAL.items() if t == "<|message_model|>")
T_TOOL = next(i for i, t in SPECIAL.items() if t == "<|content_invoke_tool_json|>")
T_END = next(i for i, t in SPECIAL.items() if t == "<|end_message|>")
T_IMGPH = next(i for i, t in SPECIAL.items() if t == "<|unused_200054|>")
T_ERR = next((i for i, t in SPECIAL.items() if t == "<|content_tool_error|>"), None)

LOCK = threading.Lock()
STATE = {"busy": False, "n_prompt": 0, "n_decoded": 0, "n_ctx": A.ctx, "t_start": 0.0, "requests": 0, "tokens_out": 0, "part": "",
         "t_note": 0.0}
# /metrics' counters since the start, summed from every finished request's timings (llama-server's names): prompt tokens read
# (not the ones from the conversation cache: checkpoints, parked conversations), their seconds, the cached ones, the written
# tokens' seconds, drafted and accepted draft tokens. STATE's tokens_out is llamacpp:tokens_predicted_total
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted_seconds": 0.0, "drafted": 0, "accepted": 0,
          "turn_loops": 0, "loop_drops": 0}
TOTALS_MUTEX = threading.Lock()
METRICS = [   # name, type, help, value
    ("requests_processing", "gauge", "Number of requests processing.", lambda: 1 if STATE["busy"] else 0),
    ("prompt_tokens_total", "counter", "Number of prompt tokens processed.", lambda: TOTALS["prompt_tokens"]),
    ("prompt_seconds_total", "counter", "Prompt process time.", lambda: round(TOTALS["prompt_seconds"], 6)),
    ("prompt_tokens_cached_total", "counter", "Number of prompt tokens taken from the conversation cache.",
     lambda: TOTALS["cached_tokens"]),
    ("tokens_predicted_total", "counter", "Number of generation tokens processed.", lambda: STATE["tokens_out"]),
    ("tokens_predicted_seconds_total", "counter", "Predict process time.", lambda: round(TOTALS["predicted_seconds"], 6)),
    ("n_drafted_total", "counter", "Number of draft tokens.", lambda: TOTALS["drafted"]),
    ("n_drafted_accepted_total", "counter", "Number of accepted draft tokens.", lambda: TOTALS["accepted"]),
    ("loop_turns_total", "counter", "Requests that ended in the same tool call with the same result INK2_LOOP_TURNS times.",
     lambda: TOTALS["turn_loops"]),
    ("loop_calls_dropped_total", "counter", "Looping tool calls the model wrote again after the note, dropped.",
     lambda: TOTALS["loop_drops"]),
]
LOG_EVERY = float(os.environ.get("INK2_LOG_EVERY", "60"))
# GET /watch (a monitor on this machine; see do_GET for who gets it): the last WATCH_KEEP requests, each with what it got (the
# messages after the last answer, WATCH_MSG characters a message, WATCH_IN in all, the system message's length only) and all the
# engine wrote for it as it comes, token by token: special tokens by their names, what the server put between two engine passes
# (a note, a closed reasoning) and how many tokens it cut there. ?id=N&od=C: request N's text from character C on (the later
# requests whole); &rep=R: at most R characters of each. Nothing else changes: the record is kept beside the request, every step
# of it in a try (Watch).
WATCH_KEEP, WATCH_OUT, WATCH_MSG, WATCH_IN = 4, 262144, 8000, 24000
KEEPALIVE_SECONDS = 15
POLL_SECONDS = 1
QUEUE_SECONDS = 3600
ENGINE_SECONDS = 7200
STREAM_TOOL_ARGUMENTS = os.environ.get("INK2_STREAM_TOOL_ARGUMENTS") == "1"


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in SPECIAL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


def _tojson(x, sort_keys=False, separators=None):
    # the template engines' tojson (transformers / minja): json.dumps without ASCII escapes
    return json.dumps(x, ensure_ascii=False, sort_keys=sort_keys, separators=separators)


def _args(fn):
    a = fn.get("arguments")
    if isinstance(a, str):   # OpenAI sends the arguments as a JSON string; the template wants the object
        try:
            a = json.loads(a) if a.strip() else {}
        except ValueError:
            a = {}
    return a if isinstance(a, dict) else {}


IMG_PH = "<|unused_200054|>"   # the template's picture placeholder; the server puts the picture's rows in its place
IMG_BASE = 1 << 28           # ids of picture rows (the engine's IMG_BASE): IMG_BASE + (16-bit hash << 12) + row


def _image_src(part):
    v = part.get("image_url") or part.get("url") or part.get("image") or ""
    return v.get("url", "") if isinstance(v, dict) else str(v)


def call_name(messages, i):
    """The name of the call a tool result (messages[i]) answers: the nearest call before it with its tool_call_id (the
    template appends the name of every call with that id, so a client that uses an id twice got two names glued together)"""
    cid = messages[i].get("tool_call_id")
    if not cid:
        return None
    for prev in reversed(messages[:i]):
        if prev.get("role") == "assistant" and prev.get("tool_calls"):
            for tc in prev["tool_calls"]:
                if tc.get("id") == cid and (tc.get("function") or {}).get("name"):
                    return tc["function"]["name"]
    return None


# A tool result that is an error, as OpenCode (1.19) and MCP tools write them (all 294 errors of one OpenCode database, none of
# its 9,815 other results); "Error: " and the like only for a tool that is not a shell (its output is the program's)
_TOOL_ERR = re.compile(r"^(?:Could not find oldString in the file|No changes to apply: oldString and newString are identical|"
                       r"Found multiple matches for oldString|The \w+ tool was called with invalid arguments|Model tried to call "
                       r"unavailable tool|File not found: |Offset \d+ is out of range for this file|The user has specified a rule "
                       r"which prevents you from using this specific tool call|The user rejected permission to use this specific "
                       r"tool call|Tool execution aborted|Ripgrep JSON record exceeded|ripgrep execution failed|Subagent depth "
                       r"limit reached|MCP error -?\d+|Error executing tool |StatusCode: non 2xx status code [(]|Transport error "
                       r"[(]|Cannot read binary file: |Subagent failed [(]task_id: |NotFound: FileSystem[.])")
_TOOL_ERR2 = re.compile(r"^(?:Error: |Failed to execute code: |Headless FreeCAD script FAILED|File .{1,400} not found|Not connected$)")
_SHELLS = {"bash", "shell", "terminal", "run_command", "execute_command", "powershell", "cmd"}


def tool_error(content, name):
    t = content if isinstance(content, str) else ""
    return bool(_TOOL_ERR.match(t) or (str(name or "").lower() not in _SHELLS and _TOOL_ERR2.match(t)))


def render(messages, effort, tools=None, images=None):
    """The GGUF chat template as text (Inkling 2's own, rendered by hand; tools/template_check.py compares it with the Jinja
    template): tool_declare first when there are tools, "Thinking effort level" before the first non-system message, each
    message as <|message_role|><|content_.|>...<|end_message|>, an assistant's tool calls as
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>, a tool result's header with the
    tool's name, <|content_model_end_sampling|> after an assistant turn. A picture is <|content_image|> and the placeholder; its
    source goes to images (None: pictures are dropped)."""
    num = EFFORT[effort] if isinstance(effort, str) and effort in EFFORT else float(effort if effort is not None else 0.9)
    num = max(0.0, min(0.99, num))
    eff = "0" if num == 0.0 else f"{num}"
    effort_msg = f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
    s, emitted = "", False
    if tools:
        specs = []
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            specs.append({"description": fn.get("description") or "", "name": fn.get("name"), "parameters": fn.get("parameters") or {},
                          "type": (t.get("type") if isinstance(t, dict) else None) or "function"})
        s += "<|message_system|>tool_declare<|content_xml|>" + _tojson(specs, sort_keys=True, separators=(",", ":")) + "<|end_message|>"
    for mi, m in enumerate(messages):
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        if role not in ROLE:
            role = "user"
        if not emitted and role != "system":
            s += effort_msg
            emitted = True
        head, name = ROLE[role], None
        if role == "tool":
            name = m.get("name") or call_name(messages, mi)
            if name:
                head += name
        elif role == "assistant" and m.get("name"):
            head += m["name"]
        calls = m.get("tool_calls") if role == "assistant" else None
        if role == "assistant" and m.get("reasoning_content"):
            s += head + "<|content_thinking|>" + m["reasoning_content"] + "<|end_message|>"
        content = m.get("content")
        # an assistant's empty text before its calls or after its reasoning is not written (as for a string), and a tool
        # error is <|content_tool_error|> (INK2_TOOL_ERROR)
        skip_empty = role == "assistant" and (calls or m.get("reasoning_content"))
        ctag = "<|content_text|>"
        if role == "tool" and TOOL_ERROR and T_ERR is not None and tool_error(content, name):
            ctag = "<|content_tool_error|>"
        if isinstance(content, str) or content is None:
            text = content or ""
            if text or not skip_empty:
                s += head + ctag + text + "<|end_message|>"
        else:
            for part in content:
                if isinstance(part, str):
                    if part or not skip_empty:
                        s += head + ctag + part + "<|end_message|>"
                elif part.get("type") in (None, "text", "input_text"):
                    text = part.get("text") if isinstance(part.get("text"), str) else ""
                    if text or not skip_empty:
                        s += head + ctag + text + "<|end_message|>"
                elif part.get("type") in ("image", "input_image", "image_url") and images is not None:
                    s += head + "<|content_image|>" + IMG_PH + "<|end_message|>"
                    images.append(_image_src(part))
        for tc in calls or []:
            fn = tc.get("function") or {}
            args = _args(fn)
            s += "<|message_model|>" + str(fn.get("name")) + "<|content_invoke_tool_json|>"
            s += '{"name":' + _tojson(fn.get("name"), sort_keys=True, separators=(",", ":")) + ',"args":{'
            s += ",".join(_tojson(k) + ":" + _tojson(args[k], separators=(",", ":")) for k in sorted(args))
            s += "}}<|end_message|>"
        if role == "assistant":
            s += "<|content_model_end_sampling|>"
    if not emitted:
        s += effort_msg
    if num == 0.0 and not tools and (not messages or messages[-1].get("role") != "assistant"):
        s += "<|message_model|><|content_text|>"   # p37: effort 0, no tools: the answer at once, without reasoning
    return s


def tokenize_once(text):
    # --no-escape: the prompt as written. Without it llama-tokenize turns a written \n, \t or \\ (two characters, as in
    # source code) into the character itself, and the model read code with broken string literals (so until p20)
    p = subprocess.run([TOKENIZE, "-m", A.model, "--ids", "--log-disable", "--no-escape", "--stdin"], input=text,
                       capture_output=True, text=True, env={"CUDA_VISIBLE_DEVICES": ""}, timeout=600)
    line = [x for x in p.stdout.splitlines() if x.startswith("[")]
    if not line:
        raise RuntimeError("llama-tokenize: " + p.stderr[-300:])
    return json.loads(line[-1])


class Tokens:
    """The prompt's tokens and where its pieces start. A piece starts at a role token (<|message_user|> and the like; special
    tokens, so the pieces tokenize one by one exactly as in the whole text) and its tokens are cached by its text: a
    conversation's next request tokenizes only its new pieces, all of them in one call. ink2_tok (--tok) stays up; without it,
    or when it fails, llama-tokenize runs once a call (0.9 s to start)."""
    ROLE = re.compile(r"(?=<\|message_(?:user|model|system|tool)\|>)")
    MAX_CHARS = 64 << 20

    def __init__(self):
        self.proc, self.lock, self.cache, self.chars, self.role_ids = None, threading.Lock(), {}, 0, None

    def raw(self, text):
        if A.tok:
            data = text.encode("utf-8")
            try:
                if self.proc is None or self.proc.poll() is not None:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")   # the cards are the engine's
                    self.proc = subprocess.Popen([A.tok, "--model", A.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, env=env)
                    if not self.proc.stdout.readline().startswith(b"ready"):
                        raise RuntimeError("ink2_tok did not start")
                self.proc.stdin.write(str(len(data)).encode() + b"\n" + data)
                self.proc.stdin.flush()
                ans = self.proc.stdout.readline().split()
                if not ans or ans[0] != b"ok":
                    raise RuntimeError("ink2_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
                return [int(x) for x in ans[1:]]
            except Exception as ex:   # the next call starts it again; this one goes the old way
                print(f"ink2_server: ink2_tok: {ex}", file=sys.stderr, flush=True)
                try:
                    self.proc.kill()
                except Exception:
                    pass
                self.proc = None
        return tokenize_once(text)

    def ids(self, text):
        """(tokens, token offsets of the pieces)"""
        with self.lock:
            if self.role_ids is None:
                self.role_ids = {self.raw(f"<|message_{r}|>")[-1] for r in ("user", "model", "system", "tool")}
            pieces = [x for x in self.ROLE.split(text) if x]
            if not pieces or not self.ROLE.match(pieces[0]):   # text before the first message: no pieces
                return self.raw(text), []
            new = [x for x in dict.fromkeys(pieces) if x not in self.cache]
            if new:
                got = self.raw("".join(new))
                at = [i for i, t in enumerate(got) if t in self.role_ids]
                if len(at) == len(new) and at[0] == 0:
                    parts = [got[a:b] for a, b in zip(at, at[1:] + [len(got)])]
                else:   # a BOS, or a role token the split did not see: piece by piece
                    parts = [self.raw(x) for x in new]
                    if any(not q or q[0] not in self.role_ids for q in parts):
                        return self.raw(text), []
                if self.chars > self.MAX_CHARS:
                    self.cache, self.chars = {}, 0
                for x, q in zip(new, parts):
                    self.cache[x] = q
                    self.chars += len(x)
            out, starts = [], []
            for x in pieces:
                starts.append(len(out))
                out += self.cache[x]
            return out, starts


TOKENS = Tokens()


def tokenize(text):
    return TOKENS.ids(text)[0]


class VisionInputError(ValueError):
    pass


class VisionContextError(VisionInputError):
    pass


PRIVATE_IMAGES = None
if A.vis:
    image_parent = os.environ.get("INK2_IMG_DIR")
    if image_parent:
        Path(image_parent).mkdir(parents=True, exist_ok=True)
    PRIVATE_IMAGES = tempfile.TemporaryDirectory(prefix="ink2-images-", dir=image_parent)

VISION_BATCH_GATE = threading.Lock()
VISION_LIFECYCLE_LOCK = threading.Lock()
VISION_MAIN_LIFECYCLE = False
SHUTDOWN_DEFERRED = False
VIS = {"batches": 0, "proc": None, "lock": threading.Lock(), "ids": collections.OrderedDict(), "next_id": IMG_BASE,
       "embeddings": collections.OrderedDict(), "embedding_bytes": 0, "engine_initialized": False}
VISION_SLOTS = threading.BoundedSemaphore(2)
VISION_SECONDS = 180
# New pictures a request may bring (ones the embedding cache misses). A picture seen before costs no projector
# work, and agent harnesses resend every earlier picture each turn, so only new ones count; MAX_IMAGES_TOTAL
# bounds the whole request (the context limit still applies).
MAX_IMAGES = int(os.environ.get("INK2_MAX_IMAGES", "4"))
MAX_IMAGES_TOTAL = int(os.environ.get("INK2_MAX_IMAGES_TOTAL", "64"))
MAX_IMAGE_BYTES = 16 << 20
MAX_IMAGE_ROWS = 4096
IMAGE_WIDTH = 2304
IMAGE_ID_CACHE = 1024
IMAGE_CACHE_BYTES = int(os.environ.get("INK2_IMAGE_CACHE_MB", "64")) << 20
IMAGE_DOWNLOAD_LOCK = threading.Lock()
IMAGE_DOWNLOADS = set()
SHUTTING_DOWN = False


def download_image(src, check):
    """Keep the image deadline and client checks active across DNS, headers and body reads."""
    with IMAGE_DOWNLOAD_LOCK:
        if SHUTTING_DOWN:
            raise ClientDisconnected
        proc = subprocess.Popen(["curl", "-q", "--silent", "--fail", "--globoff", "--location", "--max-redirs", "5",
                                 "--proto", "=http,https", "--proto-redir", "=http,https",
                                 "--max-time", str(VISION_SECONDS), "--", src],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        IMAGE_DOWNLOADS.add(proc)
    try:
        fd = proc.stdout.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        data = bytearray()
        while True:
            check()
            if not poller.poll(100):
                continue
            chunk = os.read(fd, min(65536, MAX_IMAGE_BYTES + 1 - len(data)))
            if not chunk:
                result = proc.wait(timeout=1)
                if SHUTTING_DOWN:
                    raise ClientDisconnected
                if result == 28:
                    raise TimeoutError("timed out downloading the image")
                if result != 0:
                    raise VisionInputError("could not download the image")
                return bytes(data)
            data.extend(chunk)
            if len(data) > MAX_IMAGE_BYTES:
                raise VisionInputError("image exceeds the encoded size limit")
    finally:
        try:
            proc.kill()
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        finally:
            proc.stdout.close()
            with IMAGE_DOWNLOAD_LOCK:
                if proc.returncode is not None:
                    IMAGE_DOWNLOADS.discard(proc)


def stop_image_downloads():
    with IMAGE_DOWNLOAD_LOCK:
        downloads = tuple(IMAGE_DOWNLOADS)
    for proc in downloads:
        proc.kill()
    for proc in downloads:
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def _image_bytes(src, check):
    if src.startswith("data:"):
        _, sep, payload = src.partition(",")
        if not sep:
            raise VisionInputError("invalid inline image")
        if len(payload) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise VisionInputError("image exceeds the encoded size limit")
        try:
            data = base64.b64decode(payload)
        except ValueError as ex:
            raise VisionInputError("invalid base64 image") from ex
    elif src.startswith(("http://", "https://")):
        data = download_image(src, check)
    else:
        if not Path(src).is_file():
            raise VisionInputError("the image path must refer to a regular file")
        with open(src, "rb") as source:
            data = source.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise VisionInputError("image exceeds the encoded size limit")
    return data


@contextmanager
def vision_lifecycle():
    """Serialize child publication and cleanup, including across service shutdown."""
    global VISION_MAIN_LIFECYCLE, SHUTDOWN_DEFERRED
    main = threading.current_thread() is threading.main_thread()
    if main:
        VISION_MAIN_LIFECYCLE = True
    try:
        with VISION_LIFECYCLE_LOCK:
            yield
    finally:
        if main:
            VISION_MAIN_LIFECYCLE = False
            if SHUTDOWN_DEFERRED:
                SHUTDOWN_DEFERRED = False
                _finish_shutdown()


def stop_vision():
    with vision_lifecycle():
        _stop_vision_locked()


def _stop_vision_locked():
    proc = VIS["proc"]
    if proc is None:
        return
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        return
    proc.stdin.close()
    proc.stdout.close()
    VIS["proc"] = None


def vision_fields(proc, check):
    fd = proc.stdout.fileno()
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    line = bytearray()
    while b"\n" not in line:
        check()
        if not poller.poll(100):
            continue
        chunk = os.read(fd, 256)
        if not chunk:
            raise RuntimeError(f"ink2_vis exited on {A.vision_device}; see server log")
        line.extend(chunk)
        if len(line) > 4096:
            raise RuntimeError("ink2_vis returned an oversized response")
    return line.split(b"\n", 1)[0].decode("utf-8").split()


def image_id(digest, count):
    """Keep IDs stable for recent images. Evicted ranges are never reused."""
    old = VIS["ids"].pop(digest, None)
    if old is not None and old[1] == count:
        base = old[0]
    else:
        base = VIS["next_id"]
        if base + count > 1 << 31:
            raise RuntimeError("image token IDs exhausted; restart the engine and server together")
        VIS["next_id"] += count
    VIS["ids"][digest] = (base, count)
    if len(VIS["ids"]) > IMAGE_ID_CACHE:
        VIS["ids"].popitem(last=False)
    return base


def start_vision(check):
    """Start the projector and wait for READY. The caller owns the encoder lock after startup."""
    with vision_lifecycle():
        if SHUTTING_DOWN:
            raise ClientDisconnected
        proc = VIS["proc"]
        if proc is not None:
            if proc.poll() is None:
                return proc
            _stop_vision_locked()
        gpu = A.vision_device != "cpu"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=A.vision_device if gpu else "")
        exe = os.path.abspath(A.vis) if os.path.dirname(A.vis) else A.vis
        args = [exe, "--mmproj", os.path.abspath(A.mmproj), "--model", os.path.abspath(A.model),
                "--max-tokens", str(MAX_IMAGE_ROWS)]
        ready = ["ready", str(IMAGE_WIDTH)]
        if gpu:
            args.append("--gpu")
            ready.append("gpu")
            if VISION_RESIDENT:
                args.append("--warmup")
                ready.append("warmed")
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                                cwd=PRIVATE_IMAGES.name, start_new_session=True, env=env)
        VIS["proc"] = proc
    if SHUTTING_DOWN:
        raise ClientDisconnected
    try:
        os.set_blocking(proc.stdin.fileno(), False)
        if vision_fields(proc, check) != ready:
            raise RuntimeError(f"ink2_vis could not start on {A.vision_device}; see server log")
    except Exception:
        stop_vision()
        raise
    return proc


def preload_vision():
    if not (A.vis and VISION_RESIDENT):
        return
    deadline = time.monotonic() + VISION_SECONDS

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out starting the vision projector on {A.vision_device}")

    start_vision(check)
    print(f"ink2_server: resident vision projector ready on {A.vision_device}", file=sys.stderr, flush=True)


@contextmanager
def vision_batch():
    """Keep an on-demand projector until the last active image preparation finishes."""
    if A.vision_residency != "on-demand":
        yield
        return
    with VISION_BATCH_GATE:
        VIS["batches"] += 1
    try:
        yield
    finally:
        with VISION_BATCH_GATE:
            VIS["batches"] -= 1
            if not VIS["batches"]:
                stop_vision()


def encode_image(src, work, check, new_ok=lambda: True):
    check()
    data = _image_bytes(src, check)
    digest = hashlib.sha256(data).digest()
    img, rows = work / "input.img", work / "image.f32"
    lock = VIS["lock"]
    while not lock.acquire(timeout=0.1):
        check()
    try:
        check()
        cache = VIS["embeddings"]
        hit = cache.get(digest)
        if hit is not None:
            cache.move_to_end(digest)
            values, count = hit
            return image_id(digest, count), values, count
        if not new_ok():
            raise VisionInputError(f"a request may contain at most {MAX_IMAGES} new images")
        proc = start_vision(check)
        img.write_bytes(data)
        input_path = f"{work.name}/{img.name}"
        command = f"{input_path} {work.name}/{rows.name}\n".encode()
        if proc.stdin.write(command) != len(command):
            raise RuntimeError("ink2_vis did not accept the image")
        answer = vision_fields(proc, check)
        # Legacy CPU helpers share the CPU READY line and echo the submitted path on decode failure.
        legacy_input = A.vision_device == "cpu" and answer == ["err", "cannot", "read", "image", input_path]
        if answer == ["err", "input"] or legacy_input:
            raise VisionInputError("the projector could not decode this image")
        if answer == ["err", "encode"]:
            raise RuntimeError(f"ink2_vis failed to encode an image on {A.vision_device}; see server log")
        if answer == ["err", "read"]:
            raise RuntimeError("ink2_vis could not read the prepared image")
        if answer == ["err", "write"]:
            raise RuntimeError("ink2_vis could not write the embedding file")
        if len(answer) != 4 or answer[0] != "ok" or not answer[1].isdigit() or answer[2] != str(IMAGE_WIDTH):
            raise RuntimeError("invalid ink2_vis response")
        count = int(answer[1])
        expected = count * IMAGE_WIDTH * 4
        if not 1 <= count <= MAX_IMAGE_ROWS or not rows.is_file() or rows.stat().st_size != expected:
            raise RuntimeError("invalid ink2_vis embedding file")
        values = rows.read_bytes()
        if len(values) != expected:
            raise RuntimeError("invalid ink2_vis embedding file")
        if len(values) <= IMAGE_CACHE_BYTES:
            while VIS["embedding_bytes"] + len(values) > IMAGE_CACHE_BYTES:
                _, (evicted, _) = cache.popitem(last=False)
                VIS["embedding_bytes"] -= len(evicted)
            cache[digest] = (values, count)
            VIS["embedding_bytes"] += len(values)
        return image_id(digest, count), values, count
    except VisionInputError:
        raise
    except Exception:
        stop_vision()
        raise
    finally:
        try:
            img.unlink(missing_ok=True)
            rows.unlink(missing_ok=True)
        finally:
            lock.release()


def place_images(ids, images, starts, work, check):
    """Replace image placeholders and write one request-private file for the native engine."""
    ph = [i for i, token in enumerate(ids) if token == T_IMGPH]
    if len(ph) != len(images):
        raise VisionInputError(f"{len(images)} pictures, {len(ph)} placeholders")
    out, table, growth, offset, last = [], [], [], 0, 0
    combined = work / "request.f32"
    new = [0]

    def new_ok():   # an image the cache misses: allowed up to MAX_IMAGES a request
        new[0] += 1
        return new[0] <= MAX_IMAGES

    with vision_batch(), combined.open("wb") as target:
        for src, at in zip(images, ph):
            base, rows, count = encode_image(src, work, check, new_ok)
            if len(ids) + offset + count - len(growth) - 1 >= A.ctx - 1:
                raise VisionContextError(f"image embeddings exceed the context of {A.ctx} tokens")
            out.extend(ids[last:at])
            out.extend(range(base, base + count))
            table.extend((base, count, offset))
            target.write(rows)
            growth.append((at, count - 1))
            offset += count
            last = at + 1
    out.extend(ids[last:])
    starts[:] = [x + sum(delta for at, delta in growth if at < x) for x in starts]
    return out, {"img": table, "embd": str(combined)}


SAMPLING = int(os.environ.get("INK2_SAMPLING", "0"))   # p76: 1 = the request's temperature / min_p / seed (0: greedy)
MIN_P = float(os.environ.get("INK2_MIN_P", "0.05"))     # p76: a sampled request's min-p when it names none


def sampling_of(body):
    """p76: the engine's temp_milli / minp_milli / seed for a request ({} = greedy)"""
    t = os.environ.get("INK2_FORCE_TEMP") or (body.get("temperature") if SAMPLING else None)
    try:
        t = float(t) if t is not None else 0.0
    except (TypeError, ValueError):
        t = 0.0
    if t <= 0.0:
        return {}
    mp = os.environ.get("INK2_FORCE_MIN_P") or body.get("min_p")
    try:
        mp = float(mp) if mp is not None else MIN_P
    except (TypeError, ValueError):
        mp = MIN_P
    seed = body.get("seed")
    seed = int(seed) if isinstance(seed, (int, float)) else int.from_bytes(os.urandom(7), "little")
    return {"temp_milli": int(round(t * 1000)), "minp_milli": int(round(max(0.0, min(mp, 0.999)) * 1000)), "seed": seed & 0x7FFFFFFFFFFFFFFF}


def effort_of(body):
    kw = body.get("chat_template_kwargs") or {}
    e = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if e is None and kw.get("enable_thinking") is False:
        e = "none"
    if e is not None:
        return e
    return EFFORT_DEFAULT if EFFORT_DEFAULT in EFFORT else float(EFFORT_DEFAULT)   # p37


_LOOSE_HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"\s*(?:,\s*)?"?args"?\s*:\s*')


def loose_call(raw):
    """p37: (name, args) of a call json.loads refused when Inkling wrote it as {"name":"X"args":{..}} (the comma and the quote
    before "args" left out; a whole name and one JSON object of arguments, then only the closing brace), else None."""
    m = _LOOSE_HEAD.match(raw)
    if not m:
        return None
    try:
        args, end = json.JSONDecoder().raw_decode(raw[m.end():])
        name = json.loads('"' + m.group(1) + '"')
    except ValueError:
        return None
    if not isinstance(args, dict) or raw[m.end() + end:].strip() not in ("}", ""):
        return None
    return name, args


# /slots while a prompt is read (the engine says nothing until its first written token): the cached prefix expected from the
# last conversations the engine held, and the tokens read so far estimated from the engine's reading cost by depth (ms a token
# = read_scale x (READ_C0 + READ_C1 x depth); two P100 at 185 W: 4k 1,031, 30k 895, 126k 548 tok/s), the scale fitted after
# each request to the engine's own read_s (another card, another power limit)
READ_C0, READ_C1 = 0.941, 1.396e-5
RECENT = collections.deque(maxlen=8)   # (the tokens the engine held after a request as int32 bytes, that request's checkpoint hints)
STATE.update(n_cache=0, n_total=0, read_scale=1.0)


def common_prefix(a, b):
    """how many tokens two token strings (int32 bytes) share from the start: 64 KiB blocks, then halving in the first one
    that differs (bytes compare with memcmp)"""
    n, i, blk = min(len(a), len(b)), 0, 1 << 16
    while i < n and a[i:min(i + blk, n)] == b[i:min(i + blk, n)]:
        i += blk
    if i >= n:
        return n // 4
    lo, hi = i // 4, min(i + blk, n) // 4   # tokens: the first lo the same, the first hi not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[4 * lo:4 * mid] == b[4 * lo:4 * mid]:
            lo = mid
        else:
            hi = mid
    return lo


def predict_cache(ids):
    """the prefix of ids the engine is expected to take from its cache: a conversation it held continued to its end, or else
    back to its last checkpoint hint before the place where the prompt parts from it"""
    a, best = array.array("i", ids).tobytes(), 0
    for seq, hints in RECENT:
        n = common_prefix(a, seq)
        if n < len(seq) // 4:
            n = max((h for h in hints if h <= n), default=0)
        best = max(best, n)
    return min(best, max(len(ids) - 1, 0))


def read_estimate(cache, total, seconds):
    """prompt tokens read after `seconds` from the prefix `cache` (the root of the reading cost), at most total - cache - 1"""
    qa, qb = STATE["read_scale"] * READ_C1 / 2, STATE["read_scale"] * (READ_C0 + READ_C1 * cache)
    done = (-qb + math.sqrt(qb * qb + 4 * qa * 1000 * max(seconds, 0.0))) / (2 * qa)
    return int(max(0, min(done, total - cache - 1)))


def read_fit(cached, total, read_s):
    """the scale of the reading cost from a request's real read (2,048+ new tokens)"""
    if total - cached >= 2048 and read_s > 0:
        model = READ_C0 * (total - cached) + READ_C1 * (total * total - cached * cached) / 2
        STATE["read_scale"] = 0.5 * STATE["read_scale"] + 0.5 * min(max(1000 * read_s / model, 0.25), 8.0)


TOOL_HEAD = re.compile(rb'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"args"\s*:\s*(?=\{)')


def invalid_json_constant(value):
    raise ValueError(f"{value} is not a JSON constant")


class ToolOutputLimit(ValueError):
    pass


class ToolArguments:
    """Stream the object in a canonical tool envelope, holding its last brace until validation."""

    def __init__(self, name):
        self.name = name
        self.decoder = codecs.getincrementaldecoder("utf-8")()
        self.depth = 0
        self.quoted = self.escaped = False
        self.closed = self.started = False
        self.pending = []
        self.size = 0

    def feed(self, data, out):
        if self.closed:
            return
        text = self.decoder.decode(data)
        end = len(text)
        for i, char in enumerate(text):
            if self.escaped:
                self.escaped = False
            elif self.quoted:
                if char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quoted = False
            elif char == '"':
                self.quoted = True
            elif char == "{":
                self.depth += 1
            elif char == "}":
                self.depth -= 1
                if self.depth == 0:
                    self.closed, end = True, i
                    break
        fragment = text[:end]
        if fragment:
            self.pending.append(fragment)
            self.size += len(fragment)
        if self.size >= 256:
            out.append(("tool_args", {"name": self.name, "arguments": "".join(self.pending)}))
            self.pending.clear()
            self.size = 0
            self.started = True


class Parts:
    """Turns the reply's tokens into events: ("r", text) reasoning, ("c", text) content, ("tool", {"name", "arguments"}) a
    finished tool call (<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>). The name
    after <|message_model|> is not text; other template tokens are dropped; text outside any part counts as content.
    Eligible streamed calls use "tool_args" fragments followed by a validated "tool_end" fragment."""

    def __init__(self, stream_names=()):
        self.mode = "c"
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tool = bytearray()
        self.stream_names = stream_names
        self.arguments = None

    def require_closed_tool(self, token_limit=False):
        if self.arguments and self.arguments.started:
            if token_limit:
                raise ToolOutputLimit("output token limit reached before the streamed tool call closed")
            raise ValueError("streamed tool call ended before its envelope was validated")

    def _switch(self, out, mode):
        if self.mode == "tool" and self.tool and LENIENT and not (self.arguments and self.arguments.started):
            self._tool_done(out, keep_text=False)   # a call left open by the next block: a call when its JSON is whole
        self.require_closed_tool()
        self.arguments = None
        tail = self.dec.decode(b"", final=True)
        if tail and self.mode in ("r", "c"):
            out.append((self.mode, tail))
        self.mode = mode

    def finish(self):
        """The reply ended (EOS, a stop, the length): a call whose JSON is whole but has no <|end_message|> is a call"""
        out = []
        if self.mode == "tool" and self.tool and LENIENT and not (self.arguments and self.arguments.started):
            self._tool_done(out, keep_text=False)
        return out

    def _tool_done(self, out, keep_text=True):
        payload = bytes(self.tool)
        args = self.arguments
        self.tool.clear()
        self.arguments = None
        if args and args.started:
            # A second root key could replace the name or arguments already published.
            # Require one object followed directly by the outer closing brace.
            raw = payload.decode("utf-8")
            value = json.loads(raw, parse_constant=invalid_json_constant)
            body = payload[TOOL_HEAD.match(payload).end():].decode("utf-8")
            _, end = json.JSONDecoder().raw_decode(body)
            if not args.closed or value["name"] != args.name or body[end:].strip() != "}":
                raise ValueError("invalid streamed tool envelope")
            out.append(("tool_end", "".join(args.pending) + "}"))
            return
        raw = payload.decode("utf-8", errors="replace")
        try:
            d = json.loads(raw)
            a = d.get("args") if "args" in d or not LENIENT else d.get("arguments")   # also OpenAI's "arguments"
            if isinstance(a, str) and LENIENT:
                a = json.loads(a) if a.strip() else {}
            out.append(("tool", {"name": d["name"], "arguments": json.dumps(a or {}, ensure_ascii=False)}))
        except (ValueError, KeyError, TypeError, AttributeError):
            lc = loose_call(raw)   # p37
            if lc:
                out.append(("tool", {"name": lc[0], "arguments": json.dumps(lc[1], ensure_ascii=False)}))
            elif keep_text:
                out.append(("c", raw))   # not a call after all: keep its text

    def _tool_token(self, data, out):
        self.tool.extend(data)
        if not self.stream_names:
            return
        if self.arguments is None:
            if len(self.tool) > 4096:
                return
            head = TOOL_HEAD.match(self.tool)
            if not head:
                return
            try:
                name = json.loads(head[1])
            except ValueError:
                return
            if name not in self.stream_names:
                return
            self.arguments = ToolArguments(name)
            data = self.tool[head.end():]
        try:
            self.arguments.feed(data, out)
        except UnicodeDecodeError:
            self.require_closed_tool()
            self.arguments = None

    def feed(self, ids):
        out = []
        for i in ids:
            if i == T_MODEL:
                self._switch(out, "head")
            elif i == T_THINK:
                self._switch(out, "r")
            elif i == T_TEXT:
                self._switch(out, "c")
            elif i == T_TOOL:
                self._switch(out, "tool")
                self.tool = bytearray()
            elif i == T_END:
                if self.mode == "tool":
                    self._tool_done(out)
                self._switch(out, "c")
            elif i in SPECIAL or i == EOS:
                continue
            elif self.mode == "tool":
                self._tool_token(token_bytes(i), out)
            elif self.mode in ("r", "c"):
                t = self.dec.decode(token_bytes(i))
                if t:
                    out.append((self.mode, t))
        return [(k, v) for k, v in out if v]

def periodic_tail(t, min_p, max_p, min_span, min_copies):
    """(start, p) when t from start on repeats one block of p characters (min_p..max_p) back to back, at least min_copies
    times and over min_span characters, else None. Candidate periods are the distances back to the earlier places of the
    last min_p characters (the nearest first)."""
    n = len(t)
    if n < min_span:
        return None
    key = t[n - min_p:]
    lo, hi = max(0, n - max_p - min_p), n - min_p
    for _ in range(16):
        pos = t.rfind(key, lo, hi)
        if pos < 0:
            return None
        p, hi = n - min_p - pos, pos + min_p - 1
        L = p
        while L + p <= n and t[n - L - p:n - L] == t[n - L:n - L + p]:
            L += p
        while L < n and t[n - L - 1] == t[n - L - 1 + p]:
            L += 1
        if L >= max(min_span, min_copies * p):
            return n - L, p
    return None


def paragraph_tail(t):
    """(start, p) when an answer's or a call's tail repeats a paragraph: a block of 200-8,000 characters 3 times or one of
    48-199 characters 8 times, back to back over 1,500 characters, p the block's own length (a long key finds a multiple of
    a shorter block); not a block of table rows (a table can repeat a row: the 16,000 rule watches those). Else None."""
    for min_p, max_p, copies in ((200, 8000, 3), (48, 199, 8)):
        hit = periodic_tail(t, min_p, max_p, 1500, copies)
        if hit is None:
            continue
        start, p = hit
        tail = t[start:]
        p = next((p // k for k in range(p // 8, 1, -1) if p % k == 0 and tail[p // k:] == tail[:-(p // k)]), p)
        rows = (tail[:p].replace("\\n", "\n") * 2).split("\n")[1:-1]   # a call's JSON has its newlines as \n
        if not rows or not all(r.lstrip().startswith("|") for r in rows if r.strip()):
            return start, p
    return None


_MASKED = re.compile(r"\d+|\s+")


def masked_tail(t, min_p, max_p, min_span, min_copies):
    """periodic_tail() on t's last 40,000 characters with every run of digits read as "#" and of white space as " ": a
    reasoning that goes over the same points again under new numbers (at 131k of context Inkling 2 Mini went over the same 13
    points of its code as items 16 to 257, 53k characters and no answer). (start, p) in t's own characters, else None."""
    off = max(0, len(t) - 40000)
    hit = periodic_tail(re.sub(r"\s+", " ", re.sub(r"\d+", "#", t[off:])), min_p, max_p, min_span, min_copies)
    if hit is None:
        return None
    pos, i = [], off   # pos[k]: where the masked text's character k is in t
    for x in _MASKED.finditer(t, off):
        pos.extend(range(i, x.start()))
        pos.append(x.start())
        i = x.end()
    pos.extend(range(i, len(t) + 1))
    return pos[hit[0]], pos[hit[0] + hit[1]] - pos[hit[0]]


class Loop:
    """The engine has no sampler, and a long greedy reasoning can fall into repeating itself word for word (seen on 22 Nov
    after ~20 tool calls: two lines 194 times over and a list 21 times, 84k characters, no answer). Watches
    the reply's current part; step() gives how many of the reply's tokens to keep when its tail repeats one block
    of 32 to 8,000 characters at least 3 times back to back and over 2,000 characters in a reasoning, at least 4 times and
    over TEXT_SPAN characters in an answer or a tool call (a table or a file can repeat a row legitimately; 0: not watched):
    the part up to the end of the block's first copy. A tool call's text (its name, its JSON) is watched as its bytes."""
    MIN_P, MAX_P, MIN_SPAN, MIN_COPIES, EVERY = 32, 8000, 2000, 3, 128
    TEXT_SPAN, TEXT_COPIES = 16000, 4
    PAR = 1   # INK2_LOOP_PAR: also a block of >= 200 characters 3 times or of 48-199 8 times, over 1,500 (answers, calls)
    MASK = 1  # INK2_LOOP_MASK: a reasoning's rule also with its digits masked (masked_tail)

    def __init__(self):
        self.mode, self.text, self.ends, self.checked, self.hit = None, "", [], 0, None

    def step(self, mode, evs, n_out, raw=b""):
        if mode != self.mode:
            self.mode, self.text, self.ends, self.checked = mode, "", [(0, n_out - 1)], 0
        if mode == "r":
            span, copies = self.MIN_SPAN, self.MIN_COPIES
        elif self.TEXT_SPAN > 0:
            span, copies = self.TEXT_SPAN, self.TEXT_COPIES
        else:
            return None
        self.text += "".join(v for k, v in evs if k == mode) if mode in ("r", "c") else raw.decode("latin-1")
        self.ends.append((len(self.text), n_out))
        if len(self.text) - self.checked < self.EVERY:
            return None
        self.checked = len(self.text)
        self.hit = None
        if mode != "r" and self.PAR:   # a repeated paragraph is a loop long before 16,000 characters
            self.hit = paragraph_tail(self.text)
        self.hit = self.hit or periodic_tail(self.text, self.MIN_P, self.MAX_P, span, copies)
        if self.hit is None and mode == "r" and self.MASK:   # a loop whose copies differ only in numbers
            self.hit = masked_tail(self.text, self.MIN_P, self.MAX_P, span, copies)
        if self.hit is None:
            return None
        upto = self.hit[0] + self.hit[1]
        if mode == "c" and self.text[upto - 1:upto] != "\n":   # an answer keeps whole lines (the first copy's last)
            nl = self.text.find("\n", upto, upto + self.hit[1])
            upto = nl + 1 if nl >= 0 else upto
        return next(k for c, k in reversed(self.ends) if c <= upto)


# what closes a looping reasoning before the answer is forced (the reasoning is in English)
NUDGE = "\n\nI am repeating the same lines. I have enough to answer, so I stop thinking here and write the answer now."
NUDGE_IDS = []
# a looping tool call: the system message the model writes on after (the call cut where it began), and the line a reply that
# ends in a loop with nothing to show gets (the client sees it, so the agent does not stop without a word)
LOOP_CALL = int(os.environ.get("INK2_LOOP_CALL", "1"))
CALL_NOTE = os.environ.get("INK2_LOOP_CALL_NOTE") or (
    "Your last tool call ({what}) started repeating the same text over and over, so it was cut off and not run. Do not write "
    "that call again. Write a shorter call instead (for example a file in smaller parts, or a command that builds the repeated "
    "part), or take a different approach.")
CALL_STOP = ("[ink2_server] I stopped here: my tool call ({what}) kept repeating the same text, so it was not run. Tell me how "
             "to go on.")
LOOP_END = "[ink2_server] I stopped here: my reply kept repeating itself. Tell me how to go on."
# p77: an agent's step that ends by itself with neither text nor a tool call: the system message the model writes on after (once
# a request), and the line the client gets when the reply is empty again
EMPTY_STEP = int(os.environ.get("INK2_EMPTY_STEP", "1"))
EMPTY_NOTE = os.environ.get("INK2_EMPTY_NOTE") or (
    "Your turn ended without a reply to the user and without a tool call. If you meant to call a tool, call it now. Otherwise "
    "write your answer to the user.")
EMPTY_STOP = "[ink2_server] I stopped here without a reply or a tool call. Tell me how to go on."
_INTENT = re.compile(r"\b(?:let me|let's|i'll|i will|i need to|i should|now i|next,? i)\b", re.I)
# p75: the reasoning's budget by effort (tokens of a reply's reasoning part): <= 0.1 / 0.2 / 0.7 / 0.9 / above; INK2_THINK_BUDGET=0 off
THINK_BUDGET = [int(x) for x in os.environ.get("INK2_THINK_BUDGET", "1024,4096,8192,16384,32768").split(",") if x.strip()]
THINK_BUDGET_TOOLS = int(os.environ.get("INK2_THINK_BUDGET_TOOLS", "8192"))   # p75: the most with tools (0: no extra limit)
if THINK_BUDGET == [0]:
    THINK_BUDGET = []
BUDGET_WAIT = 512   # p75: tokens past the budget a reasoning may take to end its sentence
BUDGET_NOTE = "\n\nI have thought about this long enough and I have what I need, so I stop thinking here and write the answer now."
BUDGET_IDS = []
ANSWER_RESERVE = int(os.environ.get("INK2_ANSWER_RESERVE", "512"))   # p78: tokens kept for the answer at the length limit (0: off)
JSON_SCHEMA = int(os.environ.get("INK2_JSON_SCHEMA", "1"))   # p78: honour response_format (0: ignored as before)
JSON_NOTE = ("Answer with exactly one JSON value and nothing else: no code fences, no comments, no text before or after it."
             "{schema}")
JSON_RETRY = ("Your answer did not match the required JSON schema: {errors}. Answer again with only the corrected JSON, using only "
              "the keys and the types the schema gives.")


def answer_reserve(mx):
    """p78: the tokens a reply keeps for its answer: a reasoning still running at mx - this is closed"""
    return min(ANSWER_RESERVE, mx // 4) if ANSWER_RESERVE > 0 and mx >= 16 else 0


def json_mode(body):
    """p78: (schema or None, strict) when the request asks for JSON (response_format json_schema / json_object), else None"""
    rf = body.get("response_format") if JSON_SCHEMA else None
    if not isinstance(rf, dict):
        return None
    if rf.get("type") == "json_object":
        return None, False
    if rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        sc = js.get("schema") if isinstance(js, dict) else None
        return (sc if isinstance(sc, dict) else None), bool(isinstance(js, dict) and js.get("strict"))
    return None


def json_take(text):
    """p78: the JSON value in a reply's content (fences and words around it dropped), or raises ValueError"""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except ValueError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object in the answer")
    a = min(starts)
    b = t.rfind("}" if t[a] == "{" else "]")
    if b <= a:
        raise ValueError("no complete JSON value in the answer")
    return json.loads(t[a:b + 1])


_JT = {"string": str, "boolean": bool, "object": dict, "array": list}


def _is(v, ty):
    if ty == "integer":
        return isinstance(v, int) and not isinstance(v, bool) or (isinstance(v, float) and v.is_integer())
    if ty == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if ty == "null":
        return v is None
    return isinstance(v, _JT.get(ty, object))


def json_errors(v, sc, strict, path="$", out=None):
    """p78: what in v breaks schema sc (a JSON Schema subset), as short texts"""
    out = [] if out is None else out
    if not isinstance(sc, dict) or len(out) > 20:
        return out
    for key in ("anyOf", "oneOf"):
        if isinstance(sc.get(key), list) and sc[key]:
            if not any(not json_errors(v, x, strict, path) for x in sc[key]):
                out.append(f"{path} matches none of the allowed forms")
            return out
    ty = sc.get("type")
    tys = ty if isinstance(ty, list) else [ty] if ty else []
    if tys and not any(_is(v, t) for t in tys):
        out.append(f"{path} must be {' or '.join(tys)}, not {type(v).__name__ if v is not None else 'null'}")
        return out
    if "enum" in sc and v not in sc["enum"]:
        out.append(f"{path} must be one of {json.dumps(sc['enum'], ensure_ascii=False)[:200]}")
    if "const" in sc and v != sc["const"]:
        out.append(f"{path} must be {json.dumps(sc['const'], ensure_ascii=False)[:100]}")
    if isinstance(v, dict):
        props = sc.get("properties") if isinstance(sc.get("properties"), dict) else {}
        for k in sc.get("required") or []:
            if k not in v:
                out.append(f"{path} lacks the key {k!r}")
        extra_ok = sc.get("additionalProperties", not strict)
        for k, x in v.items():
            if k in props:
                json_errors(x, props[k], strict, f"{path}.{k}", out)
            elif extra_ok is False:
                out.append(f"{path} has the key {k!r}, which the schema does not declare")
            elif isinstance(extra_ok, dict):
                json_errors(x, extra_ok, strict, f"{path}.{k}", out)
    if isinstance(v, list) and isinstance(sc.get("items"), dict):
        for i, x in enumerate(v):
            json_errors(x, sc["items"], strict, f"{path}[{i}]", out)
    return out


def json_coerce(v, sc, strict):
    """p78: v with undeclared keys dropped where they are not allowed and values cast where the schema's type allows it"""
    if not isinstance(sc, dict):
        return v
    ty = sc.get("type")
    tys = ty if isinstance(ty, list) else [ty] if ty else []
    if tys and not any(_is(v, t) for t in tys):
        for t in tys:
            try:
                if t == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
                    return int(v.strip())
                if t == "integer" and isinstance(v, float) and v.is_integer():
                    return int(v)
                if t == "number" and isinstance(v, str):
                    return float(v.strip()) if "." in v or "e" in v.lower() else int(v.strip())
                if t == "string" and isinstance(v, (int, float)) and not isinstance(v, bool):
                    return str(v)
                if t == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
                    return v.strip().lower() == "true"
            except ValueError:
                pass
    if isinstance(v, dict):
        props = sc.get("properties") if isinstance(sc.get("properties"), dict) else {}
        extra_ok = sc.get("additionalProperties", not strict)
        return {k: json_coerce(x, props.get(k, extra_ok if isinstance(extra_ok, dict) else None), strict) for k, x in v.items()
                if k in props or extra_ok is not False}
    if isinstance(v, list) and isinstance(sc.get("items"), dict):
        return [json_coerce(x, sc["items"], strict) for x in v]
    return v


def json_note(mode):
    sc = mode[0]
    return JSON_NOTE.format(schema=" It must match this JSON schema, with only the keys it declares and the types it gives:\n"
                                   + json.dumps(sc, ensure_ascii=False) if sc else "")
_SENT_END = re.compile(r"(?:[.!?:;](?:[\"')\]]*)\s|\n)$")


def think_budget(effort, tools=False):
    """p75: the reasoning budget in tokens for a request's effort (a name of EFFORT or a number), at most THINK_BUDGET_TOOLS with
    tools; 0: no budget"""
    if not THINK_BUDGET:
        return 0
    num = EFFORT[effort] if isinstance(effort, str) and effort in EFFORT else float(effort if effort is not None else 0.9)
    k = 0 if num <= 0.1 else 1 if num <= 0.2 else 2 if num <= 0.7 else 3 if num <= 0.9 else 4
    b = THINK_BUDGET[min(k, len(THINK_BUDGET) - 1)]
    return min(b, THINK_BUDGET_TOOLS) if tools and THINK_BUDGET_TOOLS > 0 and b > 0 else b
Loop.TEXT_SPAN = int(os.environ.get("INK2_LOOP_TEXT", Loop.TEXT_SPAN))
Loop.PAR = int(os.environ.get("INK2_LOOP_PAR", Loop.PAR))
Loop.MASK = int(os.environ.get("INK2_LOOP_MASK", Loop.MASK))
PART = {"r": "the reasoning", "c": "the answer", "tool": "a tool call", "head": "a tool call"}
# a loop across turns (turn_loop()): the system message before the model's turn (LOOP_MODE s) or the note its reasoning
# starts with (r), and the text of a reply whose only call was the looping one again (dropped)
LOOP_TURNS = int(os.environ.get("INK2_LOOP_TURNS", "3"))
LOOP_CYCLE = int(os.environ.get("INK2_LOOP_CYCLE", "2"))   # a cycle of 2-3 steps repeated so many times
LOOP_NORM = int(os.environ.get("INK2_LOOP_NORM", "4"))     # the same call so many times, results the same but for digits
LOOP_SYSTEM2 = ("You have repeated the same tool calls ({what}) {n} times without getting anything new: the results were the "
                "same each time{why}. You are in a loop. Do not make these calls again. Use the results you already have, change "
                "the commands to get what is missing, or tell the user what is blocking you.")
_DIGITS = re.compile(r"\d+")
LOOP_DROP = int(os.environ.get("INK2_LOOP_DROP", "1"))
LOOP_MODE = os.environ.get("INK2_LOOP_MODE", "s")   # where the note goes: s a system message, r the reasoning, sr both
LOOP_SYSTEM = os.environ.get("INK2_LOOP_SYSTEM") or (
    "You have called {what} with exactly the same arguments {n} times in a row and got the same result each time: you are in a "
    "loop. Do not make that call again. Use the result you already have, change the command to get what is missing, or tell the "
    "user what is blocking you.")
LOOP_NOTE = os.environ.get("INK2_LOOP_NOTE") or (
    "I have already run {what} with exactly these arguments {n} times in a row, and the result was the same every time. "
    "Running it again will not tell me anything new. I will use what the result already shows, change the call to get what "
    "is missing, or tell the user what is blocking me.\n\n")
LOOP_STOP = ("[ink2_server] I stopped here: I was about to run {what} with the same arguments again ({n} times already, the same "
             "result each time). Tell me how to go on.")


def _canon_call(name, args):
    return str(name), _tojson(args, sort_keys=True, separators=(",", ":"))


def turn_loop(messages):
    """(n, calls) when the conversation ends in n >= LOOP_TURNS steps back to back that are the same: an assistant
    message's tool calls (name and arguments as canonical JSON, calls in order) and the tool messages after it (their contents,
    in order); calls = the step's (name, arguments) pairs. Else None (and always when the last message is not a tool result)."""
    if LOOP_TURNS <= 0 or not messages or messages[-1].get("role") != "tool":
        return None
    steps, i = [], len(messages)
    while i > 0:
        j = i
        while j > 0 and messages[j - 1].get("role") == "tool":
            j -= 1
        a = messages[j - 1] if 0 < j < i else {}
        if a.get("role") != "assistant" or not a.get("tool_calls"):
            break
        calls = tuple(_canon_call((tc.get("function") or {}).get("name"), _args(tc.get("function") or {})) for tc in a["tool_calls"])
        res = tuple(m.get("content") if isinstance(m.get("content"), str) else _tojson(m.get("content"), sort_keys=True)
                    for m in messages[j:i])
        if steps and (calls, res) != steps[0]:
            break
        steps.append((calls, res))
        i = j - 1
    if len(steps) >= LOOP_TURNS:
        return len(steps), steps[0][0]
    return turn_loop2(messages)


def turn_loop2(messages):
    """(n, calls, why) for a loop turn_loop() does not see: the last LOOP_CYCLE x L steps a cycle of L = 2 or 3 steps with the same
    calls and results (why ""), or the last >= LOOP_NORM steps the same call whose results differ only in digits (why " but for
    numbers such as times or ids"); calls = every call of the loop. Else None."""
    st, i = [], len(messages)
    while i > 0 and len(st) < 12:
        j = i
        while j > 0 and messages[j - 1].get("role") == "tool":
            j -= 1
        a = messages[j - 1] if 0 < j < i else {}
        if a.get("role") != "assistant" or not a.get("tool_calls"):
            break
        calls = tuple(_canon_call((tc.get("function") or {}).get("name"), _args(tc.get("function") or {})) for tc in a["tool_calls"])
        res = tuple(m.get("content") if isinstance(m.get("content"), str) else _tojson(m.get("content"), sort_keys=True)
                    for m in messages[j:i])
        st.append((calls, res))
        i = j - 1
    for L in (2, 3) if LOOP_CYCLE > 1 else ():
        need = L * LOOP_CYCLE
        if len(st) >= need and len(set(st[:L])) == L and all(st[k] == st[k - L] for k in range(L, need)):
            return need, tuple(dict.fromkeys(c for calls, _ in st[:L] for c in calls)), ""
    if LOOP_NORM > 1 and len(st) >= LOOP_NORM:
        key = (st[0][0], tuple(_DIGITS.sub("#", r) for r in st[0][1]))
        if all((x[0], tuple(_DIGITS.sub("#", r) for r in x[1])) == key for x in st[:LOOP_NORM]):
            return LOOP_NORM, st[0][0], " but for numbers such as times or ids"
    return None


class ClientDisconnected(Exception):
    pass


# Loops at tool calls: greedy decoding is the classic cause (the model's own setting is T 1.0), copies of a step in
# the prompt make the next copy likelier (DITTO; DeLoop, Feedback That Backfires: one line instead of the copies, never nothing)
LOOP_RESAMPLE = int(os.environ.get("INK2_LOOP_RESAMPLE", "1"))   # 0 greedy; 1 the loop's step sampled, with the note; 2 sampled
LOOP_SEED = int(os.environ.get("INK2_LOOP_SEED", "20261130"))     # without the note first, the note when the looping call comes
LOOP_MINP = int(os.environ.get("INK2_LOOP_MINP", "50"))   # min-p of the loop's step in thousandths (1 Dec): with nothing cut the
#   model wrote stray tokens into calls (another script in the middle of a word, made-up JSON keys); 0.05 cuts that tail
LOOP_COLLAPSE = int(os.environ.get("INK2_LOOP_COLLAPSE", "1"))   # repeated steps in the prompt: the first as it was, then a line
LOOP_SIG = int(os.environ.get("INK2_LOOP_SIG", "4"))   # the same (tool, args, result) masked so many times in a turn (0: off)
LOOP_CYCLE_MAX = int(os.environ.get("INK2_LOOP_CYCLE_MAX", "5"))   # cycles of 2 .. so many steps (p67: 2-3, exact)
THINK_ONCE = int(os.environ.get("INK2_THINK_ONCE", "1"))   # one reasoning budget a step; after a forced close no new reasoning
LOOP_BAN = int(os.environ.get("INK2_LOOP_BAN", "1"))   # the looping call cannot be written again (else dropped, as p62)
LOOP_USER = int(os.environ.get("INK2_LOOP_USER", "1"))   # a loop that goes on after the note gets a user message too
LOOP_LAST = int(os.environ.get("INK2_LOOP_LAST", "0"))   # this many copies (or 3 rounds of a cycle): a step without tools (0: off;
#   off since 1 Dec: on a loop of 10 copies it banned the edit the model was about to write, and the step ended in text)
LOOP_LAST_ROUNDS = 3
TOOL_ERROR = int(os.environ.get("INK2_TOOL_ERROR", "0"))   # 1: tool errors as <|content_tool_error|> (off until measured on the model)
LENIENT = int(os.environ.get("INK2_LENIENT", "1"))   # calls written in other forms are read as calls too
BAN_MAX = 16   # rewinds a reply may make (a token banned where the model wrote it); then the bans stop for that reply
BAN = {"ok": True}   # the engine knows "ban"; False once it wrote a token it was told not to
LOOP_USER_MSG = os.environ.get("INK2_LOOP_USER_MSG") or (
    "Potential loop detected: {what} has now been run {n} times and the result has not changed. Stop repeating it. Use what "
    "the results already show, try a clearly different approach, or tell me what is blocking you.")
LOOP_LAST_NOTE = (" Tools are not available for this step: write your answer to the user now, with what you have found so far "
                  "and what is blocking you.")
SAME_REASONING = "(The same reasoning as in my previous step.)"
CLEARED = "[Old tool result content cleared]"   # OpenCode's text for a result it compacted away
_SIG_MASKS = [(re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uuid>"),
              (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"), "<time>"),
              (re.compile(r"\b0x[0-9a-f]+\b|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,}\b", re.I), "<hex>"),
              (re.compile(r"\d+"), "#")]


def sig_mask(s):
    """s with uuids, ISO times, hex numbers and digits as placeholders (a call's or a result's signature)"""
    for rx, rep in _SIG_MASKS:
        s = rx.sub(rep, s)
    return s


def _content_str(m):
    c = m.get("content")
    return c if isinstance(c, str) else _tojson(c, sort_keys=True)


def _steps(messages):
    """the conversation's agent steps (a, end, calls, results): an assistant message with tool calls at a, its tool
    messages up to end; calls its (name, canonical arguments), results the tool messages' contents"""
    out, i, n = [], 0, len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                j += 1
            calls = tuple(_canon_call((tc.get("function") or {}).get("name"), _args(tc.get("function") or {})) for tc in m["tool_calls"])
            out.append((i, j, calls, tuple(_content_str(x) for x in messages[i + 1:j])))
            i = j
        else:
            i += 1
    return out


def loop_of(messages):
    """the loop the conversation ends in, or None. A dict: kind "same" (p62: n steps back to back with the same calls and
    results), "cycle" (p67, now of 2 .. LOOP_CYCLE_MAX steps and also when the copies differ only in masked numbers), "norm"
    (p67: the same calls n times, results the same but for masked numbers), "sig" (the newest step's call with the same masked
    arguments and result n >= LOOP_SIG times in the turn, other calls between); calls = the calls of the loop (banned, LOOP_BAN),
    why = LOOP_SYSTEM2's (None: LOOP_SYSTEM), first = the n at which it is first seen (more: the note did not help, LOOP_USER),
    last = the step goes without tools (LOOP_LAST)."""
    if LOOP_TURNS <= 0 or not messages or messages[-1].get("role") != "tool":
        return None
    st = _steps(messages)
    if not st or st[-1][1] != len(messages):
        return None
    chain = [st[-1]]   # the steps back to back at the end, newest first
    for s in reversed(st[:-1]):
        if s[1] != chain[-1][0]:
            break
        chain.append(s)
    ex = [(c, r) for _, _, c, r in chain]
    mk = [(tuple((n, sig_mask(a)) for n, a in c), tuple(sig_mask(x) for x in r)) for c, r in ex]
    last = lambda n: LOOP_LAST > 0 and n >= LOOP_LAST   # noqa: E731
    run = 1
    while run < len(ex) and ex[run] == ex[0]:
        run += 1
    if run >= LOOP_TURNS:
        return {"kind": "same", "n": run, "first": LOOP_TURNS, "calls": ex[0][0], "why": None, "last": last(run)}
    for L in range(2, max(LOOP_CYCLE_MAX, 3) + 1) if LOOP_CYCLE > 1 else ():
        if len(mk) < L * LOOP_CYCLE or len(set(mk[:L])) < 2:
            continue
        k = L
        while k < len(mk) and mk[k] == mk[k - L]:
            k += 1
        rounds = k // L
        if rounds >= LOOP_CYCLE:
            exact = all(ex[i] == ex[i - L] for i in range(L, rounds * L))
            return {"kind": "cycle", "n": rounds * L, "first": LOOP_CYCLE * L, "rounds": rounds,
                    "calls": tuple(dict.fromkeys(c for cs, _ in ex[:L] for c in cs)),
                    "why": "" if exact else " but for numbers such as times or ids",
                    "last": LOOP_LAST > 0 and rounds >= LOOP_LAST_ROUNDS}
    if LOOP_NORM > 1:
        k = 1
        while k < len(ex) and ex[k][0] == ex[0][0] and mk[k][1] == mk[0][1]:
            k += 1
        if k >= LOOP_NORM:
            return {"kind": "norm", "n": k, "first": LOOP_NORM, "calls": ex[0][0], "why": " but for numbers such as times or ids",
                    "last": last(k)}
    if LOOP_SIG > 1:
        # the arguments as they are: with digits masked too, a progress note (todowrite's "23/23", a log's line) and a build
        # after edits were "loops" in the OpenCode DB of 30 Nov; a result OpenCode cleared (compaction) says nothing
        u = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        keys = lambda s: [((n, a), sig_mask(r)) if r != CLEARED else None for (n, a), r in zip(s[2], s[3])]   # noqa: E731
        cnt = collections.Counter(k for s in st if s[0] > u for k in set(keys(s)) if k)
        hot = [(c, cnt[k]) for c, k in zip(st[-1][2], keys(st[-1])) if k and cnt[k] >= LOOP_SIG]
        if hot:
            n = max(x for _, x in hot)
            return {"kind": "sig", "n": n, "first": LOOP_SIG, "calls": tuple(c for c, _ in hot),
                    "why": " (with other calls in between)", "last": False}   # not back to back: no step without tools
    return None


def _call_text(name, args):
    """a call in a collapsed line: NAME key="value" ..., values cut at 120 characters"""
    try:
        a = json.loads(args)
    except ValueError:
        a = {}
    out = []
    for k in sorted(a) if isinstance(a, dict) else ():
        v = a[k] if isinstance(a[k], str) else _tojson(a[k])
        v = " ".join(v.split())
        out.append(f"{k}={_tojson(v[:117] + '...' if len(v) > 120 else v)}")
    return " ".join([str(name)] + out)


def collapse(messages):
    """INK2_LOOP_COLLAPSE: the conversation with its loops collapsed, (messages, steps collapsed, reasonings collapsed).
    In a run of back-to-back steps the same calls with the same results (p62's 3 or more), or a block of 2 .. LOOP_CYCLE_MAX
    steps repeated (p67's 2 copies or more), the first copy stays as it was and the others become one system line, e.g.
    "(bash command="..." repeated 4 more times, result unchanged)" (their reasoning goes with them); an assistant's reasoning
    the same as its previous step's (200 characters or more) becomes SAME_REASONING. Only exact copies: a function of the
    messages alone, so a conversation's next request collapses it the same way (the engine's cache holds)."""
    st = _steps(messages)
    drop, lines = set(), {}
    need1 = LOOP_TURNS if LOOP_TURNS > 0 else 3
    i = 0
    while i < len(st):
        j = i + 1
        while j < len(st) and st[j][0] == st[j - 1][1]:
            j += 1
        ch, k = st[i:j], 0
        while k < len(ch):
            step = 1
            for L in range(1, max(LOOP_CYCLE_MAX, 1) + 1):
                if k + 2 * L > len(ch):
                    break
                blk = [(s[2], s[3]) for s in ch[k:k + L]]
                if L > 1 and (LOOP_CYCLE <= 1 or len(set(blk)) < 2):
                    continue
                r = 1
                while k + (r + 1) * L <= len(ch) and [(s[2], s[3]) for s in ch[k + r * L:k + (r + 1) * L]] == blk:
                    r += 1
                if r >= max(need1 if L == 1 else LOOP_CYCLE, 2):
                    for s in ch[k + L:k + r * L]:
                        drop.update(range(s[0], s[1]))
                    what = "; ".join(_call_text(n, a) for cs, _ in blk for n, a in cs)
                    more = f"{r - 1} more time" + ("s" if r != 2 else "")
                    lines[ch[k + L][0]] = (f"({what} repeated {more}, result unchanged)" if L == 1 else
                                           f"(the steps {what} repeated {more}, results unchanged)")
                    step = r * L
                    break
            k += step
        i = j
    out, prev, n_reason = [], None, 0
    for idx, m in enumerate(messages):
        if idx in lines:
            out.append({"role": "system", "content": lines[idx]})
        if idx in drop:
            continue
        if m.get("role") == "user":
            prev = None
        elif m.get("role") == "assistant":
            rc = m.get("reasoning_content")
            if rc and rc == prev and len(rc) >= 200:
                m = dict(m, reasoning_content=SAME_REASONING)
                n_reason += 1
            if rc:
                prev = rc
        out.append(m)
    return out, sum(1 for s in st if s[0] in drop), n_reason


NAME_FIRST = {}   # a tool name -> its first token (what the model writes after <|message_model|> to start a call)


def name_first(tools):
    """the first tokens of the request's tool names (LOOP_LAST bans them where a call would start)"""
    out = set()
    for t in tools or []:
        name = (t.get("function", t) if isinstance(t, dict) else {}).get("name")
        if not name:
            continue
        if name not in NAME_FIRST:
            with TOKENS.lock:   # one user of ink2_tok's pipe at a time
                ids = [i for i in TOKENS.raw(str(name)) if i not in SPECIAL]
            NAME_FIRST[name] = ids[0] if ids else None
        if NAME_FIRST[name] is not None:
            out.add(NAME_FIRST[name])
    return out


_XML_INVOKE = re.compile(r'<invoke\s+name=(["\'])([^"\'<>]*)\1\s*>(.*?)</invoke>', re.S)
_XML_PARAM = re.compile(r'<parameter\s+name=(["\'])([^"\'<>]*)\1(?:\s+string=(["\'])(true|false)\3)?\s*>(.*?)</parameter>'
                        r'(?=\s*(?:<parameter\s|$))', re.S)


def xml_calls(text, tools):
    """(LENIENT, Basalt's docs/models/inkling2.md): calls written in an answer as <invoke name="X"><parameter name="p">v
    </parameter></invoke> (bare or in <tool_call> / <function_calls>) that name one of the request's tools, outside code
    (fences and backticks); a parameter is the raw string with string="true" or for a string in the tool's schema, else JSON
    when it reads as JSON. [(name, args)]"""
    if "<invoke" not in text:
        return []
    schema = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if fn.get("name"):
            schema[fn["name"]] = ((fn.get("parameters") or {}).get("properties") or {})
    plain = re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?(?:```|$)", "", text, flags=re.S))
    out = []
    for m in _XML_INVOKE.finditer(plain):
        name = m.group(2)
        if name not in schema:
            continue
        args = {}
        for p in _XML_PARAM.finditer(m.group(3).strip()):
            key, flag, v = p.group(2), p.group(4), p.group(5)
            if flag == "true" or (flag is None and (schema[name].get(key) or {}).get("type") == "string"):
                args[key] = v
            else:
                try:
                    args[key] = json.loads(v)
                except ValueError:
                    args[key] = v
        out.append((name, args))
    return out


def _canon_val(val):
    """a ("tool", val) event's call as _canon_call() gives it (None when its arguments are no JSON)"""
    try:
        return _canon_call(val["name"], json.loads(val["arguments"]))
    except (ValueError, KeyError, TypeError):
        return None


def _call_start(out):
    """where the tool call that out ends in begins (its <|message_model|>), or None"""
    j = next((i for i in range(len(out) - 1, -1, -1) if out[i] == T_TOOL), None)
    if j is None:
        return None
    return next((i for i in range(j - 1, -1, -1) if out[i] == T_MODEL), None)



def reply(ids, mx, req, service, on_part=None, mode="c", stream_names=(), budget=0, tools=False, reserve=0, ban_calls=(), no_tools=(),
          abort_calls=False):
    """ban_calls (canonical (name, arguments)): a call the model writes in full that is one of them is taken back to the token
    after its <|message_model|>, and that token (the name's first) is banned there (the engine's "ban": the first token of a
    request); with abort_calls the reply ends there instead (tot["aborted"]). no_tools (the tokens a declared tool's name starts
    with): no tool call in this reply, every token that would start one is banned where the model writes it. With THINK_ONCE a
    reasoning closed by the server (a loop cut, the budget, the answer reserve) gets no new one in this reply
    (<|content_thinking|> banned) and the budget counts all of the reply's reasoning. A ban where the model wrote the token is
    the same as a mask on every row from there on (greedy, or sampled with the engine's noise by position), and it never meets a
    draft: the banned row is a request's first. An engine that does not know "ban" writes the token again: BAN["ok"] goes False
    and the bans stop (the looping call is dropped as before).
    The engine's reply to the prompt ids, at most mx tokens: (tokens, totals, stopped). Each token's parts go to
    on_part(kind, val) as they come ("r" reasoning, "c" content, "tool" a call). A loop in the reasoning (Loop) stops
    the engine; the reasoning is kept up to the end of the block's first copy, closed by NUDGE, and the model writes its
    answer (<|end_message|><|message_model|><|content_text|>): the engine reads the kept part again from the prompt's
    snapshot (from the start when over ~3,000 tokens were written) and goes on. A second loop ends the reply (stopped), and
    so does a loop in the answer (kept up to its first copy) or in a tool call (the call is dropped).
    mode: the part the prompt ends in ("r" when it ends inside a reasoning). service() checks the client and
    sends keepalives while the native socket is active. p75: budget > 0 closes a reasoning part that
    exceeds its token budget at the next sentence end, then the model writes its answer."""
    parts, guard, out = Parts(stream_names), Loop(), []
    said = False   # p77: the reply has text or a tool call
    r_n, bud = 0, False   # p75: tokens of the current reasoning part; a budget cut asked
    parts.mode = mode
    tot = {"cached": None, "read_s": 0.0, "write_s": 0.0, "drafted": 0, "accepted": 0, "cuts": 0, "bans": 0}
    hidden = []   # (start, end) in out of the system messages the engine reads and the client never gets
    no_think = False      # THINK_ONCE, after the server closed a reasoning
    ban_at, ban_next = {}, None   # position in out -> the tokens banned there; the bans of the next engine request

    def shown(stopped, why=None):   # what the client gets; tot["held"]: all the engine holds
        tot["held"], tot["loop_end"] = list(out), why if stopped else None
        if not hidden:
            return out, tot, stopped
        cut = set(i for a, b in hidden for i in range(a, b))
        return [t for i, t in enumerate(out) if i not in cut], tot, stopped

    def banned(t):   # may the model not write t at len(out)?
        if not BAN["ok"] or tot["bans"] >= BAN_MAX:
            return False
        if no_think and t == T_THINK:
            return True
        return bool(no_tools) and (t == T_TOOL or (out and out[-1] == T_MODEL and t not in SPECIAL and t != EOS))
    req = dict(req)
    while True:
        t_req, t_first, final, keep, rewind, read = time.time(), None, None, None, None, None
        r = dict(req, tokens=ids + out, max=mx - len(out), stream=1)
        if ban_next:
            r["ban"] = sorted(ban_next)
        lines = engine_lines(r, service)
        req.pop("forget", None)
        first = bool(ban_next)
        try:
            for msg in lines:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                if "t" in msg:
                    t_first = t_first or time.time()
                    for t in msg["t"]:
                        if first and t in ban_next:   # the engine does not know "ban": the bans stop
                            BAN["ok"] = False
                            print("ink2_server: the engine does not know \"ban\": token bans off", file=sys.stderr, flush=True)
                        first = False
                        if banned(t):   # back to here, t banned here
                            rewind = (len(out), {t} | (set(no_tools) if no_tools and t != T_THINK else set()), "a token")
                            break
                        out.append(t)
                        evs = parts.feed([t])
                        if ban_calls and (abort_calls or (BAN["ok"] and tot["bans"] < BAN_MAX)):   # the looping call written in full
                            hit = next((v for k, v in evs if k == "tool" and _canon_val(v) in ban_calls), None)
                            if hit and abort_calls:
                                tot["aborted"] = hit["name"]
                                return shown(False)
                            k0 = _call_start(out) if hit else None
                            if hit and k0 is not None and k0 + 1 < len(out):
                                rewind = (k0 + 1, {out[k0 + 1]}, "the call " + hit["name"])
                                break
                        said = said or any(k in ("tool", "tool_end") or (k == "c" and v.strip()) for k, v in evs)
                        if on_part:
                            for kind, val in evs:
                                on_part(kind, val)
                        raw = b"" if parts.mode in ("r", "c") or t in SPECIAL or t >= len(TOKS) else token_bytes(t)
                        keep = guard.step(parts.mode, evs, len(out), raw)
                        if keep is not None:
                            break
                        r_n = r_n + 1 if parts.mode == "r" else (r_n if THINK_ONCE else 0)   # p75; one budget a reply
                        if (budget and parts.mode == "r" and r_n >= budget and not tot.get("budget")
                                and (r_n >= budget + BUDGET_WAIT or _SENT_END.search(guard.text[-8:]))):
                            keep, bud = len(out), True
                            break
                        if (reserve and parts.mode == "r" and len(out) >= mx - reserve and not tot.get("reserve")   # p78
                                and (len(out) >= mx - reserve + reserve // 4 or _SENT_END.search(guard.text[-8:]))):
                            keep, bud = len(out), True
                            tot["reserve"] = 1
                            break
                    STATE["n_decoded"], STATE["part"] = len(out), parts.mode
                    if keep is not None or rewind is not None:
                        break
                elif "read" in msg:   # p85: the read's numbers before the first token
                    read = msg["read"]
                elif "tokens" in msg:
                    final = msg
        finally:
            lines.close()   # a cut or a client that left: the engine stops at its next write
        ban_next = None
        if final is not None:
            if tot["cached"] is None:
                tot["cached"] = final.get("cached", 0)
                tot["back"], tot["ckpts"] = final.get("back"), final.get("ckpts")
            for k in ("read_s", "write_s", "drafted", "accepted"):
                tot[k] += final.get(k, 0)
        elif keep is None and rewind is None:
            raise RuntimeError("the engine closed without an answer")
        else:   # the cut run sends no totals: the read's from its first line (p85; issue #45: a cut reply said cached 0, the turn
            # after a long answer looked read from the start), its times from here; an engine without that line: the expected prefix
            if tot["cached"] is None:
                tot["cached"] = read["cached"] if read else predict_cache(ids)
                if read:
                    tot["back"], tot["ckpts"] = read.get("back"), read.get("ckpts")
            tot["read_s"] += read["read_s"] if read else (t_first or t_req) - t_req
            tot["write_s"] += time.time() - (t_first or t_req)
        if rewind is not None:   # the engine writes on from pos with the banned tokens left out there
            pos, toks, why = rewind
            if pos < len(out):   # a call taken back: the parts and the guard as they were after its <|message_model|>
                out = out[:pos]
                parts, guard = Parts(stream_names), Loop()
                parts.mode = "head"
            ban_next = ban_at.setdefault(pos, set())
            ban_next |= toks
            tot["bans"] += 1
            print(f"ink2_server: a ban ({why}) at {pos}: tokens {sorted(ban_next)[:6]}{' ...' if len(ban_next) > 6 else ''}",
                  file=sys.stderr, flush=True)
            continue
        if keep is None:
            evs = parts.finish()   # a whole call without its <|end_message|>
            said = said or bool(evs)
            if on_part:
                for kind, val in evs:
                    on_part(kind, val)
            parts.require_closed_tool(token_limit=len(out) >= mx and out[-1] != EOS)
            if EMPTY_STEP and tools and not said and out and out[-1] == EOS:   # p77: an agent's step that would stop without a word
                if tot.get("empty_retry"):
                    return shown(True, EMPTY_STOP)
                base = out[:-1] if out[-2:-1] == [T_END] else out[:-1] + [T_END]
                note = tokenize("<|message_system|><|content_text|>" + EMPTY_NOTE + "<|end_message|>")
                if len(base) + len(note) + 64 < mx:
                    tail = b"".join(token_bytes(t) for t in base[-48:] if t not in SPECIAL and t < len(TOKS)).decode("utf-8", "replace")
                    m = _INTENT.findall(tail)
                    intent = repr(tail[tail.lower().rfind(m[-1].lower()):][:80]) if m else "-"
                    print(f"ink2_server: a step without text or a tool call ({intent}): the model writes on after a system message", file=sys.stderr, flush=True)
                    tot["empty_retry"] = 1
                    out = base
                    hidden.append((len(out), len(out) + len(note)))
                    out += note
                    parts, guard, r_n = Parts(stream_names), Loop(), 0
                    continue
            return shown(False)
        if bud:   # p75: the reasoning over its budget, closed at a sentence end; not a loop cut
            bud = False
            tot["budget"] = r_n
            if tot.get("reserve") == 1:   # p78: the length limit's reserve, not the effort's budget
                tot["reserve"] = 2
                print(f"ink2_server: the reasoning reached the reply's length limit ({len(out)} of {mx} tokens): closed, {mx - len(out)} left for the answer", file=sys.stderr, flush=True)
            if not BUDGET_IDS:
                BUDGET_IDS.extend(i for i in tokenize(BUDGET_NOTE) if i not in SPECIAL)
            forced = BUDGET_IDS + [T_END, T_MODEL, T_TEXT]
            if tot.get("reserve") != 2:   # p78
                print(f"ink2_server: the reasoning reached its budget ({r_n} tokens, limit {budget}): closed, the model writes its answer",
                  file=sys.stderr, flush=True)
            if len(out) + len(forced) >= mx:
                return shown(False)
            evs = parts.feed(forced)
            if on_part:
                for kind, val in evs:
                    on_part(kind, val)
            out += forced
            guard, r_n = Loop(), 0
            no_think = bool(THINK_ONCE)   # no new reasoning in this reply
            continue
        tot["cuts"] += 1
        start, p = guard.hit
        print(f"ink2_server: a loop in {PART[guard.mode]} (copies x characters, tokens cut / written): {(guard.checked - start) / p:.1f} x {p}, "
              f"{len(out) - keep} / {len(out)}", file=sys.stderr, flush=True)
        if guard.mode in ("tool", "head"):   # cut where the call began; once a reply, the model writes on after a note
            if parts.arguments and parts.arguments.started:
                raise ValueError("the loop guard stopped an incomplete streamed tool call")
            at = guard.ends[0][1]
            k = next((i for i in range(min(at, len(out) - 1), -1, -1) if out[i] == T_MODEL), at)
            j = next((i for i in range(k + 1, len(out)) if out[i] == T_TOOL), len(out))
            what = "".join(TOKS[t] if t not in SPECIAL and t < len(TOKS) else "" for t in out[k + 1:j]).strip()[:64] or "a tool"
            print(f"ink2_server: a loop in a tool call {what}: it began {guard.text[:240]!r}", file=sys.stderr, flush=True)
            out = out[:k]
            if not LOOP_CALL:   # as before: the call dropped
                return shown(True)
            note = tokenize("<|message_system|><|content_text|>" + CALL_NOTE.format(what=what) + "<|end_message|>")
            if tot.get("call_retry") or len(out) + len(note) + 64 >= mx:
                return shown(True, CALL_STOP.format(what=what))
            tot["call_retry"] = what
            print(f"ink2_server: the call {what} cut, the model writes on after a system message", file=sys.stderr, flush=True)
            hidden.append((len(out), len(out) + len(note)))
            out += note
            parts, guard = Parts(stream_names), Loop()
            continue
        out = out[:keep]
        if guard.mode != "r":
            parts.require_closed_tool()
            return shown(True)
        if not NUDGE_IDS:
            NUDGE_IDS.extend(i for i in tokenize(NUDGE) if i not in SPECIAL)
        forced = NUDGE_IDS + [T_END, T_MODEL, T_TEXT]
        if tot["cuts"] - bool(tot.get("call_retry")) > 1 or len(out) + len(forced) >= mx:   # a cut call does not count
            return shown(True, LOOP_END)
        evs = parts.feed(forced)
        if on_part:
            for kind, val in evs:
                on_part(kind, val)
        out += forced
        guard = Loop()
        no_think = bool(THINK_ONCE)


def engine_lines(req, service):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(POLL_SECONDS)
        service()
        s.connect(A.sock)
        pending = memoryview((json.dumps(req) + "\n").encode())
        idle_deadline = time.monotonic() + ENGINE_SECONDS
        while pending:
            service()
            if time.monotonic() >= idle_deadline:
                raise TimeoutError("the engine stopped reading the prompt")
            try:
                sent = s.send(pending)
            except TimeoutError:
                continue
            if not sent:
                raise ConnectionError("the engine closed while receiving the prompt")
            pending = pending[sent:]
            idle_deadline = time.monotonic() + ENGINE_SECONDS
        WATCH.engine(req)   # /watch
        buf = b""
        while True:
            service()
            if time.monotonic() >= idle_deadline:
                raise TimeoutError("the engine stopped sending data")
            try:
                c = s.recv(1 << 16)
            except TimeoutError:
                continue
            if not c:
                break
            idle_deadline = time.monotonic() + ENGINE_SECONDS
            buf += c
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    msg = json.loads(line)
                    if "t" in msg:
                        WATCH.toks(msg["t"])   # /watch
                    yield msg


def _watch_text(content):
    """/watch: a message's content as text (its text parts; a picture as [picture])."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                kind = str(p.get("type") or "")
                out.append(p.get("text") or "" if "text" in kind else "[picture]" if "image" in kind else f"[{kind}]")
            elif isinstance(p, str):
                out.append(p)
        return "".join(out)
    return "" if content is None else json.dumps(content, ensure_ascii=False)


_WATCH_KIND = {k: v for k, v in {T_THINK: "r", T_TEXT: "c", T_TOOL: "tool", T_MODEL: "h", T_END: "h", T_ERR: "tool"}.items()
               if k is not None}


class Watch:
    """/watch (see WATCH_KEEP). A request's record: "in" (what it got), "segs" ([kind, [text, ...], characters], kind "r"
    reasoning, "c" answer, "h" a message's head (a call's tool name), "tool" a call's arguments, "sp" a special token, "s" tokens
    the server put in, "x" a cut) and its numbers. Every method swallows its own errors."""

    def __init__(self):
        self.mutex = threading.Lock()
        self.recs = collections.deque(maxlen=WATCH_KEEP)
        self.cur, self.seq = None, 0

    def begin(self, body, msgs, n_ids):
        self.cur = None
        try:
            last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
            new, room = [], WATCH_IN
            for i, m in enumerate(msgs):
                role = m.get("role")
                if i <= last or role in ("system", "developer"):
                    continue
                text = _watch_text(m.get("content"))
                keep = min(len(text), WATCH_MSG, max(room, 0))
                item = {"role": role, "text": text[:keep], "chars": len(text)}
                if role == "tool":
                    item["name"] = m.get("name") or call_name(msgs, i)
                new.append(item)
                room -= keep
            calls = [(c.get("function") or {}).get("name") for c in (msgs[last].get("tool_calls") or [])] if last >= 0 else []
            tools = body.get("tools") or []
            got = {"messages": len(msgs), "new": new, "after_answer": last >= 0, "calls": calls,
                   "system_chars": sum(len(_watch_text(m.get("content"))) for m in msgs if m.get("role") in ("system", "developer")),
                   "tools": len(tools), "tool_names": [(t.get("function") or {}).get("name") for t in tools[:40] if isinstance(t, dict)],
                   "effort": effort_of(body), "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
                   "stream": bool(body.get("stream"))}
            with self.mutex:
                self.seq += 1
                rec = {"id": self.seq, "t0": time.time(), "t1": None, "t_first": None, "prompt": n_ids, "in": got, "segs": [],
                       "n": 0, "drop": 0, "n_tok": 0, "finish": None, "timings": None, "kind": "c", "base": None, "wrote": [],
                       "dec": codecs.getincrementaldecoder("utf-8")(errors="replace")}
                self.recs.append(rec)
            self.cur = rec
        except Exception:
            pass

    def _add(self, rec, kind, text):   # under the mutex
        if not text:
            return
        segs = rec["segs"]
        if segs and segs[-1][0] == kind:
            segs[-1][1].append(text)
            segs[-1][2] += len(text)
        else:
            segs.append([kind, [text], len(text)])
        rec["n"] += len(text)
        while rec["n"] - rec["drop"] > WATCH_OUT and len(segs) > 1:
            rec["drop"] += segs.pop(0)[2]
        if rec["n"] - rec["drop"] > 2 * WATCH_OUT:   # one part over the limit: its head goes
            s = "".join(segs[0][1])
            cut = len(s) - WATCH_OUT
            segs[0][1], segs[0][2] = [s[cut:]], len(s) - cut
            rec["drop"] += cut

    def _text(self, rec, ids, kind=None):   # under the mutex
        for t in ids:
            if t in SPECIAL or t == EOS:
                self._add(rec, kind or rec["kind"], rec["dec"].decode(b"", final=True))
                self._add(rec, "sp", TOKS[t] if t < len(TOKS) else f"<{t}>")
                rec["kind"] = _WATCH_KIND.get(t, rec["kind"])
            elif 0 <= t < len(TOKS):
                self._add(rec, kind or rec["kind"], rec["dec"].decode(token_bytes(t)))
            else:
                self._add(rec, kind or rec["kind"], f"<{t}>")

    def engine(self, req):
        """An engine pass begins: against the last pass (its prompt + what it wrote), what the server cut and put in."""
        rec = self.cur
        if rec is None:
            return
        try:
            toks = req.get("tokens") or []
            with self.mutex:
                base, wrote = rec["base"], rec["wrote"]
                if base is None:   # the first pass: the part the prompt ends in
                    for t in reversed(toks[-64:]):
                        if t in _WATCH_KIND:
                            rec["kind"] = _WATCH_KIND[t]
                            break
                else:
                    k, m = base, min(len(toks), base + len(wrote))
                    while k < m and toks[k] == wrote[k - base]:
                        k += 1
                    cut = base + len(wrote) - k
                    if cut > 0:
                        self._add(rec, "x", f" [the server cut {cut} tokens] ")
                    if len(toks) > k:
                        self._text(rec, toks[k:], "s")
                    if cut <= 0 and len(toks) <= k:
                        self._add(rec, "x", " [the engine writes on] ")
                rec["base"], rec["wrote"] = len(toks), []
        except Exception:
            pass

    def toks(self, ids):
        rec = self.cur
        if rec is None:
            return
        try:
            with self.mutex:
                if rec["t_first"] is None:
                    rec["t_first"] = time.time()
                rec["wrote"].extend(ids)
                rec["n_tok"] += len(ids)
                self._text(rec, ids)
        except Exception:
            pass

    def end(self, finish, timings):
        rec = self.cur
        if rec is None:
            return
        try:
            with self.mutex:
                rec.update(t1=time.time(), finish=finish, timings=timings, wrote=[])
        except Exception:
            pass

    def close(self):   # the request is over (also when it failed or its client left)
        rec, self.cur = self.cur, None
        if rec is None:
            return
        try:
            with self.mutex:
                if rec["t1"] is None:
                    rec.update(t1=time.time(), finish="interrupted", wrote=[])
        except Exception:
            pass

    def view(self, path):
        try:
            q = dict(p.split("=", 1) for p in (path.split("?", 1)[1] if "?" in path else "").split("&") if "=" in p)
            want, od, rep = int(q.get("id", 0)), int(q.get("od", 0)), int(q.get("rep", 0))
            st = STATE
            live = {k: st.get(k) for k in ("busy", "n_prompt", "n_decoded", "part", "t_start", "requests", "tokens_out",
                                            "n_cache", "n_total")}
            if st.get("busy") and not st.get("n_decoded") and st.get("n_total") is not None:   # as /slots says it
                live["read_est"] = read_estimate(st.get("n_cache") or 0, st["n_total"], time.time() - st["t_start"])
            out = []
            with self.mutex:
                for rec in self.recs:
                    if rec["id"] < want:
                        continue
                    start = max(od if rec["id"] == want else 0, rec["drop"], rec["n"] - rep if rep else 0)
                    segs, pos = [], rec["drop"]
                    for kind, parts, n in rec["segs"]:
                        if pos + n > start:
                            segs.append([kind, "".join(parts)[max(0, start - pos):]])
                        pos += n
                    item = {k: rec[k] for k in ("id", "t0", "t1", "t_first", "prompt", "n_tok", "finish", "timings")}
                    item.update(od=start, len=rec["n"], out=segs)
                    if rec["id"] != want:
                        item["in"] = rec["in"]
                    out.append(item)
            return {"server": "ink2_server", "alias": A.alias, "ctx": A.ctx, "now": time.time(), "live": live, "reqs": out}
        except Exception as ex:
            return {"error": str(ex)}


WATCH = Watch()


class ChatStream:
    def __init__(self, handler, cid, created):
        self.handler = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last_write = time.monotonic()
        self.calls = 0
        self.pending_call = False

    def start(self):
        h = self.handler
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
            self.handler.wfile.write(data)
            self.handler.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last_write = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last_write >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        call = {"index": self.calls, "function": {"arguments": val if kind == "tool_end" else val["arguments"]}}
        if not self.pending_call:
            call.update(id="call_" + uuid.uuid4().hex[:24], type="function")
            call["function"]["name"] = val["name"]
        self.event({"tool_calls": [call]})
        self.pending_call = kind == "tool_args"
        if not self.pending_call:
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
        # Streaming clients can half-close their request and still read the
        # reply. SSE writes detect the reset when such a client has actually
        # left. For JSON replies, treat EOF as cancellation to avoid waiting
        # until the final write to detect an abandoned request.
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
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": 0.0}}, "total_slots": 1,
                                    "model_path": A.model, "model_alias": A.alias, "chat_template": TEMPLATE, "build_info": "ink2_v1",
                                    "modalities": {"vision": bool(A.mmproj and A.vis), "audio": False}})
        if path == "/slots":
            st = STATE
            reading = st["busy"] and not st["n_decoded"]   # as llama-server says it while a prompt is read
            done = (read_estimate(st["n_cache"], st["n_total"], time.time() - st["t_start"]) if reading
                    else st["n_total"] - st["n_cache"] if st["busy"] else 0)
            return self._send(200, [{"id": 0, "id_task": st["requests"], "n_ctx": A.ctx, "is_processing": st["busy"],   # p42
                                     "n_prompt_tokens": st["n_cache"] + done if reading else st["n_prompt"],
                                     "n_prompt_tokens_processed": done, "n_prompt_tokens_cache": st["n_cache"],
                                     "n_prompt_tokens_total": st["n_total"],
                                     "next_token": [{"n_decoded": st["n_decoded"], "has_next_token": st["busy"]}]}])
        if path == "/metrics":   # Prometheus' text format, llama-server's names
            with TOTALS_MUTEX:
                text = "".join(f"# HELP llamacpp:{m} {h}\n# TYPE llamacpp:{m} {t}\nllamacpp:{m} {v()}\n" for m, t, h, v in METRICS)
            return self._send(200, text, "text/plain; version=0.0.4")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "ink2_v1",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        if (path == "/watch" and self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")
                and not any(self.headers.get(h) for h in ("Forwarded", "X-Forwarded-For", "X-Real-IP"))):   # this machine only
            return self._send(200, WATCH.view(self.path))
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self._body()
        except Exception as ex:
            return self._send(400, {"error": f"bad json: {ex}"})
        if path == "/tokenize":
            try:
                ids = tokenize(body.get("content") or "")
            except Exception as ex:
                return self._send(500, {"error": str(ex)})
            return self._send(200, {"tokens": ids})
        if path == "/apply-template":
            return self._send(200, {"prompt": render(body.get("messages") or [], effort_of(body), body.get("tools"))})
        if path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(body)
        return self._send(404, {"error": "not found"})

    def chat(self, body):
        t0 = time.time()
        try:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            images = []
            jmode = json_mode(body) if not tools else None   # p78: the schema as a system message after the last message
            msgs, collapsed = body.get("messages") or [], (0, 0)
            if LOOP_COLLAPSE:   # the copies of a loop's steps as one line each
                msgs, *collapsed = collapse(msgs)
            msgs = msgs + ([{"role": "system", "content": json_note(jmode)}] if jmode else [])
            ids, starts = TOKENS.ids(render(msgs, effort_of(body), tools, images))
            t_tok = time.time() - t0
            stream_names = set()
            if body.get("stream") and STREAM_TOOL_ARGUMENTS:
                for tool in tools or []:
                    if isinstance(tool, dict) and tool.get("type", "function") == "function":
                        name = tool.get("function", tool).get("name")
                        if isinstance(name, str) and name:
                            stream_names.add(name)
        except Exception as ex:
            return self._send(500, {"error": str(ex)})
        try:
            mx = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
            mtp, lookup = int(body.get("mtp", MTP)), int(body.get("lookup", LOOKUP))
        except (TypeError, ValueError, OverflowError):
            return self._send(400, {"error": {"message": "invalid generation settings"}})
        settings = (mx, mtp, lookup)
        if not images:
            return self._complete_chat(body, ids, starts, {}, stream_names, t0, t_tok, settings, msgs, jmode, collapsed=collapsed)
        if not A.vis:
            return self._send(400, {"error": {"message": "this server does not accept images"}})
        if len(images) > MAX_IMAGES_TOTAL:
            return self._send(400, {"error": {"message": f"a request may contain at most {MAX_IMAGES_TOTAL} images"}})
        if not VISION_SLOTS.acquire(blocking=False):
            return self._send(503, {"error": {"message": "vision requests are busy"}})
        deadline = time.monotonic() + VISION_SECONDS
        stream = ChatStream(self, "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)) if body.get("stream") else None

        def check_vision():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for the vision projector")

        def vision_error(status, ex):
            error = {"error": {"message": str(ex)}}
            if isinstance(ex, VisionContextError):
                error["error"]["type"] = "exceed_context_size_error"
            try:
                if stream:
                    stream.data(error)
                else:
                    return self._send(status, error)
            except (ClientDisconnected, BrokenPipeError, ConnectionResetError):
                pass

        try:
            with tempfile.TemporaryDirectory(prefix="request-", dir=PRIVATE_IMAGES.name) as work:
                try:
                    if stream:
                        stream.start()
                    check_vision()
                    ids, img_req = place_images(ids, images, starts, Path(work), check_vision)
                except ClientDisconnected:
                    return
                except VisionInputError as ex:
                    return vision_error(400, ex)
                except TimeoutError as ex:
                    return vision_error(504, ex)
                except Exception as ex:
                    return vision_error(500, ex)
                return self._complete_chat(body, ids, starts, img_req, stream_names, t0, t_tok, settings, msgs, jmode, stream, collapsed=collapsed)
        finally:
            VISION_SLOTS.release()

    def _complete_chat(self, body, ids, starts, img_req, stream_names, t0, t_tok, settings, msgs, jmode, stream=None, collapsed=(0, 0)):
        mx, mtp, lookup = settings
        n_col, n_rsn = collapsed
        tools = body.get("tools") if body.get("tool_choice") != "none" else None
        lp, n_ids = loop_of(body.get("messages") or []) if tools else None, len(ids)
        loop = (lp["n"], lp["calls"]) if lp else None
        plain, note, extra, no_tools = ids, "", [], ()
        if loop:
            what = " and ".join(dict.fromkeys(name for name, _ in loop[1]))
            note = LOOP_NOTE.format(what=what, n=loop[0]) if "r" in LOOP_MODE else ""
            try:
                if "s" in LOOP_MODE:
                    msg = LOOP_SYSTEM.format(what=what, n=loop[0]) if lp["why"] is None else LOOP_SYSTEM2.format(what=what, n=loop[0], why=lp["why"])
                    if lp["last"]:   # the last resort, a step without tools
                        msg += LOOP_LAST_NOTE
                    ids = ids + tokenize("<|message_system|><|content_text|>" + msg + "<|end_message|>")
                    if LOOP_USER and lp["n"] > lp["first"]:   # the note did not help: the user's word too (as gemini-cli)
                        ids = ids + tokenize("<|message_user|><|content_text|>" + LOOP_USER_MSG.format(what=what, n=loop[0]) + "<|end_message|>")
                        extra.append("a user message")
                if note:
                    ids = ids + [T_MODEL, T_THINK] + [i for i in tokenize(note) if i not in SPECIAL]
                if lp["last"]:
                    no_tools = tuple(sorted(name_first(tools)))
                    extra.append("a step without tools")
            except Exception as ex:
                print(f"ink2_server: a loop across turns: the note could not be tokenized ({ex})", file=sys.stderr, flush=True)
                loop, lp, ids = None, None, plain
        if len(ids) >= A.ctx - 1:
            error = {"error": {"message": f"prompt of {len(ids)} tokens exceeds the context of {A.ctx}",
                               "type": "exceed_context_size_error"}}
            if stream:
                try:
                    stream.data(error)
                except ClientDisconnected:
                    pass
                return
            return self._send(400, error)
        mx = max(1, min(mx or A.ctx, A.ctx - len(ids) - 1))
        req = {"stop": [EOS], "mtp": mtp, "lookup": lookup, **img_req, **sampling_of(body),
               "ckpt": [x for x in starts if x < n_ids - 8][-4096:]}
        if loop and LOOP_RESAMPLE:   # the loop's step sampled at T 1.0 with min-p LOOP_MINP, a fixed seed
            req.update(temp_milli=1000, minp_milli=LOOP_MINP, seed=LOOP_SEED)
            extra.append("sampled" + (" without the note first" if LOOP_RESAMPLE == 2 else ""))
        if loop:   # a call taken back or dropped must not have streamed its arguments
            stream_names.difference_update(name for name, _ in loop[1])
        if no_tools:
            stream_names.clear()
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        new_stream = stream is None and body.get("stream")
        if new_stream:
            stream = ChatStream(self, cid, created)
        elif stream:
            cid = stream.chunk["id"]

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        try:
            if new_stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            if not acquired:
                print(f"ink2_server: a request of {len(ids)} prompt tokens waits for the one before it", file=sys.stderr, flush=True)
                limit = time.monotonic() + QUEUE_SECONDS
                while not acquired:
                    remaining = limit - time.monotonic()
                    if remaining <= 0:
                        if stream:
                            raise TimeoutError("timed out waiting for the inference slot")
                        return self._send(503, {"error": "busy"})
                    service()
                    acquired = LOCK.acquire(timeout=min(POLL_SECONDS, remaining))
            engine_deadline = time.monotonic() + ENGINE_SECONDS

            def engine_service():
                if stream and time.monotonic() >= engine_deadline:
                    raise TimeoutError("inference exceeded the execution deadline")
                service()

            engine_service()
            STATE.update(busy=True, n_prompt=len(ids), n_decoded=0, part="", n_total=len(ids), n_cache=predict_cache(ids))
            STATE.update(t_start=time.time(), t_note=time.time())
            STATE["requests"] += 1
            WATCH.begin(body, msgs, len(ids))   # /watch
            said = False
            dropped = [0]
            jm = {"buf": [], "state": "ok", "hold": True} if jmode else None   # p78: a JSON answer is checked before it is sent
            ctext = []   # the answer's text (an XML call in it, LENIENT)
            if loop:
                where = {"s": "as a system message", "r": "in the reasoning"}
                kind = {"same": "the same call, the same result", "cycle": f"a cycle of {lp['n'] // max(lp.get('rounds', 1), 1)} steps",
                        "norm": "results the same but for numbers", "sig": "the same call and result, other calls between"}[lp["kind"]]
                print(f"ink2_server: a loop across turns: {loop[0]} x {what} ({kind}): the note "
                      f"{' and '.join(where[m] for m in LOOP_MODE if m in where)}{''.join(', ' + x for x in extra)}", file=sys.stderr, flush=True)
                with TOTALS_MUTEX:
                    TOTALS["turn_loops"] += 1
            if n_col or n_rsn:
                print(f"ink2_server: collapsed in the prompt: {n_col} repeated steps, {n_rsn} repeated reasonings", file=sys.stderr, flush=True)

            def looping(val):   # the loop's call written again after the note
                if not (loop and LOOP_DROP):
                    return False
                try:
                    if _canon_call(val["name"], json.loads(val["arguments"])) not in loop[1]:
                        return False
                except ValueError:
                    return False
                dropped[0] += 1
                print(f"ink2_server: a loop across turns: the same {val['name']} call after the note, dropped", file=sys.stderr, flush=True)
                return True
            def on_part(kind, val):
                nonlocal said
                if kind == "tool" and (jm or looping(val)):
                    return
                if jm and jm["hold"] and kind == "c":   # p78
                    jm["buf"].append(val)
                    return
                if kind == "c" and val.strip():
                    said = True
                if kind == "c":
                    ctext.append(val)
                stream.part(kind, val)

            if stream and loop and note:
                on_part("r", note)
            if img_req and not VIS["engine_initialized"]:
                # A separately restarted HTTP server may attach to an engine with old image IDs.
                req["forget"] = 1
            bans = set(loop[1]) if loop and LOOP_BAN else ()
            kw = dict(stream_names=stream_names, budget=think_budget(effort_of(body), bool(tools)), tools=bool(tools),
                      reserve=answer_reserve(mx), no_tools=no_tools)
            if loop and LOOP_RESAMPLE == 2 and not note:   # sampled without the note first; held until it is known
                held = []
                out, tot, stopped = reply(plain, mx, req, engine_service, (lambda k, v: held.append((k, v))) if stream else None,
                                          ban_calls=set(loop[1]), abort_calls=True, **kw)
                if tot.get("aborted"):
                    print(f"ink2_server: a loop across turns: sampled without the note it wrote {tot['aborted']} again: again with the note",
                          file=sys.stderr, flush=True)
                    out, tot, stopped = reply(ids, mx, req, engine_service, on_part if stream else None, ban_calls=bans, **kw)
                    tot["resample_note"] = 1
                else:
                    ids = plain
                    for k, v in held if stream else ():
                        on_part(k, v)
            else:
                out, tot, stopped = reply(ids, mx, req, engine_service, on_part if stream else None,
                                          mode="r" if loop and note else "c", ban_calls=bans, **kw)
            if img_req:
                VIS["engine_initialized"] = True
            n = len(out)
            STATE["tokens_out"] += n
            if not tot["cuts"] and not tot.get("budget"):   # a cut reads its kept part again, so its read_s is no measure (p75 too)
                read_fit(tot["cached"], len(ids), tot["read_s"])
            STATE["n_cache"] = tot["cached"]   # the engine's own count from here on
            hints = req["ckpt"] + [len(ids) - 1] if "ckpt" in req else []   # the engine checkpoints n - 1 too (none without "ckpt")
            RECENT.append((array.array("i", ids + tot.get("held", out)).tobytes(), hints))
            w = tot["write_s"] or 1e-9
            print(f"ink2_server: request: prompt tokens / cached / back to checkpoint / checkpoints, tokenize / read / written / write {len(ids)} / {tot['cached']} / {tot.get('back')} / {tot.get('ckpts')}, "
                  f"{1000 * t_tok:.0f} ms / {tot['read_s']:.2f} s / {n} / {w:.2f} s", file=sys.stderr, flush=True)
            calls = []
            if not stream:
                think, content, pp = [note] if loop and note else [], [], Parts()
                pp.mode = "r" if loop and note else "c"
                for kind, val in pp.feed(out) + pp.finish():
                    if kind == "tool" and (jm or looping(val)):
                        continue
                    if kind == "tool":
                        calls.append({"index": len(calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                      "function": {"name": val["name"], "arguments": val["arguments"]}})
                    else:
                        (think if kind == "r" else content).append(val)
            if LENIENT and tools and not jm and not (stream.calls if stream else calls):   # calls written as XML in the answer
                for name, args in xml_calls("".join(ctext if stream else content), tools):
                    val = {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}
                    print(f"ink2_server: a {name} call written as XML in the answer: read as a call", file=sys.stderr, flush=True)
                    if stream:
                        on_part("tool", val)
                    elif not looping(val):
                        calls.append({"index": len(calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                      "function": {"name": val["name"], "arguments": val["arguments"]}})
            n_calls = stream.calls if stream else len(calls)
            if jm:   # p78: the JSON answer checked, once more on a wrong one, then coerced
                text = "".join(jm["buf"] if stream else content)
                errs, val = ["the answer is empty"], None
                # The engine's retained output can include internal notes omitted from usage.
                remaining = mx - len(tot.get("held", out))
                for attempt in (0, 1):
                    try:
                        val = json_take(text)
                        errs = json_errors(val, jmode[0], jmode[1]) if jmode[0] else []
                    except ValueError as ex:
                        val, errs = None, [str(ex)]
                    if not errs or attempt or img_req or remaining <= 0 or len(ids) + n + 256 >= A.ctx:
                        break
                    msgs2 = msgs + [{"role": "assistant", "content": text},
                                    {"role": "system", "content": JSON_RETRY.format(errors="; ".join(errs[:8]))}]
                    ids2, _ = TOKENS.ids(render(msgs2, effort_of(body), None, []))
                    if len(ids2) >= A.ctx - 64:
                        break
                    mx2 = min(remaining, A.ctx - len(ids2) - 1)
                    jm["state"] = "retry"
                    jm["buf"] = []
                    out2, tot2, stopped = reply(ids2, mx2, dict(req, ckpt=[]), engine_service, on_part if stream else None,
                                          budget=think_budget(effort_of(body), False), reserve=answer_reserve(mx2))
                    n += len(out2)
                    STATE["tokens_out"] += len(out2)
                    c2 = []
                    for kind, v2 in Parts().feed(out2):
                        if kind == "c":
                            c2.append(v2)
                        elif kind == "r" and not stream:
                            think.append(v2)
                    text = "".join(jm["buf"] if stream else c2)
                    out = out2
                    for k in ("read_s", "write_s", "drafted", "accepted"):
                        tot[k] += tot2.get(k, 0)
                if errs and val is not None:
                    val = json_coerce(val, jmode[0], jmode[1])
                    errs = json_errors(val, jmode[0], jmode[1]) if jmode[0] else []
                    jm["state"] = "coerced" if not errs else "invalid"
                elif errs:
                    jm["state"] = "invalid"
                final = json.dumps(val, ensure_ascii=False) if val is not None else text
                print(f"ink2_server: response_format: {jm['state']}, {len(errs)} errors left{(': ' + errs[0]) if errs else ''}", file=sys.stderr, flush=True)
                jm["hold"] = False
                if stream:
                    on_part("c", final)
                else:
                    content = [final]
            if tot.get("loop_end") and not n_calls and not dropped[0] and not (said if stream else "".join(content).strip()):
                if stream:   # a reply that ended in a loop with nothing to show says so
                    on_part("c", tot["loop_end"])
                else:
                    content.append(tot["loop_end"])
            if dropped[0] and not n_calls:   # the looping call was the reply's only call
                stop = ("\n\n" if (said if stream else "".join(content).strip()) else "") + LOOP_STOP.format(what=what, n=loop[0])
                if stream:
                    on_part("c", stop)
                else:
                    content.append(stop)
            w = tot["write_s"] or 1e-9
            finish = "tool_calls" if n_calls else "stop" if stopped or (out and out[-1] == EOS) else "length"
            timings = {"prompt_n": len(ids) - tot["cached"], "cache_n": tot["cached"], "prompt_ms": 1000 * tot["read_s"],
                       "prompt_per_second": (len(ids) - tot["cached"]) / max(tot["read_s"], 1e-9),
                       "predicted_n": n, "predicted_ms": 1000 * w, "predicted_per_second": max(n - 1, 0) / w,
                       "draft_n": tot["drafted"], "draft_n_accepted": tot["accepted"]}
            if tot["cuts"]:
                timings["loop_cuts"] = tot["cuts"]
            if tot.get("reserve"):
                timings["answer_reserve_cut"] = 1   # p78
            if jm:
                timings["json_schema"] = jm["state"]   # p78
            if tot.get("empty_retry"):
                timings["empty_step_retry"] = 1   # p77
            if tot.get("call_retry"):
                timings["loop_call_retry"] = 1
            if loop:
                timings["loop_turns"], timings["loop_dropped"] = loop[0], dropped[0]
                timings["loop_kind"] = lp["kind"]
                if extra:
                    timings["loop_actions"] = extra
            if tot.get("bans"):
                timings["loop_bans"] = tot["bans"]   # tokens banned where the model wrote them
            if tot.get("resample_note"):
                timings["loop_resample_note"] = 1
            if n_col or n_rsn:
                timings["loop_collapsed"] = [n_col, n_rsn]
            with TOTALS_MUTEX:   # /metrics
                TOTALS["prompt_tokens"] += timings["prompt_n"]
                TOTALS["prompt_seconds"] += timings["prompt_ms"] / 1000
                TOTALS["cached_tokens"] += timings["cache_n"]
                TOTALS["predicted_seconds"] += timings["predicted_ms"] / 1000
                TOTALS["drafted"] += timings["draft_n"]
                TOTALS["accepted"] += timings["draft_n_accepted"]
                TOTALS["loop_drops"] += dropped[0]
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                     "prompt_tokens_details": {"cached_tokens": tot["cached"]}}
            WATCH.end(finish, timings)   # /watch
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings})
        except ClientDisconnected:
            self.close_connection = True
            print("ink2_server: the client left", file=sys.stderr, flush=True)
        except Exception as ex:
            if stream:
                error = {"message": str(ex)}
                if isinstance(ex, ToolOutputLimit):
                    # An unchanged retry has the same budget. Mark the cutoff as terminal without finalizing the tool.
                    error.update(code="length", type="invalid_request_error")
                    print(f"ink2_server: tool call reached the {mx}-token output limit with {len(ids)} prompt tokens",
                          file=sys.stderr, flush=True)
                try:
                    stream.data({"error": error})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": str(ex)}})
        finally:
            if acquired:
                STATE.update(busy=False)
                WATCH.close()   # /watch
                LOCK.release()


def ticker():
    """Log active request state every LOG_EVERY seconds (INK2_LOG_EVERY, 0: none)."""
    while True:
        time.sleep(min(5.0, LOG_EVERY))
        st = STATE
        if st["busy"] and time.time() - st["t_note"] >= LOG_EVERY:
            st["t_note"] = time.time()
            now = f"writing {PART.get(st['part'], 'the reply')}" if st["n_decoded"] else "reading the prompt"
            print(f"ink2_server: busy for {time.time() - st['t_start']:.0f} s: {st['n_prompt']} prompt tokens, {st['n_decoded']} written, "
                  f"now {now}", file=sys.stderr, flush=True)


def _stop(*_):   # the node stops a profile with SIGTERM to this process: the engine (started by ink2-ovoj.sh) goes with it
    global SHUTTING_DOWN, SHUTDOWN_DEFERRED
    if SHUTTING_DOWN:
        return
    SHUTTING_DOWN = True
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if VISION_MAIN_LIFECYCLE:
        # The signal handler interrupted eager startup or cleanup on this thread.
        # Finish after releasing the lock and publishing any newly spawned child.
        SHUTDOWN_DEFERRED = True
        return
    _finish_shutdown()


def _finish_shutdown():
    stop_image_downloads()
    pid = int(os.environ.get("INK2_ENGINE_PID") or 0)
    if pid:
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    stop_vision()
    if PRIVATE_IMAGES:
        PRIVATE_IMAGES.cleanup()
    os._exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        preload_vision()
        srv = ThreadingHTTPServer((A.host, A.port), H)
        srv.daemon_threads = True
        if LOG_EVERY > 0:
            threading.Thread(target=ticker, daemon=True).start()
        print(f"ink2_server: {A.alias} on {A.host}:{A.port}, ctx {A.ctx}, engine {A.sock}", file=sys.stderr, flush=True)
        srv.serve_forever()
    finally:
        stop_vision()
