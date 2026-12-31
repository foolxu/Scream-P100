# make_mg_server.py: builds serve/mg_server.py from engine-m5n's serve/m5n_server.py (20 Dec 2026), changing only what the model needs:
# the docstring, the defaults, the template (Glimmer's: {% generation %} tags dropped, strftime_now), the reply's parser (Glimmer's
# messages), tool arguments as mappings, the names. Run: python3 make_mg_server.py m5n_server.py mg_server.py
# It takes m5n_server.py as of commit 20cfdb11 (git show 20cfdb11:engine-m5n/serve/m5n_server.py) and gives this mg_server.py byte for
# byte. m5n_server.py has changed since (24 Dec 2026): change mg_server.py directly from here on
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()


def sub(old, new, count=1):
    global src
    if old not in src:
        raise SystemExit("not found: " + old[:80])
    src = src.replace(old, new, count)


# the docstring
a = src.index('"""')
b = src.index('"""', a + 3) + 3
src = src[:a] + '''"""mg_server.py --port N [--host H] [--alias A] --model GLIMMER.gguf [-c CTX] --engine mg --tok m5n_tok   (20 Dec 2026)

An OpenAI-compatible HTTP server for Meta's Muse Glimmer 1.5 30B on engine-mg, also answering what a llama-server client (our
node and bridge) asks: /health (loaded: false while the engine loads), /props, /slots, /tokenize, /apply-template, /metrics,
/v1/models and /v1/chat/completions with and without "stream". Made from engine-m5n's m5n_server.py by make_mg_server.py.

- The engine is `mg --serve --native MODEL --max-context CTX`, q4e's line protocol on its stdin / stdout (q4e_serve.hpp): token
  ids only. It keeps one conversation and goes on from the longest prefix a new prompt shares with it.
- The prompt is the GGUF's own Jinja chat template (Glimmer's: <|start|>ROLE<|message|>...<|eot|>, the system part with the
  reasoning strength low / medium / high / xhigh, tools as JSON schemas and atem calls), rendered as transformers does (sandboxed,
  trim_blocks, lstrip_blocks, tojson without ASCII escapes; the {% generation %} tags dropped) with an empty bos_token: the
  tokenizer adds <|begin_of_text|>.
- Tokens come from m5n_tok (llama.cpp's tokenizer, the vocabulary only, a process that stays up); text back from the GGUF's
  vocabulary (GPT-2 byte level).
- The reply is a run of messages <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>: to=self streams as reasoning_content,
  to=commentary and to=user as content, any other recipient is a tool call (an <atem:function_calls> block: its parameters typed
  by the tool's schema). <|eot|> or <|end_of_text|> ends the turn.
- Effort: reasoning_effort or chat_template_kwargs.reasoning_effort; none / minimal / low -> low, medium -> medium, high -> high,
  xhigh / max -> xhigh; none given: MG_EFFORT (high; the template's own default is xhigh).
- Date: chat_template_kwargs.current_date, else MG_CURRENT_DATE (YYYY-MM-DD) for the whole server; none given: the template's
  strftime_now (today's local date, re-stamped on every render).
- MG_DATES=1: one date per conversation and a time on each new user turn, fixed the first time the server sees them, so midnight
  changes no prompt and its K/V stays good (Dates, #112). Off: the same prompt bytes as before.
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: the GGUF's (temperature 1.0, top_p 0.95,
  top_k 64; MG_TEMP, MG_TOP_P, MG_TOP_K).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures (--mmproj): mg_vis encodes them on the CPU (llama.cpp's mtmd, Glimmer's projector); the engine reads the rows as
  GENI. SIGTERM stops the engine, the tokenizer and the encoder.
"""''' + src[b:]

sub('ap.add_argument("--alias", default="mistral5-nano")', 'ap.add_argument("--alias", default="muse-glimmer-1.5")')
# mg takes a plain count (no ctx_arg: its 1M context does not fit the ctx_arg cap, and the cards' K/V takes ~15.7 GB)
a = src.index("def ctx_arg(s):")
b = src.index("ap = argparse.ArgumentParser()")
src = src[:a] + src[b:]
sub('ap.add_argument("-c", "--ctx", type=ctx_arg, default=131072, help="128k (default), 256k or 512k, or a count of positions")',
    'ap.add_argument("-c", "--ctx", type=int, default=262144)')
sub('ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")',
    'ap.add_argument("--tok", required=True, help="m5n_tok (the tokenizer that stays up)")\n'
    'ap.add_argument("--drafter", default=os.environ.get("MG_DRAFTER", ""), help="the model\'s DFlash 2 drafter (GGUF): drafts checked in windows, the replies stay the same")')
sub('help="engine-m5n\'s m5n"', 'help="engine-mg\'s mg"')

# pictures (22 Dec, live-verified): m5n_server's Vis is Glimmer's mg_vis; the engine reads the rows as GENI
sub('''ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures, encoded on the CPU by m5n_vis")
ap.add_argument("--vis", default="", help="m5n_vis (default: beside --tok)")''',
    '''ap.add_argument("--mmproj", default="", help="the model's vision projector (mmproj GGUF): pictures, encoded by mg_vis (CPU by default; --vis-gpu puts the projector on a third GPU (CUDA device 2))")
ap.add_argument("--vis", default="", help="mg_vis (default: beside this server; mg_vis-gpu with --vis-gpu)")
ap.add_argument("--vis-gpu", action="store_true", default=os.environ.get("MG_VIS_GPU", "").lower() in ("1", "true", "yes", "on"),
                help="encode pictures on a third GPU (CUDA device 2) with mg_vis-gpu (CUDA sm_60 build, CUDA_VISIBLE_DEVICES=2); default: CPU mg_vis")''')
sub("the CPU encode takes about 60 ms a row", "the CPU encode takes about 112 ms a row")

# constants
a = src.index("EOS, T_INST, T_INST_END")
b = src.index("KEEPALIVE_SECONDS")
src = src[:a] + '''EOS, T_EOM, T_EOT, T_START, T_MESSAGE = 200001, 200007, 200008, 200022, 200023
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
EFFORT_DEFAULT = os.environ.get("MG_EFFORT", "high")
CURRENT_DATE_DEFAULT = os.environ.get("MG_CURRENT_DATE", "")
TEMP_DEFAULT = float(os.environ.get("MG_TEMP", "1.0"))
TOP_P_DEFAULT = float(os.environ.get("MG_TOP_P", "0.95"))
TOP_K_DEFAULT = int(os.environ.get("MG_TOP_K", "64"))
''' + src[b:]

# the template
sub('TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8")',
    'TEMPLATE = bytes(tf.parts[tf.data[0]]).decode("utf-8")\n'
    'TEMPLATE = re.sub(r"\\{%-?\\s*(end)?generation\\s*-?%\\}", "", TEMPLATE)   # transformers\' assistant-mask tags: no output')
sub('_env.globals["raise_exception"] = _raise',
    '_env.globals["raise_exception"] = _raise\n_env.globals["strftime_now"] = lambda f: time.strftime(f)')
sub('return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")',
    'return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")\n\n\n'
    'def date_of(body):\n    v = (body.get("chat_template_kwargs") or {}).get("current_date")\n'
    '    return v if isinstance(v, str) and v.strip() else None')
# MG_DATES (29 Dec 2026, #112): one date per conversation and a time on each new user turn (Dates, dated)
DATES_CODE = r'''STAMP_RE = re.compile(r"\[(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]\n]*\]")


class Dates:
    """MG_DATES=1 (29 Dec 2026, #112): one date per conversation and a time on each new user turn. The template's "Current date:" line
    sits at the top of the prompt; stamped from the clock on every render, it changes at local midnight, and the first request of the
    new day reads the whole conversation again. With MG_DATES=1 the server fixes what a prompt says about time the first time it sees it:
    - current_date: the day of a conversation's first request (keyed by a hash of its history up to its first user message), for good.
      chat_template_kwargs.current_date or MG_CURRENT_DATE still wins.
    - the user message a request ends with gets the time it arrived, which the template's own render_timestamp / timestamp print as
      "[Tue 2026-12-29 09:15 MST] ", and keeps it on every later request: a stamp on each user turn, Meta's format, so the latest turn
      tells the model the date and time. It counts as arriving now unless the same request came within KEEP (an hour: a retry, a
      regenerate), so a new conversation that opens with an older one's words (an agent's or a cron job's daily prompt, "hello") gets
      today, and the older one keeps its bytes: each entry also holds the stamp of the user turn before it and the conversation's date,
      and a turn with another one behind it takes its stamp from that one's entry, which belongs to its own conversation only. A user message the server did not see arrive (history from before) gets none, so a
      conversation first seen with history keeps the prompt it had (today's date, as strftime_now gave it); one the client stamped (its
      own timestamp, or text that starts with such a stamp) is left as it is.
    - MG_DATES_FILE (default ~/.cache/mg_server/dates.json): history hashes and what they render, no message text; entries unused for
      90 days are dropped. A file that does not read is moved aside (.corrupt-TIME), loudly, and a new one is started.
    TZ sets local time (a POSIX rule such as MST7MDT,M3.2.0,M11.1.0 needs no tzdata). Off (default): the prompt is the same bytes."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.d = {}   # history hash -> [its turn's stamp, last used, first seen, the stamp of the user turn before it, the conversation's date]
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                if not isinstance(d, dict):
                    raise ValueError("not a mapping")
                old = time.time() - 90 * 86400
                self.d = {k: v for k, v in d.items() if isinstance(v, list) and len(v) == 5 and isinstance(v[0], str) and v[1] >= old}
            except (OSError, ValueError, TypeError) as ex:
                aside = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
                os.replace(path, aside)
                print(f"mg_server: MG_DATES: {path} does not read ({ex}): moved to {aside}; the conversations it dated will be read again",
                      file=sys.stderr, flush=True)
        else:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    @staticmethod
    def _canon(m):   # a message as the prompt sees it (a picture by a hash of its part)
        def part(x):
            if isinstance(x, dict) and x.get("type") in ("image_url", "image", "input_image"):
                return {"img": hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()}
            return x
        c = m.get("content")
        c = [part(x) for x in c] if isinstance(c, list) else c
        return json.dumps([m.get("role"), c, m.get("tool_calls"), m.get("tool_call_id"), m.get("name")], sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _stamped(m):   # the client stamped it: its own timestamp, or text that starts with a stamp
        if m.get("render_timestamp") and m.get("timestamp"):
            return True
        c, t = m.get("content"), ""
        if isinstance(c, str):
            t = c
        elif isinstance(c, list):
            t = next((x.get("text") or "" for x in c if isinstance(x, dict) and x.get("type") == "text"), "")
        return bool(STAMP_RE.match(t.lstrip()))

    KEEP = 3600   # s: the same request again within this time (a retry, "regenerate") keeps its stamp

    def apply(self, messages, record=True):
        """-> (the messages, each new user turn with the time it arrived; the conversation's date, None without a user message)"""
        msgs = list(messages or [])
        turns, h = [], hashlib.sha256()   # the user turns: (index, the key of the history up to it)
        for i, m in enumerate(msgs):
            if isinstance(m, dict):
                h.update(self._canon(m).encode() + b"\0")
                if m.get("role") == "user":
                    turns.append((i, h.hexdigest()[:32]))
        if not turns:
            return msgs, None
        now, stamps = time.time(), [None] * len(turns)
        with self.lock:
            # a turn with another one behind it takes its stamp from that one's entry: its own may have been renewed since by another
            # conversation that begins with the same words
            old = [self.d.get(k) for _, k in turns]
            if old[-1] and turns[-1][0] == len(msgs) - 1 and now - old[-1][2] > self.KEEP:
                old[-1] = None   # it arrives now, not when somebody first wrote the same
            date = next((e[4] for e in reversed(old) if e), None) or time.strftime("%Y-%m-%d")
            for t, (i, k) in enumerate(turns):
                nxt = old[t + 1] if t + 1 < len(turns) else None
                if self._stamped(msgs[i]):
                    stamps[t] = ""
                elif nxt:
                    stamps[t] = nxt[3]
                elif old[t]:
                    stamps[t] = old[t][0]
                else:
                    stamps[t] = time.strftime("%a %Y-%m-%d %H:%M %Z").strip() if i == len(msgs) - 1 else ""
            for t, (i, k) in enumerate(turns):
                if record and (t == len(turns) - 1 or k not in self.d or self.d[k][0] == stamps[t]):
                    self.d[k] = [stamps[t], now, old[t][2] if old[t] else now, stamps[t - 1] if t else "", date]
                if stamps[t]:
                    msgs[i] = dict(msgs[i], render_timestamp=True, timestamp=stamps[t])
            if record:
                self._write()
        return msgs, date

    def _write(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.d, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except OSError as ex:
            print(f"mg_server: MG_DATES: writing {self.path} failed ({ex})", file=sys.stderr, flush=True)


DATES = None   # MG_DATES=1: a Dates, made at start


def dated(body, record=True):
    """A request's messages and date. MG_DATES off: as they come, with chat_template_kwargs.current_date (render() falls back to
    MG_CURRENT_DATE, then the template's strftime_now). On: the client's date, else MG_CURRENT_DATE, else the conversation's (Dates)."""
    if DATES is None:
        return body.get("messages") or [], date_of(body)
    msgs, conv = DATES.apply(body.get("messages") or [], record)
    d = date_of(body)
    if d is None and CURRENT_DATE_DEFAULT:
        d = CURRENT_DATE_DEFAULT
    return msgs, (d if d is not None else conv)
'''
sub('    return v if isinstance(v, str) and v.strip() else None\n', '    return v if isinstance(v, str) and v.strip() else None\n\n\n' + DATES_CODE)
# tool calls' arguments as mappings (the template refuses strings)
sub('''                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": fn.get("arguments") or {}}})''',
    '''                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"arguments": args}
                if not isinstance(args, dict):
                    args = {"value": args}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": args}})''')
sub('''def render(messages, tools, effort, bos=""):''', '''def render(messages, tools, effort, bos="", response_format=None, current_date=None):''')
sub('''    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       eos_token="</s>", add_generation_prompt=True)''',
    '''    if current_date is None:
        current_date = CURRENT_DATE_DEFAULT
    kw = {"response_format": response_format} if isinstance(response_format, dict) else {}
    if isinstance(current_date, str) and current_date.strip():
        kw["current_date"] = current_date.strip()
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       add_generation_prompt=True, **kw)''')

# the engine: mg drafts with the DFlash 2 drafter, not prompt lookup
sub('''        if LOOKUP > 0:   # 21 Dec: prompt-lookup drafts verified in windows of up to 4 tokens (the same tokens, faster on repeats)
            cmd += ["--lookup", str(LOOKUP)]''',
    '''        if A.drafter:   # the DFlash 2 drafter (21 Dec): the same replies, faster
            cmd += ["--mtp", A.drafter, "--spec", "7"]''')

# pictures: mg_vis is Glimmer's projector; 202047 (a reserved token, never emitted for text) marks a picture cell
sub('# ------------------------------------------------------------------ pictures (--mmproj; 20 Dec): m5n_vis kept up, the engine\'s GENI\nIMG_PAD = 10                      # [IMG]: the engine\'s image_pad; a picture is a run of them (the engine gives them their rows)',
    '# ------------------------------------------------------------------ pictures (--mmproj; 22 Dec): mg_vis kept up, the engine\'s GENI\nIMG_PAD = 202047                   # < |reserved_special_token_2047|>: the engine\'s image_pad; a picture is a run of them (never\n                                   # emitted for text: a run of a real byte token like 10 could hide in ordinary text). The engine\n                                   # gives each cell its row from the encoder\'s file.')
sub('''def _img_source(p):''', '''def _as_stb_friendly(data):
    """JPEGs re-encoded as PNG before mg_vis sees them. mg_vis's mtmd tries stb_image first; stb rejects some JPEGs
    (a progressive gd-jpeg: 'bad huffman code'), and its ffmpeg/video fallback then drops a still image under
    -vf fps=4 (0 frames) so mtmd_tokenize yields only a 'Video:' text chunk -> 'no picture chunk'. PNG re-encode
    keeps the decoded pixels losslessly and stb decodes PNG fine. Non-JPEGs pass through; a Pillow failure passes
    the original through too."""
    if len(data) < 3 or data[:3] != b"\\xff\\xd8\\xff":
        return data
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, "PNG")
        return out.getvalue()
    except Exception:
        return data


def _img_source(p):''')
sub('''    """m5n_vis (the picture encoder on the CPU), kept up; a picture's rows cached by its bytes' hash (a conversation's next turn
    sends the same picture again: no second encode)."""''',
    '''    """mg_vis (the picture encoder), kept up; a picture's rows cached by its bytes' hash (a conversation's next turn
    sends the same picture again: no second encode). CPU mg_vis by default; --vis-gpu uses mg_vis-gpu on a third GPU (CUDA device 2)."""''')
sub('self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(A.tok)), "m5n_vis")',
    'self.exe = A.vis or os.path.join(os.path.dirname(os.path.abspath(__file__)),\n                                         "mg_vis-gpu" if A.vis_gpu else "mg_vis")')
sub('''                self.p = subprocess.Popen([self.exe, "--model", A.model, "--mmproj", A.mmproj, "--threads", str(A.vis_threads),
                                           "--max-tokens", str(A.vis_max_tokens)],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                if not self.p.stdout.readline().startswith(b"ready"):
                    raise RuntimeError("m5n_vis did not start")''',
    '''                cmd = [self.exe, "--model", A.model, "--mmproj", A.mmproj, "--threads", str(A.vis_threads),
                       "--max-tokens", str(A.vis_max_tokens)]
                if A.vis_gpu:
                    cmd.append("--gpu")
                self.p = subprocess.Popen(cmd,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="2" if A.vis_gpu else ""))
                if not self.p.stdout.readline().startswith(b"ready"):
                    raise RuntimeError("mg_vis did not start")''')
sub('f.write(data)', 'f.write(_as_stb_friendly(data))')
sub('''                raise RuntimeError("m5n_vis: " + " ".join(ans[1:12]))
            ent = (rows, int(ans[1]), [int(x) for x in ans[3:]])''',
    '''                raise RuntimeError("mg_vis: " + " ".join(ans[1:12]))
            # ok N MS NPRE PRE... POST... : the tokens mtmd puts before and after the picture
            npre = int(ans[3])
            ent = (rows, int(ans[1]), [int(x) for x in ans[4:4 + npre]], [int(x) for x in ans[4 + npre:]])''')
sub('''            sha, (rows, n, post) = VIS.encode(pics[int(piece)])
            ids += [IMG_PAD] * n + post''',
    '''            sha, (rows, n, pre, post) = VIS.encode(pics[int(piece)])
            ids += pre + [IMG_PAD] * n + post''')
sub('''        if ENGINE:
            ENGINE.p.terminate()''',
    '''        if ENGINE:
            ENGINE.p.terminate()
        if VIS is not None and VIS.p:
            VIS.p.terminate()''')
sub('''    if A.mmproj:
        VIS = Vis()''', '''    if A.mmproj:
        VIS = Vis()   # the picture encoder, kept up beside the engine (its first encode starts it)''')

# the reply's parser
a = src.index("class Parts:")
b = src.index("# ------------------------------------------------------------------ HTTP")
src = src[:a] + '''INVOKE_RE = re.compile(r'<atem:invoke name="([^"]*)">')
PARAM_RE = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def _unattr(s):
    return s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def tool_types(tools):
    """name -> {parameter: its JSON schema type} from the request's tools (arguments are typed by them)."""
    out = {}
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function", t)
            props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, dict) else {}
            out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


class Parts:
    """Glimmer's reply: <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|> messages, <|eot|> at the turn's end. The generation
    prompt ends with <|start|>assistant, so the reply begins with ' to=RECIPIENT'. self: reasoning; commentary, user: content;
    any other recipient: a tool call (an atem block, parsed when its message ends)."""

    def __init__(self, tools=None):
        self.mode = "hdr"        # hdr: a header's text; r, c: a message's body; tool: a call's body; wait: between messages
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.hdr, self.body = [], []
        self.recipient = ""
        self.calls = 0
        self.content_started = False
        self.types = tool_types(tools)

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "hdr":
            self.hdr.append(t)
        elif self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # no leading blank lines
                t = t.lstrip("\\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "tool":
            self.body.append(t)

    def _begin(self, out):
        m = re.search(r"to=(\\S+)", "".join(self.hdr))
        self.hdr = []
        self.recipient = m.group(1) if m else "user"
        if self.recipient == "self":
            self.mode = "r"
        elif self.recipient in ("user", "commentary", "all"):
            if self.content_started:
                out.append(("c", "\\n\\n"))
            self.mode = "c"
        else:
            self.mode = "tool"
            self.body = []

    def _value(self, name, key, raw):
        ty = self.types.get(name, {}).get(key)
        if ty == "string":
            return raw
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def _end(self, out):
        if self.mode == "tool":
            body = "".join(self.body)
            m = INVOKE_RE.search(body)
            name = _unattr(m.group(1)) if m else self.recipient
            args = {_unattr(k): self._value(name, _unattr(k), v) for k, v in PARAM_RE.findall(body)}
            if name:
                out.append(("tool", {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}))
                self.calls += 1
            self.body = []
        self.mode = "wait"

    def feed(self, tok):
        out = []
        if tok in CONTROL:
            self._flush(out)
            if tok == T_MESSAGE:
                self._begin(out)
            elif tok == T_START:
                if self.mode != "wait":
                    self._end(out)
                self.mode = "hdr"
                self.hdr = []
            elif tok in (T_EOM, T_EOT, EOS):
                self._end(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        if self.mode in ("r", "c", "tool"):
            self._end(out)
        return out


''' + src[b:]

sub('''    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")''',
    '''    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
        if body.get("top_k") is None:
            kv.append(f"top_k={TOP_K_DEFAULT}")''')
sub('''ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body)), pics)''',
    '''ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format"), date_of(body)), pics)''')
sub('''            pp = Parts()''', '''            pp = Parts(tools)''')
sub('''render(body.get("messages") or [], body.get("tools"), effort_of(body), "<s>")''',
    '''render(body.get("messages") or [], body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"), date_of(body))''')
sub('            msgs, pics = take_images(body.get("messages") or [])\n            ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format"), date_of(body)), pics)',
    '            dmsgs, date = dated(body)\n            msgs, pics = take_images(dmsgs)\n            ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format"), date), pics)')
sub('                return self._send(200, {"prompt": render(body.get("messages") or [], body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"), date_of(body))})',
    '                dmsgs, date = dated(body, False)   # (MG_DATES: what the request would render, nothing recorded)\n                return self._send(200, {"prompt": render(dmsgs, body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"), date)})')
sub('    ENGINE = Engine()\n',
    '    if os.environ.get("MG_DATES", "").lower() in ("1", "true", "yes", "on"):\n        DATES = Dates(os.environ.get("MG_DATES_FILE") or os.path.join(os.path.expanduser("~"), ".cache", "mg_server", "dates.json"))\n        print(f"mg_server: MG_DATES: one date per conversation and a time on each new user turn, kept in {DATES.path} ({len(DATES.d)} entries)",\n              file=sys.stderr, flush=True)\n    ENGINE = Engine()\n')
sub('"build_info": "m5n"', '"build_info": "mg"')
sub('"owned_by": "m5n"', '"owned_by": "mg"')
src = src.replace("m5n_server", "mg_server").replace("M5N_", "MG_")
open(sys.argv[2], "w", encoding="utf-8").write(src)
print("ok", len(src))
# (the names' replace also hit the docstring's source line)
src = open(sys.argv[2], encoding="utf-8").read().replace("Made from engine-m5n's mg_server.py", "Made from engine-m5n's m5n_server.py")
open(sys.argv[2], "w", encoding="utf-8").write(src)
