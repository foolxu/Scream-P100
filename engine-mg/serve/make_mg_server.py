# make_mg_server.py: builds serve/mg_server.py from engine-m5n's serve/m5n_server.py (20 Dec 2026), changing only what the model needs:
# the docstring, the defaults, the template (Glimmer's: {% generation %} tags dropped, strftime_now), the reply's parser (Glimmer's
# messages), tool arguments as mappings, the names. Run: python3 make_mg_server.py m5n_server.py mg_server.py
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
- Sampling: the request's temperature, top_p, top_k, min_p, penalties and seed; none given: the GGUF's (temperature 1.0, top_p 0.95,
  top_k 64; MG_TEMP, MG_TOP_P, MG_TOP_K).
- One generation at a time; the others wait (SSE comments while they do). A client that leaves stops its generation.
- Pictures: not yet (the mmproj is not wired to the engine). SIGTERM stops the engine and the tokenizer too.
"""''' + src[b:]

sub('ap.add_argument("--alias", default="mistral5-nano")', 'ap.add_argument("--alias", default="muse-glimmer-1.5")')
sub('ap.add_argument("-c", "--ctx", type=int, default=131072)', 'ap.add_argument("-c", "--ctx", type=int, default=262144)')
sub('help="engine-m5n\'s m5n"', 'help="engine-mg\'s mg"')

# constants
a = src.index("EOS, T_INST, T_INST_END")
b = src.index("KEEPALIVE_SECONDS")
src = src[:a] + '''EOS, T_EOM, T_EOT, T_START, T_MESSAGE = 200001, 200007, 200008, 200022, 200023
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
EFFORT_DEFAULT = os.environ.get("MG_EFFORT", "high")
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
    'return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")')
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
sub('''def render(messages, tools, effort, bos=""):''', '''def render(messages, tools, effort, bos="", response_format=None):''')
sub('''    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       eos_token="</s>", add_generation_prompt=True)''',
    '''    kw = {"response_format": response_format} if isinstance(response_format, dict) else {}
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       add_generation_prompt=True, **kw)''')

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
    '''ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body), "", body.get("response_format")), pics)''')
sub('''            pp = Parts()''', '''            pp = Parts(tools)''')
sub('''render(body.get("messages") or [], body.get("tools"), effort_of(body), "<s>")''',
    '''render(body.get("messages") or [], body.get("tools"), effort_of(body), "<|begin_of_text|>", body.get("response_format"))''')
sub('"build_info": "m5n"', '"build_info": "mg"')
sub('"owned_by": "m5n"', '"owned_by": "mg"')
sub('''    if A.mmproj:
        VIS = Vis()''', '''    if A.mmproj:
        raise SystemExit("mg_server: pictures are not wired to engine-mg yet (no --mmproj)")''')
src = src.replace("m5n_server", "mg_server").replace("M5N_", "MG_")
src = src.replace('"--vision"] if A.mmproj else []', '"--vision"] if False else []')
open(sys.argv[2], "w", encoding="utf-8").write(src)
print("ok", len(src))
# (the names' replace also hit the docstring's source line)
src = open(sys.argv[2], encoding="utf-8").read().replace("Made from engine-m5n's mg_server.py", "Made from engine-m5n's m5n_server.py")
open(sys.argv[2], "w", encoding="utf-8").write(src)
