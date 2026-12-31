#!/usr/bin/env python3
"""serve_qwen4.py STRATA_DIR: Strata v0.2.9 taught Qwen4-35B-A3B: its chat template in the server (serve/frontend.py,
serve/server.py) and its pre-tokenizer in the picture encoder (tools/vision/gguf_meta.h).

The server's changes are behind the config's "family": "qwen4" (profile/qwen4-35b-q4_k_xl-768k.template.json sets it); a
config without it runs as before, so one Strata checkout serves Flash-Next and Qwen4 alike. Eight changes:
  - the reasoning-effort words: Qwen4's template takes off / low / high (its default) / xhigh. A client's "medium" reads as high,
    "high" as high, "max" as xhigh, "none" turns thinking off (the template's empty <think></think>).
  - transformers' {% generation %} / {% endgeneration %} tags (the assistant-token mask) are dropped before Jinja compiles the
    template: plain Jinja does not know them, and the rendered text is the same.
  - the config's "family" key picks that table.
  - the picture encoder reads the model's pre-tokenizer "qwen4" as "qwen35" in its copy of the GGUF header: the pinned
    llama.cpp does not know "qwen4" (a newer one reads it as "qwen35" too). The encoder uses the vocabulary only to mark
    where the picture goes; the server tokenizes the text. strata-vision has to be built after this change.
  - a request's logit_bias with --batch on the q4e engine (INFO engine=q4e): Strata refuses it for any engine running batch
    slots; q4e applies it in the slot. Other engines are refused as before.
  - a batch read q4e refuses for room ("... has nowhere to go": the prompt and the decoding conversation are both longer than
    an extra slot) waits for that conversation to end: Strata gave up after 6 refusals (~5 s) with a 503, so a second chat
    with a long prompt failed while the first one still wrote. Such refusals count 1/400, and after each the request gives
    the control lines back and waits up to a second (a reply that ends wakes it): ~40 minutes of tries (10 Dec; the first
    version of 8 Dec tried again at once and gave up after ~2 minutes; it is upgraded in place).
  - the parser's Qwen4 rules (frontend._QWEN4_PARSER, set by the same "family"), seen with Qwen4 through OpenCode: a declared
    tool written in another case is that tool (OpenCode's `bash` written `Bash`); a `</think>` right after closing inline
    code ends the thinking (Strata #8084); a reply that ends on "\n</" does not show it. Tests: engine-q35/serve_tests/.
  - a tool call written inside the thinking, right behind the text, is the reply's call when the reply ends there (31 Dec;
    Strata #10174, QwenLM/Qwen4 #26: v0.2.9 left it in the reasoning and an agent stood still); an earlier turn's thinking
    sent back as "reasoning" is read like "reasoning_content".
Idempotent: a file that has the change already is left alone. Run by setup.sh --model qwen4_35b.
"""
import re
import sys
from pathlib import Path

D = Path(sys.argv[1]) / "serve"
done = 0


def sub(p, old, new):
    global done
    s = p.read_text(encoding="utf-8")
    if new in s:
        return
    if s.count(old) != 1:
        sys.exit(f"serve_qwen4.py: {p} does not look like Strata v0.2.9's (the text to change is not there once)")
    p.write_text(s.replace(old, new), encoding="utf-8")
    done += 1


fe = D / "frontend.py"
sub(fe, """_EFFORT_QWEN = dict(EFFORT)
_NUMERIC_EFFORT = False
""", """_EFFORT_QWEN = dict(EFFORT)
_NUMERIC_EFFORT = False

# Qwen4 (Qwen4-35B-A3B, the config's "family": "qwen4"): its template takes xhigh, high (its default), low and off; medium is
# not one of them, so it reads as high, the template's own middle level
EFFORT_QWEN4 = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
                "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}
""")
sub(fe, """    EFFORT.update(EFFORT_DEEPSEEK if family == "deepseek41" else _EFFORT_QWEN)""",
    """    EFFORT.update(EFFORT_DEEPSEEK if family == "deepseek41" else EFFORT_QWEN4 if family == "qwen4" else _EFFORT_QWEN)""")
sub(fe, """        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)""", """        self.source = Path(path).read_text(encoding="utf-8")
        # Qwen4's template marks the assistant's text with transformers' {% generation %} block (for the assistant-token mask),
        # which plain Jinja does not know: the tags go, their content stays, the rendered text is the same
        self.template = env.from_string(re.sub(r"\\{%-?\\s*(?:end)?generation\\s*-?%\\}", "", self.source))""")
s = fe.read_text(encoding="utf-8")
if not re.search(r"^import re$", s, re.M):
    fe.write_text(s.replace("import jinja2\n", "import re\nimport jinja2\n", 1), encoding="utf-8")
    done += 1
sub(D / "server.py", """        svc.set_family(svc.model_arch if svc.model_arch == "deepseek41" else None)""",
    """        # "family": "qwen4" in the config (Qwen4-35B-A3B: its own effort words, docs/QWEN4-35B.md); otherwise as before
        svc.set_family(svc.model_arch if svc.model_arch == "deepseek41" else "qwen4" if cfg.get("family") == "qwen4" else None)""")
sub(Path(sys.argv[1]) / "tools" / "vision" / "gguf_meta.h",
    """            if (keep) gguf_set_val_str(out, key.c_str(), v.c_str());\n""",
    """            // Qwen4-35B-A3B: a llama.cpp without the "qwen4" pre-tokenizer loads the vocabulary as "qwen35"\n"""
    """            if (key == "tokenizer.ggml.pre" && v == "qwen4") v = "qwen35";\n"""
    """            if (keep) gguf_set_val_str(out, key.c_str(), v.c_str());\n""")
sub(D / "logit_bias.py", """        if getattr(engine, "batch", 0):""",
    """        # q4e applies a request's list in its batch slot too (BGEN takes the same keys as GEN, each slot its own picker)
        if getattr(engine, "batch", 0) and getattr(engine, "info", {}).get("engine") != "q4e":""")
# a batch read q4e refuses for room: Strata's block, or this change's first version (8 Dec: 1/400 a refusal, but the next try
# took another free slot at once, so the 2,400 tries were over in ~2 minutes and a waiting agent's request ended empty)
_REFUSED_TAIL = """                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
"""
_REFUSED_V0 = """                        refused += 1
""" + _REFUSED_TAIL
_REFUSED_V1 = """                        # q4e's "... has nowhere to go": no slot holds this prompt while another conversation decodes;
                        # it waits for that one to end (a long reply takes minutes) instead of a 503 after 6 tries
                        refused += 1 / 400 if "has nowhere to go" in str(e) else 1
""" + _REFUSED_TAIL
_REFUSED_V2 = """                        # q4e's "... has nowhere to go": no slot holds this prompt while another conversation decodes;
                        # it waits for that one to end (a long reply takes minutes) instead of a 503 after 6 tries: a try a
                        # second at most (a reply that ends wakes it sooner), the control lines given back meanwhile, 2,400
                        # tries (~40 minutes; 10 Dec: without the wait the next try took another free slot at once and the
                        # tries were over in ~2 minutes, an agent's request ending without a token)
                        nowhere = "has nowhere to go" in str(e)
                        refused += 1 / 400 if nowhere else 1
                        if not nowhere or round(refused * 400) % 60 == 1:
                            print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                                  f"({refused:.3g}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        if nowhere:   # (the control lines taken again after the wait, as the wait for a free slot does)
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            ok = yield from self._take_control(cancel, len(prompt))
                            if not ok:
                                return
                            holding, born = True, self.gen
                        continue
"""
s = (D / "server.py").read_text(encoding="utf-8")
if _REFUSED_V2 not in s:
    old = _REFUSED_V1 if s.count(_REFUSED_V1) == 1 else _REFUSED_V0
    sub(D / "server.py", old, _REFUSED_V2)
# Qwen4's tool calls and reasoning in the parser (OutputParser), behind the same "family": "qwen4" (frontend._QWEN4_PARSER,
# set by use_family); every other family keeps v0.2.9's parser.  Three changes, seen with Qwen4-35B-A3B through OpenCode:
#   - a declared tool written in another case is that tool, under the declared name (OpenCode's `bash` written `Bash`; only when
#     the folded spelling names exactly one declared tool; an exact name always wins);
#   - a `</think>` right after closing inline code or a code fence ends the thinking (Strata main's _quoted_think_end with
#     Niko1221/Strata#8249 and its `x = 1 ` refinement; v0.2.9 kept the answer and its call in the reasoning: Strata #8084);
#   - a reply that ends on the first characters of a closing tag ("\n</" after its calls) does not show them as text.
sub(fe, '''def use_family(family: str | None) -> None:
    \"\"\"The reasoning-effort words of the model family this server runs (module state, like ENV_TO_USER).\"\"\"
    global _NUMERIC_EFFORT
''', '''_QWEN4_PARSER = False    # "family": "qwen4": OutputParser's Qwen4 rules (tool names in another case, think ends, closing-tag stubs)


def use_family(family: str | None) -> None:
    \"\"\"The reasoning-effort words of the model family this server runs (module state, like ENV_TO_USER).\"\"\"
    global _NUMERIC_EFFORT, _QWEN4_PARSER
    _QWEN4_PARSER = family == "qwen4"
''')
sub(fe, '''class OutputParser:
    \"\"\"Incremental parser''', '''_CLOSING_TAGS = ("</tool_call>", "</function>", "</parameter>", "</think>")


def _closing_tag_stub(text: str) -> bool:
    \"\"\"Is `text` only whitespace and the first characters of a closing tag ("</", "</tool", "</function>")?\"\"\"
    s = text.strip()
    return len(s) >= 2 and any(tag.startswith(s) for tag in _CLOSING_TAGS)


class _NameAliases(dict):
    \"\"\"OutputParser.aliases for Qwen4: the exact aliases (a spelling -> the declared name), and on a miss the spelling with
    its case folded, when that names exactly one declared tool (`Bash` for a declared `bash`).  `in`, `get` and `[]`
    answer both; iterating gives the exact aliases only.\"\"\"

    def __init__(self, exact: dict, folded: dict):
        super().__init__(exact)
        self.folded = folded

    def _fold(self, key):
        return self.folded.get(key.casefold()) if isinstance(key, str) else None

    def __contains__(self, key):
        return dict.__contains__(self, key) or self._fold(key) is not None

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        name = self._fold(key)
        if name is None:
            raise KeyError(key)
        return name

    def get(self, key, default=None):
        return self[key] if key in self else default


class OutputParser:
    \"\"\"Incremental parser''')
sub(fe, '''        self.aliases = {alias: next(iter(names)) for alias, names in aliases.items()
                        if len(names) == 1 and alias not in self.schemas}
''', '''        self.aliases = {alias: next(iter(names)) for alias, names in aliases.items()
                        if len(names) == 1 and alias not in self.schemas}
        if _QWEN4_PARSER:
            # A declared tool (or one of its aliases) written in another case is that tool, under the name the request
            # declared: OpenCode declares `bash`, `edit`, ..., and Qwen4 sometimes writes `<function=Bash>` the way other
            # agents name it.  Only when the case-folded spelling names exactly one declared tool; an exact name or alias
            # always wins.
            folded = {}
            for spelling, name in [(n, n) for n in self.schemas if isinstance(n, str)] + list(self.aliases.items()):
                folded.setdefault(spelling.casefold(), set()).add(name)
            self.aliases = _NameAliases(self.aliases, {k: next(iter(v)) for k, v in folded.items() if len(v) == 1})
''')
sub(fe, r'''    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after a quote or backtick and followed by anything but a line break, as in `</think>`
        or "</think>...".  The end of the thinking is followed by a line break.  None while the character after the
        tag has not arrived."""
        before = self.buf[i - 1] if i else self.line[-1:]
        if before not in ('"', "'", "`"):
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        return after[0] not in "\r\n"
''', r'''    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after an OPENING quote or backtick and followed by anything but a line break, as in
        `</think>` or "</think>...", or closed by the same quote right after it.  A quote that closes a sentence
        (`...number only."</think>2`) is no quoting of the tag: GLM ends short reasoning that way and answers on the
        same line, which the old test kept as reasoning, leaving the answer empty.  None while the character after the
        tag has not arrived."""
        if not _QWEN4_PARSER:                       # other families: v0.2.9's rule, unchanged
            return self._quoted_think_end_v029(i)
        head = self.line + self.buf[:i]
        before = self.buf[i - 1] if i else self.line[-1:]
        after = self.buf[i + len(THINK_END):]
        if before not in ('"', "'", "`"):
            # #6218: a backtick span the model opened (an odd count in the paragraph so far) that the tag sits inside, written on its own line:
            # "the marker `" + line break + tag + line break + "`" - the backtick after the tag closes the span the tag is quoted in
            if (head.rstrip().endswith("`") or not head.strip()) and (self.ticks + head.count("`")) % 2 == 1:
                if not after.strip():
                    return None
                return after.lstrip().startswith("`")
            return False
        # #5605: a quote that CLOSES a sentence ("... said "Reply with the number only."" + tag + answer) is not the opening of a quotation the tag
        # is in: a quote right after a non-space character (a full stop, a letter) closes one.  A quote after a space, a bracket, an `=` or at the
        # start of a line opens one, as in `returns "</think>`.
        # The closing-quote rule comes first: a reasoning that ends on a quoted value while the answer opens with the same quote
        # (`KEY = "x"` + tag + `"x"`; a ``` line that closes the open fence, then a new fence) is a real end, not the tag in a pair
        # of quotes.  A run of quotes or backticks is judged by the character before the run; a double quote that is the line's
        # second (fourth...) closes whatever comes before it, as in `PARAM_START = "<parameter="` and `"header:"`.  #8084: so does a
        # backtick right after text that closes the line's inline code, as in `` `this.sound.tearOff();` ``.
        if not after:
            return None
        run = len(head) - len(head.rstrip(before))
        prev = head[-run - 1:-run] if len(head) > run else ""
        *done, last = head.split("\n")
        fence, ticks = self.fence, self.ticks
        for line in done:                            # lines not yet tracked: the fence and the open span as _track will find them
            s = line.lstrip()
            if fence:
                fence = "" if len(s) - len(s.lstrip(fence[0])) >= len(fence) else fence
            elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                fence = s[0] * (len(s) - len(s.lstrip(s[0])))
            elif not s:
                ticks = 0
            elif ticks % 2:
                ticks = (ticks + line.count("`")) % 2
            else:
                ticks = 1 if line.count("`") % 2 and line[line.rfind("`") + 1:].strip()[:1] in ("", "<") else 0
        fence_close = before == "`" and run >= 3 and not last[:-run].strip() and fence[:1] == "`" and run >= len(fence)
        pair_closed = before == '"' and last.count('"') % 2 == 0
        # a span that ends in a space (`` `x = 1 ` ``) closes too, unless the tag is followed by the same backtick: then the
        # backtick before it opens a quotation of the tag (`use `` + tag + `` here`, `then ` + tag + `` ` ``)
        code_closed = (before == "`" and run < 3 and not fence and (ticks + last.count("`")) % 2 == 0 and prev
                       and (not prev.isspace() or after[:1] != before))
        if fence_close or pair_closed or code_closed or (prev and not prev.isspace() and prev not in "([{<=:,;"):
            return False
        return after[0] not in "\r\n"                # an opening quote: "</think>" / `</think>` and the like are quotes


    def _quoted_think_end_v029(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after a quote or backtick and followed by anything but a line break, as in `</think>`
        or "</think>...".  The end of the thinking is followed by a line break.  None while the character after the
        tag has not arrived."""
        before = self.buf[i - 1] if i else self.line[-1:]
        if before not in ('"', "'", "`"):
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        return after[0] not in "\r\n"
''')
sub(fe, '''                    j = len(self.buf) - self._hold(self.buf, (CALL_START, THINK_END) if self.after_think else (CALL_START,))
''', '''                    # Qwen4: the start of a closing tag waits for the next characters, so a reply that ends on one ("\\n</"
                    # after its calls) can drop it at finish() instead of having already sent it (`</think>` only after
                    # thinking, as THINK_END itself: with thinking off it is the answer's text)
                    j = len(self.buf) - self._hold(self.buf, ((CALL_START, THINK_END) if self.after_think else (CALL_START,))
                                                   + (_CLOSING_TAGS[:3] if _QWEN4_PARSER else ()))
''')
sub(fe, '''        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
''', '''        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if _QWEN4_PARSER and self.state == "content" and _closing_tag_stub(self.buf):
            # Qwen4 through OpenCode: after its calls a reply ended on "\\n</", the start of a closing tag it never wrote out.
            # Held as a possible tag, it came out here as the answer's last text (a lone "</" in the chat); an answer never
            # ends on a bare closing tag's first characters, so it is dropped
            self.buf = ""
''')
# A tool call the model writes inside its thinking.  v0.2.9 delivers one only when it starts its line, but Qwen4's own template
# writes a call right behind the text ("Let me read it.<tool_call>"), and so does the model there: the call stayed in the
# reasoning, the reply came out empty with finish_reason "stop" and an agent stood still (Strata #10174, QwenLM/Qwen4 #26).
#   - such a call (also one behind a code fence or a backtick the thinking left open) is held, and is the reply's call when the
#     reply ends right behind it, with or without `</think>`; with an answer or more thinking behind it, it stays a quote;
#   - a held call that names a declared tool may be 1 MiB long (32,768 characters before: a whole file being written was lost);
#   - "reasoning_close_retry" does not start the engine again when a held call is the reply;
#   - an earlier turn's thinking sent back as "reasoning" (vLLM's and OpenRouter's name) is read like "reasoning_content".
sub(fe, '''            out["_call_id"] = m.get("tool_call_id")
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
''', '''            out["_call_id"] = m.get("tool_call_id")
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        elif _QWEN4_PARSER and isinstance(m.get("reasoning"), str) and m["reasoning"]:   # the name vLLM and OpenRouter clients use
            out["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
''')
sub(fe, '''    return ToolCall(name=name, arguments=args)


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)


''', '''    return ToolCall(name=name, arguments=args)


RCALL_MAX_QWEN4 = 1 << 20    # ... and of one that names a declared tool: a whole file being written
RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)


''')
sub(fe, '''                 recover: bool = False, declared_only: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared a
''', '''                 recover: bool = False, declared_only: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.late = []               # Qwen4: such calls with `</think>` right behind them
        self.loose = False           # Qwen4: a call held in the reasoning that did not start its line
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared a
''')
sub(fe, '''                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code."""
''', '''                    self._line_parts.append(part)
        return text

    def _declared_head(self, body: str) -> bool:
        """The call held in the reasoning opens with `<function=NAME>` of a declared tool."""
        m = re.match(r"\\s*<function=\\s*([^<>\\s]+)\\s*>", body[:512])
        return bool(m) and self.aliases.get(m.group(1), m.group(1)) in self.schemas

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code."""
''')
sub(fe, '''                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        return out

    def _reset_scan(self):
''', '''                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        self.loose = False
        return out

    def _reset_scan(self):
''')
sub(fe, '''                    out.append(Event("reasoning", self._track(self.buf[:len(CALL_START) + think])))
                    self.buf = body[think:]
                    self.state = "reasoning"
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
''', '''                    out.append(Event("reasoning", self._track(self.buf[:len(CALL_START) + think])))
                    self.buf = body[think:]
                    self.state = "reasoning"
                elif len(body) > (RCALL_MAX_QWEN4 if _QWEN4_PARSER and self._declared_head(body) else RCALL_MAX):          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
''')
sub(fe, '''                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
''', '''                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        # one that did not start its line: a quote when an answer follows, the reply's call when nothing does
                        late = [c for _, c in self.pending if c is not None] if self.loose else []
                        out += self._release(not self.loose)
                        self.late = late
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
''')
sub(fe, '''                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
''', '''                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    strict = self._opener_ok()
                    kind = "text"
                    if not strict and _QWEN4_PARSER and self.recover:
                        # Qwen4's template writes a call right behind the text, with no line break: inside the thinking such a call
                        # (or one behind a code fence or a backtick left open) is held too; it counts only when the reply ends
                        # right behind it (see _release)
                        kind = self._follower(self.buf[tool + len(CALL_START):].lstrip())
                        if kind == "wait":
                            self.buf = self.buf[tool:]
                            return out
                    if strict or kind == "call":
                        self.loose = self.loose or not strict
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
''')
sub(fe, '''                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                stray = self._stray_think_at() if self.after_think else -1
                if stray >= 0 and (i < 0 or stray < i):
''', '''                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead, self.late = stripped, False, []
                i = self.buf.find(CALL_START)
                stray = self._stray_think_at() if self.after_think else -1
                if stray >= 0 and (i < 0 or stray < i):
''')
sub(fe, '''                    pass
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call" and self.bare and function_end(self.buf) >= 0:
            i = function_end(self.buf)          # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
''', '''                    pass
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.late and self.state == "content" and self.lead and not self.buf.strip() and reason in (None, "stop"):
            out += [Event("tool_call", call=c) for c in self.late]
            self.late, self.buf = [], ""
            return out
        if self.state == "call" and self.bare and function_end(self.buf) >= 0:
            i = function_end(self.buf)          # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
''')
sub(D / "server.py", '''                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
''', '''                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and not parser.pending          # a call held in the thinking is the reply: finish() delivers it
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
''')
print(f"serve_qwen4.py: {D}: {done} change(s)" if done else f"serve_qwen4.py: {D}: already taught Qwen4")
