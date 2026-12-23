#!/usr/bin/env python3
# test_parts.py (22 Dec 2026): ds4_server.py's prompt and reply handling without an engine: the template's prompts, their tokens there and
# back, and replies cut into tokens (thinking, content, tool calls).   python3 test_parts.py MODEL-00001-of-N.gguf ds4_tok
import json, os, sys
model, tok = sys.argv[1:3]
sys.argv = ["ds4_server.py", "--port", "1", "--model", model, "--engine", "none", "--tok", tok]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds4_server as S
bad = 0
def check(name, ok, note=""):
    global bad
    bad += not ok
    print(("ok   " if ok else "BAD  ") + name, note)
text = lambda ids: b"".join(S.token_bytes(i) for i in ids).decode("utf-8", "replace")
tools = [{"type": "function", "function": {"name": "weather", "description": "Weather in a town", "parameters": {"type": "object", "properties": {"town": {"type": "string"}, "days": {"type": "integer"}}}}}]
msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Wie schön ist Zürich heute? 天气 🌧"}]}]
p = S.render(msgs, None, "high")
head = "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n" if S.V41 else ""
check("a prompt with thinking", p == S.BOS_TEXT + head + "Be brief.<｜User｜>Wie schön ist Zürich heute? 天气 🌧<｜Assistant｜><think>", repr(p))
check("without thinking", S.render(msgs, None, "").endswith("<｜Assistant｜></think>"))
check("maximum effort", ("Reasoning Effort: 100" if S.V41 else "Absolute maximum") in S.render(msgs, None, "max"))
ids = S.TOK.ids(p, False)
check("its tokens", ids[0] == 0 and ids[-1] == S.T_THINK and text(ids) == p, f"{len(ids)} tokens {ids[:6]} .. {ids[-3:]}")
turn = msgs + [{"role": "assistant", "content": "Sehr schön.", "reasoning_content": "hm"}, {"role": "user", "content": "Und morgen?"}]
q = S.TOK.ids(S.render(turn, None, "high"), False)
k = next(i for i, (a, b) in enumerate(zip(ids, q)) if a != b)
check("the next turn keeps the prompt but its last token", k == len(ids) - 1, f"{k} of {len(ids)}")
def reply(t, thinking):
    P, out = S.Parts(thinking), []
    for i in S.TOK.ids(t, False): out += P.feed(i)
    out += P.finish()
    j = lambda k: "".join(v for a, v in out if a == k)
    return j("r"), j("c"), [v for a, v in out if a == "tool"], len(out)
r, c, t, n = reply("Überlegt < 3.</think>\n\nSchön <b>sehr</b> <｜ nein.\n\nEnde 🌧", True)
check("thinking and content", (r, c, t) == ("Überlegt < 3.", "Schön <b>sehr</b> <｜ nein.\n\nEnde 🌧", []) and n > 6, repr((r, c, n)))
call = {"role": "assistant", "content": "Ich schaue nach.", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "weather", "arguments": json.dumps({"town": "Köln & \"Umgebung\"", "days": 3}, ensure_ascii=False)}},
                                                                  {"id": "2", "type": "function", "function": {"name": "weather", "arguments": {"town": "Bonn"}}}]}
full = S.render(msgs + [call, {"role": "tool", "tool_call_id": "1", "content": "Regen"}], tools, "")
a = full.index("Ich schaue nach."); e = full.index(S.TOKS[S.EOS], a)
r, c, t, n = reply(full[a:e], False)
check("the template's own tool calls come back", c == "Ich schaue nach." and [(x["name"], json.loads(x["arguments"])) for x in t] == [("weather", {"town": "Köln & \"Umgebung\"", "days": 3}), ("weather", {"town": "Bonn"})], repr((c, t)))
check("tools in the prompt", '"name": "weather"' in full and "<tool_result>Regen</tool_result>" in full)
r, c, t, n = reply("x</think>" + full[a:e][:-40], True)
check("a tool block cut off by the length limit: only its whole calls", c == "Ich schaue nach." and len(t) == 1 and "Köln" in t[0]["arguments"], repr(t))
sys.exit(1 if bad else 0)
