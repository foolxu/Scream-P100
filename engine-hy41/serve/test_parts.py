#!/usr/bin/env python3
"""test_parts.py WEIGHTS_DIR: the template, the tokens and the reply's parts, without an engine"""
import json, os, sys
M = sys.argv[1]
sys.argv = ["hy41_server.py", "--port", "1", "--model", M, "--engine", "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_server as S

tools = [{"type": "function", "function": {"name": "weather", "description": "The weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "code": {"type": "string"}}, "required": ["city"]}}}]
talk = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Weather in Oslo?"}]},
        {"role": "assistant", "content": None, "reasoning_content": "I should ask.", "tool_calls": [{"id": "a1", "type": "function", "function": {
            "name": "weather", "arguments": '{"city": "Oslo \\u00f8\\ud83d\\ude80", "days": 3, "code": "12"}'}}]},
        {"role": "tool", "tool_call_id": "a1", "content": "sunny"}]
bad = 0


def check(name, ok, *more):
    global bad
    bad += not ok
    print("ok " if ok else "BAD", name, *more)


t = S.render(talk, tools, "high")
print(t)
ids = S.ids_of(t)
check("the tokens give the text back", b"".join(S.token_bytes(i) for i in ids).decode() == t, len(ids), "tokens")
check("the first token is hy_start", ids[0] == 120000)
check("the prompt opens the thinking", ids[-1] == S.T_THINK)
check("no_think closes it", S.ids_of(S.render(talk, None, "no_think"))[-2:] == [S.T_THINK, S.T_THINK_END])
k = t.index("<tool_calls:", t.index("I should ask."))
said = "Let me see.\n</think:opensource>\n\nA look:\n\n" + t[k:t.index("</tool_calls:", k)] + "</tool_calls:opensource><\uff5chy_end:opensource\uff5c>"
p = S.Parts(True, tools)
out = [x for i in S.ids_of(said) for x in p.feed(i)] + p.finish()
j = lambda c: "".join(v for a, v in out if a == c)
check("reasoning", j("r") == "Let me see.\n", repr(j("r")))
check("content", j("c") == "A look:", repr(j("c")))
calls = [v for a, v in out if a == "tool"]
check("the call", len(calls) == 1 and calls[0]["name"] == "weather" and json.loads(calls[0]["arguments"]) == {"city": "Oslo \u00f8\U0001f680", "days": 3, "code": "12"}, calls)
p = S.Parts(False, None)
out = [x for i in S.ids_of("One.\n\nTwo \U0001f680.\n") for x in p.feed(i)] + p.finish()
check("blank lines inside stay", "".join(v for a, v in out) == "One.\n\nTwo \U0001f680.")
for b, w in (({}, "high"), ({"reasoning_effort": "none"}, "no_think"), ({"reasoning_effort": "low"}, "high"), ({"chat_template_kwargs": {"enable_thinking": False}}, "no_think")):
    check(f"effort {b}", S.effort_of(b) == w)
sys.exit(bad > 0)
