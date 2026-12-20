# test_parts.py (19 Dec 2026): m5n_server.py's template and reply parser without the engine (no cards): a conversation with tools
# rendered and tokenized, a made-up reply tokenized and parsed back.
#   python3 serve/test_parts.py NANO.gguf      (m5n_tok built: see README)
import os, runpy, sys
M = sys.argv[1]
D = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["m5n_server.py", "--port", "1", "--model", M, "--engine", "/bin/true", "--tok", os.path.join(D, "m5n_tok")]
g = runpy.run_path(os.path.join(D, "m5n_server.py"), run_name="test")
tools = [{"type": "function", "function": {"name": "weather", "description": "The weather in a town", "parameters": {"type": "object",
          "properties": {"town": {"type": "string"}}, "required": ["town"]}}}]
msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is the weather in Vienna?"},
        {"role": "assistant", "content": "", "reasoning_content": "I'll use the tool.", "tool_calls": [{"id": "c1", "type": "function",
          "function": {"name": "weather", "arguments": "{\"town\": \"Vienna\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny, 5 °C"}]
p = g["render"](msgs, tools, g["effort_of"]({"reasoning_effort": "low"}))
print(repr(p))
ids = g["TOK"].ids(p, True)
print(len(ids), ids[:12], ids[-6:])
reply = "[THINK]The weather is known.[/THINK]\n\nIt is sunny in Vienna, 5 °C.[TOOL_CALLS]weather[ARGS]{\"town\": \"Graz\"}"
rids = g["TOK"].ids(reply, False) + [2]
pp = g["Parts"]()
ev = []
for t in rids:
    ev += pp.feed(t)
ev += pp.finish()
merged = []
for k, v in ev:
    if merged and merged[-1][0] == k and k != "tool":
        merged[-1] = (k, merged[-1][1] + v)
    else:
        merged.append((k, v))
print(merged)
