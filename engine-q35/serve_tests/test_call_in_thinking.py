"""A tool call the model writes inside its thinking is the reply's call when the reply ends right behind it.

Qwen4's chat template writes a call right behind the text, with no line break ("I'll read it.<tool_call>"), and the model
does the same inside its thinking. Strata v0.2.9 delivered such a call only when it started its line, so this one stayed in
the reasoning: an empty reply, finish_reason "stop", and an agent that stands still (Strata #10174, QwenLM/Qwen4 #26).
What must stay a quote: a call with an answer or more thinking behind it, a tool the request did not declare, an
unfinished call, a reply cut at max_tokens.

    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
    python -m unittest serve.test_call_in_thinking -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend  # noqa: E402
from serve.frontend import OutputParser, openai_to_messages  # noqa: E402


def setUpModule():          # the config's "family": "qwen4": the Qwen4 rules of engine-q35/serve_qwen4.py (other tests reset it)
    frontend.use_family("qwen4")


def tearDownModule():
    frontend.use_family(None)


TOOLS = [{"name": n, "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
         for n in ("read", "write")]


def call(name="read", key="path", value="a.py"):
    return f"<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>"


def run(text, step, reason="stop", tools=TOOLS):
    parser = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True, declared_only=True)     # as server.py builds it
    evs = []
    for i in range(0, len(text), step):
        evs += parser.feed(text[i:i + step])
    evs += parser.finish(reason)
    return [e.call for e in evs if e.kind == "tool_call"], "".join(e.text or "" for e in evs if e.kind == "content").strip()


class CallInThinking(unittest.TestCase):
    def check(self, text, calls, content="", reason="stop"):
        for step in (1, 2, 5, 11, len(text)) if len(text) < 5000 else (7, len(text)):
            with self.subTest(step=step):
                got, answer = run(text, step, reason)
                self.assertEqual((len(got), answer), (calls, content))
        return got

    def test_right_behind_the_text(self):
        got = self.check("Let me read it." + call(), 1)
        self.assertEqual((got[0].name, got[0].arguments), ("read", {"path": "a.py"}))
        self.check("Both." + call() + call(value="b.py"), 2)

    def test_the_thinking_closed_behind_it(self):
        self.check("Go." + call() + "</think>", 1)
        self.check("Go." + call() + "</think>\n\n", 1)

    def test_behind_an_open_fence_or_backtick(self):
        self.check("```py\nx\n\nSave.\n" + call(), 1)
        self.check("The `name.\n" + call(), 1)

    def test_a_whole_file_written(self):
        text = "x = 1\n" * 7000                       # 42,000 characters: more than v0.2.9 holds
        got = self.check("Go." + call("write", "content", text), 1)
        self.assertGreater(len(got[0].arguments["content"]), 41000)

    def test_a_real_call_after_the_thinking_counts_once(self):
        self.check("Go.</think>I read." + call(), 1, "I read.")
        self.check("Go." + call() + "</think>" + call(value="b"), 1)

    def test_quotes_stay_quotes(self):
        self.check("The format is " + call() + "</think>Done.", 0, "Done.")
        self.check("Format: " + call() + " so I explain.</think>Done.", 0, "Done.")
        self.check("```\n" + call() + "\n```\nok</think>Done.", 0, "Done.")
        self.check("Use `" + call() + "` here.</think>Done.", 0, "Done.")
        self.check("I use a <tool_call> tag", 0)

    def test_second_thoughts_run_nothing(self):
        self.check("Go." + call() + "\nNo, I should not do that.", 0)

    def test_undeclared_unfinished_or_cut(self):
        self.check("Go." + call("format_disk"), 0)
        self.check("Go." + call()[:-40], 0)
        self.check("Go." + call(), 0, reason="length")

    def test_other_families_keep_v029s_rule(self):
        frontend.use_family(None)
        try:
            self.check("Go." + call(), 0)
            self.check("Go.\n" + call(), 1)
        finally:
            frontend.use_family("qwen4")


class EarlierThinking(unittest.TestCase):
    def test_reasoning_is_read_like_reasoning_content(self):
        for key in ("reasoning_content", "reasoning"):
            with self.subTest(key=key):
                messages = openai_to_messages({"messages": [{"role": "user", "content": "hi"},
                                                            {"role": "assistant", "content": "ok", key: "a thought"},
                                                            {"role": "user", "content": "go"}]})[0]
                self.assertEqual([m.get("reasoning_content") for m in messages if m["role"] == "assistant"], ["a thought"])


if __name__ == "__main__":
    unittest.main()
