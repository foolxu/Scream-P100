"""engine-q35/serve_qwen4.py's parser rules are Qwen4's only: without "family": "qwen4" the parser is v0.2.9's.

    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
    python -m unittest serve.test_parser_other_families -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend  # noqa: E402
from serve.frontend import OutputParser  # noqa: E402

BASH = [{"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"


def run(text, thinking=False, tools=BASH):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=True)
    evs = p.feed(text) + p.finish("stop")
    return ([e.call.name for e in evs if e.kind == "tool_call"],
            "".join(e.text or "" for e in evs if e.kind == "content"),
            "".join(e.text or "" for e in evs if e.kind == "reasoning"))


class OtherFamilies(unittest.TestCase):
    def setUp(self):
        self.was = frontend._QWEN4_PARSER
        frontend.use_family(None)

    def tearDown(self):                                              # the family the other modules set stays
        frontend.use_family("qwen4" if self.was else None)

    def test_as_in_v029(self):
        calls, text, _ = run(CALL.replace("=bash>", "=Bash>"))
        self.assertEqual(calls, [])                                  # another case: text, as before
        self.assertIn("<function=Bash>", text)
        self.assertEqual(run(CALL + "\n</")[:2], (["bash"], "</"))   # a stub at the end: shown, as before
        _, text, reasoning = run("Run `x()`</think>Done.", thinking=True)
        self.assertEqual(text, "")                                   # v0.2.9's think-end rule: still reasoning
        self.assertIs(type(OutputParser(tools=BASH).aliases), dict)

    def test_qwen4_turns_them_on(self):
        frontend.use_family("qwen4")
        self.assertEqual(run(CALL.replace("=bash>", "=Bash>"))[0], ["bash"])
        self.assertEqual(run(CALL + "\n</")[:2], (["bash"], ""))
        self.assertEqual(run("Run `x()`</think>Done.", thinking=True)[1:], ("Done.", "Run `x()`"))


if __name__ == "__main__":
    unittest.main()
