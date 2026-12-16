"""A declared tool written in another case is that tool, under the name the request declared.

Observed with Qwen4-35B-A3B through OpenCode (2026-12-07): OpenCode declares `bash`, `edit`, `read`, ...; after a
good `edit` call the model wrote `<function=Bash>`, which matched no declared name, so the block went back to the chat
as text (and the model kept writing `Bash` after being told the name). A spelling that differs only in case now
counts when it names exactly one declared tool, and the call carries the declared spelling; two tools that differ only
in case are not guessed, and an exact name always wins.

    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
    python -m unittest serve.test_tool_name_case -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser  # noqa: E402
from serve import frontend  # noqa: E402



def setUpModule():          # the config's "family": "qwen4": the Qwen4 rules of engine-q35/serve_qwen4.py (other tests reset it)
    frontend.use_family("qwen4")


def tearDownModule():
    frontend.use_family(None)


def tool(name, *params):
    return {"name": name, "parameters": {"type": "object",
                                         "properties": {p: {"type": "string"} for p in params}}}


OPENCODE = [tool("bash", "command", "description"), tool("edit", "filePath", "oldString", "newString"),
            tool("read", "filePath")]
CLAUDE_CODE = [tool("Bash", "command"), tool("Read", "file_path")]


def run(text, tools, stream_tools=True):
    parser = OutputParser(thinking=False, tools=tools, stream_tools=stream_tools)
    evs = parser.feed(text) + parser.finish("stop")
    calls = [e.call for e in evs if e.kind == "tool_call"]
    text_out = "".join(e.text or "" for e in evs if e.kind in ("content", "reasoning"))
    return calls, text_out, parser, evs


def args_of(call):
    return call.arguments if isinstance(call.arguments, dict) else json.loads(call.arguments)


MCP = [tool("mcp__files__read_file", "path"), tool("bash", "command")]


class ToolNameCase(unittest.TestCase):
    def test_capitalised_bash_is_the_declared_bash(self):
        raw = ("<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n"
               "<parameter=description>\nList files\n</parameter>\n</function>\n</tool_call>")
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                calls, text_out, parser, evs = run(raw, OPENCODE, stream_tools)
                self.assertEqual(text_out.strip(), "")
                self.assertEqual(parser.unread, 0)
                self.assertEqual([c.name for c in calls], ["bash"])
                self.assertEqual(args_of(calls[0]), {"command": "ls -la", "description": "List files"})
                starts = [e.call.name for e in evs if e.kind == "tool_start"]
                self.assertEqual(starts, ["bash"] if stream_tools else [])   # the streamed start names the declared tool too

    def test_upper_case_read(self):
        calls, _, parser, _ = run("<tool_call>\n<function=READ>\n<parameter=filePath>\n/tmp/a\n</parameter>\n"
                                  "</function>\n</tool_call>", OPENCODE)
        self.assertEqual(([c.name for c in calls], parser.unread), (["read"], 0))

    def test_a_client_that_declares_capitals_gets_its_capitals(self):
        calls, _, _, _ = run("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                             "</tool_call>", CLAUDE_CODE)
        self.assertEqual([c.name for c in calls], ["Bash"])
        calls, _, _, _ = run("<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                             "</tool_call>", CLAUDE_CODE)
        self.assertEqual([c.name for c in calls], ["Bash"])

    def test_exact_name_still_wins(self):
        calls, _, _, _ = run("<tool_call>\n<function=edit>\n<parameter=filePath>\n/tmp/a\n</parameter>\n"
                             "</function>\n</tool_call>", OPENCODE)
        self.assertEqual([c.name for c in calls], ["edit"])

    def test_two_tools_that_differ_only_in_case_are_not_guessed(self):
        tools = [tool("bash", "command"), tool("Bash", "command")]
        calls, _, _, _ = run("<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                             "</tool_call>", tools)
        self.assertEqual([c.name for c in calls], ["Bash"])          # declared exactly
        calls, text_out, parser, _ = run("<tool_call>\n<function=BASH>\n<parameter=command>\nls\n</parameter>\n"
                                         "</function>\n</tool_call>", tools)
        self.assertEqual((calls, parser.unread), ([], 1))
        self.assertIn("BASH", text_out)

    def test_an_mcp_name_in_another_case_is_that_tool(self):
        calls, _, parser, _ = run("<tool_call>\n<function=mcp__Files__read_file>\n<parameter=path>\n/a\n</parameter>\n"
                                  "</function>\n</tool_call>", MCP)
        self.assertEqual(([c.name for c in calls], parser.unread), (["mcp__files__read_file"], 0))

    def test_mcp_tools_that_differ_only_in_case_are_not_guessed(self):
        tools = [tool("mcp__files__read_file", "path"), tool("mcp__Files__read_file", "path")]
        calls, _, parser, _ = run("<tool_call>\n<function=MCP__FILES__READ_FILE>\n<parameter=path>\n/a\n</parameter>\n"
                                  "</function>\n</tool_call>", tools)
        self.assertEqual((calls, parser.unread), ([], 1))

    def test_three_tools_that_share_a_name_in_different_cases(self):
        tools = [tool("bash", "command"), tool("Bash", "command"), tool("BASH", "command")]
        for written in ("bash", "Bash", "BASH"):                    # each exact name is its own tool
            with self.subTest(written=written):
                calls, _, _, _ = run(f"<tool_call>\n<function={written}>\n<parameter=command>\nls\n</parameter>\n"
                                     "</function>\n</tool_call>", tools)
                self.assertEqual([c.name for c in calls], [written])
        calls, text_out, parser, _ = run("<tool_call>\n<function=bAsh>\n<parameter=command>\nls\n</parameter>\n"
                                         "</function>\n</tool_call>", tools)
        self.assertEqual((calls, parser.unread, parser.unread_names), ([], 1, ["bAsh"]))
        self.assertIn("bAsh", text_out)

    def test_an_alias_written_in_another_case_is_its_tool(self):
        """The namespace__member alias of a dotted tool (#3556), written in another case."""
        tools = [tool("fs.write_file", "path")]
        calls, _, parser, _ = run("<tool_call>\n<function=FS__Write_File>\n<parameter=path>\n/a\n</parameter>\n"
                                  "</function>\n</tool_call>", tools)
        self.assertEqual(([c.name for c in calls], parser.unread), (["fs.write_file"], 0))

    def test_an_undeclared_name_stays_text(self):
        calls, _, parser, _ = run("<tool_call>\n<function=Shell>\n<parameter=command>\nls\n</parameter>\n"
                                  "</function>\n</tool_call>", OPENCODE)
        self.assertEqual((calls, parser.unread, parser.unread_names), ([], 1, ["Shell"]))


if __name__ == "__main__":
    unittest.main()
