"""The loop guard ("loop_guard", serve/loops.py): the same tool calls with the same results step after step, a thinking, an answer or
a call that writes one block again and again.

An agent (OpenCode, Qwen4-35B-A3B, thinking off) ran one search 21 times in a row with the same result.  Nothing in v0.2.9 sees
that: each step is a request of its own and a correct one.

    python -m unittest serve.test_loop_guard        (CPU only, no engine and no model)
    (copied into a Strata v0.2.9 checkout's serve/ that engine-q35/serve_qwen4.py taught Qwen4)
"""
import json
import random
import threading
import unittest

from serve import frontend as F
from serve import loops
from serve.server import ByteTokenizer, MockEngine, Service


def setUpModule():
    F.set_effort_family("qwen4") if hasattr(F, "set_effort_family") else None


def step(name, args, result, k=0):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{k}", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": f"c{k}", "content": result}]


def talk(*steps):
    return [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Find it."}] + [m for s in steps for m in s]


A, B, C = (step("bash", {"command": c}, r) for c, r in (("ls", "a.txt"), ("cat a.txt", "one"), ("grep x a.txt", "")))


class Turns(unittest.TestCase):
    def kinds(self, ms):
        st = loops.steps_of(ms)
        return [(st[i][1], x.kind, x.n) for i, x in sorted(loops.turn_loops(ms).items())]

    def test_the_same_call_with_the_same_result(self):
        self.assertEqual(self.kinds(talk(A, B, B)), [])
        self.assertEqual(self.kinds(talk(A, B, B, B)), [(10, "same", 3)])
        self.assertEqual(self.kinds(talk(A, B, B, B, B)), [(10, "same", 3), (12, "same", 4)])

    def test_the_arguments_order_does_not_matter(self):
        x = step("read", {"path": "a", "n": 1}, "one")
        y = step("read", {"n": 1, "path": "a"}, "one")
        self.assertEqual(self.kinds(talk(x, y, x)), [(8, "same", 3)])

    def test_another_result_is_progress(self):
        run = [step("bash", {"command": "pytest"}, r) for r in ("3 failed: a b c", "2 failed: a b", "1 failed: a", "passed")]
        self.assertEqual(self.kinds(talk(*run)), [])

    def test_a_build_between_edits_is_work(self):
        build = step("bash", {"command": "make"}, "ok")
        edits = [step("edit", {"path": "a.c", "new": str(i)}, "edited") for i in range(6)]
        self.assertEqual(self.kinds(talk(*[s for e in edits for s in (e, build)])), [])

    def test_results_that_differ_in_the_time_only(self):
        run = [step("bash", {"command": "pytest"}, f"1 failed in {i}.{i}7s at 2026-12-31T10:0{i}:00Z") for i in range(5)]
        self.assertEqual(self.kinds(talk(*run)), [(10, "near", 4), (12, "near", 5)])

    def test_a_long_script_with_a_word_changed(self):
        script = "$lines = Get-Content map.svg\n# {}\nforeach ($l in $lines) {{ if ($l -match '<path id=') {{ $ids += $l }} }}\n$ids | Sort-Object"
        run = [step("bash", {"command": script.format(w)}, "Russia\nChina") for w in ("find all ids", "find the ids", "find all the ids", "find ids", "all ids")]
        self.assertEqual(self.kinds(talk(*run)), [(10, "alike", 4), (12, "alike", 5)])
        other = [step("bash", {"command": script.format(w)}, f"{w}: found") for w in ("a", "b", "c", "d", "e")]
        self.assertEqual(self.kinds(talk(*other)), [])
        short = [step("grep", {"pattern": w}, "No files found") for w in ("PDMS", "silicone", "polymer", "acryl", "PVC")]
        self.assertEqual(self.kinds(talk(*short)), [])

    def test_a_cycle_of_steps(self):
        self.assertEqual(self.kinds(talk(A, B, A)), [])
        self.assertEqual(self.kinds(talk(A, B, A, B)), [(10, "cycle", 2)])
        self.assertEqual(self.kinds(talk(C, A, B, C, A, B, C)), [(14, "cycle", 2), (16, "cycle", 2)])

    def test_a_cycle_whose_numbers_change(self):
        run = [s for i in range(5) for s in (step("bash", {"command": "sleep 5"}, ""), step("status", {"id": 7}, f"running, {i} s"))]
        self.assertEqual(self.kinds(talk(*run)), [(18, "near", 4), (20, "near", 4), (22, "near", 5)])

    def test_new_numbers_stay_in_sight(self):
        """The numbers may be a job's progress: nothing is left out, and the note comes at 4, 8, 16 ... looks."""
        ms = talk(*[step("status", {"id": 7}, f"running, {i} %") for i in range(20)])
        out, loop = loops.guarded(ms)
        notes = [i for i, m in enumerate(out) if "loop check" in str(m["content"])]
        self.assertEqual((loop.kind, loop.n), ("near", 20))
        self.assertEqual([m for i, m in enumerate(out) if i not in notes], ms)
        self.assertEqual([i for i in notes], [2 + 2 * 4, 2 + 2 * 8 + 1, 2 + 2 * 16 + 2])
        self.assertIn("wait longer before you check again", out[notes[0]]["content"])
        self.assertNotIn("the same result every time", out[notes[0]]["content"])

    def test_a_users_word_starts_anew(self):
        ms = talk(B, B) + [{"role": "user", "content": "Again."}] + [m for s in (B, B) for m in s]
        self.assertEqual(self.kinds(ms), [])

    def test_the_prompt_grows_at_its_end(self):
        """The next request of a conversation starts with this one's prompt: otherwise the engine reads it all again.  Only when the
        note did not help the copies go, once; the same loop going on gives the same prompt."""
        ms = talk(A, B, B, B, C, A, B, B, B, B, B, B, C, A, C, A, C, A, C, B)
        ends = [i + 1 for i, m in enumerate(ms) if m["role"] == "tool"]
        prompts = [loops.guarded(ms[:e])[0] for e in ends]
        new = [i for i, (p, q) in enumerate(zip(prompts, prompts[1:]), 1) if q[:len(p)] != p]
        self.assertEqual(new, [9, 17])                             # the 4th B B B B, the 3rd round of C A
        self.assertEqual(prompts[9], prompts[10])
        self.assertEqual(prompts[9], prompts[11])

    def test_what_the_model_sees(self):
        three, loop = loops.guarded(talk(A, B, B, B))
        self.assertEqual((loop.kind, loop.n), ("same", 3))
        self.assertEqual(three[:-1], talk(A, B, B, B))
        self.assertEqual(three[-1]["role"], "user")
        self.assertIn("the same bash call 3 times in a row", three[-1]["content"])
        for n in (4, 21):
            many, loop = loops.guarded(talk(A, *[B] * n))
            self.assertEqual(loop.n, n)
            self.assertEqual(many[:-1], talk(A, B))
            self.assertIn("again and again", many[-1]["content"])
        after, loop = loops.guarded(talk(A, *[B] * 9, C))
        self.assertIsNone(loop)
        self.assertEqual([m for m in after if "loop check" not in str(m["content"])], talk(A, B, C))

    def test_no_loop_leaves_the_messages_alone(self):
        ms = talk(A, B, C)
        out, loop = loops.guarded(ms)
        self.assertIs(out, ms)
        self.assertIsNone(loop)

    def test_odd_messages(self):
        for ms in ([], [{"role": "tool", "content": "x"}], [{"role": "assistant", "tool_calls": [{"function": {"name": "a", "arguments": "{bad"}}]}],
                   talk(*[[{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "a", "arguments": {"x": 1}}}]},
                           {"role": "tool", "content": [{"type": "text", "text": "r"}]}]] * 3)):
            loops.guarded(ms)
        self.assertEqual(len(loops.turn_loops(ms)), 1)


class Text(unittest.TestCase):
    def first(self, part, text, n=7):
        w = loops.Watch()
        for i in range(0, len(text), n):
            hit = w.feed(part, text[i:i + n])
            if hit:
                return i + n, hit
        return None

    def test_thinking(self):
        block = "Wait, let me check the third case once more, the bound could be off by one there.\n"
        at, hit = self.first("think", "Let me see.\n" + block * 200)
        self.assertLess(at, 2600)
        self.assertEqual(hit[2], len(block))

    def test_thinking_under_new_numbers(self):
        points = ["The drawing order of the borders is the same as before, so nothing changes there.", "The labels stay above the map.",
                  "The click handler reads the same list, which is sorted once at the start.", "The colours come from the players' table.",
                  "The zoom keeps the centre, so the labels do not move against the borders."]
        self.assertIsNotNone(self.first("think", "".join(f"{i}. {points[i % 5]}\n" for i in range(16, 90))))

    def test_counting_is_not_a_loop(self):
        self.assertIsNone(self.first("think", " ".join(str(i * i) for i in range(20000))))
        self.assertIsNone(self.first("think", "".join(f"i={i}, j={j}: x[{j}]={i * j % 11} is not above x[{j + 1}]={i + j}, no swap.\n"
                                                      for i in range(40) for j in range(40))))

    def test_an_answer_may_repeat_a_line_for_long(self):
        line = "I will not talk in class again, not even with my best friend.\n"      # "write it 100 times" is a wish, not a loop
        self.assertIsNone(self.first("text", line * 200))
        self.assertIsNotNone(self.first("text", line * 400))

    def test_a_call_may_repeat_lines(self):
        row = "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
        self.assertIsNone(self.first("call", row * 350))
        self.assertIsNotNone(self.first("call", row * 1500))

    def test_real_text_is_left_alone(self):
        r = random.Random(1)
        words = [f"w{r.randrange(400)}" for _ in range(30000)]
        for part in ("think", "text", "call"):
            self.assertIsNone(self.first(part, " ".join(words), 64))


class Tok(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class Recorder(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts, max_context=200000)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, **kw):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, **kw)


class Served(unittest.TestCase):
    LOOP = "Wait, let me check the third case once more, the bound could be off by one there.\n" * 300

    def run_one(self, scripts, thinking=True, guard=True, tools=(), max_new=60000):
        tok = Tok()
        eng = Recorder(tok, scripts)
        svc = Service(eng, tok, None)
        svc.answer_room = False
        svc.loop_guard = guard
        ids = tok.encode("<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>", parse_special=True)
        ev = list(svc.run(ids, thinking, list(tools), max_new, {}, threading.Event()))
        text = {k: "".join(e.text or "" for t, e in ev if t == "event" and e.kind == k) for k in ("reasoning", "content")}
        return eng, ev[-1][1], text, [e.call for t, e in ev if t == "event" and e.kind == "tool_call"]

    def test_a_looping_thinking_is_closed_and_answered(self):
        eng, done, text, _ = self.run_one([self.LOOP, "The bound is right."])
        self.assertEqual(len(eng.prompts), 2)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(text["content"].strip(), "The bound is right.")
        self.assertLess(len(text["reasoning"]), 3000)
        self.assertEqual(eng.prompts[1][:len(eng.prompts[0])], eng.prompts[0])       # what was read stays read

    def test_a_call_after_a_closed_thinking(self):
        call = "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
        _, done, _, calls = self.run_one([self.LOOP, call], tools=[{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}])
        self.assertEqual([(c.name, c.arguments) for c in calls], [("read", {"path": "a.txt"})])

    def test_a_looping_answer_ends(self):
        eng, done, text, _ = self.run_one([self.LOOP], thinking=False)
        self.assertEqual((len(eng.prompts), done["finish"]), (1, "length"))
        self.assertLess(len(text["content"]), 17000)

    def test_off_is_as_before(self):
        eng, done, text, _ = self.run_one([self.LOOP], guard=False)
        self.assertEqual((len(eng.prompts), text["content"]), (1, ""))
        self.assertEqual(len(text["reasoning"].strip()), len(self.LOOP.strip()))

    def test_without_a_loop_nothing_changes(self):
        r = random.Random(2)
        said = " ".join(f"w{r.randrange(300)}" for _ in range(3000)) + "</think>Done: " + " ".join(f"v{r.randrange(300)}" for _ in range(900))
        on, off = self.run_one([said]), self.run_one([said], guard=False)
        self.assertEqual((on[0].prompts, on[2], on[1]["finish"]), (off[0].prompts, off[2], off[1]["finish"]))


if __name__ == "__main__":
    unittest.main()
