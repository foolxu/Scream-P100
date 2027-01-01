"""Loops of an agent's model: a reply that repeats itself, and a turn that runs the same tool calls again and again.

engine-q35/serve_qwen4.py copies this file into Strata's serve/ and the server calls it (config "loop_guard").  Everything here
is a function of the text alone, no engine and no model.

  Watch        looks at a reply while it is written: a block of text that comes back to back, in the thinking (digits and white
               space may differ), in the answer, or in a tool call's arguments
  guarded      looks at the conversation: the steps an agent took since the user's last message.  Where the same calls came back with
               the same results the model gets a note; when it goes on all the same, it sees only the first of the copies and the
               note (the copies are what pulls it back).  A function of the messages alone: the conversation's next request has
               the same prompt again, and the engine's cache holds
"""
import collections
import functools
import json
import re

# ------------------------------------------------------------------------------------------------ inside one reply
THINK_SPAN, THINK_COPIES = 2000, 3      # thinking: a block at least 3 times over 2,000 characters
TEXT_SPAN, CALL_SPAN, COPIES = 16000, 40000, 8   # an answer, a call's arguments: a table, a file or a wish may repeat a line for long
MIN_P, MAX_P = 32, 8000                 # the block's length in characters
MASKED_P = 300                          # ... of one that comes back under other numbers: a trace or a table has shorter rows
EVERY, KEEP = 256, 80000                # characters between two looks; the part's last characters looked at


def periodic_tail(t, min_p, max_p, min_span, min_copies):
    """(start, p) when t from start on repeats one block of p characters (min_p..max_p) back to back, at least min_copies times
    and over min_span characters, else None.  Candidates are the distances back to the last min_p characters' earlier places."""
    n = len(t)
    if n < min_span:
        return None
    key = t[n - min_p:]
    lo, hi = max(0, n - max_p - min_p), n - min_p
    for _ in range(16):
        pos = t.rfind(key, lo, hi)
        if pos < 0:
            return None
        p, hi = n - min_p - pos, pos + min_p - 1
        size = p
        while size + p <= n and t[n - size - p:n - size] == t[n - size:n - size + p]:
            size += p
        while size < n and t[n - size - 1] == t[n - size - 1 + p]:
            size += 1
        if size >= max(min_span, min_copies * p):
            return n - size, p
    return None


def masked_tail(t):
    """(span, p) when the last 40,000 characters, digits read as "#" and white space as one blank, end in a block of MASKED_P
    characters or more at least 3 times over 3,000: a thinking that goes over the same points again under new numbers.  A block that
    is itself shorter ones back to back (the rows of a trace, a list of numbers) is work, not a loop.  Else None."""
    m = re.sub(r"\s+", " ", re.sub(r"\d+", "#", t[-40000:]))
    hit = periodic_tail(m, MASKED_P, MAX_P, 3000, THINK_COPIES)
    if hit is None:
        return None
    start, p = hit
    block = m[-p:]
    return None if (block + block).find(block, 1) < MASKED_P else (len(m) - start, p)


class Watch:
    """feed(part, text): part "think", "text" or "call"; gives (part, copies, block length) once the part's tail is a loop."""

    def __init__(self):
        self.part, self.text, self.new, self.size, self.looks = None, "", [], 0, 0

    def feed(self, part, text):
        if part != self.part:
            self.part, self.text, self.new, self.size = part, "", [], 0
        self.new.append(text)
        self.size += len(text)
        if self.size < EVERY:
            return None
        self.text = (self.text + "".join(self.new))[-KEEP:]
        self.new, self.size, self.looks = [], 0, self.looks + 1
        t = self.text
        if part != "think":
            hit = periodic_tail(t, MIN_P, MAX_P, TEXT_SPAN if part == "text" else CALL_SPAN, COPIES)
        else:
            hit = periodic_tail(t, MIN_P, MAX_P, THINK_SPAN, THINK_COPIES)
            if hit is None and self.looks % 4 == 0:
                hit = masked_tail(t)
                if hit is not None:
                    return part, hit[0] / hit[1], hit[1]
        return None if hit is None else (part, (len(t) - hit[0]) / hit[1], hit[1])


# ------------------------------------------------------------------------------------------------ across an agent's steps
SAME = 3            # the same calls with the same results so many steps in a row
ROUNDS = 2          # a cycle of 2 .. CYCLE steps so many times
CYCLE = 5
NEAR = 4            # the same calls so many steps in a row whose results differ only in numbers, times or ids
ALIKE = 4           # almost the same long calls (a script with a word changed) so many steps in a row, the results the same
ALIKE_CHARS, ALIKE_SHARE = 80, 0.9

_MASKS = [(re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uuid>"),
          (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"), "<time>"),
          (re.compile(r"\b0x[0-9a-f]+\b|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,}\b", re.I), "<hex>"),
          (re.compile(r"\d+"), "#")]


def near(a, b):
    """two results that differ only in numbers, times or ids"""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 200 + len(a) // 10:
        return False
    for rx, rep in _MASKS:
        a, b = rx.sub(rep, a), rx.sub(rep, b)
    return a == b


@functools.lru_cache(maxsize=8192)
def _words(s):
    return collections.Counter(re.findall(r"\w+|[^\w\s]", s))


def alike(a, b):
    """two steps' calls: the same tools, their long arguments the same but for a few words"""
    if [n for n, _ in a] != [n for n, _ in b]:
        return False
    for (_, x), (_, y) in zip(a, b):
        if x == y:
            continue
        if min(len(x), len(y)) < ALIKE_CHARS or min(len(x), len(y)) < ALIKE_SHARE * max(len(x), len(y)) - 40:
            return False
        p, q = _words(x), _words(y)
        if 2 * sum((p & q).values()) < ALIKE_SHARE * (sum(p.values()) + sum(q.values())):
            return False
    return True


def _plain(v):
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False)


def _call(c):
    f = c.get("function") or c
    a = f.get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            pass
    return str(f.get("name")), json.dumps(a, sort_keys=True, ensure_ascii=False)


def steps_of(messages):
    """[(first message, end, calls, results)]: every assistant message with tool calls and the tool messages after it"""
    out, i, n = [], 0, len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                j += 1
            if j > i + 1:
                out.append((i, j, tuple(_call(c) for c in m["tool_calls"]), tuple(_plain(x.get("content")) for x in messages[i + 1:j])))
            i = j
        else:
            i += 1
    return out


Loop = collections.namedtuple("Loop", "kind n calls first size")   # n copies; the first copy: size steps from steps[first] on
# So many copies: the note did not help, the repeats are left out.  Never where the numbers in the results change ("near"): the
# newest ones count there, such as a job's progress; those get the note at 4, 8, 16 ... copies.
FOLD = {"same": SAME + 1, "cycle": ROUNDS + 1, "alike": ALIKE + 2}


def folded(loop):
    return loop.n >= FOLD.get(loop.kind, loop.n + 1)


def turn_loops(messages, steps=None):
    """{index of a step: Loop} for every step whose results complete a loop or go on with one"""
    steps = steps_of(messages) if steps is None else steps
    found, turn = {}, 0                     # turn: where the steps without a user's word or an answer in between begin
    for i, (at, _, calls, results) in enumerate(steps):
        if i and steps[i - 1][1] != at:
            turn = i

        def back(like, size=1):             # so many steps at the end, each like the one `size` before the next
            n = size
            while i - n >= turn and like(steps[i - n], steps[i - n + size]):
                n += 1
            return n

        n = back(lambda x, y: x[2:] == y[2:])
        if n >= SAME:
            found[i] = Loop("same", n, calls, i - n + 1, 1)
            continue
        def close(x, y):
            return x[2] == y[2] and len(x[3]) == len(y[3]) and all(map(near, x[3], y[3]))

        n = back(close)
        if n >= NEAR:
            found[i] = Loop("near", n, calls, i - n + 1, 1)
            continue
        n = back(lambda x, y: x[3] == y[3] and alike(x[2], y[2]))
        if n >= ALIKE:
            found[i] = Loop("alike", n, calls, i - n + 1, 1)
            continue
        for size in range(2, CYCLE + 1):
            kind, n = "cycle", back(lambda x, y: x[2:] == y[2:], size)
            if n // size < ROUNDS:
                kind, n = "near", back(close, size)
            if n // size >= (ROUNDS if kind == "cycle" else NEAR):
                found[i] = Loop(kind, n // size, tuple(dict.fromkeys(c for s in steps[i - size + 1:i + 1] for c in s[2])), i - n + 1, size)
                break
    return found


NOTE = ("Automatic loop check: you ran {what} {often} and got the same result every time. Running it again will not give anything "
        "new, so do not repeat it. Say in one sentence, in the user's language, what the result already tells you, then do "
        "something different: another command, another file, another tool, or the answer to the user. If you are waiting for "
        "something to finish, wait longer before you check again.")
NEAR_NOTE = ("Automatic loop check: you ran {what} {often} and the results differ only in numbers, such as times or ids. If you are "
             "waiting for something to finish, wait longer before you check again. If not, do not repeat it: say in one sentence, "
             "in the user's language, what the results already tell you, then do something different.")


def note(loop):
    names = list(dict.fromkeys(name for name, _ in loop.calls))
    what = ("almost the same " if loop.kind == "alike" else "the same ") + " and ".join(names) + (" call" if len(loop.calls) == 1 else " calls")
    if loop.size > 1:
        what = f"the same cycle of {loop.size} steps (" + ", ".join(names) + ")"
    often = "again and again (the repeats are left out here)" if folded(loop) else f"{loop.n} times in a row"
    return (NEAR_NOTE if loop.kind == "near" else NOTE).format(what=what, often=often)


def guarded(messages, role="user"):
    """(the messages for the prompt, the Loop the conversation ends in or None)"""
    steps = steps_of(messages)
    found = turn_loops(messages, steps)
    if not found:
        return messages, None
    drop, notes, last = set(), {}, {}
    for i, loop in found.items():
        last[loop.kind, loop.first, loop.size] = (i, loop)          # a loop's newest state
    for i, loop in found.items():
        if loop.kind != "near" or loop.n & (loop.n - 1) == 0 and (i + 1 - loop.first) % loop.size == 0:
            notes[steps[i][1]] = note(loop)
    for i, loop in last.values():
        if folded(loop):
            keep = loop.first + loop.size                           # its first copy stays
            for s in steps[keep:i + 1]:
                drop.update(range(s[0], s[1]))
                notes.pop(s[1], None)
            notes[steps[keep - 1][1]] = note(loop)
    out = []
    for i, m in enumerate(messages):
        if i not in drop:
            out.append(m)
        if i + 1 in notes:
            out.append({"role": role, "content": notes[i + 1]})
    return out, found.get(len(steps) - 1) if steps[-1][1] == len(messages) else None
